"""Lockstep wave scheduler setup and closure helpers."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    PlannedWave,
    load_wave_ragged_compat,
    pack_coalesced_flat_pub_u32,
    pick_bucket,
)
from hydra3_v8.search.common import (
    _TAIL_COALESCE_MAX_ACT,
    _TAIL_COALESCE_MAX_PUB,
    _TAIL_COALESCE_MAX_SUM,
)


class _WaveSchedulerMixin:
    def _run_wave_scheduler(
        self,
        sb_list: list[bytes],
        worlds_all: np.ndarray,
        wv_all: np.ndarray,
        world_col_offset: int,
        initial_waves: Sequence[PlannedWave],
        wave_seed: int,
        q_acc: list[np.ndarray],
        on_wave_done: Callable[[PlannedWave], Sequence[PlannedWave]] | None = None,
        root_copy_ids: np.ndarray | None = None,
        *,
        q_opps_acc: list[np.ndarray] | None = None,
        root_seats_out: np.ndarray | None = None,
        on_roots_done: Callable[[PlannedWave, Sequence[int], int], Sequence[PlannedWave]]
        | None = None,
        on_wave_done_n: Callable[[PlannedWave, int], Sequence[PlannedWave]] | None = None,
        root_job_ids: Sequence[int] | None = None,
        max_rollout_ply_override: int | None = None,
    ) -> None:
        if not initial_waves:
            return
        max_ply = (
            int(self.cfg.max_rollout_ply)
            if max_rollout_ply_override is None
            else int(max_rollout_ply_override)
        )
        pending: deque[PlannedWave] = deque(initial_waves)
        n_sl = self.num_slots
        slots: list[dict[str, Any] | None] = [None] * n_sl
        in_flight: deque[dict[str, Any]] = deque()
        can_coalesce = (
            bool(self._enable_tail_coalesce)
            and bool(self.rollout_buckets)
            and (
                (
                    self.mext is not None
                    and (
                        hasattr(self.mext, "flat_part_slices")
                        or hasattr(self.mext, "flat_pub_slices")
                    )
                )
                or (
                    self.sp is not None
                    and (
                        hasattr(self.sp, "flat_pub_slices")
                        or hasattr(self.sp, "coalesce_slots_flat_pub_u32")
                    )
                )
            )
        )
        max_coal_sum = (
            min(_TAIL_COALESCE_MAX_SUM, int(self.rollout_buckets[-1])) if can_coalesce else 0
        )
        p_cnt = len(self.portfolio_infer_params)
        can_fuse_portfolio = (
            bool(self.fuse_portfolio_waves)
            and p_cnt >= 2
            and bool(self.fused_portfolio_jits)
            and n_sl >= p_cnt
        )
        all_models_set = set(range(p_cnt)) if can_fuse_portfolio else set()
        has_done_roots = bool(
            getattr(self.cfg, "per_root_s1_s2_overlap", True)
            and hasattr(self.sp, "pop_finished_roots")
        )

        def _harvest_roots(
            sid: int,
            st: dict[str, Any],
            local_roots: Sequence[int] | np.ndarray,
            *,
            is_early: bool = True,
        ) -> None:
            harvested: set[int] = st["harvested_roots"]
            w: PlannedWave = st["wave"]
            g_w = int(w.root_ids.size)
            raw_list = (
                local_roots.tolist() if isinstance(local_roots, np.ndarray) else list(local_roots)
            )
            new_loc = [
                int(rl) for rl in raw_list if 0 <= int(rl) < g_w and int(rl) not in harvested
            ]
            if not new_loc:
                return
            n_l, k_w = int(st["n_lanes"]), int(st["k_w"])
            sv = self.sp.get_slot_views(sid)
            lu = np.asarray(sv["leaf_util"][:n_l], dtype=np.float64).reshape(-1, k_w)
            lu4: np.ndarray | None = None
            if q_opps_acc is not None:
                lu4_raw = sv.get("leaf_util4")
                if lu4_raw is None:
                    raise RuntimeError(
                        "SearchPool slot view is missing 'leaf_util4', which is required when "
                        "--mp-pikl-leak-weight > 0 or --margin-gate-tau-m >= 0."
                    )
                lu4_view = np.asarray(lu4_raw)
                if lu4_view.ndim != 2 or lu4_view.shape[0] < n_l or lu4_view.shape[1] != 4:
                    raise RuntimeError(
                        f"SearchPool 'leaf_util4' must have shape [>={n_l}, 4], got {lu4_view.shape}"
                    )
                lu4 = lu4_view[:n_l, 1:4].astype(np.float64, copy=False).reshape(-1, k_w, 3)
            rs_arr: np.ndarray | None = None
            if root_seats_out is not None and "root_seat" in sv:
                rs_arr = np.asarray(sv["root_seat"][:n_l], dtype=np.int32)
            w_cols = w.world_cols
            rpi: list[list[tuple[int, int, int]]] = st["root_pair_indices"]
            done_global: list[int] = []
            for rl in new_loc:
                harvested.add(rl)
                done_global.append(int(w.root_ids[rl]))
                for p_i, rg, cp in rpi[rl]:
                    q_acc[rg][cp, w_cols] = lu[p_i]
                    if q_opps_acc is not None and lu4 is not None:
                        q_opps_acc[rg][:, cp, w_cols] = lu4[p_i].T
                    if root_seats_out is not None and rs_arr is not None:
                        root_seats_out[rg] = int(rs_arr[p_i * k_w]) & 3
            if is_early:
                self._per_root_early_harvests += len(new_loc)
            if on_roots_done is not None and done_global:
                active_occ = len(in_flight) + len(pending) + (1 if is_early else 0)
                more = on_roots_done(w, done_global, active_occ)
                if more:
                    pending.extend(more)

        def _finish(sid: int, st: dict[str, Any]) -> None:
            n_l = int(st["n_lanes"])
            sv = self.sp.get_slot_views(sid)
            active_arr = np.asarray(sv["active"][:n_l]) > 0
            latched_arr = np.asarray(sv["latched"][:n_l]) > 0
            has_open = bool(np.any(active_arr))
            n_op = int(self.sp.eval_open_leaves_vgrp(sid, payoff=self.u4_payoff)) if has_open else 0
            if self.telemetry_by_job is not None and root_job_ids is not None:
                k_w_f = int(st["k_w"])
                wave_jobs: set[int] = set()
                for pairs_rl in st["root_pair_indices"]:
                    for p_i, rg, _cp in pairs_rl:
                        jid = int(root_job_ids[rg])
                        tel_j = self._telemetry_for_job(jid)
                        sl_l = slice(p_i * k_w_f, (p_i + 1) * k_w_f)
                        tel_j.latched_lanes += int(np.sum(latched_arr[sl_l]))
                        tel_j.total_lanes += k_w_f
                        if has_open:
                            tel_j.open_leaf_vgrp_evals += int(np.sum(active_arr[sl_l]))
                        wave_jobs.add(jid)
                for jid in wave_jobs:
                    tel_j = self._telemetry_for_job(jid)
                    tel_j.rollout_waves += 1
                    tel_j.rollout_plies_sum += int(st["ply"])
            else:
                self.telemetry.latched_lanes += int(np.sum(latched_arr))
                self.telemetry.total_lanes += n_l
                self.telemetry.rollout_waves += 1
                self.telemetry.rollout_plies_sum += int(st["ply"])
                if has_open:
                    self.telemetry.open_leaf_vgrp_evals += n_op
            w: PlannedWave = st["wave"]
            harvested: set[int] = st["harvested_roots"]
            rem_loc = [rl for rl in range(int(w.root_ids.size)) if rl not in harvested]
            if rem_loc:
                _harvest_roots(sid, st, rem_loc, is_early=False)
            if on_wave_done_n is not None:
                more_n = on_wave_done_n(w, len(in_flight) + len(pending))
                if more_n:
                    pending.extend(more_n)
            if on_wave_done is not None:
                more = on_wave_done(w)
                if more:
                    pending.extend(more)

        def _load_wave_to_slot(
            sid: int, w: PlannedWave, *, min_bucket: int = 0
        ) -> tuple[int, np.ndarray | None, int, int, int, np.ndarray] | None:
            w_cols = w.world_cols
            k_w = int(w_cols.size)
            local_cols = w_cols - world_col_offset if world_col_offset != 0 else w_cols
            g_w = int(w.root_ids.size)
            src_kw = np.ascontiguousarray(np.broadcast_to(w_cols[None, :], (g_w, k_w)))
            c_ids = w.root_ids if root_copy_ids is None else root_copy_ids[w.root_ids]
            copy_i = np.ascontiguousarray(np.broadcast_to(c_ids[:, None], (g_w, k_w)))
            sb_w = [sb_list[int(r)] for r in w.root_ids.tolist()]
            w_arr = np.ascontiguousarray(worlds_all[w.root_ids][:, local_cols], dtype=np.uint8)
            wv_arr = np.ascontiguousarray(wv_all[w.root_ids][:, local_cols], dtype=np.uint8)
            eff_min_b = (
                int(min_bucket) if (int(min_bucket) > 0 and self._load_accepts_min_bucket) else 0
            )
            eff_init_b = max(int(w.init_bucket), eff_min_b)
            n_act = 0
            used_min_b = False
            if eff_min_b > 0:
                try:
                    n_act = int(
                        self.sp.load_stage2_wave_ragged(
                            sid,
                            sb_w,
                            w_arr,
                            w.pair_root_local,
                            w.pair_cand_act_id,
                            auto_step_forced=bool(getattr(self.cfg, "auto_step_forced", True)),
                            world_valid=wv_arr,
                            pair_max_ply=None,
                            src_kw=src_kw,
                            copy_idx=copy_i,
                            wave_seed=wave_seed,
                            payoff=self.u4_payoff,
                            active_bucket=eff_init_b,
                            min_bucket=eff_min_b,
                        )
                    )
                    used_min_b = True
                except TypeError:
                    self._load_accepts_min_bucket = False
                    eff_min_b = 0
                    eff_init_b = int(w.init_bucket)
            if not used_min_b:
                n_act, self._load_accepts_auto_forced = load_wave_ragged_compat(
                    self.sp,
                    sid,
                    sb_w,
                    w_arr,
                    w,
                    wv_arr,
                    src_kw,
                    copy_i,
                    wave_seed,
                    self.u4_payoff,
                    self._load_accepts_auto_forced,
                )
            n_l = int(w.pair_cand_act_id.size) * k_w
            s_buf = self._acts_bufs[sid]
            buf = s_buf[:n_l] if n_l <= s_buf.size else np.zeros((n_l,), dtype=np.int32)
            rpi: list[list[tuple[int, int, int]]] = [[] for _ in range(g_w)]
            for p_i, (rl, rg, cp) in enumerate(
                zip(
                    w.pair_root_local.tolist(),
                    w.pair_root_global.tolist(),
                    w.pair_cand_pos.tolist(),
                )
            ):
                rpi[int(rl)].append((p_i, int(rg), int(cp)))
            st: dict[str, Any] = {
                "wave": w,
                "n_lanes": n_l,
                "k_w": k_w,
                "m_idx": int(w.model_idx),
                "ply": 0,
                "acts_buf": buf,
                "cur_bucket": eff_init_b,
                "n_pub": n_l,
                "n_act": int(n_act),
                "cur_flat": None,
                "root_pair_indices": rpi,
                "harvested_roots": set(),
            }
            if n_act <= 0:
                _finish(sid, st)
                return None
            if has_done_roots:
                done_ply0 = self.sp.pop_finished_roots(sid)
                if len(done_ply0) > 0:
                    _harvest_roots(sid, st, done_ply0, is_early=True)
            if max(pick_bucket(int(n_act), self.rollout_buckets), eff_min_b) == eff_init_b:
                flat0 = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, eff_init_b))
                st["cur_flat"] = flat0
                slots[sid] = st
                return (sid, None, eff_init_b, int(n_act), n_l, flat0)
            sv_act = np.asarray(self.sp.get_slot_views(sid)["active"][:n_l]) > 0
            act = np.flatnonzero(sv_act).astype(np.int32)
            if act.size == 0:
                _finish(sid, st)
                return None
            b_s = pick_bucket(int(act.size), self.rollout_buckets)
            flat_i = np.asarray(self.sp.pack_slot_flat_pub_indexed_u32(sid, act, b_s))
            slots[sid] = st
            return (sid, act, b_s, int(act.size), int(act.size), flat_i)

        use_fast_step = self._has_fast_step_pack
        use_fused = self._has_fused_step_pack
        use_fused_group_step = use_fast_step and hasattr(
            self.sp, "step_fused_group_and_pack_pub_fast"
        )
        use_cpp_coalesce = hasattr(self.sp, "coalesce_slots_flat_pub_u32")

        def _lift_flat_to_bucket(
            sid: int,
            sl: np.ndarray | None,
            b_src: int,
            n_pub: int,
            flat_src: np.ndarray,
            b_dst: int,
        ) -> np.ndarray | None:
            if b_src == b_dst:
                return flat_src
            self._lift_flat_calls += 1
            src_lay = self._get_flat_layout(b_src)
            dst_lay = self._get_flat_layout(b_dst)
            if src_lay is not None and dst_lay is not None:
                return pack_coalesced_flat_pub_u32([(flat_src, src_lay, n_pub)], dst_lay)
            if sl is not None and hasattr(self.sp, "pack_slot_flat_pub_indexed_u32"):
                return np.asarray(self.sp.pack_slot_flat_pub_indexed_u32(sid, sl, b_dst))
            if sl is None and (not use_fast_step) and hasattr(self.sp, "pack_slot_flat_pub_u32"):
                try:
                    return np.asarray(self.sp.pack_slot_flat_pub_u32(sid, b_dst))
                except RuntimeError:
                    return None
            return None

        def _submit_single_ready(
            item: tuple[int, np.ndarray | None, int, int, int, np.ndarray], m_idx: int
        ) -> None:
            sid_r, sl_r, b_r, n_act_r, n_pub_r, flat_r = item
            st_r = slots[sid_r]
            assert st_r is not None
            # True Enqueue-Before-Wait Ring: always enqueue the just-stepped slot onto TPU and
            # kick off `copy_to_host_async()` BEFORE blocking on `np.asarray(in_flight[0])`.
            self._live_slots = len(in_flight) + 1
            fut_r = self._submit_flat(flat_r, b_r, m_idx)
            st_r["job"] = (sl_r, fut_r)
            in_flight.append(
                {
                    "m_idx": m_idx,
                    "fused_p": False,
                    "fut": fut_r,
                    "members": [(sid_r, sl_r, 0, n_pub_r)],
                    "tail_eligible": (
                        n_act_r <= _TAIL_COALESCE_MAX_ACT and n_pub_r <= _TAIL_COALESCE_MAX_PUB
                    ),
                    "est_pub": n_pub_r,
                }
            )

        def _try_submit_fused_group(
            items_by_model: Sequence[tuple[int, np.ndarray | None, int, int, int, np.ndarray]],
        ) -> bool:
            b_sub = max(int(it[2]) for it in items_by_model)
            if b_sub not in self.fused_portfolio_jits:
                return False
            pad_waste = sum(b_sub - int(it[2]) for it in items_by_model)
            if pad_waste > max(256, b_sub // 2):
                return False
            lifted: list[np.ndarray] = []
            for sid_m, sl_m, b_m, _, n_pub_m, flat_m in items_by_model:
                fl = _lift_flat_to_bucket(sid_m, sl_m, int(b_m), int(n_pub_m), flat_m, b_sub)
                if fl is None:
                    return False
                lifted.append(fl)
            self._live_slots = len(in_flight) + 1
            fut_p = self._submit_fused_portfolio(lifted, b_sub)
            self._fused_portfolio_launches += 1
            self._fused_portfolio_slots_saved += p_cnt - 1
            members_p: list[tuple[int, np.ndarray | None, int, int]] = []
            for m_i, (sid_m, sl_m, _, _, n_pub_m, _) in enumerate(items_by_model):
                st_m = slots[sid_m]
                assert st_m is not None
                st_m["job"] = None
                members_p.append((sid_m, sl_m, m_i, int(n_pub_m)))
            in_flight.append(
                {
                    "m_idx": -1,
                    "fused_p": True,
                    "fut": fut_p,
                    "members": members_p,
                    "tail_eligible": False,
                    "est_pub": sum(int(it[4]) for it in items_by_model),
                }
            )
            return True

        def _fill_idle_slots() -> None:
            while pending:
                idle_sids = [s for s in range(n_sl) if slots[s] is None]
                if not idle_sids:
                    return
                if (
                    can_fuse_portfolio
                    and len(idle_sids) >= p_cnt
                    and len(pending) >= p_cnt
                    and {int(pending[i].model_idx) for i in range(p_cnt)} == all_models_set
                    and len({bool(pending[i].is_s4w) for i in range(p_cnt)}) == 1
                ):
                    p_waves = [pending.popleft() for _ in range(p_cnt)]
                    grp_min_b = (
                        max(int(w_i.init_bucket) for w_i in p_waves)
                        if self._load_accepts_min_bucket
                        else 0
                    )
                    loaded: list[
                        tuple[int, tuple[int, np.ndarray | None, int, int, int, np.ndarray]]
                    ] = []
                    for i, w_i in enumerate(p_waves):
                        res_i = _load_wave_to_slot(idle_sids[i], w_i, min_bucket=grp_min_b)
                        if res_i is not None:
                            loaded.append((int(w_i.model_idx), res_i))
                    if len(loaded) == p_cnt:
                        loaded.sort(key=lambda x: x[0])
                        if not _try_submit_fused_group([it for _, it in loaded]):
                            for m_i, it_i in loaded:
                                _submit_single_ready(it_i, m_i)
                    else:
                        for m_i, it_i in loaded:
                            _submit_single_ready(it_i, m_i)
                    continue
                w0 = pending.popleft()
                res0 = _load_wave_to_slot(idle_sids[0], w0)
                if res0 is not None:
                    _submit_single_ready(res0, int(w0.model_idx))

        def _collect_unit(unit: dict[str, Any]) -> list[tuple[int, np.ndarray]]:
            members: list[tuple[int, np.ndarray | None, int, int]] = unit["members"]
            if unit.get("fused_p", False):
                job_f = unit["fut"]
                out = job_f.result() if isinstance(job_f, Future) else job_f
                arr_p = np.asarray(out, dtype=np.int32)
                out_pairs_p: list[tuple[int, np.ndarray]] = []
                for m_sid, m_sl, m_row, m_rows in members:
                    m_st = slots[m_sid]
                    assert m_st is not None
                    abuf = m_st["acts_buf"]
                    sub = arr_p[m_row, :m_rows]
                    if m_sl is None:
                        abuf[:m_rows] = sub
                        out_pairs_p.append((m_sid, abuf))
                    else:
                        abuf.fill(0)
                        abuf[m_sl] = sub
                        out_pairs_p.append((m_sid, abuf))
                return out_pairs_p
            if len(members) == 1:
                sid0 = members[0][0]
                st0 = slots[sid0]
                assert st0 is not None
                acts0 = self._collect_ply_actions(st0["job"], int(st0["n_lanes"]), st0["acts_buf"])
                st0["job"] = None
                return [(sid0, acts0)]
            job_f = unit["fut"]
            out = job_f.result() if isinstance(job_f, Future) else job_f
            arr = np.asarray(out, dtype=np.int32)
            out_pairs: list[tuple[int, np.ndarray]] = []
            for m_sid, m_sl, m_off, m_rows in members:
                m_st = slots[m_sid]
                assert m_st is not None
                abuf = m_st["acts_buf"]
                sub = arr[m_off : m_off + m_rows]
                if m_sl is None:
                    abuf[:m_rows] = sub
                    out_pairs.append((m_sid, abuf))
                else:
                    abuf.fill(0)
                    abuf[m_sl] = sub
                    out_pairs.append((m_sid, abuf))
            return out_pairs

        def _step_slot(
            sid: int, acts: np.ndarray
        ) -> tuple[int, np.ndarray | None, int, int, int, np.ndarray] | None:
            return self._wave_step_slot(
                sid,
                acts,
                slots=slots,
                use_fast_step=use_fast_step,
                has_done_roots=has_done_roots,
                max_ply=max_ply,
                _harvest_roots=_harvest_roots,
                use_fused=use_fused,
            )

        self._wave_scheduler_loop(
            slots=slots,
            in_flight=in_flight,
            pending=pending,
            max_ply=max_ply,
            p_cnt=p_cnt,
            can_coalesce=can_coalesce,
            max_coal_sum=max_coal_sum,
            use_fused_group_step=use_fused_group_step,
            use_cpp_coalesce=use_cpp_coalesce,
            has_done_roots=has_done_roots,
            _harvest_roots=_harvest_roots,
            _finish=_finish,
            _fill_idle_slots=_fill_idle_slots,
            _collect_unit=_collect_unit,
            _step_slot=_step_slot,
            _try_submit_fused_group=_try_submit_fused_group,
            _submit_single_ready=_submit_single_ready,
        )
