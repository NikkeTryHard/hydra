"""Lockstep wave scheduler step and main in-flight loop."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from concurrent.futures import wait as cf_wait
from contextlib import suppress
from typing import Any

import numpy as np

from hydra3_v8._runtime import PlannedWave, pack_coalesced_flat_pub_u32, pick_bucket
from hydra3_v8.search.common import _TAIL_COALESCE_MAX_ACT, _TAIL_COALESCE_MAX_PUB


class _WaveLoopMixin:
    def _wave_step_slot(
        self,
        sid: int,
        acts: np.ndarray,
        *,
        slots: list[dict[str, Any] | None],
        use_fast_step: bool,
        has_done_roots: bool,
        max_ply: int,
        _harvest_roots: Callable[..., None],
        use_fused: bool,
    ) -> tuple[int, np.ndarray | None, int, int, int, np.ndarray] | None:
        st = slots[sid]
        assert st is not None
        n_l = int(st["n_lanes"])
        if use_fast_step:
            acts_i32 = (
                acts
                if (acts.dtype == np.int32 and acts.ndim == 1 and acts.flags.c_contiguous)
                else np.ascontiguousarray(acts, dtype=np.int32).reshape(-1)
            )
            n_newly_done = -1
            if has_done_roots and self._fast_step_accepts_done_roots:
                try:
                    step_res = self.sp.step_wave_and_pack_pub_fast(
                        sid,
                        acts_i32,
                        compact_mode=True,
                        actions_are_cand_idx=True,
                        auto_step_forced=True,
                        return_done_roots=True,
                    )
                except TypeError:
                    self._fast_step_accepts_done_roots = False
                    step_res = self.sp.step_wave_and_pack_pub_fast(
                        sid,
                        acts_i32,
                        compact_mode=True,
                        actions_are_cand_idx=True,
                        auto_step_forced=True,
                    )
            else:
                step_res = self.sp.step_wave_and_pack_pub_fast(
                    sid,
                    acts_i32,
                    compact_mode=True,
                    actions_are_cand_idx=True,
                    auto_step_forced=True,
                )
            if len(step_res) >= 3:
                n_act_r, b_s_r, n_done_r = step_res[0], step_res[1], step_res[2]
                n_newly_done = int(n_done_r)
            else:
                n_act_r, b_s_r = step_res[0], step_res[1]
            n_act = int(n_act_r)
            st["ply"] = int(st["ply"]) + 1
            st["n_act"] = n_act
            if n_act > 0 and st["ply"] < max_ply:
                if has_done_roots and n_newly_done != 0:
                    done_l = self.sp.pop_finished_roots(sid)
                    if len(done_l) > 0:
                        _harvest_roots(sid, st, done_l, is_early=True)
                b_i = int(b_s_r)
                if b_i != int(st["cur_bucket"]):
                    st["cur_bucket"] = b_i
                    st["n_pub"] = n_act
                    key = (sid, b_i)
                    flat_v = self._compact_pub_views.get(key)
                    if flat_v is None:
                        flat_v = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, b_i))
                        self._compact_pub_views[key] = flat_v
                    st["cur_flat"] = flat_v
                else:
                    flat_v = st.get("cur_flat")
                    if flat_v is None:
                        flat_v = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, b_i))
                        st["cur_flat"] = flat_v
                return (sid, None, b_i, n_act, int(st["n_pub"]), flat_v)
            return None
        if use_fused:
            n_act, b_s, act_ids, flat_u32 = self.sp.step_wave_and_pack_pub(
                sid,
                acts,
                actions_are_cand_idx=True,
                buckets=self.rollout_buckets,
                payoff=self.u4_payoff,
                auto_step_forced=True,
            )
            n_act = int(n_act)
            st["ply"] = int(st["ply"]) + 1
            st["n_act"] = n_act
            if n_act > 0 and st["ply"] < max_ply:
                if has_done_roots:
                    done_l = self.sp.pop_finished_roots(sid)
                    if len(done_l) > 0:
                        _harvest_roots(sid, st, done_l, is_early=True)
                assert flat_u32 is not None
                b_i = int(b_s)
                sl = None if act_ids is None else np.asarray(act_ids, dtype=np.int32)
                if sl is not None:
                    n_pub = int(sl.size)
                else:
                    if b_i != int(st["cur_bucket"]):
                        st["cur_bucket"] = b_i
                        st["n_pub"] = n_act
                    n_pub = int(st["n_pub"])
                return (sid, sl, b_i, n_act, n_pub, np.asarray(flat_u32))
            return None
        n_act = int(self.sp.step_wave(sid, acts, actions_are_cand_idx=True, payoff=self.u4_payoff))
        st["ply"] = int(st["ply"]) + 1
        st["n_act"] = n_act
        if n_act > 0 and st["ply"] < max_ply:
            if has_done_roots:
                done_l = self.sp.pop_finished_roots(sid)
                if len(done_l) > 0:
                    _harvest_roots(sid, st, done_l, is_early=True)
            b0 = int(st["wave"].init_bucket)
            if pick_bucket(n_act, self.rollout_buckets) == b0:
                flat0 = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, b0))
                return (sid, None, b0, n_act, n_l, flat0)
            sv_act = np.asarray(self.sp.get_slot_views(sid)["active"][:n_l]) > 0
            act = np.flatnonzero(sv_act).astype(np.int32)
            if act.size == 0:
                return None
            b_i = pick_bucket(int(act.size), self.rollout_buckets)
            flat_i = np.asarray(self.sp.pack_slot_flat_pub_indexed_u32(sid, act, b_i))
            return (sid, act, b_i, int(act.size), int(act.size), flat_i)
        return None

    def _wave_scheduler_loop(
        self,
        *,
        slots: list[dict[str, Any] | None],
        in_flight: deque[dict[str, Any]],
        pending: deque[PlannedWave],
        max_ply: int,
        p_cnt: int,
        can_coalesce: bool,
        max_coal_sum: int,
        use_fused_group_step: bool,
        use_cpp_coalesce: bool,
        has_done_roots: bool,
        _harvest_roots: Callable[..., None],
        _finish: Callable[[int, dict[str, Any]], None],
        _fill_idle_slots: Callable[[], None],
        _collect_unit: Callable[[dict[str, Any]], list[tuple[int, np.ndarray]]],
        _step_slot: Callable[
            [int, np.ndarray], tuple[int, np.ndarray | None, int, int, int, np.ndarray] | None
        ],
        _try_submit_fused_group: Callable[
            [Sequence[tuple[int, np.ndarray | None, int, int, int, np.ndarray]]], bool
        ],
        _submit_single_ready: Callable[
            [tuple[int, np.ndarray | None, int, int, int, np.ndarray], int], None
        ],
    ) -> None:
        try:
            _fill_idle_slots()
            while in_flight:
                unit = in_flight.popleft()
                is_fused_p = bool(unit.get("fused_p", False))
                m_idx = int(unit["m_idx"])
                ready: list[tuple[int, np.ndarray | None, int, int, int, np.ndarray]] = []
                ready_m: list[
                    tuple[int, tuple[int, np.ndarray | None, int, int, int, np.ndarray]]
                ] = []
                finished_sids: list[int] = []
                members_u: list[tuple[int, np.ndarray | None, int, int]] = unit["members"]
                if (
                    is_fused_p
                    and use_fused_group_step
                    and 1 <= len(members_u) <= 3
                    and all(m_sl is None for _, m_sl, _, _ in members_u)
                    and [m_row for _, _, m_row, _ in members_u] == list(range(len(members_u)))
                ):
                    job_f = unit["fut"]
                    out_p = job_f.result() if isinstance(job_f, Future) else job_f
                    arr_p = np.asarray(out_p, dtype=np.int32)
                    g_slots = [m_sid for m_sid, _, _, _ in members_u]
                    acts_2d = np.ascontiguousarray(arr_p[: len(g_slots)], dtype=np.int32)
                    g_res = self.sp.step_fused_group_and_pack_pub_fast(
                        g_slots,
                        acts_2d,
                        actions_are_cand_idx=True,
                        auto_step_forced=bool(getattr(self.cfg, "auto_step_forced", True)),
                        lock_unified_bucket=True,
                    )
                    self._fused_group_step_calls += 1
                    n_act_list = g_res["n_active"]
                    b_list = g_res["slot_bucket"]
                    n_done_list = g_res["n_newly_done_roots"]
                    n_comp_list = g_res.get("n_compacted")
                    for k_i, s_sid in enumerate(g_slots):
                        s_st = slots[s_sid]
                        assert s_st is not None
                        s_m = int(s_st["m_idx"])
                        n_act_k = int(n_act_list[k_i])
                        b_k = int(b_list[k_i])
                        n_done_k = int(n_done_list[k_i])
                        s_st["ply"] = int(s_st["ply"]) + 1
                        s_st["n_act"] = n_act_k
                        if n_act_k > 0 and s_st["ply"] < max_ply:
                            if has_done_roots and n_done_k != 0:
                                done_l = self.sp.pop_finished_roots(s_sid)
                                if len(done_l) > 0:
                                    _harvest_roots(s_sid, s_st, done_l, is_early=True)
                            prev_b = int(s_st["cur_bucket"])
                            if b_k != prev_b:
                                s_st["cur_bucket"] = b_k
                                s_st["n_pub"] = (
                                    int(n_comp_list[k_i]) if n_comp_list is not None else n_act_k
                                )
                                key = (s_sid, b_k)
                                flat_v = self._compact_pub_views.get(key)
                                if flat_v is None:
                                    flat_v = np.asarray(self.sp.pack_slot_flat_pub_u32(s_sid, b_k))
                                    self._compact_pub_views[key] = flat_v
                                s_st["cur_flat"] = flat_v
                            else:
                                if n_comp_list is not None:
                                    s_st["n_pub"] = int(n_comp_list[k_i])
                                flat_v = s_st.get("cur_flat")
                                if flat_v is None or int(s_st["ply"]) == 1:
                                    flat_v = np.asarray(self.sp.pack_slot_flat_pub_u32(s_sid, b_k))
                                    s_st["cur_flat"] = flat_v
                            ready_m.append(
                                (s_m, (s_sid, None, b_k, n_act_k, int(s_st["n_pub"]), flat_v))
                            )
                        else:
                            finished_sids.append(s_sid)
                else:
                    for s_sid, s_acts in _collect_unit(unit):
                        s_st = slots[s_sid]
                        assert s_st is not None
                        s_m = int(s_st["m_idx"])
                        s_res = _step_slot(s_sid, s_acts)
                        if s_res is None:
                            finished_sids.append(s_sid)
                        elif is_fused_p:
                            ready_m.append((s_m, s_res))
                        else:
                            ready.append(s_res)
                if is_fused_p:
                    if len(ready_m) == p_cnt:
                        ready_m.sort(key=lambda x: x[0])
                        if not _try_submit_fused_group([it for _, it in ready_m]):
                            for r_m, r_it in ready_m:
                                _submit_single_ready(r_it, r_m)
                    else:
                        for r_m, r_it in ready_m:
                            _submit_single_ready(r_it, r_m)
                else:
                    if (
                        can_coalesce
                        and ready
                        and all(
                            r[3] <= _TAIL_COALESCE_MAX_ACT and r[4] <= _TAIL_COALESCE_MAX_PUB
                            for r in ready
                        )
                    ):
                        cur_sum = sum(r[4] for r in ready)
                        while cur_sum < max_coal_sum:
                            match_idx = -1
                            for idx_u, u_cand in enumerate(in_flight):
                                if (
                                    (not bool(u_cand.get("fused_p", False)))
                                    and int(u_cand["m_idx"]) == m_idx
                                    and bool(u_cand["tail_eligible"])
                                    and (cur_sum + int(u_cand["est_pub"])) <= max_coal_sum
                                ):
                                    match_idx = idx_u
                                    break
                            if match_idx < 0:
                                break
                            u_pull = in_flight[match_idx]
                            del in_flight[match_idx]
                            for p_sid, p_acts in _collect_unit(u_pull):
                                p_res = _step_slot(p_sid, p_acts)
                                if p_res is None:
                                    finished_sids.append(p_sid)
                                else:
                                    ready.append(p_res)
                                    cur_sum += p_res[4]
                    if len(ready) >= 2 and can_coalesce:
                        tot_pub = sum(r[4] for r in ready)
                        b_coal = pick_bucket(tot_pub, self.rollout_buckets)
                        flat_coal: np.ndarray | None = None
                        coal_bucket_tag = 0
                        # `coalesce_slots_flat_pub_u32` writes into one pool-wide cached buffer
                        # per `b_coal`; never overwrite it while an earlier zero-copy `b_coal`
                        # submission is still in flight on async JAX/PJRT.
                        coal_busy = any(int(u.get("coal_bucket", 0)) == b_coal for u in in_flight)
                        if (
                            use_cpp_coalesce
                            and all(r[1] is None for r in ready)
                            and (not coal_busy)
                        ):
                            raw_coal = np.asarray(
                                self.sp.coalesce_slots_flat_pub_u32([r[0] for r in ready], b_coal)
                            )
                            if self._h2d_exec is not None:
                                flat_coal = np.array(raw_coal, copy=True)
                            else:
                                flat_coal = raw_coal
                                coal_bucket_tag = b_coal
                            self._cpp_coalesce_calls += 1
                        else:
                            if use_cpp_coalesce and all(r[1] is None for r in ready) and coal_busy:
                                self._cpp_coalesce_busy_fallbacks += 1
                            dst_lay = self._get_flat_layout(b_coal)
                            src_lays = [self._get_flat_layout(r[2]) for r in ready]
                            if dst_lay is not None and all(ls is not None for ls in src_lays):
                                pack_items = [
                                    (r[5], ls, r[4])
                                    for r, ls in zip(ready, src_lays)
                                    if ls is not None
                                ]
                                flat_coal = pack_coalesced_flat_pub_u32(pack_items, dst_lay)
                        if flat_coal is not None:
                            self._live_slots = len(in_flight) + 1
                            fut_coal = self._submit_flat(flat_coal, b_coal, m_idx)
                            self._tail_coalesced_launches += 1
                            self._tail_coalesced_slots_saved += len(ready) - 1
                            members_c: list[tuple[int, np.ndarray | None, int, int]] = []
                            off_c = 0
                            for r_sid, r_sl, _, _, r_pub, _ in ready:
                                members_c.append((r_sid, r_sl, off_c, r_pub))
                                off_c += r_pub
                            in_flight.append(
                                {
                                    "m_idx": m_idx,
                                    "fused_p": False,
                                    "fut": fut_coal,
                                    "members": members_c,
                                    "tail_eligible": all(
                                        r[3] <= _TAIL_COALESCE_MAX_ACT
                                        and r[4] <= _TAIL_COALESCE_MAX_PUB
                                        for r in ready
                                    ),
                                    "est_pub": tot_pub,
                                    "coal_bucket": coal_bucket_tag,
                                }
                            )
                        else:
                            for item_r in ready:
                                _submit_single_ready(item_r, m_idx)
                    elif len(ready) == 1:
                        _submit_single_ready(ready[0], m_idx)
                for f_sid in finished_sids:
                    f_st = slots[f_sid]
                    assert f_st is not None
                    _finish(f_sid, f_st)
                    slots[f_sid] = None
                if pending:
                    _fill_idle_slots()
        finally:
            rem_futs: list[Future[Any]] = []
            rem_jax: list[Any] = []
            for entry in in_flight:
                rem_out = entry["fut"]
                if isinstance(rem_out, Future):
                    rem_futs.append(rem_out)
                elif hasattr(rem_out, "block_until_ready"):
                    rem_jax.append(rem_out)
                for m_sid, _, _, _ in entry["members"]:
                    rem_st = slots[m_sid]
                    if rem_st is not None:
                        rem_st["job"] = None
            if rem_futs:
                cf_wait(rem_futs)
                for fut_r in rem_futs:
                    with suppress(Exception):
                        val_r = fut_r.result()
                        if hasattr(val_r, "block_until_ready"):
                            val_r.block_until_ready()
            for j_out in rem_jax:
                with suppress(Exception):
                    j_out.block_until_ready()
            self._live_slots = 0
