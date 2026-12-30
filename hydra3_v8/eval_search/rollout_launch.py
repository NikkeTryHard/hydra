"""Actor launch helpers for Stage-2 rollout waves."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import numpy as np

from hydra3_v8.eval_search.host_waves import (
    _slice_flat_pub_actor_views,
)
from hydra3_v8.eval_search.planning import _pick_s2_bucket, _prefetch_d2h


class _RolloutLaunchMixin:
    def _should_overlap_h2d(self) -> bool:
        return (self.h2d_exec is not None) and (
            (len(self.in_flight) > 0) or self._has_pending_waves()
        )

    def _resolve_fut(self, obj: Any) -> Any:
        return obj.result() if isinstance(obj, Future) else obj

    def _submit_or_run(self, fn: Callable[[], Any]) -> Any:
        if self._should_overlap_h2d():
            assert self.h2d_exec is not None
            return self.h2d_exec.submit(fn)
        return fn()

    def _make_flat_actor_runner(
        self,
        flat_fn: Callable[..., Any],
        params_obj: Any,
        bucket: int,
        flat_np: np.ndarray,
        ban_rii: np.ndarray | None,
    ) -> Callable[[], Any]:
        import jax

        pub_spec = self._stage2_pub_split_specs.get(bucket)
        if pub_spec is not None:
            assert self.bf16_dtype is not None
            views = _slice_flat_pub_actor_views(flat_np, pub_spec, self.bf16_dtype)
            if ban_rii is None:
                ban_d = self._get_zeros_ban_dev(bucket)

                def _run_split_noban() -> Any:
                    dev_v = jax.device_put(views, self.sharding)
                    fut = flat_fn(params_obj, ban_d, *dev_v)
                    _prefetch_d2h(fut)
                    return fut

                return _run_split_noban
            ban_np = np.ascontiguousarray(ban_rii, dtype=np.bool_)

            def _run_split_ban() -> Any:
                dev_all = jax.device_put((*views, ban_np), self.sharding)
                fut = flat_fn(params_obj, dev_all[-1], *dev_all[:-1])
                _prefetch_d2h(fut)
                return fut

            return _run_split_ban
        if ban_rii is None:
            ban_d = self._get_zeros_ban_dev(bucket)

            def _run_legacy_noban() -> Any:
                flat_d = jax.device_put(flat_np, self.sharding)
                fut = flat_fn(params_obj, flat_d, ban_d)
                _prefetch_d2h(fut)
                return fut

            return _run_legacy_noban
        ban_np = np.ascontiguousarray(ban_rii, dtype=np.bool_)

        def _run_legacy_ban() -> Any:
            flat_d, ban_d = jax.device_put((flat_np, ban_np), self.sharding)
            fut = flat_fn(params_obj, flat_d, ban_d)
            _prefetch_d2h(fut)
            return fut

        return _run_legacy_ban

    def _prep_single_style_actor_call(
        self,
        slot_id: int,
        bucket: int,
        params_obj: Any,
        lane_idx: np.ndarray | None = None,
        *,
        ban_rii: np.ndarray | None = None,
        copy_buf: bool = False,
    ) -> Callable[[], Any]:
        import jax

        flat_fn = self.stage2_actor_flat_jits.get(bucket)
        if lane_idx is not None:
            if flat_fn is not None and self.has_pack_pub_idx:
                flat_u32 = self.sp.pack_slot_flat_pub_indexed_u32(slot_id, lane_idx, bucket)
                flat_np = np.array(flat_u32, copy=True) if copy_buf else np.asarray(flat_u32)
                return self._make_flat_actor_runner(flat_fn, params_obj, bucket, flat_np, ban_rii)
            sv = self.sp.get_slot_views(slot_id)
            n_s = int(lane_idx.size)
            pad_idx = (
                np.concatenate([lane_idx, np.zeros((bucket - n_s,), dtype=np.int32)])
                if n_s < bucket
                else lane_idx
            )
            has_sv_v73 = ("tok_ext_u16" in sv) and ("cand_feat_u16" in sv)
            if ban_rii is None:
                s2_raw_i: tuple[np.ndarray, ...] = (
                    np.asarray(sv["tok_pub_u16"])[pad_idx],
                    np.asarray(sv["events_u32"])[pad_idx],
                    np.asarray(sv["event_lens"], dtype=np.int32)[pad_idx],
                    np.asarray(sv["desc_bk"])[pad_idx],
                    np.maximum(np.asarray(sv["legal_counts"], dtype=np.int32)[pad_idx], 1),
                )
                if has_sv_v73:
                    s2_raw_i = s2_raw_i + (
                        np.asarray(sv["tok_ext_u16"])[pad_idx],
                        np.asarray(sv["cand_feat_u16"])[pad_idx],
                    )
                ban_d = self._get_zeros_ban_dev(bucket)

                def _run_idx_sv_noban() -> Any:
                    s2_dev_i = jax.device_put(s2_raw_i, self.sharding)
                    fut = (
                        self.stage2_actor_fn(
                            params_obj, *s2_dev_i[:5], ban_d, s2_dev_i[5], s2_dev_i[6]
                        )
                        if has_sv_v73
                        else self.stage2_actor_fn(params_obj, *s2_dev_i, ban_d)
                    )
                    _prefetch_d2h(fut)
                    return fut

                return _run_idx_sv_noban
            s2_raw_ib: tuple[np.ndarray, ...] = (
                np.asarray(sv["tok_pub_u16"])[pad_idx],
                np.asarray(sv["events_u32"])[pad_idx],
                np.asarray(sv["event_lens"], dtype=np.int32)[pad_idx],
                np.asarray(sv["desc_bk"])[pad_idx],
                np.maximum(np.asarray(sv["legal_counts"], dtype=np.int32)[pad_idx], 1),
                np.ascontiguousarray(ban_rii, dtype=np.bool_),
            )
            if has_sv_v73:
                s2_raw_ib = s2_raw_ib + (
                    np.asarray(sv["tok_ext_u16"])[pad_idx],
                    np.asarray(sv["cand_feat_u16"])[pad_idx],
                )

            def _run_idx_sv_ban() -> Any:
                s2_dev_ib = jax.device_put(s2_raw_ib, self.sharding)
                fut = self.stage2_actor_fn(params_obj, *s2_dev_ib)
                _prefetch_d2h(fut)
                return fut

            return _run_idx_sv_ban

        if flat_fn is not None and self.has_pack_pub:
            flat_u32 = self.sp.pack_slot_flat_pub_u32(slot_id, bucket)
            flat_np = np.array(flat_u32, copy=True) if copy_buf else np.asarray(flat_u32)
            return self._make_flat_actor_runner(flat_fn, params_obj, bucket, flat_np, ban_rii)
        sv = self.sp.get_slot_views(slot_id)
        if flat_fn is not None and bucket == self.sp_batch_size and "flat_pub_u32" in sv:
            flat_np = (
                np.array(sv["flat_pub_u32"], copy=True)
                if copy_buf
                else np.asarray(sv["flat_pub_u32"])
            )
            return self._make_flat_actor_runner(flat_fn, params_obj, bucket, flat_np, ban_rii)
        has_sv_v73 = ("tok_ext_u16" in sv) and ("cand_feat_u16" in sv)
        if ban_rii is None:
            s2_raw_c: tuple[np.ndarray, ...] = (
                np.asarray(sv["tok_pub_u16"][:bucket]),
                np.asarray(sv["events_u32"][:bucket]),
                np.asarray(sv["event_lens"][:bucket], dtype=np.int32),
                np.asarray(sv["desc_bk"][:bucket]),
                np.asarray(sv["legal_counts"][:bucket], dtype=np.int32),
            )
            if has_sv_v73:
                s2_raw_c = s2_raw_c + (
                    np.asarray(sv["tok_ext_u16"][:bucket]),
                    np.asarray(sv["cand_feat_u16"][:bucket]),
                )
            ban_d = self._get_zeros_ban_dev(bucket)

            def _run_c_sv_noban() -> Any:
                s2_dev_c = jax.device_put(s2_raw_c, self.sharding)
                fut = (
                    self.stage2_actor_fn(params_obj, *s2_dev_c[:5], ban_d, s2_dev_c[5], s2_dev_c[6])
                    if has_sv_v73
                    else self.stage2_actor_fn(params_obj, *s2_dev_c, ban_d)
                )
                _prefetch_d2h(fut)
                return fut

            return _run_c_sv_noban
        s2_raw_cb: tuple[np.ndarray, ...] = (
            np.asarray(sv["tok_pub_u16"][:bucket]),
            np.asarray(sv["events_u32"][:bucket]),
            np.asarray(sv["event_lens"][:bucket], dtype=np.int32),
            np.asarray(sv["desc_bk"][:bucket]),
            np.asarray(sv["legal_counts"][:bucket], dtype=np.int32),
            np.ascontiguousarray(ban_rii, dtype=np.bool_),
        )
        if has_sv_v73:
            s2_raw_cb = s2_raw_cb + (
                np.asarray(sv["tok_ext_u16"][:bucket]),
                np.asarray(sv["cand_feat_u16"][:bucket]),
            )

        def _run_c_sv_ban() -> Any:
            s2_dev_cb = jax.device_put(s2_raw_cb, self.sharding)
            fut = self.stage2_actor_fn(params_obj, *s2_dev_cb)
            _prefetch_d2h(fut)
            return fut

        return _run_c_sv_ban

    def _launch_single_style_actor(
        self,
        slot_id: int,
        bucket: int,
        params_obj: Any,
        lane_idx: np.ndarray | None = None,
        *,
        ban_rii: np.ndarray | None = None,
        copy_buf: bool = False,
    ) -> Any:
        runner = self._prep_single_style_actor_call(
            slot_id,
            bucket,
            params_obj,
            lane_idx,
            ban_rii=ban_rii,
            copy_buf=copy_buf,
        )
        return self._submit_or_run(runner)

    def _launch_multi_actor_jobs(
        self,
        slot_id: int,
        sub_specs: list[tuple[np.ndarray, int, Any, np.ndarray | None]],
    ) -> tuple[str, Any]:
        if not sub_specs:
            return ("multi", ([], []))
        # Guard same-slot indexed bucket cache reuse across multiple style sub-batches.
        future_buckets: list[set[int]] = [set() for _ in sub_specs]
        seen_after: set[int] = set()
        for idx_s in range(len(sub_specs) - 1, -1, -1):
            future_buckets[idx_s] = set(seen_after)
            seen_after.add(sub_specs[idx_s][1])
        overlap_each = (self.h2d_exec is not None) and (
            len(sub_specs) > 1 or self._should_overlap_h2d()
        )
        sub_ls: list[np.ndarray] = []
        handles: list[Any] = []
        for idx_s, (sub_l, b_s, p_obj, ban_ws) in enumerate(sub_specs):
            need_cp = (self._is_cpu_platform and len(sub_specs) > 1) or (
                b_s in future_buckets[idx_s]
            )
            sub_ls.append(sub_l)
            runner = self._prep_single_style_actor_call(
                slot_id, b_s, p_obj, sub_l, ban_rii=ban_ws, copy_buf=need_cp
            )
            if overlap_each:
                assert self.h2d_exec is not None
                handles.append(self.h2d_exec.submit(runner))
            else:
                handles.append(runner())
        return ("multi", (sub_ls, handles))

    def _get_steppable_mask(
        self, sv: dict[str, Any], n_lanes: int, filter_paused: bool
    ) -> np.ndarray:
        act_m = np.asarray(sv["active"][:n_lanes]) > 0
        if filter_paused and "max_ply" in sv and "ply_done" in sv:
            mp_a = np.asarray(sv["max_ply"][:n_lanes], dtype=np.int32)
            pd_a = np.asarray(sv["ply_done"][:n_lanes], dtype=np.int32)
            act_m = act_m & ((mp_a <= 0) | (pd_a < mp_a))
        return act_m

    def _launch_actor(
        self,
        slot_id: int,
        bucket: int,
        n_lanes: int,
        dama_lane: np.ndarray,
        *,
        ply: int = 0,
        n_active: int = -1,
        style_id: int = 0,
        filter_paused: bool = False,
        has_dama_hint: bool | None = None,
    ) -> Any:
        has_dama = bool(np.any(dama_lane)) if has_dama_hint is None else bool(has_dama_hint)
        if self.kw_style_map is None and (style_id == 0 or self.use_all_seats_root_style):
            single_p = self.actor_params if style_id == 0 else self.style_actor_params[style_id - 1]
            # H6 + Fix #2: Compact active lanes for ply >= 3 when open lanes fit a smaller
            # bucket, and always filter out paused lanes (ply_done >= max_ply) when mixed
            # depths are active so normal roots are never redundantly fed to the actor.
            if filter_paused or (self.compact_active_lanes and ply >= 3):
                if n_active == 0:
                    return ("empty", np.zeros((n_lanes,), dtype=np.int32))
                b_cand = _pick_s2_bucket(n_active, self.s2_buckets) if n_active > 0 else bucket
                if filter_paused or b_cand < bucket:
                    sv = self.sp.get_slot_views(slot_id)
                    act_m = self._get_steppable_mask(sv, n_lanes, filter_paused)
                    active_idx = np.flatnonzero(act_m).astype(np.int32)
                    if active_idx.size == 0:
                        return ("empty", np.zeros((n_lanes,), dtype=np.int32))
                    b_new = _pick_s2_bucket(int(active_idx.size), self.s2_buckets)
                    if (filter_paused and int(active_idx.size) < n_lanes) or b_new < bucket:
                        ban_sub: np.ndarray | None = None
                        if has_dama:
                            r_seat = np.asarray(sv["root_seat"], dtype=np.int32)[active_idx]
                            a_seat = np.asarray(sv["actor_seat"], dtype=np.int32)[active_idx]
                            m_ban = dama_lane[active_idx] & (a_seat == r_seat)
                            if bool(np.any(m_ban)):
                                ban_sub = np.zeros((b_new,), dtype=np.bool_)
                                ban_sub[: int(active_idx.size)] = m_ban
                        return (
                            "indexed",
                            (
                                active_idx,
                                self._launch_single_style_actor(
                                    slot_id,
                                    b_new,
                                    single_p,
                                    active_idx,
                                    ban_rii=ban_sub,
                                ),
                            ),
                        )
            ban_full: np.ndarray | None = None
            if has_dama:
                sv = self.sp.get_slot_views(slot_id)
                r_seat = np.asarray(sv["root_seat"][:n_lanes], dtype=np.int32)
                a_seat = np.asarray(sv["actor_seat"][:n_lanes], dtype=np.int32)
                m_ban = dama_lane & (a_seat == r_seat)
                if bool(np.any(m_ban)):
                    ban_full = np.zeros((bucket,), dtype=np.bool_)
                    ban_full[:n_lanes] = m_ban
            return (
                "single",
                self._launch_single_style_actor(slot_id, bucket, single_p, ban_rii=ban_full),
            )
        if self.kw_style_map is None and style_id > 0:
            # PathB-P0-3 root-style mode (style_id > 0): Hero uses actor_params, Opponents use
            # single style_actor_params[style_id - 1] (at most 2 compact buckets + bundled D2H).
            opp_params = self.style_actor_params[style_id - 1]
            sv = self.sp.get_slot_views(slot_id)
            act_m = self._get_steppable_mask(sv, n_lanes, filter_paused)
            act_lanes = np.flatnonzero(act_m).astype(np.int32)
            if act_lanes.size == 0:
                return ("empty", np.zeros((n_lanes,), dtype=np.int32))
            r_seat = np.asarray(sv["root_seat"], dtype=np.int32)[act_lanes]
            a_seat = np.asarray(sv["actor_seat"], dtype=np.int32)[act_lanes]
            is_opp = a_seat != r_seat
            hero_l = act_lanes[~is_opp]
            opp_l = act_lanes[is_opp]
            if (
                hero_l.size == 0
                and opp_l.size == n_lanes
                and (
                    not self.compact_active_lanes
                    or _pick_s2_bucket(int(opp_l.size), self.s2_buckets) == bucket
                )
            ):
                return (
                    "single",
                    self._launch_single_style_actor(
                        slot_id,
                        bucket,
                        opp_params,
                        ban_rii=None,
                    ),
                )
            sub_specs_r: list[tuple[np.ndarray, int, Any, np.ndarray | None]] = []
            if hero_l.size > 0:
                b_h = _pick_s2_bucket(int(hero_l.size), self.s2_buckets)
                ban_h: np.ndarray | None = None
                if has_dama and bool(np.any(dama_lane[hero_l])):
                    ban_h = np.zeros((b_h,), dtype=np.bool_)
                    ban_h[: int(hero_l.size)] = dama_lane[hero_l]
                sub_specs_r.append((hero_l, b_h, self.actor_params, ban_h))
            if opp_l.size > 0:
                b_o = _pick_s2_bucket(int(opp_l.size), self.s2_buckets)
                sub_specs_r.append((opp_l, b_o, opp_params, None))
            return self._launch_multi_actor_jobs(slot_id, sub_specs_r)

        assert self.kw_style_map is not None
        sv = self.sp.get_slot_views(slot_id)
        act_m = self._get_steppable_mask(sv, n_lanes, filter_paused)
        act_lanes = np.flatnonzero(act_m).astype(np.int32)
        if act_lanes.size == 0:
            return ("empty", np.zeros((n_lanes,), dtype=np.int32))
        r_seat = np.asarray(sv["root_seat"], dtype=np.int32)[act_lanes]
        a_seat = np.asarray(sv["actor_seat"], dtype=np.int32)[act_lanes]
        is_opp = a_seat != r_seat
        lane_style = np.where(is_opp, self.kw_style_map[act_lanes % self.k_worlds], 0)
        ban_act = (dama_lane[act_lanes] & (~is_opp)) if has_dama else None
        sub_specs_w: list[tuple[np.ndarray, int, Any, np.ndarray | None]] = []
        all_params = [self.actor_params, *self.style_actor_params]
        for s_id, p_obj in enumerate(all_params):
            sel_m = lane_style == s_id
            sub_l = act_lanes[sel_m]
            if sub_l.size == 0:
                continue
            b_s = _pick_s2_bucket(int(sub_l.size), self.s2_buckets)
            ban_ws: np.ndarray | None = None
            if ban_act is not None and s_id == 0 and bool(np.any(ban_act[sel_m])):
                ban_ws = np.zeros((b_s,), dtype=np.bool_)
                ban_ws[: int(sub_l.size)] = ban_act[sel_m]
            sub_specs_w.append((sub_l, b_s, p_obj, ban_ws))
        return self._launch_multi_actor_jobs(slot_id, sub_specs_w)

    def _collect_actor_acts(self, fut_obj: Any, n_lanes: int) -> np.ndarray:
        import jax

        tag, payload = fut_obj
        if tag == "single":
            return np.asarray(jax.device_get(self._resolve_fut(payload)), dtype=np.int32)[:n_lanes]
        if tag == "empty":
            return np.asarray(payload, dtype=np.int32)
        if tag == "indexed":
            active_idx, fut_i = payload
            acts = np.zeros((n_lanes,), dtype=np.int32)
            got = np.asarray(jax.device_get(self._resolve_fut(fut_i)), dtype=np.int32)
            acts[active_idx] = got[: int(active_idx.size)]
            return acts
        acts = np.zeros((n_lanes,), dtype=np.int32)
        sub_ls, futs_obj = payload
        if sub_ls:
            if isinstance(futs_obj, list):
                tpu_futs = [self._resolve_fut(f_item) for f_item in futs_obj]
            else:
                tpu_futs = self._resolve_fut(futs_obj)
            got_list = jax.device_get(tpu_futs)
            for sub_l, got in zip(sub_ls, got_list):
                acts[sub_l] = np.asarray(got, dtype=np.int32)[: int(sub_l.size)]
        return acts
