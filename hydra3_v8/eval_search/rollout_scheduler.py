"""Wave scheduling, refill, and driver loop for Stage-2 rollout."""

from __future__ import annotations

from concurrent.futures import Future
from concurrent.futures import wait as wait_futures
from typing import Any

import numpy as np

from hydra3_v8.eval_search.host_waves import (
    _prep_ragged_wave_host,
    _prep_rect_wave_host,
    _StagedRaggedWaveHost,
    _StagedRectWaveHost,
)


class _RolloutSchedulerMixin:
    def _has_pending_waves(self) -> bool:
        return (
            (self.prefetched_wave is not None)
            or bool(self.pending_ragged)
            or bool(self.pending_rect)
        )

    def _kick_prefetch_next_wave(self) -> None:
        if self.prep_exec is None or self.prefetched_wave is not None:
            return
        if self.pending_ragged:
            pg_n, pcs_n, pmp_n, bucket_n, style_id_n = self.pending_ragged.popleft()
            self.ragged_wave_seq += 1
            seq_n = self.ragged_wave_seq
            self.prefetched_wave = (
                "ragged",
                self.prep_exec.submit(
                    _prep_ragged_wave_host,
                    pg_n,
                    pcs_n,
                    pmp_n,
                    bucket_n,
                    style_id_n,
                    seq_n,
                    last_worlds=self._last_worlds,
                    slots=self.slots,
                    dama_slot_mask=self.dama_slot_mask,
                    k_worlds=self.k_worlds,
                    base_s=self.base_s,
                ),
            )
        elif self.pending_rect:
            sub_idx_n, bucket_n, m_loc_n, style_id_n = self.pending_rect.popleft()
            self.prefetched_wave = (
                "rect",
                self.prep_exec.submit(
                    _prep_rect_wave_host,
                    sub_idx_n,
                    bucket_n,
                    m_loc_n,
                    style_id_n,
                    last_worlds=self._last_worlds,
                    slots=self.slots,
                    sl_m=self.sl_m,
                    dama_slot_mask=self.dama_slot_mask,
                    k_worlds=self.k_worlds,
                    base_s=self.base_s,
                ),
            )

    def _start_ragged_subwave(
        self, slot_id: int, pkt: _StagedRaggedWaveHost
    ) -> dict[str, Any] | None:
        n_active = int(
            self.sp.load_stage2_wave_ragged(
                slot_id,
                pkt.sb_list,
                pkt.w_sub,
                pkt.pair_root_idx,
                pkt.pair_cand_actions,
                world_valid=pkt.wv_sub,
                pair_max_ply=(
                    np.ascontiguousarray(pkt.pair_max_ply, dtype=np.int32)
                    if pkt.min_mp > 0
                    else None
                ),
                wave_seed=pkt.wave_seed,
                payoff=self.payoff,
                active_bucket=pkt.bucket,
            )
        )
        n_lanes = int(pkt.pair_g_global.size) * self.k_worlds
        sub_opp_p = (
            self.actor_params if pkt.style_id == 0 else self.style_actor_params[pkt.style_id - 1]
        )
        st: dict[str, Any] = {
            "is_ragged": True,
            "pair_g_global": pkt.pair_g_global,
            "pair_cand_slots": pkt.pair_cand_slots,
            "bucket": pkt.bucket,
            "style_id": pkt.style_id,
            "subwave_opp_params": sub_opp_p,
            "dama_lane": pkt.dama_lane,
            "has_dama": pkt.has_dama,
            "n_lanes": n_lanes,
            "n_active": n_active,
            "min_depth": pkt.min_mp,
            "depth_eff": pkt.depth_eff,
            "has_mixed_depth": pkt.has_mixed_depth,
            "ply": 0,
            "cleanup_ply": 0,
            "cleanup_nonhero_idx": None,
            "phase": "actor",
            "fut": None,
            "boot_open_idx": None,
            "vpub_rel_seat": None,
            "leaf_u": None,
            "open_f": None,
            "lat_f": None,
        }
        if n_active == 0 or pkt.depth_eff <= 0:
            if self._finish_to_boot_or_write(slot_id, st):
                return st
            return None
        st["fut"] = self._launch_actor(
            slot_id,
            pkt.bucket,
            n_lanes,
            pkt.dama_lane,
            ply=0,
            n_active=n_active,
            style_id=pkt.style_id,
            filter_paused=False,
            has_dama_hint=pkt.has_dama,
        )
        return st

    def _start_subwave(self, slot_id: int, pkt: _StagedRectWaveHost) -> dict[str, Any] | None:
        load_kw: dict[str, Any] = {
            "world_valid": pkt.wv_sub,
            "wave_seed": pkt.wave_seed,
            "payoff": self.payoff,
        }
        if self._load_wave_supports_active_bucket is not False:
            try:
                n_active = int(
                    self.sp.load_stage2_wave(
                        slot_id,
                        pkt.sb_list,
                        pkt.w_sub,
                        pkt.cands,
                        active_bucket=pkt.bucket,
                        **load_kw,
                    )
                )
                self._load_wave_supports_active_bucket = True
            except TypeError:
                self._load_wave_supports_active_bucket = False
                n_active = int(
                    self.sp.load_stage2_wave(slot_id, pkt.sb_list, pkt.w_sub, pkt.cands, **load_kw)
                )
        else:
            n_active = int(
                self.sp.load_stage2_wave(slot_id, pkt.sb_list, pkt.w_sub, pkt.cands, **load_kw)
            )
        n_lanes = int(pkt.sub_idx.size) * pkt.m_loc * self.k_worlds
        has_deep = (
            self.deep_mask is not None
            and int(self.deep_mask.shape[0]) == self.g_cnt
            and self.oo_depth > 0
            and bool(np.any(self.deep_mask[pkt.sub_idx]))
        )
        depth_eff = self.oo_depth if has_deep else int(self.rollout_depth)
        sub_opp_p = (
            self.actor_params if pkt.style_id == 0 else self.style_actor_params[pkt.style_id - 1]
        )
        st: dict[str, Any] = {
            "is_ragged": False,
            "sub_idx": pkt.sub_idx,
            "bucket": pkt.bucket,
            "m_sh": pkt.m_loc,
            "style_id": pkt.style_id,
            "subwave_opp_params": sub_opp_p,
            "cands": pkt.cands,
            "cand_slots": pkt.cand_slots,
            "dama_lane": pkt.dama_lane,
            "has_dama": pkt.has_dama,
            "n_lanes": n_lanes,
            "n_active": n_active,
            "min_depth": depth_eff,
            "depth_eff": depth_eff,
            "has_mixed_depth": False,
            "ply": 0,
            "cleanup_ply": 0,
            "cleanup_nonhero_idx": None,
            "phase": "actor",
            "fut": None,
            "boot_open_idx": None,
            "vpub_rel_seat": None,
            "leaf_u": None,
            "open_f": None,
            "lat_f": None,
        }
        if n_active == 0 or depth_eff <= 0:
            if self._finish_to_boot_or_write(slot_id, st):
                return st
            return None
        st["fut"] = self._launch_actor(
            slot_id,
            pkt.bucket,
            n_lanes,
            pkt.dama_lane,
            ply=0,
            n_active=n_active,
            style_id=pkt.style_id,
            has_dama_hint=pkt.has_dama,
        )
        return st

    def _refill_slots(self) -> None:
        while len(self.in_flight) < 2 and self._has_pending_waves():
            free_s = 0 if self.active_slots[0] is None else 1
            assert self.active_slots[free_s] is None
            if self.prefetched_wave is not None:
                w_kind, w_fut = self.prefetched_wave
                self.prefetched_wave = None
                pkt_ready = w_fut.result()
                self._kick_prefetch_next_wave()
                st_n = (
                    self._start_ragged_subwave(free_s, pkt_ready)
                    if w_kind == "ragged"
                    else self._start_subwave(free_s, pkt_ready)
                )
            elif self.pending_ragged:
                pg_n, pcs_n, pmp_n, bucket_n, style_id_n = self.pending_ragged.popleft()
                self.ragged_wave_seq += 1
                pkt_r = _prep_ragged_wave_host(
                    pg_n,
                    pcs_n,
                    pmp_n,
                    bucket_n,
                    style_id_n,
                    self.ragged_wave_seq,
                    last_worlds=self._last_worlds,
                    slots=self.slots,
                    dama_slot_mask=self.dama_slot_mask,
                    k_worlds=self.k_worlds,
                    base_s=self.base_s,
                )
                self._kick_prefetch_next_wave()
                st_n = self._start_ragged_subwave(free_s, pkt_r)
            else:
                sub_idx_n, bucket_n, m_loc_n, style_id_n = self.pending_rect.popleft()
                pkt_q = _prep_rect_wave_host(
                    sub_idx_n,
                    bucket_n,
                    m_loc_n,
                    style_id_n,
                    last_worlds=self._last_worlds,
                    slots=self.slots,
                    sl_m=self.sl_m,
                    dama_slot_mask=self.dama_slot_mask,
                    k_worlds=self.k_worlds,
                    base_s=self.base_s,
                )
                self._kick_prefetch_next_wave()
                st_n = self._start_subwave(free_s, pkt_q)
            if st_n is not None:
                self.active_slots[free_s] = st_n
                self.in_flight.append(free_s)
        self._kick_prefetch_next_wave()

    def _drain_pending_h2d_futs(self) -> None:
        if self.prefetched_wave is not None:
            _, p_fut = self.prefetched_wave
            self.prefetched_wave = None
            wait_futures((p_fut,))
        for st_rem in self.active_slots:
            if st_rem is None:
                continue
            f_obj = st_rem.get("fut")
            if isinstance(f_obj, Future):
                wait_futures((f_obj,))
            elif isinstance(f_obj, tuple) and len(f_obj) == 2:
                tag_r, pay_r = f_obj
                if tag_r == "single" and isinstance(pay_r, Future):
                    wait_futures((pay_r,))
                elif tag_r in ("indexed", "multi") and isinstance(pay_r, tuple) and len(pay_r) == 2:
                    sub_f = pay_r[1]
                    if isinstance(sub_f, Future):
                        wait_futures((sub_f,))
                    elif isinstance(sub_f, list):
                        live_f = tuple(x for x in sub_f if isinstance(x, Future))
                        if live_f:
                            wait_futures(live_f)

    def run(self) -> dict[str, np.ndarray]:
        import jax

        try:
            self._refill_slots()
            while self.in_flight:
                slot_id = self.in_flight.popleft()
                st = self.active_slots[slot_id]
                assert st is not None
                if st["phase"] == "actor":
                    n_lanes = int(st["n_lanes"])
                    acts_full = self._collect_actor_acts(st["fut"], n_lanes)
                    st["fut"] = None
                    n_active = int(
                        self.sp.step_wave(
                            slot_id,
                            acts_full,
                            actions_are_cand_idx=True,
                            payoff=self.payoff,
                        )
                    )
                    st["n_active"] = n_active
                    next_ply = int(st["ply"]) + 1
                    st["ply"] = next_ply
                    has_mixed = bool(st.get("has_mixed_depth", False))
                    filter_paused = has_mixed and (next_ply >= int(st.get("min_depth", 0)))
                    if filter_paused:
                        if self.count_steppable_fn is not None:
                            n_steppable = int(self.count_steppable_fn(slot_id))
                        else:
                            sv_s = self.sp.get_slot_views(slot_id)
                            n_steppable = int(np.sum(self._get_steppable_mask(sv_s, n_lanes, True)))
                    else:
                        n_steppable = n_active
                    if next_ply < int(st["depth_eff"]) and n_steppable > 0:
                        st["fut"] = self._launch_actor(
                            slot_id,
                            int(st["bucket"]),
                            n_lanes,
                            st["dama_lane"],
                            ply=next_ply,
                            n_active=n_steppable,
                            style_id=int(st["style_id"]),
                            filter_paused=filter_paused,
                            has_dama_hint=bool(st.get("has_dama", False)),
                        )
                        self.in_flight.append(slot_id)
                    elif self._finish_to_boot_or_write(slot_id, st):
                        self.in_flight.append(slot_id)
                    else:
                        self.active_slots[slot_id] = None
                        self._refill_slots()
                elif st["phase"] == "cleanup":
                    n_lanes = int(st["n_lanes"])
                    acts_c = self._collect_actor_acts(st["fut"], n_lanes)
                    st["fut"] = None
                    st["cleanup_nonhero_idx"] = None
                    if self._step_wave_supports_skip_hero is not False:
                        try:
                            self.sp.step_wave(
                                slot_id,
                                acts_c,
                                actions_are_cand_idx=True,
                                payoff=self.payoff,
                                skip_hero_turn=True,
                            )
                            self._step_wave_supports_skip_hero = True
                        except TypeError:
                            self._step_wave_supports_skip_hero = False
                    st["cleanup_ply"] = int(st.get("cleanup_ply", 0)) + 1
                    if self._launch_vpub_cleanup_or_eval(slot_id, st):
                        self.in_flight.append(slot_id)
                    else:
                        self.active_slots[slot_id] = None
                        self._refill_slots()
                elif st["phase"] == "vpub":
                    u4_seats = np.asarray(
                        jax.device_get(self._resolve_fut(st["fut"])), dtype=np.float32
                    )
                    st["fut"] = None
                    # Refill slot & kick next wave H2D+TPU BEFORE host leaf scatter.
                    self.active_slots[slot_id] = None
                    self._refill_slots()
                    open_idx = st["boot_open_idx"]
                    rel_seat_vp = st["vpub_rel_seat"]
                    leaf_u = st["leaf_u"]
                    n_o = int(open_idx.size)
                    leaf_u[open_idx] = u4_seats[np.arange(n_o, dtype=np.int32), rel_seat_vp]
                    self._scatter_leaf(st, leaf_u, st["lat_f"])
                else:
                    boot_full = np.asarray(
                        jax.device_get(self._resolve_fut(st["fut"])), dtype=np.float32
                    )
                    st["fut"] = None
                    # Refill slot & kick next wave H2D+TPU BEFORE host leaf scatter.
                    self.active_slots[slot_id] = None
                    self._refill_slots()
                    boot_open_idx = st.get("boot_open_idx")
                    if boot_open_idx is not None:
                        leaf_u = st["leaf_u"]
                        leaf_u[boot_open_idx] = boot_full[: int(boot_open_idx.size)]
                    else:
                        leaf_u = np.where(
                            st["open_f"], boot_full[: int(st["n_lanes"])], st["leaf_u"]
                        )
                    self._scatter_leaf(st, leaf_u, st["lat_f"])
        finally:
            self._drain_pending_h2d_futs()
        return {"u_leaf": self.u_leaf, "leaf_latched": self.leaf_latched}
