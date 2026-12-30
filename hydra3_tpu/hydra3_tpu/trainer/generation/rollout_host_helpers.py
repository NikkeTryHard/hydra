from __future__ import annotations

import time
from collections import deque
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..exposure_helpers import _assign_3opp_buckets_u8, _block_if_not_ready
from ..league_metrics_helpers import _put_one
from .state import GenerationState


def configure_rollout_host_helpers(self, ctx: GenerationState) -> None:
    def _wait_stage_slot_ready(cohort_idx: int, slot_bit: int) -> None:
        """Guarantee prior kImmutableZeroCopy H2D from this ring slot finished before overwrite."""

        if ctx.use_flat_raw_k:
            fut = ctx.raw_h2d_fut_slot[cohort_idx][slot_bit]
            if fut is not None:
                t_sw0 = time.perf_counter()
                dev_obj = fut.result()
                ctx.raw_h2d_fut_slot[cohort_idx][slot_bit] = None
                _block_if_not_ready(dev_obj)
                ctx.t_roll_host_stage_join_s += time.perf_counter() - t_sw0
            elif ctx.raw_h2d_dev_slot[cohort_idx][slot_bit] is not None:
                t_sw0 = time.perf_counter()
                _block_if_not_ready(ctx.raw_h2d_dev_slot[cohort_idx][slot_bit])
                ctx.raw_h2d_dev_slot[cohort_idx][slot_bit] = None
                ctx.t_roll_host_stage_join_s += time.perf_counter() - t_sw0
        elif len(ctx.raw_groups_c[cohort_idx]) >= 2:
            t_sw0 = time.perf_counter()
            _block_if_not_ready(ctx.raw_groups_c[cohort_idx][-2])
            ctx.t_roll_host_stage_join_s += time.perf_counter() - t_sw0

    ctx._wait_stage_slot_ready = _wait_stage_slot_ready

    def _stage_raw_tick(cohort_idx: int, v_c: dict[str, Any]) -> None:

        ctx._join_stage_cohort(cohort_idx)
        t_pos = ctx.stage_tick_c[cohort_idx]
        k_eff = ctx.K_stage if ctx.use_flat_raw_k else ctx.K
        k_slot = t_pos % k_eff
        p_idx = t_pos // k_eff
        slot_bit = (p_idx % ctx.n_raw_k_slots_per_c) if ctx.use_flat_raw_k else (p_idx & 1)
        if k_slot == 0:
            ctx._wait_stage_slot_ready(cohort_idx, slot_bit)
        ctx.stage_tick_c[cohort_idx] = t_pos + 1
        worker = self._stage_worker
        t_sub0 = time.perf_counter()
        if ctx.use_flat_raw_k:
            buf_slot = cohort_idx * ctx.n_raw_k_slots_per_c + slot_bit
            if ctx.raw_k_slot_views is not None:
                if worker is not None:
                    ctx.stage_fut_by_c[cohort_idx] = worker.submit(
                        ctx._stage_tick_bg_flat, cohort_idx, p_idx, buf_slot, k_slot, v_c
                    )
                else:
                    ctx._stage_tick_bg_flat(cohort_idx, p_idx, buf_slot, k_slot, v_c)
                ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_sub0
                return
            ctx.pool.stage_raw_tick(cohort_idx, buf_slot, k_slot, ctx.K_stage)
            if k_slot == ctx.K_stage - 1:
                raw_u32 = ctx.pool.get_raw_k_flat_u32(buf_slot)
                ctx._dispatch_raw_h2d_slot(cohort_idx, p_idx, raw_u32)
            ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_sub0
            return
        if worker is not None:
            ctx.stage_fut_by_c[cohort_idx] = worker.submit(
                ctx._stage_tick_bg_py, cohort_idx, p_idx, k_slot, v_c
            )
        else:
            ctx._stage_tick_bg_py(cohort_idx, p_idx, k_slot, v_c)
        ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_sub0

    ctx._stage_raw_tick = _stage_raw_tick

    def _try_pack_flat_part_3opp_host(
        cohort_idx: int,
        is_frz: np.ndarray,
        seat_slot_tick: np.ndarray,
        opp_slots_tick: np.ndarray,
        comb_dst: np.ndarray,
        *,
        stage_buf_slot: int = -1,
        stage_k_slot: int = 0,
        staged_flag: list[bool] | None = None,
        hero_gids_out: list[np.ndarray] | None = None,
    ) -> (
        tuple[
            Any,
            tuple[tuple[int, np.ndarray, int, int], ...],
            tuple[int, int, int],
        ]
        | None
    ):
        """Host-only 4-bucket flat packer + optional fused raw-K stage & straggler tail."""
        if not (ctx.use_flat_rollout_league and ctx.has_3opp_rollout_fn and ctx.has_flat_3opp_pack):
            return None
        n_hero_est = ctx.Bc - int(np.sum(is_frz))
        if n_hero_est > self._b_hero_3:
            return None
        B_h3 = self._b_hero_3
        B_o0, B_o1, B_o2 = self._b_opp_3_caps
        ordered = sorted(
            [
                (int(np.sum(is_frz & (seat_slot_tick == int(s_k)))), int(s_k))
                for s_k in opp_slots_tick
            ],
            reverse=True,
        )
        ordered = [(cnt, sk) for cnt, sk in ordered if cnt > 0]
        bucket_id_u8, strag_items, b_slots = _assign_3opp_buckets_u8(
            is_frz,
            seat_slot_tick,
            ordered,
            self._cohort_palette[cohort_idx],
            B_o0,
            B_o1,
            B_o2,
        )

        base_end = B_h3 + B_o0 + B_o1 + B_o2
        if strag_items:
            if not (
                (ctx.strag_scatter_fn is not None)
                and ctx.has_flat_eval_pack
                and (self._b_strag > 0)
            ):
                return None
            tail_cap = self._flat_league_total_rows - base_end
            strag_tot = 0
            for _sk, m_ex in strag_items:
                cnt_ex = int(np.sum(m_ex))
                if cnt_ex > self._b_strag:
                    return None
                strag_tot += cnt_ex
            if strag_tot > tail_cap:
                return None

        if ctx.use_split_flat_3opp:
            flat_bf16_u16, flat_tail_u32, counts4, overflow, gids0, *_gids_rest = (
                ctx.pool.pack_and_stage_flat_3opp_split(
                    cohort_idx,
                    bucket_id_u8,
                    B_h3,
                    B_o0,
                    B_o1,
                    B_o2,
                    stage_buf_slot=stage_buf_slot,
                    stage_k_slot=stage_k_slot,
                    stage_k_steps=ctx.K_stage if stage_buf_slot >= 0 else 0,
                    skip_belief_targets=ctx.can_lean_raw_k if stage_buf_slot >= 0 else False,
                    comb_out=comb_dst,
                )
            )
            if staged_flag is not None and stage_buf_slot >= 0:
                staged_flag[0] = True
            if overflow:
                return None
            c0_h = int(counts4[0])
            flat_payload_3: Any = (flat_bf16_u16.view(ctx.bf16_np_dtype), flat_tail_u32)
        elif ctx.has_cpp_fused_3opp:
            flat_u32, counts4, overflow, gids0, *_gids_rest = ctx.pool.pack_and_stage_flat_3opp_u32(
                cohort_idx,
                bucket_id_u8,
                B_h3,
                B_o0,
                B_o1,
                B_o2,
                stage_buf_slot=stage_buf_slot,
                stage_k_slot=stage_k_slot,
                stage_k_steps=ctx.K_stage if stage_buf_slot >= 0 else 0,
                skip_belief_targets=ctx.can_lean_raw_k if stage_buf_slot >= 0 else False,
                comb_out=comb_dst,
            )
            if staged_flag is not None and stage_buf_slot >= 0:
                staged_flag[0] = True
            if overflow:
                return None
            c0_h = int(counts4[0])
            flat_payload_3 = flat_u32
        else:
            flat_u32, counts4, overflow, gids0, gids1, gids2, gids3 = (
                ctx.pool.pack_rollout_step_flat_3opp_u32(
                    cohort_idx, bucket_id_u8, B_h3, B_o0, B_o1, B_o2
                )
            )
            if overflow:
                return None
            c0, c1, c2, c3 = (
                int(counts4[0]),
                int(counts4[1]),
                int(counts4[2]),
                int(counts4[3]),
            )
            c0_h = c0
            comb_dst.fill(0)
            off1 = B_h3
            off2 = off1 + B_o0
            off3 = off2 + B_o1
            if c0 > 0:
                comb_dst[gids0[:c0]] = ctx.ar_both[0:c0]
            if c1 > 0:
                comb_dst[gids1[:c1]] = ctx.ar_both[off1 : off1 + c1]
            if c2 > 0:
                comb_dst[gids2[:c2]] = ctx.ar_both[off2 : off2 + c2]
            if c3 > 0:
                comb_dst[gids3[:c3]] = ctx.ar_both[off3 : off3 + c3]
            flat_payload_3 = flat_u32

        if hero_gids_out is not None:
            hg_3 = np.full((B_h3,), ctx.Bc, dtype=np.int32)
            if c0_h > 0:
                hg_3[:c0_h] = gids0[:c0_h]
            hero_gids_out.append(hg_3)

        write_off = base_end
        copy_strag = len(strag_items) > 1
        strag_host: list[tuple[int, np.ndarray, int, int]] = []
        for sk, m_ex in strag_items:
            flat_s, ns_k, _, ovf_s, s_gids, _, _ = ctx.pool.pack_eval_step_flat_u32(
                cohort_idx, ctx.zeros_bc_bool, ~m_ex, self._b_strag, 0
            )
            ns_i = int(ns_k)
            if ovf_s or (write_off + ns_i) > self._flat_league_total_rows:
                return None
            if ns_i > 0:
                comb_dst[s_gids[:ns_i]] = ctx.ar_both[write_off : write_off + ns_i]
            flat_s_arr = np.array(flat_s, copy=True) if copy_strag else flat_s
            strag_host.append((sk, flat_s_arr, write_off, ns_i))
            write_off += ns_i

        return flat_payload_3, tuple(strag_host), b_slots

    ctx._try_pack_flat_part_3opp_host = _try_pack_flat_part_3opp_host

    def _try_pack_flat_part_multi_host(
        cohort_idx: int,
        is_frz: np.ndarray,
        seat_slot_tick: np.ndarray,
        opp_slots_tick: np.ndarray,
        comb_dst: np.ndarray,
        *,
        hero_gids_out: list[np.ndarray] | None = None,
    ) -> tuple[Any, tuple[tuple[int, np.ndarray, int, int], ...], int] | None:
        """Host-only packer for dominant opp slot + B_strag scatter packets (zero H2D)."""
        if not (
            ctx.use_flat_rollout_league
            and (ctx.strag_scatter_fn is not None)
            and ctx.has_flat_eval_pack
            and (self._b_strag > 0)
        ):
            return None
        slot_counts = [int(np.sum(is_frz & (seat_slot_tick == int(s_k)))) for s_k in opp_slots_tick]
        dom_pos = int(np.argmax(slot_counts))
        s_dom = int(opp_slots_tick[dom_pos])
        strag_slots: list[int] = []
        strag_tot = 0
        for i in range(opp_slots_tick.size):
            if i != dom_pos and slot_counts[i] > 0:
                if slot_counts[i] > self._b_strag:
                    return None
                strag_slots.append(int(opp_slots_tick[i]))
                strag_tot += slot_counts[i]
        n_frz_tot = slot_counts[dom_pos] + strag_tot
        n_hero_est = ctx.Bc - n_frz_tot
        if (
            (n_hero_est > self._b_hero)
            or (slot_counts[dom_pos] > self._b_opp)
            or (self._b_hero + n_frz_tot > self._flat_league_total_rows)
            or (not strag_slots)
        ):
            return None
        use_minor_dom = is_frz & (seat_slot_tick == s_dom)
        done_dom = is_frz & (seat_slot_tick != s_dom)
        flat_1, nm_1, nn_1, ovf_1, maj_gids_1, min_gids_1, _ = ctx.pool.pack_eval_step_flat_u32(
            cohort_idx, use_minor_dom, done_dom, self._b_hero, self._b_opp
        )
        nm_i = int(nm_1)
        nn_i = int(nn_1)
        if ovf_1 or (self._b_hero + nn_i + strag_tot) > self._flat_league_total_rows:
            return None
        comb_dst.fill(0)
        if nm_i > 0:
            comb_dst[maj_gids_1[:nm_i]] = ctx.ar_maj[:nm_i]
        if nn_i > 0:
            comb_dst[min_gids_1[:nn_i]] = ctx.ar_min[:nn_i]
        if hero_gids_out is not None:
            hg_m = np.full((self._b_hero,), ctx.Bc, dtype=np.int32)
            if nm_i > 0:
                hg_m[:nm_i] = maj_gids_1[:nm_i]
            hero_gids_out.append(hg_m)
        write_off = self._b_hero + nn_i
        copy_strag = len(strag_slots) > 1
        strag_host: list[tuple[int, np.ndarray, int, int]] = []
        for s_k in strag_slots:
            done_k = ~(is_frz & (seat_slot_tick == s_k))
            flat_s, ns_k, _, ovf_s, s_gids, _, _ = ctx.pool.pack_eval_step_flat_u32(
                cohort_idx, ctx.zeros_bc_bool, done_k, self._b_strag, 0
            )
            ns_i = int(ns_k)
            if ovf_s or (write_off + ns_i) > self._flat_league_total_rows:
                return None
            if ns_i > 0:
                comb_dst[s_gids[:ns_i]] = ctx.ar_both[write_off : write_off + ns_i]
            flat_s_arr = np.array(flat_s, copy=True) if copy_strag else flat_s
            strag_host.append((s_k, flat_s_arr, write_off, ns_i))
            write_off += ns_i
        flat_1_out: Any = (
            (flat_1[: ctx.s_tail_part].view(ctx.bf16_np_dtype), flat_1[ctx.s_tail_part :])
            if ctx.use_split_flat_1opp
            else flat_1
        )
        return flat_1_out, tuple(strag_host), s_dom

    ctx._try_pack_flat_part_multi_host = _try_pack_flat_part_multi_host
    ctx.boot_pkts = [None] * ctx.C
    ctx.boot_futs = [None] * ctx.C
    ctx.pkts_c = [[] for _ in range(ctx.C)]
    ctx.pkt_kinds_c = [[] for _ in range(ctx.C)]
    ctx.vgrp_req_c = [[] for _ in range(ctx.C)]
    ctx.tv_v_fill_pre_rollout = int(self._tv_ring.v_fill) if self._tv_ring is not None else 0

    def _join_tv_capture_cohort(cohort_idx: int) -> None:
        """Cohort-locked zero-race barrier before `step_and_encode(cohort_idx)` mutates `pool`."""

        fut = ctx.tv_cap_fut_c[cohort_idx]
        if fut is not None:
            ctx.tv_cap_fut_c[cohort_idx] = None
            t_tvj0 = time.perf_counter()
            fut.result()
            ctx.t_roll_host_tv_s += time.perf_counter() - t_tvj0

    ctx._join_tv_capture_cohort = _join_tv_capture_cohort
    ctx.ch_local_c = [[] for _ in range(ctx.C)]
    ctx.old_lp_c = [[] for _ in range(ctx.C)]
    ctx.hero_c = [[] for _ in range(ctx.C)]
    ctx.both_lp_c = [[] for _ in range(ctx.C)]
    ctx.si_recs_c = [[] for _ in range(ctx.C)]
    ctx.si_seg_spent_init_c = []
    ctx.K_si = self._resolve_si_chunk_k(ctx.K_stage) if self._use_single_interv else 1
    ctx.si_update_chunk_fn = (
        self._get_si_update_chunk_fn(ctx.K_si) if self._use_single_interv else None
    )
    ctx.si_start_idx_d = self._get_si_chunk_starts_d(ctx.K_si) if self._use_single_interv else None
    ctx.si_chunk_pending_q = deque()
    if self._use_single_interv:
        self._ensure_si_cohort_bufs()
        for _omp_loop_8 in range(ctx.C):
            ctx.c_si = _omp_loop_8
            if bool(np.any(self._si_pending_term_done[ctx.c_si])):
                ctx.td_prev_d = _put_one(
                    self._si_pending_term_done[ctx.c_si].copy(),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                self._si_state[ctx.c_si] = self._si_reset_tables_fn(
                    self._si_state[ctx.c_si], ctx.td_prev_d
                )
                self._si_pending_term_done[ctx.c_si].fill(False)
            self._si_state[ctx.c_si] = self._si_begin_segment_fn(self._si_state[ctx.c_si])
            ctx.si_seg_spent_init_c.append(self._si_state[ctx.c_si].seg_spent_at_start)
    ctx.cnt_call_opp = ctx.cnt_call_ch = ctx.cnt_riichi_opp = ctx.cnt_riichi_ch = 0
    ctx.cnt_win_leg = ctx.cnt_win_ch = ctx.cnt_ron = ctx.cnt_tsumo = ctx.cnt_kyoku = (
        ctx.cnt_games
    ) = 0
    ctx.cnt_hero_kyoku = ctx.cnt_hero_fuuro_kyoku = ctx.cnt_hero_riichi_decl = 0
    ctx.cnt_hero_wins = ctx.cnt_hero_dama_wins = ctx.cnt_hero_call_ch = 0
    ctx.cnt_hero_dealin = 0.0
    ctx.cnt_ev_trunc = 0
    ctx.tv_verified_this_gen = 0
    ctx.rng_was_typed = bool(jnp.issubdtype(ctx.state.rng_key.dtype, jax.dtypes.prng_key))
    ctx.rng_key_is_raw = bool(ctx.use_flat_rollout_any and ctx.rng_was_typed)
    ctx.rng_key = (
        jax.random.key_data(ctx.state.rng_key) if ctx.rng_key_is_raw else ctx.state.rng_key
    )

    def _rk_for_legacy() -> jax.Array:
        return jax.random.wrap_key_data(ctx.rng_key) if ctx.rng_key_is_raw else ctx.rng_key

    ctx._rk_for_legacy = _rk_for_legacy

    def _rk_from_legacy(nk: jax.Array) -> jax.Array:
        return jax.random.key_data(nk) if ctx.rng_key_is_raw else nk

    ctx._rk_from_legacy = _rk_from_legacy
    ctx.actor_inf = (
        self._with_actor_infer(ctx.state.actor, cache_kind="actor")
        if ctx.use_flat_rollout_any
        else None
    )
    ctx.actor_ro = self._with_actor_ro(ctx.state.actor, cache_kind="actor")
    ctx.opp_ro_gen_cache = {}
    if ctx.use_league and self._seat_opp_slot is not None:
        ctx.active_slots = set()
        for _omp_loop_9 in range(ctx.C):
            ctx.c = _omp_loop_9
            for _omp_loop_10 in np.unique(self._seat_opp_slot[ctx.c]).tolist():
                ctx.s = _omp_loop_10
                ctx.si = int(ctx.s)
                if (0 <= ctx.si < len(ctx.opp_list)) or (ctx.si in self._evicted_straggler_pool):
                    ctx.active_slots.add(ctx.si)
            for _omp_loop_11 in self._cohort_palette[ctx.c]:
                ctx.ps = _omp_loop_11
                ctx.psi = int(ctx.ps)
                if 0 <= ctx.psi < len(ctx.opp_list):
                    ctx.active_slots.add(ctx.psi)
        for _omp_loop_12 in ctx.active_slots:
            ctx.s_i = _omp_loop_12
            ctx.opp_ro_gen_cache[ctx.s_i] = self._get_opp_ro_any(ctx.s_i, ctx.opp_list)
            if ctx.use_flat_rollout_league:
                self._get_opp_infer_any(ctx.s_i, ctx.opp_list)
