from __future__ import annotations

import time
from collections import deque
from concurrent.futures import Future
from typing import Any

import jax
import numpy as np

from ...eval_tpu import _flat_slice_max_events
from ...tpu_buffers import _SlotFuture
from ..constants_sampling import SingleIntervStepRec
from ..exposure_helpers import _active_opp_slots_tick
from ..league_metrics_helpers import _put_one, _put_tuple
from ..raw_unpack_k_views import _flat_raw_k_v73_bf16_bounds
from .state import GenerationState


def configure_rollout_pipeline(self, ctx: GenerationState) -> None:
    if ctx.use_donated_raw1_ring:
        assert ctx.eff_raw1_slices is not None
        ctx.keep_priv_in_ring = not (
            self._can_skip_crit_slab_pure_tv
            and (not self._use_reading_target)
            and (ctx.tv_v_fill_pre_rollout >= self._tv_min_fill)
        )
        ctx.ring_has_ext, _, _, ctx.ring_has_cf, _, _ = _flat_raw_k_v73_bf16_bounds(
            ctx.eff_raw1_slices, ctx.Bc
        )
        ctx.ring_max_ev = _flat_slice_max_events(ctx.eff_raw1_slices, self._wire_version)
        ctx.alloc_raw1_ring_fn = self._get_alloc_raw1_ring_fn(
            packed_tok_pub=self._packed_tok_pub,
            keep_priv_extra=ctx.keep_priv_in_ring,
            has_ext=ctx.ring_has_ext,
            has_cf=ctx.ring_has_cf,
            max_ev=ctx.ring_max_ev,
        )
        ctx.ring_state = list(ctx.alloc_raw1_ring_fn())
        ctx.pack_store_raw1_k_fn = self._get_pack_store_raw1_k_fn(
            ctx.eff_raw1_slices, keep_priv_extra=ctx.keep_priv_in_ring
        )
        ctx.grp_starts_d = self._get_grp_starts_d(ctx.n_grp_total)
        ctx.pipe_privq_fn = self._get_pipe_privq_group_fn("pkt_group", k_pipe=ctx.K)
        ctx.pipe_actor_ema_fn = (
            self._get_pipe_actor_ema_group_fn("pkt_group", k_pipe=ctx.K)
            if ctx.pipe_actor_ema_on
            else None
        )
    else:
        ctx.pipe_privq_fn = (
            self._get_pipe_privq_group_fn(ctx.pipe_mode, slices=ctx.pipe_slices, k_pipe=ctx.K_pipe)
            if ctx.can_pipeline_sweeps
            else None
        )
        ctx.pipe_actor_ema_fn = (
            self._get_pipe_actor_ema_group_fn(
                ctx.pipe_mode, slices=ctx.pipe_slices, k_pipe=ctx.K_pipe
            )
            if ctx.pipe_actor_ema_on
            else None
        )
    ctx.pipe_v_res_c = (
        [[None] * ctx.n_pipe_c for _ in range(ctx.C)] if ctx.can_pipeline_sweeps else []
    )
    ctx.pipe_ema_res_c = (
        [[None] * ctx.n_pipe_c for _ in range(ctx.C)] if ctx.pipe_actor_ema_on else []
    )
    ctx.pipe_all_futs = []
    ctx.pipe_pending_q = deque()
    ctx.unpart_pending_q = deque()
    ctx.n_pipe_tasks_per_cycle = (
        ctx.C if ctx.use_donated_raw1_ring else ((2 if ctx.pipe_actor_ema_on else 1) * ctx.C)
    )
    ctx.pipe_ct_stride = max(1, (ctx.K_pipe * ctx.C) // max(1, ctx.n_pipe_tasks_per_cycle))
    ctx.pipe_pops_per_ct = max(
        1,
        (ctx.n_pipe_tasks_per_cycle + max(1, ctx.K_pipe * ctx.C) - 1) // max(1, ctx.K_pipe * ctx.C),
    )
    ctx.pipe_ct_since_pop = ctx.pipe_ct_stride

    def _run_unpart_lp_chunk(
        c_idx: int,
        p_idx: int,
        lp_chunk: tuple[jax.Array, ...],
        cs_chunk_np: np.ndarray,
        req_roll_seq: int = 0,
    ) -> None:
        assert ctx.unpart_lp_chunk_fn is not None
        cs_d = _put_one(cs_chunk_np, self._sharding, is_cpu=ctx.is_cpu_dev)
        ctx._wait_roll_seq(req_roll_seq)
        ctx.old_lp_chunks_c[c_idx][p_idx] = ctx.unpart_lp_chunk_fn(lp_chunk, cs_d)

    ctx._run_unpart_lp_chunk = _run_unpart_lp_chunk

    def _run_pipe_task(
        kind: str,
        c_idx: int,
        g_idx: int,
        payload_in: Any,
        extra_np: np.ndarray | None,
        lp_chunk: tuple[jax.Array, ...] | None = None,
        cs_chunk_np: np.ndarray | None = None,
        req_roll_seq: int = 0,
    ) -> None:
        # Read packed EMA weights dynamically from ctx instead of binding them as default
        # arguments so critic_setup's ctx.privq_ema_ro/ctx.actor_ema_ro clears release HBM
        # immediately; _pipe_exec is joined inside run_rollout_loop before critic_setup runs.
        payload = (
            payload_in.result() if isinstance(payload_in, (Future, _SlotFuture)) else payload_in
        )
        payload_in = None
        if kind == "pack_and_pipe":
            assert ctx.pack_store_raw1_k_fn is not None and ctx.pipe_privq_fn is not None
            prof_d = (
                _put_one(extra_np, self._sharding, is_cpu=ctx.is_cpu_dev)
                if extra_np is not None
                else None
            )
            bf_k, tail_k, ch_k, old_k = payload
            payload = None
            ctx._wait_roll_seq(req_roll_seq)
            pk_r, ch_r, old_r = ctx.ring_state[0], ctx.ring_state[1], ctx.ring_state[2]
            ctx.ring_state[0] = ctx.ring_state[1] = ctx.ring_state[2] = None
            pk_r, ch_r, old_r, pkt_grp, priv_grp = ctx.pack_store_raw1_k_fn(
                pk_r,
                ch_r,
                old_r,
                bf_k,
                tail_k,
                ch_k,
                old_k,
                ctx.grp_starts_d[c_idx * ctx.n_pipe_c + g_idx],
            )
            ctx.ring_state[0], ctx.ring_state[1], ctx.ring_state[2] = pk_r, ch_r, old_r
            del pk_r, ch_r, old_r, bf_k, tail_k, ch_k, old_k
            ctx.pipe_v_res_c[c_idx][g_idx] = ctx.pipe_privq_fn(
                ctx.privq_ema_ro, pkt_grp, priv_grp, prof_d
            )
            del priv_grp
            if ctx.pipe_actor_ema_on:
                assert ctx.pipe_actor_ema_fn is not None
                ctx.pipe_ema_res_c[c_idx][g_idx] = ctx.pipe_actor_ema_fn(
                    ctx.actor_ema_ro, pkt_grp, ctx.ones_bpipe_bool_d
                )
            del pkt_grp
            return
        if kind == "privq":
            assert ctx.pipe_privq_fn is not None
            if (extra_np is not None) and (lp_chunk is not None) and (cs_chunk_np is not None):
                prof_d, cs_d = _put_tuple(
                    (extra_np, cs_chunk_np), self._sharding, is_cpu=ctx.is_cpu_dev
                )
            else:
                prof_d = (
                    _put_one(extra_np, self._sharding, is_cpu=ctx.is_cpu_dev)
                    if extra_np is not None
                    else None
                )
                cs_d = (
                    _put_one(cs_chunk_np, self._sharding, is_cpu=ctx.is_cpu_dev)
                    if (lp_chunk is not None and cs_chunk_np is not None)
                    else None
                )
            ctx._wait_roll_seq(req_roll_seq)
            privq_ro = ctx.privq_ema_ro
            if ctx.pipe_mode in ("flat_split_bf16", "raw1_selfplay"):
                ctx.pipe_v_res_c[c_idx][g_idx] = ctx.pipe_privq_fn(
                    privq_ro, payload[0], payload[1], prof_d
                )
            else:
                ctx.pipe_v_res_c[c_idx][g_idx] = ctx.pipe_privq_fn(privq_ro, payload, prof_d)
            if (lp_chunk is not None) and (cs_d is not None):
                assert ctx.unpart_lp_chunk_fn is not None
                ctx.old_lp_chunks_c[c_idx][g_idx] = ctx.unpart_lp_chunk_fn(lp_chunk, cs_d)
            return
        assert ctx.pipe_actor_ema_fn is not None
        hero_d = (
            _put_one(extra_np, self._sharding, is_cpu=ctx.is_cpu_dev)
            if extra_np is not None
            else ctx.ones_bpipe_bool_d
        )
        ctx._wait_roll_seq(req_roll_seq)
        actor_ro_ref = ctx.actor_ema_ro
        if ctx.pipe_mode in ("flat_split_bf16", "raw1_selfplay"):
            ctx.pipe_ema_res_c[c_idx][g_idx] = ctx.pipe_actor_ema_fn(
                actor_ro_ref, payload[0], payload[1], hero_d
            )
        else:
            ctx.pipe_ema_res_c[c_idx][g_idx] = ctx.pipe_actor_ema_fn(actor_ro_ref, payload, hero_d)

    ctx._run_pipe_task = _run_pipe_task

    def _submit_pipe_task(
        task: tuple[
            str,
            int,
            int,
            Any,
            np.ndarray | None,
            tuple[jax.Array, ...] | None,
            np.ndarray | None,
        ],
    ) -> None:

        t_ps0 = time.perf_counter()
        if ctx.use_async_h2d and ctx.pipe_exec is not None:
            req_seq = self._roll_submitted_seq if ctx.use_roll_launch_gate else 0
            ctx.pipe_all_futs.append(ctx.pipe_exec.submit(ctx._run_pipe_task, *task, req_seq))
        else:
            ctx._run_pipe_task(*task)
        ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_ps0

    ctx._submit_pipe_task = _submit_pipe_task

    def _run_si_chunk_task(
        c_idx: int,
        p_si: int,
        si_chunk: tuple[SingleIntervStepRec, ...],
        req_roll_seq: int = 0,
    ) -> None:
        assert ctx.si_update_chunk_fn is not None and ctx.si_start_idx_d is not None
        ctx._wait_roll_seq(req_roll_seq)
        self._si_cohort_bufs[c_idx] = ctx.si_update_chunk_fn(
            self._si_cohort_bufs[c_idx], si_chunk, ctx.si_start_idx_d[p_si]
        )

    ctx._run_si_chunk_task = _run_si_chunk_task

    def _submit_si_chunk_task(
        task: tuple[int, int, tuple[SingleIntervStepRec, ...]],
    ) -> None:

        t_ps0 = time.perf_counter()
        if ctx.use_async_h2d and ctx.pipe_exec is not None:
            req_seq = self._roll_submitted_seq if ctx.use_roll_launch_gate else 0
            ctx.pipe_all_futs.append(ctx.pipe_exec.submit(ctx._run_si_chunk_task, *task, req_seq))
        else:
            ctx._run_si_chunk_task(*task)
        ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_ps0

    ctx._submit_si_chunk_task = _submit_si_chunk_task

    def _submit_unpart_lp_task(
        task: tuple[int, int, tuple[jax.Array, ...], np.ndarray],
    ) -> None:

        t_ps0 = time.perf_counter()
        if ctx.use_async_h2d and ctx.pipe_exec is not None:
            req_seq = self._roll_submitted_seq if ctx.use_roll_launch_gate else 0
            ctx.pipe_all_futs.append(ctx.pipe_exec.submit(ctx._run_unpart_lp_chunk, *task, req_seq))
        else:
            ctx._run_unpart_lp_chunk(*task)
        ctx.t_roll_host_h2d_submit_s += time.perf_counter() - t_ps0

    ctx._submit_unpart_lp_task = _submit_unpart_lp_task
    ctx.t_roll0 = time.perf_counter()

    def _prep_boot_host(cohort_idx: int, v_c: dict[str, Any]) -> tuple[str, Any, Any]:
        """Main-thread host prep & WorkPool packing for VR-1C post-horizon boot (ZERO H2D)."""
        if ctx.use_league:
            assert self._seat_hero_mask is not None and self._seat_opp_slot is not None
            seat_raw = v_c["actor_seat"]
            seat_c = (
                seat_raw if seat_raw.dtype == np.int32 else np.asarray(seat_raw, dtype=np.int32)
            )
            seat_slot_tick = self._seat_opp_slot[cohort_idx][ctx.bc_ar, seat_c]
            is_frz = seat_slot_tick != -1
            opp_slots_b = _active_opp_slots_tick(
                seat_slot_tick,
                is_frz,
                len(ctx.opp_list),
                bool(self._evicted_straggler_pool),
            )
            use_3opp_b = (
                ctx.use_flat_rollout_league
                and ctx.has_3opp_rollout_fn
                and ((len(ctx.opp_list) >= 2) or (opp_slots_b.size > 1))
            )
            if use_3opp_b:
                comb_b = np.empty((ctx.Bc,), dtype=np.int32)
                packed_3b = ctx._try_pack_flat_part_3opp_host(
                    cohort_idx, is_frz, seat_slot_tick, opp_slots_b, comb_b
                )
                if packed_3b is not None:
                    flat_3_pay_b, strag_host_3, (b0_s, b1_s, b2_s) = packed_3b
                    opp3_inf = (
                        self._get_opp_infer_any(b0_s, ctx.opp_list),
                        self._get_opp_infer_any(b1_s, ctx.opp_list),
                        self._get_opp_infer_any(b2_s, ctx.opp_list),
                    )
                    strag_res_3 = tuple(
                        (self._get_opp_infer_any(sk, ctx.opp_list), fs_arr, wo, ns)
                        for sk, fs_arr, wo, ns in strag_host_3
                    )
                    return ("boot_3opp", (flat_3_pay_b, strag_res_3), (comb_b, opp3_inf))
            if opp_slots_b.size > 1:
                comb_b = np.empty((ctx.Bc,), dtype=np.int32)
                packed_mb = ctx._try_pack_flat_part_multi_host(
                    cohort_idx, is_frz, seat_slot_tick, opp_slots_b, comb_b
                )
                if packed_mb is not None:
                    flat_1, strag_host_m, s_dom = packed_mb
                    strag_res_m = tuple(
                        (self._get_opp_infer_any(sk, ctx.opp_list), fs_arr, wo, ns)
                        for sk, fs_arr, wo, ns in strag_host_m
                    )
                    return (
                        "boot_multi",
                        (flat_1, strag_res_m),
                        (comb_b, self._get_opp_infer_any(s_dom, ctx.opp_list)),
                    )
                slot_masks_h = tuple(
                    (
                        ctx._get_opp_ro_fast(int(s_k)),
                        is_frz & (seat_slot_tick == int(s_k)),
                    )
                    for s_k in opp_slots_b
                )
                return ("boot_multi_ovf", (v_c, slot_masks_h), ctx._ensure_actor_ro())
            s_i = (
                int(opp_slots_b[0])
                if opp_slots_b.size == 1
                else int(self._cohort_palette[cohort_idx][0])
            )
            if ctx.use_flat_rollout_league:
                if ctx.use_split_flat_1opp:
                    comb_slot = np.empty((ctx.Bc,), dtype=np.int32)
                    (
                        flat_bf16_u16,
                        flat_tail_u32,
                        _n_maj,
                        _n_min,
                        overflow,
                        _maj_gids,
                        _min_gids,
                    ) = ctx.pool.pack_and_stage_flat_split(
                        cohort_idx,
                        is_frz,
                        self._b_hero,
                        self._b_opp,
                        stage_buf_slot=-1,
                        comb_out=comb_slot,
                    )
                    if not overflow:
                        return (
                            "boot_flat_part",
                            (flat_bf16_u16.view(ctx.bf16_np_dtype), flat_tail_u32),
                            (comb_slot, self._get_opp_infer_any(s_i, ctx.opp_list)),
                        )
                    return (
                        "boot_full_league",
                        (v_c, is_frz),
                        (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(s_i)),
                    )
                flat_u32, n_maj, n_min, overflow, maj_gids, min_gids = (
                    ctx.pool.pack_rollout_step_flat_u32(
                        cohort_idx, is_frz, self._b_hero, self._b_opp
                    )
                )
                if not overflow:
                    nm_i = int(n_maj)
                    nn_i = int(n_min)
                    comb_slot = np.empty((ctx.Bc,), dtype=np.int32)
                    if nm_i > 0:
                        comb_slot[maj_gids[:nm_i]] = ctx.ar_maj[:nm_i]
                    if nn_i > 0:
                        comb_slot[min_gids[:nn_i]] = ctx.ar_min[:nn_i]
                    return (
                        "boot_flat_part",
                        flat_u32,
                        (comb_slot, self._get_opp_infer_any(s_i, ctx.opp_list)),
                    )
                return (
                    "boot_full_league",
                    (v_c, is_frz),
                    (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(s_i)),
                )
            if ctx.use_host_part_league:
                part = ctx.pool.pack_partitioned_step(cohort_idx, is_frz, self._b_hero, self._b_opp)
                if part["fits"]:
                    return (
                        "boot_part",
                        (part, v_c),
                        (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(s_i)),
                    )
            return (
                "boot_full_league",
                (v_c, is_frz),
                (ctx._ensure_actor_ro(), ctx._get_opp_ro_fast(s_i)),
            )
        if ctx.use_flat_rollout_selfplay:
            if ctx.can_lean_raw1:
                if ctx.raw1_lean_seat_copy_c is not None:
                    dst_s, src_s = ctx.raw1_lean_seat_copy_c[cohort_idx]
                    np.copyto(dst_s, src_s)
                else:
                    r1_buf = v_c["raw1_u32"]
                    np.copyto(
                        r1_buf[ctx.lean_seat_start_raw1 : ctx.lean_end_raw1],
                        r1_buf[
                            ctx.orig_seat_start_raw1 : ctx.orig_seat_start_raw1 + ctx.seat_span_raw1
                        ],
                    )
            r1_pair = (
                ctx.raw1_host_views_c[cohort_idx]
                if ctx.raw1_host_views_c is not None
                else (
                    v_c["raw1_u32"][: ctx.s_tail_raw1].view(ctx.bf16_np_dtype),
                    v_c["raw1_u32"][ctx.s_tail_raw1 : ctx.lean_end_raw1],
                )
            )
            return ("boot_flat_selfplay", r1_pair, None)
        return ("boot_selfplay", v_c, ctx._ensure_actor_ro())

    ctx._prep_boot_host = _prep_boot_host
