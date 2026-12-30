from __future__ import annotations

import contextlib
import gc
import time

import jax
import numpy as np

from ..boot_capability_helpers import _put_boot_packet
from ..exposure_helpers import _block_if_not_ready, _wait_all_futures
from ..init_state import _extract_call_riichi_opp
from ..raw_unpack_split import _suspend_cyclic_gc
from .state import GenerationState


def run_rollout_loop(self, ctx: GenerationState) -> None:
    with _suspend_cyclic_gc():
        try:
            if ctx.set_spin_fn is not None and ctx.rollout_spin_us > 0:
                ctx.set_spin_fn(ctx.rollout_spin_us)
            # Startup: enqueue tick 0 for all cohorts so cohort 0's H2D+TPU starts immediately
            # and cohort 1's H2D+TPU overlaps with cohort 0's TPU + first CPU step!
            for _omp_loop_24 in range(ctx.C):
                ctx.c_init = _omp_loop_24
                ctx._submit_rollout_tick(ctx.c_init)
            for _omp_loop_25 in range(ctx.T):
                ctx.t_idx = _omp_loop_25
                for _omp_loop_26 in range(ctx.C):
                    # Capture rollout-wide fork snapshots BEFORE stepping cohort c at scheduled wave ticks!
                    ctx.c = _omp_loop_26
                    if ctx.do_forks and (ctx.t_idx, ctx.c) in ctx.fork_schedule:
                        ctx.w_idx = ctx.fork_schedule[(ctx.t_idx, ctx.c)]
                        ctx.v_c = ctx._get_views(ctx.c)
                        ctx.lcs_now = np.asarray(ctx.v_c["legal_counts"], dtype=np.int32)
                        ctx.seat_now = np.asarray(ctx.v_c["actor_seat"], dtype=np.int32)
                        # P0 FIX: NEVER snapshot frozen league opponent turns OR 1/8 held-out TV lanes!
                        ctx.hero_now = (
                            self._seat_hero_mask[ctx.c][ctx.bc_ar, ctx.seat_now]
                            if (ctx.use_league and self._seat_hero_mask is not None)
                            else np.ones((ctx.Bc,), dtype=np.bool_)
                        )
                        ctx.heldout_now = (
                            self._tv_ring._heldout_mask_cohort(ctx.c)
                            if self._tv_ring is not None
                            else np.zeros((ctx.Bc,), dtype=np.bool_)
                        )
                        ctx.elig = np.flatnonzero(
                            (ctx.lcs_now >= 2) & ctx.hero_now & (~ctx.heldout_now)
                        )
                        if ctx.use_asi_ppi:
                            ctx.target_w = ctx.asi_wave_targets[ctx.w_idx]
                            ctx.take_n = min(
                                ctx.target_w,
                                int(ctx.elig.size),
                                self._asi_cand_cap - ctx.asi_count,
                            )
                            if ctx.take_n > 0:
                                ctx.sel = ctx.fork_rng.choice(
                                    ctx.elig, size=ctx.take_n, replace=False
                                ).astype(np.int32)
                                ctx.call_c, ctx.rii_c = _extract_call_riichi_opp(ctx.v_c, ctx.Bc)
                                ctx.dst_off = ctx.asi_count
                                ctx.asi_flat_idx[ctx.dst_off : ctx.dst_off + ctx.take_n] = (
                                    ctx.c * ctx.T + ctx.t_idx
                                ) * ctx.Bc + ctx.sel
                                ctx.asi_lc[ctx.dst_off : ctx.dst_off + ctx.take_n] = ctx.lcs_now[
                                    ctx.sel
                                ]
                                ctx.asi_riichi[ctx.dst_off : ctx.dst_off + ctx.take_n] = ctx.rii_c[
                                    ctx.sel
                                ]
                                ctx.asi_call[ctx.dst_off : ctx.dst_off + ctx.take_n] = ctx.call_c[
                                    ctx.sel
                                ]
                                if (
                                    ctx.fork_prof_seat_np is not None
                                    and self._u4_seat_prof_id is not None
                                ):
                                    ctx.fork_prof_seat_np[
                                        ctx.dst_off : ctx.dst_off + ctx.take_n
                                    ] = self._u4_seat_prof_id[ctx.c][ctx.sel]
                                ctx.fork_sel_map[(ctx.t_idx, ctx.c)] = (
                                    ctx.dst_off,
                                    ctx.sel,
                                )
                                if ctx.use_tick_meta:
                                    ctx.pool.save_fork_snaps(
                                        ctx.c,
                                        ctx.sel,
                                        ctx.dst_off,
                                        ctx.c * ctx.T + ctx.t_idx,
                                    )
                                else:
                                    ctx.pool.save_fork_snaps(ctx.c, ctx.sel, ctx.dst_off)
                                ctx.asi_count += ctx.take_n
                        elif ctx.elig.size >= ctx.fork_n_per_wave:
                            ctx.n_unif = max(1, ctx.fork_n_per_wave // 4)
                            ctx.n_strat = ctx.fork_n_per_wave - ctx.n_unif
                            ctx.u_sel = ctx.fork_rng.choice(
                                ctx.elig, size=ctx.n_unif, replace=False
                            )
                            ctx.rem_mask = np.ones((ctx.Bc,), dtype=np.bool_)
                            ctx.rem_mask[ctx.u_sel] = False
                            ctx.rem = ctx.elig[ctx.rem_mask[ctx.elig]]
                            if ctx.rem.size >= ctx.n_strat > 0:
                                ctx.call_c, ctx.rii_c = _extract_call_riichi_opp(ctx.v_c, ctx.Bc)
                                ctx.w_p = (
                                    1.0
                                    + 3.0 * ctx.rii_c[ctx.rem].astype(np.float64)
                                    + 2.0 * ctx.call_c[ctx.rem].astype(np.float64)
                                )
                                ctx.w_p = ctx.w_p / np.sum(ctx.w_p)
                                ctx.s_sel = ctx.fork_rng.choice(
                                    ctx.rem, size=ctx.n_strat, replace=False, p=ctx.w_p
                                )
                                ctx.sel = np.concatenate([ctx.u_sel, ctx.s_sel]).astype(np.int32)
                            else:
                                ctx.sel = ctx.fork_rng.choice(
                                    ctx.elig, size=ctx.fork_n_per_wave, replace=False
                                ).astype(np.int32)
                            ctx.dst_off = ctx.w_idx * ctx.fork_n_per_wave
                            ctx.fork_unif_mask[ctx.dst_off : ctx.dst_off + ctx.n_unif] = True
                            if (
                                ctx.fork_prof_seat_np is not None
                                and self._u4_seat_prof_id is not None
                            ):
                                ctx.fork_prof_seat_np[ctx.dst_off : ctx.dst_off + ctx.sel.size] = (
                                    self._u4_seat_prof_id[ctx.c][ctx.sel]
                                )
                            ctx.fork_sel_map[(ctx.t_idx, ctx.c)] = (
                                ctx.w_idx,
                                ctx.sel,
                            )
                            ctx.pool.save_fork_snaps(ctx.c, ctx.sel, ctx.dst_off)
                        else:
                            ctx.fb_pool = (
                                ctx.elig
                                if ctx.elig.size > 0
                                else np.flatnonzero(ctx.hero_now & (~ctx.heldout_now))
                            )
                            if ctx.fb_pool.size == 0:
                                ctx.fb_pool = np.flatnonzero(~ctx.heldout_now)
                            if ctx.fb_pool.size == 0:
                                ctx.fb_pool = ctx.bc_ar
                            ctx.sel = ctx.fork_rng.choice(
                                ctx.fb_pool, size=ctx.fork_n_per_wave, replace=True
                            ).astype(np.int32)
                            ctx.dst_off_fb = ctx.w_idx * ctx.fork_n_per_wave
                            if (
                                ctx.fork_prof_seat_np is not None
                                and self._u4_seat_prof_id is not None
                            ):
                                ctx.fork_prof_seat_np[
                                    ctx.dst_off_fb : ctx.dst_off_fb + ctx.sel.size
                                ] = self._u4_seat_prof_id[ctx.c][ctx.sel]
                            ctx.fork_sel_map[(ctx.t_idx, ctx.c)] = (
                                ctx.w_idx,
                                ctx.sel,
                            )
                            ctx.pool.save_fork_snaps(ctx.c, ctx.sel, ctx.dst_off_fb)

                    ctx.t_d2h0 = time.perf_counter()
                    if ctx.use_async_h2d:
                        ctx.fut_c = ctx.pending_fut[ctx.c]
                        assert ctx.fut_c is not None
                        ctx.pending_fut[ctx.c] = None
                        ctx.cur_pend = ctx.fut_c.result()
                    else:
                        ctx.cur_pend_opt = ctx.pending_sync[ctx.c]
                        assert ctx.cur_pend_opt is not None
                        ctx.pending_sync[ctx.c] = None
                        ctx.cur_pend = ctx.cur_pend_opt
                    ctx.p_mode, ctx.p_ch_d, ctx.p_comb = ctx.cur_pend
                    ctx.raw_ch = np.asarray(ctx.p_ch_d, dtype=np.int32)
                    ctx.cur_ch_local = (
                        ctx.raw_ch[ctx.p_comb]
                        if (ctx.p_mode == "flat_part" and ctx.p_comb is not None)
                        else ctx.raw_ch
                    )
                    if ctx.ch_all_host is not None:
                        ctx.ch_all_host[ctx.c, ctx.t_idx] = ctx.cur_ch_local
                    ctx.t_roll_host_d2h_s += time.perf_counter() - ctx.t_d2h0
                    ctx._capture_and_step(ctx.c, ctx.cur_ch_local, (ctx.t_idx, ctx.c))

            # Drain final staggered pipelined sweep, chunked logp unpartition & SI chunk tasks!
            if ctx.si_chunk_pending_q:
                while ctx.si_chunk_pending_q:
                    ctx._submit_si_chunk_task(ctx.si_chunk_pending_q.popleft())
            if ctx.can_pipeline_sweeps:
                while ctx.pipe_pending_q:
                    ctx._submit_pipe_task(ctx.pipe_pending_q.popleft())
            if ctx.unpart_pending_q:
                while ctx.unpart_pending_q:
                    ctx._submit_unpart_lp_task(ctx.unpart_pending_q.popleft())

            # Join async post-horizon boot H2Ds (or evaluate VR-1C boot behavior log-probs after
            # all rollout ticks have drained `_h2d_exec`, keeping `rng_key` 100% bit-exact).
            for _omp_loop_27 in range(ctx.C):
                ctx.c_b = _omp_loop_27
                if ctx.boot_futs[ctx.c_b] is not None:
                    ctx.boot_pkts[ctx.c_b] = ctx.boot_futs[ctx.c_b].result()
                    ctx.boot_futs[ctx.c_b] = None
                elif ctx.boot_pkts[ctx.c_b] is None:
                    ctx.v_boot = ctx._get_views(ctx.c_b)
                    ctx.boot_lp_d = (
                        ctx._eval_boot_beh_lp(ctx.c_b, ctx.v_boot)
                        if ctx.rl_cfg.unify_trunc_head
                        else None
                    )
                    ctx.boot_pkts[ctx.c_b] = _put_boot_packet(
                        ctx.v_boot,
                        self._sharding,
                        boot_beh_lp=ctx.boot_lp_d,
                        packed_tok_pub=self._packed_tok_pub,
                    )

            if ctx.use_flat_raw_k:
                for _omp_loop_28 in range(ctx.C):
                    ctx.c_j = _omp_loop_28
                    ctx._join_stage_cohort(ctx.c_j)
                for _omp_loop_29 in range(ctx.C):
                    ctx.c_f = _omp_loop_29
                    for _omp_loop_30 in range(ctx.n_stage_c):
                        ctx.p_f = _omp_loop_30
                        ctx.rfut = ctx.raw_h2d_fut_by_p[ctx.c_f][ctx.p_f]
                        if ctx.rfut is not None:
                            ctx.rfut.result()
                            ctx.raw_h2d_fut_by_p[ctx.c_f][ctx.p_f] = None
            if ctx.pipe_all_futs:
                for _omp_loop_31 in ctx.pipe_all_futs:
                    ctx.p_fut = _omp_loop_31
                    ctx.p_fut.result()
                ctx.pipe_all_futs.clear()
            ctx.rollout_ok = True
        finally:
            with self._roll_seq_cond:
                self._roll_aborted = True
                self._roll_launched_seq = max(self._roll_launched_seq, self._roll_submitted_seq)
                self._roll_seq_cond.notify_all()
            if ctx.set_spin_fn is not None:
                with contextlib.suppress(BaseException):
                    ctx.set_spin_fn(0)
            # ZERO-RACE ACYCLIC BARRIER: join _tv_worker capture -> _stage_worker -> _h2d_exec -> _raw_h2d_exec cleanly!
            for _omp_loop_32 in range(ctx.C):
                ctx.c_j = _omp_loop_32
                with contextlib.suppress(BaseException):
                    ctx._join_tv_capture_cohort(ctx.c_j)
                with contextlib.suppress(BaseException):
                    ctx._join_stage_cohort(ctx.c_j)
            if not ctx.rollout_ok:
                ctx.rem_tv_futs = [f for f in ctx.tv_cap_futs if not f.done()] + [
                    f for f in ctx.tv_commit_futs if not f.done()
                ]
                if ctx.rem_tv_futs:
                    _wait_all_futures(ctx.rem_tv_futs)
                ctx.tv_cap_futs.clear()
                ctx.tv_commit_futs.clear()
            ctx.h2d_drain_futs = [f for f in ctx.pending_fut if f is not None] + [
                f for f in ctx.boot_futs if f is not None
            ]
            if ctx.h2d_drain_futs:
                _wait_all_futures(ctx.h2d_drain_futs)
            if ctx.use_flat_raw_k:
                ctx.rem_raw_futs = [
                    f
                    for c_f in range(ctx.C)
                    for f in ctx.raw_h2d_fut_by_p[c_f]
                    if (f is not None and not f.done())
                ]
                if ctx.rem_raw_futs:
                    _wait_all_futures(ctx.rem_raw_futs)
                for _omp_loop_33 in range(ctx.C):
                    ctx.c_f = _omp_loop_33
                    for _omp_loop_34 in range(ctx.n_raw_k_slots_per_c):
                        ctx.s_f = _omp_loop_34
                        ctx.f_slot = ctx.raw_h2d_fut_slot[ctx.c_f][ctx.s_f]
                        if ctx.f_slot is not None:
                            with contextlib.suppress(BaseException):
                                _block_if_not_ready(ctx.f_slot.result())
            ctx.rem_pipe_futs = [f for f in ctx.pipe_all_futs if not f.done()]
            if ctx.rem_pipe_futs:
                _wait_all_futures(ctx.rem_pipe_futs)
            if (not ctx.rollout_ok) and ctx.ring_state:
                ctx.ring_state[0] = ctx.ring_state[1] = ctx.ring_state[2] = None
            for _omp_loop_35 in range(ctx.C):
                ctx.c_j = _omp_loop_35
                ctx.pending_fut[ctx.c_j] = None
                ctx.boot_futs[ctx.c_j] = None
                for _omp_loop_36 in range(ctx.n_raw_k_slots_per_c):
                    ctx.s_f = _omp_loop_36
                    ctx.raw_h2d_fut_slot[ctx.c_j][ctx.s_f] = None
                    ctx.raw_h2d_dev_slot[ctx.c_j][ctx.s_f] = None
            ctx.pipe_all_futs.clear()
    if ctx.rng_key_is_raw:
        ctx.rng_key = jax.random.wrap_key_data(ctx.rng_key)
    if gc.isenabled():
        gc.collect(0)
    ctx.pending_fut.clear()
    ctx.pending_sync.clear()
    ctx.boot_futs.clear()
    self.last_league_slot_stats = {
        s_id: (ctx.league_slot_sum[s_id], ctx.league_slot_cnt[s_id])
        for s_id in sorted(ctx.league_slot_cnt)
    }
    ctx.t_roll_s = time.perf_counter() - ctx.t_roll0
    ctx.t_sw0 = time.perf_counter()
    if (
        self._can_skip_crit_slab_pure_tv
        and (self._tv_ring is not None)
        and (ctx.tv_v_fill_pre_rollout < self._tv_min_fill)
        and (ctx.tv_cap_futs or ctx.tv_commit_futs)
    ):
        for _omp_loop_37 in ctx.tv_cap_futs:
            ctx.fut = _omp_loop_37
            ctx.fut.result()
        ctx.tv_cap_futs.clear()
        for _omp_loop_38 in ctx.tv_commit_futs:
            ctx.fut = _omp_loop_38
            ctx.tv_verified_this_gen += int(ctx.fut.result())
        ctx.tv_commit_futs.clear()
    ctx.skip_crit_slab = bool(
        self._can_skip_crit_slab_pure_tv
        and (self._tv_ring is not None)
        and (self._tv_ring.v_fill >= self._tv_min_fill)
    )
    ctx.skip_priv_extra = bool(
        ctx.can_pipeline_sweeps and ctx.skip_crit_slab and (not self._use_reading_target)
    )
    ctx.pack_selfplay_raw1_fn = (
        self._get_stack_and_pack_raw1_selfplay_fn(
            ctx.eff_raw1_slices, skip_priv_extra=ctx.skip_priv_extra
        )
        if (
            ctx.use_flat_rollout_selfplay
            and (not ctx.use_donated_raw1_ring)
            and ctx.eff_raw1_slices is not None
        )
        else None
    )
    ctx.pack_flat_fn = (
        self._get_stack_and_pack_raw_groups_flat_fn(
            ctx.eff_raw_k_slices,
            use_both_lp=ctx.use_flat_rollout_league,
            split_bf16=ctx.can_split_raw_k,
            skip_belief_targets=ctx.skip_belief_targets,
            k_stage=ctx.K_stage,
            pre_unpart_old_lp=ctx.use_chunked_old_lp,
            skip_priv_extra=ctx.skip_priv_extra,
        )
        if (ctx.use_flat_raw_k and ctx.eff_raw_k_slices is not None)
        else None
    )
