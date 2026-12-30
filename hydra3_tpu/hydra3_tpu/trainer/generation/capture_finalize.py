from __future__ import annotations

import numpy as np

from ..boot_capability_helpers import _put_boot_packet
from .state import GenerationState


def capture_step_finalize(self, ctx: GenerationState) -> None:
    if self._s34_archive is not None and ctx.cap_has_term:
        ctx.cap_ho_mask_s34 = (
            self._tv_ring._heldout_mask_cohort(ctx.cap_cohort_idx)
            if self._tv_ring is not None
            else np.zeros((ctx.Bc,), dtype=np.bool_)
        )
        ctx.cap_sel_s34 = self._s34_archive.maybe_reset_terminated_lanes(
            ctx.pool,
            ctx.cap_cohort_idx,
            ctx.cap_td_np,
            ctx.cap_ho_mask_s34,
            reset_prob=self._s34_reset_prob,
            encode_priv=True,
            skip_compact=ctx.use_skip_compact_rollout,
            u4_seat_prof_c=(
                self._u4_seat_prof_id[ctx.cap_cohort_idx]
                if (self._use_multi_utility and self._u4_seat_prof_id is not None)
                else None
            ),
        )
        if ctx.cap_sel_s34.size > 0:
            ctx.s34_replayed_gen += int(ctx.cap_sel_s34.size)
            ctx.cap_prepacked_next = None
            ctx.cap_step_ev_trunc = None
            if self._use_multi_utility and (self._u4_seat_prof_id is not None):
                self._stamp_multi_utility_views(
                    ctx.cap_v_next, self._u4_seat_prof_id[ctx.cap_cohort_idx], stamp_priv=True
                )
    if ctx.cap_is_last_tick:
        if self._use_multi_utility and (self._u4_seat_prof_id is not None):
            assert ctx.boot_prof_seat_host is not None
            ctx.cap_prof_boot_c = self._u4_seat_prof_id[ctx.cap_cohort_idx]
            ctx.boot_prof_seat_host[ctx.cap_cohort_idx] = ctx.cap_prof_boot_c
            self._stamp_multi_utility_views(ctx.cap_v_next, ctx.cap_prof_boot_c, stamp_priv=True)
        if ctx.use_async_h2d:
            assert ctx.h2d_exec is not None
            if ctx.rl_cfg.unify_trunc_head:
                # Strict FIFO on max_workers=1 h2d_exec guarantees boot(c=0) runs AFTER
                # tick (T-1, C-1) (100% bit-exact rng_key) while overlapping boot(c=0)
                # H2D+TPU behind c=1..C-1's final C++ step_and_encode!
                ctx.cap_boot_job = ctx._prep_boot_host(ctx.cap_cohort_idx, ctx.cap_v_next)
                ctx.boot_futs[ctx.cap_cohort_idx] = ctx.h2d_exec.submit(
                    ctx._h2d_and_dispatch_boot, ctx.cap_v_next, ctx.cap_boot_job
                )
            else:
                ctx.boot_futs[ctx.cap_cohort_idx] = ctx.h2d_exec.submit(
                    _put_boot_packet,
                    ctx.cap_v_next,
                    self._sharding,
                    boot_beh_lp=None,
                    packed_tok_pub=self._packed_tok_pub,
                )
        elif not ctx.rl_cfg.unify_trunc_head:
            ctx.boot_pkts[ctx.cap_cohort_idx] = _put_boot_packet(
                ctx.cap_v_next,
                self._sharding,
                boot_beh_lp=None,
                packed_tok_pub=self._packed_tok_pub,
            )
        if ctx.can_pipeline_sweeps and (ctx.cap_cohort_idx < ctx.C - 1) and ctx.pipe_pending_q:
            while ctx.pipe_pending_q:
                ctx._submit_pipe_task(ctx.pipe_pending_q.popleft())
            ctx.pipe_ct_since_pop = 0
    else:
        ctx._submit_rollout_tick(
            ctx.cap_cohort_idx,
            ctx.cap_v_next,
            prepacked=ctx.cap_prepacked_next,
            pre_ev_trunc=ctx.cap_step_ev_trunc,
        )
        if ctx.si_chunk_pending_q:
            while ctx.si_chunk_pending_q:
                ctx._submit_si_chunk_task(ctx.si_chunk_pending_q.popleft())
        if ctx.can_pipeline_sweeps:
            ctx.pipe_ct_since_pop += 1
            if ctx.pipe_pending_q and (ctx.pipe_ct_since_pop >= ctx.pipe_ct_stride):
                for _omp_loop_23 in range(ctx.pipe_pops_per_ct):
                    _ = _omp_loop_23
                    if not ctx.pipe_pending_q:
                        break
                    ctx._submit_pipe_task(ctx.pipe_pending_q.popleft())
                ctx.pipe_ct_since_pop = 0
        elif ctx.unpart_pending_q:
            while ctx.unpart_pending_q:
                ctx._submit_unpart_lp_task(ctx.unpart_pending_q.popleft())
