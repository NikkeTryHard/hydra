"""Runner orchestration for the Hydra3 Human BC trainer."""

from __future__ import annotations

import contextlib
import math
import signal
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import numpy as np

from hydra3_tpu.cli.train_bc.args import _parse_profile_steps, _split_dir_args, parse_args
from hydra3_tpu.cli.train_bc.checkpoint import (
    save_best_bc_checkpoints,
    save_final_bc_checkpoints,
    save_periodic_bc_checkpoints,
)
from hydra3_tpu.cli.train_bc.config import (
    build_run_configs_from_args,
    wsd_step_schedules_bc,
)
from hydra3_tpu.cli.train_bc.eval_loop import run_validation
from hydra3_tpu.cli.train_bc.io_utils import _atomic_write_text
from hydra3_tpu.cli.train_bc.loader import (
    build_synthetic_device_slots,
    create_train_prefetcher,
    host_privq_dict_to_device_batch,
)
from hydra3_tpu.cli.train_bc.log_utils import (
    PQ_METRIC_KEYS,
    accumulate_nf_metric,
    materialize_metrics,
)
from hydra3_tpu.cli.train_bc.state import (
    _resolve_bc_worker_counts,
    init_bc_runtime_components,
)
from hydra3_tpu.cli.train_bc.swa_utils import (
    SwaTracker,
    compute_partial_batch_lr_scale,
    emit_bc_log_record,
    fetch_next_device_batch_budgeted,
    format_bc_startup_banner,
    resolve_budget_schedule_steps,
    resolve_cand_overflow_total,
)
from hydra3_tpu.safetensors_io import count_params


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    exitcode_path = out_dir / "train.exitcode"

    exit_code = 1
    profiler_active = False
    pf: Any = None
    try:
        train_dirs = _split_dir_args(args.train_dirs)
        val_dirs = _split_dir_args(args.val_dirs)
        if (not args.synthetic_bench) and (not train_dirs):
            raise ValueError("Pass --train-dirs <dir...> or --synthetic-bench")

        actor_cfg, privq_cfg, bc_cfg = build_run_configs_from_args(args)
        profile_window = _parse_profile_steps(args.profile_steps)

        runtime = init_bc_runtime_components(args, actor_cfg, privq_cfg, bc_cfg)
        backend, kcfg, device, git_sha = (
            runtime.backend,
            runtime.kcfg,
            runtime.device,
            runtime.git_sha,
        )
        eff_privq_bs, compact_privq, actor_bc_cfg = (
            runtime.eff_privq_bs,
            runtime.compact_privq,
            runtime.actor_bc_cfg,
        )
        state, privq_state = runtime.state, runtime.privq_state
        train_step_fn, privq_step_fn, eval_step_fn = (
            runtime.train_step_fn,
            runtime.privq_step_fn,
            runtime.eval_step_fn,
        )

        preempt_requested = False

        def _handle_signal(_signum: int, _frame: Any) -> None:
            nonlocal preempt_requested
            preempt_requested = True

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        eff_rust_workers, eff_encode_workers = _resolve_bc_worker_counts(
            int(args.rust_workers), int(args.encode_workers)
        )
        mext, pf, train_games, val_games, max_steps, sched_total_steps = create_train_prefetcher(
            args,
            train_dirs=train_dirs,
            val_dirs=val_dirs,
            bc_cfg=bc_cfg,
            eff_privq_bs=eff_privq_bs,
            eff_rust_workers=eff_rust_workers,
            eff_encode_workers=eff_encode_workers,
        )
        max_active_decisions = int(args.max_active_decisions)
        sched_total_steps, swa_target_steps = resolve_budget_schedule_steps(
            args,
            global_batch=bc_cfg.global_batch,
            max_steps=max_steps,
            sched_total_steps=sched_total_steps,
        )
        swa_tracker = SwaTracker(
            out_dir,
            target_steps=swa_target_steps,
            num_snapshots=int(args.swa_snapshots),
            tail_frac=float(args.swa_tail_frac),
        )

        init_privq_p = privq_state.privq_params if privq_state is not None else state.privq_params
        n_actor_params = count_params(state.actor_params)
        n_privq_params = count_params(init_privq_p) if init_privq_p is not None else 0
        print(
            format_bc_startup_banner(
                kcfg=kcfg,
                backend=backend,
                actor_cfg=actor_cfg,
                privq_cfg=privq_cfg,
                bc_cfg=bc_cfg,
                n_actor_params=n_actor_params,
                n_privq_params=n_privq_params,
                compact_privq=compact_privq,
                eff_privq_bs=eff_privq_bs,
                args=args,
                eff_rust_workers=eff_rust_workers,
                eff_encode_workers=eff_encode_workers,
                train_games=train_games,
                val_games=val_games,
                sched_total_steps=sched_total_steps,
            ),
            flush=True,
        )

        # Prime first batch into device HBM (2-slot overlapped async H2D double buffer)
        synth_dev_slots, synth_ev_trunc_counts, synth_pq_slots = build_synthetic_device_slots(
            args,
            bc_cfg=bc_cfg,
            eff_privq_bs=eff_privq_bs,
            compact_privq=compact_privq,
            actor_cfg=actor_cfg,
            actor_bc_cfg=actor_bc_cfg,
            privq_cfg=privq_cfg,
            device=device,
        )

        def _fetch_batch(step_idx_0: int, cur_total_dec: int) -> tuple[Any, bool]:
            return fetch_next_device_batch_budgeted(
                step_idx_0,
                args=args,
                max_steps=max_steps,
                max_active_decisions=max_active_decisions,
                total_decisions=cur_total_dec,
                synth_dev_slots=synth_dev_slots,
                synth_ev_trunc_counts=synth_ev_trunc_counts,
                pf=pf,
                bc_cfg=bc_cfg,
                actor_cfg=actor_cfg,
                actor_bc_cfg=actor_bc_cfg,
                device=device,
            )

        cur_pkt, cur_hit_cap = _fetch_batch(0, 0)
        best_val_ce = best_val_critic = float("inf")
        total_decisions = total_raw_decisions = total_mismatches = 0
        pq_mismatches = batch_cand_overflow = privq_steps_done = step = 0
        window_decisions = window_raw_decisions = window_mismatches = 0
        window_ev_trunc = window_steps = 0
        window_rust_ms = window_encode_ms = window_h2d_ms = window_host_wait_ms = 0.0

        last_pq_metrics_dev: dict[str, jax.Array] | None = None
        win_actor_nf_dev: jax.Array | None = None
        win_critic_nf_dev: jax.Array | None = None
        last_pq_host: dict[str, float] = dict.fromkeys(PQ_METRIC_KEYS, 0.0)
        pending_log: (
            tuple[
                dict[str, Any],
                dict[str, jax.Array],
                dict[str, jax.Array] | None,
                jax.Array | None,
                jax.Array | None,
            ]
            | None
        ) = None

        t_run_start = time.perf_counter()
        t_window_start = t_run_start
        prev_metrics_dev: dict[str, jax.Array] | None = None
        val_enabled = (
            (not args.synthetic_bench)
            and val_games > 0
            and int(args.val_every) > 0
            and int(args.val_max_decisions) > 0
        )

        def _drain_ready_privq(*, cur_q_lr: float, wait_eof: bool = False) -> None:
            nonlocal privq_state, last_pq_metrics_dev, win_critic_nf_dev
            nonlocal privq_steps_done, pq_mismatches, batch_cand_overflow
            if (not compact_privq) or pf is None:
                return
            assert privq_state is not None and privq_step_fn is not None
            while True:
                pq_raw = pf.pop_privq_batch(wait=bool(wait_eof))
                if pq_raw is None:
                    break
                pq_slot = int(pq_raw["slot_id"])
                pq_valid = int(pq_raw.get("valid_count", 0))
                pq_mismatches += int(pq_raw.get("mismatches", 0))
                batch_cand_overflow += int(pq_raw.get("cand_overflow_count", 0))
                if pq_valid <= 0:
                    pf.release_privq_slot(pq_slot)
                    continue
                pq_dev = host_privq_dict_to_device_batch(pq_raw, device, privq_cfg, bc_cfg)
                privq_state, last_pq_metrics_dev = privq_step_fn(
                    privq_state,
                    pq_dev,
                    np.float32(cur_q_lr),
                )
                win_critic_nf_dev = accumulate_nf_metric(
                    win_critic_nf_dev, last_pq_metrics_dev, "critic_nf"
                )
                jax.block_until_ready(pq_dev)
                pf.release_privq_slot(pq_slot)
                privq_steps_done += 1

        def _flush_pending_log() -> bool:
            nonlocal pending_log, t_window_start
            if pending_log is None:
                return False
            ctx, p_m_dev, p_pq_m_dev, p_a_nf_dev, p_c_nf_dev = pending_log
            pending_log = None
            m_host = materialize_metrics(
                p_m_dev,
                p_pq_m_dev,
                compact_privq=compact_privq,
                last_pq_host=last_pq_host,
                win_actor_nf_dev=p_a_nf_dev,
                win_critic_nf_dev=p_c_nf_dev,
            )
            now = time.perf_counter()
            emit_bc_log_record(
                metrics_path=metrics_path,
                ctx=ctx,
                m_host=m_host,
                val_res=None,
                now=now,
                t_run_start=t_run_start,
                t_window_start=t_window_start,
            )
            t_window_start = now
            return True

        def _make_log_ctx(a_lr: float, q_lr: float) -> dict[str, Any]:
            return {
                "step": step,
                "total_decisions": total_decisions,
                "total_raw_decisions": total_raw_decisions,
                "total_mismatches": total_mismatches,
                "pq_mismatches": pq_mismatches,
                "cand_overflow_count": resolve_cand_overflow_total(pf, batch_cand_overflow),
                "privq_steps_done": privq_steps_done,
                "window_decisions": window_decisions,
                "window_raw_decisions": window_raw_decisions,
                "window_mismatches": window_mismatches,
                "window_ev_trunc": window_ev_trunc,
                "window_rust_ms": window_rust_ms,
                "window_encode_ms": window_encode_ms,
                "window_h2d_ms": window_h2d_ms,
                "window_host_wait_ms": window_host_wait_ms,
                "window_steps": window_steps,
                "cur_a_lr": a_lr,
                "cur_q_lr": q_lr,
            }

        def _reset_window() -> None:
            nonlocal window_decisions, window_raw_decisions, window_mismatches, window_ev_trunc
            nonlocal window_rust_ms, window_encode_ms, window_h2d_ms, window_host_wait_ms
            nonlocal window_steps
            window_decisions = window_raw_decisions = window_mismatches = window_ev_trunc = 0
            window_rust_ms = window_encode_ms = window_h2d_ms = window_host_wait_ms = 0.0
            window_steps = 0

        while cur_pkt is not None and not preempt_requested:
            if max_steps > 0 and step >= max_steps:
                if cur_pkt.slot_id >= 0 and pf is not None:
                    jax.block_until_ready(cur_pkt.batch)
                    pf.release_slot(cur_pkt.slot_id)
                cur_pkt = None
                break

            step += 1
            cur_a_lr, cur_q_lr, cur_ls = wsd_step_schedules_bc(bc_cfg, step, sched_total_steps)
            s_lr = compute_partial_batch_lr_scale(cur_pkt.valid_count, bc_cfg.global_batch)
            cur_a_lr, cur_q_lr = cur_a_lr * s_lr, cur_q_lr if compact_privq else cur_q_lr * s_lr

            if profile_window is not None and step == profile_window[0]:
                _flush_pending_log()
                if prev_metrics_dev is not None:
                    jax.block_until_ready(prev_metrics_dev)
                if last_pq_metrics_dev is not None:
                    jax.block_until_ready(last_pq_metrics_dev)
                xprof_dir = out_dir / "xprof"
                xprof_dir.mkdir(parents=True, exist_ok=True)
                jax.profiler.start_trace(str(xprof_dir))
                profiler_active = True

            # Dispatch fused TPU Actor (or joint inline) step asynchronously with host np.float32 LRs
            step_args = (state, cur_pkt.batch, np.float32(cur_a_lr), np.float32(cur_q_lr))
            state, cur_metrics_dev = (
                train_step_fn(*step_args, np.float32(cur_ls))
                if cur_ls is not None
                else train_step_fn(*step_args)
            )
            win_actor_nf_dev = accumulate_nf_metric(win_actor_nf_dev, cur_metrics_dev, "actor_nf")
            if not compact_privq:
                win_critic_nf_dev = accumulate_nf_metric(
                    win_critic_nf_dev, cur_metrics_dev, "critic_nf"
                )

            # Free host prefetcher slot as soon as H2D DMA of cur_pkt.batch finishes
            if cur_pkt.slot_id >= 0 and pf is not None:
                jax.block_until_ready(cur_pkt.batch)
                pf.release_slot(cur_pkt.slot_id)

            # Drain ready compacted PrivQ batches right after each Actor step
            if compact_privq:
                if args.synthetic_bench:
                    if step == 1 or (step % 16) == 0:
                        assert privq_state is not None and privq_step_fn is not None
                        privq_state, last_pq_metrics_dev = privq_step_fn(
                            privq_state,
                            synth_pq_slots[privq_steps_done & 1],
                            np.float32(cur_q_lr),
                        )
                        win_critic_nf_dev = accumulate_nf_metric(
                            win_critic_nf_dev, last_pq_metrics_dev, "critic_nf"
                        )
                        privq_steps_done += 1
                else:
                    _drain_ready_privq(cur_q_lr=cur_q_lr, wait_eof=False)
            elif bc_cfg.train_privq:
                privq_steps_done = step

            # Materialize & emit any deferred pure-log step AFTER step `step` is queued on TPU
            flushed_prev_log = _flush_pending_log()

            raw_cur = cur_pkt.valid_count + cur_pkt.dropped_forced
            total_decisions += cur_pkt.valid_count
            total_raw_decisions += raw_cur
            total_mismatches += cur_pkt.mismatches
            batch_cand_overflow += cur_pkt.cand_overflow_count
            window_decisions += cur_pkt.valid_count
            window_raw_decisions += raw_cur
            window_mismatches += cur_pkt.mismatches
            window_ev_trunc += cur_pkt.ev_trunc_count
            window_rust_ms += cur_pkt.rust_ms
            window_encode_ms += cur_pkt.encode_ms
            window_h2d_ms += cur_pkt.h2d_ms
            window_host_wait_ms += cur_pkt.host_wait_ms
            window_steps += 1

            hit_active_cap = cur_hit_cap or (
                max_active_decisions > 0 and total_decisions >= max_active_decisions
            )
            is_last = (max_steps > 0 and step >= max_steps) or preempt_requested or hit_active_cap
            want_val = val_enabled and ((step % int(args.val_every)) == 0 or is_last)
            want_save = int(args.save_every) > 0 and ((step % int(args.save_every)) == 0)
            want_swa = swa_tracker.should_capture(step)
            want_log = (
                step == 1
                or is_last
                or want_val
                or (int(args.log_every) > 0 and (step % int(args.log_every)) == 0)
            )
            want_prof_end = profile_window is not None and step == profile_window[1]

            # Overlap next batch fetch + H2D transfer WHILE TPU executes `train_step_fn`!
            corpus_eof = False
            nxt_hit_cap = False
            if not is_last:
                nxt_pkt, nxt_hit_cap = _fetch_batch(step, total_decisions)
                if nxt_pkt is None and (not args.synthetic_bench):
                    corpus_eof = True
            else:
                nxt_pkt = None

            # Drain ready compacted PrivQ batches again after prefetching next Actor batch
            # (and block-drain the final partial PrivQ batch at natural corpus EOF before val/save).
            if compact_privq and (not args.synthetic_bench):
                _drain_ready_privq(cur_q_lr=cur_q_lr, wait_eof=corpus_eof)

            if nxt_pkt is None:
                is_last = want_log = True
                want_val = want_val or val_enabled

            pure_log_only = (
                want_log
                and (not want_val)
                and (not want_save)
                and (not want_swa)
                and (not is_last)
                and (not want_prof_end)
            )

            # Keep max 2 steps in flight on TPU HBM; full sync only on val/save/swa/last/profile-end.
            if want_prof_end:
                jax.block_until_ready((state, cur_metrics_dev))
                if privq_state is not None:
                    jax.block_until_ready(privq_state)
                if last_pq_metrics_dev is not None:
                    jax.block_until_ready(last_pq_metrics_dev)
                if profiler_active:
                    jax.profiler.stop_trace()
                    profiler_active = False
            elif (
                prev_metrics_dev is not None
                and (not flushed_prev_log)
                and (not want_val)
                and (not want_save)
                and (not want_swa)
                and (not is_last)
            ):
                jax.block_until_ready(prev_metrics_dev)
            prev_metrics_dev = cur_metrics_dev

            if pure_log_only:
                pending_log = (
                    _make_log_ctx(cur_a_lr, cur_q_lr),
                    cur_metrics_dev,
                    last_pq_metrics_dev,
                    win_actor_nf_dev,
                    win_critic_nf_dev,
                )
                last_pq_metrics_dev = win_actor_nf_dev = win_critic_nf_dev = None
                _reset_window()
            elif want_log or want_val or want_save or want_swa:
                m_host = materialize_metrics(
                    cur_metrics_dev,
                    last_pq_metrics_dev,
                    compact_privq=compact_privq,
                    last_pq_host=last_pq_host,
                    win_actor_nf_dev=win_actor_nf_dev if want_log else None,
                    win_critic_nf_dev=win_critic_nf_dev if want_log else None,
                )
                last_pq_metrics_dev = None
                if want_log:
                    win_actor_nf_dev = win_critic_nf_dev = None
                now = time.perf_counter()
                cur_privq_params = (
                    privq_state.privq_params if privq_state is not None else state.privq_params
                )
                cur_privq_ema = (
                    privq_state.privq_ema if privq_state is not None else state.privq_ema
                )

                val_res: dict[str, float] | None = None
                if want_val and mext is not None:
                    val_res = run_validation(
                        eval_step_fn,
                        state,
                        actor_cfg,
                        bc_cfg,
                        device,
                        privq_ema=cur_privq_ema,
                        prefetcher_cls=mext.BcTpuPrefetcher,
                        tables_dir=str(args.tables_dir),
                        train_dirs=train_dirs,
                        val_dirs=val_dirs,
                        manifest_cache=str(args.manifest_cache),
                        rust_workers=eff_rust_workers,
                        encode_workers=eff_encode_workers,
                        tenhou_00a9_only=bool(args.tenhou_00a9_only),
                        val_max_decisions=int(args.val_max_decisions),
                        seed=int(args.seed),
                    )
                    if val_res is not None:
                        best_val_ce, best_val_critic = save_best_bc_checkpoints(
                            out_dir,
                            val_res=val_res,
                            state=state,
                            cur_privq_ema=cur_privq_ema,
                            actor_cfg=actor_cfg,
                            privq_cfg=privq_cfg,
                            bc_cfg=bc_cfg,
                            git_sha=git_sha,
                            step=step,
                            total_decisions=total_decisions,
                            best_val_ce=best_val_ce,
                            best_val_critic=best_val_critic,
                        )

                if want_save:
                    save_periodic_bc_checkpoints(
                        out_dir,
                        state=state,
                        cur_privq_params=cur_privq_params,
                        cur_privq_ema=cur_privq_ema,
                        actor_cfg=actor_cfg,
                        privq_cfg=privq_cfg,
                        bc_cfg=bc_cfg,
                        git_sha=git_sha,
                        step=step,
                        total_decisions=total_decisions,
                    )
                if want_swa:
                    swa_tracker.capture(
                        state.actor_params,
                        actor_cfg,
                        bc_cfg,
                        git_sha=git_sha,
                        step=step,
                        total_decisions=total_decisions,
                    )

                if want_log:
                    emit_bc_log_record(
                        metrics_path=metrics_path,
                        ctx=_make_log_ctx(cur_a_lr, cur_q_lr),
                        m_host=m_host,
                        val_res=val_res,
                        now=now,
                        t_run_start=t_run_start,
                        t_window_start=t_window_start,
                    )
                    t_window_start = time.perf_counter()
                    _reset_window()
                else:
                    t_window_start += time.perf_counter() - now

            cur_pkt, cur_hit_cap = nxt_pkt, nxt_hit_cap

        # Flush any deferred pure-log step and release any prefetched slot on early exit/preemption
        _flush_pending_log()
        if cur_pkt is not None and cur_pkt.slot_id >= 0 and pf is not None:
            jax.block_until_ready(cur_pkt.batch)
            pf.release_slot(cur_pkt.slot_id)

        # Final flush of latest & EMA checkpoints (+ fallback *.best if no val ran) and SWA average
        save_final_bc_checkpoints(
            out_dir,
            state=state,
            privq_state=privq_state,
            actor_cfg=actor_cfg,
            privq_cfg=privq_cfg,
            bc_cfg=bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
        )
        swa_tracker.finalize(
            state.actor_params,
            actor_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
        )

        total_sec = max(time.perf_counter() - t_run_start, 1.0e-6)
        raw_overall_dps = float(total_raw_decisions) / total_sec
        cand_ovf_final = resolve_cand_overflow_total(pf, batch_cand_overflow)
        print(
            f"[bc-tpu DONE] steps={step} dec={total_decisions} "
            f"({float(total_decisions) / total_sec:.0f} dec/s) "
            f"raw_dec={total_raw_decisions} ({raw_overall_dps:.0f} raw/s) "
            f"pq_st={privq_steps_done} mismatches={total_mismatches} "
            f"pq_mismatches={pq_mismatches} cand_overflow={cand_ovf_final} "
            f"best_val_ce={best_val_ce if math.isfinite(best_val_ce) else 0.0:.4f} "
            f"best_val_critic={best_val_critic if math.isfinite(best_val_critic) else 0.0:.4f}",
            flush=True,
        )
        exit_code = 0
    finally:
        if profiler_active:
            with contextlib.suppress(RuntimeError, OSError):
                jax.profiler.stop_trace()
        if pf is not None:
            with contextlib.suppress(RuntimeError, OSError):
                pf.close()
        if not bool(args.no_write_exitcode):
            with contextlib.suppress(OSError):
                _atomic_write_text(exitcode_path, f"{exit_code}\n")
    return exit_code
