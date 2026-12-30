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
from hydra3_tpu.cli.train_bc.config import build_run_configs_from_args, wsd_lr_bc
from hydra3_tpu.cli.train_bc.eval_loop import run_validation
from hydra3_tpu.cli.train_bc.io_utils import _atomic_write_text
from hydra3_tpu.cli.train_bc.loader import (
    build_synthetic_device_slots,
    create_train_prefetcher,
    fetch_next_device_batch,
    host_privq_dict_to_device_batch,
)
from hydra3_tpu.cli.train_bc.log_utils import (
    PQ_METRIC_KEYS,
    emit_log_record,
    materialize_metrics,
)
from hydra3_tpu.cli.train_bc.state import (
    _resolve_bc_worker_counts,
    init_bc_runtime_components,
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
        backend = runtime.backend
        kcfg = runtime.kcfg
        device = runtime.device
        git_sha = runtime.git_sha
        eff_privq_bs = runtime.eff_privq_bs
        compact_privq = runtime.compact_privq
        actor_bc_cfg = runtime.actor_bc_cfg
        state = runtime.state
        privq_state = runtime.privq_state
        train_step_fn = runtime.train_step_fn
        privq_step_fn = runtime.privq_step_fn
        eval_step_fn = runtime.eval_step_fn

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

        init_privq_p = privq_state.privq_params if privq_state is not None else state.privq_params
        n_actor_params = count_params(state.actor_params)
        n_privq_params = count_params(init_privq_p) if init_privq_p is not None else 0
        print(
            f"[bc-tpu-v72] platform={kcfg.platform} chip={kcfg.chip_name} backend={backend} "
            f"actor={actor_cfg.preset}({n_actor_params}) "
            f"privq={privq_cfg.preset if bc_cfg.train_privq else 'off'}({n_privq_params}) "
            f"wire=v{bc_cfg.wire_version} ev={bc_cfg.max_events} "
            f"B={bc_cfg.batch_size}x{bc_cfg.grad_accum}={bc_cfg.global_batch} "
            f"compact_privq={int(compact_privq)} privq_B={eff_privq_bs} "
            f"drop_forced={int(bool(args.drop_forced))} "
            f"opt={bc_cfg.opt_mode} pure_v={int(bc_cfg.pure_v_mode)} "
            f"s3={int(actor_cfg.enable_s3_equiv)} dgb={int(actor_cfg.directed_graph_bias)} "
            f"cd={int(actor_cfg.enable_cand_direct)} "
            f"retro={int(actor_cfg.retro_event_pool)} "
            f"retro_res={int(actor_cfg.retro_event_residual)} "
            f"assign4x4={int(privq_cfg.uses_critic_assign4x4)} "
            f"readout={actor_cfg.readout_mode}({actor_cfg.readout_tile_slots}) "
            f"aug={int(args.augment_mode)} fact_a={int(bc_cfg.privq_factorization_a)} "
            f"workers={eff_rust_workers}+{eff_encode_workers} "
            f"train_games={train_games} val_games={val_games} sched_steps={sched_total_steps}",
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

        cur_pkt = fetch_next_device_batch(
            0,
            args=args,
            max_steps=max_steps,
            synth_dev_slots=synth_dev_slots,
            synth_ev_trunc_counts=synth_ev_trunc_counts,
            pf=pf,
            bc_cfg=bc_cfg,
            actor_cfg=actor_cfg,
            actor_bc_cfg=actor_bc_cfg,
            device=device,
        )
        best_val_ce = float("inf")
        best_val_critic = float("inf")
        total_decisions = 0
        total_raw_decisions = 0
        total_mismatches = 0
        pq_mismatches = 0
        privq_steps_done = 0
        window_decisions = 0
        window_raw_decisions = 0
        window_mismatches = 0
        window_ev_trunc = 0
        window_rust_ms = 0.0
        window_encode_ms = 0.0
        window_h2d_ms = 0.0
        window_host_wait_ms = 0.0
        window_steps = 0
        step = 0

        last_pq_metrics_dev: dict[str, jax.Array] | None = None
        last_pq_host: dict[str, float] = dict.fromkeys(PQ_METRIC_KEYS, 0.0)
        pending_log: (
            tuple[dict[str, Any], dict[str, jax.Array], dict[str, jax.Array] | None] | None
        ) = None

        t_run_start = time.perf_counter()
        t_window_start = t_run_start
        prev_metrics_dev: dict[str, jax.Array] | None = None

        def _drain_ready_privq(*, cur_q_lr: float, wait_eof: bool = False) -> None:
            nonlocal privq_state, last_pq_metrics_dev, privq_steps_done, pq_mismatches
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
                if pq_valid <= 0:
                    pf.release_privq_slot(pq_slot)
                    continue
                pq_dev = host_privq_dict_to_device_batch(pq_raw, device, privq_cfg, bc_cfg)
                privq_state, last_pq_metrics_dev = privq_step_fn(
                    privq_state,
                    pq_dev,
                    np.float32(cur_q_lr),
                )
                jax.block_until_ready(pq_dev)
                pf.release_privq_slot(pq_slot)
                privq_steps_done += 1

        def _flush_pending_log() -> bool:
            nonlocal pending_log, t_window_start
            if pending_log is None:
                return False
            ctx, p_m_dev, p_pq_m_dev = pending_log
            pending_log = None
            m_host = materialize_metrics(
                p_m_dev,
                p_pq_m_dev,
                compact_privq=compact_privq,
                last_pq_host=last_pq_host,
            )
            now = time.perf_counter()
            emit_log_record(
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

        while cur_pkt is not None and not preempt_requested:
            if max_steps > 0 and step >= max_steps:
                if cur_pkt.slot_id >= 0 and pf is not None:
                    jax.block_until_ready(cur_pkt.batch)
                    pf.release_slot(cur_pkt.slot_id)
                cur_pkt = None
                break

            step += 1
            cur_a_lr = wsd_lr_bc(
                bc_cfg.actor_lr,
                bc_cfg.lr_min_ratio,
                bc_cfg.warmup_frac,
                bc_cfg.wsd_stable_frac,
                step,
                sched_total_steps,
            )
            cur_q_lr = wsd_lr_bc(
                bc_cfg.critic_lr,
                bc_cfg.lr_min_ratio,
                bc_cfg.warmup_frac,
                bc_cfg.wsd_stable_frac,
                step,
                sched_total_steps,
            )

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
            state, cur_metrics_dev = train_step_fn(
                state,
                cur_pkt.batch,
                np.float32(cur_a_lr),
                np.float32(cur_q_lr),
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
            window_decisions += cur_pkt.valid_count
            window_raw_decisions += raw_cur
            window_mismatches += cur_pkt.mismatches
            window_ev_trunc += cur_pkt.ev_trunc_count
            window_rust_ms += cur_pkt.rust_ms
            window_encode_ms += cur_pkt.encode_ms
            window_h2d_ms += cur_pkt.h2d_ms
            window_host_wait_ms += cur_pkt.host_wait_ms
            window_steps += 1

            is_last = (max_steps > 0 and step >= max_steps) or preempt_requested
            want_val = (
                (not args.synthetic_bench)
                and val_games > 0
                and int(args.val_every) > 0
                and int(args.val_max_decisions) > 0
                and ((step % int(args.val_every)) == 0 or is_last)
            )
            want_save = int(args.save_every) > 0 and ((step % int(args.save_every)) == 0)
            want_log = (
                step == 1
                or is_last
                or want_val
                or (int(args.log_every) > 0 and (step % int(args.log_every)) == 0)
            )
            want_prof_end = profile_window is not None and step == profile_window[1]

            # Overlap next batch fetch + H2D transfer WHILE TPU executes `train_step_fn`!
            corpus_eof = False
            if not is_last:
                nxt_pkt = fetch_next_device_batch(
                    step,
                    args=args,
                    max_steps=max_steps,
                    synth_dev_slots=synth_dev_slots,
                    synth_ev_trunc_counts=synth_ev_trunc_counts,
                    pf=pf,
                    bc_cfg=bc_cfg,
                    actor_cfg=actor_cfg,
                    actor_bc_cfg=actor_bc_cfg,
                    device=device,
                )
                if nxt_pkt is None and (not args.synthetic_bench):
                    corpus_eof = True
            else:
                nxt_pkt = None

            # Drain ready compacted PrivQ batches again after prefetching next Actor batch
            # (and block-drain the final partial PrivQ batch at natural corpus EOF before val/save).
            if compact_privq and (not args.synthetic_bench):
                _drain_ready_privq(cur_q_lr=cur_q_lr, wait_eof=corpus_eof)

            if nxt_pkt is None:
                is_last = True
                want_log = True
                if (
                    (not args.synthetic_bench)
                    and val_games > 0
                    and int(args.val_every) > 0
                    and int(args.val_max_decisions) > 0
                ):
                    want_val = True

            pure_log_only = (
                want_log
                and (not want_val)
                and (not want_save)
                and (not is_last)
                and (not want_prof_end)
            )

            # Keep max 2 steps in flight on TPU HBM; full sync only on val/save/last/profile-end.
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
                and (not is_last)
            ):
                jax.block_until_ready(prev_metrics_dev)
            prev_metrics_dev = cur_metrics_dev

            if pure_log_only:
                pending_log = (
                    {
                        "step": step,
                        "total_decisions": total_decisions,
                        "total_raw_decisions": total_raw_decisions,
                        "total_mismatches": total_mismatches,
                        "pq_mismatches": pq_mismatches,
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
                        "cur_a_lr": cur_a_lr,
                        "cur_q_lr": cur_q_lr,
                    },
                    cur_metrics_dev,
                    last_pq_metrics_dev,
                )
                last_pq_metrics_dev = None
                window_decisions = 0
                window_raw_decisions = 0
                window_mismatches = 0
                window_ev_trunc = 0
                window_rust_ms = 0.0
                window_encode_ms = 0.0
                window_h2d_ms = 0.0
                window_host_wait_ms = 0.0
                window_steps = 0
            elif want_log or want_val or want_save:
                m_host = materialize_metrics(
                    cur_metrics_dev,
                    last_pq_metrics_dev,
                    compact_privq=compact_privq,
                    last_pq_host=last_pq_host,
                )
                last_pq_metrics_dev = None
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

                if want_log:
                    sync_ctx = {
                        "step": step,
                        "total_decisions": total_decisions,
                        "total_raw_decisions": total_raw_decisions,
                        "total_mismatches": total_mismatches,
                        "pq_mismatches": pq_mismatches,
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
                        "cur_a_lr": cur_a_lr,
                        "cur_q_lr": cur_q_lr,
                    }
                    emit_log_record(
                        metrics_path=metrics_path,
                        ctx=sync_ctx,
                        m_host=m_host,
                        val_res=val_res,
                        now=now,
                        t_run_start=t_run_start,
                        t_window_start=t_window_start,
                    )

                # Reset window stats AFTER validation/save so next window measures pure training speed.
                t_window_start = time.perf_counter()
                window_decisions = 0
                window_raw_decisions = 0
                window_mismatches = 0
                window_ev_trunc = 0
                window_rust_ms = 0.0
                window_encode_ms = 0.0
                window_h2d_ms = 0.0
                window_host_wait_ms = 0.0
                window_steps = 0

            cur_pkt = nxt_pkt

        # Flush any deferred pure-log step and release any prefetched slot on early exit/preemption
        _flush_pending_log()
        if cur_pkt is not None and cur_pkt.slot_id >= 0 and pf is not None:
            jax.block_until_ready(cur_pkt.batch)
            pf.release_slot(cur_pkt.slot_id)

        # Final flush of latest & EMA checkpoints (+ fallback *.best if no val ran)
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

        total_sec = max(time.perf_counter() - t_run_start, 1.0e-6)
        raw_overall_dps = float(total_raw_decisions) / total_sec
        print(
            f"[bc-tpu DONE] steps={step} dec={total_decisions} "
            f"({float(total_decisions) / total_sec:.0f} dec/s) "
            f"raw_dec={total_raw_decisions} ({raw_overall_dps:.0f} raw/s) "
            f"pq_st={privq_steps_done} mismatches={total_mismatches} "
            f"pq_mismatches={pq_mismatches} "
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
