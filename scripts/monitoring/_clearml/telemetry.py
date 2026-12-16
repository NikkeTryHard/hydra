"""ClearML GPU/cluster telemetry, checkpoint sync, and Mortal-v4 gauntlet emitters."""

from __future__ import annotations

from typing import Any

from _common.gpu_telemetry import gpu_index, gpu_throttle_hex

from .charts_eval_bc import _event_dedup_check
from .lifecycle import _as_float, _as_int, _run_cmd


def _report_cluster_gpu_stats_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    """Report multi-GPU (e.g. 4x H100) + host + Slurm telemetry on unit-separated charts."""
    logger = task.get_logger()
    step = _as_int(rec.get("opt_step"))
    if step is None:
        step = int(state.get("current_iter") or 0)
    reported = False

    def rep(title: str, series: str, val: Any) -> None:
        nonlocal reported
        fv = _as_float(val)
        if fv is not None:
            logger.report_scalar(title, series, fv, iteration=step)
            reported = True

    gpus = rec.get("gpus")
    table_rows = [
        [
            "GPU",
            "Util %",
            "Mem %",
            "VRAM (MiB)",
            "Power (W)",
            "Temp (C)",
            "SM MHz",
            "Mem MHz",
            "PCIe",
            "Throttle",
        ]
    ]
    if isinstance(gpus, list) and gpus:
        for g in gpus:
            if not isinstance(g, dict):
                continue
            idx = gpu_index(g, 0)
            lbl = f"gpu{idx}"
            rep("System/H100 Util (%)", f"{lbl}_sm_pct", g.get("util_pct"))
            rep("System/H100 Mem Util (%)", f"{lbl}_mem_pct", g.get("mem_util_pct"))
            rep("System/H100 VRAM Used (MiB)", f"{lbl}_vram_mib", g.get("mem_used_mib"))
            rep("System/H100 Power per GPU (W)", f"{lbl}_power_w", g.get("power_w"))
            rep("System/H100 Temp (C)", f"{lbl}_temp_c", g.get("temp_c"))
            rep("System/H100 SM Clocks (MHz)", f"{lbl}_sm_mhz", g.get("sm_clk_mhz"))
            rep("System/H100 Mem Clocks (MHz)", f"{lbl}_mem_mhz", g.get("mem_clk_mhz"))
            table_rows.append(
                [
                    lbl,
                    f"{float(g.get('util_pct') or 0.0):.0f}",
                    f"{float(g.get('mem_util_pct') or 0.0):.0f}",
                    f"{float(g.get('mem_used_mib') or 0.0):.0f}/{float(g.get('mem_total_mib') or 0.0):.0f}",
                    f"{float(g.get('power_w') or 0.0):.1f}/{float(g.get('power_limit_w') or 0.0):.0f}",
                    f"{float(g.get('temp_c') or 0.0):.0f}",
                    f"{float(g.get('sm_clk_mhz') or 0.0):.0f}",
                    f"{float(g.get('mem_clk_mhz') or 0.0):.0f}",
                    f"G{g.get('pcie_gen', '?')}x{g.get('pcie_width', '?')}",
                    gpu_throttle_hex(g),
                ]
            )
        if len(table_rows) > 1:
            logger.report_table(
                title="System/H100 Live Telemetry",
                series="per_gpu",
                iteration=step,
                table_plot=table_rows,
            )

    # Aggregate 4-GPU summaries (unit-separated charts!)
    rep("System/H100 Util (%)", "mean_sm_pct", rec.get("mean_util_pct"))
    rep("System/H100 Util (%)", "min_sm_pct", rec.get("min_util_pct"))
    rep("System/H100 Mem Util (%)", "mean_mem_pct", rec.get("mean_mem_util_pct"))
    rep("System/H100 Power per GPU (W)", "mean_power_w", rec.get("mean_power_w"))
    rep("System/H100 Power per GPU (W)", "max_power_w", rec.get("max_power_w"))
    rep("System/H100 Total Power (W)", "total_power_w", rec.get("total_power_w"))
    rep("System/H100 Temp (C)", "max_temp_c", rec.get("max_temp_c"))
    rep("System/H100 SM Clocks (MHz)", "mean_sm_mhz", rec.get("mean_sm_clk_mhz"))
    rep("System/H100 SM Clocks (MHz)", "min_sm_mhz", rec.get("min_sm_clk_mhz"))
    rep("System/H100 VRAM Used (MiB)", "max_vram_mib", rec.get("max_vram_mib"))
    rep("System/H100 Throttle & Liveness", "throttle_any", rec.get("throttle_any"))
    rep(
        "System/H100 Throttle & Liveness", "pwr_cap_throttle_gpus", rec.get("pwr_cap_throttle_gpus")
    )
    rep("System/H100 Throttle & Liveness", "therm_throttle_gpus", rec.get("therm_throttle_gpus"))
    rep("System/H100 Throttle & Liveness", "pid_alive", rec.get("pid_alive"))
    rep("System/H100 Throttle & Liveness", "slurm_running", rec.get("slurm_running"))
    rep("System/Host CPU Load", "load_1m", rec.get("load_1m"))
    rep("System/Host CPU Load", "load_5m", rec.get("load_5m"))
    rep("System/Host Memory (GiB)", "hydra3_rss_gib", rec.get("hydra3_rss_gib"))
    rep("System/Host Memory (GiB)", "ram_used_gib", rec.get("ram_used_gib"))
    rep("System/Host NVMe (%)", "nvme_used_pct", rec.get("nvme_used_pct"))
    rep("System/Slurm Runtime (h)", "elapsed_h", rec.get("slurm_elapsed_h"))
    rep("System/Slurm Runtime (h)", "remaining_h", rec.get("slurm_remaining_h"))
    rep("System/Slurm Runtime (h)", "ssh_cert_hours_left", rec.get("ssh_cert_hours_left"))
    rep("System/Slurm Budget (SU)", "est_su_burned", rec.get("est_su_burned"))
    rep("System/Runtime (s)", "elapsed_s", rec.get("elapsed_s"))
    return reported


def _report_g4_gpu_stats_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    logger = task.get_logger()
    step = int(state.get("current_iter") or 0)
    field_map = (
        ("gpu_util_pct", "System/GPU Util (%)", "util_pct"),
        ("mem_used_mib", "System/GPU VRAM Used (MiB)", "vram_mib"),
        ("mem_total_mib", "System/GPU VRAM Total (MiB)", "vram_total_mib"),
        ("temp_c", "System/GPU Temp (C)", "temp_c"),
        ("power_w", "System/GPU Power (W)", "power_w"),
        ("pid_alive", "System/GPU Liveness", "pid_alive"),
    )
    reported = False
    for src_key, title, series in field_map:
        fv = _as_float(rec.get(src_key))
        if fv is not None:
            logger.report_scalar(title, series, fv, iteration=step)
            reported = True
    mem_used = _as_float(rec.get("mem_used_mib"))
    mem_tot = _as_float(rec.get("mem_total_mib"))
    if mem_used is not None and mem_tot is not None and mem_tot > 0.0:
        logger.report_scalar(
            "System/GPU Util (%)", "vram_util_pct", 100.0 * mem_used / mem_tot, iteration=step
        )
        reported = True
    elapsed = _as_float(rec.get("elapsed_s"))
    if elapsed is not None:
        logger.report_scalar("System/Runtime (s)", "elapsed_s", elapsed, iteration=step)
        reported = True
    return reported


def _report_checkpoint_synced_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    logger = task.get_logger()
    step = int(state.get("current_iter") or 0)
    rel_path = str(rec.get("rel_path") or rec.get("path") or "")
    local_path = str(rec.get("local_path") or "")
    sha256 = str(rec.get("sha256") or "")
    size_mib = _as_float(rec.get("size_mib"))
    if size_mib is not None:
        logger.report_scalar(
            "System/Checkpoints (MiB)", "synced_size_mib", size_mib, iteration=step
        )
    synced = state.setdefault("synced_checkpoints", [])
    if isinstance(synced, list):
        synced.append(
            {
                "iter": step,
                "rel_path": rel_path,
                "local_path": local_path,
                "size_mib": size_mib if size_mib is not None else 0.0,
                "sha256": sha256,
            }
        )
        rows = [["Iter", "Checkpoint", "Size (MiB)", "SHA-256 (16)", "Local Mirror Path"]]
        for item in synced[-32:]:
            rows.append(
                [
                    str(item.get("iter", 0)),
                    str(item.get("rel_path", "")),
                    f"{float(item.get('size_mib', 0.0)):.2f}",
                    str(item.get("sha256", ""))[:16],
                    str(item.get("local_path", "")),
                ]
            )
        table_series = str(rec.get("source") or "remote_to_local")
        logger.report_table(
            title="Checkpoints/Mirrored", series=table_series, iteration=step, table_plot=rows
        )
    logger.report_text(
        f"[CKPT SYNCED iter={step}] {rel_path} ({size_mib if size_mib is not None else 0.0:.2f} MiB, "
        f"sha256={sha256[:16]}) -> {local_path}",
        level=20,
        print_console=False,
    )
    return True


def _report_mortal_v4_eval_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    """Report external held-out 1v3 rotated duplicate-wall Mortal-v4 gauntlet metrics."""
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "mortal_v4_eval", str(gen)):
        return False

    logger = task.get_logger()
    nh = _as_int(rec.get("n_hanchans")) or _as_int(rec.get("hanchans")) or 2048
    tag = f"Eval Mortal-v4 ({nh}g)"

    def rep(title: str, series: str, val: Any, scale: float = 1.0) -> None:
        fv = _as_float(val)
        if fv is not None:
            logger.report_scalar(title, series, fv * scale, iteration=gen)

    # Strictly unit-separated charts so y-axes stay crisp.
    rep(f"{tag}/Mean Rank", "mean_rank", rec.get("mean_rank"))
    mr_ci = rec.get("mean_rank_ci95")
    if isinstance(mr_ci, list) and len(mr_ci) == 2:
        rep(f"{tag}/Mean Rank", "ci95_lo", mr_ci[0])
        rep(f"{tag}/Mean Rank", "ci95_hi", mr_ci[1])
    rep(f"{tag}/Mean Rank", "parity_2.50", 2.50)

    rep(f"{tag}/Phoenix D* (Dan)", "d_star_phoenix", rec.get("stable_rank_phoenix"))
    d_ci = rec.get("d_star_ci95")
    if isinstance(d_ci, list) and len(d_ci) == 2:
        rep(f"{tag}/Phoenix D* (Dan)", "ci95_lo", d_ci[0])
        rep(f"{tag}/Phoenix D* (Dan)", "ci95_hi", d_ci[1])
    rep(f"{tag}/Phoenix D* (Dan)", "parity_7.0d", 7.0)

    rep(f"{tag}/Delta Pt (7d 9d 10d)", "delta_pt_7d", rec.get("delta_pt_7d"))
    rep(f"{tag}/Delta Pt (7d 9d 10d)", "delta_pt_9d", rec.get("delta_pt_9d"))
    rep(f"{tag}/Delta Pt (7d 9d 10d)", "delta_pt_10d", rec.get("delta_pt_10d"))

    rep(f"{tag}/Rank Distribution (%)", "p1_pct", rec.get("p1"), 100.0)
    rep(f"{tag}/Rank Distribution (%)", "p2_pct", rec.get("p2"), 100.0)
    rep(f"{tag}/Rank Distribution (%)", "p3_pct", rec.get("p3"), 100.0)
    rep(f"{tag}/Rank Distribution (%)", "p4_pct", rec.get("p4"), 100.0)

    rep(f"{tag}/Style Rates (%)", "agari_pct", rec.get("agari_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "houjuu_pct", rec.get("houjuu_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "riichi_pct", rec.get("riichi_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "fuuro_pct", rec.get("fuuro_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "dama_agari_pct", rec.get("dama_agari_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "ryukyoku_pct", rec.get("ryukyoku_rate"), 100.0)

    rep(f"{tag}/Wall Time (s)", "wall_sec", rec.get("wall_sec"))

    hist = state.setdefault("mortal_v4_eval_history", [])
    if isinstance(hist, list):
        hist.append(
            {
                "gen": gen,
                "mean_rank": _as_float(rec.get("mean_rank")),
                "d_star": _as_float(rec.get("stable_rank_phoenix")),
                "pt7": _as_float(rec.get("delta_pt_7d")),
                "pt10": _as_float(rec.get("delta_pt_10d")),
                "p1": _as_float(rec.get("p1")),
                "p4": _as_float(rec.get("p4")),
                "agari": _as_float(rec.get("agari_rate")),
                "houjuu": _as_float(rec.get("houjuu_rate")),
                "riichi": _as_float(rec.get("riichi_rate")),
                "fuuro": _as_float(rec.get("fuuro_rate")),
            }
        )
        rows = [
            [
                "Gen",
                "Mean Rank",
                "D* (Dan)",
                "7d Pt",
                "10d Pt",
                "1st %",
                "4th %",
                "Agari %",
                "Houjuu %",
                "Riichi %",
                "Fuuro %",
            ]
        ]
        for h in hist[-40:]:
            rows.append(
                [
                    str(h["gen"]),
                    f"{h['mean_rank']:.4f}" if h["mean_rank"] is not None else "n/a",
                    f"{h['d_star']:.3f}" if h["d_star"] is not None else "n/a",
                    f"{h['pt7']:+.2f}" if h["pt7"] is not None else "n/a",
                    f"{h['pt10']:+.2f}" if h["pt10"] is not None else "n/a",
                    f"{100.0 * h['p1']:.2f}" if h["p1"] is not None else "n/a",
                    f"{100.0 * h['p4']:.2f}" if h["p4"] is not None else "n/a",
                    f"{100.0 * h['agari']:.2f}" if h["agari"] is not None else "n/a",
                    f"{100.0 * h['houjuu']:.2f}" if h["houjuu"] is not None else "n/a",
                    f"{100.0 * h['riichi']:.2f}" if h["riichi"] is not None else "n/a",
                    f"{100.0 * h['fuuro']:.2f}" if h["fuuro"] is not None else "n/a",
                ]
            )
        logger.report_table(
            title=f"{tag}/Scoreboard",
            series="vs_3x_mortal_v4_best",
            iteration=gen,
            table_plot=rows,
        )
    return True


def _poll_system_metrics(
    task: Any, iteration: int, elapsed_s: float, *, include_local_gpu: bool = True
) -> None:
    """Report System/GPU split by unit against iteration=current_step_or_gen."""
    logger = task.get_logger()
    logger.report_scalar("System/Runtime (s)", "elapsed_s", float(elapsed_s), iteration=iteration)
    if not include_local_gpu:
        return
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ],
        timeout=5.0,
    )
    first = out.splitlines()[0] if out else ""
    parts = [p.strip() for p in first.split(",")]
    if len(parts) == 6:
        specs = (
            ("System/GPU Util (%)", "util_pct"),
            ("System/GPU VRAM Used (MiB)", "vram_mib"),
            ("System/GPU Power (W)", "power_w"),
            ("System/GPU Temp (C)", "temp_c"),
            ("System/GPU Clocks (MHz)", "sm_clk_mhz"),
            ("System/GPU Clocks (MHz)", "mem_clk_mhz"),
        )
        for (title, lbl), raw in zip(specs, parts, strict=True):
            fv = _as_float(raw)
            if fv is not None:
                logger.report_scalar(title, lbl, fv, iteration=iteration)
