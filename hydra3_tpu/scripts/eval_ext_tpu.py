"""Canonical 8,192g Double-Buffered TPU External Evaluator CLI (ADR-V72-054).

Runs Hero Hydra3 v7.2/v7.3 against Mortal-0308 (FP32), Epsilon-Prism v760 (TF32),
Hydra 7.1.1 (BF16), or Hydra 7.2/v7.3 (BF16) natively on TPU v6e-1 with 100% CUDA-compatible
mirror-quad seeding (`seed 91000` / `81000`), bidirectional `1v3`/`3v1`, K=8 cross-fitted
20-ch AIVAT ridge, Student-t 95% CIs, Hotelling T^2, Hausman z, pure 1v3 combat telemetry,
optional XProf capture, and ClearML-compatible JSON output.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _parse_buckets(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Native TPU v6e-1 canonical external evaluator (Mortal / Epsilon / v71 / v72)."
    )
    ap.add_argument(
        "--cand-ckpt",
        default="",
        help="Hero Hydra3 v7.2/v7.3 safetensors checkpoint (optional when --cand-ckpts is set).",
    )
    ap.add_argument(
        "--cand-ckpts",
        default="",
        help="Optional comma-separated list of same-arch Hero checkpoints reusing compiled JITs/pool.",
    )
    ap.add_argument(
        "--cand-rec-loops",
        type=int,
        default=0,
        help="Override Hero test-time rec_loops K_test (0 = use checkpoint's K_train).",
    )
    ap.add_argument(
        "--ktest-diag-json",
        default="",
        help="Optional JSON path for K_test in {1,2,3,4} loop convergence diagnostics (seed 81000).",
    )
    ap.add_argument(
        "--cand-arch",
        default="auto",
        help="Hero v7.2/v7.3 preset or 'auto' to infer from checkpoint (default: auto).",
    )
    ap.add_argument("--cand-prec", default="bf16", choices=("bf16", "tf32", "fp32"))
    ap.add_argument(
        "--wire-version",
        type=int,
        default=6,
        choices=(6, 7, 8),
        help="Hero wire version (6=Hydra 7.2 default, 7=Hydra 7.3, 8=v6_ext16).",
    )
    ap.add_argument(
        "--opp-type",
        required=True,
        choices=("mortal0308", "epsilon760", "v71", "v72"),
        help="Opponent engine family.",
    )
    ap.add_argument("--opp-ckpt", required=True, help="Opponent checkpoint / weights path.")
    ap.add_argument(
        "--opp-arch",
        default="auto",
        help="Opponent v7.2/v7.3 preset or 'auto' to infer from checkpoint (when --opp-type v72; default: auto).",
    )
    ap.add_argument(
        "--opp-wire-version",
        type=int,
        default=6,
        choices=(6, 7, 8),
        help="Opponent wire version when --opp-type v72 (6=Hydra 7.2 default, 7=Hydra 7.3, 8=v6_ext16).",
    )
    ap.add_argument(
        "--opp-prec",
        default="auto",
        choices=("auto", "fp32", "tf32", "bf16"),
        help="Opponent precision (auto -> fp32 mortal0308, tf32 epsilon760, bf16 v71/v72).",
    )
    ap.add_argument(
        "--opp-fp32",
        action="store_true",
        help="Force IEEE FP32 precision for opponent (always default for mortal0308).",
    )
    ap.add_argument("--tables", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--games", type=int, default=8192, help="Total games (default: 8192).")
    ap.add_argument(
        "--cohort-batch",
        "--batch-games",
        dest="cohort_batch",
        type=int,
        default=512,
        help="Concurrent games per ping-pong cohort (2 cohorts active; default: 512).",
    )
    ap.add_argument(
        "--nn-buckets",
        default="",
        help="Optional comma-separated static B_nn capacities (e.g. '256,512,1024').",
    )
    ap.add_argument(
        "--p2-buckets",
        default="32,128",
        help="Static Pass-2 batch buckets for Mortal Riichi/Kan select (default: '32,128').",
    )
    ap.add_argument("--seed", type=int, default=91000, help="Mirror-quad eval seed (91000/81000).")
    ap.add_argument(
        "--bidirectional",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run symmetric 1v3 + 3v1 bidirectional evaluation (default: enabled).",
    )
    ap.add_argument(
        "--indep-dir-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use independent 64-bit salt for 3v1 direction (ADR-V72-038; default: enabled).",
    )
    ap.add_argument(
        "--use-aivat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable K=8 cross-fitted 20-ch Tier-0++ AIVAT ridge (default: enabled).",
    )
    ap.add_argument("--uma-lambda", type=float, default=8.5)
    ap.add_argument(
        "--utility-mode",
        default="arena",
        choices=("arena", "tenhou", "mean_rank", "chase1", "avoid4"),
    )
    ap.add_argument(
        "--kernel-backend",
        default="tier2",
        choices=("xla", "tier15", "tier2"),
        help="Hero v7.2 TPU kernel backend (default: tier2).",
    )
    ap.add_argument(
        "--scoped-vmem-kib",
        type=int,
        default=98304,
        help="XLA TPU scoped VMEM limit KiB applied before JAX init (default: 98304).",
    )
    ap.add_argument("--num-threads", type=int, default=0, help="Host C++ worker threads (0=auto).")
    ap.add_argument(
        "--max-ticks",
        type=int,
        default=0,
        help="Maximum ping-pong ticks (0=auto-scale >= n_cohorts * n_waves * 4096, min 16384).",
    )
    ap.add_argument("--json-out", default="", help="Output path for ClearML-compatible JSON.")
    ap.add_argument(
        "--dump-replays-out",
        default="",
        help="Optional JSONL path for opt-in per-hand/per-turn Hero replay traces (off when empty).",
    )
    ap.add_argument(
        "--dump-replays-games",
        type=int,
        default=0,
        help="Number of completed games to trace into --dump-replays-out (0=disabled, 1v3 first).",
    )
    ap.add_argument(
        "--profile-xprof-dir",
        default="",
        help="Optional directory for steady-state JAX/XProf trace capture.",
    )
    ap.add_argument("--profile-xprof-start-tick", type=int, default=20)
    ap.add_argument("--profile-xprof-ticks", type=int, default=40)
    ap.add_argument(
        "--agari-certified",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply RC-7 AgariOrder.CERTIFIED greedy mask to Hero logits (default: disabled).",
    )
    ap.add_argument(
        "--dual-agari-report",
        action="store_true",
        help="Run raw eval then +AgariOrder.CERTIFIED on identical seed and attach dual metrics.",
    )
    ap.add_argument("--clearml-log", action="store_true", help="Upload --json-out to ClearML.")
    ap.add_argument("--clearml-project", default="Hydra3/v7.2")
    ap.add_argument("--clearml-name", default="")
    ap.add_argument("--clearml-iter", type=int, default=0)
    ap.add_argument("--clearml-tags", default="v7.2,tpu,eval,plackett_luce,aivat")
    return ap


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return 0.0 if fv == 0.0 else fv


def _extract_pl120_decomp(rec: dict[str, Any]) -> tuple[float, float, float, float] | None:
    sources: list[dict[str, Any]] = []
    decomp = rec.get("pl120_decomp")
    if isinstance(decomp, dict):
        sources.append(decomp)
    sources.append(rec)
    for src in sources:
        d_first = _finite_float(src.get("pl120_first"))
        d_top2 = _finite_float(src.get("pl120_top2"))
        d_avoid4 = _finite_float(src.get("pl120_avoid4"))
        if d_first is not None and d_top2 is not None and d_avoid4 is not None:
            d_total = _finite_float(src.get("pl120_total"))
            if d_total is None:
                raw_sum = d_first + d_top2 + d_avoid4
                d_total = 0.0 if raw_sum == 0.0 else raw_sum
            return d_first, d_top2, d_avoid4, d_total
    return None


def _print_summary(rec: dict[str, Any]) -> None:
    pl120 = float(rec["aivat_arena_pl120"])
    pl120_se = float(rec["aivat_arena_pl120_se"])
    ci_lo = 120.0 * float(rec["arena_pl_raw_ci95_lo"])
    ci_hi = 120.0 * float(rec["arena_pl_raw_ci95_hi"])
    cs_lo = float(rec["arena_pl120_cs95_lo"])
    cs_hi = float(rec["arena_pl120_cs95_hi"])
    wire_v = int(rec.get("wire_version", rec.get("cand_wire_version", 6)))
    opp_wire_v = int(rec.get("opp_wire_version", 6))
    wire_tag = f" wire=v{wire_v}/v{opp_wire_v}" if (wire_v >= 7 or opp_wire_v >= 7) else ""
    print(
        f"[eval-ext-tpu] opp={rec['opp_type']}({rec['opp_prec']}){wire_tag} "
        f"games={rec['games_completed']} quads={rec['quads_completed']} "
        f"seed={rec['seed']} bidir={rec['bidirectional']} "
        f"speed={rec['games_per_sec']:.2f} g/s wall={rec['eval_wall_s']:.2f}s"
    )
    print(
        f"  PL120: {pl120:+.2f} +/- {pl120_se:.2f} "
        f"(95% t-CI [{ci_lo:+.2f}, {ci_hi:+.2f}], AsympCS95 [{cs_lo:+.2f}, {cs_hi:+.2f}])"
    )
    pl120_parts = _extract_pl120_decomp(rec)
    if pl120_parts is not None:
        d_first, d_top2, d_avoid4, d_total = pl120_parts
        print(
            f"  PL120-Decomp: 1st={d_first:+.2f} | Top2={d_top2:+.2f} | "
            f"Avoid4={d_avoid4:+.2f} (sum={d_total:+.2f})"
        )
    print(
        f"  pt7d={rec['pt_7d']:+.2f} +/- {rec['pt_7d_se']:.2f} | "
        f"pt9d_rel={rec['pt_9d_rel']:+.2f} | "
        f"MR={rec['mean_rank']:.4f} +/- {rec['mean_rank_se']:.4f} | "
        f"HDan={rec['stable_dan_houou']:.2f}d"
    )
    print(
        f"  AIVAT: applied={rec['aivat_applied']} VR={rec['aivat_vr_factor']:.2f}x "
        f"OOF_R2={rec['aivat_oof_r2']:.4f} lam={rec['aivat_best_lambda']:.2f} "
        f"Hotelling_p={rec['aivat_hotelling_p']:.3e} Hausman_z={rec['aivat_hausman_z']:+.2f} "
        f"max|z|={rec['aivat_max_abs_z']:.2f}"
    )
    if int(rec.get("combat_kyokus", 0)) > 0:
        print(
            f"  Combat(1v3, {rec['combat_kyokus']} kyokus): "
            f"win={100.0 * rec['win_rate']:.2f}% tsumo={100.0 * rec['tsumo_rate']:.2f}% "
            f"dealin={100.0 * rec['dealin_rate']:.2f}% riichi={100.0 * rec['riichi_rate']:.2f}% "
            f"call={100.0 * rec['call_rate']:.2f}% dama={100.0 * rec['dama_rate']:.2f}%"
        )
    cert_ev = rec.get("agari_certified_eval")
    if isinstance(cert_ev, dict):
        c_pl120 = float(cert_ev["aivat_arena_pl120"])
        c_se = float(cert_ev["aivat_arena_pl120_se"])
        d_pl120 = float(rec.get("agari_certified_delta_pl120", c_pl120 - pl120))
        c_cb = float(
            rec.get(
                "agari_certified_cert_bottom_win_share",
                cert_ev.get("cert_bottom_win_share", 0.0),
            )
        )
        print(
            f"  +AgariCert: PL120={c_pl120:+.2f} +/- {c_se:.2f} "
            f"(delta={d_pl120:+.2f}) | CertBottomWinShare={100.0 * c_cb:.2f}%"
        )
    multi = rec.get("multi_ckpt_results")
    if isinstance(multi, list) and len(multi) > 1:
        print(f"  Multi-Ckpt Curve ({len(multi)} checkpoints, reused JITs/pool):")
        for idx, r_i in enumerate(multi):
            print(
                f"    [{idx}] {Path(str(r_i.get('cand_ckpt', ''))).name}: "
                f"PL120={float(r_i['aivat_arena_pl120']):+.2f} +/- "
                f"{float(r_i['aivat_arena_pl120_se']):.2f} "
                f"MR={float(r_i['mean_rank']):.4f} "
                f"wall={float(r_i['eval_wall_s']):.1f}s"
            )
    kdiag = rec.get("ktest_diag")
    if isinstance(kdiag, dict) and int(kdiag.get("num_turns", 0)) > 0:
        tr = kdiag.get("transitions", {})
        t12 = tr.get("1->2", {})
        t23 = tr.get("2->3", {})
        print(
            f"  K_test Diag ({int(kdiag['num_turns'])} turns, K_train={int(kdiag.get('k_train', 1))}): "
            f"KL(1->2)={float(t12.get('kl_mean', 0.0)):.4f} (flip={100.0 * float(t12.get('p_flip', 0.0)):.1f}%) | "
            f"KL(2->3)={float(t23.get('kl_mean', 0.0)):.4f} (flip={100.0 * float(t23.get('p_flip', 0.0)):.1f}%) | "
            f"overthink={bool(kdiag.get('overthinking_flag', False))} "
            f"dead_loop={bool(kdiag.get('dead_loop_flag', False))}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cand_ckpts_t = tuple(tok.strip() for tok in str(args.cand_ckpts).split(",") if tok.strip())
    cand_ckpt_eff = str(args.cand_ckpt).strip() or (cand_ckpts_t[0] if cand_ckpts_t else "")
    if not cand_ckpt_eff:
        raise ValueError("Must provide --cand-ckpt or --cand-ckpts")
    if args.clearml_log and not args.json_out:
        raise ValueError("--clearml-log requires --json-out <path>")

    # Configure TPU scoped VMEM BEFORE importing JAX so Mosaic Pallas kernels keep full VMEM.
    cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur_libtpu:
        os.environ["LIBTPU_INIT_ARGS"] = (
            cur_libtpu + f" --xla_tpu_scoped_vmem_limit_kib={int(args.scoped_vmem_kib)}"
        ).strip()
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
        os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

    tpu_pkg_root = Path(__file__).resolve().parents[1]
    if str(tpu_pkg_root) not in sys.path:
        sys.path.insert(0, str(tpu_pkg_root))

    from hydra3_tpu.ext.eval_ext_tpu import (
        ExtEvalConfig,
        atomic_write_json,
        evaluate_ext_tpu,
    )

    wire_v = int(args.wire_version)
    opp_wire_v = int(args.opp_wire_version)
    cfg = ExtEvalConfig(
        cand_ckpt=cand_ckpt_eff,
        cand_arch=str(args.cand_arch),
        cand_prec=str(args.cand_prec),
        cand_wire_version=wire_v,
        cand_rec_loops=int(args.cand_rec_loops),
        cand_ckpts=cand_ckpts_t,
        ktest_diag_json=str(args.ktest_diag_json),
        opp_type=str(args.opp_type),
        opp_ckpt=str(args.opp_ckpt),
        opp_arch=str(args.opp_arch),
        opp_prec=str(args.opp_prec),
        opp_fp32=bool(args.opp_fp32),
        opp_wire_version=opp_wire_v,
        tables_dir=str(args.tables_dir),
        games=int(args.games),
        cohort_batch=int(args.cohort_batch),
        nn_buckets=_parse_buckets(args.nn_buckets),
        p2_buckets=_parse_buckets(args.p2_buckets),
        seed=int(args.seed),
        bidirectional=bool(args.bidirectional),
        indep_dir_seeds=bool(args.indep_dir_seeds),
        use_aivat=bool(args.use_aivat),
        uma_lambda=float(args.uma_lambda),
        utility_mode=str(args.utility_mode),
        kernel_backend=args.kernel_backend,
        num_threads=int(args.num_threads),
        max_ticks=int(args.max_ticks),
        json_out="",
        dump_replays_out=str(args.dump_replays_out),
        dump_replays_games=int(args.dump_replays_games),
        profile_xprof_dir=str(args.profile_xprof_dir),
        profile_xprof_start_tick=int(args.profile_xprof_start_tick),
        profile_xprof_ticks=int(args.profile_xprof_ticks),
        enable_agari_certified=bool(args.agari_certified),
        dual_agari_report=bool(args.dual_agari_report),
    )

    summary = evaluate_ext_tpu(cfg)
    summary["wire_version"] = int(summary.get("cand_wire_version", wire_v))
    summary["opp_wire_version"] = int(summary.get("opp_wire_version", opp_wire_v))
    if args.json_out:
        atomic_write_json(args.json_out, summary)
    _print_summary(summary)

    if args.clearml_log:
        repo_root = Path(__file__).resolve().parents[2]
        log_script = repo_root / "scripts" / "v72_clearml_eval_log.py"
        resolved_cand_arch = str(summary.get("cand_arch") or args.cand_arch)
        task_name = (
            args.clearml_name or f"tpu_eval_{resolved_cand_arch}_vs_{args.opp_type}_s{args.seed}"
        )
        cmd = [
            sys.executable,
            str(log_script),
            "--project",
            str(args.clearml_project),
            "--name",
            task_name,
            "--iter",
            str(int(args.clearml_iter)),
            "--tags",
            str(args.clearml_tags),
            str(args.json_out),
        ]
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
