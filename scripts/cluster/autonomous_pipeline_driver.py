#!/usr/bin/env python3
"""Self-contained multi-day autonomous ACES 4x H100 pipeline driver for Hydra3 v7.1.

Designed to run unattended across chained 48-hour Slurm jobs (--dependency=afterany)
even after interactive SSH certificates expire. Enforces:
  1. Distributed atomic active-job lock + graceful handoff protocol (including safe
     checkpoint-boundary takeover from legacy session jobs like 2498123).
  2. Immutable SHA-256-verified binary copied to node-local NVMe ($TMPDIR).
  3. Atomic NVMe unpack of tenhou-2026.tar with sentinel.
  4. In-cluster audit_v71.py RED circuit breaker (halts cleanly on RED, preventing
     chained jobs from burning SUs on a broken run) + crash-loop guard.
  5. Full resumable state machine:
       stage2_rl -> stage2_post_eval (SWA/best selection) ->
       phase5a_vrpo -> phase5b_hbr_psro -> phase5c_oorasu_ab -> completed
  6. Clean SIGTERM handling (#SBATCH --signal=B:TERM@300): forwards SIGTERM to
     hydra3 ppo so the current generation commits companions + latest.safetensors
     atomically, emits ppo_done, releases the active lock, and hands off seamlessly.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
MONITORING_DIR = SCRIPTS_DIR / "monitoring"
for _p in (str(SCRIPT_DIR), str(SCRIPTS_DIR), str(MONITORING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _pipeline import (  # noqa: E402
    H2H_PT10_NEUTRAL,
    ActiveJobLock,
    AutonomousPipelineDriver,
    TelemetrySampler,
    _atomic_copy,
    _atomic_write_json,
    _link_or_copy,
    _log,
    copy_ckpt_with_companions,
    default_plan,
    h2h_promotes,
    h2h_pt10_edge,
    read_ckpt_updates,
    read_safetensors_meta,
    run_audit_check,
    seed_league_dir_fast,
    sha256_file,
    slurm_has_pending_successor,
    slurm_job_is_active,
    stage_nvme_assets,
    tail_last_ppo_gen,
    verify_checkpoint_and_companions,
    wait_for_legacy_safe_boundary,
)

__all__ = [
    "H2H_PT10_NEUTRAL",
    "MONITORING_DIR",
    "REPO_ROOT",
    "SCRIPT_DIR",
    "ActiveJobLock",
    "AutonomousPipelineDriver",
    "TelemetrySampler",
    "_atomic_copy",
    "_atomic_write_json",
    "_link_or_copy",
    "_log",
    "copy_ckpt_with_companions",
    "default_plan",
    "h2h_promotes",
    "h2h_pt10_edge",
    "main",
    "read_ckpt_updates",
    "read_safetensors_meta",
    "run_audit_check",
    "seed_league_dir_fast",
    "sha256_file",
    "slurm_has_pending_successor",
    "slurm_job_is_active",
    "stage_nvme_assets",
    "subprocess",
    "tail_last_ppo_gen",
    "verify_checkpoint_and_companions",
    "wait_for_legacy_safe_boundary",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hydra3 v7.1 Autonomous Multi-Day ACES Pipeline Driver"
    )
    ap.add_argument("--plan", type=Path, required=True, help="Path to pipeline_plan.json")
    ap.add_argument(
        "--pipeline-root", type=Path, required=True, help="Pipeline state/lock directory"
    )
    ap.add_argument("--work-dir", type=Path, required=True, help="Node-local NVMe work directory")
    ap.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-auto-takeover-legacy", action="store_true")
    ap.add_argument("--write-default-plan", action="store_true")
    ap.add_argument("--root", type=Path, default=Path("/scratch/group/p.cis260466.000/u.sk348235"))
    ap.add_argument("--hydra-bin", type=Path, default=None)
    ap.add_argument("--binary-sha256", default="")
    args = ap.parse_args(argv)

    if args.write_default_plan:
        hbin = args.hydra_bin or (args.root / "bin" / "hydra3_stage2_p5")
        sha = args.binary_sha256 or (sha256_file(hbin) if hbin.exists() else "")
        _atomic_write_json(args.plan, default_plan(args.root, hbin, sha))
        _log(f"Wrote default pipeline plan -> {args.plan}")
        return 0

    drv = AutonomousPipelineDriver(
        args.plan,
        args.pipeline_root,
        args.work_dir,
        str(args.job_id),
        dry_run=args.dry_run,
        auto_takeover_legacy=not args.no_auto_takeover_legacy,
    )
    return drv.run()


if __name__ == "__main__":
    raise SystemExit(main())
