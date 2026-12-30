#!/usr/bin/env python3
"""Automatic local-GPU held-out Mortal-v4 Best evaluation daemon for Stage-2 RL runs.

Watches a locally mirrored Stage-2 RL checkpoint directory (`<run-root>/ckpts/`)
populated by `remote_clearml_bridge.py` and, every `--every-gens` generations
(default 10), snapshots the SHA-256-verified checkpoint and runs a deterministic
FP32 1v3 rotated duplicate-wall gauntlet (`legacy/scripts/eval_mortal_v4.py`) on the local
GPU under CUDA MPS with zero impact on remote cluster training.

Emits structured `mortal_v4_eval` JSONL records to:
  1. `<run-root>/eval_mortal_v4/mortal_v4_evals.jsonl` (archival log)
  2. `<run-root>/logs/metrics.jsonl` (single POSIX O_APPEND write so the live
     ClearML tailer plots every milestone onto the active RL task automatically)
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _common.safetensors_io import read_safetensors_meta, sha256_file  # noqa: E402

EVAL_SCRIPT = REPO_ROOT / "legacy" / "scripts" / "eval_mortal_v4.py"
_STOP = False
_READ_ERRS = (OSError, ValueError, KeyError, struct.error, json.JSONDecodeError)


def _on_signal(_signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [mortal-eval-daemon] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    return sha256_file(path, chunk_size=4 << 20)


def _read_ckpt_meta(path: Path) -> dict[str, Any]:
    return read_safetensors_meta(path)


def _expected_sha(ckpt_path: Path) -> str | None:
    sha_p = ckpt_path.with_name(ckpt_path.name + ".sha256")
    if not sha_p.exists():
        return None
    try:
        toks = sha_p.read_text(encoding="utf-8").strip().split()
    except OSError:
        return None
    return toks[0] if toks else None


def _atomic_append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
    lock_p = path.parent / f".{path.name}.lock"
    with lock_p.open("a+b") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, raw)
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _load_evaluated_gens(archive_jsonl: Path) -> set[int]:
    done: set[int] = set()
    if not archive_jsonl.exists():
        return done
    for ln in archive_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            continue
        g = d.get("generation")
        if isinstance(g, int):
            done.add(g)
    return done


def _emit_eval_record(
    *,
    gen: int,
    opt_step: int,
    ckpt_sha: str,
    metrics: dict[str, Any],
    archive_jsonl: Path,
    metrics_jsonl: Path,
) -> None:
    rec = dict(metrics)
    rec["event"] = "mortal_v4_eval"
    rec["ts_unix"] = round(time.time(), 2)
    rec["generation"] = int(gen)
    rec["opt_step"] = int(opt_step)
    rec["ckpt_sha256"] = ckpt_sha
    _atomic_append_jsonl(archive_jsonl, rec)
    if metrics_jsonl.parent.exists():
        _atomic_append_jsonl(metrics_jsonl, rec)


def _snapshot_verified_ckpt(latest_ckpt: Path, dst_dir: Path) -> tuple[Path, int, int, str] | None:
    """Copy `latest.safetensors` atomically if SHA-256 verified and return (path, gen, opt_step, sha)."""
    if not latest_ckpt.exists():
        return None
    exp_sha = _expected_sha(latest_ckpt)
    try:
        meta = _read_ckpt_meta(latest_ckpt)
        gen = int(meta.get("updates") or 0)
    except _READ_ERRS:
        return None
    if gen <= 0:
        return None

    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst_dir / f"gen_{gen:04d}.part"
    dst = dst_dir / f"gen_{gen:04d}.safetensors"
    try:
        shutil.copy2(latest_ckpt, tmp)
        sha = _sha256_file(tmp)
        if exp_sha and sha != exp_sha:
            # Checkpoint rotated mid-copy; retry on next poll tick.
            tmp.unlink(missing_ok=True)
            return None
        meta_copied = _read_ckpt_meta(tmp)
        gen_copied = int(meta_copied.get("updates") or 0)
        opt_copied = int(meta_copied.get("opt_step") or 0)
        if gen_copied != gen:
            tmp.unlink(missing_ok=True)
            return None
        tmp.replace(dst)
    except _READ_ERRS:
        tmp.unlink(missing_ok=True)
        return None
    return dst, gen_copied, opt_copied, sha


def _should_eval(gen: int, done_gens: set[int], every_gens: int, eval_first: bool) -> bool:
    if every_gens < 1:
        raise ValueError(f"every_gens must be >= 1, got {every_gens}")
    if gen <= 0 or gen in done_gens:
        return False
    if gen % every_gens == 0:
        return True
    # Optionally evaluate the first active RL checkpoint observed so the curve populates immediately.
    return bool(eval_first and not any(g > 0 for g in done_gens))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Automatic local-GPU Mortal-v4 Best evaluation daemon for Stage-2 RL."
    )
    ap.add_argument(
        "--run-root", required=True, help="Local mirrored run root (contains ckpts/, logs/)"
    )
    ap.add_argument("--every-gens", type=int, default=10, help="Evaluate every N generations")
    ap.add_argument(
        "--blocks", type=int, default=512, help="Duplicate-wall blocks (hanchans = 4 * blocks)"
    )
    ap.add_argument("--workers", type=int, default=4, help="Parallel CUDA MPS workers on local GPU")
    ap.add_argument(
        "--max-retries", type=int, default=2, help="Max retries per checkpoint snapshot on failure"
    )
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--hydra-precision", default="fp32", choices=("fp32", "tf32", "bf16_sr"))
    ap.add_argument("--seed-start", type=int, default=90000)
    ap.add_argument("--seed-key", type=int, default=0x51A7)
    ap.add_argument(
        "--hydra-bin", default=str(REPO_ROOT / "build" / "hydra3" / "hydra3_cpp" / "hydra3")
    )
    ap.add_argument("--assets", default=str(REPO_ROOT / "mahcu" / "assets"))
    ap.add_argument("--mortal-ckpt", default=os.environ.get("MORTAL_CKPT", ""))
    ap.add_argument("--mortal-pylib", default=os.environ.get("MORTAL_PYLIB_DIR", ""))
    ap.add_argument("--mortal-repo", default=os.environ.get("MORTAL_REPO_DIR", ""))
    ap.add_argument(
        "--python-bin", default=sys.executable, help="Python executable with torch+libriichi"
    )
    ap.add_argument(
        "--gen0-json", default="", help="Optional existing Gen-0 eval JSON to backfill at iter=0"
    )
    ap.add_argument("--poll-secs", type=float, default=15.0)
    ap.add_argument(
        "--eval-first-seen",
        action="store_true",
        help="Also evaluate the first active RL checkpoint seen even if not a multiple of --every-gens",
    )
    ap.add_argument(
        "--keep-snap-ckpts", action="store_true", help="Keep copied snapshot .safetensors files"
    )
    args = ap.parse_args()

    if args.every_gens < 1:
        ap.error("--every-gens must be >= 1")
    if not args.mortal_ckpt:
        ap.error("--mortal-ckpt (or MORTAL_CKPT env var) is required")

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    run_root = Path(args.run_root)
    ckpt_dir = run_root / "ckpts"
    latest_ckpt = ckpt_dir / "latest.safetensors"
    metrics_jsonl = run_root / "logs" / "metrics.jsonl"
    eval_dir = run_root / "eval_mortal_v4"
    snap_dir = eval_dir / "ckpts"
    archive_jsonl = eval_dir / "mortal_v4_evals.jsonl"
    eval_dir.mkdir(parents=True, exist_ok=True)

    done_gens = _load_evaluated_gens(archive_jsonl)
    failed_gens: set[int] = set()
    retry_counts: dict[int, int] = {}
    pending_snaps: dict[int, tuple[Path, int, str]] = {}

    # Clean stale temp shards from any prior interrupted run and recover saved snapshots.
    tmp_eval_dir = eval_dir / "tmp"
    if tmp_eval_dir.exists():
        for stale in tmp_eval_dir.glob("h3_vs_mortal_*"):
            shutil.rmtree(stale, ignore_errors=True)
    if snap_dir.exists():
        for sp in sorted(snap_dir.glob("gen_*.safetensors")):
            try:
                m = _read_ckpt_meta(sp)
                sg = int(m.get("updates") or 0)
                sopt = int(m.get("opt_step") or 0)
                if sg > 0 and sg not in done_gens:
                    pending_snaps[sg] = (sp, sopt, _sha256_file(sp))
            except _READ_ERRS:
                continue

    _log(
        f"Started automatic Mortal-v4 daemon: run_root={run_root} every={args.every_gens}g "
        f"blocks={args.blocks} ({4 * args.blocks} hanchans) workers={args.workers} "
        f"max_retries={args.max_retries} already_evaluated={sorted(done_gens)} "
        f"recovered_pending={sorted(pending_snaps)}"
    )

    # Optional Gen-0 backfill from already-completed BC anchor gauntlet.
    if args.gen0_json and 0 not in done_gens:
        g0p = Path(args.gen0_json)
        if g0p.exists():
            try:
                g0_data = json.loads(g0p.read_text(encoding="utf-8"))
                anchor_p = ckpt_dir / "bc_anchor.safetensors"
                anchor_sha = _expected_sha(anchor_p) or (
                    _sha256_file(anchor_p) if anchor_p.exists() else ""
                )
                _emit_eval_record(
                    gen=0,
                    opt_step=0,
                    ckpt_sha=anchor_sha,
                    metrics=g0_data,
                    archive_jsonl=archive_jsonl,
                    metrics_jsonl=metrics_jsonl,
                )
                done_gens.add(0)
                _log(
                    f"Backfilled Gen 0 baseline: mean_rank={g0_data.get('mean_rank')} "
                    f"D*={g0_data.get('stable_rank_phoenix')} from {g0p.name}"
                )
            except _READ_ERRS as exc:
                _log(f"Warning: failed Gen-0 backfill from {g0p}: {exc}")

    while not _STOP:
        try:
            # 1. Immediately snapshot any new target generation before latest.safetensors rotates.
            if latest_ckpt.exists():
                try:
                    meta = _read_ckpt_meta(latest_ckpt)
                    cur_gen = int(meta.get("updates") or 0)
                except _READ_ERRS:
                    cur_gen = 0

                if (
                    cur_gen not in pending_snaps
                    and cur_gen not in failed_gens
                    and _should_eval(cur_gen, done_gens, args.every_gens, args.eval_first_seen)
                ):
                    snap = _snapshot_verified_ckpt(latest_ckpt, snap_dir)
                    if snap is not None:
                        snap_path, gen, opt_step, sha = snap
                        if (
                            gen not in pending_snaps
                            and gen not in failed_gens
                            and _should_eval(gen, done_gens, args.every_gens, args.eval_first_seen)
                        ):
                            pending_snaps[gen] = (snap_path, opt_step, sha)
                            _log(f"Captured verified snapshot for Gen {gen} (sha={sha[:12]})")

            # 2. Evaluate the oldest pending snapshot with bounded retry & worker backoff.
            if pending_snaps:
                gen = min(pending_snaps)
                snap_path, opt_step, sha = pending_snaps[gen]
                if not snap_path.exists():
                    pending_snaps.pop(gen, None)
                else:
                    attempt = retry_counts.get(gen, 0) + 1
                    eff_workers = (
                        max(2, args.workers - (attempt - 1)) if attempt > 1 else args.workers
                    )
                    out_json = eval_dir / f"gen_{gen:04d}_vs_mortal_v4_{4 * args.blocks}g.json"
                    _log(
                        f"Running {4 * args.blocks}-hanchan Mortal-v4 Best gauntlet on "
                        f"Gen {gen} (opt_step={opt_step}, sha={sha[:12]}, "
                        f"attempt={attempt}/{args.max_retries + 1}, workers={eff_workers})..."
                    )
                    cmd = [
                        args.python_bin,
                        "-u",
                        str(EVAL_SCRIPT),
                        "--hydra-ckpt",
                        str(snap_path),
                        "--hydra-bin",
                        args.hydra_bin,
                        "--assets",
                        args.assets,
                        "--mortal-ckpt",
                        args.mortal_ckpt,
                        "--mortal-pylib",
                        args.mortal_pylib,
                        "--mortal-repo",
                        args.mortal_repo,
                        "--tmp-dir",
                        str(eval_dir / "tmp"),
                        "--hydra-precision",
                        args.hydra_precision,
                        "--blocks",
                        str(args.blocks),
                        "--workers",
                        str(eff_workers),
                        "--max-batch",
                        str(args.max_batch),
                        "--seed-start",
                        str(args.seed_start),
                        "--seed-key",
                        str(args.seed_key),
                        "--out-json",
                        str(out_json),
                    ]
                    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
                    if proc.returncode == 0 and out_json.exists():
                        metrics = json.loads(out_json.read_text(encoding="utf-8"))
                        _emit_eval_record(
                            gen=gen,
                            opt_step=opt_step,
                            ckpt_sha=sha,
                            metrics=metrics,
                            archive_jsonl=archive_jsonl,
                            metrics_jsonl=metrics_jsonl,
                        )
                        done_gens.add(gen)
                        pending_snaps.pop(gen, None)
                        retry_counts.pop(gen, None)
                        _log(
                            f"Gen {gen} DONE in {metrics.get('wall_sec')}s: "
                            f"mean_rank={metrics.get('mean_rank')} "
                            f"CI95={metrics.get('mean_rank_ci95')} "
                            f"D*={metrics.get('stable_rank_phoenix')}d "
                            f"agari={100.0 * float(metrics.get('agari_rate') or 0):.2f}% "
                            f"houjuu={100.0 * float(metrics.get('houjuu_rate') or 0):.2f}%"
                        )
                        if not args.keep_snap_ckpts:
                            snap_path.unlink(missing_ok=True)
                    else:
                        retry_counts[gen] = attempt
                        _log(
                            f"Gen {gen} eval failed (attempt {attempt}/{args.max_retries + 1}, "
                            f"rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}"
                        )
                        if attempt > args.max_retries:
                            failed_gens.add(gen)
                            pending_snaps.pop(gen, None)
                            _log(f"Gen {gen} exhausted retries; giving up on snapshot.")
                            if not args.keep_snap_ckpts:
                                snap_path.unlink(missing_ok=True)
                        else:
                            # Keep snap_path intact and back off briefly before retrying.
                            time.sleep(10.0)
                            continue
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            _log(f"Transient error in eval loop: {exc}")

        for _ in range(int(max(1.0, args.poll_secs) * 2)):
            if _STOP:
                break
            time.sleep(0.5)

    _log("Stopped cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
