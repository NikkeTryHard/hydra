#!/usr/bin/env python3
"""Continuously mirror a multi-run DeltaAI GH200 Slurm session locally and into ClearML.

Watches `<remote_session_dir>/active_run.txt` (plus every `<run_id>/` subdir) every
`--sync-interval` seconds and automatically launches `scripts/v72_sync_deltaai_clearml.py
--follow --include-weights` for each run with maximally verbose ClearML descriptions,
streaming logs, unit-isolated scalar charts, alerts, eval JSONs, and `.safetensors`
checkpoints onto the local workstation in real time.
"""

from __future__ import annotations

import argparse
import json
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path


def _ssh_read(host: str, remote_path: str) -> str:
    res = subprocess.run(
        ["ssh", host, f"cat {shlex.quote(remote_path)} 2>/dev/null || true"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip()


def _ssh_ls_dirs(host: str, remote_session_dir: str) -> list[str]:
    res = subprocess.run(
        [
            "ssh",
            host,
            f"find {shlex.quote(remote_session_dir)} -mindepth 1 -maxdepth 1 -type d -printf '%f\\n' 2>/dev/null | sort",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def _build_verbose_description(
    run_id: str,
    manifest: dict[str, object],
    remote_dir: str,
    local_dir: Path,
    git_sha: str,
) -> str:
    hyp = manifest.get("hypothesis", "DeltaAI GH200 long-horizon Pure Zero-RL experiment")
    jid = manifest.get("slurm_job_id", "unknown")
    host = manifest.get("host", "ghx4")
    hw = str(manifest.get("hardware", "NVIDIA GH200 120GB (sm_90a, Grace aarch64)"))
    is_1gpu = "1x" in hw or "1×" in hw
    gpu_label = "1× GH200" if is_1gpu else "4× GH200 DDP"
    scale_line = (
        "1× GH200 (`--gpus 1 --games 1024 --horizon 64` = `65,536` dec/gen; `1,280` gens ≈ **`83.9M` decisions / `~105k` full hanchans**, 13× longer than local smoke runs!)"
        if is_1gpu
        else "4× GH200 DDP (`--gpus 4 --games 1024 --horizon 64` = `262,144` dec/gen; `320` gens ≈ **`83.9M` decisions / `~105k` full hanchans**, 13× longer than local smoke runs!)"
    )
    cli = manifest.get("cli_extra", [])
    return (
        f"# Hydra3 v7.2 — DeltaAI {gpu_label} Phase-1 Long-Horizon Ablation: `{run_id}`\n\n"
        f"## Objective & Single-Variable Hypothesis\n"
        f"- **Hypothesis:** {hyp}\n"
        f"- **Parent Checkpoint:** Pure Zero-RL Stage 1 `zero_rl_s1_14m` (`s1_14m_actor.ema.safetensors` + `s1_14m_privq.ema.safetensors`).\n"
        f"- **Parent Baselines (8,192g Bidir PL AIVAT, legacy `seed 72500`):** Mortal 0308 BF16 = **`-20.70 ± 0.75 PL120`** (`pt7d -21.14`, `MR 2.7715`, `HDan 2.96`); Epsilon-Prism v760 TF32 = **`-25.76 ± 0.74 PL120`** (`pt7d -26.15`, `MR 2.8298`, `HDan 2.36`); Hydra 7.1.1 BF16 = **`-27.68 ± 0.76 PL120`** (`HDan 2.04`).\n"
        f"- **Post-Bugfix Clean Binary (Commits A + B + C):** Built AFTER fixing ALL Frontier AI Round-1 & Round-1.5 defects: (1) independent Stafford-Mix13 wall shuffling (`shared_opening_tiles = 3.87`), (2) Random123 `Philox-4x32-10` Gumbel action sampling, (3) exact frozen-league executed `chosen_idx` & `beh_logp` recording, (4) rollout-wide `<=256` randomized counterfactual forks (`~25%` unbiased uniform calibration + `~75%` strategic split, `50%` uniform alt exploration), (5) decoupled actor vs critic minibatching under `--rollout-accum`, (6) exact off-policy coupled-clipping DR control variate, and (7) per-quad paired PL120 eval arrays + all 5 Search/Oorasu fixes.\n\n"
        f"## Architecture, Optimization & Objective Invariants\n"
        f"- **100% Pure Zero-RL (`bc_alloc=0`, `kl_bc=0`, `anchor_wd=0`)** targeting **Pure RiichiDev Plackett–Luce** (`--utility-mode arena --dist-q-rank4 --gamma 1.0 --dr-control-variate --score-shaping 0.0`).\n"
        f"- **Model:** `14m` (`W=384, D=6`, G1 Direct-Graph Attention + QK-RMSNorm + BlockAttnRes + Event-GRU + PMA-4 + EditScorer) + Asymmetric Privileged `PrivQCritic` (`14m`, 104-dim priv tokens, `q_mse_weight=1.50`, `q_rk4_weight=0.25`, fork-audit `0.004`, horizon `16`).\n"
        f"- **Horizon & Scale:** {scale_line}\n"
        f"- **CLI Overrides:** `{' '.join(str(x) for x in cli) if isinstance(cli, list) else cli}`\n"
        f"- **Evaluation Cadence (Held-Out Independent Seeds):** Mid-evals (`--seed 81000`, `4,096g` bidir AIVAT: Mortal 0308 BF16, Epsilon v760 TF32, H2H vs S1) + final **`8,192g` bidir gauntlet on held-out `--seed 91000`** (Mortal 0308 BF16, Epsilon v760 TF32, Hydra 7.1.1 BF16, H2H vs S1) + `actor.latest` EMA-gap check.\n\n"
        f"## Hardware, Code Provenance & Live Mirroring\n"
        f"- **Hardware:** NCSA DeltaAI `ghx4` — {hw}, Node `{host}`, Slurm Job `{jid}`.\n"
        f"- **Git Commit SHA:** `{git_sha}` (isolated `arch/gh200/` Pass-3 SOL kernels `10,826–12,795 dec/s`, `97.1% GPU_Active`, `100% sm_90a STACK:0` + Commits A+B+C Frontier Round-1/1.5 fixes).\n"
        f"- **Remote Path:** `deltaai:{remote_dir}`\n"
        f"- **Local Live Mirror (60s rsync incl. `.safetensors`):** `{local_dir}`\n\n"
        f"## Alert Rules & Phase-1 Promotion Gate\n"
        f"- **Alerts:** All 46 ClearML v7.2 tailer rules active (Red: `nonfinite_steps`, `ep0_init_kl > 1e-4`, `eval_regression_3se`, `entropy_collapse`; Yellow: `eval_regression_2se`, `call_rate` bounds, `dealin_per_kyoku` spike, `throughput_drop`, `fork_sign_acc`).\n"
        f"- **Promotion Gate:** Must achieve `0` Red / `0` Yellow training alerts and show statistically credible lift (`>= +1.5 PL120` or `>= +2σ` combined vs S1/Anchor across Mortal 0308 + Epsilon-Prism v760 on held-out `seed 91000`, or equal strength at `>= 20%` lower GPU cost) to enter the Phase-2 Champion recipe.\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Live-mirror a multi-run DeltaAI GH200 session")
    ap.add_argument("--remote-host", default="deltaai")
    ap.add_argument("--remote-session-dir", required=True)
    ap.add_argument("--local-session-dir", required=True)
    ap.add_argument("--slurm-job-id", default="")
    ap.add_argument("--git-sha", default="64a6e98a")
    ap.add_argument("--baseline-eval-dir", default="")
    ap.add_argument("--sync-interval", type=float, default=60.0)
    ap.add_argument("--include-weights", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sync_script = repo_root / "scripts" / "v72_sync_deltaai_clearml.py"
    local_sess = Path(args.local_session_dir).resolve()
    local_sess.mkdir(parents=True, exist_ok=True)

    stop = False

    def _on_sig(_s: int, _f: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    children: dict[str, subprocess.Popen[bytes]] = {}
    finished: set[str] = set()

    def _job_alive() -> bool:
        if not args.slurm_job_id:
            return True
        try:
            res = subprocess.run(
                [
                    "ssh",
                    args.remote_host,
                    f"squeue -h -j {shlex.quote(args.slurm_job_id)} 2>/dev/null | wc -l",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print(
                f"[mirror-session] warning: transient SSH error checking job {args.slurm_job_id}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return True
        if res.returncode != 0:
            err = (res.stderr or "").strip()[:200]
            print(
                f"[mirror-session] warning: SSH squeue failed (rc={res.returncode}: {err}); "
                "treating job as alive and retrying next poll.",
                file=sys.stderr,
                flush=True,
            )
            return True
        try:
            return int(res.stdout.strip() or "0") > 0
        except ValueError:
            return True

    print(
        f"[mirror-session] watching {args.remote_host}:{args.remote_session_dir} -> {local_sess} "
        f"(interval={args.sync_interval}s weights={args.include_weights})",
        flush=True,
    )
    try:
        while not stop:
            # Reap completed child mirrors
            for rid, proc in list(children.items()):
                rc = proc.poll()
                if rc is not None:
                    print(f"[mirror-session] child mirror for {rid} exited rc={rc}", flush=True)
                    children.pop(rid, None)
                    finished.add(rid)

            # Discover active or new runs
            dirs = _ssh_ls_dirs(args.remote_host, args.remote_session_dir)
            for rid in dirs:
                if rid in children or rid in finished:
                    continue
                remote_dir = f"{args.remote_session_dir.rstrip('/')}/{rid}"
                local_dir = local_sess / rid
                manifest_raw = _ssh_read(args.remote_host, f"{remote_dir}/run_manifest.json")
                if not manifest_raw:
                    continue
                try:
                    manifest = json.loads(manifest_raw)
                except json.JSONDecodeError:
                    manifest = {}
                desc = _build_verbose_description(
                    rid, manifest, remote_dir, local_dir, args.git_sha
                )
                hw_tag = (
                    "1xgpu"
                    if (
                        "1x" in str(manifest.get("hardware", ""))
                        or "1×" in str(manifest.get("hardware", ""))
                    )
                    else "4xgpu"
                )
                cmd = [
                    sys.executable,
                    str(sync_script),
                    "--remote-host",
                    args.remote_host,
                    "--remote-dir",
                    remote_dir,
                    "--local-dir",
                    str(local_dir),
                    "--project",
                    "Hydra3/v7.2",
                    "--name",
                    f"v72_gh200_{rid}",
                    "--stage",
                    "zero_rl_s2",
                    "--tags",
                    f"v7.2,deltaai,gh200,{hw_tag},sm90a,phase1_ablation,pure_zero_rl,riichidev,post_bugfix,{rid}",
                    "--description",
                    desc,
                    "--follow",
                    "--sync-interval",
                    str(args.sync_interval),
                ]
                if args.include_weights:
                    cmd.append("--include-weights")
                if args.baseline_eval_dir:
                    cmd.extend(["--baseline-eval-dir", args.baseline_eval_dir])
                print(f"[mirror-session] attaching live ClearML+rsync mirror for {rid}", flush=True)
                children[rid] = subprocess.Popen(cmd)

            # Also pull top-level slurm stdout periodically
            subprocess.run(
                [
                    "rsync",
                    "-az",
                    "--include=slurm_*.out",
                    "--include=active_run.txt",
                    "--exclude=*",
                    f"{args.remote_host}:{args.remote_session_dir.rstrip('/')}/",
                    f"{local_sess}/",
                ],
                check=False,
            )

            if not _job_alive() and not children:
                print(
                    "[mirror-session] Slurm job ended and all child mirrors completed.", flush=True
                )
                break
            time.sleep(max(10.0, args.sync_interval))
    finally:
        for proc in children.values():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
