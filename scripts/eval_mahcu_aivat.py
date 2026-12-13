#!/usr/bin/env python3
"""Minimal-Python launcher for 100% GPU native MahCu + baked-in AIVAT evaluation.

All game simulation, feature extraction, opponent inference (Hydra v7.1/v7.2,
Mortal 0308, Epsilon-Prism v760), CRN quad pairing, and Factorization-A Tier-0
AIVAT accumulation run directly on GPU inside `hydra3 eval-v72`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CKPTS: dict[str, Path] = {
    "v71": REPO_ROOT / "v7/v7.1/runs/champion_v711_phase5e_ema/latest.ema.safetensors",
    "mortal0308": REPO_ROOT / "v7/v7.2/eval/ext_weights/mortal_0308.safetensors",
    "epsilon760": REPO_ROOT / "v7/v7.2/eval/ext_weights/epsilon_v760.weights.bin",
}


def resolve_ckpt(model_type: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    default_path = DEFAULT_CKPTS.get(model_type)
    if default_path is None:
        raise SystemExit(f"error: --cand/--opp path required for model type '{model_type}'")
    if not default_path.is_file():
        raise SystemExit(f"error: default checkpoint for '{model_type}' not found: {default_path}")
    return str(default_path)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        description="100% GPU native MahCu + baked-in AIVAT bidirectional benchmark launcher."
    )
    p.add_argument(
        "--gpu",
        required=True,
        choices=("rtx5070", "rtxpro6000", "gh200", "h100"),
        help="REQUIRED exact GPU target matching the active CUDA device",
    )
    p.add_argument("--cand-type", default="v71", choices=("v71", "v72", "mortal0308", "epsilon760"))
    p.add_argument("--cand", default=None, help="Candidate checkpoint (auto-resolved when known)")
    p.add_argument("--cand-arch", default="14m", help="v7.2 candidate arch preset")
    p.add_argument("--cand-prec", default="auto", choices=("auto", "fp32", "tf32", "bf16"))
    p.add_argument("--cand-fp32", action="store_true", help="Force FP32 for candidate")
    p.add_argument(
        "--opp-type", default="mortal0308", choices=("mortal0308", "epsilon760", "v71", "v72")
    )
    p.add_argument("--opp", default=None, help="Opponent checkpoint (auto-resolved when known)")
    p.add_argument("--opp-arch", default="14m", help="v7.2 opponent arch preset")
    p.add_argument("--opp-prec", default="auto", choices=("auto", "fp32", "tf32", "bf16"))
    p.add_argument("--opp-fp32", action="store_true", help="Force FP32 for opponent")
    p.add_argument("--games", type=int, default=16384, help="Total CRN games (default: 16384)")
    p.add_argument(
        "--batch-games", type=int, default=1024, help="Parallel GPU games/wave (default: 1024)"
    )
    p.add_argument(
        "--utility-mode",
        default="arena",
        choices=("arena", "tenhou", "mean_rank"),
        help="Placement utility mode (default: arena = RiichiDev Plackett-Luce)",
    )
    p.add_argument(
        "--uma-lambda",
        type=float,
        default=8.5,
        help="Secondary Tenhou Houou uma lambda (default: 8.5)",
    )
    p.add_argument("--seed", type=int, default=72500, help="Base CRN seed (default: 72500)")
    p.add_argument("--no-aivat", action="store_true", help="Disable baked-in GPU AIVAT")
    p.add_argument(
        "--no-bidirectional", action="store_true", help="Run 1v3 only instead of 1v3 + 3v1"
    )
    p.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    p.add_argument("--assets-dir", default=str(REPO_ROOT / "mahcu/assets"))
    p.add_argument("--binary", default=str(REPO_ROOT / "build/hydra3/hydra3_cpp/hydra3"))
    return p.parse_known_args()


def main() -> int:
    args, passthrough = parse_args()
    binary = Path(args.binary)
    if not binary.is_file():
        raise SystemExit(
            f"error: native binary not found: {binary}\n"
            "Build first with: cmake --build build/hydra3 --target hydra3 -j"
        )
    cand_ckpt = resolve_ckpt(args.cand_type, args.cand)
    opp_ckpt = resolve_ckpt(args.opp_type, args.opp)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(binary),
        "eval-v72",
        "--gpu",
        args.gpu,
        "--cand-type",
        args.cand_type,
        "--cand",
        cand_ckpt,
        "--cand-arch",
        args.cand_arch,
        "--cand-prec",
        args.cand_prec,
        "--opp-type",
        args.opp_type,
        "--opp",
        opp_ckpt,
        "--opp-arch",
        args.opp_arch,
        "--opp-prec",
        args.opp_prec,
        "--assets-dir",
        args.assets_dir,
        "--games",
        str(args.games),
        "--batch-games",
        str(args.batch_games),
        "--utility-mode",
        args.utility_mode,
        "--uma-lambda",
        f"{args.uma_lambda}",
        "--seed",
        str(args.seed),
    ]
    if args.cand_fp32:
        cmd.append("--cand-fp32")
    if args.opp_fp32:
        cmd.append("--opp-fp32")
    if not args.no_aivat:
        cmd.append("--aivat")
    if not args.no_bidirectional:
        cmd.append("--bidirectional")
    if args.json_out:
        cmd.extend(["--json-out", args.json_out])
    cmd.extend(passthrough)

    print(f"[eval_mahcu_aivat] exec: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=os.environ.copy(), check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
