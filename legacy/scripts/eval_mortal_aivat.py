#!/usr/bin/env python3
"""Reusable Max-C++/CUDA Bidirectional (1v3 + 3v1) Paired-CRN + Zero-Bias AIVAT Eval Harness.

Supports both Hydra3 v7.1 (`mjai-serve`) and Hydra3 v7.2 (`mjai-serve-v72`) against Mortal 0308
(or any Mortal v4 checkpoint) via libriichi OneVsThree, saving unmasked MJAI .json.gz logs,
auto-building `build/hydra3/aivat_mjai_scorer` (OpenMP C++23 + CUDA PrivQCritic Factorization-A),
and running 2-fold odd/even cross-fitted AIVAT analysis (`scripts/analyze_aivat.py`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
for _p in (str(SCRIPTS_DIR), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


from eval_mortal_v4 import (  # noqa: E402
    Hydra3MjaiLogEngine,
    MortalV4Engine,
    _add_external_paths,
    _load_mortal_v4,
    _mask_event_for_seat,
    extract_block_ranks_and_stats,
)


def _detect_v72_gpu_target() -> str:
    env_gpu = os.environ.get("HYDRA3_V72_GPU", "").strip()
    if env_gpu:
        return env_gpu
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=5.0,
        ).lower()
        if "gh200" in out:
            return "gh200"
        if "h100" in out:
            return "h100"
        if "pro 6000" in out or "rtx pro" in out:
            return "rtxpro6000"
        if "5070" in out:
            return "rtx5070"
    except (OSError, subprocess.SubprocessError):
        pass
    return "rtx5070"


class ChunkedHydra3Engine(Hydra3MjaiLogEngine):
    """Hydra3 engine supporting v7.1 (`mjai-serve`) & v7.2 (`mjai-serve-v72`) with bounded-VRAM chunking."""

    def __init__(
        self,
        hydra3_bin: str,
        ckpt_path: str,
        assets_dir: str,
        hydra_mode: str = "v71",
        v72_arch: str = "14m",
        gpu_target: str = "",
        precision: str = "fp32",
        max_batch: int = 128,
        temperature: float = 0.0,
        seed: int = 42,
        name: str = "hydra3",
        extra_args: list[str] | None = None,
    ) -> None:
        self._chunk_limit = int(max_batch)
        if hydra_mode == "v71":
            super().__init__(
                hydra3_bin=hydra3_bin,
                ckpt_path=ckpt_path,
                assets_dir=assets_dir,
                precision=precision,
                max_batch=max_batch,
                temperature=temperature,
                seed=seed,
                name=name,
                extra_args=extra_args,
            )
            return

        # v7.2 mjai-serve-v72 mode (cli_mjai_v72.cpp requires --gpu and does not accept --max-batch/--temp)
        self.engine_type = "mjai-log"
        self.name = name
        self.player_ids = []
        self.seen_len = []
        self.total_decisions = 0
        self.total_batches = 0
        extra = list(extra_args) if extra_args else []
        has_gpu_arg = any(a == "--gpu" or a.startswith("--gpu=") for a in extra)
        cmd = [
            hydra3_bin,
            "mjai-serve-v72",
            "--cand",
            ckpt_path,
            "--arch",
            v72_arch,
            "--assets",
            assets_dir,
            "--seed",
            str(seed),
        ]
        if not has_gpu_arg:
            eff_gpu = gpu_target or _detect_v72_gpu_target()
            cmd.extend(["--gpu", eff_gpu])
        if extra:
            cmd.extend(extra)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None

    def react_batch(self, game_states: list[Any]) -> list[str]:
        states_req: list[dict[str, Any]] = []
        for gs in game_states:
            slot = int(gs.game_index)
            pid = self.player_ids[slot]
            evs = json.loads(gs.events_json)
            prev = self.seen_len[slot]
            if len(evs) < prev:
                prev = 0
            delta = [_mask_event_for_seat(ev, pid) for ev in evs[prev:]]
            self.seen_len[slot] = len(evs)
            states_req.append({"slot": slot, "player_id": pid, "events": delta})
        self.total_decisions += len(states_req)
        out: list[str] = []
        lim = max(1, self._chunk_limit)
        for i in range(0, len(states_req), lim):
            self.total_batches += 1
            resp = self._rpc({"op": "react_batch", "states": states_req[i : i + lim]})
            out.extend(str(r) for r in resp["reactions"])
        return out


def ensure_aivat_binary(build_dir: Path) -> Path:
    """Build scripts/_aivat_mjai/*.cu -> build/hydra3/aivat_mjai_scorer if missing or stale."""
    src_dir = REPO_ROOT / "scripts" / "_aivat_mjai"
    sources = [
        src_dir / "parse_mjai.cu",
        src_dir / "game_base.cu",
        src_dir / "game_flush.cu",
        src_dir / "game_start.cu",
        src_dir / "game_tsumo.cu",
        src_dir / "game_events.cu",
        src_dir / "score_k.cu",
        src_dir / "main.cu",
    ]
    headers = [
        src_dir / "types.cuh",
        src_dir / "util.cuh",
        src_dir / "encode_priv.cuh",
    ]
    out_bin = build_dir / "aivat_mjai_scorer"
    obj_dir = build_dir / "aivat_mjai_obj"
    hcpp = build_dir / "hydra3_cpp"
    linked_libs = [
        hcpp / "libhydra3_v71_rl_host.a",
        hcpp / "libhydra3_nn.a",
        hcpp / "libhydra3_v72_kernels.a",
        *(
            [hcpp / "libhydra3_v72_cutlass_sm90a.a"]
            if (hcpp / "libhydra3_v72_cutlass_sm90a.a").is_file()
            else []
        ),
        hcpp / "libhydra3_v8_kernels.a",
        hcpp / "libhydra3_device_profile.a",
        build_dir / "mahcu" / "cuda" / "libmahcu_cuda.a",
        build_dir / "mahcu" / "libmahcu_rules.a",
        hcpp / "libhydra3_host.a",
        hcpp / "libhydra3_build_info.a",
    ]
    dep_mtimes = [
        *(p.stat().st_mtime for p in sources),
        *(p.stat().st_mtime for p in headers),
        *(p.stat().st_mtime for p in linked_libs if p.exists()),
    ]
    if out_bin.exists() and out_bin.stat().st_mtime >= max(dep_mtimes):
        return out_bin
    common_flags = [
        "-std=c++23",
        "-O3",
        "-DNDEBUG",
        "-flto=thin",
        "-march=native",
        "-fopenmp",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'hydra3_cpp' / 'include'}",
        f"-I{REPO_ROOT / 'mahcu' / 'include'}",
        f"-I{src_dir}",
        "-I/opt/cuda/targets/x86_64-linux/include",
    ]
    obj_dir.mkdir(parents=True, exist_ok=True)
    print(f"[build] compiling {src_dir.name} ({len(sources)} TUs) -> {out_bin}...", flush=True)
    objects: list[Path] = []
    for src in sources:
        obj = obj_dir / f"{src.stem}.o"
        objects.append(obj)
        subprocess.run(
            [
                "clang++",
                *common_flags,
                "-x",
                "c++",
                str(src),
                "-c",
                "-o",
                str(obj),
            ],
            check=True,
        )
    subprocess.run(
        [
            "clang++",
            *common_flags,
            "-fuse-ld=mold",
            *(str(p) for p in objects),
            "-L/opt/cuda/targets/x86_64-linux/lib",
            "-Wl,-rpath,/opt/cuda/targets/x86_64-linux/lib",
            *(str(p) for p in linked_libs),
            "-lcudart",
            "-lcublas",
            "-lcublasLt",
            "-lz",
            "-lpthread",
            "-ldl",
            "-lm",
            "-o",
            str(out_bin),
        ],
        check=True,
    )
    return out_bin


def _run_shard(args: argparse.Namespace) -> dict[str, Any]:
    _add_external_paths(args.mortal_pylib, args.mortal_repo)
    import torch
    from libriichi.arena import OneVsThree
    from libriichi.stat import Stat

    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    mortal_label = Path(args.mortal_ckpt).stem
    brain, dqn, _ = _load_mortal_v4(args.mortal_ckpt, device)
    eng_mortal = MortalV4Engine(
        brain, dqn, device, f"mortal_{mortal_label}", enable_amp=args.mortal_amp
    )

    hydra_extra: list[str] = []
    if args.hydra_mode == "v71" and args.oorasu_pmcpa:
        hydra_extra.append("--oorasu-pmcpa")
        if args.oorasu_tau is not None:
            hydra_extra.extend(["--oorasu-tau", str(args.oorasu_tau)])
        if args.oorasu_lambda is not None:
            hydra_extra.extend(["--oorasu-lambda", str(args.oorasu_lambda)])
        if args.oorasu_grp:
            hydra_extra.extend(["--oorasu-grp", str(args.oorasu_grp)])
    for ex in args.hydra_extra_arg:
        hydra_extra.append(str(ex))

    eng_hydra = ChunkedHydra3Engine(
        hydra3_bin=args.hydra_bin,
        ckpt_path=args.hydra_ckpt,
        assets_dir=args.assets,
        hydra_mode=args.hydra_mode,
        v72_arch=args.v72_arch,
        gpu_target=args.gpu,
        precision=args.hydra_precision,
        max_batch=args.max_batch,
        temperature=0.0,
        seed=args.seed_start,
        name=args.hydra_name,
        extra_args=hydra_extra,
    )

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    seed_start = (int(args.seed_start), int(args.seed_key))
    try:
        env = OneVsThree(disable_progress_bar=True, log_dir=str(log_dir))
        t0 = time.perf_counter()
        if args.direction == "1v3":
            challenger, champion, chal_name = eng_hydra, eng_mortal, eng_hydra.name
        else:
            challenger, champion, chal_name = eng_mortal, eng_hydra, eng_mortal.name
        raw_ranks = env.py_vs_py(
            challenger=challenger,
            champion=champion,
            seed_start=seed_start,
            seed_count=args.blocks,
        )
        dt = time.perf_counter() - t0
        block_ranks, extra = extract_block_ranks_and_stats(
            str(log_dir), chal_name, seed_start, args.blocks
        )
        assert [int(x) for x in raw_ranks] == [int(x) for x in block_ranks.sum(axis=0)]
        st_h = Stat.from_dir(str(log_dir), eng_hydra.name)
        return {
            "direction": args.direction,
            "seed_start": int(args.seed_start),
            "blocks": int(args.blocks),
            "block_ranks": block_ranks.tolist(),
            "games_checked": int(extra["games_checked"]),
            "score_conservation_errors": int(extra["score_conservation_errors"]),
            "hydra_rounds": int(st_h.round),
            "wall_sec": round(dt, 3),
        }
    finally:
        eng_hydra.close()


def _run_direction(direction: str, args: argparse.Namespace, out_log_dir: Path) -> None:
    from _mps import mps_session

    out_log_dir.mkdir(parents=True, exist_ok=True)
    n_w = min(max(1, args.workers), args.blocks)
    rayon_t = max(2, (os.cpu_count() or 16) // n_w)
    base_b, rem_b = divmod(args.blocks, n_w)
    specs: list[tuple[int, int, int]] = []
    cur_seed = args.seed_start
    for w in range(n_w):
        nb = base_b + (1 if w < rem_b else 0)
        specs.append((w, cur_seed, nb))
        cur_seed += nb

    print(
        f"[{direction}] Launching {n_w} workers ({args.blocks} quads = {4 * args.blocks} hanchans) -> {out_log_dir}",
        flush=True,
    )
    tmp_meta = tempfile.mkdtemp(prefix=f"h3_meta_{direction}_", dir=str(out_log_dir.parent))
    try:
        ctx = mps_session() if n_w > 1 else None
        if ctx is not None:
            ctx.__enter__()
        try:
            env = dict(os.environ)
            env["RAYON_NUM_THREADS"] = str(rayon_t)

            def _run_one(spec: tuple[int, int, int]) -> None:
                wid, s_start, n_blk = spec
                if wid > 0:
                    time.sleep(0.5 * wid)
                shard_dir = out_log_dir / f"shard_{wid:02d}"
                shard_json = Path(tmp_meta) / f"shard_{wid:02d}.json"
                cmd = [
                    sys.executable,
                    __file__,
                    "--direction",
                    direction,
                    "--hydra-mode",
                    args.hydra_mode,
                    "--v72-arch",
                    args.v72_arch,
                    "--hydra-name",
                    args.hydra_name,
                    "--hydra-ckpt",
                    args.hydra_ckpt,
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
                    "--hydra-precision",
                    args.hydra_precision,
                    "--blocks",
                    str(n_blk),
                    "--seed-start",
                    str(s_start),
                    "--seed-key",
                    str(args.seed_key),
                    "--max-batch",
                    str(args.max_batch),
                    "--log-dir",
                    str(shard_dir),
                    "--shard-out",
                    str(shard_json),
                ]
                if args.gpu:
                    cmd.extend(["--gpu", args.gpu])
                if args.mortal_amp:
                    cmd.append("--mortal-amp")
                if args.oorasu_pmcpa:
                    cmd.append("--oorasu-pmcpa")
                    cmd.extend(["--oorasu-tau", str(args.oorasu_tau)])
                    cmd.extend(["--oorasu-lambda", str(args.oorasu_lambda)])
                    cmd.extend(["--oorasu-grp", str(args.oorasu_grp)])
                for ex in args.hydra_extra_arg:
                    cmd.append(f"--hydra-extra-arg={ex}")

                transient = (
                    "CUBLAS_STATUS_INTERNAL_ERROR",
                    "CUDNN_STATUS_INTERNAL_ERROR",
                    "CUDA error",
                    "out of memory",
                )
                for attempt in range(1, 4):
                    if attempt > 1 and shard_dir.exists():
                        shutil.rmtree(shard_dir, ignore_errors=True)
                    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                    if p.returncode == 0:
                        d = json.loads(shard_json.read_text(encoding="utf-8"))
                        for fp in shard_dir.glob("*.json.gz"):
                            shutil.move(str(fp), str(out_log_dir / fp.name))
                        shutil.rmtree(shard_dir, ignore_errors=True)
                        print(
                            f"  [{direction} w{wid}] done: {4 * n_blk} hanchans in {d['wall_sec']:.1f}s "
                            f"({4 * n_blk / max(d['wall_sec'], 1e-6):.2f} h/s)",
                            flush=True,
                        )
                        return
                    comb = (p.stderr or "") + "\n" + (p.stdout or "")
                    if attempt < 3 and any(m in comb for m in transient):
                        time.sleep(3.0 * attempt)
                        continue
                    raise RuntimeError(f"[{direction} w{wid}] failed:\n{p.stdout}\n{p.stderr}")

            with ThreadPoolExecutor(max_workers=n_w) as ex:
                list(ex.map(_run_one, specs))
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
    finally:
        shutil.rmtree(tmp_meta, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Bidirectional 1v3+3v1 Paired-CRN + C++/CUDA AIVAT Eval."
    )
    ap.add_argument("--hydra-mode", default="v71", choices=("v71", "v72"))
    ap.add_argument("--v72-arch", default="14m")
    ap.add_argument(
        "--gpu",
        default="",
        choices=("", "rtx5070", "rtxpro6000", "gh200", "h100"),
        help="Optional explicit v7.2 GPU target (auto-detected when omitted)",
    )
    ap.add_argument("--hydra-name", default="hydra3")
    ap.add_argument("--hydra-ckpt", required=True)
    ap.add_argument(
        "--hydra-bin", default=str(REPO_ROOT / "build" / "hydra3" / "hydra3_cpp" / "hydra3")
    )
    ap.add_argument("--assets", default=str(REPO_ROOT / "mahcu" / "assets"))
    ap.add_argument(
        "--mortal-ckpt",
        default=str(
            REPO_ROOT
            / "v7"
            / "v7.1"
            / "eval"
            / "mortal-models"
            / "v4"
            / "model_v4_20240308_mortal_min.pth"
        ),
    )
    ap.add_argument(
        "--mortal-pylib", default=str(REPO_ROOT / "v7" / "v7.1" / "eval" / "mortal-bench" / "pylib")
    )
    ap.add_argument("--mortal-repo", default="/home/cachybtw/dev/hydra/Mortal-Policy/mortal")
    ap.add_argument("--hydra-precision", default="fp32", choices=("fp32", "tf32", "bf16_sr"))
    ap.add_argument("--mortal-amp", action="store_true")
    ap.add_argument("--oorasu-pmcpa", action="store_true")
    ap.add_argument("--oorasu-tau", type=float, default=0.05)
    ap.add_argument("--oorasu-lambda", type=float, default=9.0)
    ap.add_argument(
        "--oorasu-grp", default=str(REPO_ROOT / "v7" / "v7.1" / "assets" / "grp_v71.bin")
    )
    ap.add_argument("--hydra-extra-arg", action="append", default=[])
    ap.add_argument(
        "--privq-ckpt", default="", help="Optional frozen v7.2 PrivQCritic for Tier-1 GPU AIVAT"
    )
    ap.add_argument("--privq-arch", default="14m")
    ap.add_argument("--k-deal", type=int, default=16)
    ap.add_argument("--k-brick", type=int, default=2)
    ap.add_argument(
        "--blocks", type=int, default=1024, help="Quads per direction (4*blocks games/dir)"
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed-start", type=int, default=300000)
    ap.add_argument("--seed-key", type=int, default=0x51A7)
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--directions", default="1v3,3v1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--skip-play",
        action="store_true",
        help="Reuse existing logs_* in --out-dir and run AIVAT only",
    )
    ap.add_argument("--build-dir", default=str(REPO_ROOT / "build" / "hydra3"))
    ap.add_argument("--direction", default="", help=argparse.SUPPRESS)
    ap.add_argument("--log-dir", default="", help=argparse.SUPPRESS)
    ap.add_argument("--shard-out", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.shard_out:
        d = _run_shard(args)
        Path(args.shard_out).write_text(json.dumps(d), encoding="utf-8")
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = [x.strip() for x in args.directions.split(",") if x.strip()]

    aivat_bin = ensure_aivat_binary(Path(args.build_dir))

    if not args.skip_play:
        for dname in dirs:
            _run_direction(dname, args, out_dir / f"logs_{dname}")

    # Run max-throughput C++/CUDA AIVAT scorer on each completed direction
    for dname in dirs:
        cmd = [
            str(aivat_bin),
            "--logs-dir",
            str(out_dir / f"logs_{dname}"),
            "--direction",
            dname,
            "--assets",
            args.assets,
            "--grp",
            args.oorasu_grp,
            "--k-deal",
            str(args.k_deal),
            "--k-brick",
            str(args.k_brick),
            "--out-csv",
            str(out_dir / f"aivat_{dname}.csv"),
            "--out-style-json",
            str(out_dir / f"style_{dname}.json"),
        ]
        if args.privq_ckpt:
            cmd.extend(["--privq", args.privq_ckpt, "--privq-arch", args.privq_arch])
        subprocess.run(cmd, check=True)

    # Run minimal-Python statistical cross-fitted AIVAT report
    ana_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "analyze_aivat.py"),
        "--out-json",
        str(out_dir / "aivat_report.json"),
    ]
    if "1v3" in dirs:
        ana_cmd.extend(
            [
                "--csv-1v3",
                str(out_dir / "aivat_1v3.csv"),
                "--style-1v3",
                str(out_dir / "style_1v3.json"),
            ]
        )
    if "3v1" in dirs:
        ana_cmd.extend(
            [
                "--csv-3v1",
                str(out_dir / "aivat_3v1.csv"),
                "--style-3v1",
                str(out_dir / "style_3v1.json"),
            ]
        )
    subprocess.run(ana_cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
