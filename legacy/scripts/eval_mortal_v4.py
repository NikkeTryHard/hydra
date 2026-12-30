#!/usr/bin/env python3
"""Head-to-head 1v3 4-seat rotated duplicate-wall benchmark:
Hydra3 v7.1 (`hydra3 mjai-serve`) vs pretrained Mortal v4 (`libriichi.arena.OneVsThree`).

Supports multi-worker parallel sharding under CUDA MPS (`--workers N`) to saturate
both CPU threads and GPU SMs simultaneously with exact paired block-bootstrap 95% CIs.

Zero hidden-state leakage:
  - Mortal v4 runs with `is_oracle=False` (libriichi passes only public obs/masks).
  - Hydra3 receives only masked MJAI delta events (opponent tehais/tsumo replaced with "?").
  - Both run deterministic FP32 greedy argmax on identical Tenhou Phoenix Hanchan walls.
"""

from __future__ import annotations

import argparse
import gzip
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

import numpy as np  # noqa: E402

_SUBPROC_ERRS = (OSError, subprocess.SubprocessError)


def _add_external_paths(mortal_pylib: str, mortal_repo: str) -> None:
    for p in (mortal_pylib, mortal_repo):
        if p and p not in sys.path:
            sys.path.insert(0, p)


def _mask_event_for_seat(ev: dict[str, Any], seat: int) -> dict[str, Any]:
    t = ev.get("type")
    if t == "start_kyoku":
        cp = dict(ev)
        tehais = ev.get("tehais") or []
        cp["tehais"] = [
            hand if idx == seat else ["?"] * len(hand) for idx, hand in enumerate(tehais)
        ]
        return cp
    if t == "tsumo" and ev.get("actor") != seat:
        cp = dict(ev)
        cp["pai"] = "?"
        return cp
    return ev


def _load_mortal_v4(ckpt_path: str, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from model import DQN, Brain

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    ver = cfg["control"]["version"]
    ch = cfg["resnet"]["conv_channels"]
    nb = cfg["resnet"]["num_blocks"]
    brain = Brain(version=ver, conv_channels=ch, num_blocks=nb, Norm="BN").eval()
    dqn = DQN(version=ver).eval()
    brain.load_state_dict(ckpt["mortal"], strict=True)
    dqn.load_state_dict(ckpt["current_dqn"], strict=True)
    return brain.to(device), dqn.to(device), cfg


class MortalV4Engine:
    """Strictly causal Mortal v4 batch engine (`is_oracle=False`, zero hidden leakage)."""

    def __init__(
        self,
        brain: Any,
        dqn: Any,
        device: Any,
        name: str,
        enable_amp: bool = False,
    ) -> None:
        self.engine_type = "mortal"
        self.is_oracle = False
        self.version = 4
        self.enable_quick_eval = True
        self.enable_rule_based_agari_guard = True
        self.name = name
        self.brain = brain.eval()
        self.dqn = dqn.eval()
        self.device = device
        self.enable_amp = enable_amp
        self.total_decisions = 0

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: Any,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        import torch

        if invisible_obs is not None:
            raise AssertionError("Zero hidden-state leakage invariant violated")
        obs_np = np.stack(obs)
        masks_np = np.stack(masks)
        bs = obs_np.shape[0]
        self.total_decisions += bs

        q_chunks: list[Any] = []
        max_gpu_bs = 512
        with torch.inference_mode():
            for i in range(0, bs, max_gpu_bs):
                obs_t = torch.from_numpy(obs_np[i : i + max_gpu_bs]).to(
                    self.device, non_blocking=True
                )
                masks_t = torch.from_numpy(masks_np[i : i + max_gpu_bs]).to(
                    self.device, non_blocking=True
                )
                if self.enable_amp and self.device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        phi = self.brain(obs_t)
                        qb = self.dqn(phi, masks_t).float()
                else:
                    phi = self.brain(obs_t)
                    qb = self.dqn(phi, masks_t).float()
                q_chunks.append(qb.cpu())

        q_np = torch.cat(q_chunks, dim=0).numpy()
        actions = np.argmax(q_np, axis=-1)
        return actions.tolist(), q_np.tolist(), masks_np.tolist(), [True] * bs


class Hydra3MjaiLogEngine:
    """libriichi MjaiLogBatchAgent adapter driving `hydra3 mjai-serve` over stdio JSONL."""

    def __init__(
        self,
        hydra3_bin: str,
        ckpt_path: str,
        assets_dir: str,
        precision: str = "fp32",
        max_batch: int = 128,
        temperature: float = 0.0,
        seed: int = 42,
        name: str = "hydra3_v71",
        extra_args: list[str] | None = None,
    ) -> None:
        self.engine_type = "mjai-log"
        self.name = name
        self.player_ids: list[int] = []
        self.seen_len: list[int] = []
        self.total_decisions = 0
        self.total_batches = 0

        cmd = [
            hydra3_bin,
            "mjai-serve",
            "--cand",
            ckpt_path,
            "--assets",
            assets_dir,
            "--precision",
            precision,
            "--max-batch",
            str(max_batch),
            "--seed",
            str(seed),
        ]
        if temperature <= 0.0:
            cmd.append("--greedy")
        else:
            cmd.extend(["--no-greedy", "--temperature", str(temperature)])
        if extra_args:
            cmd.extend(extra_args)

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"hydra3 mjai-serve EOF (rc={self.proc.poll()}): {err}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"hydra3 mjai-serve error: {resp['error']}")
        return resp

    def set_player_ids(self, player_ids: list[int]) -> None:
        self.player_ids = [int(p) for p in player_ids]
        self.seen_len = [0] * len(self.player_ids)
        self._rpc({"op": "set_player_ids", "player_ids": self.player_ids})

    def start_game(self, index: int) -> None:
        idx = int(index)
        if idx < len(self.seen_len):
            self.seen_len[idx] = 0
        self._rpc({"op": "start_game", "slot": idx})

    def end_kyoku(self, index: int) -> None:
        idx = int(index)
        if idx < len(self.seen_len):
            self.seen_len[idx] = 0
        self._rpc({"op": "end_kyoku", "slot": idx})

    def end_game(self, index: int, scores: Any) -> None:
        idx = int(index)
        if idx < len(self.seen_len):
            self.seen_len[idx] = 0
        self._rpc({"op": "end_game", "slot": idx})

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
        self.total_batches += 1
        self.total_decisions += len(states_req)
        resp = self._rpc({"op": "react_batch", "states": states_req})
        return [str(r) for r in resp["reactions"]]

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write('{"op":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except _SUBPROC_ERRS:
                self.proc.kill()


def compute_rank_metrics_from_blocks(
    block_rank_counts: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Paired block-bootstrap 95% CIs on Tenhou Phoenix rank and dan metrics."""
    n_blocks = block_rank_counts.shape[0]
    totals = block_rank_counts.sum(axis=0).astype(np.float64)
    n_games = float(totals.sum())
    assert int(n_games) == 4 * n_blocks
    p = totals / n_games
    p1, p2, p3, p4 = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    mean_rank = p1 + 2.0 * p2 + 3.0 * p3 + 4.0 * p4
    d_star = (6.0 * p1 + 3.0 * p2) / p4 - 2.0 if p4 > 1e-12 else float("nan")
    delta_pt_7d = 90.0 * p1 + 45.0 * p2 - 135.0 * p4
    delta_pt_9d = 90.0 * p1 + 45.0 * p2 - 165.0 * p4
    delta_pt_10d = 90.0 * p1 + 45.0 * p2 - 180.0 * p4

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    boot_totals = block_rank_counts[idx].sum(axis=1).astype(np.float64)
    boot_p = boot_totals / n_games
    p4_zero = int((boot_p[:, 3] <= 0.0).sum())
    valid_p4 = np.maximum(boot_p[:, 3], 1e-12)
    boot_d = (6.0 * boot_p[:, 0] + 3.0 * boot_p[:, 1]) / valid_p4 - 2.0
    boot_pt9 = 90.0 * boot_p[:, 0] + 45.0 * boot_p[:, 1] - 165.0 * boot_p[:, 3]
    boot_pt10 = 90.0 * boot_p[:, 0] + 45.0 * boot_p[:, 1] - 180.0 * boot_p[:, 3]
    boot_mr = boot_p[:, 0] + 2.0 * boot_p[:, 1] + 3.0 * boot_p[:, 2] + 4.0 * boot_p[:, 3]

    return {
        "n_blocks": int(n_blocks),
        "n_hanchans": int(n_games),
        "rank_counts": [int(x) for x in totals],
        "p1": round(p1, 6),
        "p2": round(p2, 6),
        "p3": round(p3, 6),
        "p4": round(p4, 6),
        "mean_rank": round(mean_rank, 6),
        "mean_rank_ci95": [
            round(float(np.quantile(boot_mr, 0.025)), 6),
            round(float(np.quantile(boot_mr, 0.975)), 6),
        ],
        "stable_rank_phoenix": round(d_star, 6),
        "d_star_ci95": [
            round(float(np.quantile(boot_d, 0.025)), 6),
            round(float(np.quantile(boot_d, 0.975)), 6),
        ],
        "delta_pt_7d": round(delta_pt_7d, 4),
        "delta_pt_9d": round(delta_pt_9d, 4),
        "delta_pt_9d_ci95": [
            round(float(np.quantile(boot_pt9, 0.025)), 4),
            round(float(np.quantile(boot_pt9, 0.975)), 4),
        ],
        "delta_pt_10d": round(delta_pt_10d, 4),
        "delta_pt_10d_ci95": [
            round(float(np.quantile(boot_pt10, 0.025)), 4),
            round(float(np.quantile(boot_pt10, 0.975)), 4),
        ],
        "p4_zero_replicates": p4_zero,
    }


def extract_block_ranks_and_stats(
    log_dir: str,
    challenger_name: str,
    seed_start: tuple[int, int],
    seed_count: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Parse OneVsThree gzip logs with libriichi Stat and verify 100,000-pt conservation."""
    from libriichi.stat import Stat

    stat = Stat.from_dir(log_dir, challenger_name)
    block_ranks = np.zeros((seed_count, 4), dtype=np.int32)
    score_cons_errors = 0
    games_checked = 0

    s0, key = seed_start
    for b in range(seed_count):
        seed = s0 + b
        for seat, split in enumerate(("a", "b", "c", "d")):
            fpath = os.path.join(log_dir, f"{seed}_{key}_{split}.json.gz")
            with gzip.open(fpath, "rt", encoding="utf-8") as fh:
                raw_log = fh.read()
            sg = Stat.from_log(raw_log, seat)
            rvec = [int(sg.rank_1), int(sg.rank_2), int(sg.rank_3), int(sg.rank_4)]
            assert sum(rvec) == 1, f"Expected single game rank, got {rvec}"
            block_ranks[b, rvec.index(1)] += 1
            games_checked += 1
            for ln in raw_log.splitlines():
                if '"start_kyoku"' in ln:
                    ev = json.loads(ln)
                    if ev.get("type") == "start_kyoku":
                        sc_sum = sum(ev["scores"]) + 1000 * int(ev.get("kyotaku", 0))
                        if sc_sum != 100000:
                            score_cons_errors += 1

    stat_ranks = [int(stat.rank_1), int(stat.rank_2), int(stat.rank_3), int(stat.rank_4)]
    parsed_ranks = [int(x) for x in block_ranks.sum(axis=0)]
    assert stat_ranks == parsed_ranks, f"Rank mismatch Stat {stat_ranks} vs parsed {parsed_ranks}"
    return block_ranks, {
        "games_checked": games_checked,
        "score_conservation_errors": score_cons_errors,
    }


def _run_single_shard(args: argparse.Namespace) -> dict[str, Any]:
    _add_external_paths(args.mortal_pylib, args.mortal_repo)
    import torch
    from libriichi.arena import OneVsThree
    from libriichi.stat import Stat

    assert torch.cuda.is_available(), "CUDA required for Mortal v4"
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    mortal_label = Path(args.mortal_ckpt).stem
    brain, dqn, _ = _load_mortal_v4(args.mortal_ckpt, device)
    eng_mortal = MortalV4Engine(
        brain, dqn, device, f"mortal_{mortal_label}", enable_amp=args.mortal_amp
    )
    hydra_extra: list[str] = []
    if getattr(args, "oorasu_pmcpa", False):
        hydra_extra.append("--oorasu-pmcpa")
        if getattr(args, "oorasu_tau", None) is not None:
            hydra_extra.extend(["--oorasu-tau", str(args.oorasu_tau)])
        if getattr(args, "oorasu_lambda", None) is not None:
            hydra_extra.extend(["--oorasu-lambda", str(args.oorasu_lambda)])
        if getattr(args, "oorasu_grp", ""):
            hydra_extra.extend(["--oorasu-grp", str(args.oorasu_grp)])
    if getattr(args, "hydra_extra_arg", None):
        hydra_extra.extend(str(x) for x in args.hydra_extra_arg)
    eng_hydra = Hydra3MjaiLogEngine(
        hydra3_bin=args.hydra_bin,
        ckpt_path=args.hydra_ckpt,
        assets_dir=args.assets,
        precision=args.hydra_precision,
        max_batch=args.max_batch,
        temperature=0.0,
        seed=args.seed_start,
        name="hydra3_v71",
        extra_args=hydra_extra,
    )

    tmp_base = args.tmp_dir or None
    if tmp_base:
        Path(tmp_base).mkdir(parents=True, exist_ok=True)
    tmp_root = tempfile.mkdtemp(prefix="h3_vs_mortal_", dir=tmp_base)
    try:
        log_dir = os.path.join(tmp_root, "logs")
        seed_start = (int(args.seed_start), int(args.seed_key))
        env = OneVsThree(disable_progress_bar=True, log_dir=log_dir)
        t0 = time.perf_counter()
        raw_ranks = env.py_vs_py(
            challenger=eng_hydra,
            champion=eng_mortal,
            seed_start=seed_start,
            seed_count=args.blocks,
        )
        dt = time.perf_counter() - t0
        block_ranks, extra = extract_block_ranks_and_stats(
            log_dir, eng_hydra.name, seed_start, args.blocks
        )
        assert [int(x) for x in raw_ranks] == [int(x) for x in block_ranks.sum(axis=0)]
        st = Stat.from_dir(log_dir, eng_hydra.name)
        return {
            "seed_start": int(args.seed_start),
            "blocks": int(args.blocks),
            "block_ranks": block_ranks.tolist(),
            "games_checked": int(extra["games_checked"]),
            "score_conservation_errors": int(extra["score_conservation_errors"]),
            "rounds_total": int(st.round),
            "agari": int(st.agari),
            "houjuu": int(st.houjuu),
            "riichi": int(st.riichi),
            "fuuro": int(st.fuuro),
            "dama_agari": int(st.dama_agari),
            "ryukyoku": int(st.ryukyoku),
            "hydra_decisions": int(eng_hydra.total_decisions),
            "hydra_batches": int(eng_hydra.total_batches),
            "mortal_decisions": int(eng_mortal.total_decisions),
            "wall_sec": round(dt, 3),
        }
    finally:
        eng_hydra.close()
        shutil.rmtree(tmp_root, ignore_errors=True)


def _merge_and_report(
    shards: list[dict[str, Any]],
    args: argparse.Namespace,
    wall_sec: float,
) -> dict[str, Any]:
    shards = sorted(shards, key=lambda s: s["seed_start"])
    block_ranks = np.concatenate(
        [np.array(s["block_ranks"], dtype=np.int32) for s in shards], axis=0
    )
    metrics = compute_rank_metrics_from_blocks(block_ranks, n_boot=10000, seed=args.seed_start + 17)
    rounds = sum(s["rounds_total"] for s in shards)
    agari = sum(s["agari"] for s in shards)
    houjuu = sum(s["houjuu"] for s in shards)
    riichi = sum(s["riichi"] for s in shards)
    fuuro = sum(s["fuuro"] for s in shards)
    dama = sum(s["dama_agari"] for s in shards)
    ryukyoku = sum(s["ryukyoku"] for s in shards)
    n_rounds = max(1, rounds)
    metrics.update(
        {
            "games_checked": sum(s["games_checked"] for s in shards),
            "rounds_total": rounds,
            "score_conservation_errors": sum(s["score_conservation_errors"] for s in shards),
            "agari_rate": round(agari / n_rounds, 6),
            "houjuu_rate": round(houjuu / n_rounds, 6),
            "riichi_rate": round(riichi / n_rounds, 6),
            "fuuro_rate": round(fuuro / n_rounds, 6),
            "dama_agari_rate": round(dama / max(1, agari), 6),
            "ryukyoku_rate": round(ryukyoku / n_rounds, 6),
            "stat_rank_cross_check_passed": True,
            "hydra_ckpt": str(args.hydra_ckpt),
            "hydra_precision": args.hydra_precision,
            "mortal_ckpt": str(args.mortal_ckpt),
            "mortal_amp": bool(args.mortal_amp),
            "workers": int(args.workers),
            "blocks": int(block_ranks.shape[0]),
            "hanchans": int(4 * block_ranks.shape[0]),
            "wall_sec": round(wall_sec, 2),
            "hanchans_per_sec": round((4 * block_ranks.shape[0]) / max(wall_sec, 1e-6), 2),
            "hydra_decisions": sum(s["hydra_decisions"] for s in shards),
            "hydra_batches": sum(s["hydra_batches"] for s in shards),
            "mortal_decisions": sum(s["mortal_decisions"] for s in shards),
        }
    )
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Hydra3 v7.1 vs Mortal v4 1v3 rotated duplicate-wall match."
    )
    ap.add_argument("--hydra-ckpt", required=True, help="Path to Hydra3 v7.1 .safetensors ckpt")
    ap.add_argument(
        "--hydra-bin",
        default=str(REPO_ROOT / "build" / "hydra3" / "hydra3_cpp" / "hydra3"),
    )
    ap.add_argument("--assets", default=str(REPO_ROOT / "mahcu" / "assets"))
    ap.add_argument(
        "--mortal-ckpt",
        default=os.environ.get("MORTAL_CKPT", ""),
        help="Path to Mortal v4 .pth checkpoint (or set MORTAL_CKPT)",
    )
    ap.add_argument(
        "--mortal-pylib",
        default=os.environ.get("MORTAL_PYLIB_DIR", ""),
        help="Optional path containing compiled libriichi package (or set MORTAL_PYLIB_DIR)",
    )
    ap.add_argument(
        "--mortal-repo",
        default=os.environ.get("MORTAL_REPO_DIR", ""),
        help="Optional path containing Mortal model.py (or set MORTAL_REPO_DIR)",
    )
    ap.add_argument("--tmp-dir", default="", help="Optional parent directory for temporary logs")
    ap.add_argument("--hydra-precision", default="fp32", choices=("fp32", "tf32", "bf16_sr"))
    ap.add_argument("--mortal-amp", action="store_true", help="Use BF16 AMP for Mortal v4")
    ap.add_argument(
        "--blocks",
        type=int,
        default=64,
        help="Total 4-seat rotated blocks (hanchans = 4 * blocks)",
    )
    ap.add_argument("--workers", type=int, default=1, help="Parallel workers under CUDA MPS")
    ap.add_argument("--seed-start", type=int, default=90000)
    ap.add_argument("--seed-key", type=int, default=0x51A7)
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument(
        "--oorasu-pmcpa",
        action="store_true",
        help="Enable Phase-5C exact All-Last Oorasu pMCPA override in hydra3 mjai-serve",
    )
    ap.add_argument("--oorasu-tau", type=float, default=None)
    ap.add_argument("--oorasu-lambda", type=float, default=None)
    ap.add_argument("--oorasu-grp", default="")
    ap.add_argument(
        "--hydra-extra-arg",
        action="append",
        default=[],
        help="Extra CLI token forwarded to hydra3 mjai-serve (repeatable, e.g. Rung-1 search flags)",
    )
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--shard-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if not args.mortal_ckpt:
        ap.error("--mortal-ckpt (or MORTAL_CKPT env var) is required")

    if args.shard_out:
        data = _run_single_shard(args)
        Path(args.shard_out).write_text(json.dumps(data), encoding="utf-8")
        return 0

    t0 = time.perf_counter()
    if args.workers <= 1:
        os.environ.setdefault("RAYON_NUM_THREADS", str(os.cpu_count() or 8))
        shards = [_run_single_shard(args)]
    else:
        from _mps import mps_session

        n_w = min(args.workers, args.blocks)
        rayon_t = max(2, (os.cpu_count() or 16) // n_w)
        base_b = args.blocks // n_w
        rem_b = args.blocks % n_w
        shard_specs: list[tuple[int, int, int]] = []
        cur_seed = args.seed_start
        for w in range(n_w):
            nb = base_b + (1 if w < rem_b else 0)
            shard_specs.append((w, cur_seed, nb))
            cur_seed += nb

        print(
            f"Launching {n_w} parallel CUDA MPS workers ({args.blocks} blocks = "
            f"{4 * args.blocks} rotated hanchans, RAYON_NUM_THREADS={rayon_t}/worker, "
            f"max_batch={args.max_batch}, Hydra3={args.hydra_precision} vs 3x "
            f"{Path(args.mortal_ckpt).stem})...",
            flush=True,
        )
        tmp_base = args.tmp_dir or None
        if tmp_base:
            Path(tmp_base).mkdir(parents=True, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(prefix="h3_vs_mortal_mp_", dir=tmp_base)
        try:
            with mps_session():
                env = dict(os.environ)
                env["RAYON_NUM_THREADS"] = str(rayon_t)

                def _run_worker(spec: tuple[int, int, int]) -> dict[str, Any]:
                    wid, s_start, n_blk = spec
                    # Stagger worker CUDA context & cuBLAS handle init to prevent sm_120 MPS storms.
                    if wid > 0:
                        time.sleep(0.5 * wid)
                    out_p = os.path.join(tmp_dir, f"shard_{wid}.json")
                    cmd = [
                        sys.executable,
                        __file__,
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
                        "--tmp-dir",
                        args.tmp_dir,
                        "--hydra-precision",
                        args.hydra_precision,
                        "--blocks",
                        str(n_blk),
                        "--workers",
                        "1",
                        "--seed-start",
                        str(s_start),
                        "--seed-key",
                        str(args.seed_key),
                        "--max-batch",
                        str(args.max_batch),
                        "--shard-out",
                        out_p,
                    ]
                    if args.mortal_amp:
                        cmd.append("--mortal-amp")
                    if args.oorasu_pmcpa:
                        cmd.append("--oorasu-pmcpa")
                        if args.oorasu_tau is not None:
                            cmd.extend(["--oorasu-tau", str(args.oorasu_tau)])
                        if args.oorasu_lambda is not None:
                            cmd.extend(["--oorasu-lambda", str(args.oorasu_lambda)])
                        if args.oorasu_grp:
                            cmd.extend(["--oorasu-grp", str(args.oorasu_grp)])
                    for ex in args.hydra_extra_arg:
                        cmd.append(f"--hydra-extra-arg={ex}")
                    transient_markers = (
                        "CUBLAS_STATUS_INTERNAL_ERROR",
                        "CUDNN_STATUS_INTERNAL_ERROR",
                        "CUDA error",
                        "out of memory",
                    )
                    max_attempts = 3
                    last_p: subprocess.CompletedProcess[str] | None = None
                    for attempt in range(1, max_attempts + 1):
                        p = subprocess.run(
                            cmd, env=env, capture_output=True, text=True, check=False
                        )
                        last_p = p
                        if p.returncode == 0:
                            break
                        combined = (p.stderr or "") + "\n" + (p.stdout or "")
                        if attempt < max_attempts and any(m in combined for m in transient_markers):
                            print(
                                f"  [worker {wid}] transient CUDA error on attempt {attempt}/{max_attempts}; "
                                f"retrying in {3 * attempt}s...",
                                flush=True,
                            )
                            time.sleep(3.0 * attempt)
                            continue
                        raise RuntimeError(
                            f"Worker {wid} failed (rc={p.returncode}, attempt={attempt}):\n"
                            f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
                        )
                    assert last_p is not None and last_p.returncode == 0
                    d = json.loads(Path(out_p).read_text(encoding="utf-8"))
                    print(
                        f"  [worker {wid}] done: {4 * n_blk} hanchans in {d['wall_sec']:.1f}s "
                        f"({4 * n_blk / max(d['wall_sec'], 1e-6):.2f} h/s)",
                        flush=True,
                    )
                    return d

                with ThreadPoolExecutor(max_workers=n_w) as ex:
                    shards = list(ex.map(_run_worker, shard_specs))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    wall_sec = time.perf_counter() - t0
    metrics = _merge_and_report(shards, args, wall_sec)
    print("\n=== HYDRA3 v7.1 vs 3x MORTAL V4 RESULTS ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
