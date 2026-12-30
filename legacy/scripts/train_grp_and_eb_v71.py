"""Train-only GRP (2-layer GRU) and Empirical-Bayes (EB) player-skill fitting for Hydra3 v7.1.

Strictly isolates temporal validation holdout directories (`tenhou-houou-2026` by default) from
all GRP parameter updates and EB player statistics. Exports:
  1. `H3GRP1\\0\\0` binary weights for `native/bc/src/grp_eb.rs` (exact PyTorch GRU layout)
  2. Empirical-Bayes player-weight TSV (`player_name\\tweight\\tgames\\tavg_rank`)
  3. JSON verification & calibration report with SHA-256 digests and Rust-forward parity check.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import zstandard as _zstd

    _ZSTD_ERRORS: tuple[type[BaseException], ...] = (_zstd.ZstdError,)
except ImportError:  # pragma: no cover
    _zstd = None
    _ZSTD_ERRORS = ()

_READ_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    EOFError,
    ValueError,
    RuntimeError,
    *_ZSTD_ERRORS,
)
_JSON_PARSE_ERRORS: tuple[type[BaseException], ...] = (ValueError, TypeError, UnicodeDecodeError)

try:
    from compression import zstd as _stdlib_zstd  # type: ignore[import-not-found]
except ImportError:
    _stdlib_zstd = None

DEFAULT_TRAIN_DIRS = ",".join(f"tenhou-houou-{yr}" for yr in range(2017, 2026))
DEFAULT_VAL_DIRS = "tenhou-houou-2026"

GRP_MAGIC = b"H3GRP1\0\0"
GRP_INPUT_DIM = 7
GRP_HIDDEN_DIM = 64
GRP_NUM_LAYERS = 2
GRP_OUT_DIM = 24

PERMS_24: list[tuple[int, int, int, int]] = list(itertools.permutations(range(4)))
PERM_TO_IDX: dict[tuple[int, int, int, int], int] = {p: i for i, p in enumerate(PERMS_24)}

SUPPORTED_SUFFIXES = (
    ".mjai.json.zst",
    ".mjai.json.gz",
    ".mjai.json",
    ".jsonl.zst",
    ".jsonl.gz",
    ".jsonl",
)

BAKAZE_MAP = {"E": 0, "S": 1, "W": 2, "N": 3}

# Worker-local zstd decompressor (initialized lazily per worker process).
_WORKER_ZSTD: Any = None


def _is_supported_mjai_name(name: str) -> bool:
    return name.endswith(SUPPORTED_SUFFIXES)


def _canonical_game_key(filename: str) -> str:
    stem = filename
    for suf in SUPPORTED_SUFFIXES:
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    if "_" in stem:
        prefix, rest = stem.split("_", 1)
        if len(prefix) == 6 and prefix.isdigit() and len(rest) >= 16:
            return rest
    return stem


def _collect_dir_files(
    root_dir: Path,
    dir_names: list[str],
    tenhou_00a9_only: bool,
    seen_keys: set[str],
) -> list[str]:
    out: list[str] = []
    for dname in dir_names:
        dpath = root_dir / dname
        if not dpath.is_dir():
            raise FileNotFoundError(f"corpus directory not found: {dpath}")
        entries: list[tuple[str, str]] = []
        with os.scandir(dpath) as it:
            for ent in it:
                name = ent.name
                if not _is_supported_mjai_name(name):
                    continue
                if tenhou_00a9_only and "gm-" in name and "gm-00a9-" not in name:
                    continue
                entries.append((_canonical_game_key(name), ent.path))
        entries.sort(key=lambda kv: kv[1])
        for key, full_path in entries:
            if key not in seen_keys:
                seen_keys.add(key)
                out.append(full_path)
    return out


def _read_mjai_bytes(path: str) -> bytes:
    global _WORKER_ZSTD
    if path.endswith(".zst"):
        if _zstd is not None:
            if _WORKER_ZSTD is None:
                _WORKER_ZSTD = _zstd.ZstdDecompressor()
            with open(path, "rb") as fp, _WORKER_ZSTD.stream_reader(fp) as reader:
                return reader.read()
        if _stdlib_zstd is not None:
            with open(path, "rb") as fp:
                return _stdlib_zstd.decompress(fp.read())
        raise RuntimeError("zstandard (or Python 3.14+ compression.zstd) is required for .zst")
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as fp:
            return fp.read()
    with open(path, "rb") as fp:
        return fp.read()


def _ranks_and_perm(
    scores: list[int], init_wind: list[int]
) -> tuple[list[int], tuple[int, int, int, int]]:
    order = sorted(range(4), key=lambda s: (-scores[s], init_wind[s]))
    ranks = [0, 0, 0, 0]
    for pos, seat in enumerate(order):
        ranks[seat] = pos + 1
    return ranks, (order[0], order[1], order[2], order[3])


def _parse_single_game(path: str) -> tuple[list[list[float]], int, list[str], list[int]] | None:
    """Extract (kyoku_features[K, 7], perm_idx, player_names[4], ranks_1based[4]) from one log."""
    try:
        raw = _read_mjai_bytes(path)
    except _READ_ERRORS:
        return None

    names = ["", "", "", ""]
    meta_final_scores: list[int] | None = None
    init_wind: list[int] | None = None
    kyoku_feats: list[list[float]] = []

    start_scores = [25000, 25000, 25000, 25000]
    riichi_accepted = [False, False, False, False]
    end_scores: list[int] | None = None
    acc_deltas: list[int] | None = None
    kyotaku = 0

    for line in raw.splitlines():
        if not line:
            continue
        # Fast byte prefilter skips ~96% of events (tsumo/dahai/chi/pon/etc.).
        if (
            b'"start_kyoku"' not in line
            and b'"hora"' not in line
            and b'"ryukyoku"' not in line
            and b'"reach_accepted"' not in line
            and b'"start_game"' not in line
        ):
            continue
        try:
            ev = json.loads(line)
        except _JSON_PARSE_ERRORS:
            return None
        ev_type = ev.get("type")
        if ev_type == "start_game":
            ns = ev.get("names")
            if isinstance(ns, list) and len(ns) == 4:
                names = [str(x) for x in ns]
            ps = ev.get("players")
            if isinstance(ps, list) and len(ps) == 4:
                if all(isinstance(p, dict) and p.get("name") for p in ps) and not any(names):
                    names = [str(p["name"]) for p in ps]
                if all(isinstance(p, dict) and p.get("final_score") is not None for p in ps):
                    meta_final_scores = [int(p["final_score"]) for p in ps]
        elif ev_type == "start_kyoku":
            sc = ev.get("scores")
            if not isinstance(sc, list) or len(sc) != 4:
                return None
            start_scores = [int(sc[0]), int(sc[1]), int(sc[2]), int(sc[3])]
            oya = int(ev.get("oya", 0))
            if not (0 <= oya < 4):
                return None
            if init_wind is None:
                init_wind = [(seat + 4 - oya) % 4 for seat in range(4)]
            rw = BAKAZE_MAP.get(str(ev.get("bakaze", "E")), 0)
            kyoku_num = int(ev.get("kyoku", 1))
            grand_kyoku = rw * 4 + max(0, kyoku_num - 1)
            honba = int(ev.get("honba", 0))
            kyotaku = int(ev.get("kyotaku", ev.get("kyoutaku", 0)))
            kyoku_feats.append(
                [
                    grand_kyoku / 12.0,
                    honba / 8.0,
                    kyotaku / 4.0,
                    (start_scores[0] - 25000) / 10000.0,
                    (start_scores[1] - 25000) / 10000.0,
                    (start_scores[2] - 25000) / 10000.0,
                    (start_scores[3] - 25000) / 10000.0,
                ]
            )
            riichi_accepted = [False, False, False, False]
            end_scores = None
            acc_deltas = None
        elif ev_type == "reach_accepted":
            actor = int(ev.get("actor", -1))
            if 0 <= actor < 4:
                riichi_accepted[actor] = True
                kyotaku += 1
        elif ev_type == "hora":
            sc = ev.get("scores")
            dl = ev.get("deltas", ev.get("delta"))
            if isinstance(sc, list) and len(sc) == 4:
                end_scores = [int(x) for x in sc]
                kyotaku = 0
            elif isinstance(dl, list) and len(dl) == 4:
                if acc_deltas is None:
                    acc_deltas = [0, 0, 0, 0]
                for i in range(4):
                    acc_deltas[i] += int(dl[i])
                kyotaku = 0
        elif ev_type == "ryukyoku":
            sc = ev.get("scores")
            dl = ev.get("deltas", ev.get("delta"))
            if isinstance(sc, list) and len(sc) == 4:
                end_scores = [int(x) for x in sc]
            elif isinstance(dl, list) and len(dl) == 4:
                if acc_deltas is None:
                    acc_deltas = [0, 0, 0, 0]
                for i in range(4):
                    acc_deltas[i] += int(dl[i])

    if not kyoku_feats or init_wind is None:
        return None

    leftover = kyotaku * 1000

    def _award(sc_in: list[int]) -> list[int]:
        sc_out = list(sc_in)
        if leftover > 0:
            rk, _ = _ranks_and_perm(sc_out, init_wind)
            top = rk.index(1)
            sc_out[top] += leftover
        return sc_out

    if meta_final_scores is not None:
        final_scores = meta_final_scores
    elif end_scores is not None:
        final_scores = end_scores
    elif acc_deltas is not None:
        final_scores = _award(
            [
                start_scores[i] + acc_deltas[i] - (1000 if riichi_accepted[i] else 0)
                for i in range(4)
            ]
        )
    else:
        final_scores = _award(
            [start_scores[i] - (1000 if riichi_accepted[i] else 0) for i in range(4)]
        )

    ranks, perm = _ranks_and_perm(final_scores, init_wind)
    return kyoku_feats, PERM_TO_IDX[perm], names, ranks


def _parse_batch_worker(
    args: tuple[list[str], bool],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list[int]], int]:
    """Parse a batch of MJAI files inside a worker process into compact numpy arrays + EB stats."""
    paths, collect_eb = args
    feats_list: list[list[float]] = []
    lengths: list[int] = []
    labels: list[int] = []
    eb_counts: dict[str, list[int]] = {}
    skipped = 0

    for p in paths:
        parsed = _parse_single_game(p)
        if parsed is None:
            skipped += 1
            continue
        k_feats, perm_idx, names, ranks = parsed
        feats_list.extend(k_feats)
        lengths.append(len(k_feats))
        labels.append(perm_idx)
        if collect_eb:
            for seat in range(4):
                nm = names[seat].replace("\t", " ").replace("\r", " ").replace("\n", " ")
                if not nm:
                    continue
                rec = eb_counts.get(nm)
                if rec is None:
                    eb_counts[nm] = [ranks[seat], 1]
                else:
                    rec[0] += ranks[seat]
                    rec[1] += 1

    if feats_list:
        feats_arr = np.asarray(feats_list, dtype=np.float32)
    else:
        feats_arr = np.empty((0, GRP_INPUT_DIM), dtype=np.float32)
    len_arr = np.asarray(lengths, dtype=np.int32)
    lbl_arr = np.asarray(labels, dtype=np.uint8)
    return feats_arr, len_arr, lbl_arr, eb_counts, skipped


class PackedGameDataset:
    """Compact contiguous representation of variable-length kyoku sequences."""

    def __init__(self, feats: np.ndarray, lengths: np.ndarray, labels: np.ndarray) -> None:
        self.feats = feats  # [total_kyokus, 7] float32
        self.lengths = lengths  # [num_games] int32
        self.labels = labels  # [num_games] uint8 (0..23)
        self.offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        if len(lengths) > 0:
            np.cumsum(lengths, out=self.offsets[1:])

    @property
    def num_games(self) -> int:
        return len(self.lengths)

    @property
    def total_kyokus(self) -> int:
        return int(self.feats.shape[0])


def _load_split_parallel(
    paths: list[str],
    workers: int,
    collect_eb: bool,
    batch_size: int = 256,
) -> tuple[PackedGameDataset, dict[str, list[int]], int]:
    batches = [(paths[i : i + batch_size], collect_eb) for i in range(0, len(paths), batch_size)]
    feat_parts: list[np.ndarray] = []
    len_parts: list[np.ndarray] = []
    lbl_parts: list[np.ndarray] = []
    merged_eb: dict[str, list[int]] = {}
    total_skipped = 0

    if workers <= 1 or len(batches) <= 1:
        results = [_parse_batch_worker(b) for b in batches]
    else:
        with mp.Pool(processes=min(workers, len(batches))) as pool:
            results = pool.map(_parse_batch_worker, batches)

    for f_arr, l_arr, y_arr, eb_local, sk in results:
        total_skipped += sk
        if len(l_arr) > 0:
            feat_parts.append(f_arr)
            len_parts.append(l_arr)
            lbl_parts.append(y_arr)
        if collect_eb:
            for name, (rsum, cnt) in eb_local.items():
                rec = merged_eb.get(name)
                if rec is None:
                    merged_eb[name] = [rsum, cnt]
                else:
                    rec[0] += rsum
                    rec[1] += cnt

    if feat_parts:
        feats = np.concatenate(feat_parts, axis=0)
        lengths = np.concatenate(len_parts, axis=0)
        labels = np.concatenate(lbl_parts, axis=0)
    else:
        feats = np.empty((0, GRP_INPUT_DIM), dtype=np.float32)
        lengths = np.empty((0,), dtype=np.int32)
        labels = np.empty((0,), dtype=np.uint8)
    return PackedGameDataset(feats, lengths, labels), merged_eb, total_skipped


def _make_padded_batch(
    ds: PackedGameDataset,
    game_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz = len(game_indices)
    lens = ds.lengths[game_indices]
    max_t = int(lens.max())
    x = np.zeros((bsz, max_t, GRP_INPUT_DIM), dtype=np.float32)
    mask = np.zeros((bsz, max_t), dtype=np.bool_)
    y = ds.labels[game_indices].astype(np.int64)
    for bi, gi in enumerate(game_indices):
        s0 = int(ds.offsets[gi])
        tlen = int(ds.lengths[gi])
        x[bi, :tlen] = ds.feats[s0 : s0 + tlen]
        mask[bi, :tlen] = True
    return x, mask, y


def _export_grp_binary(model: Any, out_path: Path) -> None:
    """Serialize PyTorch GrpNet into exact `H3GRP1\\0\\0` little-endian f32 binary format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    buf = bytearray()
    buf.extend(GRP_MAGIC)
    buf.extend(
        struct.pack(
            "<4I",
            model.input_dim,
            model.hidden_dim,
            model.num_layers,
            model.out_dim,
        )
    )
    for layer in range(model.num_layers):
        for key in (
            f"gru.weight_ih_l{layer}",
            f"gru.weight_hh_l{layer}",
            f"gru.bias_ih_l{layer}",
            f"gru.bias_hh_l{layer}",
        ):
            arr = np.ascontiguousarray(sd[key].detach().cpu().numpy(), dtype="<f4")
            buf.extend(arr.tobytes())
    for key in ("head.weight", "head.bias"):
        arr = np.ascontiguousarray(sd[key].detach().cpu().numpy(), dtype="<f4")
        buf.extend(arr.tobytes())
    out_path.write_bytes(bytes(buf))


def _rust_reference_forward_from_binary(bin_path: Path, x_seq: np.ndarray) -> np.ndarray:
    """Pure-NumPy mirror of `native/bc/src/grp_eb.rs` reading back `H3GRP1\\0\\0`."""
    raw = bin_path.read_bytes()
    assert raw[:8] == GRP_MAGIC, "invalid magic in exported GRP binary"
    in_dim, hidden, num_layers, out_dim = struct.unpack("<4I", raw[8:24])
    assert (in_dim, out_dim) == (GRP_INPUT_DIM, GRP_OUT_DIM)
    off = 24

    def take_f64(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        count = int(np.prod(shape))
        nbytes = count * 4
        arr = np.frombuffer(raw, dtype="<f4", count=count, offset=off).astype(np.float64)
        off += nbytes
        return arr.reshape(shape)

    layers = []
    for layer in range(num_layers):
        d_in = in_dim if layer == 0 else hidden
        w_ih = take_f64((3 * hidden, d_in))
        w_hh = take_f64((3 * hidden, hidden))
        b_ih = take_f64((3 * hidden,))
        b_hh = take_f64((3 * hidden,))
        layers.append((w_ih, w_hh, b_ih, b_hh))
    head_w = take_f64((out_dim, hidden))
    head_b = take_f64((out_dim,))
    assert off == len(raw), f"trailing bytes in GRP binary: {off} != {len(raw)}"

    h_states = [np.zeros((hidden,), dtype=np.float64) for _ in range(num_layers)]
    out_logits = np.zeros((x_seq.shape[0], out_dim), dtype=np.float64)
    for t in range(x_seq.shape[0]):
        cur = x_seq[t].astype(np.float64)
        for li, (w_ih, w_hh, b_ih, b_hh) in enumerate(layers):
            h_prev = h_states[li]
            gi = w_ih @ cur + b_ih
            gh = w_hh @ h_prev + b_hh
            r = 1.0 / (1.0 + np.exp(-(gi[:hidden] + gh[:hidden])))
            z = 1.0 / (1.0 + np.exp(-(gi[hidden : 2 * hidden] + gh[hidden : 2 * hidden])))
            n = np.tanh(gi[2 * hidden :] + r * gh[2 * hidden :])
            h_new = (1.0 - z) * n + z * h_prev
            h_states[li] = h_new
            cur = h_new
        out_logits[t] = head_w @ cur + head_b
    return out_logits


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_eb_tsv(
    eb_counts: dict[str, list[int]],
    out_path: Path,
    n0: float,
    tau_r: float,
    w_min: float,
    w_max: float,
    train_games: int,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, float, int, float]] = []
    weights_list: list[float] = []
    ge_100 = 0
    for name, (rank_sum, games) in eb_counts.items():
        raw_avg = rank_sum / games
        shrunk = (rank_sum + 2.50 * n0) / (games + n0)
        w = math.exp((2.50 - shrunk) / tau_r)
        w = max(w_min, min(w_max, w))
        rows.append((name, w, games, raw_avg))
        weights_list.append(w)
        if games >= 100:
            ge_100 += 1
    rows.sort(key=lambda r: (-r[2], r[0]))

    with open(out_path, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(
            f"# hydra3_v71_player_weights_eb n0={n0:.4f} tau_r={tau_r:.4f} "
            f"w_min={w_min:.4f} w_max={w_max:.4f} train_games={train_games}\n"
        )
        fp.write("player_name\tweight\tgames\tavg_rank\n")
        for name, w, games, raw_avg in rows:
            fp.write(f"{name}\t{w:.6f}\t{games}\t{raw_avg:.6f}\n")

    w_arr = np.asarray(weights_list, dtype=np.float64) if weights_list else np.asarray([1.0])
    return {
        "unique_players": len(rows),
        "players_ge_100_games": ge_100,
        "n0": n0,
        "tau_r": tau_r,
        "w_min": w_min,
        "w_max": w_max,
        "weight_min": float(w_arr.min()),
        "weight_p50": float(np.median(w_arr)),
        "weight_mean": float(w_arr.mean()),
        "weight_max": float(w_arr.max()),
    }


def _train_and_eval_grp(
    train_ds: PackedGameDataset,
    val_ds: PackedGameDataset,
    args: argparse.Namespace,
    out_grp_path: Path,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    class GrpNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_dim = GRP_INPUT_DIM
            self.hidden_dim = GRP_HIDDEN_DIM
            self.num_layers = GRP_NUM_LAYERS
            self.out_dim = GRP_OUT_DIM
            self.gru = nn.GRU(
                GRP_INPUT_DIM,
                GRP_HIDDEN_DIM,
                num_layers=GRP_NUM_LAYERS,
                batch_first=True,
            )
            self.head = nn.Linear(GRP_HIDDEN_DIM, GRP_OUT_DIM)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, _ = self.gru(x)
            return self.head(h)

    model = GrpNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(train_ds.num_games / args.batch_size))
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=args.min_lr
    )

    # Precompute permutation marginalization matrix [24, 4, 4] (perm -> seat, rank0)
    # and true final rank table [24, 4] (perm -> rank0[seat]).
    perm_marg_np = np.zeros((GRP_OUT_DIM, 4, 4), dtype=np.float32)
    perm_seat_rank_np = np.zeros((GRP_OUT_DIM, 4), dtype=np.int64)
    for p_idx, perm in enumerate(PERMS_24):
        for rank0, seat in enumerate(perm):
            perm_marg_np[p_idx, seat, rank0] = 1.0
            perm_seat_rank_np[p_idx, seat] = rank0
    perm_marg_t = torch.from_numpy(perm_marg_np).to(device)
    perm_seat_rank_t = torch.from_numpy(perm_seat_rank_np).to(device)

    @torch.no_grad()
    def evaluate(ds: PackedGameDataset) -> dict[str, float]:
        model.eval()
        nll_sum = 0.0
        nll_cnt = 0
        post_nll_sum = 0.0
        post_nll_cnt = 0
        marg_ce_sum = 0.0
        brier_sum = 0.0
        top1_sum = 0.0
        seat_steps = 0
        n_bins = 15
        bin_conf = np.zeros(n_bins, dtype=np.float64)
        bin_acc = np.zeros(n_bins, dtype=np.float64)
        bin_cnt = np.zeros(n_bins, dtype=np.int64)

        all_idx = np.arange(ds.num_games, dtype=np.int64)
        for start in range(0, ds.num_games, args.batch_size):
            batch_idx = all_idx[start : start + args.batch_size]
            x_np, mask_np, y_np = _make_padded_batch(ds, batch_idx)
            x_t = torch.from_numpy(x_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            y_t = torch.from_numpy(y_np).to(device)
            logits = model(x_t)  # [B, T, 24]
            bsz, tmax, _ = logits.shape
            y_exp = y_t.unsqueeze(1).expand(bsz, tmax)
            per_step_ce = F.cross_entropy(
                logits.reshape(-1, GRP_OUT_DIM),
                y_exp.reshape(-1),
                reduction="none",
            ).reshape(bsz, tmax)
            nll_sum += float(per_step_ce[mask_t].sum().item())
            nll_cnt += int(mask_t.sum().item())

            if tmax > 1:
                post_mask = mask_t[:, 1:]
                post_nll_sum += float(per_step_ce[:, 1:][post_mask].sum().item())
                post_nll_cnt += int(post_mask.sum().item())

            probs_24 = F.softmax(logits, dim=-1)  # [B, T, 24]
            valid_p24 = probs_24[mask_t]  # [N, 24]
            valid_y = y_exp[mask_t]  # [N]
            p_sr = torch.einsum("np,psr->nsr", valid_p24, perm_marg_t)  # [N, 4, 4]
            true_r = perm_seat_rank_t[valid_y]  # [N, 4]
            true_oh = F.one_hot(true_r, num_classes=4).to(p_sr.dtype)  # [N, 4, 4]

            p_true = p_sr.gather(-1, true_r.unsqueeze(-1)).squeeze(-1).clamp_min(1e-7)
            marg_ce_sum += float((-torch.log(p_true)).sum().item())
            brier_sum += float(((p_sr - true_oh) ** 2).sum(dim=-1).sum().item())
            top1_sum += float((p_sr.argmax(dim=-1) == true_r).sum().item())
            seat_steps += int(true_r.numel())

            # 15-bin calibration across all marginal (step, seat, rank) binary probabilities.
            p_flat = p_sr.reshape(-1).detach().cpu().numpy().astype(np.float64)
            y_flat = true_oh.reshape(-1).detach().cpu().numpy().astype(np.float64)
            bins = np.clip((p_flat * n_bins).astype(np.int64), 0, n_bins - 1)
            np.add.at(bin_conf, bins, p_flat)
            np.add.at(bin_acc, bins, y_flat)
            np.add.at(bin_cnt, bins, 1)

        total_prob_entries = int(bin_cnt.sum())
        ece = 0.0
        if total_prob_entries > 0:
            for b in range(n_bins):
                if bin_cnt[b] > 0:
                    ece += abs(bin_conf[b] - bin_acc[b]) / total_prob_entries

        return {
            "val_perm_nll": nll_sum / max(1, nll_cnt),
            "val_post_kyoku_perm_nll": post_nll_sum / max(1, post_nll_cnt),
            "val_marginal_ce": marg_ce_sum / max(1, seat_steps),
            "val_marginal_brier": brier_sum / max(1, seat_steps),
            "val_marginal_top1": top1_sum / max(1, seat_steps),
            "val_marginal_ece": float(ece),
        }

    rng = np.random.default_rng(args.seed)
    best_nll = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm_idx = rng.permutation(train_ds.num_games)
        tr_loss_sum = 0.0
        tr_tok_cnt = 0
        for start in range(0, train_ds.num_games, args.batch_size):
            batch_idx = perm_idx[start : start + args.batch_size]
            x_np, mask_np, y_np = _make_padded_batch(train_ds, batch_idx)
            x_t = torch.from_numpy(x_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            y_t = torch.from_numpy(y_np).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_t)
            bsz, tmax, _ = logits.shape
            y_exp = y_t.unsqueeze(1).expand(bsz, tmax)
            per_step_ce = F.cross_entropy(
                logits.reshape(-1, GRP_OUT_DIM),
                y_exp.reshape(-1),
                reduction="none",
            ).reshape(bsz, tmax)
            valid_cnt = mask_t.sum().clamp_min(1)
            loss = per_step_ce[mask_t].sum() / valid_cnt
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            tr_loss_sum += float(per_step_ce[mask_t].sum().item())
            tr_tok_cnt += int(mask_t.sum().item())

        val_m = evaluate(val_ds)
        tr_nll = tr_loss_sum / max(1, tr_tok_cnt)
        print(
            f"[GRP epoch {epoch:02d}/{args.epochs:02d}] "
            f"train_nll={tr_nll:.5f} val_nll={val_m['val_perm_nll']:.5f} "
            f"val_post_nll={val_m['val_post_kyoku_perm_nll']:.5f} "
            f"val_marg_ce={val_m['val_marginal_ce']:.5f} "
            f"val_brier={val_m['val_marginal_brier']:.5f} "
            f"val_ece={val_m['val_marginal_ece']:.5f}",
            flush=True,
        )
        if val_m["val_perm_nll"] < best_nll:
            best_nll = val_m["val_perm_nll"]
            best_epoch = epoch
            best_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None, "training produced no valid checkpoint"
    model.load_state_dict(best_state)
    _export_grp_binary(model, out_grp_path)

    # Verify exact PyTorch <-> Rust (`H3GRP1\0\0`) forward parity on real validation games.
    # Run on CPU IEEE FP32 so CUDA/cuDNN TF32 tensor-core rounding (~1e-3) does not mask
    # exact parity against the CPU IEEE FP32/FP64 Rust runtime implementation.
    model_cpu = model.to(torch.device("cpu")).eval()
    max_abs_diff = 0.0
    check_games = min(8, val_ds.num_games)
    with torch.no_grad():
        for gi in range(check_games):
            s0 = int(val_ds.offsets[gi])
            tlen = int(val_ds.lengths[gi])
            seq_np = val_ds.feats[s0 : s0 + tlen]
            pt_logits = (
                model_cpu(torch.from_numpy(seq_np).unsqueeze(0))
                .squeeze(0)
                .numpy()
                .astype(np.float64)
            )
            rs_logits = _rust_reference_forward_from_binary(out_grp_path, seq_np)
            diff = float(np.max(np.abs(pt_logits - rs_logits)))
            max_abs_diff = max(max_abs_diff, diff)
    assert max_abs_diff < 1e-4, f"PyTorch vs Rust GRP forward mismatch: max_abs_diff={max_abs_diff}"

    return {
        "best_epoch": best_epoch,
        "device": str(device),
        "rust_parity_max_abs_diff": max_abs_diff,
        **best_metrics,
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Fit train-only Hydra3 v7.1 GRP (2-layer GRU) + Empirical-Bayes player weights."
    )
    ap.add_argument(
        "--root-dir",
        type=Path,
        default=Path("/mnt/samsung_nvme/samsung/mahjong_dataset"),
        help="Root directory containing tenhou-houou-YYYY folders.",
    )
    ap.add_argument(
        "--train-dirs",
        type=str,
        default=DEFAULT_TRAIN_DIRS,
        help="Comma-separated training directory names (strictly disjoint from --val-dirs).",
    )
    ap.add_argument(
        "--val-dirs",
        type=str,
        default=DEFAULT_VAL_DIRS,
        help="Comma-separated validation holdout directory names.",
    )
    ap.add_argument("--out-grp", type=Path, required=True, help="Output path for grp_v71.bin.")
    ap.add_argument(
        "--out-eb", type=Path, required=True, help="Output path for player_weights_v71.tsv."
    )
    ap.add_argument(
        "--out-report", type=Path, required=True, help="Output path for grp_eb_report.json."
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 4, 48),
        help="Parallel worker processes for MJAI log parsing.",
    )
    ap.add_argument("--epochs", type=int, default=12, help="Number of GRP training epochs.")
    ap.add_argument("--batch-size", type=int, default=1024, help="Games per GRP minibatch.")
    ap.add_argument("--lr", type=float, default=3e-3, help="Peak AdamW learning rate.")
    ap.add_argument("--min-lr", type=float, default=1e-4, help="Cosine final learning rate.")
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Torch device for GRP training.",
    )
    ap.add_argument(
        "--max-train-games",
        type=int,
        default=0,
        help="Optional cap on training files (0 = all; for smoke tests).",
    )
    ap.add_argument(
        "--max-val-games",
        type=int,
        default=0,
        help="Optional cap on validation files (0 = all).",
    )
    ap.add_argument(
        "--tenhou-00a9-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict Tenhou logs to standard 4p red-fives hanchan (gm-00a9-).",
    )
    ap.add_argument("--n0", type=float, default=150.0, help="EB shrinkage prior pseudo-games.")
    ap.add_argument("--tau-r", type=float, default=0.10, help="EB rank-weight temperature.")
    ap.add_argument("--w-min", type=float, default=0.5, help="Minimum actor skill weight.")
    ap.add_argument("--w-max", type=float, default=2.0, help="Maximum actor skill weight.")
    return ap.parse_args()


def main() -> None:
    t0 = time.monotonic()
    args = _parse_args()

    train_dirs = [d.strip() for d in args.train_dirs.split(",") if d.strip()]
    val_dirs = [d.strip() for d in args.val_dirs.split(",") if d.strip()]
    assert train_dirs, "--train-dirs must not be empty"
    assert val_dirs, "--val-dirs must not be empty"
    assert set(train_dirs).isdisjoint(set(val_dirs)), (
        f"HOLDOUT VIOLATION: train_dirs and val_dirs overlap: {set(train_dirs) & set(val_dirs)}"
    )
    for d in train_dirs:
        assert "2026" not in d, f"HOLDOUT VIOLATION: 2026 directory in train_dirs: {d}"

    # Scan validation holdout FIRST so duplicate game keys can never leak into train.
    seen_keys: set[str] = set()
    val_files = _collect_dir_files(args.root_dir, val_dirs, args.tenhou_00a9_only, seen_keys)
    train_files = _collect_dir_files(args.root_dir, train_dirs, args.tenhou_00a9_only, seen_keys)

    # STRICT HOLDOUT ISOLATION ASSERTIONS (train_files must NEVER touch val-dirs or 2026).
    val_dir_resolved = [str((args.root_dir / vd).resolve()) + os.sep for vd in val_dirs]
    val_set = set(val_files)
    for fp in train_files:
        assert fp not in val_set, f"HOLDOUT VIOLATION: val file in train_files: {fp}"
        p_obj = Path(fp)
        assert not any("2026" in part for part in p_obj.parent.parts), (
            f"HOLDOUT VIOLATION: 2026 directory in train_files: {fp}"
        )
        assert not p_obj.name.startswith("2026"), (
            f"HOLDOUT VIOLATION: 2026 game log in train_files: {fp}"
        )
        resolved = str(p_obj.resolve())
        for vpref in val_dir_resolved:
            assert not resolved.startswith(vpref), (
                f"HOLDOUT VIOLATION: train file resolves under val dir: {fp} -> {resolved}"
            )

    if args.max_train_games > 0:
        train_files = train_files[: args.max_train_games]
    if args.max_val_games > 0:
        val_files = val_files[: args.max_val_games]

    assert train_files, "no training files discovered"
    assert val_files, "no validation files discovered"
    print(
        f"Discovered {len(train_files)} train files, {len(val_files)} val files "
        f"(holdout isolation verified).",
        flush=True,
    )

    t_parse = time.monotonic()
    train_ds, eb_counts, train_skipped = _load_split_parallel(
        train_files, workers=args.workers, collect_eb=True
    )
    val_ds, _, val_skipped = _load_split_parallel(val_files, workers=args.workers, collect_eb=False)
    parse_sec = time.monotonic() - t_parse
    print(
        f"Parsed train={train_ds.num_games} games ({train_ds.total_kyokus} kyokus, "
        f"skipped={train_skipped}), val={val_ds.num_games} games "
        f"({val_ds.total_kyokus} kyokus, skipped={val_skipped}) in {parse_sec:.1f}s.",
        flush=True,
    )
    assert train_ds.num_games > 0 and val_ds.num_games > 0, "empty parsed dataset"

    eb_stats = _write_eb_tsv(
        eb_counts=eb_counts,
        out_path=args.out_eb,
        n0=args.n0,
        tau_r=args.tau_r,
        w_min=args.w_min,
        w_max=args.w_max,
        train_games=train_ds.num_games,
    )
    grp_metrics = _train_and_eval_grp(train_ds, val_ds, args, args.out_grp)

    report = {
        "holdout_isolation_verified": True,
        "train_dirs": train_dirs,
        "val_dirs": val_dirs,
        "tenhou_00a9_only": bool(args.tenhou_00a9_only),
        "train_files": len(train_files),
        "val_files": len(val_files),
        "train_games_parsed": train_ds.num_games,
        "val_games_parsed": val_ds.num_games,
        "train_games_skipped": train_skipped,
        "val_games_skipped": val_skipped,
        "train_kyokus": train_ds.total_kyokus,
        "val_kyokus": val_ds.total_kyokus,
        "grp_arch": {
            "magic": "H3GRP1\\0\\0",
            "input_dim": GRP_INPUT_DIM,
            "hidden_dim": GRP_HIDDEN_DIM,
            "num_layers": GRP_NUM_LAYERS,
            "out_dim": GRP_OUT_DIM,
        },
        "grp_metrics": grp_metrics,
        "eb_stats": eb_stats,
        "artifacts": {
            "grp_path": str(args.out_grp),
            "grp_bytes": args.out_grp.stat().st_size,
            "grp_sha256": _sha256_file(args.out_grp),
            "eb_path": str(args.out_eb),
            "eb_bytes": args.out_eb.stat().st_size,
            "eb_sha256": _sha256_file(args.out_eb),
        },
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote GRP ({args.out_grp}), EB ({args.out_eb}), report ({args.out_report}).", flush=True
    )


if __name__ == "__main__":
    main()
