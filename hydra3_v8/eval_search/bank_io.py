"""OPD shard writer and checkpoint path helpers."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from hydra3_v8.eval_search.numerics import _f32_to_bf16_u16_any_np, _f32_to_bf16_u16_np


class OpdShardWriter:
    """Atomic S3/S4 Buffer-OPD `.npz` shard producer for Stage-2 searched roots."""

    SHARD_KEYS: tuple[str, ...] = (
        "tok_pub_u16",
        "events_u32",
        "event_lens",
        "desc_bk",
        "legal_counts",
        "sigma_star",
        "q_completed",
        "old_logits",
        "override_mask",
        "dq_gain",
        "gamma_purif",
        "delta_jensen",
    )
    V73_EXTRA_KEYS: tuple[str, ...] = ("tok_ext_u16", "cand_feat_u16")

    def __init__(
        self,
        out_dir: str | Path,
        shard_size: int = 8192,
        *,
        wire_version: int = 6,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.shard_size = max(1, int(shard_size))
        self.wire_version = int(wire_version)
        if self.wire_version not in (6, 7):
            raise ValueError(f"OpdShardWriter wire_version must be 6 or 7, got {self.wire_version}")
        self.max_events = 96 if self.wire_version >= 7 else 72
        self.shard_keys: tuple[str, ...] = (
            self.SHARD_KEYS + self.V73_EXTRA_KEYS if self.wire_version >= 7 else self.SHARD_KEYS
        )
        self._buf: dict[str, list[np.ndarray]] = {k: [] for k in self.shard_keys}
        self._buffered: int = 0
        self.shards_written: int = 0
        self.total_written: int = 0

    def append(
        self,
        *,
        tok_pub_128: np.ndarray,
        events_u32: np.ndarray,
        event_lens: np.ndarray,
        desc_bk: np.ndarray,
        legal_counts: np.ndarray,
        sigma_star: np.ndarray,
        q_completed: np.ndarray,
        old_logits: np.ndarray,
        override_mask: np.ndarray,
        dq_gain: np.ndarray,
        gamma_purif: np.ndarray,
        delta_jensen: np.ndarray,
        tok_ext_u16: np.ndarray | None = None,
        cand_feat_u16: np.ndarray | None = None,
    ) -> None:
        n_rows = int(np.asarray(legal_counts).shape[0])
        if n_rows <= 0:
            return
        ev_arr = np.ascontiguousarray(events_u32, dtype=np.uint32)
        if ev_arr.ndim != 2 or ev_arr.shape[1] != self.max_events:
            raise ValueError(
                f"OpdShardWriter(wire_version={self.wire_version}) expected events_u32 "
                f"shape (N, {self.max_events}), got {ev_arr.shape}"
            )
        row_map: dict[str, np.ndarray] = {
            "tok_pub_u16": _f32_to_bf16_u16_np(tok_pub_128),
            "events_u32": ev_arr,
            "event_lens": np.ascontiguousarray(event_lens, dtype=np.int32),
            "desc_bk": np.ascontiguousarray(desc_bk, dtype=np.int8),
            "legal_counts": np.ascontiguousarray(legal_counts, dtype=np.int32),
            "sigma_star": np.ascontiguousarray(sigma_star, dtype=np.float32),
            "q_completed": np.ascontiguousarray(q_completed, dtype=np.float32),
            "old_logits": np.ascontiguousarray(old_logits, dtype=np.float32),
            "override_mask": np.ascontiguousarray(override_mask, dtype=np.bool_),
            "dq_gain": np.ascontiguousarray(dq_gain, dtype=np.float32),
            "gamma_purif": np.ascontiguousarray(gamma_purif, dtype=np.float32),
            "delta_jensen": np.ascontiguousarray(delta_jensen, dtype=np.float32),
        }
        if self.wire_version >= 7:
            if tok_ext_u16 is None or cand_feat_u16 is None:
                raise ValueError(
                    "OpdShardWriter(wire_version=7) requires tok_ext_u16 and cand_feat_u16"
                )
            row_map["tok_ext_u16"] = _f32_to_bf16_u16_any_np(tok_ext_u16)
            row_map["cand_feat_u16"] = _f32_to_bf16_u16_any_np(cand_feat_u16)
        for k, arr in row_map.items():
            self._buf[k].append(arr)
        self._buffered += n_rows
        while self._buffered >= self.shard_size:
            self._flush_n(self.shard_size)

    def _flush_n(self, n_rows: int) -> None:
        if n_rows <= 0 or self._buffered <= 0:
            return
        n_take = min(int(n_rows), self._buffered)
        merged: dict[str, np.ndarray] = {
            k: (v[0] if len(v) == 1 else np.concatenate(v, axis=0)) for k, v in self._buf.items()
        }
        payload = {k: np.ascontiguousarray(arr[:n_take]) for k, arr in merged.items()}
        rem = self._buffered - n_take
        if rem > 0:
            self._buf = {k: [np.ascontiguousarray(arr[n_take:])] for k, arr in merged.items()}
        else:
            self._buf = {k: [] for k in self.shard_keys}
        self._buffered = rem

        self.out_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.out_dir / f"shard_{self.shards_written:04d}.npz"
        tmp_path = self.out_dir / f".shard_{self.shards_written:04d}.tmp.{os.getpid()}.npz"
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, final_path)
        self.shards_written += 1
        self.total_written += n_take

    def flush(self) -> None:
        if self._buffered > 0:
            self._flush_n(self._buffered)


def _resolve_vgrp_ckpt_path(vgrp_ckpt: str, cand_arch: str = "") -> str:
    """Resolve explicit `--vgrp-ckpt` or auto-detect `v7/v7.2/assets/vgrp_h3grp2*.bin` (OPD-P1-8)."""
    explicit = str(vgrp_ckpt or "").strip()
    if explicit:
        return explicit
    repo_root = Path(__file__).resolve().parents[2]
    names = (
        ("vgrp_h3grp2_v2_21m_s1.bin", "vgrp_h3grp2.bin")
        if str(cand_arch).strip().lower() == "21m"
        else ("vgrp_h3grp2.bin",)
    )
    for name in names:
        for cand in (
            Path("v7/v7.2/assets") / name,
            repo_root / "v7" / "v7.2" / "assets" / name,
        ):
            if cand.is_file():
                return str(cand)
    return ""
