"""Stage S3 Periodic-Refresh Semi-Online Buffer-OPD `.npz` shard watcher & sampler.

Watches a directory populated atomically by `eval_search_tpu.py`'s `OpdShardWriter`
(`shard_0000.npz`, ...), enforces a per-shard `max_passes` staleness cap, and yields
static-shape dense override-stratified microbatches (`valid_row_mask` padded when a
stratum is smaller than `batch_size`) for `opd_buffer_minibatch_loss`.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    CAND_FEAT_COLS_V73,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    default_max_events_for_wire,
    wire_has_cand_feat,
    wire_has_tok_ext,
)

OPD_SHARD_KEYS: tuple[str, ...] = (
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

OPD_SHARD_V73_EXTRA_KEYS: tuple[str, ...] = (
    "tok_ext_u16",
    "cand_feat_u16",
)
OPD_SHARD_V73_KEYS: tuple[str, ...] = OPD_SHARD_KEYS + OPD_SHARD_V73_EXTRA_KEYS
OPD_SHARD_V8_KEYS: tuple[str, ...] = OPD_SHARD_KEYS + ("tok_ext_u16",)


def opd_shard_specs(
    wire_version: int = WIRE_VERSION_V72,
) -> tuple[tuple[str, ...], dict[str, tuple[tuple[int, ...], np.dtype[Any]]]]:
    """Return `(keys, specs)` for OPD `.npz` shards matching `wire_version` (`6`, `7`, or `8`)."""
    wv = int(wire_version)
    if wv not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
        raise ValueError(f"Unsupported wire_version={wire_version!r}; expected 6, 7, or 8")
    max_ev = default_max_events_for_wire(wv)
    specs: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {
        "tok_pub_u16": ((SEQ_LEN, PUBLIC_WIRE_WIDTH), np.dtype(np.uint16)),
        "events_u32": ((max_ev,), np.dtype(np.uint32)),
        "event_lens": ((), np.dtype(np.int32)),
        "desc_bk": ((32, 16), np.dtype(np.int8)),
        "legal_counts": ((), np.dtype(np.int32)),
        "sigma_star": ((32,), np.dtype(np.float32)),
        "q_completed": ((32,), np.dtype(np.float32)),
        "old_logits": ((32,), np.dtype(np.float32)),
        "override_mask": ((), np.dtype(np.bool_)),
        "dq_gain": ((), np.dtype(np.float32)),
        "gamma_purif": ((), np.dtype(np.float32)),
        "delta_jensen": ((), np.dtype(np.float32)),
    }
    if wire_has_tok_ext(wv):
        specs["tok_ext_u16"] = ((SEQ_LEN, TOK_EXT_COLS_V73), np.dtype(np.uint16))
    if wire_has_cand_feat(wv):
        specs["cand_feat_u16"] = ((32, CAND_FEAT_COLS_V73), np.dtype(np.uint16))
        return OPD_SHARD_V73_KEYS, specs
    if wire_has_tok_ext(wv):
        return OPD_SHARD_V8_KEYS, specs
    return OPD_SHARD_KEYS, specs


_SHARD_SPECS: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = opd_shard_specs(WIRE_VERSION_V72)[
    1
]


@dataclass
class _LoadedShard:
    name: str
    path: Path
    size: int
    data: dict[str, np.ndarray]
    ov_idx: np.ndarray
    non_idx: np.ndarray
    samples_drawn: int = 0
    ov_samples_drawn: int = 0
    non_samples_drawn: int = 0

    @property
    def passes(self) -> float:
        return float(self.samples_drawn) / float(max(self.size, 1))

    @property
    def ov_passes(self) -> float:
        if len(self.ov_idx) <= 0:
            return 0.0
        return float(self.ov_samples_drawn) / float(max(len(self.ov_idx), 1))


def _is_valid_shard_file(path: Path) -> bool:
    name = path.name
    if not name.startswith("shard_") or not name.endswith(".npz"):
        return False
    if ".tmp" in name:
        return False
    return path.is_file()


def _load_shard_npz(path: Path, *, wire_version: int = WIRE_VERSION_V72) -> _LoadedShard | None:
    """Atomically load and validate one `OpdShardWriter` `.npz` shard."""
    shard_keys, shard_specs = opd_shard_specs(wire_version)
    try:
        with np.load(path, allow_pickle=False) as zf:
            missing = [k for k in shard_keys if k not in zf.files]
            if missing:
                raise ValueError(f"OPD shard {path} missing required keys: {missing}")
            data: dict[str, np.ndarray] = {}
            n_rows: int | None = None
            for k in shard_keys:
                tail_shape, target_dtype = shard_specs[k]
                arr = np.ascontiguousarray(zf[k], dtype=target_dtype)
                if arr.ndim != 1 + len(tail_shape) or arr.shape[1:] != tail_shape:
                    raise ValueError(
                        f"OPD shard {path} key {k!r} has shape {arr.shape}, "
                        f"expected (N, *{tail_shape})"
                    )
                if n_rows is None:
                    n_rows = int(arr.shape[0])
                elif int(arr.shape[0]) != n_rows:
                    raise ValueError(
                        f"OPD shard {path} row count mismatch on {k!r}: {arr.shape[0]} != {n_rows}"
                    )
                data[k] = arr
    except (OSError, EOFError, zipfile.BadZipFile):
        return None

    if n_rows is None or n_rows <= 0:
        return None

    ov_mask = data["override_mask"]
    ov_idx = np.flatnonzero(ov_mask).astype(np.int32)
    non_idx = np.flatnonzero(~ov_mask).astype(np.int32)
    return _LoadedShard(
        name=path.name,
        path=path,
        size=n_rows,
        data=data,
        ov_idx=ov_idx,
        non_idx=non_idx,
        samples_drawn=0,
    )


class OpdShardBuffer:
    """Hot-reloading, staleness-capped, override-stratified `.npz` shard consumer."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        max_passes: float = 5.5,
        max_ov_passes: float = 8.0,
        override_frac: float = 0.50,
        seed: int = 0,
        wire_version: int = WIRE_VERSION_V72,
    ) -> None:
        if float(max_passes) <= 0.0:
            raise ValueError(f"max_passes must be > 0, got {max_passes}")
        if not (0.0 <= float(override_frac) <= 1.0):
            raise ValueError(f"override_frac must be in [0, 1], got {override_frac}")
        self.wire_version = int(wire_version)
        self._shard_keys, self._shard_specs = opd_shard_specs(self.wire_version)
        self.max_events = default_max_events_for_wire(self.wire_version)
        self.shard_dir = Path(shard_dir)
        self.max_passes = float(max_passes)
        self.max_ov_passes = float(max_ov_passes)
        self.override_frac = float(override_frac)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._shards: list[_LoadedShard] = []
        self._loaded_names: set[str] = set()
        self._retired_names: set[str] = set()
        self._restored_draws: dict[str, int] = {}
        self._restored_ov_draws: dict[str, int] = {}
        self._restored_non_draws: dict[str, int] = {}
        self.poll()

    def _ov_exhausted(self, sh: _LoadedShard) -> bool:
        return (
            self.max_ov_passes > 0.0
            and int(sh.ov_idx.size) > 0
            and sh.ov_passes >= self.max_ov_passes
        )

    def _is_expired(self, sh: _LoadedShard) -> bool:
        return (
            sh.name in self._retired_names
            or sh.passes >= self.max_passes
            or (self._ov_exhausted(sh) and int(sh.non_idx.size) == 0)
        )

    def poll(self) -> int:
        """Scan `shard_dir` for newly materialized `shard_*.npz` files; return count loaded."""
        self._retire_expired()
        if not self.shard_dir.is_dir():
            return 0
        loaded_now = 0
        candidates = sorted(p for p in self.shard_dir.iterdir() if _is_valid_shard_file(p))
        for path in candidates:
            name = path.name
            if name in self._loaded_names or name in self._retired_names:
                continue
            shard = _load_shard_npz(path, wire_version=self.wire_version)
            if shard is None:
                continue
            prior_draws = self._restored_draws.pop(name, 0)
            if prior_draws > 0:
                shard.samples_drawn = int(prior_draws)
            prior_ov_draws = self._restored_ov_draws.pop(name, 0)
            if prior_ov_draws > 0:
                shard.ov_samples_drawn = int(prior_ov_draws)
            prior_non_draws = self._restored_non_draws.pop(name, 0)
            if prior_non_draws > 0:
                shard.non_samples_drawn = int(prior_non_draws)
            if self._is_expired(shard):
                self._retired_names.add(name)
                continue
            self._shards.append(shard)
            self._loaded_names.add(name)
            loaded_now += 1
        return loaded_now

    def _retire_expired(self) -> int:
        if not self._shards:
            return 0
        kept: list[_LoadedShard] = []
        retired_now = 0
        for sh in self._shards:
            if self._is_expired(sh):
                self._loaded_names.discard(sh.name)
                self._retired_names.add(sh.name)
                retired_now += 1
            else:
                kept.append(sh)
        if retired_now > 0:
            self._shards = kept
        return retired_now

    def sample_batch(self, batch_size: int = 512) -> dict[str, np.ndarray] | None:
        """Sample a dense `[batch_size, ...]` override-stratified microbatch or `None` if empty.

        Draws `round(batch_size * override_frac)` override rows (`override_mask == True`) from
        shards whose `ov_passes < max_ov_passes` (when `max_ov_passes > 0`) and
        `batch_size - n_ov` non-override anchor rows (`override_mask == False`) without
        replacement across all active shards. When all active shards have exhausted their
        override pass budget while remaining below `max_passes` overall, falls back to drawing
        non-override rows so shards keep draining cleanly. When an active stratum has fewer rows
        than its target quota, pads remaining slots with zeros and sets `valid_row_mask[i] = False`
        so the consumer maintains a fixed static batch shape with zero XLA recompilation.
        """
        bsz = int(batch_size)
        if bsz <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        self.poll()
        if not self._shards:
            return None

        ov_counts = np.array(
            [0 if self._ov_exhausted(sh) else int(sh.ov_idx.size) for sh in self._shards],
            dtype=np.int64,
        )
        non_counts = np.array([int(sh.non_idx.size) for sh in self._shards], dtype=np.int64)
        tot_ov = int(np.sum(ov_counts))
        tot_non = int(np.sum(non_counts))
        if (tot_ov + tot_non) <= 0:
            return None

        n_ov_target = round(float(bsz) * self.override_frac)
        n_ov_target = min(bsz, max(0, n_ov_target))
        n_non_target = bsz - n_ov_target

        if tot_ov > 0:
            n_ov = min(n_ov_target, tot_ov)
            n_non = min(n_non_target, tot_non)
        else:
            # All active shards exhausted their override budget (or contain no overrides):
            # fall back to non-override rows until shards hit overall `max_passes`.
            n_ov = 0
            n_non = min(bsz, tot_non)

        n_valid = n_ov + n_non
        if n_valid <= 0:
            return None

        ov_sel = self._draw_stratum(ov_counts, n_ov, is_override=True)
        non_sel = self._draw_stratum(non_counts, n_non, is_override=False)

        pairs_sh = np.concatenate([ov_sel[0], non_sel[0]], axis=0)
        pairs_row = np.concatenate([ov_sel[1], non_sel[1]], axis=0)
        pairs_is_ov = np.zeros((n_valid,), dtype=np.bool_)
        pairs_is_ov[:n_ov] = True
        if n_valid > 1:
            perm = self._rng.permutation(n_valid)
            pairs_sh = pairs_sh[perm]
            pairs_row = pairs_row[perm]
            pairs_is_ov = pairs_is_ov[perm]

        batch: dict[str, np.ndarray] = {}
        for k in self._shard_keys:
            tail_shape, target_dtype = self._shard_specs[k]
            batch[k] = np.zeros((bsz, *tail_shape), dtype=target_dtype)
        valid_row_mask = np.zeros((bsz,), dtype=np.bool_)
        valid_row_mask[:n_valid] = True

        # Vectorized per-shard gather keeps sampling under ~0.5 ms at B=512.
        for s_i, sh in enumerate(self._shards):
            m = pairs_sh == s_i
            if not bool(np.any(m)):
                continue
            dst_pos = np.flatnonzero(m)
            src_rows = pairs_row[dst_pos]
            for k in self._shard_keys:
                batch[k][dst_pos] = sh.data[k][src_rows]
            n_drawn = int(dst_pos.size)
            n_ov_drawn = int(np.count_nonzero(pairs_is_ov[dst_pos]))
            sh.samples_drawn += n_drawn
            sh.ov_samples_drawn += n_ov_drawn
            sh.non_samples_drawn += n_drawn - n_ov_drawn

        batch["valid_row_mask"] = valid_row_mask
        self._retire_expired()
        return batch

    def _draw_stratum(
        self, counts: np.ndarray, n_draw: int, *, is_override: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        if n_draw <= 0:
            z = np.empty((0,), dtype=np.int32)
            return z, z
        total = int(np.sum(counts))
        flat_picks = self._rng.choice(total, size=n_draw, replace=False)
        cum = np.cumsum(counts)
        sh_ids = np.searchsorted(cum, flat_picks, side="right").astype(np.int32)
        starts = np.zeros_like(cum)
        if cum.size > 1:
            starts[1:] = cum[:-1]
        in_stratum = (flat_picks - starts[sh_ids]).astype(np.int32)
        row_ids = np.empty((n_draw,), dtype=np.int32)
        for s_i in np.unique(sh_ids).tolist():
            si = int(s_i)
            m = sh_ids == si
            pool = self._shards[si].ov_idx if is_override else self._shards[si].non_idx
            row_ids[m] = pool[in_stratum[m]]
        return sh_ids, row_ids

    def telemetry(self) -> dict[str, float | int]:
        """Return active shard, root, override, pass-count, and retirement telemetry."""
        n_active = len(self._shards)
        total_roots = int(sum(sh.size for sh in self._shards))
        ov_roots = int(sum(int(sh.ov_idx.size) for sh in self._shards))
        if total_roots > 0:
            mean_passes = float(sum(sh.samples_drawn for sh in self._shards)) / float(total_roots)
        else:
            mean_passes = 0.0
        if ov_roots > 0:
            mean_ov_passes = float(sum(sh.ov_samples_drawn for sh in self._shards)) / float(
                ov_roots
            )
        else:
            mean_ov_passes = 0.0
        return {
            "active_shards": n_active,
            "total_active_roots": total_roots,
            "override_roots": ov_roots,
            "mean_passes": mean_passes,
            "opd_buf_mean_ov_passes": mean_ov_passes,
            "retired_shards": len(self._retired_names),
        }

    def export_state(self) -> dict[str, Any]:
        """Serialize pass consumption and retired shard names for preemption-proof resume."""
        draws = {sh.name: int(sh.samples_drawn) for sh in self._shards}
        ov_draws = {sh.name: int(sh.ov_samples_drawn) for sh in self._shards}
        non_draws = {sh.name: int(sh.non_samples_drawn) for sh in self._shards}
        for k, v in self._restored_draws.items():
            draws.setdefault(k, int(v))
        for k, v in self._restored_ov_draws.items():
            ov_draws.setdefault(k, int(v))
        for k, v in self._restored_non_draws.items():
            non_draws.setdefault(k, int(v))
        return {
            "retired_names": sorted(self._retired_names),
            "samples_drawn": draws,
            "ov_samples_drawn": ov_draws,
            "non_samples_drawn": non_draws,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore pass consumption and retired shard names from `resume_bundle` JSON."""
        retired = state.get("retired_names", [])
        if isinstance(retired, list):
            for name in retired:
                if isinstance(name, str):
                    self._retired_names.add(name)
        draws = state.get("samples_drawn", {})
        if isinstance(draws, dict):
            for name, cnt in draws.items():
                if isinstance(name, str):
                    self._restored_draws[name] = max(0, int(cnt))
        ov_draws = state.get("ov_samples_drawn", {})
        if isinstance(ov_draws, dict):
            for name, cnt in ov_draws.items():
                if isinstance(name, str):
                    self._restored_ov_draws[name] = max(0, int(cnt))
        non_draws = state.get("non_samples_drawn", {})
        if isinstance(non_draws, dict):
            for name, cnt in non_draws.items():
                if isinstance(name, str):
                    self._restored_non_draws[name] = max(0, int(cnt))
        for sh in self._shards:
            if sh.name in self._retired_names:
                sh.samples_drawn = max(sh.samples_drawn, int(np.ceil(self.max_passes * sh.size)))
                self._restored_draws.pop(sh.name, None)
                self._restored_ov_draws.pop(sh.name, None)
                self._restored_non_draws.pop(sh.name, None)
            else:
                if sh.name in self._restored_draws:
                    sh.samples_drawn = max(sh.samples_drawn, self._restored_draws.pop(sh.name))
                if sh.name in self._restored_ov_draws:
                    sh.ov_samples_drawn = max(
                        sh.ov_samples_drawn, self._restored_ov_draws.pop(sh.name)
                    )
                if sh.name in self._restored_non_draws:
                    sh.non_samples_drawn = max(
                        sh.non_samples_drawn, self._restored_non_draws.pop(sh.name)
                    )
        self._retire_expired()
