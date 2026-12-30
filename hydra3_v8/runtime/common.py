"""common runtime helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hydra3_v8.runtime.b1_sinkhorn import (
    DESC_COL_FROM_DRAW,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
)


def _twin_collapse_mask_and_logits_np(
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
    logits: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(is_dup [B, K], merged_logits [B, K])` merging twin mass via `logaddexp`."""
    lg = np.asarray(logits, dtype=np.float32)
    b_sz, k_max = int(lg.shape[0]), int(lg.shape[1])
    if valid_mask is None:
        lc = np.asarray(legal_counts, dtype=np.int32)
        act_ok = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    else:
        act_ok = np.asarray(valid_mask, dtype=bool)
    kind = np.asarray(desc_bk[:, :, DESC_COL_KIND], dtype=np.int32)
    from_draw = np.asarray(desc_bk[:, :, DESC_COL_FROM_DRAW], dtype=np.int32)
    is_dup = np.zeros((b_sz, k_max), dtype=bool)
    has_ts = act_ok & (
        (kind == KIND_TSUMOGIRI) | ((kind == KIND_RIICHI_DISCARD) & (from_draw == 1))
    )
    ts_rows = np.flatnonzero(np.any(has_ts, axis=-1))
    if ts_rows.size == 0:
        return is_dup, lg
    k_s = kind[ts_rows]
    f_s = np.asarray(desc_bk[ts_rows, :, DESC_COL_PRIMARY_FACE], dtype=np.int32)
    r_s = np.asarray(desc_bk[ts_rows, :, DESC_COL_PRIMARY_RED], dtype=np.int32)
    fd_s = from_draw[ts_rows]
    ok_s = act_ok[ts_rows]
    lg_s = lg[ts_rows]
    opp_disc = ((k_s[:, :, None] == KIND_DISCARD) & (k_s[:, None, :] == KIND_TSUMOGIRI)) | (
        (k_s[:, :, None] == KIND_TSUMOGIRI) & (k_s[:, None, :] == KIND_DISCARD)
    )
    rii_ted = (k_s == KIND_RIICHI_DISCARD) & (fd_s == 0)
    rii_ts = (k_s == KIND_RIICHI_DISCARD) & (fd_s == 1)
    opp_rii = (rii_ted[:, :, None] & rii_ts[:, None, :]) | (
        rii_ts[:, :, None] & rii_ted[:, None, :]
    )
    opp_kind = opp_disc | opp_rii
    same_tile = (
        (f_s[:, :, None] >= 0)
        & (f_s[:, :, None] == f_s[:, None, :])
        & (r_s[:, :, None] == r_s[:, None, :])
    )
    is_twin_ij = ok_s[:, :, None] & ok_s[:, None, :] & opp_kind & same_tile
    idx_k = np.arange(k_max, dtype=np.int32)
    other_beats = (lg_s[:, None, :] > lg_s[:, :, None]) | (
        (lg_s[:, None, :] == lg_s[:, :, None]) & (idx_k[None, None, :] < idx_k[None, :, None])
    )
    lose_by_ij = is_twin_ij & other_beats
    dup_s = np.any(lose_by_ij, axis=-1)
    is_dup[ts_rows] = dup_s
    if not bool(np.any(dup_s)):
        return is_dup, lg

    merged = lg.copy()
    r_loc, lose_i, win_i = np.nonzero(lose_by_ij)
    for rl, li, wi in zip(r_loc.tolist(), lose_i.tolist(), win_i.tolist()):
        row = int(ts_rows[rl])
        merged[row, wi] = np.float32(np.logaddexp(float(merged[row, wi]), float(lg[row, li])))
    return is_dup, merged


def _same_infer_pytree_sig(a: Any, b: Any) -> bool:
    """Return True iff two infer-param pytrees share identical treedef, leaf shapes, and dtypes."""
    import jax

    la, ta = jax.tree_util.tree_flatten(a)
    lb, tb = jax.tree_util.tree_flatten(b)
    if ta != tb or len(la) != len(lb):
        return False
    return all(
        getattr(x, "shape", None) == getattr(y, "shape", None)
        and getattr(x, "dtype", None) == getattr(y, "dtype", None)
        for x, y in zip(la, lb)
    )


@dataclass(frozen=True)
class _DecoupledInfoNCEIndexedFn:
    """Two-stage TPU InfoNCE wrapper: tiny 1-op gather JIT + 6-bucket Transformer JIT."""

    gather_jit: Callable[[Any, Any], Any]
    score_jit: Callable[..., Any]
    use_physics: bool

    def __call__(self, p: Any, e_full: Any, h_idx: Any, w: Any, ph: Any | None = None) -> Any:
        e_sub = self.gather_jit(e_full, h_idx)
        if self.use_physics:
            return self.score_jit(p, e_sub, w, ph)
        return self.score_jit(p, e_sub, w)


def parse_dep_phys_gamma(raw: Any) -> tuple[float, ...]:
    """Parse `--dep-gamma` CSV string or float sequence into `tuple[float, ...]`."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        toks = [t.strip() for t in raw.split(",") if t.strip()]
        if not toks:
            return ()
        try:
            return tuple(float(t) for t in toks)
        except ValueError as exc:
            raise ValueError(f"--dep-gamma contains non-numeric entry in {raw!r}") from exc
    if isinstance(raw, (tuple, list, np.ndarray)):
        return tuple(float(x) for x in raw)
    raise ValueError(
        f"--dep-gamma must be a CSV string or float sequence, got {type(raw).__name__}"
    )


def prefetch_d2h(arr: Any) -> None:
    """Kick off non-blocking D2H DMA immediately after TPU kernel enqueue."""
    fn = getattr(arr, "copy_to_host_async", None)
    if fn is not None:
        fn()


@dataclass(frozen=True)
class LoadedTpuSearchModels:
    """Loaded TPU Hero, 1-to-3 checkpoint rollout portfolio, and optional InfoNCE bundle."""

    dev: Any
    sharding: Any
    is_cpu: bool
    hero_cfg: Any
    hero_meta: dict[str, str]
    hero_raw: Any
    hero_fwd_p: Any
    hero_ops: dict[str, Any]
    portfolio_cfgs: tuple[Any, ...]
    portfolio_infs: tuple[Any, ...]
    jits_by_cfg: dict[Any, dict[int, Callable[..., Any]]]
    pub_splits: dict[int, tuple[int, int]]
    rollout_buckets: tuple[int, ...]
    wave_cap: int
    root_jit: Callable[..., Any]
    infonce_jit: Callable[..., Any] | None
    infonce_params: Any
    infonce_use_physics: bool
    infonce_meta: dict[str, str] | None
    b2_is_nwm: bool = False
    sb_actor_jit: Callable[..., Any] | None = None
    infonce_indexed_jit: Callable[..., Any] | None = None
    portfolio_bound_jits: tuple[dict[int, Callable[[Any], Any]], ...] = ()
    fused_portfolio_jits: Mapping[int, Callable[..., Any]] = field(default_factory=dict)
    packed_tok_pub: bool = False
