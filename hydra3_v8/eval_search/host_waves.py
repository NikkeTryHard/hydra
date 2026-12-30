"""Host wave staging, flat-view slicing, and async H2D pipeline helpers."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from typing import Any, NamedTuple

import numpy as np


class _FlatPubSplitSpec(NamedTuple):
    b_loc: int
    mt: int
    mext_s: int
    n_ext_u32: int
    mcf_s: int
    n_cf_u32: int
    me: int
    max_ev: int
    md: int
    meta: int
    s_tail: int
    total_words: int
    vpub_bf16_end: int


class _FlatBootSplitSpec(NamedTuple):
    b_loc: int
    tp: int
    pe: int
    bext_s: int
    n_ext_u32: int
    ev: int
    max_ev: int
    meta: int
    s_tail: int
    total_words: int


def _slice_flat_pub_actor_views(
    flat_u32: np.ndarray, spec: _FlatPubSplitSpec, bf16_dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Slice 2 contiguous 1D views `(bf16_1d, tail_u32_1d)` (0 PJRT tile-pad, 0 bf16 bitcast)."""
    return (
        flat_u32[: spec.s_tail].view(bf16_dtype),
        flat_u32[spec.s_tail : spec.total_words],
    )


def _slice_flat_pub_vpub_views(
    flat_u32: np.ndarray, spec: _FlatPubSplitSpec, bf16_dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice strictly 1D V_pub views `(bf16_1d, ev_u32_1d, el_i32_1d)` (skips cand_feat & desc_bk)."""
    b = spec.b_loc
    return (
        flat_u32[: spec.vpub_bf16_end].view(bf16_dtype),
        flat_u32[spec.me : spec.me + b * spec.max_ev],
        flat_u32[spec.meta : spec.meta + b].view(np.int32),
    )


def _slice_flat_boot_views(
    flat_u32: np.ndarray, spec: _FlatBootSplitSpec, bf16_dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Slice 2 contiguous 1D views `(bf16_1d, tail_u32_1d)` from boot `flat_u32` (0 tile-pad)."""
    return (
        flat_u32[: spec.s_tail].view(bf16_dtype),
        flat_u32[spec.s_tail : spec.total_words],
    )


class _StagedRaggedWaveHost(NamedTuple):
    """Pre-packed pure-host ragged Stage-2 wave payload (zero `BeliefSearchPool` / `WorkPool` calls)."""

    pair_g_global: np.ndarray
    pair_cand_slots: np.ndarray
    pair_max_ply: np.ndarray
    bucket: int
    style_id: int
    pair_root_idx: np.ndarray
    sb_list: list[bytes]
    w_sub: np.ndarray
    wv_sub: np.ndarray
    pair_cand_actions: np.ndarray
    min_mp: int
    depth_eff: int
    has_mixed_depth: bool
    wave_seed: int
    dama_lane: np.ndarray
    has_dama: bool


class _StagedRectWaveHost(NamedTuple):
    """Pre-packed pure-host rectangular Stage-2 wave payload (zero `BeliefSearchPool` calls)."""

    sub_idx: np.ndarray
    bucket: int
    m_loc: int
    style_id: int
    sb_list: list[bytes]
    w_sub: np.ndarray
    wv_sub: np.ndarray
    cands: np.ndarray
    cand_slots: np.ndarray
    dama_lane: np.ndarray
    has_dama: bool
    wave_seed: int


def _prep_ragged_wave_host(
    pair_g_global: np.ndarray,
    pair_cand_slots: np.ndarray,
    pair_max_ply: np.ndarray,
    bucket: int,
    style_id: int,
    wave_seq: int,
    *,
    last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]],
    slots: np.ndarray,
    dama_slot_mask: np.ndarray,
    k_worlds: int,
    base_s: int,
) -> _StagedRaggedWaveHost:
    """Gather worlds/actions/seeds for one ragged subwave purely on host (safe to overlap with TPU)."""
    uniq_g, inv_root = np.unique(pair_g_global, return_inverse=True)
    g_sub = int(uniq_g.size)
    pair_root_idx = np.ascontiguousarray(inv_root, dtype=np.int32)
    sb_list: list[bytes] = []
    w_sub = np.zeros((g_sub, k_worlds, 4, 37), dtype=np.uint8)
    wv_sub = np.zeros((g_sub, k_worlds), dtype=np.uint8)
    aids_sub = np.zeros((g_sub, 32), dtype=np.int32)
    for li, gi in enumerate(uniq_g.tolist()):
        sb, w_u8, wv_u8, aids = last_worlds[int(slots[gi])]
        sb_list.append(sb)
        if int(w_u8.shape[0]) == 1 and k_worlds > 1:
            w_sub[li] = np.broadcast_to(w_u8, (k_worlds, 4, 37))
            wv_sub[li] = np.broadcast_to(wv_u8, (k_worlds,))
        else:
            w_sub[li] = w_u8[:k_worlds]
            wv_sub[li] = wv_u8[:k_worlds]
        aids_sub[li] = aids
    pair_cand_actions = np.ascontiguousarray(
        aids_sub[pair_root_idx, pair_cand_slots], dtype=np.int32
    )
    min_mp = int(np.min(pair_max_ply))
    depth_eff = int(np.max(pair_max_ply))
    has_mixed_depth = min_mp < depth_eff
    wave_seed = (base_s + int(uniq_g[0]) * 1315423911 + int(wave_seq) * 0x9E3779B97F4A7C15) & (
        (1 << 64) - 1
    )
    dama_pair = dama_slot_mask[pair_g_global, pair_cand_slots]
    dama_lane = np.repeat(dama_pair, k_worlds).astype(np.bool_, copy=False)
    return _StagedRaggedWaveHost(
        pair_g_global=pair_g_global,
        pair_cand_slots=pair_cand_slots,
        pair_max_ply=pair_max_ply,
        bucket=int(bucket),
        style_id=int(style_id),
        pair_root_idx=pair_root_idx,
        sb_list=sb_list,
        w_sub=w_sub,
        wv_sub=wv_sub,
        pair_cand_actions=pair_cand_actions,
        min_mp=min_mp,
        depth_eff=depth_eff,
        has_mixed_depth=has_mixed_depth,
        wave_seed=wave_seed,
        dama_lane=dama_lane,
        has_dama=bool(np.any(dama_pair)),
    )


def _prep_rect_wave_host(
    sub_idx: np.ndarray,
    bucket: int,
    m_loc: int,
    style_id: int,
    *,
    last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]],
    slots: np.ndarray,
    sl_m: np.ndarray,
    dama_slot_mask: np.ndarray,
    k_worlds: int,
    base_s: int,
) -> _StagedRectWaveHost:
    """Gather worlds/actions/seeds for one rectangular subwave purely on host."""
    gs = int(sub_idx.size)
    cands = np.full((gs, m_loc), -1, dtype=np.int32)
    cand_slots = np.zeros((gs, m_loc), dtype=np.int32)
    dama_cand = np.zeros((gs, m_loc), dtype=np.bool_)
    sb_list: list[bytes] = []
    w_sub = np.zeros((gs, k_worlds, 4, 37), dtype=np.uint8)
    wv_sub = np.zeros((gs, k_worlds), dtype=np.uint8)
    for li, gi in enumerate(sub_idx):
        sb, w_u8, wv_u8, aids = last_worlds[int(slots[gi])]
        sb_list.append(sb)
        if int(w_u8.shape[0]) == 1 and k_worlds > 1:
            w_sub[li] = np.broadcast_to(w_u8, (k_worlds, 4, 37))
            wv_sub[li] = np.broadcast_to(wv_u8, (k_worlds,))
        else:
            w_sub[li] = w_u8[:k_worlds]
            wv_sub[li] = wv_u8[:k_worlds]
        picks = np.flatnonzero(sl_m[gi])[:m_loc]
        for si, pk in enumerate(picks):
            pk_i = int(pk)
            cand_slots[li, si] = pk_i
            cands[li, si] = int(aids[pk_i])
            if bool(dama_slot_mask[int(gi), pk_i]):
                dama_cand[li, si] = True
    n_lanes = gs * m_loc * k_worlds
    dama_lane = (
        np.broadcast_to(dama_cand[:, :, None], (gs, m_loc, k_worlds)).reshape(n_lanes).copy()
    )
    wave_seed = (base_s + int(sub_idx[0]) * 1315423911) & ((1 << 64) - 1)
    return _StagedRectWaveHost(
        sub_idx=sub_idx,
        bucket=int(bucket),
        m_loc=int(m_loc),
        style_id=int(style_id),
        sb_list=sb_list,
        w_sub=w_sub,
        wv_sub=wv_sub,
        cands=cands,
        cand_slots=cand_slots,
        dama_lane=dama_lane,
        has_dama=bool(np.any(dama_cand)),
        wave_seed=wave_seed,
    )


class _AsyncStage2H2DPipeline:
    """Double-buffered / pipelined async H2D + TPU dispatch helper (bit-exact FIFO order).

    Overlaps chunk `i+1` host staging & `jax.device_put` behind active TPU evaluation of
    chunk `i` when an executor is supplied and `len(items) > 1`, falling back cleanly to
    zero-overhead inline execution for single chunks or synchronous mode.
    """

    def __init__(self, executor: ThreadPoolExecutor | None) -> None:
        self._exec = executor

    def run_pipelined(
        self,
        items: list[Any],
        make_stage_and_enqueue_fn: Callable[[Any], Callable[[], Any]],
        drain_fn: Callable[[Any, Any], None],
    ) -> None:
        """Execute `items` with 1-step-ahead async H2D/TPU overlap and exception-safe drain."""
        if not items:
            return
        use_async = (self._exec is not None) and (len(items) > 1)
        inflight: tuple[Any, Any] | None = None
        try:
            for item in items:
                runner = make_stage_and_enqueue_fn(item)
                if use_async:
                    assert self._exec is not None
                    cur_handle: Any = self._exec.submit(runner)
                else:
                    cur_handle = runner()
                if inflight is not None:
                    prev_item, prev_handle = inflight
                    inflight = None
                    prev_out = (
                        prev_handle.result() if isinstance(prev_handle, Future) else prev_handle
                    )
                    drain_fn(prev_item, prev_out)
                inflight = (item, cur_handle)
            if inflight is not None:
                prev_item, prev_handle = inflight
                inflight = None
                prev_out = prev_handle.result() if isinstance(prev_handle, Future) else prev_handle
                drain_fn(prev_item, prev_out)
        finally:
            if inflight is not None and isinstance(inflight[1], Future):
                wait_futures((inflight[1],))
