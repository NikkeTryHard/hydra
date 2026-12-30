"""Host-RAM horizon-independent stratified Bernoulli TerminalVerifiedRing."""

from __future__ import annotations

import contextlib
import weakref
from typing import Any, Self

import jax
import numpy as np

from ..config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    default_max_events_for_wire,
    wire_has_cand_feat,
    wire_has_tok_ext,
)
from .critic_ring import _prefault_zero
from .host_put import (
    _LIVE_TV_RING_REFS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    _TvHostRingBridge,
)
from .tv_ring_capture import _TvRingCaptureMixin
from .tv_ring_commit import _TvRingCommitMixin
from .tv_ring_gather import _TvRingGatherMixin
from .tv_ring_state import _TvRingStateMixin


class TerminalVerifiedRing(
    _TvRingCaptureMixin,
    _TvRingCommitMixin,
    _TvRingGatherMixin,
    _TvRingStateMixin,
):
    """Host-RAM Horizon-Independent Stratified Bernoulli G1-TV Ring (0 length bias, 0 cap overflow!).

    Replaces fixed-slot per-hanchan Alg-R/ES reservoirs (which suffered +22.7σ/+60.8σ length bias
    and S_buf=4 cap bias) with a dynamically growable flat pending pool and per-lane lists:
    - Held-out `(gl & 7) == 0` lanes sample with constant horizon-independent `p_calib` (`VIF=1.00x`)
      into dedicated `calib_ring` (`u_*`), NEVER entering `train_ring` (`v_*`).
    - Training `(gl & 7) != 0` lanes sample with unweighted horizon-independent stratified Bernoulli
      `p_t = min(1.0, c_tv * w_t)` into dedicated `train_ring` (`v_*`), NEVER entering `u_*`.
    """

    def __init__(
        self,
        num_cohorts: int,
        batch_per_cohort: int,
        u4: np.ndarray,
        *,
        slots_per_lane: int = 4,
        capacity: int = 16384,
        unif_eval_cap: int = 2048,
        seed: int = 777,
        p_calib: float = 0.0075,
        c_tv: float = 0.0012,
        crn_group: int = 1,
        wire_version: int = 6,
        multi_utility: bool = False,
        uniform_train: bool = False,
        use_cpp_bridge: bool = True,
        packed_tok_pub: bool = False,
    ) -> None:
        self.C = int(num_cohorts)
        self.Bc = int(batch_per_cohort)
        self.L = self.C * self.Bc
        self.S = max(1, int(slots_per_lane))
        self.cap = max(256, int(capacity))
        self.unif_cap = max(256, int(unif_eval_cap))
        self.u4 = np.ascontiguousarray(u4, dtype=np.float32).reshape(4)
        self.rng = np.random.default_rng(seed)
        self.p_calib = float(min(max(p_calib, 0.0), 1.0))
        self.c_tv = float(max(c_tv, 0.0))
        self.crn_group = int(crn_group)
        self.wire_version = int(wire_version)
        self.packed_tok_pub: bool = bool(packed_tok_pub)
        self.has_tok_ext = wire_has_tok_ext(self.wire_version)
        self.has_cand_feat = wire_has_cand_feat(self.wire_version)
        self.has_v73_wire = self.has_cand_feat
        self.has_multi_utility = bool(multi_utility)
        self.uniform_train = bool(uniform_train)
        self.max_events = default_max_events_for_wire(self.wire_version)

        # Dynamic growable flat pending slab pool (zero per-lane cap truncation, zero overflow!)
        init_pool = max(8 * self.L, 512)
        self._pool_cap = init_pool
        if self.packed_tok_pub:
            self._pool_tok_pub = np.empty((0, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
            self._pool_tok_tile: np.ndarray | None = np.zeros(
                (init_pool, TOK_TILE_U32_COLS), dtype=np.uint32
            )
            self._pool_tok_meta: np.ndarray | None = np.zeros(
                (init_pool, TOK_META_ROWS, PUBLIC_WIRE_WIDTH), dtype=np.uint16
            )
        else:
            self._pool_tok_pub = np.zeros((init_pool, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
            self._pool_tok_tile = None
            self._pool_tok_meta = None
        self._pool_priv_ex = np.zeros((init_pool, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self._pool_events = np.zeros((init_pool, self.max_events), dtype=np.uint32)
        self._pool_ev_lens = np.zeros((init_pool,), dtype=np.int32)
        self._pool_ch_desc = np.zeros((init_pool, 16), dtype=np.int8)
        self._pool_seat = np.zeros((init_pool,), dtype=np.int8)
        self._pool_tok_ext: np.ndarray | None = (
            np.zeros((init_pool, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16)
            if self.has_tok_ext
            else None
        )
        self._pool_ch_cf: np.ndarray | None = (
            np.zeros((init_pool, CAND_FEAT_COLS_V73), dtype=np.uint16)
            if self.has_cand_feat
            else None
        )
        self._pool_u4_act: np.ndarray | None = (
            np.array(
                np.broadcast_to(self.u4[None, :], (init_pool, 4)),
                dtype=np.float32,
                order="C",
                copy=True,
            )
            if self.has_multi_utility
            else None
        )
        self._free_stack: np.ndarray = np.arange(init_pool - 1, -1, -1, dtype=np.int32)
        self._free_top: int = init_pool
        self._pend_by_lane: list[list[int]] = [[] for _ in range(self.L)]
        self.pend_overflow_count: int = 0

        # Verified training ring (`train_ring`, v_* ONLY; strictly non-heldout lanes!)
        if self.packed_tok_pub:
            self.v_tok_pub = np.empty((0, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
            self.v_tok_tile: np.ndarray | None = np.zeros(
                (self.cap, TOK_TILE_U32_COLS), dtype=np.uint32
            )
            self.v_tok_meta: np.ndarray | None = np.zeros(
                (self.cap, TOK_META_ROWS, PUBLIC_WIRE_WIDTH), dtype=np.uint16
            )
        else:
            self.v_tok_pub = np.zeros((self.cap, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
            self.v_tok_tile = None
            self.v_tok_meta = None
        self.v_priv_ex = np.zeros((self.cap, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self.v_events = np.zeros((self.cap, self.max_events), dtype=np.uint32)
        self.v_ev_lens = np.zeros((self.cap,), dtype=np.int32)
        self.v_ch_desc = np.zeros((self.cap, 16), dtype=np.int8)
        self.v_ret = np.zeros((self.cap,), dtype=np.float32)
        self.v_rk4 = np.zeros((self.cap, 4, 4), dtype=np.float32)
        self.v_tok_ext: np.ndarray | None = (
            np.zeros((self.cap, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16)
            if self.has_tok_ext
            else None
        )
        self.v_ch_cf: np.ndarray | None = (
            np.zeros((self.cap, CAND_FEAT_COLS_V73), dtype=np.uint16)
            if self.has_cand_feat
            else None
        )
        self.v_u4_act: np.ndarray | None = (
            np.array(
                np.broadcast_to(self.u4[None, :], (self.cap, 4)),
                dtype=np.float32,
                order="C",
                copy=True,
            )
            if self.has_multi_utility
            else None
        )
        self.v_fill = 0
        self.v_ptr = 0
        self.v_committed_total = 0
        self.u_committed_total = 0
        self.verified_total = 0

        # Dedicated strictly held-out uniform calibration ring (`calib_ring`, u_* ONLY; 0.00% leakage!)
        if self.packed_tok_pub:
            self.u_tok_pub = np.empty((0, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
            self.u_tok_tile: np.ndarray | None = np.zeros(
                (self.unif_cap, TOK_TILE_U32_COLS), dtype=np.uint32
            )
            self.u_tok_meta: np.ndarray | None = np.zeros(
                (self.unif_cap, TOK_META_ROWS, PUBLIC_WIRE_WIDTH), dtype=np.uint16
            )
        else:
            self.u_tok_pub = np.zeros((self.unif_cap, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
            self.u_tok_tile = None
            self.u_tok_meta = None
        self.u_priv_ex = np.zeros((self.unif_cap, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self.u_events = np.zeros((self.unif_cap, self.max_events), dtype=np.uint32)
        self.u_ev_lens = np.zeros((self.unif_cap,), dtype=np.int32)
        self.u_ch_desc = np.zeros((self.unif_cap, 16), dtype=np.int8)
        self.u_ret = np.zeros((self.unif_cap,), dtype=np.float32)
        self.u_rk4 = np.zeros((self.unif_cap, 4, 4), dtype=np.float32)
        self.u_tok_ext: np.ndarray | None = (
            np.zeros((self.unif_cap, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16)
            if self.has_tok_ext
            else None
        )
        self.u_ch_cf: np.ndarray | None = (
            np.zeros((self.unif_cap, CAND_FEAT_COLS_V73), dtype=np.uint16)
            if self.has_cand_feat
            else None
        )
        self.u_u4_act: np.ndarray | None = (
            np.array(
                np.broadcast_to(self.u4[None, :], (self.unif_cap, 4)),
                dtype=np.float32,
                order="C",
                copy=True,
            )
            if self.has_multi_utility
            else None
        )
        self.u_fill = 0
        self.u_ptr = 0
        self._rel4 = np.arange(4, dtype=np.int32)
        self._eye4 = np.eye(4, dtype=np.float32)

        prefault_arrs: list[np.ndarray] = [
            self._pool_priv_ex,
            self._pool_events,
            self._pool_ev_lens,
            self._pool_ch_desc,
            self._pool_seat,
            self.v_priv_ex,
            self.v_events,
            self.v_ev_lens,
            self.v_ch_desc,
            self.v_ret,
            self.v_rk4,
            self.u_priv_ex,
            self.u_events,
            self.u_ev_lens,
            self.u_ch_desc,
            self.u_ret,
            self.u_rk4,
        ]
        if self.packed_tok_pub:
            assert (
                self._pool_tok_tile is not None
                and self._pool_tok_meta is not None
                and self.v_tok_tile is not None
                and self.v_tok_meta is not None
                and self.u_tok_tile is not None
                and self.u_tok_meta is not None
            )
            prefault_arrs.extend(
                [
                    self._pool_tok_tile,
                    self._pool_tok_meta,
                    self.v_tok_tile,
                    self.v_tok_meta,
                    self.u_tok_tile,
                    self.u_tok_meta,
                ]
            )
        else:
            prefault_arrs.extend([self._pool_tok_pub, self.v_tok_pub, self.u_tok_pub])
        if self.has_tok_ext:
            assert (
                self._pool_tok_ext is not None
                and self.v_tok_ext is not None
                and self.u_tok_ext is not None
            )
            prefault_arrs.extend([self._pool_tok_ext, self.v_tok_ext, self.u_tok_ext])
        if self.has_cand_feat:
            assert (
                self._pool_ch_cf is not None
                and self.v_ch_cf is not None
                and self.u_ch_cf is not None
            )
            prefault_arrs.extend([self._pool_ch_cf, self.v_ch_cf, self.u_ch_cf])
        for arr in prefault_arrs:
            _prefault_zero(arr)

        self._dev_cache: tuple[jax.Array, ...] | None = None
        self._dev_cache_ver: int = -1
        self._dev_cache_device: jax.Device | None = None
        self._block_size: int = 64 if (self.cap >= 64 and (self.cap % 64) == 0) else 0
        self._n_v_blocks: int = (self.cap // 64) if self._block_size == 64 else 0
        self._slot_rng: np.random.Generator = np.random.default_rng(int(seed) ^ 0x517CC1B7)
        self._v_blk_order: np.ndarray = np.arange(self._n_v_blocks, dtype=np.int32)
        self._v_blk_cursor: int = 0
        self._v_blk_off: int = 0
        self._v_blk_is_shuffled: bool = False
        self._v_dirty_blocks: set[int] = set()
        self._v_dirty_start: int = 0
        self._v_dirty_count: int = 0
        self._sync_chunk: int = 64 if self._block_size == 64 else min(512, self.cap)
        self._sync_full_count: int = 0
        self._sync_delta_chunks: int = 0
        self._sync_delta_calls: int = 0
        self._sync_stage_bufs: tuple[np.ndarray, ...] | None = None
        self._sync_stage_starts: np.ndarray | None = None
        self._sync_stage_max_bucket: int = 0
        self._heldout_masks: list[np.ndarray] = [
            self._build_heldout_mask_cohort(c) for c in range(self.C)
        ]
        # Reusable L1-resident scratch buffers for zero-allocation O(Bc) select_capture_indices
        self._tmp_active = np.empty((self.Bc,), dtype=np.bool_)
        self._tmp_p = np.empty((self.Bc,), dtype=np.float32)
        self._tmp_u = np.empty((self.Bc,), dtype=np.float32)
        self._tmp_take = np.empty((self.Bc,), dtype=np.bool_)
        self._tmp_slots = np.empty((self.Bc,), dtype=np.int32)
        self._empty_i32 = np.empty((0,), dtype=np.int32)
        self._tv_p_max = np.float32(
            max(
                min(1.0, self.c_tv if self.uniform_train else 8.0 * self.c_tv),
                self.p_calib,
            )
        )
        # Preallocated tiny `[Bc]` outputs for direct C++ TvHostRingBridge capture
        self._cpp_tv_gid: np.ndarray = np.empty((self.Bc,), dtype=np.int32)
        self._cpp_tv_slots: np.ndarray = np.empty((self.Bc,), dtype=np.int32)
        self._cpp_tv_weight: np.ndarray = np.ones((self.Bc,), dtype=np.float32)
        # Preallocated C-contiguous scratch buffers for zero-alloc commit_terminals
        self._commit_buf_cap: int = max(64, self.Bc)
        self._commit_tr_slots: np.ndarray = np.empty((self._commit_buf_cap,), dtype=np.int32)
        self._commit_tr_dst: np.ndarray = np.empty((self._commit_buf_cap,), dtype=np.int32)
        self._commit_tr_rk4: np.ndarray = np.empty((self._commit_buf_cap, 4), dtype=np.int8)
        self._commit_ho_slots: np.ndarray = np.empty((self._commit_buf_cap,), dtype=np.int32)
        self._commit_ho_rk4: np.ndarray = np.empty((self._commit_buf_cap, 4), dtype=np.int8)
        # Lazily allocated `[Bc, ...]` C-contiguous scratch for legacy fallback `select_tv_uniform_into`
        self._cpp_tv_tok: np.ndarray | None = None
        self._cpp_tv_tok_tile: np.ndarray | None = None
        self._cpp_tv_tok_meta: np.ndarray | None = None
        self._cpp_tv_priv: np.ndarray | None = None
        self._cpp_tv_ev: np.ndarray | None = None
        self._cpp_tv_el: np.ndarray | None = None
        self._cpp_tv_desc: np.ndarray | None = None
        self._cpp_tv_seat: np.ndarray | None = None
        self._cpp_tv_tok_ext: np.ndarray | None = None
        self._cpp_tv_ch_cf: np.ndarray | None = None
        self._bound_bridge: Any = None
        self._bridge_pool_bound: bool = False
        self._bridge_rings_bound: bool = False
        self._self_wref: weakref.ReferenceType[TerminalVerifiedRing] | None = None
        self._cpp_bridge: Any = (
            _TvHostRingBridge(self.u4)
            if (
                use_cpp_bridge
                and _TvHostRingBridge is not None
                and ((not self.packed_tok_pub) or hasattr(_TvHostRingBridge, "is_packed_tok_pub"))
            )
            else None
        )
        if self._cpp_bridge is not None:
            self._bind_cpp_bridge_pool()
            self._bind_cpp_bridge_rings()
            wref = weakref.ref(self, _LIVE_TV_RING_REFS.discard)
            self._self_wref = wref
            _LIVE_TV_RING_REFS.add(wref)

    def unbind(self) -> None:
        """Release C++ TvHostRingBridge array references cleanly (prevents nanobind leak warnings)."""
        bridge = self._cpp_bridge
        if bridge is not None:
            unbind_fn = getattr(bridge, "unbind", None)
            if unbind_fn is not None:
                unbind_fn()
            self._cpp_bridge = None
        self._bound_bridge = None
        self._bridge_pool_bound = False
        self._bridge_rings_bound = False
        wref = self._self_wref
        if wref is not None:
            _LIVE_TV_RING_REFS.discard(wref)
            self._self_wref = None

    def close(self) -> None:
        """Release C++ TvHostRingBridge bindings; idempotent."""
        self.unbind()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(BaseException):
            self.unbind()

    def _bind_cpp_bridge_rings(self) -> None:
        if self._cpp_bridge is None:
            return
        if self.packed_tok_pub:
            assert (
                self.v_tok_tile is not None
                and self.v_tok_meta is not None
                and self.u_tok_tile is not None
                and self.u_tok_meta is not None
            )
            ring_check_arrs: tuple[np.ndarray | None, ...] = (
                self.v_tok_tile,
                self.v_tok_meta,
                self.v_priv_ex,
                self.v_events,
                self.v_ev_lens,
                self.v_ch_desc,
                self.v_ret,
                self.v_rk4,
                self.v_u4_act,
                self.v_tok_ext,
                self.v_ch_cf,
                self.u_tok_tile,
                self.u_tok_meta,
                self.u_priv_ex,
                self.u_events,
                self.u_ev_lens,
                self.u_ch_desc,
                self.u_ret,
                self.u_rk4,
                self.u_u4_act,
                self.u_tok_ext,
                self.u_ch_cf,
            )
        else:
            ring_check_arrs = (
                self.v_tok_pub,
                self.v_priv_ex,
                self.v_events,
                self.v_ev_lens,
                self.v_ch_desc,
                self.v_ret,
                self.v_rk4,
                self.v_u4_act,
                self.v_tok_ext,
                self.v_ch_cf,
                self.u_tok_pub,
                self.u_priv_ex,
                self.u_events,
                self.u_ev_lens,
                self.u_ch_desc,
                self.u_ret,
                self.u_rk4,
                self.u_u4_act,
                self.u_tok_ext,
                self.u_ch_cf,
            )
        for arr in ring_check_arrs:
            if arr is not None:
                assert arr.flags.c_contiguous and arr.flags.writeable, (
                    "TvHostRingBridge verified ring array must be writable C-contiguous"
                )
        if self.packed_tok_pub:
            self._cpp_bridge.bind_verified_rings(
                None,
                self.v_priv_ex,
                self.v_events,
                self.v_ev_lens,
                self.v_ch_desc,
                None,
                self.u_priv_ex,
                self.u_events,
                self.u_ev_lens,
                self.u_ch_desc,
                v_ret=self.v_ret,
                v_rk4=self.v_rk4,
                v_u4=self.v_u4_act,
                v_tok_ext=self.v_tok_ext,
                v_ch_cand_feat=self.v_ch_cf,
                u_ret=self.u_ret,
                u_rk4=self.u_rk4,
                u_u4=self.u_u4_act,
                u_tok_ext=self.u_tok_ext,
                u_ch_cand_feat=self.u_ch_cf,
                default_u4=np.ascontiguousarray(self.u4, dtype=np.float32).reshape(4),
                v_tok_tile=self.v_tok_tile,
                v_tok_meta=self.v_tok_meta,
                u_tok_tile=self.u_tok_tile,
                u_tok_meta=self.u_tok_meta,
            )
        else:
            self._cpp_bridge.bind_verified_rings(
                self.v_tok_pub,
                self.v_priv_ex,
                self.v_events,
                self.v_ev_lens,
                self.v_ch_desc,
                self.u_tok_pub,
                self.u_priv_ex,
                self.u_events,
                self.u_ev_lens,
                self.u_ch_desc,
                v_ret=self.v_ret,
                v_rk4=self.v_rk4,
                v_u4=self.v_u4_act,
                v_tok_ext=self.v_tok_ext,
                v_ch_cand_feat=self.v_ch_cf,
                u_ret=self.u_ret,
                u_rk4=self.u_rk4,
                u_u4=self.u_u4_act,
                u_tok_ext=self.u_tok_ext,
                u_ch_cand_feat=self.u_ch_cf,
                default_u4=np.ascontiguousarray(self.u4, dtype=np.float32).reshape(4),
            )
        self._bound_bridge = self._cpp_bridge
        self._bridge_rings_bound = True

    @property
    def p_valid(self) -> np.ndarray:
        """Compatibility view `[L]` bool indicating whether each lane has any pending snapshots."""
        return np.array([bool(lst) for lst in self._pend_by_lane], dtype=np.bool_)

    def pending_count(self, global_lane: int | None = None) -> int:
        if global_lane is not None:
            return len(self._pend_by_lane[int(global_lane)])
        return sum(len(lst) for lst in self._pend_by_lane)
