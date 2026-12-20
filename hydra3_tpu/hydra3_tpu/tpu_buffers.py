"""Production TPU Critic Replay (On-HBM) & Delayed Terminal-Verified Critic Ring (Host RAM).

- CriticReplayRing: Stores compact critic-only training microbatches directly in TPU HBM
  (~540 MB/gen -> 4 gens = 2.16 GiB / 8 gens = 4.32 GiB out of 31.25 GiB v6e HBM).
  Performs SplitMix64-seeded Fisher-Yates group shuffling across past generations for
  decorrelated asymmetric critic replay (Miai C / Stage-2 recipe).
- TerminalVerifiedRing (Commit D.1 + E): Maintains S=4 pending snapshots per live lane
  in host Genoa RAM (slot 0 = exact uniform reservoir; slots 1..3 = strategic priority
  reservoir for Riichi/meld/Oorasu states). Stamps exact ground-truth 4-seat terminal
  ranks on `term_done == 1` with zero extra rollouts, providing co-accumulated TV
  batches + unbiased read-only EMA uniform evaluation batches.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental.layout import Format, Layout

from .config import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    VR2_AIVAT_CHANNELS,
    VR2_RIDGE_DIM,
    WIRE_VERSION_V73,
)

_DEFAULT_REPLAY_MAX_HBM_BYTES: int = 12 * 1024**3  # 12 GiB safety guard on 31.25 GiB v6e HBM
_SLAB_UPDATE_JIT_CACHE: dict[Any, Any] = {}
_BF16_NP_DTYPE: np.dtype[Any] = np.dtype(jnp.bfloat16)


def tpu_tok_bf16_format(device: jax.Device | jax.sharding.Sharding) -> Format:
    """Row-major `{3,2,1,0:T(8,128)(2,1)}` Format matching `stem_pack_3g_vmem` on TPU v6e."""
    sh = (
        device
        if isinstance(device, jax.sharding.Sharding)
        else jax.sharding.SingleDeviceSharding(device)
    )
    return Format(Layout(major_to_minor=(0, 1, 2, 3), tiling=((8, 128), (2, 1))), sh)


def crit_slab_out_shardings(
    device: jax.Device | jax.sharding.Sharding,
    *,
    has_v73_ext: bool = False,
) -> CriticReplayGroup:
    """Output layout spec pinning 4D BF16 token slabs to `{3,2,1,0:T(8,128)(2,1)}`."""
    tok_fmt = tpu_tok_bf16_format(device)
    return CriticReplayGroup(
        tok_pub_bf16=tok_fmt,  # type: ignore[arg-type]
        priv_extra_bf16=tok_fmt,  # type: ignore[arg-type]
        events_u32=None,  # type: ignore[arg-type]
        event_lens=None,  # type: ignore[arg-type]
        chosen_desc_i8=None,  # type: ignore[arg-type]
        returns=None,  # type: ignore[arg-type]
        rank4_soft_tgt=None,  # type: ignore[arg-type]
        hlgauss_tgt=None,  # type: ignore[arg-type]
        hlgauss_mask=None,  # type: ignore[arg-type]
        tok_ext_bf16=tok_fmt if has_v73_ext else None,  # type: ignore[arg-type]
        chosen_cand_feat_bf16=None,  # type: ignore[arg-type]
    )


def get_slab_update_slot_jit(device: jax.Device, *, has_v73_ext: bool = False) -> Any:
    """Return layout-preserving donated `_slab_update_slot_jit` cached per (device, has_v73_ext)."""
    key = (device, bool(has_v73_ext))
    fn = _SLAB_UPDATE_JIT_CACHE.get(key)
    if fn is not None:
        return fn
    out_s = crit_slab_out_shardings(device, has_v73_ext=has_v73_ext)

    @jax.jit(donate_argnums=(0,), out_shardings=out_s)
    def _slab_update_slot_jit(
        slab: CriticReplayGroup,
        gen_slab: CriticReplayGroup,
        start_group: jax.Array,
    ) -> CriticReplayGroup:
        """In-place donated HBM slice write of one generation [G, B_micro, ...] into [R*G, B_micro, ...]."""
        return jax.tree.map(
            lambda dst, src: lax.dynamic_update_slice_in_dim(dst, src, start_group, axis=0),
            slab,
            gen_slab,
        )

    _SLAB_UPDATE_JIT_CACHE[key] = _slab_update_slot_jit
    return _slab_update_slot_jit


@jax.jit(donate_argnums=(0,))
def _slab_update_slot_jit(
    slab: CriticReplayGroup,
    gen_slab: CriticReplayGroup,
    start_group: jax.Array,
) -> CriticReplayGroup:
    """In-place donated HBM slice write of one generation [G, B_micro, ...] into [R*G, B_micro, ...]."""
    return jax.tree.map(
        lambda dst, src: lax.dynamic_update_slice_in_dim(dst, src, start_group, axis=0),
        slab,
        gen_slab,
    )


@jax.jit(donate_argnums=(0,))
def _tv_ring_update_chunk_jit(
    ring: tuple[jax.Array, ...],
    chunk_raw: tuple[jax.Array, ...],
    start_idx: jax.Array,
) -> tuple[jax.Array, ...]:
    """In-place donated HBM delta update of one fixed-size chunk into [cap, ...] TV ring."""
    c_items: tuple[jax.Array, ...] = (
        lax.bitcast_convert_type(chunk_raw[0], jnp.bfloat16),
        lax.bitcast_convert_type(chunk_raw[1], jnp.bfloat16),
        chunk_raw[2],
        chunk_raw[3],
        chunk_raw[4],
        chunk_raw[5],
        chunk_raw[6],
    )
    if len(chunk_raw) >= 9:
        c_items = c_items + (
            lax.bitcast_convert_type(chunk_raw[7], jnp.bfloat16),
            lax.bitcast_convert_type(chunk_raw[8], jnp.bfloat16),
        )
    return tuple(
        lax.dynamic_update_slice_in_dim(r, c, start_idx, axis=0) for r, c in zip(ring, c_items)
    )


class CriticReplayGroup(NamedTuple):
    """Compact critic-only microbatch group kept resident in TPU HBM."""

    tok_pub_bf16: jax.Array  # [B_micro, 39, 128] bf16
    priv_extra_bf16: jax.Array  # [B_micro, 39, 16] bf16
    events_u32: jax.Array  # [B_micro, max_events] u32 (72 for v6, 96 for v7)
    event_lens: jax.Array  # [B_micro] i32
    chosen_desc_i8: jax.Array  # [B_micro, 16] i8
    returns: jax.Array  # [B_micro] f32
    rank4_soft_tgt: jax.Array  # [B_micro, 4, 4] f32
    hlgauss_tgt: jax.Array  # [B_micro] f32
    hlgauss_mask: jax.Array  # [B_micro] f32
    tok_ext_bf16: jax.Array | None = None  # [B_micro, 39, 16] bf16 (v7.3 only)
    chosen_cand_feat_bf16: jax.Array | None = None  # [B_micro, 16] bf16 (v7.3 only)


class CriticReplayRing:
    """On-HBM circular buffer of past generations' compact CriticReplayGroup slices."""

    def __init__(self, max_gens: int, groups_per_gen: int) -> None:
        self.max_gens = max(0, int(max_gens))
        self.groups_per_gen = int(groups_per_gen)
        self._gens: list[list[CriticReplayGroup]] = []
        self._write_idx = 0

    @property
    def num_gens(self) -> int:
        return len(self._gens)

    def push_generation(self, groups: list[CriticReplayGroup]) -> None:
        if self.max_gens <= 0:
            return
        if len(self._gens) < self.max_gens:
            self._gens.append(groups)
        else:
            self._gens[self._write_idx] = groups
            self._write_idx = (self._write_idx + 1) % self.max_gens

    def sample_shuffled_groups(self, count: int, seed: int) -> list[CriticReplayGroup]:
        """Return `count` groups sampled without replacement (when possible) via Fisher-Yates."""
        flat = [g for gen_grps in self._gens for g in gen_grps]
        if not flat or count <= 0:
            return []
        rng = np.random.default_rng(seed)
        if count <= len(flat):
            idx = rng.choice(len(flat), size=count, replace=False)
        else:
            idx = rng.choice(len(flat), size=count, replace=True)
        return [flat[int(i)] for i in idx]


class ContiguousCriticReplayRing:
    """Zero-copy contiguous On-HBM circular slab `[max_gens * groups_per_gen, B_micro, ...]`.

    Eliminates per-pass `_stack_slice` HBM copies (~3.5 GB/gen) by maintaining a single
    pre-allocated contiguous HBM slab updated in-place via donated `dynamic_update_slice_in_dim`
    and indexed directly inside `lax.scan` via `dynamic_index_in_dim`.

    Memory footprint for `B_micro=2048, groups_per_gen=32`:
      - 16.59 MiB/group -> 531.0 MiB/gen
      - `max_gens=4`: 2.074 GiB (~8.3% of 25 GiB free v6e HBM)
      - `max_gens=8`: 4.148 GiB (~16.6% of 25 GiB free v6e HBM)
      - `max_gens=0`: empty / 0 bytes allocated (skipped cleanly).
    """

    def __init__(
        self,
        max_gens: int,
        groups_per_gen: int,
        *,
        max_hbm_bytes: int = _DEFAULT_REPLAY_MAX_HBM_BYTES,
    ) -> None:
        self.max_gens = max(0, int(max_gens))
        self.groups_per_gen = int(groups_per_gen)
        self.max_hbm_bytes = int(max_hbm_bytes)
        self._slab: CriticReplayGroup | None = None
        self._device: jax.Device | None = None
        self._slot_starts_d: list[jax.Array] | None = None
        self._num_gens: int = 0
        self._write_idx: int = 0
        self._last_written_slot: int = 0
        self._allocated_bytes: int = 0

    @property
    def num_gens(self) -> int:
        return self._num_gens

    @property
    def total_slots(self) -> int:
        return self.max_gens * self.groups_per_gen

    @property
    def slab(self) -> CriticReplayGroup | None:
        return self._slab

    @property
    def allocated_bytes(self) -> int:
        return self._allocated_bytes

    def push_generation_slab(self, gen_slab: CriticReplayGroup, device: jax.Device) -> int:
        """Write one generation `[groups_per_gen, B_micro, ...]` into HBM slab; returns slot idx."""
        if self.max_gens <= 0:
            return 0
        G = self.groups_per_gen
        assert int(gen_slab.tok_pub_bf16.shape[0]) == G, (
            f"Expected {G} groups in gen_slab, got {gen_slab.tok_pub_bf16.shape[0]}"
        )
        if self._slab is None or self._device != device:
            total = self.max_gens * G
            bytes_per_gen = sum(
                int(x.size) * int(x.dtype.itemsize) for x in jax.tree.leaves(gen_slab)
            )
            est_bytes = bytes_per_gen * self.max_gens
            if est_bytes > self.max_hbm_bytes:
                raise MemoryError(
                    f"ContiguousCriticReplayRing requires {est_bytes / (1024**3):.2f} GiB HBM "
                    f"(max_gens={self.max_gens}, G={G}), exceeding guard "
                    f"{self.max_hbm_bytes / (1024**3):.2f} GiB"
                )
            leaf_specs = jax.tree.map(lambda x: ((total,) + x.shape[1:], x.dtype), gen_slab)
            has_v73_ext = gen_slab.tok_ext_bf16 is not None
            out_s = crit_slab_out_shardings(device, has_v73_ext=has_v73_ext)

            @jax.jit(out_shardings=out_s)
            def _alloc_slab_jit() -> CriticReplayGroup:
                return jax.tree.map(
                    lambda sd: jnp.zeros(sd[0], dtype=sd[1]),
                    leaf_specs,
                    is_leaf=lambda v: (
                        isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], tuple)
                    ),
                )

            self._slab = _alloc_slab_jit()
            self._device = device
            self._slot_starts_d = [
                jax.device_put(np.int32(s * G), device) for s in range(self.max_gens)
            ]
            self._num_gens = 0
            self._write_idx = 0
            self._allocated_bytes = est_bytes

        slot = self._write_idx
        assert self._slot_starts_d is not None
        start_g = self._slot_starts_d[slot]
        upd_fn = get_slab_update_slot_jit(device, has_v73_ext=(gen_slab.tok_ext_bf16 is not None))
        self._slab = upd_fn(self._slab, gen_slab, start_g)
        self._last_written_slot = slot
        self._write_idx = (slot + 1) % self.max_gens
        self._num_gens = min(self._num_gens + 1, self.max_gens)
        return slot

    def sample_indices(self, count: int, seed: int, device: jax.Device) -> jax.Array:
        """Sample `count` group indices via Fisher-Yates across filled slots; returns [count] i32."""
        n_avail = self._num_gens * self.groups_per_gen
        assert n_avail > 0 and count > 0
        rng = np.random.default_rng(seed)
        if count <= n_avail:
            idx = rng.choice(n_avail, size=count, replace=False).astype(np.int32)
        else:
            idx = rng.choice(n_avail, size=count, replace=True).astype(np.int32)
        return jax.device_put(idx, device)


def _prefault_zero(arr: np.ndarray) -> None:
    """Touch one byte per 4 KiB page so Linux anonymous zero-pages fault once at init."""
    if arr.nbytes == 0:
        return
    raw = arr.view(np.uint8).reshape(-1)
    raw[::4096] = 0
    raw[-1] = 0


class TerminalVerifiedRing:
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
    ) -> None:
        self.C = int(num_cohorts)
        self.Bc = int(batch_per_cohort)
        self.L = self.C * self.Bc
        self.S = max(1, int(slots_per_lane))
        self.cap = max(256, int(capacity))
        self.unif_cap = max(256, int(unif_eval_cap))
        self.u4 = np.asarray(u4, dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.p_calib = float(min(max(p_calib, 0.0), 1.0))
        self.c_tv = float(max(c_tv, 0.0))
        self.crn_group = int(crn_group)
        self.wire_version = int(wire_version)
        self.has_v73_wire = self.wire_version >= WIRE_VERSION_V73
        self.max_events = MAX_EVENTS_V73 if self.has_v73_wire else MAX_EVENTS_V72

        # Dynamic growable flat pending slab pool (zero per-lane cap truncation, zero overflow!)
        init_pool = max(8 * self.L, 512)
        self._pool_cap = init_pool
        self._pool_tok_pub = np.zeros((init_pool, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self._pool_priv_ex = np.zeros((init_pool, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self._pool_events = np.zeros((init_pool, self.max_events), dtype=np.uint32)
        self._pool_ev_lens = np.zeros((init_pool,), dtype=np.int32)
        self._pool_ch_desc = np.zeros((init_pool, 16), dtype=np.int8)
        self._pool_seat = np.zeros((init_pool,), dtype=np.int8)
        self._pool_tok_ext: np.ndarray | None = (
            np.zeros((init_pool, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16)
            if self.has_v73_wire
            else None
        )
        self._pool_ch_cf: np.ndarray | None = (
            np.zeros((init_pool, CAND_FEAT_COLS_V73), dtype=np.uint16)
            if self.has_v73_wire
            else None
        )
        self._free_slots: list[int] = list(range(init_pool - 1, -1, -1))
        self._pend_by_lane: list[list[int]] = [[] for _ in range(self.L)]
        self.pend_overflow_count: int = 0

        # Verified training ring (`train_ring`, v_* ONLY; strictly non-heldout lanes!)
        self.v_tok_pub = np.zeros((self.cap, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self.v_priv_ex = np.zeros((self.cap, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self.v_events = np.zeros((self.cap, self.max_events), dtype=np.uint32)
        self.v_ev_lens = np.zeros((self.cap,), dtype=np.int32)
        self.v_ch_desc = np.zeros((self.cap, 16), dtype=np.int8)
        self.v_ret = np.zeros((self.cap,), dtype=np.float32)
        self.v_rk4 = np.zeros((self.cap, 4, 4), dtype=np.float32)
        self.v_tok_ext: np.ndarray | None = (
            np.zeros((self.cap, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16)
            if self.has_v73_wire
            else None
        )
        self.v_ch_cf: np.ndarray | None = (
            np.zeros((self.cap, CAND_FEAT_COLS_V73), dtype=np.uint16) if self.has_v73_wire else None
        )
        self.v_fill = 0
        self.v_ptr = 0
        self.v_committed_total = 0
        self.u_committed_total = 0
        self.verified_total = 0

        # Dedicated strictly held-out uniform calibration ring (`calib_ring`, u_* ONLY; 0.00% leakage!)
        self.u_tok_pub = np.zeros((self.unif_cap, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self.u_priv_ex = np.zeros((self.unif_cap, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self.u_events = np.zeros((self.unif_cap, self.max_events), dtype=np.uint32)
        self.u_ev_lens = np.zeros((self.unif_cap,), dtype=np.int32)
        self.u_ch_desc = np.zeros((self.unif_cap, 16), dtype=np.int8)
        self.u_ret = np.zeros((self.unif_cap,), dtype=np.float32)
        self.u_rk4 = np.zeros((self.unif_cap, 4, 4), dtype=np.float32)
        self.u_tok_ext: np.ndarray | None = (
            np.zeros((self.unif_cap, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16)
            if self.has_v73_wire
            else None
        )
        self.u_ch_cf: np.ndarray | None = (
            np.zeros((self.unif_cap, CAND_FEAT_COLS_V73), dtype=np.uint16)
            if self.has_v73_wire
            else None
        )
        self.u_fill = 0
        self.u_ptr = 0
        self._rel4 = np.arange(4, dtype=np.int32)
        self._eye4 = np.eye(4, dtype=np.float32)

        prefault_arrs: list[np.ndarray] = [
            self._pool_tok_pub,
            self._pool_priv_ex,
            self._pool_events,
            self._pool_ev_lens,
            self._pool_ch_desc,
            self._pool_seat,
            self.v_tok_pub,
            self.v_priv_ex,
            self.v_events,
            self.v_ev_lens,
            self.v_ch_desc,
            self.v_ret,
            self.v_rk4,
            self.u_tok_pub,
            self.u_priv_ex,
            self.u_events,
            self.u_ev_lens,
            self.u_ch_desc,
            self.u_ret,
            self.u_rk4,
        ]
        if self.has_v73_wire:
            assert (
                self._pool_tok_ext is not None
                and self._pool_ch_cf is not None
                and self.v_tok_ext is not None
                and self.v_ch_cf is not None
                and self.u_tok_ext is not None
                and self.u_ch_cf is not None
            )
            prefault_arrs.extend(
                [
                    self._pool_tok_ext,
                    self._pool_ch_cf,
                    self.v_tok_ext,
                    self.v_ch_cf,
                    self.u_tok_ext,
                    self.u_ch_cf,
                ]
            )
        for arr in prefault_arrs:
            _prefault_zero(arr)

        self._dev_cache: tuple[jax.Array, ...] | None = None
        self._dev_cache_ver: int = -1
        self._dev_cache_device: jax.Device | None = None
        self._v_dirty_start: int = 0
        self._v_dirty_count: int = 0
        self._sync_chunk: int = min(512, self.cap)
        self._sync_full_count: int = 0
        self._sync_delta_chunks: int = 0
        self._heldout_masks: list[np.ndarray] = [
            self._build_heldout_mask_cohort(c) for c in range(self.C)
        ]
        # Reusable L1-resident scratch buffers for zero-allocation O(Bc) select_capture_indices
        self._tmp_active = np.empty((self.Bc,), dtype=np.bool_)
        self._tmp_p = np.empty((self.Bc,), dtype=np.float32)
        self._tmp_u = np.empty((self.Bc,), dtype=np.float32)
        self._tmp_take = np.empty((self.Bc,), dtype=np.bool_)
        self._empty_i32 = np.empty((0,), dtype=np.int32)
        self._tv_p_max = np.float32(max(min(1.0, 8.0 * self.c_tv), self.p_calib))

    @property
    def p_valid(self) -> np.ndarray:
        """Compatibility view `[L]` bool indicating whether each lane has any pending snapshots."""
        return np.array([bool(lst) for lst in self._pend_by_lane], dtype=np.bool_)

    def pending_count(self, global_lane: int | None = None) -> int:
        if global_lane is not None:
            return len(self._pend_by_lane[int(global_lane)])
        return sum(len(lst) for lst in self._pend_by_lane)

    def _grow_pool(self, min_extra: int) -> None:
        old_cap = self._pool_cap
        new_cap = max(old_cap * 2, old_cap + min_extra + 256)
        pad = new_cap - old_cap

        def _extend(a: np.ndarray) -> np.ndarray:
            ext = np.zeros((pad,) + a.shape[1:], dtype=a.dtype)
            return np.concatenate([a, ext], axis=0)

        self._pool_tok_pub = _extend(self._pool_tok_pub)
        self._pool_priv_ex = _extend(self._pool_priv_ex)
        self._pool_events = _extend(self._pool_events)
        self._pool_ev_lens = _extend(self._pool_ev_lens)
        self._pool_ch_desc = _extend(self._pool_ch_desc)
        self._pool_seat = _extend(self._pool_seat)
        if self.has_v73_wire:
            assert self._pool_tok_ext is not None and self._pool_ch_cf is not None
            self._pool_tok_ext = _extend(self._pool_tok_ext)
            self._pool_ch_cf = _extend(self._pool_ch_cf)
        self._free_slots.extend(range(new_cap - 1, old_cap - 1, -1))
        self._pool_cap = new_cap

    def is_heldout_lane(self, global_lane: int) -> bool:
        """Reserve 1/8 independent game lanes (whole quads under crn_group==4) for held-out TV calibration."""
        gl = int(global_lane)
        if self.crn_group == 4:
            if self.L >= 32:
                return ((gl >> 2) & 7) == 0
            if self.L >= 8:
                return (gl >> 2) == 0
            return False
        if self.L >= 8:
            return (gl & 7) == 0
        if self.L >= 2:
            return gl == 0
        return False

    def _build_heldout_mask_cohort(self, cohort: int) -> np.ndarray:
        base = cohort * self.Bc
        lanes = np.arange(base, base + self.Bc, dtype=np.int32)
        if self.crn_group == 4:
            if self.L >= 32:
                return ((lanes >> 2) & 7) == 0
            if self.L >= 8:
                return (lanes >> 2) == 0
            return np.zeros((self.Bc,), dtype=np.bool_)
        if self.L >= 8:
            return (lanes & 7) == 0
        if self.L >= 2:
            return lanes == 0
        return np.zeros((self.Bc,), dtype=np.bool_)

    def _heldout_mask_cohort(self, cohort: int) -> np.ndarray:
        if 0 <= cohort < len(self._heldout_masks):
            return self._heldout_masks[cohort]
        return self._build_heldout_mask_cohort(cohort)

    def select_capture_indices(
        self,
        cohort: int,
        legal_counts: np.ndarray,  # [Bc]
        call_opp: np.ndarray,  # [Bc] u8 (unused when tv_weight is provided)
        riichi_opp: np.ndarray,  # [Bc] u8 (unused when tv_weight is provided)
        hero_mask: np.ndarray | None = None,  # optional [Bc] bool
        *,
        tv_weight: np.ndarray | None = None,  # optional [Bc] f32 precomputed in C++ L1 cache
        win_legal: np.ndarray | None = None,  # optional [Bc] bool/u8
        opp_threat: np.ndarray | None = None,  # optional [Bc] bool/u8 (opp_riichi || opp_open2)
        round_id: np.ndarray | None = None,  # optional [Bc] i32 (0..11)
        scores4: np.ndarray | None = None,  # optional [Bc, 4] i32 (100-pt units)
        actor_seat: np.ndarray | None = None,  # optional [Bc] i32 (0..3)
        cb_or_still4th: np.ndarray
        | None = None,  # optional [Bc] bool (Match[38,114] | Match[38,116])
    ) -> np.ndarray:
        """Fast O(Bc) horizon-independent stratified Bernoulli draw matching CUDA v72_rl_ops.cu:2135-2171."""
        ho_mask = self._heldout_mask_cohort(cohort)
        if tv_weight is not None:
            if float(self._tv_p_max) < 0.15:
                # Sparse Bernoulli fast path (<1 ms / 128 steps on Bc=512!):
                # upper-bound prefilter reduces 512 lanes to ~5 scalar candidates per step!
                u_arr = self._tmp_u
                self.rng.random(self.Bc, dtype=np.float32, out=u_arr)
                np.less(u_arr, self._tv_p_max, out=self._tmp_take)
                cand = np.flatnonzero(self._tmp_take)
                if cand.size == 0:
                    return self._empty_i32
                c_tv = self.c_tv
                p_cal = self.p_calib
                out: list[int] = []
                if hero_mask is None:
                    for idx in cand.tolist():
                        if legal_counts[idx] >= 2:
                            p_i = p_cal if ho_mask[idx] else min(1.0, c_tv * float(tv_weight[idx]))
                            if float(u_arr[idx]) < p_i:
                                out.append(idx)
                else:
                    for idx in cand.tolist():
                        if legal_counts[idx] >= 2 and hero_mask[idx]:
                            p_i = p_cal if ho_mask[idx] else min(1.0, c_tv * float(tv_weight[idx]))
                            if float(u_arr[idx]) < p_i:
                                out.append(idx)
                return np.asarray(out, dtype=np.int32) if out else self._empty_i32
            np.greater_equal(legal_counts, 2, out=self._tmp_active)
            if hero_mask is not None:
                np.bitwise_and(self._tmp_active, hero_mask, out=self._tmp_active)
            if not np.any(self._tmp_active):
                return self._empty_i32
            np.multiply(tv_weight, np.float32(self.c_tv), out=self._tmp_p)
            np.minimum(self._tmp_p, np.float32(1.0), out=self._tmp_p)
            self._tmp_p[ho_mask] = np.float32(self.p_calib)
            self.rng.random(self.Bc, dtype=np.float32, out=self._tmp_u)
            np.less(self._tmp_u, self._tmp_p, out=self._tmp_take)
            np.bitwise_and(self._tmp_active, self._tmp_take, out=self._tmp_take)
            if not np.any(self._tmp_take):
                return self._empty_i32
            return np.flatnonzero(self._tmp_take).astype(np.int32)

        active = legal_counts >= 2
        if hero_mask is not None:
            active = active & np.asarray(hero_mask, dtype=np.bool_)
        if not np.any(active):
            return np.empty((0,), dtype=np.int32)
        riichi_b = np.asarray(riichi_opp, dtype=np.bool_)
        call_b = np.asarray(call_opp, dtype=np.bool_) & (~riichi_b)
        w_t = np.ones((self.Bc,), dtype=np.float32)
        w_t += np.where(riichi_b, np.float32(7.0), np.float32(0.0))
        w_t += np.where(call_b, np.float32(5.0), np.float32(0.0))
        if opp_threat is not None:
            w_t += np.where(
                np.asarray(opp_threat, dtype=np.bool_), np.float32(5.0), np.float32(0.0)
            )
        if round_id is not None:
            rnd = np.asarray(round_id, dtype=np.int32)
            oorasu = rnd >= 6
            w_t += np.where(oorasu, np.float32(5.0), np.float32(0.0))
            if scores4 is not None and actor_seat is not None:
                south_mid = (rnd >= 4) & (~oorasu)
                if np.any(south_mid):
                    sc = np.asarray(scores4, dtype=np.int32)
                    seat = np.asarray(actor_seat, dtype=np.int32) & 3
                    hs = sc[np.arange(self.Bc), seat][:, None]
                    diffs = np.abs(sc - hs)
                    diffs[np.arange(self.Bc), seat] = 100000
                    tight = south_mid & (np.min(diffs, axis=1) <= 40)
                    w_t += np.where(tight, np.float32(3.0), np.float32(0.0))
        w_t = np.minimum(w_t, np.float32(8.0))
        if win_legal is not None:
            wl_b = np.asarray(win_legal, dtype=np.bool_)
            if cb_or_still4th is not None:
                cb_b = np.asarray(cb_or_still4th, dtype=np.bool_)
                w_t = np.where(
                    wl_b,
                    np.where(cb_b, np.maximum(w_t, np.float32(6.0)), np.float32(1.0)),
                    w_t,
                )
            else:
                w_t = np.where(wl_b, np.float32(1.0), w_t)
        p_train = np.minimum(1.0, self.c_tv * w_t)
        p_t = np.where(ho_mask, np.float32(self.p_calib), p_train)
        u_draw = self.rng.random(self.Bc)
        take = active & (u_draw < p_t)
        if not np.any(take):
            return np.empty((0,), dtype=np.int32)
        return np.flatnonzero(take).astype(np.int32)

    def store_captured_rows(
        self,
        cohort: int,
        idx: np.ndarray,  # [n_take] i32
        tok_sub: np.ndarray,  # [n_take, 39, 128] u16
        priv_sub: np.ndarray,  # [n_take, 39, 16] u16
        ev_sub: np.ndarray,  # [n_take, max_events] u32
        el_sub: np.ndarray,  # [n_take] i32
        ch_desc_sub: np.ndarray,  # [n_take, 16] i8
        seat_sub: np.ndarray,  # [n_take] i8/i32
        tok_ext_sub: np.ndarray | None = None,  # [n_take, 39, 16] u16 (v7.3)
        ch_cand_feat_sub: np.ndarray | None = None,  # [n_take, 16] u16 (v7.3)
    ) -> None:
        """Insert pre-sliced rows into flat pending pool (safe to run on dedicated FIFO worker thread)."""
        n_take = int(idx.size)
        if n_take == 0:
            return
        if len(self._free_slots) < n_take:
            self._grow_pool(n_take - len(self._free_slots))

        slots = np.empty((n_take,), dtype=np.int32)
        base = cohort * self.Bc
        for j in range(n_take):
            sl = self._free_slots.pop()
            slots[j] = sl
            self._pend_by_lane[base + int(idx[j])].append(sl)

        self._pool_tok_pub[slots] = tok_sub
        self._pool_priv_ex[slots] = priv_sub
        self._pool_events[slots] = ev_sub
        self._pool_ev_lens[slots] = el_sub
        self._pool_ch_desc[slots] = ch_desc_sub
        self._pool_seat[slots] = seat_sub.astype(np.int8, copy=False)
        if self.has_v73_wire:
            assert self._pool_tok_ext is not None and self._pool_ch_cf is not None
            if tok_ext_sub is not None:
                self._pool_tok_ext[slots] = tok_ext_sub
            else:
                self._pool_tok_ext[slots] = 0
            if ch_cand_feat_sub is not None:
                self._pool_ch_cf[slots] = ch_cand_feat_sub
            else:
                self._pool_ch_cf[slots] = 0

    def capture_step(
        self,
        cohort: int,
        tok_pub_u16: np.ndarray,  # [Bc, 39, 128]
        priv_extra_u16: np.ndarray,  # [Bc, 39, 16]
        events_u32: np.ndarray,  # [Bc, max_events]
        event_lens: np.ndarray,  # [Bc]
        chosen_desc_i8: np.ndarray,  # [Bc, 16]
        actor_seat: np.ndarray,  # [Bc]
        legal_counts: np.ndarray,  # [Bc]
        call_opp: np.ndarray,  # [Bc] u8
        riichi_opp: np.ndarray,  # [Bc] u8
        hero_mask: np.ndarray | None = None,  # optional [Bc] bool
        *,
        tok_ext_u16: np.ndarray | None = None,  # optional [Bc, 39, 16] u16 (v7.3)
        chosen_cand_feat_u16: np.ndarray | None = None,  # optional [Bc, 16] u16 (v7.3)
    ) -> None:
        """Horizon-independent stratified Bernoulli capture into zero-cap flat pending pool."""
        idx = self.select_capture_indices(
            cohort, legal_counts, call_opp, riichi_opp, hero_mask=hero_mask
        )
        if idx.size == 0:
            return
        self.store_captured_rows(
            cohort,
            idx,
            tok_pub_u16[idx],
            priv_extra_u16[idx],
            events_u32[idx],
            event_lens[idx],
            chosen_desc_i8[idx],
            actor_seat[idx],
            tok_ext_u16[idx] if tok_ext_u16 is not None else None,
            chosen_cand_feat_u16[idx] if chosen_cand_feat_u16 is not None else None,
        )

    def _write_ring_batch(
        self,
        pool_slots: np.ndarray,
        ranks_per_entry: np.ndarray,
        dst_tok: np.ndarray,
        dst_priv: np.ndarray,
        dst_ev: np.ndarray,
        dst_evl: np.ndarray,
        dst_desc: np.ndarray,
        dst_ret: np.ndarray,
        dst_rk4: np.ndarray,
        cur_ptr: int,
        cur_fill: int,
        ring_cap: int,
        dst_tok_ext: np.ndarray | None = None,
        dst_ch_cf: np.ndarray | None = None,
    ) -> tuple[int, int, int]:
        n_all = int(pool_slots.size)
        if n_all == 0:
            return cur_ptr, cur_fill, 0
        if n_all > ring_cap:
            eff_slots = pool_slots[n_all - ring_cap :]
            eff_ranks = ranks_per_entry[n_all - ring_cap :]
            wp_eff = (cur_ptr + n_all - ring_cap) % ring_cap
            n_eff = ring_cap
        else:
            eff_slots = pool_slots
            eff_ranks = ranks_per_entry
            wp_eff = cur_ptr
            n_eff = n_all

        seats = (self._pool_seat[eff_slots].astype(np.int32)) & 3
        abs_p = (seats[:, None] + self._rel4[None, :]) & 3
        rel_r = np.take_along_axis(eff_ranks, abs_p, axis=1)
        rel_oh = self._eye4[rel_r]
        ret = self.u4[rel_r[:, 0]]

        if wp_eff + n_eff <= ring_cap:
            sl = slice(wp_eff, wp_eff + n_eff)
            dst_tok[sl] = self._pool_tok_pub[eff_slots]
            dst_priv[sl] = self._pool_priv_ex[eff_slots]
            dst_ev[sl] = self._pool_events[eff_slots]
            dst_evl[sl] = self._pool_ev_lens[eff_slots]
            dst_desc[sl] = self._pool_ch_desc[eff_slots]
            dst_ret[sl] = ret
            dst_rk4[sl] = rel_oh
            if self.has_v73_wire:
                assert (
                    dst_tok_ext is not None
                    and dst_ch_cf is not None
                    and self._pool_tok_ext is not None
                    and self._pool_ch_cf is not None
                )
                dst_tok_ext[sl] = self._pool_tok_ext[eff_slots]
                dst_ch_cf[sl] = self._pool_ch_cf[eff_slots]
        else:
            n1 = ring_cap - wp_eff
            n2 = n_eff - n1
            f1, f2 = eff_slots[:n1], eff_slots[n1:]
            s1, s2 = slice(wp_eff, ring_cap), slice(0, n2)
            dst_tok[s1] = self._pool_tok_pub[f1]
            dst_priv[s1] = self._pool_priv_ex[f1]
            dst_ev[s1] = self._pool_events[f1]
            dst_evl[s1] = self._pool_ev_lens[f1]
            dst_desc[s1] = self._pool_ch_desc[f1]
            dst_ret[s1] = ret[:n1]
            dst_rk4[s1] = rel_oh[:n1]

            dst_tok[s2] = self._pool_tok_pub[f2]
            dst_priv[s2] = self._pool_priv_ex[f2]
            dst_ev[s2] = self._pool_events[f2]
            dst_evl[s2] = self._pool_ev_lens[f2]
            dst_desc[s2] = self._pool_ch_desc[f2]
            dst_ret[s2] = ret[n1:]
            dst_rk4[s2] = rel_oh[n1:]
            if self.has_v73_wire:
                assert (
                    dst_tok_ext is not None
                    and dst_ch_cf is not None
                    and self._pool_tok_ext is not None
                    and self._pool_ch_cf is not None
                )
                dst_tok_ext[s1] = self._pool_tok_ext[f1]
                dst_ch_cf[s1] = self._pool_ch_cf[f1]
                dst_tok_ext[s2] = self._pool_tok_ext[f2]
                dst_ch_cf[s2] = self._pool_ch_cf[f2]

        new_ptr = (cur_ptr + n_all) % ring_cap
        new_fill = min(cur_fill + n_all, ring_cap)
        return new_ptr, new_fill, n_all

    def commit_terminals(self, cohort: int, term_done: np.ndarray, term_rank4: np.ndarray) -> int:
        """Stamp exact terminal 4-seat ranks onto all pending snapshots of finished hanchans."""
        done_local = np.flatnonzero(term_done)
        if done_local.size == 0:
            return 0
        base = cohort * self.Bc
        ranks_done = np.clip(term_rank4[done_local].astype(np.int32, copy=False), 0, 3)

        ho_slots: list[int] = []
        ho_rank_idx: list[int] = []
        tr_slots: list[int] = []
        tr_rank_idx: list[int] = []

        for pos, g_loc in enumerate(done_local):
            gl = base + int(g_loc)
            lane_slots = self._pend_by_lane[gl]
            if not lane_slots:
                continue
            if self.is_heldout_lane(gl):
                ho_slots.extend(lane_slots)
                ho_rank_idx.extend([pos] * len(lane_slots))
            else:
                tr_slots.extend(lane_slots)
                tr_rank_idx.extend([pos] * len(lane_slots))
            self._free_slots.extend(lane_slots)
            lane_slots.clear()

        committed = 0
        if ho_slots:
            hs_arr = np.asarray(ho_slots, dtype=np.int32)
            hr_arr = ranks_done[np.asarray(ho_rank_idx, dtype=np.int32)]
            self.u_ptr, self.u_fill, n_u = self._write_ring_batch(
                hs_arr,
                hr_arr,
                self.u_tok_pub,
                self.u_priv_ex,
                self.u_events,
                self.u_ev_lens,
                self.u_ch_desc,
                self.u_ret,
                self.u_rk4,
                self.u_ptr,
                self.u_fill,
                self.unif_cap,
                self.u_tok_ext,
                self.u_ch_cf,
            )
            self.u_committed_total += n_u
            committed += n_u

        if tr_slots:
            ts_arr = np.asarray(tr_slots, dtype=np.int32)
            tr_arr = ranks_done[np.asarray(tr_rank_idx, dtype=np.int32)]
            wp_before = self.v_ptr
            self.v_ptr, self.v_fill, n_v = self._write_ring_batch(
                ts_arr,
                tr_arr,
                self.v_tok_pub,
                self.v_priv_ex,
                self.v_events,
                self.v_ev_lens,
                self.v_ch_desc,
                self.v_ret,
                self.v_rk4,
                self.v_ptr,
                self.v_fill,
                self.cap,
                self.v_tok_ext,
                self.v_ch_cf,
            )
            if self._v_dirty_count == 0:
                self._v_dirty_start = wp_before
            self._v_dirty_count = min(self._v_dirty_count + n_v, self.cap)
            self.v_committed_total += n_v
            committed += n_v

        self.verified_total += committed
        return committed

    def save_state_npz(self, path: str | Any) -> None:
        """Persist verified `train_ring (v_*)` & `calib_ring (u_*)` atomically with fsync for preemption-proof resume."""
        import os
        from pathlib import Path

        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.npz")
        vf = int(self.v_fill)
        uf = int(self.u_fill)
        try:
            with tmp.open("wb") as fh:
                save_kw: dict[str, np.ndarray] = {
                    "v_tok_pub": self.v_tok_pub[:vf],
                    "v_priv_ex": self.v_priv_ex[:vf],
                    "v_events": self.v_events[:vf],
                    "v_ev_lens": self.v_ev_lens[:vf],
                    "v_ch_desc": self.v_ch_desc[:vf],
                    "v_ret": self.v_ret[:vf],
                    "v_rk4": self.v_rk4[:vf],
                    "u_tok_pub": self.u_tok_pub[:uf],
                    "u_priv_ex": self.u_priv_ex[:uf],
                    "u_events": self.u_events[:uf],
                    "u_ev_lens": self.u_ev_lens[:uf],
                    "u_ch_desc": self.u_ch_desc[:uf],
                    "u_ret": self.u_ret[:uf],
                    "u_rk4": self.u_rk4[:uf],
                    "meta": np.array(
                        [
                            self.v_fill,
                            self.v_ptr,
                            self.v_committed_total,
                            self.u_fill,
                            self.u_ptr,
                            self.u_committed_total,
                            self.verified_total,
                            self.wire_version,
                        ],
                        dtype=np.int64,
                    ),
                }
                if self.has_v73_wire:
                    assert (
                        self.v_tok_ext is not None
                        and self.v_ch_cf is not None
                        and self.u_tok_ext is not None
                        and self.u_ch_cf is not None
                    )
                    save_kw["v_tok_ext"] = self.v_tok_ext[:vf]
                    save_kw["v_ch_cf"] = self.v_ch_cf[:vf]
                    save_kw["u_tok_ext"] = self.u_tok_ext[:uf]
                    save_kw["u_ch_cf"] = self.u_ch_cf[:uf]
                np.savez_compressed(fh, **save_kw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dst)
            try:
                dir_fd = os.open(str(dst.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except BaseException:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise

    def load_state_npz(self, path: str | Any) -> bool:
        """Restore verified `train_ring (v_*)` & `calib_ring (u_*)` after preemption.

        Guards cleanly against wire-width upgrades (e.g. legacy `[39, 96]` / `[39, 8]` ->
        `[39, 112]` / `[39, 16]`): resets rings cleanly and returns False instead of crashing
        or contaminating new-wire critic batches with zero-padded stale features.
        """
        with np.load(str(path), allow_pickle=False) as z:
            meta = z["meta"]
            vf = min(int(meta[0]), self.cap, int(z["v_ret"].shape[0]))
            uf = min(int(meta[3]), self.unif_cap, int(z["u_ret"].shape[0]))
            exp_checks: list[tuple[str, tuple[int, ...], bool]] = [
                ("v_tok_pub", self.v_tok_pub.shape[1:], vf > 0),
                ("v_priv_ex", self.v_priv_ex.shape[1:], vf > 0),
                ("v_events", self.v_events.shape[1:], vf > 0),
                ("v_ch_desc", self.v_ch_desc.shape[1:], vf > 0),
                ("v_rk4", self.v_rk4.shape[1:], vf > 0),
                ("u_tok_pub", self.u_tok_pub.shape[1:], uf > 0),
                ("u_priv_ex", self.u_priv_ex.shape[1:], uf > 0),
                ("u_events", self.u_events.shape[1:], uf > 0),
                ("u_ch_desc", self.u_ch_desc.shape[1:], uf > 0),
                ("u_rk4", self.u_rk4.shape[1:], uf > 0),
            ]
            if self.has_v73_wire:
                assert (
                    self.v_tok_ext is not None
                    and self.v_ch_cf is not None
                    and self.u_tok_ext is not None
                    and self.u_ch_cf is not None
                )
                exp_checks.extend(
                    [
                        ("v_tok_ext", self.v_tok_ext.shape[1:], vf > 0),
                        ("v_ch_cf", self.v_ch_cf.shape[1:], vf > 0),
                        ("u_tok_ext", self.u_tok_ext.shape[1:], uf > 0),
                        ("u_ch_cf", self.u_ch_cf.shape[1:], uf > 0),
                    ]
                )
            for key_name, exp_tail, need_check in exp_checks:
                if not need_check:
                    continue
                if key_name not in z.files:
                    print(
                        f"[TV-RING WARN] Skipping incompatible {path} (missing {key_name!r} "
                        f"for wire_version={self.wire_version}); resetting TV rings cleanly.",
                        flush=True,
                    )
                    self.v_fill = 0
                    self.v_ptr = 0
                    self.u_fill = 0
                    self.u_ptr = 0
                    self._dev_cache = None
                    self._v_dirty_count = 0
                    self._v_dirty_start = 0
                    return False
                got_tail = tuple(int(d) for d in z[key_name].shape[1:])
                if got_tail != exp_tail:
                    print(
                        f"[TV-RING WARN] Skipping incompatible {path} ({key_name} tail "
                        f"{got_tail} != expected {exp_tail}, e.g. 96->112 or v6->v7 wire upgrade); "
                        "resetting TV rings cleanly.",
                        flush=True,
                    )
                    self.v_fill = 0
                    self.v_ptr = 0
                    self.u_fill = 0
                    self.u_ptr = 0
                    self._dev_cache = None
                    self._v_dirty_count = 0
                    self._v_dirty_start = 0
                    return False
            u4_f32 = np.asarray(self.u4, dtype=np.float32).reshape(4)
            repriced_v = 0
            repriced_u = 0
            if vf > 0:
                self.v_tok_pub[:vf] = z["v_tok_pub"][:vf]
                self.v_priv_ex[:vf] = z["v_priv_ex"][:vf]
                self.v_events[:vf] = z["v_events"][:vf]
                self.v_ev_lens[:vf] = z["v_ev_lens"][:vf]
                self.v_ch_desc[:vf] = z["v_ch_desc"][:vf]
                self.v_ret[:vf] = z["v_ret"][:vf]
                self.v_rk4[:vf] = z["v_rk4"][:vf]
                if self.has_v73_wire:
                    assert self.v_tok_ext is not None and self.v_ch_cf is not None
                    self.v_tok_ext[:vf] = z["v_tok_ext"][:vf]
                    self.v_ch_cf[:vf] = z["v_ch_cf"][:vf]
                v_rk0 = self.v_rk4[:vf, 0, :]
                v_valid = np.all(np.isfinite(v_rk0), axis=-1) & (
                    np.abs(v_rk0.sum(axis=-1) - np.float32(1.0)) < np.float32(1e-3)
                )
                if bool(np.any(v_valid)):
                    new_v_ret = np.asarray(v_rk0 @ u4_f32, dtype=np.float32)
                    changed_v = v_valid & (
                        ~np.isclose(self.v_ret[:vf], new_v_ret, rtol=0.0, atol=1e-6)
                    )
                    if bool(np.any(changed_v)):
                        repriced_v = int(np.count_nonzero(changed_v))
                        self.v_ret[:vf] = np.where(v_valid, new_v_ret, self.v_ret[:vf]).astype(
                            np.float32, copy=False
                        )
            if uf > 0:
                self.u_tok_pub[:uf] = z["u_tok_pub"][:uf]
                self.u_priv_ex[:uf] = z["u_priv_ex"][:uf]
                self.u_events[:uf] = z["u_events"][:uf]
                self.u_ev_lens[:uf] = z["u_ev_lens"][:uf]
                self.u_ch_desc[:uf] = z["u_ch_desc"][:uf]
                self.u_ret[:uf] = z["u_ret"][:uf]
                self.u_rk4[:uf] = z["u_rk4"][:uf]
                if self.has_v73_wire:
                    assert self.u_tok_ext is not None and self.u_ch_cf is not None
                    self.u_tok_ext[:uf] = z["u_tok_ext"][:uf]
                    self.u_ch_cf[:uf] = z["u_ch_cf"][:uf]
                u_rk0 = self.u_rk4[:uf, 0, :]
                u_valid = np.all(np.isfinite(u_rk0), axis=-1) & (
                    np.abs(u_rk0.sum(axis=-1) - np.float32(1.0)) < np.float32(1e-3)
                )
                if bool(np.any(u_valid)):
                    new_u_ret = np.asarray(u_rk0 @ u4_f32, dtype=np.float32)
                    changed_u = u_valid & (
                        ~np.isclose(self.u_ret[:uf], new_u_ret, rtol=0.0, atol=1e-6)
                    )
                    if bool(np.any(changed_u)):
                        repriced_u = int(np.count_nonzero(changed_u))
                        self.u_ret[:uf] = np.where(u_valid, new_u_ret, self.u_ret[:uf]).astype(
                            np.float32, copy=False
                        )
            if repriced_v > 0 or repriced_u > 0:
                print(
                    f"[TV-RING] Repriced {repriced_v}/{vf} train and {repriced_u}/{uf} calib "
                    f"returns from rk4[:, 0, :] @ u4={u4_f32.tolist()} on load of {path}.",
                    flush=True,
                )
            self.v_fill = vf
            self.v_ptr = int(meta[1]) % self.cap
            self.v_committed_total = int(meta[2])
            self.u_fill = uf
            self.u_ptr = int(meta[4]) % self.unif_cap
            self.u_committed_total = int(meta[5])
            self.verified_total = int(meta[6])
            self._dev_cache = None
            self._v_dirty_count = vf
            self._v_dirty_start = 0
            return True

    def _put_indices(
        self,
        idx: np.ndarray,
        tok_pub_arr: np.ndarray,
        priv_ex_arr: np.ndarray,
        ev_arr: np.ndarray,
        evl_arr: np.ndarray,
        desc_arr: np.ndarray,
        ret_arr: np.ndarray,
        rk4_arr: np.ndarray,
        device: jax.Device,
        tok_ext_arr: np.ndarray | None = None,
        ch_cf_arr: np.ndarray | None = None,
    ) -> tuple[jax.Array, ...]:
        items: tuple[np.ndarray, ...] = (
            tok_pub_arr[idx],
            priv_ex_arr[idx],
            ev_arr[idx],
            evl_arr[idx],
            desc_arr[idx],
            ret_arr[idx],
            rk4_arr[idx],
        )
        if self.has_v73_wire and tok_ext_arr is not None and ch_cf_arr is not None:
            items = items + (tok_ext_arr[idx], ch_cf_arr[idx])
        d = jax.device_put(items, device)
        tok_priv = jnp.concatenate(
            [
                jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
                jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
            ],
            axis=-1,
        )
        if self.has_v73_wire and len(d) >= 9:
            return (
                tok_priv,
                d[2],
                d[3],
                d[4],
                d[5],
                d[6],
                jax.lax.bitcast_convert_type(d[7], jnp.bfloat16),
                jax.lax.bitcast_convert_type(d[8], jnp.bfloat16),
            )
        return tok_priv, d[2], d[3], d[4], d[5], d[6]

    def _put_indices_split(
        self,
        idx: np.ndarray,
        tok_pub_arr: np.ndarray,
        priv_ex_arr: np.ndarray,
        ev_arr: np.ndarray,
        evl_arr: np.ndarray,
        desc_arr: np.ndarray,
        ret_arr: np.ndarray,
        rk4_arr: np.ndarray,
        device: jax.Device,
        tok_ext_arr: np.ndarray | None = None,
        ch_cf_arr: np.ndarray | None = None,
    ) -> tuple[jax.Array, ...]:
        """Transfer split-stem (tok_pub_bf16, priv_ex_bf16, ...) directly as bf16 (zero bitcast launches!)."""
        items: tuple[np.ndarray, ...] = (
            tok_pub_arr[idx].view(_BF16_NP_DTYPE),
            priv_ex_arr[idx].view(_BF16_NP_DTYPE),
            ev_arr[idx],
            evl_arr[idx],
            desc_arr[idx],
            ret_arr[idx],
            rk4_arr[idx],
        )
        if self.has_v73_wire and tok_ext_arr is not None and ch_cf_arr is not None:
            items = items + (
                tok_ext_arr[idx].view(_BF16_NP_DTYPE),
                ch_cf_arr[idx].view(_BF16_NP_DTYPE),
            )
        d = jax.device_put(items, device)
        return tuple(d)

    def sync_verified_to_device(self, device: jax.Device) -> tuple[jax.Array, ...]:
        """Keep fixed-shape `[cap, ...]` verified training ring (`v_*` ONLY) resident in TPU HBM.

        Uses fixed-chunk (`min(512, cap)`, ~4.3 MB/gen) donated in-place `dynamic_update_slice_in_dim`
        so XLA never recompiles as `v_fill` grows and only newly committed training entries traverse
        PCIe. Held-out calibration ring `u_*` is never mixed into `_dev_cache`.
        """
        is_cpu = device.platform == "cpu"

        def _put_safe(vals: tuple[Any, ...]) -> tuple[jax.Array, ...]:
            if is_cpu:
                return jax.device_put(
                    tuple(np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in vals),
                    device,
                )
            return jax.device_put(vals, device)

        if (
            self._dev_cache is None
            or self._dev_cache_device != device
            or self._v_dirty_count >= self.cap
        ):
            full_vals: tuple[Any, ...] = (
                self.v_tok_pub.view(_BF16_NP_DTYPE),
                self.v_priv_ex.view(_BF16_NP_DTYPE),
                self.v_events,
                self.v_ev_lens,
                self.v_ch_desc,
                self.v_ret,
                self.v_rk4,
            )
            if self.has_v73_wire:
                assert self.v_tok_ext is not None and self.v_ch_cf is not None
                full_vals = full_vals + (
                    self.v_tok_ext.view(_BF16_NP_DTYPE),
                    self.v_ch_cf.view(_BF16_NP_DTYPE),
                )
            d = _put_safe(full_vals)
            self._dev_cache = tuple(d)
            self._dev_cache_ver = self.v_committed_total
            self._dev_cache_device = device
            self._v_dirty_count = 0
            self._v_dirty_start = self.v_ptr
            self._sync_full_count += 1
            return self._dev_cache

        if self._v_dirty_count == 0 and self._dev_cache_ver == self.v_committed_total:
            return self._dev_cache

        # Delta sync ONLY newly committed training entries in fixed `chunk`-sized slices (0 recompiles!)
        chunk = self._sync_chunk
        start = self._v_dirty_start
        cnt = self._v_dirty_count
        spans: list[tuple[int, int]] = []
        if start + cnt <= self.cap:
            spans.append((start, start + cnt))
        else:
            spans.append((start, self.cap))
            rem = (start + cnt) - self.cap
            if rem > 0:
                spans.append((0, rem))

        ring = self._dev_cache
        n_fields = 9 if self.has_v73_wire else 7
        for s_lo, s_hi in spans:
            cur = s_lo
            while cur < s_hi:
                p = min(cur, self.cap - chunk)
                sl = slice(p, p + chunk)
                chunk_vals: tuple[Any, ...] = (
                    self.v_tok_pub[sl],
                    self.v_priv_ex[sl],
                    self.v_events[sl],
                    self.v_ev_lens[sl],
                    self.v_ch_desc[sl],
                    self.v_ret[sl],
                    self.v_rk4[sl],
                )
                if self.has_v73_wire:
                    assert self.v_tok_ext is not None and self.v_ch_cf is not None
                    chunk_vals = chunk_vals + (self.v_tok_ext[sl], self.v_ch_cf[sl])
                c_raw_p = _put_safe(chunk_vals + (np.int32(p),))
                ring = _tv_ring_update_chunk_jit(ring, c_raw_p[:n_fields], c_raw_p[n_fields])
                self._sync_delta_chunks += 1
                cur = p + chunk

        self._dev_cache = ring
        self._dev_cache_ver = self.v_committed_total
        self._v_dirty_count = 0
        self._v_dirty_start = self.v_ptr
        return self._dev_cache

    def sample_train_batch(self, batch_size: int, device: jax.Device):
        idx = self.rng.integers(0, self.v_fill, size=batch_size)
        return self._put_indices(
            idx,
            self.v_tok_pub,
            self.v_priv_ex,
            self.v_events,
            self.v_ev_lens,
            self.v_ch_desc,
            self.v_ret,
            self.v_rk4,
            device,
            self.v_tok_ext,
            self.v_ch_cf,
        )

    def sample_train_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem (tok_pub_bf16, priv_ex_bf16, ...) training batch with zero concat."""
        idx = self.rng.integers(0, self.v_fill, size=batch_size)
        return self._put_indices_split(
            idx,
            self.v_tok_pub,
            self.v_priv_ex,
            self.v_events,
            self.v_ev_lens,
            self.v_ch_desc,
            self.v_ret,
            self.v_rk4,
            device,
            self.v_tok_ext,
            self.v_ch_cf,
        )

    def sample_uniform_eval_batch(self, batch_size: int, device: jax.Device):
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        return self._put_indices(
            idx,
            self.u_tok_pub,
            self.u_priv_ex,
            self.u_events,
            self.u_ev_lens,
            self.u_ch_desc,
            self.u_ret,
            self.u_rk4,
            device,
            self.u_tok_ext,
            self.u_ch_cf,
        )

    def sample_uniform_eval_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem uniform held-out EMA eval batch with zero concat."""
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        return self._put_indices_split(
            idx,
            self.u_tok_pub,
            self.u_priv_ex,
            self.u_events,
            self.u_ev_lens,
            self.u_ch_desc,
            self.u_ret,
            self.u_rk4,
            device,
            self.u_tok_ext,
            self.u_ch_cf,
        )


def solve_vr2_ridge_corr(
    xtx: np.ndarray,
    xty: np.ndarray,
    count: float,
    *,
    max_abs_w: float = 4.0,
    corr_ridge: float = 0.002,
) -> tuple[np.ndarray, float, int]:
    """Scale-invariant FP64 Correlation-Cholesky Ridge solver matching CUDA v72_solve_vr2_ridge_corr.

    Normalizes active columns (`A_ff > 1e-12`) by `d_f = sqrt(A_ff)` so correlation matrix
    `R_ij = A_ij / (d_i * d_j)` has unit diagonal before applying `corr_ridge * I`. Solves
    `(R + corr_ridge * I) y = b / d` via lower-triangular Cholesky with 3-attempt diagonal
    fallback (`0 / 1e-2 / 1e-1`) and unscales `w_f = clamp(y_f / d_f, -max_abs_w, +max_abs_w)`.
    """
    a_mat = np.asarray(xtx, dtype=np.float64)
    b_vec = np.asarray(xty, dtype=np.float64).reshape(-1)
    dim = int(a_mat.shape[0])
    w_out = np.zeros((max(dim, 0),), dtype=np.float32)
    if (
        dim <= 0
        or dim > VR2_RIDGE_DIM
        or a_mat.shape != (dim, dim)
        or b_vec.shape[0] != dim
        or (not math.isfinite(count))
        or count < 16.0
    ):
        return w_out, 0.0, 0

    act: list[int] = []
    d_list: list[float] = []
    for f in range(dim):
        aff = float(a_mat[f, f])
        if math.isfinite(aff) and aff > 1.0e-12:
            act.append(f)
            d_list.append(math.sqrt(aff))
    m = len(act)
    if m == 0:
        return w_out, 0.0, 0

    d = np.asarray(d_list, dtype=np.float64)
    idx = np.asarray(act, dtype=np.intp)
    sub_a = a_mat[np.ix_(idx, idx)]
    sub_a_clean = np.where(np.isfinite(sub_a), sub_a, 0.0)
    sym = 0.5 * (sub_a_clean + sub_a_clean.T)
    base_ridge = max(float(corr_ridge), 1.0e-9)
    r_mat = sym / np.outer(d, d)
    np.fill_diagonal(r_mat, 1.0 + base_ridge)
    sub_b = b_vec[idx]
    bn = np.where(np.isfinite(sub_b), sub_b / d, 0.0)

    l_mat: np.ndarray | None = None
    pivot_floor = math.sqrt(1.0e-15)
    for attempt in range(3):
        if attempt > 0:
            bump = 1.0e-2 if attempt == 1 else 1.0e-1
            r_mat = r_mat.copy()
            r_mat[np.diag_indices(m)] += bump
        try:
            cand = np.linalg.cholesky(r_mat)
        except np.linalg.LinAlgError:
            continue
        if bool(np.all(np.isfinite(cand))) and float(np.min(np.diag(cand))) > pivot_floor:
            l_mat = cand
            break

    if l_mat is None:
        return w_out, 0.0, 0

    z = np.zeros((m,), dtype=np.float64)
    for i in range(m):
        s = float(bn[i]) - float(np.dot(l_mat[i, :i], z[:i]))
        z[i] = s / float(l_mat[i, i])
    y = np.zeros((m,), dtype=np.float64)
    for i in range(m - 1, -1, -1):
        s = float(z[i]) - float(np.dot(l_mat[i + 1 :, i], y[i + 1 :]))
        y[i] = s / float(l_mat[i, i])

    cap = float(max_abs_w) if max_abs_w > 0.0 else 4.0
    l2_sq = 0.0
    for i in range(m):
        wi = float(y[i]) / float(d[i])
        if not math.isfinite(wi):
            wi = 0.0
        elif wi > cap:
            wi = cap
        elif wi < -cap:
            wi = -cap
        w_out[act[i]] = np.float32(wi)
        l2_sq += wi * wi
    return w_out, float(math.sqrt(l2_sq)), m


class Vr2AivatEstimator:
    """Running FP64 21x21 EMA Gram estimator with strictly lagged VR-2 control-variate weights.

    Exact 1:1 parity with `hydra3_cpp/cuda/v72/runtime/v72_rl_trainer.cu` (`ema_aivat_gram`,
    `v72_solve_vr2_ridge_corr`, `init_w_ch20 = M / (M + 1)`). Weights solved at the end of
    generation `g` are ONLY applied starting on generation `g + 1`, guaranteeing strict
    out-of-sample independence and zero policy-gradient bias.
    """

    def __init__(
        self,
        *,
        imag_deal_m: int = 4,
        corr_ridge: float = 0.002,
        ema_beta: float = 0.85,
        max_abs_w: float = 4.0,
        dim: int = VR2_RIDGE_DIM,
    ) -> None:
        self.dim = int(dim)
        self.imag_deal_m = max(0, int(imag_deal_m))
        self.corr_ridge = float(corr_ridge)
        self.ema_beta = float(min(max(ema_beta, 0.0), 0.9999))
        self.max_abs_w = float(max_abs_w)
        self.init_w_ch20 = (
            float(self.imag_deal_m) / float(self.imag_deal_m + 1) if self.imag_deal_m > 0 else 0.0
        )
        self.G = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.b = np.zeros((self.dim,), dtype=np.float64)
        self.n: float = 0.0
        self.has_gram: bool = False
        self.w_lag = np.zeros((self.dim,), dtype=np.float32)
        if self.imag_deal_m > 0 and self.dim > VR2_AIVAT_CHANNELS:
            self.w_lag[VR2_AIVAT_CHANNELS] = np.float32(self.init_w_ch20)
        self.last_w_l2: float = float(np.linalg.norm(self.w_lag.astype(np.float64)))
        self.last_active_ch: int = 0

    def update_from_gram(
        self,
        xtx: np.ndarray,
        xty: np.ndarray,
        count: float,
    ) -> tuple[float, int]:
        """Fold one generation's score-weighted Gram into FP64 EMA and update lagged `w_lag`."""
        xtx_64 = np.asarray(xtx, dtype=np.float64)
        xty_64 = np.asarray(xty, dtype=np.float64).reshape(self.dim)
        cnt_f = float(count)
        if (
            math.isfinite(cnt_f)
            and cnt_f > 0.0
            and bool(np.all(np.isfinite(xtx_64)))
            and bool(np.all(np.isfinite(xty_64)))
        ):
            if not self.has_gram:
                self.G = xtx_64.copy()
                self.b = xty_64.copy()
                self.n = cnt_f
                self.has_gram = True
            else:
                beta = self.ema_beta
                one_m_b = 1.0 - beta
                self.G = beta * self.G + one_m_b * xtx_64
                self.b = beta * self.b + one_m_b * xty_64
                self.n = beta * self.n + one_m_b * cnt_f

        w_new, w_l2, active_ch = solve_vr2_ridge_corr(
            self.G,
            self.b,
            self.n,
            max_abs_w=self.max_abs_w,
            corr_ridge=self.corr_ridge,
        )
        if (
            self.imag_deal_m > 0
            and self.dim > VR2_AIVAT_CHANNELS
            and float(self.G[VR2_AIVAT_CHANNELS, VR2_AIVAT_CHANNELS]) <= 1.0e-12
        ):
            w_new[VR2_AIVAT_CHANNELS] = np.float32(self.init_w_ch20)
            w_l2 = float(np.linalg.norm(w_new.astype(np.float64)))
        self.w_lag = w_new
        self.last_w_l2 = w_l2
        self.last_active_ch = active_ch
        return w_l2, active_ch

    def export_state(self) -> dict[str, Any]:
        """Serialize 21x21 VR-2 estimator state for preemption-proof `resume_bundle`."""
        return {
            "aivat_G": [[float(v) for v in row] for row in self.G.tolist()],
            "aivat_b": [float(v) for v in self.b.tolist()],
            "aivat_w": [float(v) for v in self.w_lag.tolist()],
            "aivat_n": float(self.n),
            "aivat_has_gram": bool(self.has_gram),
        }

    def restore_state(self, data: dict[str, Any]) -> None:
        """Restore 21x21 VR-2 estimator state from a `resume_bundle` JSON dict."""
        if "aivat_G" in data:
            g_arr = np.asarray(data["aivat_G"], dtype=np.float64)
            if g_arr.shape == (self.dim, self.dim):
                self.G = g_arr.copy()
        if "aivat_b" in data:
            b_arr = np.asarray(data["aivat_b"], dtype=np.float64).reshape(-1)
            if b_arr.shape == (self.dim,):
                self.b = b_arr.copy()
        if "aivat_w" in data:
            w_arr = np.asarray(data["aivat_w"], dtype=np.float32).reshape(-1)
            if w_arr.shape == (self.dim,):
                self.w_lag = w_arr.copy()
        if "aivat_n" in data:
            self.n = float(data["aivat_n"])
        self.has_gram = bool(data.get("aivat_has_gram", self.n > 0.0))
        self.last_w_l2 = float(np.linalg.norm(self.w_lag.astype(np.float64)))
        self.last_active_ch = int(
            np.sum(np.isfinite(np.diag(self.G)) & (np.diag(self.G) > 1.0e-12))
        )
