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

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental.layout import Format, Layout

from .config import PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, SEQ_LEN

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


def crit_slab_out_shardings(device: jax.Device | jax.sharding.Sharding) -> CriticReplayGroup:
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
    )


def get_slab_update_slot_jit(device: jax.Device) -> Any:
    """Return layout-preserving donated `_slab_update_slot_jit` cached per device."""
    fn = _SLAB_UPDATE_JIT_CACHE.get(device)
    if fn is not None:
        return fn
    out_s = crit_slab_out_shardings(device)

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

    _SLAB_UPDATE_JIT_CACHE[device] = _slab_update_slot_jit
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
    c_items = (
        lax.bitcast_convert_type(chunk_raw[0], jnp.bfloat16),
        lax.bitcast_convert_type(chunk_raw[1], jnp.bfloat16),
        chunk_raw[2],
        chunk_raw[3],
        chunk_raw[4],
        chunk_raw[5],
        chunk_raw[6],
    )
    return tuple(
        lax.dynamic_update_slice_in_dim(r, c, start_idx, axis=0) for r, c in zip(ring, c_items)
    )


class CriticReplayGroup(NamedTuple):
    """Compact critic-only microbatch group kept resident in TPU HBM."""

    tok_pub_bf16: jax.Array  # [B_micro, 39, 112] bf16
    priv_extra_bf16: jax.Array  # [B_micro, 39, 16] bf16
    events_u32: jax.Array  # [B_micro, 72] u32
    event_lens: jax.Array  # [B_micro] i32
    chosen_desc_i8: jax.Array  # [B_micro, 16] i8
    returns: jax.Array  # [B_micro] f32
    rank4_soft_tgt: jax.Array  # [B_micro, 4, 4] f32
    hlgauss_tgt: jax.Array  # [B_micro] f32
    hlgauss_mask: jax.Array  # [B_micro] f32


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
            out_s = crit_slab_out_shardings(device)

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
        upd_fn = get_slab_update_slot_jit(device)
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
        c_tv: float = 0.004,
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

        # Dynamic growable flat pending slab pool (zero per-lane cap truncation, zero overflow!)
        init_pool = max(8 * self.L, 512)
        self._pool_cap = init_pool
        self._pool_tok_pub = np.zeros((init_pool, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self._pool_priv_ex = np.zeros((init_pool, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self._pool_events = np.zeros((init_pool, 72), dtype=np.uint32)
        self._pool_ev_lens = np.zeros((init_pool,), dtype=np.int32)
        self._pool_ch_desc = np.zeros((init_pool, 16), dtype=np.int8)
        self._pool_seat = np.zeros((init_pool,), dtype=np.int8)
        self._free_slots: list[int] = list(range(init_pool - 1, -1, -1))
        self._pend_by_lane: list[list[int]] = [[] for _ in range(self.L)]
        self.pend_overflow_count: int = 0

        # Verified training ring (`train_ring`, v_* ONLY; strictly non-heldout lanes!)
        self.v_tok_pub = np.zeros((self.cap, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self.v_priv_ex = np.zeros((self.cap, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self.v_events = np.zeros((self.cap, 72), dtype=np.uint32)
        self.v_ev_lens = np.zeros((self.cap,), dtype=np.int32)
        self.v_ch_desc = np.zeros((self.cap, 16), dtype=np.int8)
        self.v_ret = np.zeros((self.cap,), dtype=np.float32)
        self.v_rk4 = np.zeros((self.cap, 4, 4), dtype=np.float32)
        self.v_fill = 0
        self.v_ptr = 0
        self.v_committed_total = 0
        self.u_committed_total = 0
        self.verified_total = 0

        # Dedicated strictly held-out uniform calibration ring (`calib_ring`, u_* ONLY; 0.00% leakage!)
        self.u_tok_pub = np.zeros((self.unif_cap, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self.u_priv_ex = np.zeros((self.unif_cap, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self.u_events = np.zeros((self.unif_cap, 72), dtype=np.uint32)
        self.u_ev_lens = np.zeros((self.unif_cap,), dtype=np.int32)
        self.u_ch_desc = np.zeros((self.unif_cap, 16), dtype=np.int8)
        self.u_ret = np.zeros((self.unif_cap,), dtype=np.float32)
        self.u_rk4 = np.zeros((self.unif_cap, 4, 4), dtype=np.float32)
        self.u_fill = 0
        self.u_ptr = 0
        self._rel4 = np.arange(4, dtype=np.int32)
        self._eye4 = np.eye(4, dtype=np.float32)

        for arr in (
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
        ):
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
        self._free_slots.extend(range(new_cap - 1, old_cap - 1, -1))
        self._pool_cap = new_cap

    def is_heldout_lane(self, global_lane: int) -> bool:
        """Reserve 1/8 independent game lanes exclusively for read-only held-out TV calibration."""
        if self.L >= 8:
            return (int(global_lane) & 7) == 0
        if self.L >= 2:
            return int(global_lane) == 0
        return False

    def _build_heldout_mask_cohort(self, cohort: int) -> np.ndarray:
        base = cohort * self.Bc
        lanes = np.arange(base, base + self.Bc, dtype=np.int32)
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
        call_opp: np.ndarray,  # [Bc] u8
        riichi_opp: np.ndarray,  # [Bc] u8
    ) -> np.ndarray:
        """Fast O(Bc) horizon-independent stratified Bernoulli draw returning taken lane indices."""
        active = legal_counts >= 2
        if not np.any(active):
            return np.empty((0,), dtype=np.int32)
        ho_mask = self._heldout_mask_cohort(cohort)
        w_t = 1.0 + 3.0 * riichi_opp.astype(np.float32) + 2.0 * call_opp.astype(np.float32)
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
        tok_sub: np.ndarray,  # [n_take, 39, 112] u16
        priv_sub: np.ndarray,  # [n_take, 39, 16] u16
        ev_sub: np.ndarray,  # [n_take, 72] u32
        el_sub: np.ndarray,  # [n_take] i32
        ch_desc_sub: np.ndarray,  # [n_take, 16] i8
        seat_sub: np.ndarray,  # [n_take] i8/i32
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

    def capture_step(
        self,
        cohort: int,
        tok_pub_u16: np.ndarray,  # [Bc, 39, 112]
        priv_extra_u16: np.ndarray,  # [Bc, 39, 16]
        events_u32: np.ndarray,  # [Bc, 72]
        event_lens: np.ndarray,  # [Bc]
        chosen_desc_i8: np.ndarray,  # [Bc, 16]
        actor_seat: np.ndarray,  # [Bc]
        legal_counts: np.ndarray,  # [Bc]
        call_opp: np.ndarray,  # [Bc] u8
        riichi_opp: np.ndarray,  # [Bc] u8
    ) -> None:
        """Horizon-independent stratified Bernoulli capture into zero-cap flat pending pool."""
        idx = self.select_capture_indices(cohort, legal_counts, call_opp, riichi_opp)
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
            )
            if self._v_dirty_count == 0:
                self._v_dirty_start = wp_before
            self._v_dirty_count = min(self._v_dirty_count + n_v, self.cap)
            self.v_committed_total += n_v
            committed += n_v

        self.verified_total += committed
        return committed

    def save_state_npz(self, path: str | Any) -> None:
        """Persist verified `train_ring (v_*)` & `calib_ring (u_*)` atomically for preemption-proof resume."""
        import os
        from pathlib import Path

        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.npz")
        vf = int(self.v_fill)
        uf = int(self.u_fill)
        np.savez_compressed(
            tmp,
            v_tok_pub=self.v_tok_pub[:vf],
            v_priv_ex=self.v_priv_ex[:vf],
            v_events=self.v_events[:vf],
            v_ev_lens=self.v_ev_lens[:vf],
            v_ch_desc=self.v_ch_desc[:vf],
            v_ret=self.v_ret[:vf],
            v_rk4=self.v_rk4[:vf],
            u_tok_pub=self.u_tok_pub[:uf],
            u_priv_ex=self.u_priv_ex[:uf],
            u_events=self.u_events[:uf],
            u_ev_lens=self.u_ev_lens[:uf],
            u_ch_desc=self.u_ch_desc[:uf],
            u_ret=self.u_ret[:uf],
            u_rk4=self.u_rk4[:uf],
            meta=np.array(
                [
                    self.v_fill,
                    self.v_ptr,
                    self.v_committed_total,
                    self.u_fill,
                    self.u_ptr,
                    self.u_committed_total,
                    self.verified_total,
                ],
                dtype=np.int64,
            ),
        )
        os.replace(tmp, dst)

    def load_state_npz(self, path: str | Any) -> None:
        """Restore verified `train_ring (v_*)` & `calib_ring (u_*)` after preemption."""
        with np.load(str(path), allow_pickle=False) as z:
            meta = z["meta"]
            vf = min(int(meta[0]), self.cap, int(z["v_ret"].shape[0]))
            uf = min(int(meta[3]), self.unif_cap, int(z["u_ret"].shape[0]))
            if vf > 0:
                self.v_tok_pub[:vf] = z["v_tok_pub"][:vf]
                self.v_priv_ex[:vf] = z["v_priv_ex"][:vf]
                self.v_events[:vf] = z["v_events"][:vf]
                self.v_ev_lens[:vf] = z["v_ev_lens"][:vf]
                self.v_ch_desc[:vf] = z["v_ch_desc"][:vf]
                self.v_ret[:vf] = z["v_ret"][:vf]
                self.v_rk4[:vf] = z["v_rk4"][:vf]
            if uf > 0:
                self.u_tok_pub[:uf] = z["u_tok_pub"][:uf]
                self.u_priv_ex[:uf] = z["u_priv_ex"][:uf]
                self.u_events[:uf] = z["u_events"][:uf]
                self.u_ev_lens[:uf] = z["u_ev_lens"][:uf]
                self.u_ch_desc[:uf] = z["u_ch_desc"][:uf]
                self.u_ret[:uf] = z["u_ret"][:uf]
                self.u_rk4[:uf] = z["u_rk4"][:uf]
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
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        d = jax.device_put(
            (
                tok_pub_arr[idx],
                priv_ex_arr[idx],
                ev_arr[idx],
                evl_arr[idx],
                desc_arr[idx],
                ret_arr[idx],
                rk4_arr[idx],
            ),
            device,
        )
        tok_priv = jnp.concatenate(
            [
                jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
                jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
            ],
            axis=-1,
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
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Transfer split-stem (tok_pub_bf16, priv_ex_bf16, ...) directly as bf16 (zero bitcast launches!)."""
        d = jax.device_put(
            (
                tok_pub_arr[idx].view(_BF16_NP_DTYPE),
                priv_ex_arr[idx].view(_BF16_NP_DTYPE),
                ev_arr[idx],
                evl_arr[idx],
                desc_arr[idx],
                ret_arr[idx],
                rk4_arr[idx],
            ),
            device,
        )
        return (d[0], d[1], d[2], d[3], d[4], d[5], d[6])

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
            d = _put_safe(
                (
                    self.v_tok_pub.view(_BF16_NP_DTYPE),
                    self.v_priv_ex.view(_BF16_NP_DTYPE),
                    self.v_events,
                    self.v_ev_lens,
                    self.v_ch_desc,
                    self.v_ret,
                    self.v_rk4,
                )
            )
            self._dev_cache = (d[0], d[1], d[2], d[3], d[4], d[5], d[6])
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
        for s_lo, s_hi in spans:
            cur = s_lo
            while cur < s_hi:
                p = min(cur, self.cap - chunk)
                sl = slice(p, p + chunk)
                c_raw_p = _put_safe(
                    (
                        self.v_tok_pub[sl],
                        self.v_priv_ex[sl],
                        self.v_events[sl],
                        self.v_ev_lens[sl],
                        self.v_ch_desc[sl],
                        self.v_ret[sl],
                        self.v_rk4[sl],
                        np.int32(p),
                    )
                )
                ring = _tv_ring_update_chunk_jit(ring, c_raw_p[:7], c_raw_p[7])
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
        )
