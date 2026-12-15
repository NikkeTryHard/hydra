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
import jax.lax as lax
import jax.numpy as jnp
import numpy as np


_DEFAULT_REPLAY_MAX_HBM_BYTES: int = 12 * 1024**3  # 12 GiB safety guard on 31.25 GiB v6e HBM


@jax.jit(donate_argnums=(0,))
def _slab_update_slot_jit(
    slab: "CriticReplayGroup",
    gen_slab: "CriticReplayGroup",
    start_group: jax.Array,
) -> "CriticReplayGroup":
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
        lax.dynamic_update_slice_in_dim(r, c, start_idx, axis=0)
        for r, c in zip(ring, c_items)
    )


class CriticReplayGroup(NamedTuple):
    """Compact critic-only microbatch group kept resident in TPU HBM (~17 MB per B=2048 group)."""

    tok_pub_bf16: jax.Array      # [B_micro, 39, 96] bf16
    priv_extra_bf16: jax.Array   # [B_micro, 39, 8] bf16
    events_u32: jax.Array        # [B_micro, 72] u32
    event_lens: jax.Array        # [B_micro] i32
    chosen_desc_i8: jax.Array    # [B_micro, 16] i8
    returns: jax.Array           # [B_micro] f32
    rank4_soft_tgt: jax.Array    # [B_micro, 4, 4] f32
    hlgauss_tgt: jax.Array       # [B_micro] f32
    hlgauss_mask: jax.Array      # [B_micro] f32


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
            bytes_per_gen = sum(int(x.size) * int(x.dtype.itemsize) for x in jax.tree.leaves(gen_slab))
            est_bytes = bytes_per_gen * self.max_gens
            if est_bytes > self.max_hbm_bytes:
                raise MemoryError(
                    f"ContiguousCriticReplayRing requires {est_bytes / (1024**3):.2f} GiB HBM "
                    f"(max_gens={self.max_gens}, G={G}), exceeding guard "
                    f"{self.max_hbm_bytes / (1024**3):.2f} GiB"
                )
            alloc = jax.tree.map(
                lambda x: jnp.zeros((total,) + x.shape[1:], dtype=x.dtype),
                gen_slab,
            )
            self._slab = jax.device_put(alloc, device)
            self._device = device
            self._num_gens = 0
            self._write_idx = 0
            self._allocated_bytes = est_bytes

        slot = self._write_idx
        start_g = jax.device_put(np.int32(slot * G), device)
        self._slab = _slab_update_slot_jit(self._slab, gen_slab, start_g)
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


class TerminalVerifiedRing:
    """Host-RAM Commit-D.1 + E Delayed Terminal-Verified Critic Ring (S=4 pending/lane)."""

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
    ) -> None:
        self.C = int(num_cohorts)
        self.Bc = int(batch_per_cohort)
        self.L = self.C * self.Bc
        self.S = max(1, int(slots_per_lane))
        self.cap = max(256, int(capacity))
        self.unif_cap = max(256, int(unif_eval_cap))
        self.u4 = np.asarray(u4, dtype=np.float32)
        self.rng = np.random.default_rng(seed)

        # Pending snapshots per lane [L, S, ...] (~34 MB for L=1024, S=4)
        self.p_valid = np.zeros((self.L, self.S), dtype=np.bool_)
        self.p_prio = np.full((self.L, self.S), -1.0e9, dtype=np.float32)
        self.p_seen_unif = np.zeros((self.L,), dtype=np.int32)
        self.p_tok_pub = np.zeros((self.L, self.S, 39, 96), dtype=np.uint16)
        self.p_priv_ex = np.zeros((self.L, self.S, 39, 8), dtype=np.uint16)
        self.p_events = np.zeros((self.L, self.S, 72), dtype=np.uint32)
        self.p_ev_lens = np.zeros((self.L, self.S), dtype=np.int32)
        self.p_ch_desc = np.zeros((self.L, self.S, 16), dtype=np.int8)
        self.p_seat = np.zeros((self.L, self.S), dtype=np.int8)

        # Verified training ring [cap, ...] (~138 MB for cap=16384)
        self.v_tok_pub = np.zeros((self.cap, 39, 96), dtype=np.uint16)
        self.v_priv_ex = np.zeros((self.cap, 39, 8), dtype=np.uint16)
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

        # Separate STRICTLY HELD-OUT UNIFORM-ONLY read-only EMA evaluation ring (Commit-E + P0.1).
        # Lanes satisfying _is_heldout_lane(gl) (1/8 independent matches, disjoint Philox walls)
        # commit ONLY slot 0 into u_* and NEVER enter v_* training targets. Training lanes commit
        # slots 0..S-1 ONLY into v_* and NEVER enter u_*.
        self.u_tok_pub = np.zeros((self.unif_cap, 39, 96), dtype=np.uint16)
        self.u_priv_ex = np.zeros((self.unif_cap, 39, 8), dtype=np.uint16)
        self.u_events = np.zeros((self.unif_cap, 72), dtype=np.uint32)
        self.u_ev_lens = np.zeros((self.unif_cap,), dtype=np.int32)
        self.u_ch_desc = np.zeros((self.unif_cap, 16), dtype=np.int8)
        self.u_ret = np.zeros((self.unif_cap,), dtype=np.float32)
        self.u_rk4 = np.zeros((self.unif_cap, 4, 4), dtype=np.float32)
        self.u_fill = 0
        self.u_ptr = 0
        self._dev_cache: tuple[jax.Array, ...] | None = None
        self._dev_cache_ver: int = -1
        self._dev_cache_device: jax.Device | None = None
        self._v_dirty_start: int = 0
        self._v_dirty_count: int = 0
        self._sync_chunk: int = min(512, self.cap)
        self._sync_full_count: int = 0
        self._sync_delta_chunks: int = 0

    def is_heldout_lane(self, global_lane: int) -> bool:
        """Reserve 1/8 independent game lanes exclusively for read-only held-out TV calibration."""
        if self.L >= 8:
            return (int(global_lane) & 7) == 0
        if self.L >= 2:
            return int(global_lane) == 0
        return False

    def _heldout_mask_cohort(self, cohort: int) -> np.ndarray:
        base = cohort * self.Bc
        lanes = np.arange(base, base + self.Bc, dtype=np.int32)
        if self.L >= 8:
            return (lanes & 7) == 0
        if self.L >= 2:
            return lanes == 0
        return np.zeros((self.Bc,), dtype=np.bool_)

    def capture_step(
        self,
        cohort: int,
        tok_pub_u16: np.ndarray,      # [Bc, 39, 96]
        priv_extra_u16: np.ndarray,   # [Bc, 39, 8]
        events_u32: np.ndarray,       # [Bc, 72]
        event_lens: np.ndarray,       # [Bc]
        chosen_desc_i8: np.ndarray,   # [Bc, 16]
        actor_seat: np.ndarray,       # [Bc]
        legal_counts: np.ndarray,     # [Bc]
        call_opp: np.ndarray,         # [Bc] u8
        riichi_opp: np.ndarray,       # [Bc] u8
    ) -> None:
        """Sub-millisecond vectorized reservoir capture into pending slots (slot 0=unif, 1..S-1=priority)."""
        base = cohort * self.Bc
        lanes = np.arange(base, base + self.Bc, dtype=np.int32)
        active = legal_counts >= 2
        if not np.any(active):
            return

        # 1. Slot 0: Exact uniform reservoir across every non-trivial decision in the hanchan
        self.p_seen_unif[lanes] += active.astype(np.int32)
        u_draw = self.rng.random(self.Bc)
        take_u = active & (u_draw * np.maximum(self.p_seen_unif[lanes], 1) < 1.0)
        if np.any(take_u):
            idx = np.flatnonzero(take_u)
            gl = lanes[idx]
            self.p_valid[gl, 0] = True
            self.p_tok_pub[gl, 0] = tok_pub_u16[idx]
            self.p_priv_ex[gl, 0] = priv_extra_u16[idx]
            self.p_events[gl, 0] = events_u32[idx]
            self.p_ev_lens[gl, 0] = event_lens[idx]
            self.p_ch_desc[gl, 0] = chosen_desc_i8[idx]
            self.p_seat[gl, 0] = actor_seat[idx].astype(np.int8)

        # 2. Slots 1..S-1: Priority reservoir (training lanes ONLY; held-out calibration lanes
        # only ever commit uniform slot 0 and never enter training).
        if self.S > 1:
            train_active = active & (~self._heldout_mask_cohort(cohort))
            weight = 1.0 + 3.0 * riichi_opp.astype(np.float32) + 2.0 * call_opp.astype(np.float32)
            # Log-key = log(U) / weight (larger = higher priority)
            key = np.log(np.maximum(self.rng.random(self.Bc), 1.0e-7)).astype(np.float32) / weight
            sub_prio = self.p_prio[lanes, 1:]  # [Bc, S-1]
            min_slot = np.argmin(sub_prio, axis=1)  # [Bc] in 0..S-2
            min_val = sub_prio[np.arange(self.Bc), min_slot]
            take_p = train_active & (key > min_val)
            if np.any(take_p):
                idx = np.flatnonzero(take_p)
                gl = lanes[idx]
                sl = min_slot[idx] + 1
                self.p_valid[gl, sl] = True
                self.p_prio[gl, sl] = key[idx]
                self.p_tok_pub[gl, sl] = tok_pub_u16[idx]
                self.p_priv_ex[gl, sl] = priv_extra_u16[idx]
                self.p_events[gl, sl] = events_u32[idx]
                self.p_ev_lens[gl, sl] = event_lens[idx]
                self.p_ch_desc[gl, sl] = chosen_desc_i8[idx]
                self.p_seat[gl, sl] = actor_seat[idx].astype(np.int8)

    def commit_terminals(self, cohort: int, term_done: np.ndarray, term_rank4: np.ndarray) -> int:
        """Stamp exact terminal 4-seat ranks onto pending snapshots of finished hanchans."""
        done_local = np.flatnonzero(term_done)
        if done_local.size == 0:
            return 0
        base = cohort * self.Bc
        committed = 0
        for b in done_local:
            gl = base + int(b)
            ranks_abs = np.clip(term_rank4[b].astype(np.int32), 0, 3)  # [4] rank of abs seat p
            heldout = self.is_heldout_lane(gl)
            if heldout:
                # Match-level strictly held-out calibration lane: slot 0 -> u_* ONLY (never v_*!)
                if self.p_valid[gl, 0]:
                    seat = int(self.p_seat[gl, 0]) & 3
                    rel_onehot = np.zeros((4, 4), dtype=np.float32)
                    for rel in range(4):
                        abs_p = (seat + rel) & 3
                        rel_onehot[rel, ranks_abs[abs_p]] = 1.0
                    ret_hero = float(self.u4[ranks_abs[seat]])
                    up = self.u_ptr
                    self.u_tok_pub[up] = self.p_tok_pub[gl, 0]
                    self.u_priv_ex[up] = self.p_priv_ex[gl, 0]
                    self.u_events[up] = self.p_events[gl, 0]
                    self.u_ev_lens[up] = self.p_ev_lens[gl, 0]
                    self.u_ch_desc[up] = self.p_ch_desc[gl, 0]
                    self.u_ret[up] = ret_hero
                    self.u_rk4[up] = rel_onehot
                    self.u_ptr = (up + 1) % self.unif_cap
                    self.u_fill = min(self.u_fill + 1, self.unif_cap)
                    self.u_committed_total += 1
                    committed += 1
            else:
                # Training lane: commit all valid slots into v_* ONLY (never u_*!)
                for s in range(self.S):
                    if not self.p_valid[gl, s]:
                        continue
                    seat = int(self.p_seat[gl, s]) & 3
                    rel_onehot = np.zeros((4, 4), dtype=np.float32)
                    for rel in range(4):
                        abs_p = (seat + rel) & 3
                        rel_onehot[rel, ranks_abs[abs_p]] = 1.0
                    ret_hero = float(self.u4[ranks_abs[seat]])

                    wp = self.v_ptr
                    self.v_tok_pub[wp] = self.p_tok_pub[gl, s]
                    self.v_priv_ex[wp] = self.p_priv_ex[gl, s]
                    self.v_events[wp] = self.p_events[gl, s]
                    self.v_ev_lens[wp] = self.p_ev_lens[gl, s]
                    self.v_ch_desc[wp] = self.p_ch_desc[gl, s]
                    self.v_ret[wp] = ret_hero
                    self.v_rk4[wp] = rel_onehot
                    if self._v_dirty_count == 0:
                        self._v_dirty_start = wp
                    self._v_dirty_count = min(self._v_dirty_count + 1, self.cap)
                    self.v_ptr = (wp + 1) % self.cap
                    self.v_fill = min(self.v_fill + 1, self.cap)
                    self.v_committed_total += 1
                    committed += 1

            # Clear pending slots for the newly reset hanchan
            self.p_valid[gl, :] = False
            self.p_prio[gl, :] = -1.0e9
            self.p_seen_unif[gl] = 0

        self.verified_total += committed
        return committed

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
        """Transfer split-stem (tok_pub_bf16, priv_ex_bf16, ...) to TPU with ZERO 64 MB concat!"""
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
        return (
            jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
            jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
            d[2],
            d[3],
            d[4],
            d[5],
            d[6],
        )

    def sync_verified_to_device(self, device: jax.Device) -> tuple[jax.Array, ...]:
        """Keep fixed-shape `[cap, ...]` verified training ring (`v_*` ONLY) resident in TPU HBM.

        Uses fixed-chunk (`min(512, cap)`, ~4.3 MB/gen) donated in-place `dynamic_update_slice_in_dim`
        so XLA never recompiles as `v_fill` grows and only newly committed training entries traverse
        PCIe. Held-out calibration ring `u_*` is never mixed into `_dev_cache`.
        """
        is_cpu = device.platform == "cpu"

        def _put_safe(vals: tuple[Any, ...]) -> tuple[jax.Array, ...]:
            return jax.device_put(vals, device, may_alias=False) if is_cpu else jax.device_put(vals, device)

        if (
            self._dev_cache is None
            or self._dev_cache_device != device
            or self._v_dirty_count >= self.cap
        ):
            d = _put_safe(
                (
                    self.v_tok_pub,
                    self.v_priv_ex,
                    self.v_events,
                    self.v_ev_lens,
                    self.v_ch_desc,
                    self.v_ret,
                    self.v_rk4,
                )
            )
            self._dev_cache = (
                lax.bitcast_convert_type(d[0], jnp.bfloat16),
                lax.bitcast_convert_type(d[1], jnp.bfloat16),
                d[2],
                d[3],
                d[4],
                d[5],
                d[6],
            )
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
                c_raw = _put_safe(
                    (
                        self.v_tok_pub[sl],
                        self.v_priv_ex[sl],
                        self.v_events[sl],
                        self.v_ev_lens[sl],
                        self.v_ch_desc[sl],
                        self.v_ret[sl],
                        self.v_rk4[sl],
                    )
                )
                ring = _tv_ring_update_chunk_jit(ring, c_raw, jax.device_put(np.int32(p), device))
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
            idx, self.v_tok_pub, self.v_priv_ex, self.v_events, self.v_ev_lens,
            self.v_ch_desc, self.v_ret, self.v_rk4, device,
        )

    def sample_train_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem (tok_pub_bf16, priv_ex_bf16, ...) training batch with zero concat."""
        idx = self.rng.integers(0, self.v_fill, size=batch_size)
        return self._put_indices_split(
            idx, self.v_tok_pub, self.v_priv_ex, self.v_events, self.v_ev_lens,
            self.v_ch_desc, self.v_ret, self.v_rk4, device,
        )

    def sample_uniform_eval_batch(self, batch_size: int, device: jax.Device):
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        return self._put_indices(
            idx, self.u_tok_pub, self.u_priv_ex, self.u_events, self.u_ev_lens,
            self.u_ch_desc, self.u_ret, self.u_rk4, device,
        )

    def sample_uniform_eval_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem uniform held-out EMA eval batch with zero concat."""
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        return self._put_indices_split(
            idx, self.u_tok_pub, self.u_priv_ex, self.u_events, self.u_ev_lens,
            self.u_ch_desc, self.u_ret, self.u_rk4, device,
        )
