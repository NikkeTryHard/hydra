"""HBM critic replay rings and slab layout/update helpers."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .host_put import (
    _DEFAULT_REPLAY_MAX_HBM_BYTES,
    _SLAB_UPDATE_JIT_CACHE,
    tpu_tok_bf16_format,
    tpu_u32_3d_format,
)


def crit_slab_out_shardings(
    device: jax.Device | jax.sharding.Sharding,
    *,
    has_v73_ext: bool = False,
    packed_tok_pub: bool = False,
) -> CriticReplayGroup:
    """Output layout spec pinning 4D BF16 & 3D u32 slabs to zero-copy axis-0 TPU v6e layouts."""
    tok_fmt = tpu_tok_bf16_format(device)
    u32_3d_fmt = tpu_u32_3d_format(device)
    return CriticReplayGroup(
        tok_pub_bf16=None if packed_tok_pub else tok_fmt,  # type: ignore[arg-type]
        priv_extra_bf16=tok_fmt,  # type: ignore[arg-type]
        events_u32=u32_3d_fmt,  # type: ignore[arg-type]
        event_lens=None,  # type: ignore[arg-type]
        chosen_desc_i8=None,  # type: ignore[arg-type]
        returns=None,  # type: ignore[arg-type]
        rank4_soft_tgt=None,  # type: ignore[arg-type]
        hlgauss_tgt=None,  # type: ignore[arg-type]
        hlgauss_mask=None,  # type: ignore[arg-type]
        tok_ext_bf16=tok_fmt if has_v73_ext else None,  # type: ignore[arg-type]
        chosen_cand_feat_bf16=None,  # type: ignore[arg-type]
        u4_act=None,  # type: ignore[arg-type]
        tok_tile_u32=u32_3d_fmt if packed_tok_pub else None,  # type: ignore[arg-type]
        tok_meta_bf16=tok_fmt if packed_tok_pub else None,  # type: ignore[arg-type]
    )


def get_slab_update_slot_jit(
    device: jax.Device,
    *,
    has_v73_ext: bool = False,
    has_u4_act: bool = False,
    packed_tok_pub: bool = False,
) -> Any:
    """Return layout-preserving donated `_slab_update_slot_jit` cached per (device, has_v73_ext, has_u4_act, packed_tok_pub)."""
    key = (device, bool(has_v73_ext), bool(has_u4_act), bool(packed_tok_pub))
    fn = _SLAB_UPDATE_JIT_CACHE.get(key)
    if fn is not None:
        return fn
    out_s = crit_slab_out_shardings(device, has_v73_ext=has_v73_ext, packed_tok_pub=packed_tok_pub)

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


class CriticReplayGroup(NamedTuple):
    """Compact critic-only microbatch group kept resident in TPU HBM."""

    tok_pub_bf16: jax.Array | None  # [B_micro, 39, 128] bf16 (None when packed_tok_pub=True)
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
    u4_act: jax.Array | None = None  # [B_micro, 4] f32 (multi-utility only)
    tok_tile_u32: jax.Array | None = None  # [B_micro, 384] u32 (packed_tok_pub=True)
    tok_meta_bf16: jax.Array | None = None  # [B_micro, 5, 128] bf16 (packed_tok_pub=True)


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
        is_packed = (gen_slab.tok_tile_u32 is not None) and (gen_slab.tok_meta_bf16 is not None)
        ref_arr = gen_slab.tok_tile_u32 if is_packed else gen_slab.tok_pub_bf16
        assert ref_arr is not None and int(ref_arr.shape[0]) == G, (
            f"Expected {G} groups in gen_slab, got {None if ref_arr is None else ref_arr.shape[0]}"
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
            out_s = crit_slab_out_shardings(
                device, has_v73_ext=has_v73_ext, packed_tok_pub=is_packed
            )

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
        upd_fn = get_slab_update_slot_jit(
            device,
            has_v73_ext=(gen_slab.tok_ext_bf16 is not None),
            has_u4_act=(gen_slab.u4_act is not None),
            packed_tok_pub=is_packed,
        )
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
