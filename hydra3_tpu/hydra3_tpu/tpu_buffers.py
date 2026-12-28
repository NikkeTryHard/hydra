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

import atexit
import contextlib
import math
import queue
import threading
import weakref
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental.layout import Format, Layout

try:
    from jax._src.core import trace_state_clean as _trace_state_clean
    from jax._src.lib import xla_client as _xc
except ImportError:  # pragma: no cover
    _trace_state_clean = None
    _xc = None

try:
    import _mahcu_tpu_ext as _mext  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _mext = None

from .config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    VR2_AIVAT_CHANNELS,
    default_max_events_for_wire,
    wire_has_cand_feat,
    wire_has_tok_ext,
)

_MahCuTpuPool: Any = getattr(_mext, "MahCuTpuPool", None) if _mext is not None else None
_TvHostRingBridge: Any = getattr(_mext, "TvHostRingBridge", None) if _mext is not None else None

_DEFAULT_REPLAY_MAX_HBM_BYTES: int = 12 * 1024**3  # 12 GiB safety guard on 31.25 GiB v6e HBM
_SLAB_UPDATE_JIT_CACHE: dict[Any, Any] = {}
_BF16_NP_DTYPE: np.dtype[Any] = np.dtype(jnp.bfloat16)
_XC_BATCHED_DEVICE_PUT: Any = getattr(_xc, "batched_device_put", None) if _xc is not None else None
_FAST_PUT_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {
        np.dtype(np.float32),
        np.dtype(np.int32),
        np.dtype(np.uint32),
        np.dtype(np.uint16),
        np.dtype(np.int16),
        np.dtype(np.int8),
        np.dtype(np.uint8),
        np.dtype(np.bool_),
        _BF16_NP_DTYPE,
    }
)
_SINGLE_DEV_PUT_CACHE: dict[
    int, tuple[Any, jax.sharding.SingleDeviceSharding, list[Any], bool]
] = {}
_SHAPED_ARRAY_CACHE: dict[tuple[tuple[int, ...], np.dtype[Any]], Any] = {}
_DTYPE_I32: np.dtype[Any] = np.dtype(np.int32)
_DTYPE_I8: np.dtype[Any] = np.dtype(np.int8)
_DTYPE_F32: np.dtype[Any] = np.dtype(np.float32)
_LIVE_TV_RING_REFS: set[weakref.ReferenceType[TerminalVerifiedRing]] = set()
_WORKER_STOP = object()
VR3_MAX_RIDGE_DIM: int = 64
VR3_AIVAT_V28_CHANNELS: int = 28
VR3_OTB_STATE_DIM: int = 11
TOK_TILE_U32_COLS: int = 384
TOK_META_ROWS: int = 5


def _close_all_tv_rings_atexit() -> None:
    """Release all live TvHostRingBridge bindings before nanobind interpreter teardown."""
    for ref in list(_LIVE_TV_RING_REFS):
        ring = ref()
        if ring is not None:
            with contextlib.suppress(BaseException):
                ring.close()
    _LIVE_TV_RING_REFS.clear()


atexit.register(_close_all_tv_rings_atexit)


class _SlotFuture:
    """Ultra-lightweight Future for `_FastSerialWorker` with lazy `threading.Event` creation.

    >96% of rollout/H2D futures complete before `.result()` is called. Sharing the worker's
    single `threading.Lock` and allocating `threading.Event` lazily ONLY on the blocking path
    eliminates >96% of per-tick `Event`/`Condition`/`Lock` allocations with zero pooling risk.
    """

    __slots__ = ("_done", "_event", "_exc", "_lock", "_result")

    def __init__(self, lock: threading.Lock | None = None) -> None:
        self._lock: threading.Lock = lock if lock is not None else threading.Lock()
        self._event: threading.Event | None = None
        self._done: bool = False
        self._result: Any = None
        self._exc: BaseException | None = None

    def _set_result(self, val: Any) -> None:
        with self._lock:
            self._result = val
            self._done = True
            ev = self._event
        if ev is not None:
            ev.set()

    def _set_exception(self, exc: BaseException) -> None:
        with self._lock:
            self._exc = exc
            self._done = True
            ev = self._event
        if ev is not None:
            ev.set()

    def done(self) -> bool:
        return self._done

    def result(self, timeout: float | None = None) -> Any:
        if not self._done:
            with self._lock:
                if not self._done:
                    ev = self._event
                    if ev is None:
                        ev = threading.Event()
                        self._event = ev
                else:
                    ev = None
            if ev is not None and not ev.wait(timeout):
                raise TimeoutError("_SlotFuture timed out")
        if self._exc is not None:
            raise self._exc
        return self._result


class _FastSerialWorker:
    """Persistent single-worker FIFO executor (`threading.Thread` + `queue.SimpleQueue`).

    Matches `ThreadPoolExecutor(max_workers=1)` `.submit(fn, *args, **kwargs)` /
    `.shutdown(wait=True)` semantics while eliminating `concurrent.futures.Future`
    lock/Condition overhead across 2,048 rollout ticks/gen.
    """

    def __init__(self, *, name: str = "hydra_worker") -> None:
        self._q: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._lock: threading.Lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        q_get = self._q.get
        stop = _WORKER_STOP
        while True:
            item = q_get()
            if item is stop:
                return
            fut, fn, args, kwargs = item
            res: Any = None
            try:
                res = fn(*args) if kwargs is None else fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                fut._set_exception(exc)
            else:
                fut._set_result(res)
            finally:
                # Drop references before blocking in q_get() so idle daemon threads never pin
                # MahCuTpuPool / NumPy / JAX objects across generations or interpreter exit.
                item = fut = fn = args = kwargs = res = None

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> _SlotFuture:
        if self._closed:
            raise RuntimeError("cannot schedule new futures after shutdown")
        fut = _SlotFuture(self._lock)
        self._q.put((fut, fn, args, kwargs if kwargs else None))
        return fut

    def shutdown(self, wait: bool = True) -> None:
        if not self._closed:
            self._closed = True
            self._q.put(_WORKER_STOP)
        if wait and self._thread.is_alive() and (threading.current_thread() is not self._thread):
            self._thread.join()


def _resolve_single_dev_put(
    device: jax.Device | jax.sharding.Sharding,
) -> tuple[jax.sharding.SingleDeviceSharding, list[Any], bool] | None:
    """Resolve and cache `(SingleDeviceSharding, [dev], is_cpu)` for fast `batched_device_put`."""
    key = id(device)
    hit = _SINGLE_DEV_PUT_CACHE.get(key)
    if hit is not None and hit[0] is device:
        return hit[1], hit[2], hit[3]
    if isinstance(device, jax.sharding.SingleDeviceSharding):
        dev = next(iter(device.addressable_devices))
        sh = device
    elif hasattr(device, "platform"):
        dev = device
        sh = jax.sharding.SingleDeviceSharding(dev)
    else:
        return None
    is_cpu = dev.platform == "cpu"
    if len(_SINGLE_DEV_PUT_CACHE) >= 64:
        _SINGLE_DEV_PUT_CACHE.clear()
    entry = (device, sh, [dev], is_cpu)
    _SINGLE_DEV_PUT_CACHE[key] = entry
    return sh, entry[2], is_cpu


def _fast_put_np_cached(
    arr: np.ndarray,
    sh: jax.sharding.SingleDeviceSharding,
    devs: list[Any],
    cpu_flag: bool,
) -> jax.Array:
    k = (arr.shape, arr.dtype)
    aval = _SHAPED_ARRAY_CACHE.get(k)
    if aval is None:
        if len(_SHAPED_ARRAY_CACHE) >= 2048:
            _SHAPED_ARRAY_CACHE.clear()
        aval = jax.core.ShapedArray(arr.shape, arr.dtype)
        _SHAPED_ARRAY_CACHE[k] = aval
    buf = np.array(arr, copy=True) if cpu_flag else arr
    return _XC_BATCHED_DEVICE_PUT(aval, sh, [buf], devs, True)


def _fallback_is_cpu(device: Any) -> bool:
    if hasattr(device, "platform"):
        return bool(device.platform == "cpu")
    if hasattr(device, "addressable_devices"):
        return bool(next(iter(device.addressable_devices)).platform == "cpu")
    sh = getattr(device, "sharding", None)
    if sh is not None and hasattr(sh, "addressable_devices"):
        return bool(next(iter(sh.addressable_devices)).platform == "cpu")
    return False


def fast_put_one(
    arr: Any,
    device: jax.Device | jax.sharding.Sharding,
    *,
    is_cpu: bool | None = None,
) -> jax.Array:
    """Fast cached `xc.batched_device_put` (~3 us) with safe fallback to `jax.device_put`."""
    bput = _XC_BATCHED_DEVICE_PUT
    if bput is not None and (_trace_state_clean is None or _trace_state_clean()):
        resolved = _resolve_single_dev_put(device)
        if resolved is not None:
            sh, devs, dev_is_cpu = resolved
            cpu_flag = dev_is_cpu if is_cpu is None else is_cpu
            if type(arr) is np.ndarray:
                dt = arr.dtype
                if dt in _FAST_PUT_DTYPES:
                    k = (arr.shape, dt)
                    aval = _SHAPED_ARRAY_CACHE.get(k)
                    if aval is None:
                        if len(_SHAPED_ARRAY_CACHE) >= 2048:
                            _SHAPED_ARRAY_CACHE.clear()
                        aval = jax.core.ShapedArray(arr.shape, dt)
                        _SHAPED_ARRAY_CACHE[k] = aval
                    return bput(
                        aval, sh, [np.array(arr, copy=True) if cpu_flag else arr], devs, True
                    )
            elif isinstance(arr, np.ndarray):
                if arr.dtype in _FAST_PUT_DTYPES:
                    return _fast_put_np_cached(arr, sh, devs, cpu_flag)
            elif isinstance(arr, np.generic):
                a0 = np.asarray(arr)
                if a0.dtype in _FAST_PUT_DTYPES:
                    return _fast_put_np_cached(a0, sh, devs, cpu_flag)
    cpu_fb = _fallback_is_cpu(device) if is_cpu is None else is_cpu
    if cpu_fb and isinstance(arr, np.ndarray):
        return jax.device_put(np.array(arr, copy=True), device)
    return jax.device_put(arr, device)


def fast_put_tuple(
    raw: tuple[Any, ...],
    device: jax.Device | jax.sharding.Sharding,
    *,
    is_cpu: bool | None = None,
) -> tuple[Any, ...]:
    """Fast cached `xc.batched_device_put` over a tuple (zero `shaped_abstractify` storms)."""
    bput = _XC_BATCHED_DEVICE_PUT
    if bput is not None and (_trace_state_clean is None or _trace_state_clean()):
        resolved = _resolve_single_dev_put(device)
        if resolved is not None:
            sh, devs, dev_is_cpu = resolved
            cpu_flag = dev_is_cpu if is_cpu is None else is_cpu
            sa_cache = _SHAPED_ARRAY_CACHE
            fast_dt = _FAST_PUT_DTYPES
            nd_t = np.ndarray
            out: list[Any] = []
            append = out.append
            for x in raw:
                if x is None:
                    append(None)
                elif type(x) is nd_t:
                    dt = x.dtype
                    if dt in fast_dt:
                        k = (x.shape, dt)
                        aval = sa_cache.get(k)
                        if aval is None:
                            if len(sa_cache) >= 2048:
                                sa_cache.clear()
                            aval = jax.core.ShapedArray(x.shape, dt)
                            sa_cache[k] = aval
                        append(
                            bput(aval, sh, [np.array(x, copy=True) if cpu_flag else x], devs, True)
                        )
                    else:
                        append(jax.device_put(np.array(x, copy=True) if cpu_flag else x, sh))
                elif isinstance(x, nd_t) and (x.dtype in fast_dt):
                    append(_fast_put_np_cached(x, sh, devs, cpu_flag))
                elif isinstance(x, np.generic):
                    a0 = np.asarray(x)
                    if a0.dtype in fast_dt:
                        append(_fast_put_np_cached(a0, sh, devs, cpu_flag))
                    else:
                        append(jax.device_put(x, sh))
                elif cpu_flag and isinstance(x, nd_t):
                    append(jax.device_put(np.array(x, copy=True), sh))
                else:
                    append(jax.device_put(x, sh))
            return tuple(out)
    cpu_fb = _fallback_is_cpu(device) if is_cpu is None else is_cpu
    if cpu_fb:
        return jax.device_put(
            tuple(np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in raw),
            device,
        )
    return jax.device_put(raw, device)


def tpu_tok_bf16_format(device: jax.Device | jax.sharding.Sharding) -> Format:
    """Row-major `{3,2,1,0:T(8,128)(2,1)}` Format matching `stem_pack_3g_vmem` on TPU v6e."""
    sh = (
        device
        if isinstance(device, jax.sharding.Sharding)
        else jax.sharding.SingleDeviceSharding(device)
    )
    return Format(Layout(major_to_minor=(0, 1, 2, 3), tiling=((8, 128), (2, 1))), sh)


def tpu_u32_3d_format(device: jax.Device | jax.sharding.Sharding) -> Format:
    """Row-major `{2,1,0:T(8,128)}` Format for 3D `[G, B, D]` u32 slabs (0-copy axis-0 slice)."""
    sh = (
        device
        if isinstance(device, jax.sharding.Sharding)
        else jax.sharding.SingleDeviceSharding(device)
    )
    return Format(Layout(major_to_minor=(0, 1, 2), tiling=((8, 128),)), sh)


def tpu_desc_bk_i8_format(device: jax.Device | jax.sharding.Sharding) -> Format:
    """Zero-pad `{1,2,3,0:T(8,128)(4,1)}` Format for 4D `[G, B, 32, 16]` i8 `desc_bk` slabs."""
    sh = (
        device
        if isinstance(device, jax.sharding.Sharding)
        else jax.sharding.SingleDeviceSharding(device)
    )
    return Format(Layout(major_to_minor=(0, 3, 2, 1), tiling=((8, 128), (4, 1))), sh)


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
    ) + tuple(
        lax.bitcast_convert_type(c, jnp.bfloat16) if c.dtype == jnp.uint16 else c
        for c in chunk_raw[7:]
    )
    return tuple(
        lax.dynamic_update_slice_in_dim(r, c, start_idx, axis=0) for r, c in zip(ring, c_items)
    )


@jax.jit(donate_argnums=(0,))
def _tv_ring_update_chunk_packed_jit(
    ring: tuple[jax.Array, ...],
    chunk_raw: tuple[jax.Array, ...],
    start_idx: jax.Array,
) -> tuple[jax.Array, ...]:
    """In-place donated HBM delta update for bit-packed `(tok_tile_u32, tok_meta_u16, ...)` TV ring."""
    c_items: tuple[jax.Array, ...] = (
        chunk_raw[0],
        lax.bitcast_convert_type(chunk_raw[1], jnp.bfloat16),
        lax.bitcast_convert_type(chunk_raw[2], jnp.bfloat16),
        chunk_raw[3],
        chunk_raw[4],
        chunk_raw[5],
        chunk_raw[6],
        chunk_raw[7],
    ) + tuple(
        lax.bitcast_convert_type(c, jnp.bfloat16) if c.dtype == jnp.uint16 else c
        for c in chunk_raw[8:]
    )
    return tuple(
        lax.dynamic_update_slice_in_dim(r, c, start_idx, axis=0) for r, c in zip(ring, c_items)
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

    def _ensure_commit_buf_cap(self, need: int) -> None:
        new_cap = max(int(need), self._commit_buf_cap * 2)
        self._commit_buf_cap = new_cap
        self._commit_tr_slots = np.empty((new_cap,), dtype=np.int32)
        self._commit_tr_dst = np.empty((new_cap,), dtype=np.int32)
        self._commit_tr_rk4 = np.empty((new_cap, 4), dtype=np.int8)
        self._commit_ho_slots = np.empty((new_cap,), dtype=np.int32)
        self._commit_ho_rk4 = np.empty((new_cap, 4), dtype=np.int8)

    def _alloc_v_dst_slots(self, n_all: int) -> np.ndarray:
        """Allocate `n_all` destination row slots across 64-row blocks, shuffling on full-ring wrap."""
        if n_all > self._commit_buf_cap:
            self._ensure_commit_buf_cap(n_all)
        n_blk = self._n_v_blocks
        ptr_mod = self.v_ptr % self.cap
        exp_ptr = (int(self._v_blk_order[self._v_blk_cursor]) * 64 + self._v_blk_off) % self.cap
        if self.v_fill == 0 or (
            self.v_fill < self.cap and (self._v_blk_is_shuffled or exp_ptr != ptr_mod)
        ):
            self._v_blk_order = np.arange(n_blk, dtype=np.int32)
            self._v_blk_is_shuffled = False
            self._v_blk_cursor = (ptr_mod // 64) % n_blk
            self._v_blk_off = ptr_mod % 64
        out = self._commit_tr_dst[:n_all]
        pos = 0
        rem = n_all
        cur_filled = self.v_fill
        while rem > 0:
            blk_id = int(self._v_blk_order[self._v_blk_cursor])
            avail = 64 - self._v_blk_off
            take = min(rem, avail)
            base = blk_id * 64 + self._v_blk_off
            out[pos : pos + take] = np.arange(base, base + take, dtype=np.int32)
            self._v_dirty_blocks.add(blk_id)
            pos += take
            rem -= take
            cur_filled = min(cur_filled + take, self.cap)
            self._v_blk_off += take
            if self._v_blk_off >= 64:
                self._v_blk_off = 0
                self._v_blk_cursor += 1
                if self._v_blk_cursor >= n_blk:
                    self._v_blk_cursor = 0
                    if cur_filled >= self.cap:
                        self._v_blk_order = self._slot_rng.permutation(n_blk).astype(np.int32)
                        self._v_blk_is_shuffled = True
        return out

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

    def _bind_cpp_bridge_pool(self) -> None:
        if self._cpp_bridge is None:
            return
        if self.packed_tok_pub:
            assert self._pool_tok_tile is not None and self._pool_tok_meta is not None
            check_arrs: tuple[np.ndarray | None, ...] = (
                self._pool_tok_tile,
                self._pool_tok_meta,
                self._pool_priv_ex,
                self._pool_events,
                self._pool_ev_lens,
                self._pool_ch_desc,
                self._pool_seat,
                self._pool_u4_act,
                self._pool_tok_ext,
                self._pool_ch_cf,
            )
        else:
            check_arrs = (
                self._pool_tok_pub,
                self._pool_priv_ex,
                self._pool_events,
                self._pool_ev_lens,
                self._pool_ch_desc,
                self._pool_seat,
                self._pool_u4_act,
                self._pool_tok_ext,
                self._pool_ch_cf,
            )
        for arr in check_arrs:
            if arr is not None:
                assert arr.flags.c_contiguous and arr.flags.writeable, (
                    "TvHostRingBridge pending pool array must be writable C-contiguous"
                )
        if self.packed_tok_pub:
            self._cpp_bridge.bind_pending_pool(
                None,
                self._pool_priv_ex,
                self._pool_events,
                self._pool_ev_lens,
                self._pool_ch_desc,
                self._pool_seat,
                pool_weight=None,
                pool_u4=self._pool_u4_act,
                pool_tok_ext=self._pool_tok_ext,
                pool_ch_cand_feat=self._pool_ch_cf,
                pool_tok_tile=self._pool_tok_tile,
                pool_tok_meta=self._pool_tok_meta,
            )
        else:
            self._cpp_bridge.bind_pending_pool(
                self._pool_tok_pub,
                self._pool_priv_ex,
                self._pool_events,
                self._pool_ev_lens,
                self._pool_ch_desc,
                self._pool_seat,
                pool_weight=None,
                pool_u4=self._pool_u4_act,
                pool_tok_ext=self._pool_tok_ext,
                pool_ch_cand_feat=self._pool_ch_cf,
            )
        self._bound_bridge = self._cpp_bridge
        self._bridge_pool_bound = True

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

    def _enable_multi_utility(self) -> None:
        """Lazily allocate per-entry `[N, 4]` float32 `u4_act` storage (0 RAM when off)."""
        if self.has_multi_utility:
            return
        self.has_multi_utility = True
        self._pool_u4_act = np.array(
            np.broadcast_to(self.u4[None, :], (self._pool_cap, 4)),
            dtype=np.float32,
            order="C",
            copy=True,
        )
        self.v_u4_act = np.array(
            np.broadcast_to(self.u4[None, :], (self.cap, 4)),
            dtype=np.float32,
            order="C",
            copy=True,
        )
        self.u_u4_act = np.array(
            np.broadcast_to(self.u4[None, :], (self.unif_cap, 4)),
            dtype=np.float32,
            order="C",
            copy=True,
        )
        self._dev_cache = None
        self._v_dirty_blocks.clear()
        self._v_dirty_count = self.v_fill
        self._v_dirty_start = 0
        self._bind_cpp_bridge_pool()
        self._bind_cpp_bridge_rings()

    def _grow_pool(self, min_extra: int) -> None:
        old_cap = self._pool_cap
        new_cap = max(old_cap * 2, old_cap + min_extra + 256)
        pad = new_cap - old_cap

        def _extend(a: np.ndarray) -> np.ndarray:
            ext = np.zeros((pad,) + a.shape[1:], dtype=a.dtype)
            return np.concatenate([a, ext], axis=0)

        if self.packed_tok_pub:
            assert self._pool_tok_tile is not None and self._pool_tok_meta is not None
            self._pool_tok_tile = _extend(self._pool_tok_tile)
            self._pool_tok_meta = _extend(self._pool_tok_meta)
        else:
            self._pool_tok_pub = _extend(self._pool_tok_pub)
        self._pool_priv_ex = _extend(self._pool_priv_ex)
        self._pool_events = _extend(self._pool_events)
        self._pool_ev_lens = _extend(self._pool_ev_lens)
        self._pool_ch_desc = _extend(self._pool_ch_desc)
        self._pool_seat = _extend(self._pool_seat)
        if self.has_tok_ext:
            assert self._pool_tok_ext is not None
            self._pool_tok_ext = _extend(self._pool_tok_ext)
        if self.has_cand_feat:
            assert self._pool_ch_cf is not None
            self._pool_ch_cf = _extend(self._pool_ch_cf)
        if self.has_multi_utility:
            assert self._pool_u4_act is not None
            ext_u4 = np.array(
                np.broadcast_to(self.u4[None, :], (pad, 4)),
                dtype=np.float32,
                order="C",
                copy=True,
            )
            self._pool_u4_act = np.ascontiguousarray(
                np.concatenate([self._pool_u4_act, ext_u4], axis=0), dtype=np.float32
            )
        new_stack = np.empty((new_cap,), dtype=np.int32)
        if self._free_top > 0:
            new_stack[: self._free_top] = self._free_stack[: self._free_top]
        new_stack[self._free_top : self._free_top + pad] = np.arange(
            new_cap - 1, old_cap - 1, -1, dtype=np.int32
        )
        self._free_stack = new_stack
        self._free_top += pad
        self._pool_cap = new_cap
        self._bind_cpp_bridge_pool()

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
        if self.uniform_train:
            np.greater_equal(legal_counts, 2, out=self._tmp_active)
            if hero_mask is not None:
                np.bitwise_and(self._tmp_active, hero_mask, out=self._tmp_active)
            if not np.any(self._tmp_active):
                return self._empty_i32
            self._tmp_p.fill(np.float32(min(1.0, self.c_tv)))
            self._tmp_p[ho_mask] = np.float32(self.p_calib)
            self.rng.random(self.Bc, dtype=np.float32, out=self._tmp_u)
            np.less(self._tmp_u, self._tmp_p, out=self._tmp_take)
            np.bitwise_and(self._tmp_active, self._tmp_take, out=self._tmp_take)
            if not np.any(self._tmp_take):
                return self._empty_i32
            return np.flatnonzero(self._tmp_take).astype(np.int32)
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
        tok_sub: np.ndarray
        | tuple[
            np.ndarray, np.ndarray
        ],  # [n_take, 39, 128] u16 OR (tile [N,384] u32, meta [N,5,128] u16)
        priv_sub: np.ndarray,  # [n_take, 39, 16] u16
        ev_sub: np.ndarray,  # [n_take, max_events] u32
        el_sub: np.ndarray,  # [n_take] i32
        ch_desc_sub: np.ndarray,  # [n_take, 16] i8
        seat_sub: np.ndarray,  # [n_take] i8/i32
        tok_ext_sub: np.ndarray | None = None,  # [n_take, 39, 16] u16 (v7.3)
        ch_cand_feat_sub: np.ndarray | None = None,  # [n_take, 16] u16 (v7.3)
        u4_act_sub: np.ndarray | None = None,  # [n_take, 4] f32 (multi-utility)
    ) -> None:
        """Insert pre-sliced rows into flat pending pool (safe to run on dedicated FIFO worker thread)."""
        n_take = int(idx.size)
        if n_take == 0:
            return
        if u4_act_sub is not None and (not self.has_multi_utility):
            self._enable_multi_utility()
        if self._free_top < n_take:
            self._grow_pool(n_take - self._free_top)

        new_top = self._free_top - n_take
        slots = np.ascontiguousarray(self._free_stack[new_top : self._free_top][::-1])
        self._free_top = new_top
        base = cohort * self.Bc
        pend = self._pend_by_lane
        for g_i, sl_i in zip(idx.tolist(), slots.tolist()):
            pend[base + g_i].append(sl_i)

        if self.packed_tok_pub:
            assert (
                isinstance(tok_sub, tuple)
                and len(tok_sub) == 2
                and self._pool_tok_tile is not None
                and self._pool_tok_meta is not None
            )
            self._pool_tok_tile[slots] = tok_sub[0]
            self._pool_tok_meta[slots] = tok_sub[1]
        else:
            assert isinstance(tok_sub, np.ndarray)
            self._pool_tok_pub[slots] = tok_sub
        self._pool_priv_ex[slots] = priv_sub
        self._pool_events[slots] = ev_sub
        self._pool_ev_lens[slots] = el_sub
        self._pool_ch_desc[slots] = ch_desc_sub
        self._pool_seat[slots] = seat_sub.astype(np.int8, copy=False)
        if self.has_tok_ext:
            assert self._pool_tok_ext is not None
            if tok_ext_sub is not None:
                self._pool_tok_ext[slots] = tok_ext_sub
            else:
                self._pool_tok_ext[slots] = 0
        if self.has_cand_feat:
            assert self._pool_ch_cf is not None
            if ch_cand_feat_sub is not None:
                self._pool_ch_cf[slots] = ch_cand_feat_sub
            else:
                self._pool_ch_cf[slots] = 0
        if self.has_multi_utility:
            assert self._pool_u4_act is not None
            if u4_act_sub is not None:
                self._pool_u4_act[slots] = np.asarray(u4_act_sub, dtype=np.float32)
            else:
                self._pool_u4_act[slots] = self.u4[None, :]

    def _ensure_cpp_tv_scratch(self) -> None:
        """Lazily allocate one reusable `[Bc, ...]` C-contiguous scratch set for legacy fallback."""
        if (self._cpp_tv_tok_tile if self.packed_tok_pub else self._cpp_tv_tok) is not None:
            return
        bc = self.Bc
        if self.packed_tok_pub:
            self._cpp_tv_tok_tile = np.empty((bc, TOK_TILE_U32_COLS), dtype=np.uint32)
            self._cpp_tv_tok_meta = np.empty(
                (bc, TOK_META_ROWS, PUBLIC_WIRE_WIDTH), dtype=np.uint16
            )
        else:
            self._cpp_tv_tok = np.empty((bc, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self._cpp_tv_priv = np.empty((bc, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self._cpp_tv_ev = np.empty((bc, self.max_events), dtype=np.uint32)
        self._cpp_tv_el = np.empty((bc,), dtype=np.int32)
        self._cpp_tv_desc = np.empty((bc, 16), dtype=np.int8)
        self._cpp_tv_seat = np.empty((bc,), dtype=np.int8)
        self._cpp_tv_tok_ext = (
            np.empty((bc, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16) if self.has_tok_ext else None
        )
        self._cpp_tv_ch_cf = (
            np.empty((bc, CAND_FEAT_COLS_V73), dtype=np.uint16) if self.has_cand_feat else None
        )

    def capture_uniform_cpp_into(
        self,
        pool: Any,
        cohort: int,
        ch_local: np.ndarray,  # [Bc] i32
        hero_mask: np.ndarray | None = None,  # optional [Bc] bool
        *,
        step_seed: int | None = None,
        u4_seat_prof_c: np.ndarray | None = None,  # optional [Bc, 4] i32
        mu_u4_table: np.ndarray | None = None,  # optional [K, 4] f32
    ) -> int:
        """Zero-allocation GIL-released C++ uniform TV capture directly into pending pool.

        Uses 1-copy `TvHostRingBridge.capture_uniform_direct` directly into `_pool_*` slots
        (0 intermediate scratch arrays, 0 NumPy scatters) on native `MahCuTpuPool`, with an
        atomic `-1` free-slot exhaustion grow+rebind retry and automatic legacy fallback for mocks.
        """
        if self.packed_tok_pub and (not bool(getattr(pool, "packed_tok_pub", False))):
            raise ValueError(
                "TerminalVerifiedRing(packed_tok_pub=True).capture_uniform_cpp_into requires a "
                "packed pool (pool.packed_tok_pub=True)"
            )
        if (not self.packed_tok_pub) and bool(getattr(pool, "packed_tok_pub", False)):
            raise ValueError(
                "TerminalVerifiedRing(packed_tok_pub=False).capture_uniform_cpp_into received a "
                "packed pool (pool.packed_tok_pub=True)"
            )
        ch_arg = (
            ch_local
            if (ch_local.dtype == _DTYPE_I32 and ch_local.flags.c_contiguous)
            else np.ascontiguousarray(ch_local, dtype=np.int32)
        )
        hero_arg = (
            hero_mask
            if (hero_mask is None or hero_mask.flags.c_contiguous)
            else np.ascontiguousarray(hero_mask)
        )
        seed_u64 = int(self.rng.integers(0, (1 << 63) - 1)) if step_seed is None else int(step_seed)
        bridge = self._cpp_bridge
        if (
            bridge is not None
            and (
                self._bridge_pool_bound
                if bridge is self._bound_bridge
                else bool(bridge.is_pool_bound)
            )
            and _MahCuTpuPool is not None
            and (type(pool) is _MahCuTpuPool or isinstance(pool, _MahCuTpuPool))
        ):
            if u4_seat_prof_c is not None and mu_u4_table is not None:
                if not self.has_multi_utility:
                    self._enable_multi_utility()
                prof_arg: np.ndarray | None = (
                    u4_seat_prof_c
                    if (u4_seat_prof_c.dtype == _DTYPE_I32 and u4_seat_prof_c.flags.c_contiguous)
                    else np.ascontiguousarray(u4_seat_prof_c, dtype=np.int32)
                )
                mu_arg: np.ndarray | None = (
                    mu_u4_table
                    if (mu_u4_table.dtype == _DTYPE_F32 and mu_u4_table.flags.c_contiguous)
                    else np.ascontiguousarray(mu_u4_table, dtype=np.float32)
                )
            else:
                prof_arg = None
                mu_arg = None
            gid_arr = self._cpp_tv_gid
            slot_arr = self._cpp_tv_slots
            n_sel = int(
                bridge.capture_uniform_direct(
                    pool,
                    cohort,
                    self.c_tv,
                    self.p_calib,
                    self.crn_group,
                    self.L,
                    seed_u64,
                    hero_arg,
                    ch_arg,
                    None,
                    self._free_stack,
                    self._free_top,
                    gid_arr,
                    slot_arr,
                    self.uniform_train,
                    prof_arg,
                    mu_arg,
                    True,
                )
            )
            if n_sel < 0:
                self._grow_pool(max(self.Bc, self.Bc - self._free_top))
                n_sel = int(
                    bridge.capture_uniform_direct(
                        pool,
                        cohort,
                        self.c_tv,
                        self.p_calib,
                        self.crn_group,
                        self.L,
                        seed_u64,
                        hero_arg,
                        ch_arg,
                        None,
                        self._free_stack,
                        self._free_top,
                        gid_arr,
                        slot_arr,
                        self.uniform_train,
                        prof_arg,
                        mu_arg,
                        True,
                    )
                )
                assert n_sel >= 0, (
                    f"capture_uniform_direct retry exhausted free slots "
                    f"(free_top={self._free_top}, Bc={self.Bc})"
                )
            if n_sel <= 0:
                return 0
            self._free_top -= n_sel
            base = cohort * self.Bc
            pend = self._pend_by_lane
            if n_sel == 1:
                pend[base + int(gid_arr.item(0))].append(int(slot_arr.item(0)))
            else:
                gid_item = gid_arr.item
                slot_item = slot_arr.item
                for i in range(n_sel):
                    pend[base + int(gid_item(i))].append(int(slot_item(i)))
            return n_sel

        self._ensure_cpp_tv_scratch()
        assert (
            self._cpp_tv_priv is not None
            and self._cpp_tv_ev is not None
            and self._cpp_tv_el is not None
            and self._cpp_tv_desc is not None
            and self._cpp_tv_seat is not None
        )
        if self.packed_tok_pub:
            assert self._cpp_tv_tok_tile is not None and self._cpp_tv_tok_meta is not None
            n_sel = int(
                pool.select_tv_uniform_into(
                    cohort,
                    self.c_tv,
                    self.p_calib,
                    self.crn_group,
                    self.L,
                    seed_u64,
                    self._cpp_tv_gid,
                    hero_mask=hero_arg,
                    ch_local=ch_arg,
                    out_tok_pub=None,
                    out_priv_extra=self._cpp_tv_priv,
                    out_events=self._cpp_tv_ev,
                    out_event_lens=self._cpp_tv_el,
                    out_ch_desc=self._cpp_tv_desc,
                    out_seat=self._cpp_tv_seat,
                    out_weight=self._cpp_tv_weight,
                    out_tok_ext=self._cpp_tv_tok_ext,
                    out_ch_cand_feat=self._cpp_tv_ch_cf,
                    out_tok_tile_u32=self._cpp_tv_tok_tile,
                    out_tok_meta_u16=self._cpp_tv_tok_meta,
                )
            )
        else:
            assert self._cpp_tv_tok is not None
            n_sel = int(
                pool.select_tv_uniform_into(
                    cohort,
                    self.c_tv,
                    self.p_calib,
                    self.crn_group,
                    self.L,
                    seed_u64,
                    self._cpp_tv_gid,
                    hero_mask=hero_arg,
                    ch_local=ch_arg,
                    out_tok_pub=self._cpp_tv_tok,
                    out_priv_extra=self._cpp_tv_priv,
                    out_events=self._cpp_tv_ev,
                    out_event_lens=self._cpp_tv_el,
                    out_ch_desc=self._cpp_tv_desc,
                    out_seat=self._cpp_tv_seat,
                    out_weight=self._cpp_tv_weight,
                    out_tok_ext=self._cpp_tv_tok_ext,
                    out_ch_cand_feat=self._cpp_tv_ch_cf,
                )
            )
        if n_sel <= 0:
            return 0
        idx_sub = self._cpp_tv_gid[:n_sel]
        seat_sub = self._cpp_tv_seat[:n_sel]
        u4_act_sub: np.ndarray | None = None
        if (u4_seat_prof_c is not None) and (mu_u4_table is not None):
            tv_prof_act = u4_seat_prof_c[idx_sub, seat_sub.astype(np.int32) & 3]
            u4_act_sub = mu_u4_table[tv_prof_act]
        if self.packed_tok_pub:
            assert self._cpp_tv_tok_tile is not None and self._cpp_tv_tok_meta is not None
            tok_cap_sub: np.ndarray | tuple[np.ndarray, np.ndarray] = (
                self._cpp_tv_tok_tile[:n_sel],
                self._cpp_tv_tok_meta[:n_sel],
            )
        else:
            assert self._cpp_tv_tok is not None
            tok_cap_sub = self._cpp_tv_tok[:n_sel]
        self.store_captured_rows(
            cohort,
            idx_sub,
            tok_cap_sub,
            self._cpp_tv_priv[:n_sel],
            self._cpp_tv_ev[:n_sel],
            self._cpp_tv_el[:n_sel],
            self._cpp_tv_desc[:n_sel],
            seat_sub,
            self._cpp_tv_tok_ext[:n_sel] if self._cpp_tv_tok_ext is not None else None,
            self._cpp_tv_ch_cf[:n_sel] if self._cpp_tv_ch_cf is not None else None,
            u4_act_sub,
        )
        return n_sel

    def submit_capture_uniform_cpp_into(
        self,
        worker: _FastSerialWorker | Any,
        pool: Any,
        cohort: int,
        ch_local: np.ndarray,
        hero_mask: np.ndarray | None = None,
        *,
        step_seed: int | None = None,
        u4_seat_prof_c: np.ndarray | None = None,
        mu_u4_table: np.ndarray | None = None,
    ) -> Any:
        """Submit `capture_uniform_cpp_into` onto a single-thread FIFO TV worker.

        Caller MUST join the returned future before mutating `pool.buffers(cohort)`
        (e.g. before `pool.step_and_encode(cohort, ...)`) or `u4_seat_prof_c`.
        Uses the zero-kwargs positional path on the common non-multi-utility hot loop.
        """
        if step_seed is None and u4_seat_prof_c is None and mu_u4_table is None:
            return worker.submit(self.capture_uniform_cpp_into, pool, cohort, ch_local, hero_mask)
        return worker.submit(
            self.capture_uniform_cpp_into,
            pool,
            cohort,
            ch_local,
            hero_mask,
            step_seed=step_seed,
            u4_seat_prof_c=u4_seat_prof_c,
            mu_u4_table=mu_u4_table,
        )

    def capture_step(
        self,
        cohort: int,
        tok_pub_u16: np.ndarray | tuple[np.ndarray, np.ndarray],  # [Bc, 39, 128] or (tile, meta)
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
        u4_act: np.ndarray | None = None,  # optional [Bc, 4] f32 (multi-utility)
    ) -> None:
        """Horizon-independent stratified Bernoulli capture into zero-cap flat pending pool."""
        if self.packed_tok_pub:
            if not (isinstance(tok_pub_u16, tuple) and len(tok_pub_u16) == 2):
                raise ValueError(
                    "TerminalVerifiedRing(packed_tok_pub=True).capture_step expects "
                    "tok_pub_u16=(tok_tile_u32, tok_meta_u16)"
                )
        elif not isinstance(tok_pub_u16, np.ndarray):
            raise ValueError(
                "TerminalVerifiedRing(packed_tok_pub=False).capture_step expects "
                "an unpacked tok_pub_u16 ndarray"
            )
        idx = self.select_capture_indices(
            cohort, legal_counts, call_opp, riichi_opp, hero_mask=hero_mask
        )
        if idx.size == 0:
            return
        tok_sub: np.ndarray | tuple[np.ndarray, np.ndarray] = (
            (tok_pub_u16[0][idx], tok_pub_u16[1][idx])
            if isinstance(tok_pub_u16, tuple)
            else tok_pub_u16[idx]
        )
        self.store_captured_rows(
            cohort,
            idx,
            tok_sub,
            priv_extra_u16[idx],
            events_u32[idx],
            event_lens[idx],
            chosen_desc_i8[idx],
            actor_seat[idx],
            tok_ext_u16[idx] if tok_ext_u16 is not None else None,
            chosen_cand_feat_u16[idx] if chosen_cand_feat_u16 is not None else None,
            u4_act[idx] if u4_act is not None else None,
        )

    def _write_ring_batch(
        self,
        pool_slots: np.ndarray,
        ranks_per_entry: np.ndarray,
        dst_tok: np.ndarray | tuple[np.ndarray, np.ndarray],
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
        dst_u4_act: np.ndarray | None = None,
        dst_slots: np.ndarray | None = None,
    ) -> tuple[int, int, int]:
        n_all = int(pool_slots.size)
        if n_all == 0:
            return cur_ptr, cur_fill, 0
        bridge = self._cpp_bridge
        if self.packed_tok_pub:
            is_v_ring = (
                isinstance(dst_tok, tuple)
                and len(dst_tok) == 2
                and (dst_tok[0] is self.v_tok_tile)
                and (dst_tok[1] is self.v_tok_meta)
            )
            is_u_ring = (
                isinstance(dst_tok, tuple)
                and len(dst_tok) == 2
                and (dst_tok[0] is self.u_tok_tile)
                and (dst_tok[1] is self.u_tok_meta)
            )
        else:
            is_v_ring = dst_tok is self.v_tok_pub
            is_u_ring = dst_tok is self.u_tok_pub
        if (
            bridge is not None
            and (is_v_ring or is_u_ring)
            and (
                (self._bridge_pool_bound and self._bridge_rings_bound)
                if bridge is self._bound_bridge
                else bool(bridge.is_pool_bound and bridge.is_rings_bound)
            )
        ):
            src_i32 = (
                pool_slots
                if (pool_slots.dtype == _DTYPE_I32 and pool_slots.flags.c_contiguous)
                else np.ascontiguousarray(pool_slots, dtype=np.int32)
            )
            rk4_arg = (
                ranks_per_entry
                if (
                    (ranks_per_entry.dtype == _DTYPE_I8 or ranks_per_entry.dtype == _DTYPE_I32)
                    and ranks_per_entry.flags.c_contiguous
                )
                else np.ascontiguousarray(ranks_per_entry, dtype=np.int8)
            )
            if dst_slots is not None:
                dst_i32 = (
                    dst_slots
                    if (dst_slots.dtype == _DTYPE_I32 and dst_slots.flags.c_contiguous)
                    else np.ascontiguousarray(dst_slots, dtype=np.int32)
                )
                bridge.commit_slots_direct(
                    src_i32,
                    dst_i32,
                    n_all,
                    is_u_ring,
                    rk4_arg,
                    -1,
                )
            else:
                bridge.commit_slots_direct(
                    src_i32,
                    None,
                    n_all,
                    is_u_ring,
                    rk4_arg,
                    cur_ptr,
                )
            new_ptr = (cur_ptr + n_all) % ring_cap
            new_fill = min(cur_fill + n_all, ring_cap)
            return new_ptr, new_fill, n_all
        if dst_slots is not None:
            step_n = self._block_size if self._block_size > 0 else ring_cap
            for chunk_off in range(0, n_all, step_n):
                chunk_end = min(chunk_off + step_n, n_all)
                c_slots = pool_slots[chunk_off:chunk_end]
                c_ranks = ranks_per_entry[chunk_off:chunk_end]
                c_dst = dst_slots[chunk_off:chunk_end]
                n_c = int(c_slots.size)
                seats = (self._pool_seat[c_slots].astype(np.int32)) & 3
                abs_p = (seats[:, None] + self._rel4[None, :]) & 3
                rel_r = np.take_along_axis(c_ranks, abs_p, axis=1)
                rel_oh = self._eye4[rel_r]
                u4_eff: np.ndarray | None = None
                if (
                    self.has_multi_utility
                    and (self._pool_u4_act is not None)
                    and (dst_u4_act is not None)
                ):
                    u4_eff = self._pool_u4_act[c_slots]
                    ret = u4_eff[np.arange(n_c, dtype=np.int32), rel_r[:, 0]].astype(
                        np.float32, copy=False
                    )
                else:
                    ret = self.u4[rel_r[:, 0]]
                if self.packed_tok_pub:
                    assert (
                        isinstance(dst_tok, tuple)
                        and self._pool_tok_tile is not None
                        and self._pool_tok_meta is not None
                    )
                    dst_tok[0][c_dst] = self._pool_tok_tile[c_slots]
                    dst_tok[1][c_dst] = self._pool_tok_meta[c_slots]
                else:
                    assert isinstance(dst_tok, np.ndarray)
                    dst_tok[c_dst] = self._pool_tok_pub[c_slots]
                dst_priv[c_dst] = self._pool_priv_ex[c_slots]
                dst_ev[c_dst] = self._pool_events[c_slots]
                dst_evl[c_dst] = self._pool_ev_lens[c_slots]
                dst_desc[c_dst] = self._pool_ch_desc[c_slots]
                dst_ret[c_dst] = ret
                dst_rk4[c_dst] = rel_oh
                if self.has_tok_ext:
                    assert dst_tok_ext is not None and self._pool_tok_ext is not None
                    dst_tok_ext[c_dst] = self._pool_tok_ext[c_slots]
                if self.has_cand_feat:
                    assert dst_ch_cf is not None and self._pool_ch_cf is not None
                    dst_ch_cf[c_dst] = self._pool_ch_cf[c_slots]
                if u4_eff is not None and dst_u4_act is not None:
                    dst_u4_act[c_dst] = u4_eff
            new_ptr = (cur_ptr + n_all) % ring_cap
            new_fill = min(cur_fill + n_all, ring_cap)
            return new_ptr, new_fill, n_all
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
        u4_eff: np.ndarray | None = None
        if self.has_multi_utility and (self._pool_u4_act is not None) and (dst_u4_act is not None):
            u4_eff = self._pool_u4_act[eff_slots]
            ret = u4_eff[np.arange(n_eff, dtype=np.int32), rel_r[:, 0]].astype(
                np.float32, copy=False
            )
        else:
            ret = self.u4[rel_r[:, 0]]

        if wp_eff + n_eff <= ring_cap:
            sl = slice(wp_eff, wp_eff + n_eff)
            if self.packed_tok_pub:
                assert (
                    isinstance(dst_tok, tuple)
                    and self._pool_tok_tile is not None
                    and self._pool_tok_meta is not None
                )
                dst_tok[0][sl] = self._pool_tok_tile[eff_slots]
                dst_tok[1][sl] = self._pool_tok_meta[eff_slots]
            else:
                assert isinstance(dst_tok, np.ndarray)
                dst_tok[sl] = self._pool_tok_pub[eff_slots]
            dst_priv[sl] = self._pool_priv_ex[eff_slots]
            dst_ev[sl] = self._pool_events[eff_slots]
            dst_evl[sl] = self._pool_ev_lens[eff_slots]
            dst_desc[sl] = self._pool_ch_desc[eff_slots]
            dst_ret[sl] = ret
            dst_rk4[sl] = rel_oh
            if self.has_tok_ext:
                assert dst_tok_ext is not None and self._pool_tok_ext is not None
                dst_tok_ext[sl] = self._pool_tok_ext[eff_slots]
            if self.has_cand_feat:
                assert dst_ch_cf is not None and self._pool_ch_cf is not None
                dst_ch_cf[sl] = self._pool_ch_cf[eff_slots]
            if u4_eff is not None and dst_u4_act is not None:
                dst_u4_act[sl] = u4_eff
        else:
            n1 = ring_cap - wp_eff
            n2 = n_eff - n1
            f1, f2 = eff_slots[:n1], eff_slots[n1:]
            s1, s2 = slice(wp_eff, ring_cap), slice(0, n2)
            if self.packed_tok_pub:
                assert (
                    isinstance(dst_tok, tuple)
                    and self._pool_tok_tile is not None
                    and self._pool_tok_meta is not None
                )
                dst_tok[0][s1] = self._pool_tok_tile[f1]
                dst_tok[1][s1] = self._pool_tok_meta[f1]
                dst_tok[0][s2] = self._pool_tok_tile[f2]
                dst_tok[1][s2] = self._pool_tok_meta[f2]
            else:
                assert isinstance(dst_tok, np.ndarray)
                dst_tok[s1] = self._pool_tok_pub[f1]
                dst_tok[s2] = self._pool_tok_pub[f2]
            dst_priv[s1] = self._pool_priv_ex[f1]
            dst_ev[s1] = self._pool_events[f1]
            dst_evl[s1] = self._pool_ev_lens[f1]
            dst_desc[s1] = self._pool_ch_desc[f1]
            dst_ret[s1] = ret[:n1]
            dst_rk4[s1] = rel_oh[:n1]

            dst_priv[s2] = self._pool_priv_ex[f2]
            dst_ev[s2] = self._pool_events[f2]
            dst_evl[s2] = self._pool_ev_lens[f2]
            dst_desc[s2] = self._pool_ch_desc[f2]
            dst_ret[s2] = ret[n1:]
            dst_rk4[s2] = rel_oh[n1:]
            if self.has_tok_ext:
                assert dst_tok_ext is not None and self._pool_tok_ext is not None
                dst_tok_ext[s1] = self._pool_tok_ext[f1]
                dst_tok_ext[s2] = self._pool_tok_ext[f2]
            if self.has_cand_feat:
                assert dst_ch_cf is not None and self._pool_ch_cf is not None
                dst_ch_cf[s1] = self._pool_ch_cf[f1]
                dst_ch_cf[s2] = self._pool_ch_cf[f2]
            if u4_eff is not None and dst_u4_act is not None:
                dst_u4_act[s1] = u4_eff[:n1]
                dst_u4_act[s2] = u4_eff[n1:]

        new_ptr = (cur_ptr + n_all) % ring_cap
        new_fill = min(cur_fill + n_all, ring_cap)
        return new_ptr, new_fill, n_all

    def commit_terminals(self, cohort: int, term_done: np.ndarray, term_rank4: np.ndarray) -> int:
        """Stamp exact terminal 4-seat ranks onto all pending snapshots of finished hanchans."""
        done_local = np.flatnonzero(term_done)
        n_done = done_local.size
        if n_done == 0:
            return 0
        base = cohort * self.Bc
        pend = self._pend_by_lane
        done_item = done_local.item

        active_g: list[int] | None = None
        if n_done == 1:
            g0 = int(done_item(0))
            if not pend[base + g0]:
                return 0
            active_g = [g0]
        else:
            for i in range(n_done):
                g_i = int(done_item(i))
                if pend[base + g_i]:
                    if active_g is None:
                        active_g = [g_i]
                    else:
                        active_g.append(g_i)
            if active_g is None:
                return 0

        ho_mask = self._heldout_mask_cohort(cohort)
        ho_item = ho_mask.item
        n_ho = 0
        n_tr = 0
        for g_loc in active_g:
            n_l = len(pend[base + g_loc])
            if ho_item(g_loc):
                n_ho += n_l
            else:
                n_tr += n_l
        max_need = max(n_ho, n_tr)
        if max_need > self._commit_buf_cap:
            self._ensure_commit_buf_cap(max_need)

        tr_slots_buf = self._commit_tr_slots
        tr_rk4_buf = self._commit_tr_rk4
        ho_slots_buf = self._commit_ho_slots
        ho_rk4_buf = self._commit_ho_rk4
        free_stack = self._free_stack
        free_top = self._free_top
        rk_item = term_rank4.item
        ho_off = 0
        tr_off = 0

        for g_loc in active_g:
            lane_slots = pend[base + g_loc]
            n_l = len(lane_slots)
            r0 = max(0, min(3, int(rk_item(g_loc, 0))))
            r1 = max(0, min(3, int(rk_item(g_loc, 1))))
            r2 = max(0, min(3, int(rk_item(g_loc, 2))))
            r3 = max(0, min(3, int(rk_item(g_loc, 3))))
            if ho_item(g_loc):
                end_h = ho_off + n_l
                if n_l == 1:
                    sl0 = lane_slots[0]
                    ho_slots_buf[ho_off] = sl0
                    free_stack[free_top] = sl0
                    ho_rk4_buf[ho_off, 0] = r0
                    ho_rk4_buf[ho_off, 1] = r1
                    ho_rk4_buf[ho_off, 2] = r2
                    ho_rk4_buf[ho_off, 3] = r3
                else:
                    ho_slots_buf[ho_off:end_h] = lane_slots
                    free_stack[free_top : free_top + n_l] = ho_slots_buf[ho_off:end_h]
                    ho_rk4_buf[ho_off:end_h, 0] = r0
                    ho_rk4_buf[ho_off:end_h, 1] = r1
                    ho_rk4_buf[ho_off:end_h, 2] = r2
                    ho_rk4_buf[ho_off:end_h, 3] = r3
                ho_off = end_h
            else:
                end_t = tr_off + n_l
                if n_l == 1:
                    sl0 = lane_slots[0]
                    tr_slots_buf[tr_off] = sl0
                    free_stack[free_top] = sl0
                    tr_rk4_buf[tr_off, 0] = r0
                    tr_rk4_buf[tr_off, 1] = r1
                    tr_rk4_buf[tr_off, 2] = r2
                    tr_rk4_buf[tr_off, 3] = r3
                else:
                    tr_slots_buf[tr_off:end_t] = lane_slots
                    free_stack[free_top : free_top + n_l] = tr_slots_buf[tr_off:end_t]
                    tr_rk4_buf[tr_off:end_t, 0] = r0
                    tr_rk4_buf[tr_off:end_t, 1] = r1
                    tr_rk4_buf[tr_off:end_t, 2] = r2
                    tr_rk4_buf[tr_off:end_t, 3] = r3
                tr_off = end_t
            free_top += n_l
            lane_slots.clear()
        self._free_top = free_top

        committed = 0
        if ho_off > 0:
            u_dst_tok: np.ndarray | tuple[np.ndarray, np.ndarray] = (
                (self.u_tok_tile, self.u_tok_meta)  # type: ignore[assignment]
                if self.packed_tok_pub
                else self.u_tok_pub
            )
            self.u_ptr, self.u_fill, n_u = self._write_ring_batch(
                ho_slots_buf[:ho_off],
                ho_rk4_buf[:ho_off],
                u_dst_tok,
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
                self.u_u4_act,
            )
            self.u_committed_total += n_u
            committed += n_u

        if tr_off > 0:
            wp_before = self.v_ptr
            v_dst_tok: np.ndarray | tuple[np.ndarray, np.ndarray] = (
                (self.v_tok_tile, self.v_tok_meta)  # type: ignore[assignment]
                if self.packed_tok_pub
                else self.v_tok_pub
            )
            v_dst_slots: np.ndarray | None = (
                self._alloc_v_dst_slots(tr_off) if self._block_size == 64 else None
            )
            self.v_ptr, self.v_fill, n_v = self._write_ring_batch(
                tr_slots_buf[:tr_off],
                tr_rk4_buf[:tr_off],
                v_dst_tok,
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
                self.v_u4_act,
                dst_slots=v_dst_slots,
            )
            if self._block_size == 64:
                self.v_ptr = (
                    int(self._v_blk_order[self._v_blk_cursor]) * 64 + self._v_blk_off
                ) % self.cap
            else:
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
                    "v_priv_ex": self.v_priv_ex[:vf],
                    "v_events": self.v_events[:vf],
                    "v_ev_lens": self.v_ev_lens[:vf],
                    "v_ch_desc": self.v_ch_desc[:vf],
                    "v_ret": self.v_ret[:vf],
                    "v_rk4": self.v_rk4[:vf],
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
                            int(self.packed_tok_pub),
                        ],
                        dtype=np.int64,
                    ),
                }
                if self.packed_tok_pub:
                    assert (
                        self.v_tok_tile is not None
                        and self.v_tok_meta is not None
                        and self.u_tok_tile is not None
                        and self.u_tok_meta is not None
                    )
                    save_kw["v_tok_tile"] = self.v_tok_tile[:vf]
                    save_kw["v_tok_meta"] = self.v_tok_meta[:vf]
                    save_kw["u_tok_tile"] = self.u_tok_tile[:uf]
                    save_kw["u_tok_meta"] = self.u_tok_meta[:uf]
                else:
                    save_kw["v_tok_pub"] = self.v_tok_pub[:vf]
                    save_kw["u_tok_pub"] = self.u_tok_pub[:uf]
                if self.has_tok_ext:
                    assert self.v_tok_ext is not None and self.u_tok_ext is not None
                    save_kw["v_tok_ext"] = self.v_tok_ext[:vf]
                    save_kw["u_tok_ext"] = self.u_tok_ext[:uf]
                if self.has_cand_feat:
                    assert self.v_ch_cf is not None and self.u_ch_cf is not None
                    save_kw["v_ch_cf"] = self.v_ch_cf[:vf]
                    save_kw["u_ch_cf"] = self.u_ch_cf[:uf]
                if self.has_multi_utility:
                    assert self.v_u4_act is not None and self.u_u4_act is not None
                    save_kw["v_u4_act"] = self.v_u4_act[:vf]
                    save_kw["u_u4_act"] = self.u_u4_act[:uf]
                if self._block_size == 64:
                    save_kw["v_blk_order"] = self._v_blk_order
                    save_kw["v_blk_state"] = np.array(
                        [self._v_blk_cursor, self._v_blk_off], dtype=np.int64
                    )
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

    def _reset_rings_on_load_fail(self) -> None:
        """Reset host/device ring state and block-shuffle metadata cleanly on incompatible load."""
        self.v_fill = 0
        self.v_ptr = 0
        self.u_fill = 0
        self.u_ptr = 0
        self._dev_cache = None
        self._v_dirty_count = 0
        self._v_dirty_start = 0
        self._v_dirty_blocks.clear()
        if self._block_size == 64:
            self._v_blk_order = np.arange(self._n_v_blocks, dtype=np.int32)
            self._v_blk_cursor = 0
            self._v_blk_off = 0
            self._v_blk_is_shuffled = False

    def load_state_npz(self, path: str | Any) -> bool:
        """Restore verified `train_ring (v_*)` & `calib_ring (u_*)` after preemption.

        Guards cleanly against wire-width upgrades (e.g. legacy `[39, 96]` / `[39, 8]` ->
        `[39, 112]` / `[39, 16]`): resets rings cleanly and returns False instead of crashing
        or contaminating new-wire critic batches with zero-padded stale features.
        """
        with np.load(str(path), allow_pickle=False) as z:
            meta = z["meta"]
            saved_packed = (
                bool(int(meta[8]))
                if len(meta) >= 9
                else (("v_tok_tile" in z.files) or ("u_tok_tile" in z.files))
            )
            if saved_packed != self.packed_tok_pub:
                print(
                    f"[TV-RING WARN] Skipping incompatible {path} "
                    f"(saved packed_tok_pub={saved_packed} != expected {self.packed_tok_pub}); "
                    "resetting TV rings cleanly.",
                    flush=True,
                )
                self._reset_rings_on_load_fail()
                return False
            vf = min(int(meta[0]), self.cap, int(z["v_ret"].shape[0]))
            uf = min(int(meta[3]), self.unif_cap, int(z["u_ret"].shape[0]))
            exp_checks: list[tuple[str, tuple[int, ...], bool]] = [
                ("v_priv_ex", self.v_priv_ex.shape[1:], vf > 0),
                ("v_events", self.v_events.shape[1:], vf > 0),
                ("v_ch_desc", self.v_ch_desc.shape[1:], vf > 0),
                ("v_rk4", self.v_rk4.shape[1:], vf > 0),
                ("u_priv_ex", self.u_priv_ex.shape[1:], uf > 0),
                ("u_events", self.u_events.shape[1:], uf > 0),
                ("u_ch_desc", self.u_ch_desc.shape[1:], uf > 0),
                ("u_rk4", self.u_rk4.shape[1:], uf > 0),
            ]
            if self.packed_tok_pub:
                assert (
                    self.v_tok_tile is not None
                    and self.v_tok_meta is not None
                    and self.u_tok_tile is not None
                    and self.u_tok_meta is not None
                )
                exp_checks.extend(
                    [
                        ("v_tok_tile", self.v_tok_tile.shape[1:], vf > 0),
                        ("v_tok_meta", self.v_tok_meta.shape[1:], vf > 0),
                        ("u_tok_tile", self.u_tok_tile.shape[1:], uf > 0),
                        ("u_tok_meta", self.u_tok_meta.shape[1:], uf > 0),
                    ]
                )
            else:
                exp_checks.extend(
                    [
                        ("v_tok_pub", self.v_tok_pub.shape[1:], vf > 0),
                        ("u_tok_pub", self.u_tok_pub.shape[1:], uf > 0),
                    ]
                )
            if self.has_tok_ext:
                assert self.v_tok_ext is not None and self.u_tok_ext is not None
                exp_checks.extend(
                    [
                        ("v_tok_ext", self.v_tok_ext.shape[1:], vf > 0),
                        ("u_tok_ext", self.u_tok_ext.shape[1:], uf > 0),
                    ]
                )
            if self.has_cand_feat:
                assert self.v_ch_cf is not None and self.u_ch_cf is not None
                exp_checks.extend(
                    [
                        ("v_ch_cf", self.v_ch_cf.shape[1:], vf > 0),
                        ("u_ch_cf", self.u_ch_cf.shape[1:], uf > 0),
                    ]
                )
            has_saved_v_u4 = "v_u4_act" in z.files
            has_saved_u_u4 = "u_u4_act" in z.files
            if has_saved_v_u4 and vf > 0:
                exp_checks.append(("v_u4_act", (4,), True))
            if has_saved_u_u4 and uf > 0:
                exp_checks.append(("u_u4_act", (4,), True))
            for key_name, exp_tail, need_check in exp_checks:
                if not need_check:
                    continue
                if key_name not in z.files:
                    print(
                        f"[TV-RING WARN] Skipping incompatible {path} (missing {key_name!r} "
                        f"for wire_version={self.wire_version}); resetting TV rings cleanly.",
                        flush=True,
                    )
                    self._reset_rings_on_load_fail()
                    return False
                got_tail = tuple(int(d) for d in z[key_name].shape[1:])
                if got_tail != exp_tail:
                    print(
                        f"[TV-RING WARN] Skipping incompatible {path} ({key_name} tail "
                        f"{got_tail} != expected {exp_tail}, e.g. 96->112 or v6->v7 wire upgrade); "
                        "resetting TV rings cleanly.",
                        flush=True,
                    )
                    self._reset_rings_on_load_fail()
                    return False
            if (has_saved_v_u4 or has_saved_u_u4) and (not self.has_multi_utility):
                self._enable_multi_utility()
            u4_f32 = np.asarray(self.u4, dtype=np.float32).reshape(4)
            repriced_v = 0
            repriced_u = 0
            if vf > 0:
                if self.packed_tok_pub:
                    assert self.v_tok_tile is not None and self.v_tok_meta is not None
                    self.v_tok_tile[:vf] = z["v_tok_tile"][:vf]
                    self.v_tok_meta[:vf] = z["v_tok_meta"][:vf]
                else:
                    self.v_tok_pub[:vf] = z["v_tok_pub"][:vf]
                self.v_priv_ex[:vf] = z["v_priv_ex"][:vf]
                self.v_events[:vf] = z["v_events"][:vf]
                self.v_ev_lens[:vf] = z["v_ev_lens"][:vf]
                self.v_ch_desc[:vf] = z["v_ch_desc"][:vf]
                self.v_ret[:vf] = z["v_ret"][:vf]
                self.v_rk4[:vf] = z["v_rk4"][:vf]
                if self.has_tok_ext:
                    assert self.v_tok_ext is not None
                    self.v_tok_ext[:vf] = z["v_tok_ext"][:vf]
                if self.has_cand_feat:
                    assert self.v_ch_cf is not None
                    self.v_ch_cf[:vf] = z["v_ch_cf"][:vf]
                if self.has_multi_utility:
                    assert self.v_u4_act is not None
                    if has_saved_v_u4:
                        self.v_u4_act[:vf] = np.asarray(z["v_u4_act"][:vf], dtype=np.float32)
                    else:
                        self.v_u4_act[:vf] = u4_f32[None, :]
                v_rk0 = self.v_rk4[:vf, 0, :]
                v_valid = np.all(np.isfinite(v_rk0), axis=-1) & (
                    np.abs(v_rk0.sum(axis=-1) - np.float32(1.0)) < np.float32(1e-3)
                )
                if bool(np.any(v_valid)):
                    if has_saved_v_u4 and self.v_u4_act is not None:
                        new_v_ret = np.sum(v_rk0 * self.v_u4_act[:vf], axis=-1).astype(np.float32)
                    else:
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
                if self.packed_tok_pub:
                    assert self.u_tok_tile is not None and self.u_tok_meta is not None
                    self.u_tok_tile[:uf] = z["u_tok_tile"][:uf]
                    self.u_tok_meta[:uf] = z["u_tok_meta"][:uf]
                else:
                    self.u_tok_pub[:uf] = z["u_tok_pub"][:uf]
                self.u_priv_ex[:uf] = z["u_priv_ex"][:uf]
                self.u_events[:uf] = z["u_events"][:uf]
                self.u_ev_lens[:uf] = z["u_ev_lens"][:uf]
                self.u_ch_desc[:uf] = z["u_ch_desc"][:uf]
                self.u_ret[:uf] = z["u_ret"][:uf]
                self.u_rk4[:uf] = z["u_rk4"][:uf]
                if self.has_tok_ext:
                    assert self.u_tok_ext is not None
                    self.u_tok_ext[:uf] = z["u_tok_ext"][:uf]
                if self.has_cand_feat:
                    assert self.u_ch_cf is not None
                    self.u_ch_cf[:uf] = z["u_ch_cf"][:uf]
                if self.has_multi_utility:
                    assert self.u_u4_act is not None
                    if has_saved_u_u4:
                        self.u_u4_act[:uf] = np.asarray(z["u_u4_act"][:uf], dtype=np.float32)
                    else:
                        self.u_u4_act[:uf] = u4_f32[None, :]
                u_rk0 = self.u_rk4[:uf, 0, :]
                u_valid = np.all(np.isfinite(u_rk0), axis=-1) & (
                    np.abs(u_rk0.sum(axis=-1) - np.float32(1.0)) < np.float32(1e-3)
                )
                if bool(np.any(u_valid)):
                    if has_saved_u_u4 and self.u_u4_act is not None:
                        new_u_ret = np.sum(u_rk0 * self.u_u4_act[:uf], axis=-1).astype(np.float32)
                    else:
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
            if self._block_size == 64:
                self._v_dirty_blocks.clear()
                if (
                    "v_blk_order" in z.files
                    and z["v_blk_order"].shape == (self._n_v_blocks,)
                    and "v_blk_state" in z.files
                    and z["v_blk_state"].size >= 2
                ):
                    self._v_blk_order = np.asarray(z["v_blk_order"], dtype=np.int32).copy()
                    self._v_blk_cursor = int(z["v_blk_state"][0]) % self._n_v_blocks
                    self._v_blk_off = int(z["v_blk_state"][1]) % 64
                    self._v_blk_is_shuffled = not bool(
                        np.array_equal(
                            self._v_blk_order, np.arange(self._n_v_blocks, dtype=np.int32)
                        )
                    )
                else:
                    self._v_blk_order = np.arange(self._n_v_blocks, dtype=np.int32)
                    self._v_blk_cursor = (self.v_ptr // 64) % self._n_v_blocks
                    self._v_blk_off = self.v_ptr % 64
                    self._v_blk_is_shuffled = False
                    n_full_blks = vf // 64
                    if n_full_blks >= 2:
                        perm_b = self._slot_rng.permutation(n_full_blks)
                        n_shuf = n_full_blks * 64

                        def _shuf_v_arr(arr: np.ndarray) -> None:
                            tail = arr.shape[1:]
                            arr[:n_shuf] = (
                                arr[:n_shuf]
                                .reshape((n_full_blks, 64) + tail)[perm_b]
                                .reshape((n_shuf,) + tail)
                            )

                        if self.packed_tok_pub:
                            assert self.v_tok_tile is not None and self.v_tok_meta is not None
                            _shuf_v_arr(self.v_tok_tile)
                            _shuf_v_arr(self.v_tok_meta)
                        else:
                            _shuf_v_arr(self.v_tok_pub)
                        for v_arr in (
                            self.v_priv_ex,
                            self.v_events,
                            self.v_ev_lens,
                            self.v_ch_desc,
                            self.v_ret,
                            self.v_rk4,
                        ):
                            _shuf_v_arr(v_arr)
                        if self.has_tok_ext and self.v_tok_ext is not None:
                            _shuf_v_arr(self.v_tok_ext)
                        if self.has_cand_feat and self.v_ch_cf is not None:
                            _shuf_v_arr(self.v_ch_cf)
                        if self.has_multi_utility and self.v_u4_act is not None:
                            _shuf_v_arr(self.v_u4_act)
                        if vf >= self.cap:
                            self._v_blk_order = self._slot_rng.permutation(self._n_v_blocks).astype(
                                np.int32
                            )
                            self._v_blk_cursor = 0
                            self._v_blk_off = 0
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
        u4_act_arr: np.ndarray | None = None,
    ) -> tuple[jax.Array, ...]:
        if self.packed_tok_pub:
            raise ValueError(
                "TerminalVerifiedRing(packed_tok_pub=True) requires split-stem helpers "
                "(sample_train_batch_split / sample_uniform_eval_batch_split / sync_verified_to_device)"
            )
        items: tuple[np.ndarray, ...] = (
            tok_pub_arr[idx],
            priv_ex_arr[idx],
            ev_arr[idx],
            evl_arr[idx],
            desc_arr[idx],
            ret_arr[idx],
            rk4_arr[idx],
        )
        has_ext_item = self.has_tok_ext and tok_ext_arr is not None
        has_cf_item = self.has_cand_feat and ch_cf_arr is not None
        if has_ext_item:
            assert tok_ext_arr is not None
            items = items + (tok_ext_arr[idx],)
        if has_cf_item:
            assert ch_cf_arr is not None
            items = items + (ch_cf_arr[idx],)
        has_u4_item = self.has_multi_utility and u4_act_arr is not None
        if has_u4_item:
            assert u4_act_arr is not None
            items = items + (u4_act_arr[idx],)
        d = jax.device_put(items, device)
        tok_priv = jnp.concatenate(
            [
                jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
                jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
            ],
            axis=-1,
        )
        out: tuple[jax.Array, ...] = (tok_priv, d[2], d[3], d[4], d[5], d[6])
        pos = 7
        if has_ext_item:
            out = out + (jax.lax.bitcast_convert_type(d[pos], jnp.bfloat16),)
            pos += 1
        if has_cf_item:
            out = out + (jax.lax.bitcast_convert_type(d[pos], jnp.bfloat16),)
            pos += 1
        if has_u4_item:
            out = out + (d[pos],)
        return out

    def _put_indices_split(
        self,
        idx: np.ndarray,
        tok_pub_arr: np.ndarray | tuple[np.ndarray, np.ndarray],
        priv_ex_arr: np.ndarray,
        ev_arr: np.ndarray,
        evl_arr: np.ndarray,
        desc_arr: np.ndarray,
        ret_arr: np.ndarray,
        rk4_arr: np.ndarray,
        device: jax.Device,
        tok_ext_arr: np.ndarray | None = None,
        ch_cf_arr: np.ndarray | None = None,
        u4_act_arr: np.ndarray | None = None,
    ) -> tuple[jax.Array, ...]:
        """Transfer split-stem (tok_pub_bf16 | (tok_tile_u32, tok_meta_bf16), priv_ex_bf16, ...) directly."""
        if self.packed_tok_pub:
            assert isinstance(tok_pub_arr, tuple) and len(tok_pub_arr) == 2
            items: tuple[np.ndarray, ...] = (
                tok_pub_arr[0][idx],
                tok_pub_arr[1][idx].view(_BF16_NP_DTYPE),
                priv_ex_arr[idx].view(_BF16_NP_DTYPE),
                ev_arr[idx],
                evl_arr[idx],
                desc_arr[idx],
                ret_arr[idx],
                rk4_arr[idx],
            )
        else:
            assert isinstance(tok_pub_arr, np.ndarray)
            items = (
                tok_pub_arr[idx].view(_BF16_NP_DTYPE),
                priv_ex_arr[idx].view(_BF16_NP_DTYPE),
                ev_arr[idx],
                evl_arr[idx],
                desc_arr[idx],
                ret_arr[idx],
                rk4_arr[idx],
            )
        if self.has_tok_ext and tok_ext_arr is not None:
            items = items + (tok_ext_arr[idx].view(_BF16_NP_DTYPE),)
        if self.has_cand_feat and ch_cf_arr is not None:
            items = items + (ch_cf_arr[idx].view(_BF16_NP_DTYPE),)
        if self.has_multi_utility and u4_act_arr is not None:
            items = items + (u4_act_arr[idx],)
        return fast_put_tuple(items, device)

    def sync_verified_to_device(self, device: jax.Device) -> tuple[jax.Array, ...]:
        """Keep fixed-shape `[cap, ...]` verified training ring (`v_*` ONLY) resident in TPU HBM.

        Uses fixed-chunk (`min(512, cap)`, ~4.3 MB/gen) donated in-place `dynamic_update_slice_in_dim`
        so XLA never recompiles as `v_fill` grows and only newly committed training entries traverse
        PCIe. Held-out calibration ring `u_*` is never mixed into `_dev_cache`.
        """
        is_cpu = device.platform == "cpu"

        def _put_safe(vals: tuple[Any, ...]) -> tuple[jax.Array, ...]:
            return fast_put_tuple(vals, device, is_cpu=is_cpu)

        if (self._block_size == 64) and (self._v_dirty_count > 0) and (not self._v_dirty_blocks):
            start_d = int(self._v_dirty_start) % self.cap
            cnt_d = min(int(self._v_dirty_count), self.cap)
            spans_compat: tuple[tuple[int, int], ...] = (
                ((start_d, start_d + cnt_d),)
                if (start_d + cnt_d <= self.cap)
                else ((start_d, self.cap), (0, (start_d + cnt_d) - self.cap))
            )
            for s_lo, s_hi in spans_compat:
                for b_id in range(s_lo // 64, (s_hi + 63) // 64):
                    self._v_dirty_blocks.add(b_id)

        need_full = (
            self._dev_cache is None
            or self._dev_cache_device != device
            or self._v_dirty_count >= self.cap
            or (self._block_size == 64 and len(self._v_dirty_blocks) >= self._n_v_blocks)
        )
        if need_full:
            if self.packed_tok_pub:
                assert self.v_tok_tile is not None and self.v_tok_meta is not None
                full_vals: tuple[Any, ...] = (
                    self.v_tok_tile,
                    self.v_tok_meta.view(_BF16_NP_DTYPE),
                    self.v_priv_ex.view(_BF16_NP_DTYPE),
                    self.v_events,
                    self.v_ev_lens,
                    self.v_ch_desc,
                    self.v_ret,
                    self.v_rk4,
                )
            else:
                full_vals = (
                    self.v_tok_pub.view(_BF16_NP_DTYPE),
                    self.v_priv_ex.view(_BF16_NP_DTYPE),
                    self.v_events,
                    self.v_ev_lens,
                    self.v_ch_desc,
                    self.v_ret,
                    self.v_rk4,
                )
            if self.has_tok_ext:
                assert self.v_tok_ext is not None
                full_vals = full_vals + (self.v_tok_ext.view(_BF16_NP_DTYPE),)
            if self.has_cand_feat:
                assert self.v_ch_cf is not None
                full_vals = full_vals + (self.v_ch_cf.view(_BF16_NP_DTYPE),)
            if self.has_multi_utility:
                assert self.v_u4_act is not None
                full_vals = full_vals + (self.v_u4_act,)
            d = _put_safe(full_vals)
            self._dev_cache = tuple(d)
            self._dev_cache_ver = self.v_committed_total
            self._dev_cache_device = device
            self._v_dirty_blocks.clear()
            self._v_dirty_count = 0
            self._v_dirty_start = self.v_ptr
            self._sync_full_count += 1
            return self._dev_cache

        if (
            (not self._v_dirty_blocks)
            and self._v_dirty_count == 0
            and self._dev_cache_ver == self.v_committed_total
        ):
            cur_dev = self._dev_cache
            assert cur_dev is not None
            return cur_dev

        # Delta sync ONLY newly committed training blocks in fixed `chunk`-sized slices (0 recompiles!)
        chunk = self._sync_chunk
        ring = self._dev_cache
        assert ring is not None
        base_fields = 8 if self.packed_tok_pub else 7
        n_fields = (
            base_fields
            + int(self.has_tok_ext)
            + int(self.has_cand_feat)
            + int(self.has_multi_utility)
        )
        upd_jit = (
            _tv_ring_update_chunk_packed_jit if self.packed_tok_pub else _tv_ring_update_chunk_jit
        )

        def _push_chunk_at(p: int) -> None:
            nonlocal ring
            sl = slice(p, p + chunk)
            if self.packed_tok_pub:
                assert self.v_tok_tile is not None and self.v_tok_meta is not None
                chunk_vals: tuple[Any, ...] = (
                    self.v_tok_tile[sl],
                    self.v_tok_meta[sl],
                    self.v_priv_ex[sl],
                    self.v_events[sl],
                    self.v_ev_lens[sl],
                    self.v_ch_desc[sl],
                    self.v_ret[sl],
                    self.v_rk4[sl],
                )
            else:
                chunk_vals = (
                    self.v_tok_pub[sl],
                    self.v_priv_ex[sl],
                    self.v_events[sl],
                    self.v_ev_lens[sl],
                    self.v_ch_desc[sl],
                    self.v_ret[sl],
                    self.v_rk4[sl],
                )
            if self.has_tok_ext:
                assert self.v_tok_ext is not None
                chunk_vals = chunk_vals + (self.v_tok_ext[sl],)
            if self.has_cand_feat:
                assert self.v_ch_cf is not None
                chunk_vals = chunk_vals + (self.v_ch_cf[sl],)
            if self.has_multi_utility:
                assert self.v_u4_act is not None
                chunk_vals = chunk_vals + (self.v_u4_act[sl],)
            c_raw_p = _put_safe(chunk_vals + (np.int32(p),))
            ring = upd_jit(ring, c_raw_p[:n_fields], c_raw_p[n_fields])
            self._sync_delta_chunks += 1

        if self._block_size == 64:
            for b_id in sorted(self._v_dirty_blocks):
                _push_chunk_at(b_id * 64)
            self._v_dirty_blocks.clear()
        else:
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
            for s_lo, s_hi in spans:
                cur = s_lo
                while cur < s_hi:
                    p = min(cur, self.cap - chunk)
                    _push_chunk_at(p)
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
            self.v_u4_act,
        )

    def sample_train_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem (tok_pub_bf16 | (tok_tile_u32, tok_meta_bf16), priv_ex_bf16, ...) training batch."""
        idx = self.rng.integers(0, self.v_fill, size=batch_size)
        v_tok: np.ndarray | tuple[np.ndarray, np.ndarray] = (
            (self.v_tok_tile, self.v_tok_meta)  # type: ignore[assignment]
            if self.packed_tok_pub
            else self.v_tok_pub
        )
        return self._put_indices_split(
            idx,
            v_tok,
            self.v_priv_ex,
            self.v_events,
            self.v_ev_lens,
            self.v_ch_desc,
            self.v_ret,
            self.v_rk4,
            device,
            self.v_tok_ext,
            self.v_ch_cf,
            self.v_u4_act,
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
            self.u_u4_act,
        )

    def sample_uniform_eval_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem uniform held-out EMA eval batch with zero concat."""
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        u_tok: np.ndarray | tuple[np.ndarray, np.ndarray] = (
            (self.u_tok_tile, self.u_tok_meta)  # type: ignore[assignment]
            if self.packed_tok_pub
            else self.u_tok_pub
        )
        return self._put_indices_split(
            idx,
            u_tok,
            self.u_priv_ex,
            self.u_events,
            self.u_ev_lens,
            self.u_ch_desc,
            self.u_ret,
            self.u_rk4,
            device,
            self.u_tok_ext,
            self.u_ch_cf,
            self.u_u4_act,
        )


def solve_vr2_ridge_corr(
    xtx: np.ndarray,
    xty: np.ndarray,
    count: float,
    *,
    max_abs_w: float = 4.0,
    corr_ridge: float = 0.002,
    opp_col_slice: tuple[int, int] | None = None,
    col_bounds: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, float, int]:
    """Scale-invariant FP64 Correlation-Cholesky Ridge solver matching CUDA v72_solve_vr2_ridge_corr.

    Normalizes active columns (`A_ff > 1e-12`) by `d_f = sqrt(A_ff)` so correlation matrix
    `R_ij = A_ij / (d_i * d_j)` has unit diagonal before applying `corr_ridge * I`. Solves
    `(R + corr_ridge * I) y = b / d` via lower-triangular Cholesky with 3-attempt diagonal
    fallback (`0 / 1e-2 / 1e-1`) and unscales `w_f = clamp(y_f / d_f, lo_f, hi_f)`.
    Supports dynamic VR-3 dimensions up to `VR3_MAX_RIDGE_DIM` (64) and `[0.0, 1.0]` trust-region
    clamping on `opp_col_slice` (A6b 4-category opponent CV columns).
    """
    a_mat = np.asarray(xtx, dtype=np.float64)
    b_vec = np.asarray(xty, dtype=np.float64).reshape(-1)
    dim = int(a_mat.shape[0])
    w_out = np.zeros((max(dim, 0),), dtype=np.float32)
    if (
        dim <= 0
        or dim > VR3_MAX_RIDGE_DIM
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
    opp_lo = int(opp_col_slice[0]) if opp_col_slice is not None else -1
    opp_hi = int(opp_col_slice[1]) if opp_col_slice is not None else -1
    l2_sq = 0.0
    for i in range(m):
        col = act[i]
        wi = float(y[i]) / float(d[i])
        if not math.isfinite(wi):
            wi = 0.0
        else:
            if col_bounds is not None and col in col_bounds:
                lo_c, hi_c = col_bounds[col]
            elif opp_lo <= col < opp_hi:
                lo_c, hi_c = 0.0, 1.0
            else:
                lo_c, hi_c = -cap, cap
            if wi > hi_c:
                wi = float(hi_c)
            elif wi < lo_c:
                wi = float(lo_c)
        w_out[col] = np.float32(wi)
        l2_sq += wi * wi
    return w_out, float(math.sqrt(l2_sq)), m


def solve_vr2_ridge_by_profile(
    gram_k: np.ndarray,  # [K, D, D] f64/f32
    rhs_k: np.ndarray,  # [K, D] f64/f32
    counts_k: np.ndarray | Sequence[float] | None = None,
    *,
    max_abs_w: float = 4.0,
    corr_ridge: float = 0.002,
    opp_col_slice: tuple[int, int] | None = None,
    col_bounds: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve per-utility-profile Correlation-Cholesky Ridge over `[K, D, D]` Grams.

    Returns `(w_k [K, D] f32, w_l2_k [K] f64, active_ch_k [K] i32)`.
    """
    g_arr = np.asarray(gram_k, dtype=np.float64)
    r_arr = np.asarray(rhs_k, dtype=np.float64)
    if (
        g_arr.ndim != 3
        or r_arr.ndim != 2
        or g_arr.shape[0] != r_arr.shape[0]
        or g_arr.shape[1] != g_arr.shape[2]
        or g_arr.shape[1] != r_arr.shape[1]
    ):
        raise ValueError(
            "solve_vr2_ridge_by_profile expected gram_k [K, D, D] and rhs_k [K, D], "
            f"got {g_arr.shape} and {r_arr.shape}"
        )
    k_cnt, dim, _ = g_arr.shape
    if counts_k is None:
        cnt_arr = np.full((k_cnt,), 1000.0, dtype=np.float64)
    else:
        cnt_arr = np.asarray(counts_k, dtype=np.float64).reshape(k_cnt)
    w_k = np.zeros((k_cnt, dim), dtype=np.float32)
    l2_k = np.zeros((k_cnt,), dtype=np.float64)
    act_k = np.zeros((k_cnt,), dtype=np.int32)
    for k_idx in range(k_cnt):
        wk, l2, act = solve_vr2_ridge_corr(
            g_arr[k_idx],
            r_arr[k_idx],
            float(cnt_arr[k_idx]),
            max_abs_w=max_abs_w,
            corr_ridge=corr_ridge,
            opp_col_slice=opp_col_slice,
            col_bounds=col_bounds,
        )
        w_k[k_idx] = wk
        l2_k[k_idx] = l2
        act_k[k_idx] = act
    return w_k, l2_k, act_k


class Vr2AivatEstimator:
    """Running FP64 EMA Gram estimator with strictly lagged VR-2 / VR-3 control-variate weights.

    Exact 1:1 parity with `hydra3_cpp/cuda/v72/runtime/v72_rl_trainer.cu` (`ema_aivat_gram`,
    `v72_solve_vr2_ridge_corr`, `init_w_ch20 = M / (M + 1)`). Supports dynamic `aivat_cols`
    (20 or 28), optional A6b `opp_cv4_cat` (+4 cols clamped to `[0.0, 1.0]`), optional A6c
    `draw_cv37_cols` (+1 or +2 cols), optional post-scan OTB state Gram (`otb_state_dim=11`),
    and split lagged out-of-sample shrinkage (`gamma_chance_lag` vs `gamma_state_lag`).
    Zero extra memory is allocated when VR-3 options are disabled.
    """

    def __init__(
        self,
        *,
        imag_deal_m: int = 4,
        corr_ridge: float = 0.002,
        ema_beta: float = 0.85,
        max_abs_w: float = 4.0,
        dim: int | None = None,
        aivat_cols: int = VR2_AIVAT_CHANNELS,
        opp_cv4_cat: bool = False,
        draw_cv37_cols: int = 0,
        otb_state_dim: int = 0,
        aivat_oos_shrink: bool = False,
    ) -> None:
        self.aivat_cols = int(aivat_cols)
        self.imag_deal_m = max(0, int(imag_deal_m))
        self.opp_cv4_cat = bool(opp_cv4_cat)
        self.draw_cv37_cols = max(0, int(draw_cv37_cols))
        self.otb_state_dim = max(0, int(otb_state_dim))
        self.aivat_oos_shrink = bool(aivat_oos_shrink)
        self.imag_deal_col = self.aivat_cols
        base_dim = self.aivat_cols + 1
        self.opp_col_slice: tuple[int, int] | None = (
            (base_dim, base_dim + 4) if self.opp_cv4_cat else None
        )
        draw_start = base_dim + (4 if self.opp_cv4_cat else 0)
        self.draw_col_slice: tuple[int, int] | None = (
            (draw_start, draw_start + self.draw_cv37_cols) if self.draw_cv37_cols > 0 else None
        )
        auto_dim = draw_start + self.draw_cv37_cols
        self.dim = int(dim) if dim is not None else int(auto_dim)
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
        if self.imag_deal_m > 0 and self.dim > self.imag_deal_col:
            self.w_lag[self.imag_deal_col] = np.float32(self.init_w_ch20)
        self.last_w_l2: float = float(np.linalg.norm(self.w_lag.astype(np.float64)))
        self.last_active_ch: int = 0

        # Post-scan OTB state Gram (allocated ONLY when otb_state_dim > 0)
        self.G_state: np.ndarray | None = (
            np.zeros((self.otb_state_dim, self.otb_state_dim), dtype=np.float64)
            if self.otb_state_dim > 0
            else None
        )
        self.b_state: np.ndarray | None = (
            np.zeros((self.otb_state_dim,), dtype=np.float64) if self.otb_state_dim > 0 else None
        )
        self.w_state_lag: np.ndarray | None = (
            np.zeros((self.otb_state_dim,), dtype=np.float32) if self.otb_state_dim > 0 else None
        )
        self.n_state: float = 0.0
        self.has_state_gram: bool = False
        self.last_w_state_l2: float = 0.0
        self.last_state_active_ch: int = 0

        # Split lagged out-of-sample shrinkage EMAs (gamma_chance under omega, gamma_state under w_OTB)
        self.cov_oos_chance_ema: float = 0.0
        self.var_oos_chance_ema: float = 0.0
        self.has_oos_chance: bool = False
        self.gamma_chance_lag: float = 1.0
        self.cov_oos_state_ema: float = 0.0
        self.var_oos_state_ema: float = 0.0
        self.has_oos_state: bool = False
        self.gamma_state_lag: float = 1.0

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
            opp_col_slice=self.opp_col_slice,
        )
        if (
            self.imag_deal_m > 0
            and self.dim > self.imag_deal_col
            and float(self.G[self.imag_deal_col, self.imag_deal_col]) <= 1.0e-12
        ):
            w_new[self.imag_deal_col] = np.float32(self.init_w_ch20)
            w_l2 = float(np.linalg.norm(w_new.astype(np.float64)))
        self.w_lag = w_new
        self.last_w_l2 = w_l2
        self.last_active_ch = active_ch
        return w_l2, active_ch

    def update_state_from_gram(
        self,
        state_xtx: np.ndarray,
        state_xty: np.ndarray,
        state_count: float,
    ) -> tuple[float, int]:
        """Fold one generation's post-scan OTB state Gram into FP64 EMA and update `w_state_lag`."""
        if (
            self.otb_state_dim <= 0
            or self.G_state is None
            or self.b_state is None
            or self.w_state_lag is None
        ):
            return 0.0, 0
        xtx_64 = np.asarray(state_xtx, dtype=np.float64)
        xty_64 = np.asarray(state_xty, dtype=np.float64).reshape(self.otb_state_dim)
        cnt_f = float(state_count)
        if (
            math.isfinite(cnt_f)
            and cnt_f > 0.0
            and bool(np.all(np.isfinite(xtx_64)))
            and bool(np.all(np.isfinite(xty_64)))
        ):
            if not self.has_state_gram:
                self.G_state = xtx_64.copy()
                self.b_state = xty_64.copy()
                self.n_state = cnt_f
                self.has_state_gram = True
            else:
                beta = self.ema_beta
                one_m_b = 1.0 - beta
                self.G_state = beta * self.G_state + one_m_b * xtx_64
                self.b_state = beta * self.b_state + one_m_b * xty_64
                self.n_state = beta * self.n_state + one_m_b * cnt_f

        w_st, l2_st, act_st = solve_vr2_ridge_corr(
            self.G_state,
            self.b_state,
            self.n_state,
            max_abs_w=self.max_abs_w,
            corr_ridge=self.corr_ridge,
        )
        self.w_state_lag = w_st
        self.last_w_state_l2 = l2_st
        self.last_state_active_ch = act_st
        return l2_st, act_st

    def update_oos_shrinkage(
        self,
        cov_chance: float,
        var_chance: float,
        cov_state: float = 0.0,
        var_state: float = 0.0,
    ) -> tuple[float, float]:
        """Update split lagged OOS shrinkage gates (`gamma_chance_lag`, `gamma_state_lag`)."""
        if not self.aivat_oos_shrink:
            self.gamma_chance_lag = 1.0
            self.gamma_state_lag = 1.0
            return self.gamma_chance_lag, self.gamma_state_lag

        beta = self.ema_beta
        one_m_b = 1.0 - beta
        cc = float(cov_chance)
        vc = float(var_chance)
        if math.isfinite(cc) and math.isfinite(vc) and vc > 0.0:
            if not self.has_oos_chance:
                self.cov_oos_chance_ema = cc
                self.var_oos_chance_ema = vc
                self.has_oos_chance = True
            else:
                self.cov_oos_chance_ema = beta * self.cov_oos_chance_ema + one_m_b * cc
                self.var_oos_chance_ema = beta * self.var_oos_chance_ema + one_m_b * vc
            raw_gc = -self.cov_oos_chance_ema / (self.var_oos_chance_ema + 1.0e-8)
            self.gamma_chance_lag = float(min(max(raw_gc, 0.0), 1.0))

        cs = float(cov_state)
        vs = float(var_state)
        if self.otb_state_dim > 0 and math.isfinite(cs) and math.isfinite(vs) and vs > 0.0:
            if not self.has_oos_state:
                self.cov_oos_state_ema = cs
                self.var_oos_state_ema = vs
                self.has_oos_state = True
            else:
                self.cov_oos_state_ema = beta * self.cov_oos_state_ema + one_m_b * cs
                self.var_oos_state_ema = beta * self.var_oos_state_ema + one_m_b * vs
            raw_gs = -self.cov_oos_state_ema / (self.var_oos_state_ema + 1.0e-8)
            self.gamma_state_lag = float(min(max(raw_gs, 0.0), 1.0))
        elif self.otb_state_dim == 0:
            self.gamma_state_lag = 0.0

        return self.gamma_chance_lag, self.gamma_state_lag

    def export_state(self) -> dict[str, Any]:
        """Serialize VR-2/VR-3 estimator state for preemption-proof `resume_bundle`."""
        state: dict[str, Any] = {
            "aivat_G": [[float(v) for v in row] for row in self.G.tolist()],
            "aivat_b": [float(v) for v in self.b.tolist()],
            "aivat_w": [float(v) for v in self.w_lag.tolist()],
            "aivat_n": float(self.n),
            "aivat_has_gram": bool(self.has_gram),
        }
        if (
            self.otb_state_dim > 0
            and self.G_state is not None
            and self.b_state is not None
            and self.w_state_lag is not None
        ):
            state["aivat_G_state"] = [[float(v) for v in row] for row in self.G_state.tolist()]
            state["aivat_b_state"] = [float(v) for v in self.b_state.tolist()]
            state["aivat_w_state"] = [float(v) for v in self.w_state_lag.tolist()]
            state["aivat_n_state"] = float(self.n_state)
            state["aivat_has_state_gram"] = bool(self.has_state_gram)
        if self.aivat_oos_shrink:
            state["aivat_cov_oos_chance_ema"] = float(self.cov_oos_chance_ema)
            state["aivat_var_oos_chance_ema"] = float(self.var_oos_chance_ema)
            state["aivat_has_oos_chance"] = bool(self.has_oos_chance)
            state["aivat_gamma_chance_lag"] = float(self.gamma_chance_lag)
            state["aivat_cov_oos_state_ema"] = float(self.cov_oos_state_ema)
            state["aivat_var_oos_state_ema"] = float(self.var_oos_state_ema)
            state["aivat_has_oos_state"] = bool(self.has_oos_state)
            state["aivat_gamma_state_lag"] = float(self.gamma_state_lag)
        return state

    def restore_state(self, data: dict[str, Any]) -> None:
        """Restore VR-2/VR-3 estimator state from a `resume_bundle` JSON dict."""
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
        if self.otb_state_dim > 0 and self.G_state is not None:
            if "aivat_G_state" in data:
                gs = np.asarray(data["aivat_G_state"], dtype=np.float64)
                if gs.shape == (self.otb_state_dim, self.otb_state_dim):
                    self.G_state = gs.copy()
            if "aivat_b_state" in data:
                bs = np.asarray(data["aivat_b_state"], dtype=np.float64).reshape(-1)
                if bs.shape == (self.otb_state_dim,):
                    self.b_state = bs.copy()
            if "aivat_w_state" in data:
                ws = np.asarray(data["aivat_w_state"], dtype=np.float32).reshape(-1)
                if ws.shape == (self.otb_state_dim,):
                    self.w_state_lag = ws.copy()
            if "aivat_n_state" in data:
                self.n_state = float(data["aivat_n_state"])
            self.has_state_gram = bool(data.get("aivat_has_state_gram", self.n_state > 0.0))
            if self.w_state_lag is not None:
                self.last_w_state_l2 = float(np.linalg.norm(self.w_state_lag.astype(np.float64)))
            self.last_state_active_ch = int(
                np.sum(np.isfinite(np.diag(self.G_state)) & (np.diag(self.G_state) > 1.0e-12))
            )
        if self.aivat_oos_shrink:
            self.cov_oos_chance_ema = float(data.get("aivat_cov_oos_chance_ema", 0.0))
            self.var_oos_chance_ema = float(data.get("aivat_var_oos_chance_ema", 0.0))
            self.has_oos_chance = bool(data.get("aivat_has_oos_chance", False))
            self.gamma_chance_lag = float(data.get("aivat_gamma_chance_lag", 1.0))
            self.cov_oos_state_ema = float(data.get("aivat_cov_oos_state_ema", 0.0))
            self.var_oos_state_ema = float(data.get("aivat_var_oos_state_ema", 0.0))
            self.has_oos_state = bool(data.get("aivat_has_oos_state", False))
            self.gamma_state_lag = float(data.get("aivat_gamma_state_lag", 1.0))


class Vr3HostBuffers:
    """Opt-in host-RAM storage for dynamic AIVAT-20/28, DrawCV-37, and 4-Cat Opp Q-Boost.

    Allocates strictly 0 bytes for every disabled feature (0 overhead on A1c..A5).
    """

    def __init__(
        self,
        num_cohorts: int,
        horizon: int,
        batch_per_cohort: int,
        *,
        enable_aivat: bool = False,
        aivat_cols: int = VR2_AIVAT_CHANNELS,
        enable_draw_cv37: bool = False,
        enable_opp_cv4_cat: bool = False,
    ) -> None:
        self.num_cohorts = int(num_cohorts)
        self.horizon = int(horizon)
        self.batch_per_cohort = int(batch_per_cohort)
        self.enable_aivat = bool(enable_aivat)
        self.aivat_cols = int(aivat_cols)
        if self.enable_aivat and self.aivat_cols not in (
            VR2_AIVAT_CHANNELS,
            VR3_AIVAT_V28_CHANNELS,
        ):
            raise ValueError(
                f"aivat_cols must be 20 or 28 when enable_aivat=True, got {self.aivat_cols}"
            )
        self.enable_draw_cv37 = bool(enable_draw_cv37)
        self.enable_opp_cv4_cat = bool(enable_opp_cv4_cat)

        c, t, bc = self.num_cohorts, self.horizon, self.batch_per_cohort
        self.aivat_delta: np.ndarray | None = (
            np.zeros((c, t, bc, 4, self.aivat_cols), dtype=np.float32)
            if self.enable_aivat
            else None
        )
        self.draw_u37_u8: np.ndarray | None = (
            np.zeros((c, t, bc, 37), dtype=np.uint8) if self.enable_draw_cv37 else None
        )
        self.draw_obs_tile37: np.ndarray | None = (
            np.full((c, t, bc), -1, dtype=np.int8) if self.enable_draw_cv37 else None
        )
        self.draw_is_new: np.ndarray | None = (
            np.zeros((c, t, bc), dtype=np.uint8) if self.enable_draw_cv37 else None
        )
        self.draw_seat: np.ndarray | None = (
            np.zeros((c, t, bc), dtype=np.uint8) if self.enable_draw_cv37 else None
        )
        self.opp_cv4_cat_tb: np.ndarray | None = (
            np.zeros((t, c * bc, 4), dtype=np.float32) if self.enable_opp_cv4_cat else None
        )

    @property
    def allocated_bytes(self) -> int:
        total = 0
        for arr in (
            self.aivat_delta,
            self.draw_u37_u8,
            self.draw_obs_tile37,
            self.draw_is_new,
            self.draw_seat,
            self.opp_cv4_cat_tb,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def copy_step_from_views(self, cohort: int, tick: int, views: Mapping[str, Any]) -> None:
        """Copy one rollout tick's AIVAT (20 or 28 cols) and optional DrawCV-37 fields in-place."""
        if self.aivat_delta is not None:
            key = (
                "aivat_delta28" if self.aivat_cols == VR3_AIVAT_V28_CHANNELS else "aivat_step_delta"
            )
            src = views.get(key)
            if src is None and key == "aivat_delta28":
                src = views.get("aivat_step_delta")
            if src is not None:
                np.copyto(self.aivat_delta[cohort, tick], src)
        if self.enable_draw_cv37:
            assert (
                self.draw_u37_u8 is not None
                and self.draw_obs_tile37 is not None
                and self.draw_is_new is not None
                and self.draw_seat is not None
            )
            if "draw_u37_u8" in views:
                np.copyto(self.draw_u37_u8[cohort, tick], views["draw_u37_u8"])
            if "draw_obs_tile37" in views:
                np.copyto(self.draw_obs_tile37[cohort, tick], views["draw_obs_tile37"])
            if "draw_is_new" in views:
                np.copyto(self.draw_is_new[cohort, tick], views["draw_is_new"])
            if "draw_seat" in views:
                np.copyto(self.draw_seat[cohort, tick], views["draw_seat"])

    def merged_draw_cv37_tb(self) -> dict[str, np.ndarray] | None:
        """Return `[T, C*Bc, ...]` views of DrawCV-37 arrays (or None when disabled)."""
        if not self.enable_draw_cv37:
            return None
        assert (
            self.draw_u37_u8 is not None
            and self.draw_obs_tile37 is not None
            and self.draw_is_new is not None
            and self.draw_seat is not None
        )
        t = self.horizon
        b_tot = self.num_cohorts * self.batch_per_cohort
        return {
            "draw_u37_u8": np.swapaxes(self.draw_u37_u8, 0, 1).reshape(t, b_tot, 37),
            "draw_obs_tile37": np.swapaxes(self.draw_obs_tile37, 0, 1).reshape(t, b_tot),
            "draw_is_new": np.swapaxes(self.draw_is_new, 0, 1).reshape(t, b_tot),
            "draw_seat": np.swapaxes(self.draw_seat, 0, 1).reshape(t, b_tot),
        }


class AbcDistillBuffers:
    """Opt-in compact BF16 storage for ABC-1b (`Q_pub_rank4`) and ABC-2 (`ActorVH` soft distill).

    Allocates strictly 0 bytes when both `enable_qpub=False` and `enable_vh_blend=False`
    (0 overhead on A1c..A5). At 65,536 decisions: `priv_q_rank4_probs` = 16.0 MiB BF16
    (or 0.5 MiB for `taken_only`), `priv_v_rank4_probs` = 2.0 MiB BF16,
    `priv_v_hlg_probs` = 2.625 MiB BF16.
    """

    def __init__(
        self,
        num_groups: int,
        batch_micro: int,
        *,
        enable_qpub: bool = False,
        qpub_mode: str = "beh_p0",
        enable_vh_blend: bool = False,
    ) -> None:
        self.num_groups = int(num_groups)
        self.batch_micro = int(batch_micro)
        self.enable_qpub = bool(enable_qpub)
        self.qpub_mode = str(qpub_mode).strip().lower()
        self.enable_vh_blend = bool(enable_vh_blend)

        g, bm = self.num_groups, self.batch_micro
        if self.enable_qpub:
            if self.qpub_mode == "taken_only":
                self.priv_q_rank4_probs: np.ndarray | None = np.zeros(
                    (g, bm, 4), dtype=_BF16_NP_DTYPE
                )
            else:
                self.priv_q_rank4_probs = np.zeros((g, bm, 32, 4), dtype=_BF16_NP_DTYPE)
        else:
            self.priv_q_rank4_probs = None

        if self.enable_vh_blend:
            self.priv_v_rank4_probs: np.ndarray | None = np.zeros(
                (g, bm, 4, 4), dtype=_BF16_NP_DTYPE
            )
            self.priv_v_hlg_probs: np.ndarray | None = np.zeros((g, bm, 21), dtype=_BF16_NP_DTYPE)
        else:
            self.priv_v_rank4_probs = None
            self.priv_v_hlg_probs = None

    @property
    def allocated_bytes(self) -> int:
        total = 0
        for arr in (
            self.priv_q_rank4_probs,
            self.priv_v_rank4_probs,
            self.priv_v_hlg_probs,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def store_group(
        self,
        group_idx: int,
        *,
        priv_q_rank4_probs: np.ndarray | None = None,
        priv_v_rank4_probs: np.ndarray | None = None,
        priv_v_hlg_probs: np.ndarray | None = None,
    ) -> None:
        """Write one microbatch group's detached `privq_ema` teacher distributions in BF16."""
        if self.priv_q_rank4_probs is not None and priv_q_rank4_probs is not None:
            self.priv_q_rank4_probs[group_idx] = np.asarray(
                priv_q_rank4_probs, dtype=_BF16_NP_DTYPE
            )
        if self.priv_v_rank4_probs is not None and priv_v_rank4_probs is not None:
            self.priv_v_rank4_probs[group_idx] = np.asarray(
                priv_v_rank4_probs, dtype=_BF16_NP_DTYPE
            )
        if self.priv_v_hlg_probs is not None and priv_v_hlg_probs is not None:
            self.priv_v_hlg_probs[group_idx] = np.asarray(priv_v_hlg_probs, dtype=_BF16_NP_DTYPE)

    def to_device(
        self, device: jax.Device
    ) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
        """Transfer active BF16 distillation buffers to `device` (None for disabled fields)."""
        pq = (
            jax.device_put(self.priv_q_rank4_probs, device)
            if self.priv_q_rank4_probs is not None
            else None
        )
        pv = (
            jax.device_put(self.priv_v_rank4_probs, device)
            if self.priv_v_rank4_probs is not None
            else None
        )
        ph = (
            jax.device_put(self.priv_v_hlg_probs, device)
            if self.priv_v_hlg_probs is not None
            else None
        )
        return pq, pv, ph
