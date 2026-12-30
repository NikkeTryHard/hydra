"""TPU host-side device put, worker, layout, and chunk-update helpers."""

from __future__ import annotations

import atexit
import contextlib
import queue
import threading
import weakref
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental.layout import Format, Layout

if TYPE_CHECKING:
    from .tv_ring_init import TerminalVerifiedRing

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

_MahCuTpuPool: Any = getattr(_mext, "MahCuTpuPool", None) if _mext is not None else None
_TvHostRingBridge: Any = getattr(_mext, "TvHostRingBridge", None) if _mext is not None else None

_DEFAULT_REPLAY_MAX_HBM_BYTES: int = 12 * 1024**3  # 12 GiB safety guard on 31.25 GiB v6e HBM
_SLAB_UPDATE_JIT_CACHE: dict[Any, Any] = {}
_TV_RING_BATCH_JIT_CACHE: dict[Any, Any] = {}
_PIN_TOK3D_JIT_CACHE: dict[Any, Any] = {}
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


def _is_cpu_device_or_sharding(device: Any) -> bool:
    if hasattr(device, "platform"):
        return bool(device.platform == "cpu")
    mesh = getattr(device, "mesh", None)
    abs_dev = getattr(mesh, "abstract_device", None) if mesh is not None else None
    if abs_dev is not None and hasattr(abs_dev, "platform"):
        return bool(abs_dev.platform == "cpu")
    return _fallback_is_cpu(device)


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


def tpu_tok_bf16_3d_format(device: jax.Device | jax.sharding.Sharding) -> Format:
    """Row-major `{2,1,0:T(8,128)(2,1)}` Format for 3D `[cap, 39, 128]` bf16 TV ring slabs."""
    sh = (
        device
        if isinstance(device, jax.sharding.Sharding)
        else jax.sharding.SingleDeviceSharding(device)
    )
    return Format(Layout(major_to_minor=(0, 1, 2), tiling=((8, 128), (2, 1))), sh)


def tpu_tok16_bf16_format(device: jax.Device | jax.sharding.Sharding) -> Format:
    """Zero-bloat `{1,3,2,0:T(8,128)(2,1)}` Format for 4D `[G, B, D, 16]` bf16 slabs."""
    sh = (
        device
        if isinstance(device, jax.sharding.Sharding)
        else jax.sharding.SingleDeviceSharding(device)
    )
    return Format(Layout(major_to_minor=(0, 2, 3, 1), tiling=((8, 128), (2, 1))), sh)


def tpu_u32_3d_format(device: jax.Device | jax.sharding.Sharding) -> Format:
    """Row-major `{2,1,0:T(8,128)}` Format for 3D `[G, B, D]` u32 slabs (0-copy axis-0 slice)."""
    sh = (
        device
        if isinstance(device, jax.sharding.Sharding)
        else jax.sharding.SingleDeviceSharding(device)
    )
    return Format(Layout(major_to_minor=(0, 1, 2), tiling=((8, 128),)), sh)


def tpu_desc_bk_i8_format(device: jax.Device | jax.sharding.Sharding) -> Format:
    """Zero-pad `{1,3,2,0:T(8,128)(4,1)}` Format for 4D `[G, B, 32, 16]` i8 `desc_bk` slabs."""
    sh = (
        device
        if isinstance(device, jax.sharding.Sharding)
        else jax.sharding.SingleDeviceSharding(device)
    )
    return Format(Layout(major_to_minor=(0, 2, 3, 1), tiling=((8, 128), (4, 1))), sh)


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


def get_pin_tok_3d_jit(device: jax.Device | jax.sharding.Sharding) -> Any:
    """Return cached JIT pinning 3D `[cap, 39, 128]` bf16 TV ring to `{2,1,0:T(8,128)(2,1)}`."""
    hit = _PIN_TOK3D_JIT_CACHE.get(device)
    if hit is not None:
        return hit
    out_fmt = None if _is_cpu_device_or_sharding(device) else tpu_tok_bf16_3d_format(device)

    @jax.jit(out_shardings=out_fmt)
    def _pin_tok_3d_jit(x: jax.Array) -> jax.Array:
        return x

    _PIN_TOK3D_JIT_CACHE[device] = _pin_tok_3d_jit
    return _pin_tok_3d_jit


def get_tv_ring_update_blocks_jit(
    device: jax.Device | jax.sharding.Sharding,
    n_fields: int,
    *,
    pin_tok0_3d: bool,
) -> Any:
    """Return cached donated batched block-scatter JIT for 64-row TV ring updates."""
    eff_pin = bool(pin_tok0_3d) and (not _is_cpu_device_or_sharding(device))
    key = (device, int(n_fields), eff_pin)
    hit = _TV_RING_BATCH_JIT_CACHE.get(key)
    if hit is not None:
        return hit
    out_s: Any = (
        (tpu_tok_bf16_3d_format(device),) + (None,) * (int(n_fields) - 1) if eff_pin else None
    )

    @jax.jit(donate_argnums=(0,), out_shardings=out_s)
    def _tv_ring_update_blocks_jit(
        ring: tuple[jax.Array, ...],
        chunks_b: tuple[jax.Array, ...],
        row_starts: jax.Array,
        n_valid: jax.Array,
    ) -> tuple[jax.Array, ...]:
        def _body(i: jax.Array, r_cur: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
            start_row = row_starts[i]
            out_fields: list[jax.Array] = []
            for r, c in zip(r_cur, chunks_b, strict=True):
                blk = lax.dynamic_index_in_dim(c, i, axis=0, keepdims=False)
                if c.dtype == jnp.uint16 and r.dtype == jnp.bfloat16:
                    blk = lax.bitcast_convert_type(blk, jnp.bfloat16)
                out_fields.append(lax.dynamic_update_slice_in_dim(r, blk, start_row, axis=0))
            return tuple(out_fields)

        return lax.fori_loop(jnp.int32(0), n_valid.astype(jnp.int32), _body, ring)

    _TV_RING_BATCH_JIT_CACHE[key] = _tv_ring_update_blocks_jit
    return _tv_ring_update_blocks_jit
