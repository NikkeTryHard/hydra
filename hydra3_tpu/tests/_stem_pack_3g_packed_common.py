from __future__ import annotations

try:
    from _stem_pack_3g_packed_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )
except ModuleNotFoundError:
    from tests._stem_pack_3g_packed_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )


try:
    from _stem_pack_3g_packed_lib import (
        _W1_BINARY_COLS,
        _W2_BINARY_COLS,
        GREEN_FACES,
        S3_NUM_PERMS,
        Any,
        Counter,
        Path,
        V72ModelConfig,
        backbone_forward,
        compose_perm_id,
        contextlib,
        estimate_stem_pack_3g_packed_vmem_mib,
        export,
        forward_model,
        init_model_params,
        invert_perm_id,
        io,
        itertools,
        jax,
        jax_mesh,
        jnp,
        lax,
        make_kernel_ops,
        np,
        os,
        permute_tok_pub,
        permute_tok_pub_packed,
        privq_tql_attn_entropy_probe,
        re,
        sanitize_tok_pub_s3,
        sanitize_tok_pub_s3_packed,
        sp_packed,
        sp_unpacked,
        stem_pack_3g_packed_vmem,
        struct,
        sys,
        time,
        unpack_tok_pub_packed_jax,
    )
except ModuleNotFoundError:
    from tests._stem_pack_3g_packed_lib import (
        _W1_BINARY_COLS,
        _W2_BINARY_COLS,
        GREEN_FACES,
        S3_NUM_PERMS,
        Any,
        Counter,
        Path,
        V72ModelConfig,
        backbone_forward,
        compose_perm_id,
        contextlib,
        estimate_stem_pack_3g_packed_vmem_mib,
        export,
        forward_model,
        init_model_params,
        invert_perm_id,
        io,
        itertools,
        jax,
        jax_mesh,
        jnp,
        lax,
        make_kernel_ops,
        np,
        os,
        permute_tok_pub,
        permute_tok_pub_packed,
        privq_tql_attn_entropy_probe,
        re,
        sanitize_tok_pub_s3,
        sanitize_tok_pub_s3_packed,
        sp_packed,
        sp_unpacked,
        stem_pack_3g_packed_vmem,
        struct,
        sys,
        time,
        unpack_tok_pub_packed_jax,
    )


__all__ = [
    "GREEN_FACES",
    "S3_NUM_PERMS",
    "_ENV_SETUP_DONE",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "_W1_BINARY_COLS",
    "_W2_BINARY_COLS",
    "Any",
    "Counter",
    "Path",
    "V72ModelConfig",
    "_EagerAt",
    "_EagerCopy",
    "_EagerRef",
    "_EagerSem",
    "_bf16_bits",
    "_bf16_u16_to_f32",
    "_extract_padded_block",
    "_f32_to_bf16_u16",
    "_f32_to_u32",
    "_run_with_eager_pallas",
    "backbone_forward",
    "compose_perm_id",
    "contextlib",
    "estimate_stem_pack_3g_packed_vmem_mib",
    "export",
    "forward_model",
    "init_model_params",
    "invert_perm_id",
    "io",
    "itertools",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "make_kernel_ops",
    "np",
    "os",
    "permute_tok_pub",
    "permute_tok_pub_packed",
    "privq_tql_attn_entropy_probe",
    "re",
    "sanitize_tok_pub_s3",
    "sanitize_tok_pub_s3_packed",
    "sp_packed",
    "sp_unpacked",
    "stem_pack_3g_packed_vmem",
    "struct",
    "sys",
    "time",
    "unpack_tok_pub_packed_jax",
]


def _f32_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", np.float32(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    return (u + 0x7FFF + ((u >> 16) & 1)) >> 16


def _bf16_u16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(b) & 0xFFFF) << 16))[0]


def _f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", np.float32(x)))[0]


def _bf16_bits(arr: jax.Array) -> np.ndarray:
    bf = arr if arr.dtype == jnp.bfloat16 else arr.astype(jnp.bfloat16)
    return np.asarray(lax.bitcast_convert_type(bf, jnp.uint16), dtype=np.uint16)


class _EagerRef:
    """Mutable array view mirroring Pallas VMEM/HBM Ref slicing & `.at[idx]` semantics."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    @property
    def dtype(self) -> Any:
        return self._arr.dtype

    @property
    def at(self) -> _EagerAt:
        return _EagerAt(self._arr)

    def __getitem__(self, key: Any) -> jax.Array:
        return jnp.asarray(self._arr[key])

    def __setitem__(self, key: Any, val: Any) -> None:
        self._arr[key] = np.asarray(val, dtype=self._arr.dtype)


class _EagerAt:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __getitem__(self, key: Any) -> _EagerRef:
        return _EagerRef(self._arr[key])


class _EagerCopy:
    def __init__(self, src: _EagerRef, dst: _EagerRef) -> None:
        self._src = src
        self._dst = dst

    def start(self) -> None:
        self._dst._arr[...] = self._src._arr[...]

    def wait(self) -> None:
        return None


class _EagerSem:
    @property
    def at(self) -> _EagerSem:
        return self

    def __getitem__(self, key: Any) -> None:
        return None


def _extract_padded_block(
    arr: np.ndarray, bs: Any, grid_idx: tuple[int, ...]
) -> tuple[np.ndarray, tuple[int | slice, ...], tuple[slice, ...], bool]:
    """Slice a BlockSpec window, zero-padding partial tail blocks to `bs.block_shape`."""
    idxs = bs.index_map(*grid_idx)
    src_slc: list[int | slice] = []
    dst_slc: list[slice] = []
    target_shape: list[int] = []
    needs_pad = False
    for dim_sz, b, ix in zip(arr.shape, bs.block_shape, idxs):
        ix_i = int(ix)
        if b is None:
            src_slc.append(ix_i)
        else:
            b_i = int(b)
            start = ix_i * b_i
            end = min(start + b_i, dim_sz)
            valid = max(end - start, 0)
            src_slc.append(slice(start, end))
            dst_slc.append(slice(0, valid))
            target_shape.append(b_i)
            if valid < b_i:
                needs_pad = True
    src_t = tuple(src_slc)
    if not needs_pad:
        return arr[src_t], src_t, tuple(dst_slc), False
    buf = np.zeros(tuple(target_shape), dtype=arr.dtype)
    if all(s.stop > s.start for s in dst_slc):
        buf[tuple(dst_slc)] = arr[src_t]
    return buf, src_t, tuple(dst_slc), True


def _run_with_eager_pallas(fn: Any, *mods: Any) -> Any:
    """Execute unmodified Pallas kernels eagerly on CPU across one or more kernel modules."""
    target_mods = mods or (sp_packed, sp_unpacked)
    saved = [(m, m.pl, m.pltpu) for m in target_mods]
    orig_pl, orig_pltpu = saved[0][1], saved[0][2]
    cur_pid: list[tuple[int, ...]] = [()]

    class _PLShim:
        BlockSpec = orig_pl.BlockSpec

        @staticmethod
        def program_id(axis: int) -> int:
            return cur_pid[0][axis]

        @staticmethod
        def when(cond: Any):
            def _dec(body: Any) -> None:
                if bool(cond):
                    body()

            return _dec

        @staticmethod
        def pallas_call(
            kernel: Any,
            *,
            out_shape: Any,
            grid: tuple[int, ...],
            in_specs: list[Any],
            out_specs: Any,
            scratch_shapes: tuple[Any, ...] = (),
            **_: Any,
        ):
            out_is_tuple = isinstance(out_shape, tuple)
            out_shapes = out_shape if out_is_tuple else (out_shape,)
            out_specs_t = out_specs if isinstance(out_specs, tuple) else (out_specs,)

            def _call(*args: Any) -> Any:
                in_arrs = [np.array(a, copy=True) for a in args]
                out_arrs = [np.zeros(s.shape, dtype=s.dtype) for s in out_shapes]
                scratches: list[Any] = []
                for sc in scratch_shapes:
                    if getattr(sc, "memory_space", None) == orig_pltpu.VMEM:
                        scratches.append(_EagerRef(np.zeros(sc.shape, dtype=sc.dtype)))
                    else:
                        scratches.append(_EagerSem())
                for g_idx in itertools.product(*(range(g) for g in grid)):
                    cur_pid[0] = g_idx
                    k_args: list[Any] = []
                    out_wb: list[
                        tuple[np.ndarray, np.ndarray, tuple[int | slice, ...], tuple[slice, ...]]
                    ] = []
                    for arr, bs in zip(in_arrs, in_specs):
                        if bs.memory_space == orig_pltpu.HBM:
                            k_args.append(_EagerRef(arr))
                        else:
                            blk, _, _, _ = _extract_padded_block(arr, bs, g_idx)
                            k_args.append(_EagerRef(blk))
                    for arr, bs in zip(out_arrs, out_specs_t):
                        if bs.memory_space == orig_pltpu.HBM:
                            k_args.append(_EagerRef(arr))
                        else:
                            blk, src_t, dst_t, padded = _extract_padded_block(arr, bs, g_idx)
                            k_args.append(_EagerRef(blk))
                            if padded:
                                out_wb.append((arr, blk, src_t, dst_t))
                    k_args.extend(scratches)
                    kernel(*k_args)
                    for arr, blk, src_t, dst_t in out_wb:
                        if all(s.stop > s.start for s in dst_t):
                            arr[src_t] = blk[dst_t]
                res = tuple(jnp.asarray(a) for a in out_arrs)
                return res if out_is_tuple else res[0]

            return _call

    class _PLTPUShim:
        VMEM = orig_pltpu.VMEM
        HBM = orig_pltpu.HBM
        SemaphoreType = orig_pltpu.SemaphoreType
        InterpretParams = orig_pltpu.InterpretParams

        @staticmethod
        def roll(x: jax.Array, shift: int, axis: int) -> jax.Array:
            assert shift >= 0, f"pltpu.roll requires non-negative shift, got {shift}"
            return jnp.roll(x, shift, axis=axis)

        @staticmethod
        def make_async_copy(src: _EagerRef, dst: _EagerRef, _sem: Any) -> _EagerCopy:
            return _EagerCopy(src, dst)

    for m, _, _ in saved:
        m.pl = _PLShim
        m.pltpu = _PLTPUShim
    try:
        return fn()
    finally:
        for m, opl, opltpu in saved:
            m.pl = opl
            m.pltpu = opltpu
