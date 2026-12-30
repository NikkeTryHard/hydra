"""Mortal v4 packed-observation and Pallas/XLA forward dispatch."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.ext.mortal.blocks import (
    _mortal_v4_head_dqn_tiled,
    _precision_spec,
    mortal_v4_head_dqn,
    mortal_v4_stem,
    mortal_v4_trunk_xla,
)
from hydra3_tpu.ext.mortal.weights import (
    MORTAL_CONV_CH,
    MORTAL_IN_CH,
    MORTAL_SEQ_LEN,
    MortalV4Params,
)
from hydra3_tpu.ext.mortal_b54_vmem import (
    MORTAL_PACKED_BIN_BITS,
    MORTAL_PACKED_BIN_CH,
    MORTAL_PACKED_BIN_WORDS,
    MORTAL_PACKED_CONT_CH,
    MORTAL_PACKED_SEGMENTS,
    MortalB54VmemWeights,
    choose_mortal_bt_c,
    mortal_b54_pallas_tiled,
    pack_mortal_stem_split_weights,
)


def _is_tpu_target(arr: jax.Array) -> bool:
    """Return True if `arr` resides on (or is tracing for) a TPU backend."""
    if not isinstance(arr, jax.core.Tracer):
        try:
            devs = arr.devices()
            if devs:
                return next(iter(devs)).platform == "tpu"
        except (AttributeError, RuntimeError):
            pass
    return jax.default_backend() == "tpu"


def _mortal_v4_stem_tiled(
    params: MortalV4Params,
    obs: jax.Array,
    *,
    nlc: bool,
    bt_c: int,
    precision: str,
) -> jax.Array:
    """Run unpacked stem directly into Pallas tiled `[n_tiles, 2, 34 * bt_c, 256]` layout."""
    obs_nlc = obs if nlc else jnp.swapaxes(obs, 1, 2)
    if obs_nlc.ndim != 3 or obs_nlc.shape[1] != MORTAL_SEQ_LEN or obs_nlc.shape[2] != MORTAL_IN_CH:
        expected = (
            f"[B, {MORTAL_SEQ_LEN}, {MORTAL_IN_CH}]"
            if nlc
            else f"[B, {MORTAL_IN_CH}, {MORTAL_SEQ_LEN}]"
        )
        raise ValueError(f"Expected obs shape {expected} (nlc={nlc}), got {obs.shape}")
    B = int(obs_nlc.shape[0])
    n_tiles = B // (2 * bt_c)
    mat_dtype, prec = _precision_spec(precision)
    obs_2d = obs_nlc.astype(mat_dtype).reshape(B * MORTAL_SEQ_LEN, MORTAL_IN_CH)
    w_fused = jnp.transpose(params.stem_w.astype(mat_dtype), (1, 0, 2)).reshape(
        MORTAL_IN_CH, 3 * MORTAL_CONV_CH
    )
    y3 = lax.dot_general(
        obs_2d,
        w_fused,
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    ).reshape(B, MORTAL_SEQ_LEN, 3 * MORTAL_CONV_CH)
    p0 = jnp.pad(y3[:, :-1, 0:MORTAL_CONV_CH], ((0, 0), (1, 0), (0, 0)))
    p1 = y3[:, :, MORTAL_CONV_CH : 2 * MORTAL_CONV_CH]
    p2 = jnp.pad(y3[:, 1:, 2 * MORTAL_CONV_CH : 3 * MORTAL_CONV_CH], ((0, 0), (0, 1), (0, 0)))
    return (
        ((p0 + p1) + p2)
        .reshape(n_tiles, 2, bt_c, MORTAL_SEQ_LEN, MORTAL_CONV_CH)
        .swapaxes(2, 3)
        .reshape(n_tiles, 2, MORTAL_SEQ_LEN * bt_c, MORTAL_CONV_CH)
    )


def mortal_v4_forward(
    params: MortalV4Params,
    obs: jax.Array,
    mask46: jax.Array,
    *,
    nlc: bool = True,
    precision: str = "fp32",
    use_pallas: bool = True,
    vmem_weights: MortalB54VmemWeights | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Mortal v4 forward pass dispatching the 54-block trunk to VMEM Pallas on TPU.

    Dispatches to `mortal_b54_pallas` when `use_pallas=True`, `B % 16 == 0`, and either
    running/tracing on TPU or `interpret=True`. Otherwise executes `mortal_v4_forward_xla`.
    """
    B = int(obs.shape[0])
    run_pallas = use_pallas and ((_is_tpu_target(obs) or interpret) and B % 16 == 0)
    if run_pallas:
        bt_c = choose_mortal_bt_c(B)
        x_tiled = _mortal_v4_stem_tiled(params, obs, nlc=nlc, bt_c=bt_c, precision=precision)
        w_arg = vmem_weights if vmem_weights is not None else params
        y_tiled = mortal_b54_pallas_tiled(
            x_tiled,
            w_arg,
            bt_c=bt_c,
            precision=precision,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        return _mortal_v4_head_dqn_tiled(params, y_tiled, mask46, bt_c=bt_c, precision=precision)
    x = mortal_v4_stem(params, obs, nlc=nlc, precision=precision)
    x = mortal_v4_trunk_xla(params, x, precision=precision)
    return mortal_v4_head_dqn(params, x, mask46, precision=precision)


def _parse_packed_obs_3d(
    obs_bin: jax.Array,
    obs_cont: jax.Array,
) -> tuple[jax.Array, jax.Array, int]:
    """Validate and reshape 1D or 3D `(obs_bin, obs_cont)` into `([B, 34, 30], [B, 34, 81], B)`."""
    bin_stride = MORTAL_SEQ_LEN * MORTAL_PACKED_BIN_WORDS
    cont_stride = MORTAL_SEQ_LEN * MORTAL_PACKED_CONT_CH

    if obs_bin.ndim == 1:
        if obs_bin.shape[0] % bin_stride != 0:
            raise ValueError(
                f"Expected 1D obs_bin length multiple of {bin_stride}, got {obs_bin.shape}"
            )
        b_bin = obs_bin.shape[0] // bin_stride
        obs_bin_3d = obs_bin.reshape(b_bin, MORTAL_SEQ_LEN, MORTAL_PACKED_BIN_WORDS)
    elif obs_bin.ndim == 3:
        if obs_bin.shape[1] != MORTAL_SEQ_LEN or obs_bin.shape[2] != MORTAL_PACKED_BIN_WORDS:
            raise ValueError(
                f"Expected obs_bin shape [B, {MORTAL_SEQ_LEN}, {MORTAL_PACKED_BIN_WORDS}], "
                f"got {obs_bin.shape}"
            )
        obs_bin_3d = obs_bin
    else:
        raise ValueError(f"Expected 1D or 3D obs_bin, got shape {obs_bin.shape}")

    if obs_cont.ndim == 1:
        if obs_cont.shape[0] % cont_stride != 0:
            raise ValueError(
                f"Expected 1D obs_cont length multiple of {cont_stride}, got {obs_cont.shape}"
            )
        b_cont = obs_cont.shape[0] // cont_stride
        obs_cont_3d = obs_cont.reshape(b_cont, MORTAL_SEQ_LEN, MORTAL_PACKED_CONT_CH)
    elif obs_cont.ndim == 3:
        if obs_cont.shape[1] != MORTAL_SEQ_LEN or obs_cont.shape[2] != MORTAL_PACKED_CONT_CH:
            raise ValueError(
                f"Expected obs_cont shape [B, {MORTAL_SEQ_LEN}, {MORTAL_PACKED_CONT_CH}], "
                f"got {obs_cont.shape}"
            )
        obs_cont_3d = obs_cont
    else:
        raise ValueError(f"Expected 1D or 3D obs_cont, got shape {obs_cont.shape}")

    batch = int(obs_bin_3d.shape[0])
    if int(obs_cont_3d.shape[0]) != batch:
        raise ValueError(
            f"Batch size mismatch between obs_bin ({batch}) and obs_cont ({obs_cont_3d.shape[0]})"
        )
    return obs_bin_3d, obs_cont_3d, batch


def unpack_mortal_obs_packed(
    obs_bin: jax.Array,
    obs_cont: jax.Array,
) -> jax.Array:
    """Losslessly unpack bit-packed Mortal observations into canonical NLC `[B, 34, 1012]` FP32.

    Accepts either 3D tensors (`uint32[B, 34, 30]`, `float32[B, 34, 81]`) or 1D zero-transpose
    DMA views (`uint32[B * 34 * 30]`, `float32[B * 34 * 81]`). Reconstructs all 1,012 channels
    with exact `0.000000e+00` diff via pure TPU VPU bit-shifts and 20 contiguous slice concats.
    """
    obs_bin_3d, obs_cont_3d, batch = _parse_packed_obs_3d(obs_bin, obs_cont)
    shifts = jnp.arange(32, dtype=jnp.uint32)
    bits_u32 = (obs_bin_3d.astype(jnp.uint32)[:, :, :, None] >> shifts) & jnp.uint32(1)
    bin_f32 = bits_u32.astype(jnp.float32).reshape(
        batch, MORTAL_SEQ_LEN, MORTAL_PACKED_BIN_WORDS * 32
    )[:, :, :MORTAL_PACKED_BIN_CH]
    cont_f32 = obs_cont_3d.astype(jnp.float32)

    parts = [
        cont_f32[:, :, src_lo:src_hi] if is_cont else bin_f32[:, :, src_lo:src_hi]
        for is_cont, _dst_lo, _dst_hi, src_lo, src_hi in MORTAL_PACKED_SEGMENTS
    ]
    return jnp.concatenate(parts, axis=-1)


def _mortal_v4_stem_packed(
    params: MortalV4Params,
    obs_bin_3d: jax.Array,  # [B, 34, 30] u32
    obs_cont_3d: jax.Array,  # [B, 34, 81] f32
    *,
    precision: str,
    vmem_weights: MortalB54VmemWeights | None = None,
    tiled_bt_c: int | None = None,
    return_3tap_tiled: bool = False,
) -> jax.Array:
    """Zero-concat permuted split-stem directly from packed `(obs_bin, obs_cont)`.

    Unpacks `obs_bin` with minor dim `M = B * 34` (`[30, 32, M] -> [960, M]` bf16: 128-lane
    aligned, zero `32->128` 4x padding bloat, zero 20-way slice, zero `concatenate.1`), runs
    3-pass BF16 binary contraction (`[3, 960, M] @ [3, 960, 768]`, bit-exact 24-bit FP32) +
    81-ch FP32 continuous contraction, and emits either zero-copy `[n_tiles, 2, 34*bt_c, 768]`
    for fused Pallas prologue shift-add (`return_3tap_tiled=True`), `[n_tiles, 2, 34*bt_c, 256]`,
    or canonical `[B, 34, 256]` for XLA scan.
    """
    batch = int(obs_bin_3d.shape[0])
    m_tot = batch * MORTAL_SEQ_LEN
    if vmem_weights is not None:
        w_bin_3 = vmem_weights.stem_w_bin_3
        w_cont = vmem_weights.stem_w_cont
    else:
        w_bin_3, w_cont = pack_mortal_stem_split_weights(params.stem_w)

    if tiled_bt_c is not None:
        n_tiles = batch // (2 * tiled_bt_c)
        # Reorder tiny packed inputs (4.2 MB + 11.3 MB @ B=1024) so stem emits tiled layout directly
        bin_t = (
            obs_bin_3d.astype(jnp.uint32)
            .reshape(n_tiles, 2, tiled_bt_c, MORTAL_SEQ_LEN, MORTAL_PACKED_BIN_WORDS)
            .transpose(4, 0, 1, 3, 2)
            .reshape(MORTAL_PACKED_BIN_WORDS, m_tot)
        )
        cont_2d = (
            obs_cont_3d.reshape(n_tiles, 2, tiled_bt_c, MORTAL_SEQ_LEN, MORTAL_PACKED_CONT_CH)
            .swapaxes(2, 3)
            .reshape(m_tot, MORTAL_PACKED_CONT_CH)
        )
    else:
        n_tiles = 0
        bin_t = jnp.swapaxes(
            obs_bin_3d.astype(jnp.uint32).reshape(m_tot, MORTAL_PACKED_BIN_WORDS), 0, 1
        )
        cont_2d = obs_cont_3d.reshape(m_tot, MORTAL_PACKED_CONT_CH)

    shifts = jnp.arange(32, dtype=jnp.uint32)
    x_bin_t = (
        ((bin_t[:, None, :] >> shifts[None, :, None]) & jnp.uint32(1))
        .reshape(MORTAL_PACKED_BIN_BITS, m_tot)
        .astype(jnp.bfloat16)
    )

    if precision == "fp32":
        # Single fused 3-pass BF16 contraction over K=(3, 960): zero intermediate HBM writes,
        # exact 24-bit FP32 weights ([lo, mid, hi]) x exact {0, 1} bf16 inputs.
        x_bin_3 = jnp.broadcast_to(x_bin_t[None, :, :], (3, MORTAL_PACKED_BIN_BITS, m_tot))
        y_bin = lax.dot_general(
            x_bin_3,
            w_bin_3,
            (((0, 1), (0, 1)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    elif precision == "tf32":
        x_bin_2 = jnp.broadcast_to(x_bin_t[None, :, :], (2, MORTAL_PACKED_BIN_BITS, m_tot))
        y_bin = lax.dot_general(
            x_bin_2,
            w_bin_3[1:3],
            (((0, 1), (0, 1)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    elif precision == "bf16":
        y_bin = lax.dot_general(
            x_bin_t,
            w_bin_3[2],
            (((0,), (0,)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    else:
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'tf32', or 'bf16'")

    mat_dtype, prec = _precision_spec(precision)
    y_cont = lax.dot_general(
        cont_2d.astype(mat_dtype),
        w_cont.astype(mat_dtype),
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    y3_flat = y_bin + y_cont
    if tiled_bt_c is not None:
        m_c = MORTAL_SEQ_LEN * tiled_bt_c
        if return_3tap_tiled:
            # Exact (8, 128)-aligned bitcast: m_c % 8 == 0 and 768 % 128 == 0 (zero HBM copies).
            return y3_flat.reshape(n_tiles, 2, m_c, 3 * MORTAL_CONV_CH)
        y3 = y3_flat.reshape(n_tiles, 2, MORTAL_SEQ_LEN, tiled_bt_c, 3 * MORTAL_CONV_CH)
        p0 = jnp.pad(y3[:, :, :-1, :, 0:MORTAL_CONV_CH], ((0, 0), (0, 0), (1, 0), (0, 0), (0, 0)))
        p1 = y3[:, :, :, :, MORTAL_CONV_CH : 2 * MORTAL_CONV_CH]
        p2 = jnp.pad(
            y3[:, :, 1:, :, 2 * MORTAL_CONV_CH : 3 * MORTAL_CONV_CH],
            ((0, 0), (0, 0), (0, 1), (0, 0), (0, 0)),
        )
        return ((p0 + p1) + p2).reshape(n_tiles, 2, m_c, MORTAL_CONV_CH)
    y3 = y3_flat.reshape(batch, MORTAL_SEQ_LEN, 3 * MORTAL_CONV_CH)
    p0 = jnp.pad(y3[:, :-1, 0:MORTAL_CONV_CH], ((0, 0), (1, 0), (0, 0)))
    p1 = y3[:, :, MORTAL_CONV_CH : 2 * MORTAL_CONV_CH]
    p2 = jnp.pad(y3[:, 1:, 2 * MORTAL_CONV_CH : 3 * MORTAL_CONV_CH], ((0, 0), (0, 1), (0, 0)))
    return (p0 + p1) + p2


def pack_mortal_obs_np(obs_nlc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack canonical NLC `float32[B, 34, 1012]` into lossless `(u32[B, 34, 30], f32[B, 34, 81])`."""
    arr = np.asarray(obs_nlc, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != MORTAL_SEQ_LEN or arr.shape[2] != MORTAL_IN_CH:
        raise ValueError(
            f"Expected obs_nlc shape [B, {MORTAL_SEQ_LEN}, {MORTAL_IN_CH}], got {arr.shape}"
        )
    batch = arr.shape[0]
    bin_parts: list[np.ndarray] = []
    cont_parts: list[np.ndarray] = []
    for is_cont, dst_lo, dst_hi, _src_lo, _src_hi in MORTAL_PACKED_SEGMENTS:
        sl = arr[:, :, dst_lo:dst_hi]
        if is_cont:
            cont_parts.append(sl)
        else:
            bin_parts.append(sl)
    bin_all = np.concatenate(bin_parts, axis=-1)
    cont_all = np.ascontiguousarray(np.concatenate(cont_parts, axis=-1), dtype=np.float32)
    pad_bits = MORTAL_PACKED_BIN_WORDS * 32 - MORTAL_PACKED_BIN_CH
    if pad_bits > 0:
        bin_padded = np.pad(bin_all, ((0, 0), (0, 0), (0, pad_bits)), constant_values=0.0)
    else:
        bin_padded = bin_all
    bits = (bin_padded != 0.0).astype(np.uint32).reshape(batch, MORTAL_SEQ_LEN, -1, 32)
    weights = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, None, None, :]
    obs_bin = np.ascontiguousarray(np.bitwise_or.reduce(bits * weights, axis=-1), dtype=np.uint32)
    return obs_bin, cont_all


def mortal_v4_forward_packed(
    params: MortalV4Params,
    obs_bin: jax.Array,
    obs_cont: jax.Array,
    mask46: jax.Array,
    *,
    precision: str = "fp32",
    use_pallas: bool = True,
    vmem_weights: MortalB54VmemWeights | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Mortal v4 forward pass directly from lossless bit-packed `(obs_bin, obs_cont)`."""
    obs_bin_3d, obs_cont_3d, B = _parse_packed_obs_3d(obs_bin, obs_cont)
    run_pallas = use_pallas and ((_is_tpu_target(obs_bin) or interpret) and B % 16 == 0)
    if run_pallas:
        bt_c = choose_mortal_bt_c(B)
        y3_tiled = _mortal_v4_stem_packed(
            params,
            obs_bin_3d,
            obs_cont_3d,
            precision=precision,
            vmem_weights=vmem_weights,
            tiled_bt_c=bt_c,
            return_3tap_tiled=True,
        )
        w_arg = vmem_weights if vmem_weights is not None else params
        y_tiled = mortal_b54_pallas_tiled(
            y3_tiled,
            w_arg,
            bt_c=bt_c,
            precision=precision,
            stem_3tap=True,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        return _mortal_v4_head_dqn_tiled(params, y_tiled, mask46, bt_c=bt_c, precision=precision)
    x = _mortal_v4_stem_packed(
        params,
        obs_bin_3d,
        obs_cont_3d,
        precision=precision,
        vmem_weights=vmem_weights,
        tiled_bt_c=None,
    )
    x = mortal_v4_trunk_xla(params, x, precision=precision)
    return mortal_v4_head_dqn(params, x, mask46, precision=precision)
