"""Kernel 2 (Wave-7 SOL): VMEM-Fused Full Event-GRU & Upgraded K2_v3 Recurrence.

Wave-7 TPU v6e-1 Trillium hardware upgrades over Wave-5/6 (`K2_v2`):
1. Upgraded K2_v3 Recurrence (`make_event_gru_vmem_tb_op`, `make_event_gru_vmem_op`):
   - Caps batch tile `bt <= 256` (down from `1024`: 4x fewer live VREGs -> zero VMEM spills;
     supports any `B >= 1` via clean zero-len padding).
   - Hoists `dwh = H_prev^T @ dpre_h` out of the 72-step serial loop into 9 chunk-level
     `[128, 8*bt] @ [8*bt, 384]` MXU GEMMs (`[128, 2048] @ [2048, 384]` at `bt=256`).
   - Passes `dh_all_tb` in BF16 (`37.8 MB` vs `75.5 MB` FP32 at `B=2048`).
   - Accumulates `dbx` / `dbh` in registers across each 8-step chunk (8x fewer VMEM RMWs).

2. Wave-7 Fused Full Event-GRU (`make_event_gru_fused_vmem_op`, `event_gru_fused_vmem`):
   - Fuses the ENTIRE Event-GRU front-end into a single VMEM-resident Pallas Mosaic kernel:
     bit-unpack -> 66-row embedding lookup (`oh128 @ emb_128`) -> 2x causal `DWConv1d(k=5)`
     + SiLU in FP32 VREGs -> `wx` -> 72-step GRU -> in-VMEM `3+3+2` packed `[256, 256] @ [256, 128]`
     MXU scatter-mean / scatter-last -> `w_out_proj` (`[B, 39, W]` BF16).
   - Eliminates ~`2.33 GB/step` of intermediate FP32 conv, `oh66`, `xg`, `A_tb`, `M_both_tb`,
     and `eg_tokens` HBM traffic (inference writes ONLY `eg_proj`; training saves ONLY
     `h_all_tb [72, B_pad, 128]` BF16 = `37.8 MB` at `B=2048`, a ~61x HBM reduction).
   - Exact `@jax.custom_vjp` backward computing all 10 `event_gru.*` parameter gradients
     (`emb_table, dw1_w, dw1_b, dw2_w, dw2_b, gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj`)
     with chunk-hoisted `demb`, `dwx`, `dwh`, `dw_out` MXU GEMMs and zero HBM scatter-adds.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.lax as lax
import jax.numpy as jnp

from . import make_tpu_compiler_params, pl, pltpu

_T_TOTAL = 72
_T_CHUNK = 8
_N_CHUNKS = _T_TOTAL // _T_CHUNK  # 9
_EMB_ROWS = 66
_SEQ_LEN = 39
_SEQ_PAD = 40  # 40 % 8 == 0 for native TPU sublane alignment


# ---------------------------------------------------------------------------
# Part A: Upgraded K2_v3 Recurrence (bt <= 256, chunked dwh, BF16 dH)
# ---------------------------------------------------------------------------


def _choose_bt(B: int) -> tuple[int, int]:
    """Choose VREG-safe batch tile `bt <= 256` (multiple of 8) for any `B >= 1`."""
    if B >= 256:
        bt = 256
    elif B >= 128:
        bt = 128
    elif B >= 64:
        bt = 64
    elif B >= 32:
        bt = 32
    else:
        bt = 16
    b_pad = ((B + bt - 1) // bt) * bt
    return bt, b_pad


def _gru_fwd_pallas(
    xg_tb: jax.Array,       # [72, B_pad, 384] bf16
    wh_bf: jax.Array,       # [128, 384] bf16
    bx_8: jax.Array,        # [8, 384] f32
    bh_8: jax.Array,        # [8, 384] f32
    lens_128: jax.Array,    # [B_pad, 128] i32
    *,
    bt: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    B_pad = xg_tb.shape[1]
    n_b = B_pad // bt

    def _kernel(xg_ref, wh_ref, bx_ref, bh_ref, lens_ref, h_out_ref, h_bnd_ref, h_carry):
        ci = pl.program_id(1)

        @pl.when(ci == 0)
        def _zero_h():
            h_carry[...] = jnp.zeros((bt, 128), dtype=jnp.float32)

        wh = wh_ref[...]
        bx_r = bx_ref[:, 0:128]
        bx_z = bx_ref[:, 128:256]
        bx_n = bx_ref[:, 256:384]
        bh_r = bh_ref[:, 0:128]
        bh_z = bh_ref[:, 128:256]
        bh_n = bh_ref[:, 256:384]
        lens_v = lens_ref[...]
        t_base = ci * _T_CHUNK

        h_cur = h_carry[...]
        # Save exact chunk-entry boundary h_{t_base - 1} (eliminates HBM concat in bwd)
        h_bnd_ref[0, :, :] = h_cur.astype(jnp.bfloat16)

        for k in range(_T_CHUNK):
            t_abs = t_base + k
            xg_k = xg_ref[k, :, :].astype(jnp.float32)
            u_k = lax.dot_general(
                h_cur.astype(jnp.bfloat16), wh, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            r_pre = (
                (xg_k[:, 0:128] + u_k[:, 0:128]).reshape(bt // 8, 8, 128)
                + (bx_r + bh_r)[None, :, :]
            ).reshape(bt, 128)
            z_pre = (
                (xg_k[:, 128:256] + u_k[:, 128:256]).reshape(bt // 8, 8, 128)
                + (bx_z + bh_z)[None, :, :]
            ).reshape(bt, 128)
            r = jax.nn.sigmoid(r_pre)
            z = jax.nn.sigmoid(z_pre)

            hn_in = (u_k[:, 256:384].reshape(bt // 8, 8, 128) + bh_n[None, :, :]).reshape(bt, 128)
            n_pre = (
                (xg_k[:, 256:384] + r * hn_in).reshape(bt // 8, 8, 128) + bx_n[None, :, :]
            ).reshape(bt, 128)
            n = jnp.tanh(n_pre)

            h_new = (1.0 - z) * n + z * h_cur
            h_cur = jnp.where(t_abs < lens_v, h_new, 0.0)
            h_out_ref[k, :, :] = h_cur.astype(jnp.bfloat16)

        h_carry[...] = h_cur

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((_T_TOTAL, B_pad, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((_N_CHUNKS, B_pad, 128), jnp.bfloat16),
        ),
        grid=(n_b, _N_CHUNKS),
        in_specs=[
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, ci: (ci, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((bt, 128), lambda bi, ci: (bi, 0)),
        ],
        out_specs=(
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, ci: (ci, bi, 0)),
            pl.BlockSpec((1, bt, 128), lambda bi, ci: (ci, bi, 0)),
        ),
        scratch_shapes=(pltpu.VMEM((bt, 128), jnp.float32),),
        compiler_params=make_tpu_compiler_params(
            ("parallel", "arbitrary"), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(xg_tb, wh_bf, bx_8, bh_8, lens_128)


def _gru_bwd_pallas(
    xg_tb: jax.Array,       # [72, B_pad, 384] bf16
    h_all_tb: jax.Array,    # [72, B_pad, 128] bf16
    h_bnd_tb: jax.Array,    # [9, B_pad, 128] bf16 (exact chunk-entry h_{t_base-1})
    dh_all_tb: jax.Array,   # [72, B_pad, 128] bf16 (Wave-7: 2x smaller HBM traffic vs f32!)
    wh_bf: jax.Array,       # [128, 384] bf16
    bx_8: jax.Array,        # [8, 384] f32
    bh_8: jax.Array,        # [8, 384] f32
    lens_128: jax.Array,    # [B_pad, 128] i32
    *,
    bt: int,
    interpret: bool = False,
):
    B_pad = xg_tb.shape[1]
    n_b = B_pad // bt

    def _bwd_kernel(
        xg_ref, h_ref, hbnd_ref, dh_ref, wh_ref, bx_ref, bh_ref, lens_ref,
        dxg_out, dwh_out, dbx_out, dbh_out,
        dh_next, dwh_acc, dbx_acc, dbh_acc, hprev_buf, dpreh_buf,
    ):
        bi = pl.program_id(0)
        rc = pl.program_id(1)

        @pl.when((bi == 0) & (rc == 0))
        def _init_global():
            dwh_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dbx_acc[...] = jnp.zeros((8, 384), dtype=jnp.float32)
            dbh_acc[...] = jnp.zeros((8, 384), dtype=jnp.float32)

        @pl.when(rc == 0)
        def _init_seq():
            dh_next[...] = jnp.zeros((bt, 128), dtype=jnp.float32)

        wh = wh_ref[...]
        bx_r, bx_z, bx_n = bx_ref[:, 0:128], bx_ref[:, 128:256], bx_ref[:, 256:384]
        bh_r, bh_z, bh_n = bh_ref[:, 0:128], bh_ref[:, 128:256], bh_ref[:, 256:384]
        lens_v = lens_ref[...]
        t_base = (_N_CHUNKS - 1 - rc) * _T_CHUNK

        dh_n = dh_next[...]
        dbx_chunk = jnp.zeros((8, 384), dtype=jnp.float32)
        dbh_chunk = jnp.zeros((8, 384), dtype=jnp.float32)

        for rev_k in range(_T_CHUNK):
            k = _T_CHUNK - 1 - rev_k
            t_abs = t_base + k
            act_m = (t_abs < lens_v).astype(jnp.float32)
            dh_tot = (dh_ref[k, :, :].astype(jnp.float32) + dh_n) * act_m

            # Zero-concat exact h_{t-1}: chunk boundary for k==0, h_ref[k-1] for k>0
            h_prev_bf = hbnd_ref[0, :, :] if k == 0 else h_ref[k - 1, :, :]
            h_prev = h_prev_bf.astype(jnp.float32)
            xg_k = xg_ref[k, :, :].astype(jnp.float32)

            u_k = lax.dot_general(
                h_prev_bf, wh, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            r = jax.nn.sigmoid(
                ((xg_k[:, 0:128] + u_k[:, 0:128]).reshape(bt // 8, 8, 128) + (bx_r + bh_r)[None, :, :]).reshape(bt, 128)
            )
            z = jax.nn.sigmoid(
                ((xg_k[:, 128:256] + u_k[:, 128:256]).reshape(bt // 8, 8, 128) + (bx_z + bh_z)[None, :, :]).reshape(bt, 128)
            )
            hn_in = (u_k[:, 256:384].reshape(bt // 8, 8, 128) + bh_n[None, :, :]).reshape(bt, 128)
            n = jnp.tanh(
                ((xg_k[:, 256:384] + r * hn_in).reshape(bt // 8, 8, 128) + bx_n[None, :, :]).reshape(bt, 128)
            )

            dn_pre = dh_tot * (1.0 - z) * (1.0 - n * n)
            dz_pre = dh_tot * (h_prev - n) * z * (1.0 - z)
            dr_pre = dn_pre * hn_in * r * (1.0 - r)
            dhn_pre = dn_pre * r

            dpre_x = jnp.concatenate([dr_pre, dz_pre, dn_pre], axis=-1)
            dpre_h = jnp.concatenate([dr_pre, dz_pre, dhn_pre], axis=-1)

            dxg_out[k, :, :] = dpre_x.astype(jnp.bfloat16)
            dbx_chunk = dbx_chunk + jnp.sum(dpre_x.reshape(bt // 8, 8, 384), axis=0)
            dbh_chunk = dbh_chunk + jnp.sum(dpre_h.reshape(bt // 8, 8, 384), axis=0)

            dpre_h_bf = dpre_h.astype(jnp.bfloat16)
            # Stage for chunk-hoisted MXU dwh GEMM (9 big GEMMs instead of 72 tiny serial ones)
            hprev_buf[pl.ds(k * bt, bt), :] = h_prev_bf
            dpreh_buf[pl.ds(k * bt, bt), :] = dpre_h_bf

            dh_from_u = lax.dot_general(
                dpre_h_bf, wh, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            dh_n = dh_tot * z + dh_from_u

        dh_next[...] = dh_n
        dbx_acc[...] = dbx_acc[...] + dbx_chunk
        dbh_acc[...] = dbh_acc[...] + dbh_chunk
        # Chunk-level [128, 8*bt] @ [8*bt, 384] MXU GEMM (K = 2048 at bt=256 -> full MXU pipeline!)
        dwh_acc[...] = dwh_acc[...] + lax.dot_general(
            hprev_buf[...], dpreh_buf[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        @pl.when((bi == n_b - 1) & (rc == _N_CHUNKS - 1))
        def _flush():
            dwh_out[...] = dwh_acc[...]
            dbx_out[...] = dbx_acc[...]
            dbh_out[...] = dbh_acc[...]

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((_T_TOTAL, B_pad, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, 384), jnp.float32),
            jax.ShapeDtypeStruct((8, 384), jnp.float32),
            jax.ShapeDtypeStruct((8, 384), jnp.float32),
        ),
        grid=(n_b, _N_CHUNKS),
        in_specs=[
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((1, bt, 128), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((bt, 128), lambda bi, rc: (bi, 0)),
        ],
        out_specs=(
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((bt, 128), jnp.float32),
            pltpu.VMEM((128, 384), jnp.float32),
            pltpu.VMEM((8, 384), jnp.float32),
            pltpu.VMEM((8, 384), jnp.float32),
            pltpu.VMEM((_T_CHUNK * bt, 128), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * bt, 384), jnp.bfloat16),
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary", "arbitrary"), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(xg_tb, h_all_tb, h_bnd_tb, dh_all_tb, wh_bf, bx_8, bh_8, lens_128)


def make_event_gru_vmem_tb_op(*, interpret: bool = False):
    """K2_v3 native time-major [72, B, 384] bf16 -> [72, B, 128] bf16 Event-GRU."""

    @jax.custom_vjp
    def _gru_tb_op(
        xg_tb_in: jax.Array,  # [72, B, 384] bf16
        wh: jax.Array,        # [128, 384] f32/bf16
        bx: jax.Array,        # [384] f32
        bh: jax.Array,        # [384] f32
        lens: jax.Array,      # [B] i32
    ) -> jax.Array:
        T, B, _ = xg_tb_in.shape
        assert T == _T_TOTAL
        bt, b_pad = _choose_bt(B)
        xg_tb = xg_tb_in.astype(jnp.bfloat16)
        l_pad = jnp.clip(lens.astype(jnp.int32), 0, _T_TOTAL)
        if b_pad > B:
            xg_tb = jnp.pad(xg_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0))
            l_pad = jnp.pad(l_pad, (0, b_pad - B))
        lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))
        wh_bf = wh.astype(jnp.bfloat16)
        bx_8 = jnp.broadcast_to(bx.astype(jnp.float32)[None, :], (8, 384))
        bh_8 = jnp.broadcast_to(bh.astype(jnp.float32)[None, :], (8, 384))
        h_tb, _ = _gru_fwd_pallas(xg_tb, wh_bf, bx_8, bh_8, lens_128, bt=bt, interpret=interpret)
        return h_tb[:, :B, :]

    def _fwd(xg_tb_in, wh, bx, bh, lens):
        T, B, _ = xg_tb_in.shape
        assert T == _T_TOTAL
        bt, b_pad = _choose_bt(B)
        xg_tb = xg_tb_in.astype(jnp.bfloat16)
        l_pad = jnp.clip(lens.astype(jnp.int32), 0, _T_TOTAL)
        if b_pad > B:
            xg_tb = jnp.pad(xg_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0))
            l_pad = jnp.pad(l_pad, (0, b_pad - B))
        lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))
        wh_bf = wh.astype(jnp.bfloat16)
        bx_8 = jnp.broadcast_to(bx.astype(jnp.float32)[None, :], (8, 384))
        bh_8 = jnp.broadcast_to(bh.astype(jnp.float32)[None, :], (8, 384))
        h_tb, h_bnd = _gru_fwd_pallas(xg_tb, wh_bf, bx_8, bh_8, lens_128, bt=bt, interpret=interpret)
        dt_carriers = (
            jnp.empty((0,), dtype=xg_tb_in.dtype),
            jnp.empty((0,), dtype=wh.dtype),
            jnp.empty((0,), dtype=bx.dtype),
            jnp.empty((0,), dtype=bh.dtype),
        )
        return h_tb[:, :B, :], (xg_tb, h_tb, h_bnd, wh_bf, bx_8, bh_8, lens_128, dt_carriers)

    def _bwd(res, dh_tb_in):
        xg_tb, h_tb, h_bnd, wh_bf, bx_8, bh_8, lens_128, dt_carriers = res
        dt_xg, dt_wh, dt_bx, dt_bh = dt_carriers
        _, B, _ = dh_tb_in.shape
        bt, b_pad = _choose_bt(B)
        # Wave-7: pass dH in BF16 (37.8 MB vs 75.5 MB FP32 at B=2048)
        dh_tb = dh_tb_in.astype(jnp.bfloat16)
        if b_pad > B:
            dh_tb = jnp.pad(dh_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0))
        dxg_tb, dwh, dbx_8, dbh_8 = _gru_bwd_pallas(
            xg_tb, h_tb, h_bnd, dh_tb, wh_bf, bx_8, bh_8, lens_128, bt=bt, interpret=interpret
        )
        return (
            dxg_tb[:, :B, :].astype(dt_xg.dtype),
            dwh.astype(dt_wh.dtype),
            jnp.sum(dbx_8, axis=0).astype(dt_bx.dtype),
            jnp.sum(dbh_8, axis=0).astype(dt_bh.dtype),
            None,
        )

    _gru_tb_op.defvjp(_fwd, _bwd)
    return _gru_tb_op


def make_event_gru_vmem_op(*, interpret: bool = False):
    """Legacy [B, 72, 384] f32 wrapper preserved for standalone unit tests."""
    tb_op = make_event_gru_vmem_tb_op(interpret=interpret)

    def _gru_op(x_gates, wh, bx, bh, t_active):
        xg_tb = jnp.swapaxes(x_gates.astype(jnp.bfloat16), 0, 1)
        lens = jnp.sum(t_active.astype(jnp.int32), axis=-1)
        h_tb = tb_op(xg_tb, wh, bx, bh, lens)
        return jnp.swapaxes(h_tb.astype(jnp.float32), 0, 1)

    return _gru_op


# ---------------------------------------------------------------------------
# Part B: Wave-7 VMEM-Fused Full Event-GRU (Unpack + Emb + 2x DWConv1d + wx
#         + 72-step GRU + 3+3+2 Packed MXU Scatter-Mean/Last + w_out_proj)
# ---------------------------------------------------------------------------


def _choose_fused_bt(B: int, W: int) -> tuple[int, int]:
    """Choose 128-lane-aligned batch tile `bt in {128, 256}` fitting VMEM comfortably.

    `bt` MUST be a multiple of 128 so `ev_tb = swapaxes(ev_bt, 0, 1)` of shape `(128, bt)`
    is 100% native Mosaic TPU `(8, 128)` tile-aligned for EVERY `B >= 1`.
    For `W <= 384` (14m/18m) and `B >= 256`, uses `bt = 256` (~52 MiB VMEM in backward).
    For larger widths (`W >= 512`) or `B < 256`, uses `bt = 128` (~28 MiB VMEM in backward).
    """
    bt = 256 if (B >= 256 and W <= 384) else 128
    b_pad = ((B + bt - 1) // bt) * bt
    return bt, b_pad


def _unpack_oh128_chunk(pk_8bt: jax.Array, *, mat_dtype: Any = jnp.bfloat16) -> jax.Array:
    """Bit-unpack `[8, bt]` u32 events into `[8*bt, 128]` 6-hot embedding selector.

    Matches `model.py:138-165` (`event_gru_detail.cuh:67-86`) bit-for-bit:
      rows  0..3  : rel_seat (4)
      rows  4..13 : kind     (10, raw_kind > 9 -> 0)
      rows 14..51 : tile37   (38, clamped <= 37)
      rows 52..59 : turn_b   (8)
      rows 60..61 : post_rii (2)
      rows 62..65 : chi_geom (4, kind == 4 verbatim check!)
      rows 66..127: zero-padded for native 128-lane MXU alignment
    """
    u32 = jnp.uint32
    pk = pk_8bt.reshape(-1)
    rel_seat = (pk & u32(3)).astype(jnp.int32)
    raw_kind = ((pk >> u32(2)) & u32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)
    tile37 = jnp.minimum(((pk >> u32(6)) & u32(63)).astype(jnp.int32), 37)
    post_rii = ((pk >> u32(12)) & u32(1)).astype(jnp.int32)
    turn_b = ((pk >> u32(13)) & u32(7)).astype(jnp.int32)
    meld_lo = ((pk >> u32(16)) & u32(63)).astype(jnp.int32)

    face = jnp.where(
        tile37 < 34,
        tile37,
        jnp.where(tile37 == 34, 4, jnp.where(tile37 == 35, 13, jnp.where(tile37 == 36, 22, -1))),
    )
    diff = face - meld_lo
    chi_ok = (kind == 4) & (face >= 0) & (face < 27) & (meld_lo < 27) & (diff >= 0) & (diff <= 2)
    chi_geom = jnp.where(chi_ok, diff + 1, 0)

    ev_valid = kind != 0
    cols = jnp.arange(128, dtype=jnp.int32)[None, :]
    m = (
        (cols == rel_seat[:, None])
        | (cols == (kind + 4)[:, None])
        | (cols == (tile37 + 14)[:, None])
        | (cols == (turn_b + 52)[:, None])
        | (cols == (post_rii + 60)[:, None])
        | (cols == (chi_geom + 62)[:, None])
    ) & ev_valid[:, None]
    return m.astype(mat_dtype)


def _unpack_scatter_meta_8(
    ev8: jax.Array,   # [8, 128] u32
    ln8: jax.Array,   # [8, 128] i32
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack scatter-mean/last metadata (`face`, `seat_tok`, `sc_valid`) for 8 games x 128 cols."""
    u32 = jnp.uint32
    t128 = jnp.arange(128, dtype=jnp.int32)[None, :]
    t_act = (t128 < ln8) & (t128 < _T_TOTAL)
    rel_seat = (ev8 & u32(3)).astype(jnp.int32)
    raw_kind = ((ev8 >> u32(2)) & u32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)
    tile37 = jnp.minimum(((ev8 >> u32(6)) & u32(63)).astype(jnp.int32), 37)
    face = jnp.where(
        tile37 < 34,
        tile37,
        jnp.where(tile37 == 34, 4, jnp.where(tile37 == 35, 13, jnp.where(tile37 == 36, 22, -1))),
    )
    sc_valid = t_act & (kind != 0)
    # DoraReveal (kind == 9) skips seat tokens 34..37!
    seat_tok = jnp.where(kind <= 8, rel_seat + 34, -1)
    return face, seat_tok, sc_valid


def _build_3g_scatter_tables() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Static row/col coordinate tables for 3-game 40-token-stride [256, 256] MXU scatter/gather.

    Row layout (128 rows for mean + 128 rows for last = 256 rows):
      rows  0..38  : game 0 tokens 0..38   (row  39 = zero pad)
      rows 40..78  : game 1 tokens 0..38   (row  79 = zero pad)
      rows 80..118 : game 2 tokens 0..38   (rows 119..127 = zero pad)
    Col layout (256 cols):
      cols   0..71 : game 0 steps 0..71
      cols  72..143: game 1 steps 0..71
      cols 144..215: game 2 steps 0..71
      cols 216..255: zero pad
    """
    r_idx = jnp.arange(128, dtype=jnp.int32)[:, None]
    rg = jnp.where(r_idx < 40, 0, jnp.where(r_idx < 80, 1, jnp.where(r_idx < 120, 2, 3)))
    rtok = jnp.where(r_idx < 40, r_idx, jnp.where(r_idx < 80, r_idx - 40, jnp.where(r_idx < 120, r_idx - 80, 99)))
    # Mark row 39 of each 40-row game slot as pad (token 99 -> never matches)
    rtok = jnp.where(rtok < _SEQ_LEN, rtok, 99)

    c_idx = jnp.arange(256, dtype=jnp.int32)[None, :]
    cg = jnp.where(c_idx < 72, 0, jnp.where(c_idx < 144, 1, jnp.where(c_idx < 216, 2, 3)))
    ctpos = jnp.where(c_idx < 72, c_idx, jnp.where(c_idx < 144, c_idx - 72, jnp.where(c_idx < 216, c_idx - 144, 0)))
    return rg, rtok, cg, ctpos


def _build_a_both_group(
    ids: tuple[int, ...],
    f8: jax.Array,
    seat8: jax.Array,
    scv8: jax.Array,
    rg: jax.Array,
    rtok: jax.Array,
    cg: jax.Array,
    ctpos: jax.Array,
    *,
    mat_dtype: Any = jnp.bfloat16,
    bf16_inv_cnt: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Build exact binary `{0, 1}` `[256, 256]` `[A_sum; A_last]` and FP32 `inv_cnt [128, 1]`.

    Factoring `1 / max(cnt, 1)` out of `M_mean` replaces `[128, 256]` divisions with a single
    `[128, 1]` reciprocal (256x fewer divisions per 3-game block) while keeping binary `{0, 1}`
    MXU weights exact.
    """
    pad_c = 256 - _T_TOTAL * len(ids)
    c_f = jnp.concatenate([f8[i, :_T_TOTAL] for i in ids] + [jnp.full((pad_c,), -1, dtype=jnp.int32)], axis=0)[None, :]
    c_s = jnp.concatenate([seat8[i, :_T_TOTAL] for i in ids] + [jnp.full((pad_c,), -1, dtype=jnp.int32)], axis=0)[None, :]
    c_v = jnp.concatenate([scv8[i, :_T_TOTAL] for i in ids] + [jnp.zeros((pad_c,), dtype=jnp.bool_)], axis=0)[None, :]

    same_g = (rg == cg) & c_v
    hit = ((rtok < 34) & (rtok == c_f)) | ((rtok >= 34) & (rtok < 38) & (rtok == c_s)) | (rtok == 38)
    A = same_g & hit
    cnt = jnp.sum(A.astype(jnp.float32), axis=1, keepdims=True)
    inv_cnt = lax.reciprocal(jnp.maximum(cnt, 1.0))  # [128, 1] f32
    if bf16_inv_cnt and mat_dtype == jnp.bfloat16:
        inv_cnt = inv_cnt.astype(jnp.bfloat16).astype(jnp.float32)
    a_sum = A.astype(mat_dtype)
    t_last = jnp.max(jnp.where(A, ctpos, -1), axis=1, keepdims=True)
    a_last = (A & (ctpos == t_last)).astype(mat_dtype)
    return jnp.concatenate([a_sum, a_last], axis=0), inv_cnt  # [256, 256], [128, 1] f32


def _fused_event_gru_fwd_pallas(
    ev_bt_128: jax.Array,    # [B_pad, 128] u32
    lens_128: jax.Array,     # [B_pad, 128] i32
    emb_128: jax.Array,      # [128, 128] mat_dtype
    dw1_w_5x8: jax.Array,    # [5, 8, 128] f32
    dw1_b_8: jax.Array,      # [8, 128] f32
    dw2_w_5x8: jax.Array,    # [5, 8, 128] f32
    dw2_b_8: jax.Array,      # [8, 128] f32
    wx_m: jax.Array,         # [128, 384] mat_dtype
    wh_m: jax.Array,         # [128, 384] mat_dtype
    bx_8: jax.Array,         # [8, 384] f32
    bh_8: jax.Array,         # [8, 384] f32
    wout_m: jax.Array,       # [W, 256] mat_dtype
    *,
    bt: int,
    emit_h_all: bool,
    fp32_matmul: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
    B_pad = ev_bt_128.shape[0]
    W = wout_m.shape[0]
    n_b = B_pad // bt
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST} if fp32_matmul else {"preferred_element_type": jnp.float32}
    )

    def _fwd_kernel(*refs):
        if emit_h_all:
            (
                ev_ref, lens_ref, emb_ref, dw1w_ref, dw1b_ref, dw2w_ref, dw2b_ref,
                wx_ref, wh_ref, bx_ref, bh_ref, wout_ref,
                out_ref, h_all_out_ref,
                ev_tb_buf, h_buf, x0_hist, c1_hist, h_carry, c2_chunk_buf,
            ) = refs
        else:
            (
                ev_ref, lens_ref, emb_ref, dw1w_ref, dw1b_ref, dw2w_ref, dw2b_ref,
                wx_ref, wh_ref, bx_ref, bh_ref, wout_ref,
                out_ref,
                ev_tb_buf, h_buf, x0_hist, c1_hist, h_carry, c2_chunk_buf,
            ) = refs
            h_all_out_ref = None

        # Transpose events [bt, 128] -> [128, bt] once in VMEM (zero HBM transpose!)
        ev_tb_buf[...] = jnp.swapaxes(ev_ref[...], 0, 1)

        emb_128_v = emb_ref[...]
        w1 = [dw1w_ref[j, :, :] for j in range(5)]
        b1 = dw1b_ref[...]
        w2 = [dw2w_ref[j, :, :] for j in range(5)]
        b2 = dw2b_ref[...]
        wx = wx_ref[...]
        wh = wh_ref[...]
        bx_r, bx_z, bx_n = bx_ref[:, 0:128], bx_ref[:, 128:256], bx_ref[:, 256:384]
        bh_r, bh_z, bh_n = bh_ref[:, 0:128], bh_ref[:, 128:256], bh_ref[:, 256:384]
        wout = wout_ref[...]
        lens_v = lens_ref[...]

        z_bt = jnp.zeros((bt, 128), dtype=jnp.float32)
        for j in range(4):
            x0_hist[j, :, :] = z_bt
            c1_hist[j, :, :] = z_bt
        h_carry[...] = z_bt

        # Phase 1: 9 chunks x 8 steps -> Unpack + Emb + 2x DWConv1d + wx + 72-step GRU
        def _chunk_fwd_body(ci, _):
            t_base = ci * _T_CHUNK
            pk_8bt = ev_tb_buf[pl.ds(t_base, _T_CHUNK), :]            # [8, bt] u32
            oh128 = _unpack_oh128_chunk(pk_8bt, mat_dtype=mat_dtype)  # [8*bt, 128]
            x0_chunk = lax.dot_general(
                oh128, emb_128_v, (((1,), (0,)), ((), ())), **dot_kw
            )  # [8*bt, 128] f32

            x_m4 = x0_hist[0, :, :]
            x_m3 = x0_hist[1, :, :]
            x_m2 = x0_hist[2, :, :]
            x_m1 = x0_hist[3, :, :]
            c1_m4 = c1_hist[0, :, :]
            c1_m3 = c1_hist[1, :, :]
            c1_m2 = c1_hist[2, :, :]
            c1_m1 = c1_hist[3, :, :]

            for k in range(_T_CHUNK):
                t_abs = t_base + k
                x_k = x0_chunk[k * bt : (k + 1) * bt, :]
                p1_k = (
                    b1[None, :, :]
                    + x_m4.reshape(bt // 8, 8, 128) * w1[0][None, :, :]
                    + x_m3.reshape(bt // 8, 8, 128) * w1[1][None, :, :]
                    + x_m2.reshape(bt // 8, 8, 128) * w1[2][None, :, :]
                    + x_m1.reshape(bt // 8, 8, 128) * w1[3][None, :, :]
                    + x_k.reshape(bt // 8, 8, 128) * w1[4][None, :, :]
                ).reshape(bt, 128)
                c1_k = jax.nn.silu(p1_k)

                p2_k = (
                    b2[None, :, :]
                    + c1_m4.reshape(bt // 8, 8, 128) * w2[0][None, :, :]
                    + c1_m3.reshape(bt // 8, 8, 128) * w2[1][None, :, :]
                    + c1_m2.reshape(bt // 8, 8, 128) * w2[2][None, :, :]
                    + c1_m1.reshape(bt // 8, 8, 128) * w2[3][None, :, :]
                    + c1_k.reshape(bt // 8, 8, 128) * w2[4][None, :, :]
                ).reshape(bt, 128)
                c2_k = jnp.where(t_abs < lens_v, jax.nn.silu(p2_k), 0.0)
                c2_chunk_buf[pl.ds(k * bt, bt), :] = c2_k.astype(mat_dtype)

                x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k
                c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k

            x0_hist[0, :, :] = x_m4
            x0_hist[1, :, :] = x_m3
            x0_hist[2, :, :] = x_m2
            x0_hist[3, :, :] = x_m1
            c1_hist[0, :, :] = c1_m4
            c1_hist[1, :, :] = c1_m3
            c1_hist[2, :, :] = c1_m2
            c1_hist[3, :, :] = c1_m1

            # Chunk-level wx GEMM in FP32 accum (stays in VREGs, never touches HBM!)
            xg_chunk = lax.dot_general(
                c2_chunk_buf[...], wx, (((1,), (0,)), ((), ())), **dot_kw
            )  # [8*bt, 384] f32

            h_cur = h_carry[...]
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                xg_k = xg_chunk[k * bt : (k + 1) * bt, :]
                u_k = lax.dot_general(
                    h_cur.astype(mat_dtype), wh, (((1,), (0,)), ((), ())), **dot_kw
                )
                r_pre = (
                    (xg_k[:, 0:128] + u_k[:, 0:128]).reshape(bt // 8, 8, 128)
                    + (bx_r + bh_r)[None, :, :]
                ).reshape(bt, 128)
                z_pre = (
                    (xg_k[:, 128:256] + u_k[:, 128:256]).reshape(bt // 8, 8, 128)
                    + (bx_z + bh_z)[None, :, :]
                ).reshape(bt, 128)
                r = jax.nn.sigmoid(r_pre)
                z = jax.nn.sigmoid(z_pre)

                hn_in = (u_k[:, 256:384].reshape(bt // 8, 8, 128) + bh_n[None, :, :]).reshape(bt, 128)
                n_pre = (
                    (xg_k[:, 256:384] + r * hn_in).reshape(bt // 8, 8, 128) + bx_n[None, :, :]
                ).reshape(bt, 128)
                n = jnp.tanh(n_pre)

                h_new = (1.0 - z) * n + z * h_cur
                h_cur = jnp.where(t_abs < lens_v, h_new, 0.0)
                h_m = h_cur.astype(mat_dtype)
                h_buf[t_abs, :, :] = h_m
                if h_all_out_ref is not None:
                    h_all_out_ref[t_abs, :, :] = h_m

            h_carry[...] = h_cur
            return None

        lax.fori_loop(0, _N_CHUNKS, _chunk_fwd_body, None)

        # Phase 2: In-VMEM 3+3+2 packed [256, 256] @ [256, 128] MXU scatter-mean/last + w_out_proj
        rg, rtok, cg, ctpos = _build_3g_scatter_tables()

        def _scatter_8_body(g, _):
            h8 = jnp.swapaxes(h_buf[:, pl.ds(g * 8, 8), :], 0, 1)  # [8, 72, 128] mat_dtype
            ev8 = ev_ref[pl.ds(g * 8, 8), :]                        # [8, 128] u32
            ln8 = lens_ref[pl.ds(g * 8, 8), :]                      # [8, 128] i32
            f8, seat8, scv8 = _unpack_scatter_meta_8(ev8, ln8)

            def _eg_group(ids: tuple[int, ...]) -> jax.Array:
                ab, inv_cnt = _build_a_both_group(
                    ids, f8, seat8, scv8, rg, rtok, cg, ctpos, mat_dtype=mat_dtype, bf16_inv_cnt=(not fp32_matmul)
                )
                pad_c = 256 - _T_TOTAL * len(ids)
                hp = jnp.concatenate(
                    [h8[i] for i in ids] + [jnp.zeros((pad_c, 128), dtype=mat_dtype)], axis=0
                )
                tb = lax.dot_general(
                    ab, hp, (((1,), (0,)), ((), ())), **dot_kw
                )  # [256, 128] f32
                n_rows = len(ids) * _SEQ_PAD
                tok_m = tb[:n_rows] * inv_cnt[:n_rows]
                tok_l = tb[128 : 128 + n_rows]
                return jnp.concatenate([tok_m, tok_l], axis=-1).astype(mat_dtype)

            eg8 = jnp.concatenate(
                [_eg_group((0, 1, 2)), _eg_group((3, 4, 5)), _eg_group((6, 7))], axis=0
            )  # [320, 256] mat_dtype (8 * 40 rows!)
            proj8 = lax.dot_general(
                eg8, wout, (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)  # [320, W] mat_dtype
            out_ref[pl.ds(g * 8, 8), :, :] = proj8.reshape(8, _SEQ_PAD, W)
            return None

        lax.fori_loop(0, bt // 8, _scatter_8_body, None)

    in_specs = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((128, 128), lambda bi: (0, 0)),
        pl.BlockSpec((5, 8, 128), lambda bi: (0, 0, 0)),
        pl.BlockSpec((8, 128), lambda bi: (0, 0)),
        pl.BlockSpec((5, 8, 128), lambda bi: (0, 0, 0)),
        pl.BlockSpec((8, 128), lambda bi: (0, 0)),
        pl.BlockSpec((128, 384), lambda bi: (0, 0)),
        pl.BlockSpec((128, 384), lambda bi: (0, 0)),
        pl.BlockSpec((8, 384), lambda bi: (0, 0)),
        pl.BlockSpec((8, 384), lambda bi: (0, 0)),
        pl.BlockSpec((W, 256), lambda bi: (0, 0)),
    ]
    if emit_h_all:
        out_shape: Any = (
            jax.ShapeDtypeStruct((B_pad, _SEQ_PAD, W), mat_dtype),
            jax.ShapeDtypeStruct((_T_TOTAL, B_pad, 128), mat_dtype),
        )
        out_specs: Any = (
            pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((_T_TOTAL, bt, 128), lambda bi: (0, bi, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((B_pad, _SEQ_PAD, W), mat_dtype)
        out_specs = pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0))

    scratch = (
        pltpu.VMEM((128, bt), jnp.uint32),
        pltpu.VMEM((_T_TOTAL, bt, 128), mat_dtype),
        pltpu.VMEM((4, bt, 128), jnp.float32),
        pltpu.VMEM((4, bt, 128), jnp.float32),
        pltpu.VMEM((bt, 128), jnp.float32),
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    res = pl.pallas_call(
        _fwd_kernel,
        out_shape=out_shape,
        grid=(n_b,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=96, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(ev_bt_128, lens_128, emb_128, dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8, wx_m, wh_m, bx_8, bh_8, wout_m)
    if emit_h_all:
        return res[0], res[1]
    return res, None


def _fused_event_gru_bwd_pallas(
    ev_bt_128: jax.Array,    # [B_pad, 128] u32
    lens_128: jax.Array,     # [B_pad, 128] i32
    h_all_tb: jax.Array,     # [72, B_pad, 128] mat_dtype
    d_out_pad: jax.Array,    # [B_pad, 40, W] mat_dtype (token 39 and b >= B zeroed!)
    emb_128: jax.Array,      # [128, 128] mat_dtype
    dw1_w_5x8: jax.Array,    # [5, 8, 128] f32
    dw1_b_8: jax.Array,      # [8, 128] f32
    dw2_w_5x8: jax.Array,    # [5, 8, 128] f32
    dw2_b_8: jax.Array,      # [8, 128] f32
    wx_m: jax.Array,         # [128, 384] mat_dtype
    wh_m: jax.Array,         # [128, 384] mat_dtype
    bx_8: jax.Array,         # [8, 384] f32
    bh_8: jax.Array,         # [8, 384] f32
    wout_m: jax.Array,       # [W, 256] mat_dtype
    *,
    bt: int,
    fp32_matmul: bool = False,
    interpret: bool = False,
):
    B_pad = ev_bt_128.shape[0]
    W = wout_m.shape[0]
    n_b = B_pad // bt
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST} if fp32_matmul else {"preferred_element_type": jnp.float32}
    )

    def _bwd_kernel(
        ev_ref, lens_ref, h_all_ref, dout_ref,
        emb_ref, dw1w_ref, dw1b_ref, dw2w_ref, dw2b_ref,
        wx_ref, wh_ref, bx_ref, bh_ref, wout_ref,
        demb_out, ddw1w_out, ddw1b_out, ddw2w_out, ddw2b_out,
        dwx_out, dwh_out, dbx_out, dbh_out, dwout_out,
        # Global param gradient accumulators in VMEM
        demb_acc, ddw1w_acc, ddw1b_acc, ddw2w_acc, ddw2b_acc,
        dwx_acc, dwh_acc, dbx_acc, dbh_acc, dwout_acc,
        # Per-tile VMEM working buffers (ZERO HBM intermediates!)
        ev_tb_buf, dh_buf, p1_buf, p2_buf,
        hist_a, hist_b, dh_next,
        hprev_buf, dpreh_buf, c2_buf, dprex_buf, dx0_buf,
    ):
        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _init_global():
            demb_acc[...] = jnp.zeros((128, 128), dtype=jnp.float32)
            ddw1w_acc[...] = jnp.zeros((5, 8, 128), dtype=jnp.float32)
            ddw1b_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
            ddw2w_acc[...] = jnp.zeros((5, 8, 128), dtype=jnp.float32)
            ddw2b_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
            dwx_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dwh_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dbx_acc[...] = jnp.zeros((8, 384), dtype=jnp.float32)
            dbh_acc[...] = jnp.zeros((8, 384), dtype=jnp.float32)
            dwout_acc[...] = jnp.zeros((W, 256), dtype=jnp.float32)

        ev_tb_buf[...] = jnp.swapaxes(ev_ref[...], 0, 1)

        emb_128_v = emb_ref[...]
        w1 = [dw1w_ref[j, :, :] for j in range(5)]
        b1 = dw1b_ref[...]
        w2 = [dw2w_ref[j, :, :] for j in range(5)]
        b2 = dw2b_ref[...]
        wx = wx_ref[...]
        wh = wh_ref[...]
        bx_r, bx_z, bx_n = bx_ref[:, 0:128], bx_ref[:, 128:256], bx_ref[:, 256:384]
        bh_r, bh_z, bh_n = bh_ref[:, 0:128], bh_ref[:, 128:256], bh_ref[:, 256:384]
        wout = wout_ref[...]
        lens_v = lens_ref[...]

        # ------------------------------------------------------------------
        # Phase 1: w_out_proj + 3+3+2 scatter-mean/last backward -> dh_buf
        # ------------------------------------------------------------------
        rg, rtok, cg, ctpos = _build_3g_scatter_tables()

        def _scatter_bwd_8_body(g, _):
            h8 = jnp.swapaxes(h_all_ref[:, pl.ds(g * 8, 8), :], 0, 1)        # [8, 72, 128]
            ev8 = ev_ref[pl.ds(g * 8, 8), :]                                  # [8, 128] u32
            ln8 = lens_ref[pl.ds(g * 8, 8), :]                                # [8, 128] i32
            dout8 = dout_ref[pl.ds(g * 8, 8), :, :].reshape(8 * _SEQ_PAD, W)  # [320, W]
            f8, seat8, scv8 = _unpack_scatter_meta_8(ev8, ln8)

            deg8 = lax.dot_general(
                dout8, wout, (((1,), (0,)), ((), ())), **dot_kw
            )  # [320, 256] f32

            def _bwd_group(ids: tuple[int, ...], row_off: int) -> tuple[jax.Array, list[jax.Array]]:
                ab, inv_cnt = _build_a_both_group(
                    ids, f8, seat8, scv8, rg, rtok, cg, ctpos, mat_dtype=mat_dtype, bf16_inv_cnt=(not fp32_matmul)
                )
                pad_c = 256 - _T_TOTAL * len(ids)
                hp = jnp.concatenate(
                    [h8[i] for i in ids] + [jnp.zeros((pad_c, 128), dtype=mat_dtype)], axis=0
                )
                tb = lax.dot_general(
                    ab, hp, (((1,), (0,)), ((), ())), **dot_kw
                )
                n_rows = len(ids) * _SEQ_PAD
                eg_g = jnp.concatenate(
                    [tb[:n_rows] * inv_cnt[:n_rows], tb[128 : 128 + n_rows]], axis=-1
                ).astype(mat_dtype)

                deg_g = deg8[row_off : row_off + n_rows, :]  # [n_rows, 256] f32
                pad_r = 128 - n_rows
                z_pad = jnp.zeros((pad_r, 128), dtype=mat_dtype)
                dtok_m = jnp.concatenate(
                    [(deg_g[:, :128] * inv_cnt[:n_rows]).astype(mat_dtype), z_pad], axis=0
                )
                dtok_l = jnp.concatenate([deg_g[:, 128:].astype(mat_dtype), z_pad], axis=0)
                dtok_both = jnp.concatenate([dtok_m, dtok_l], axis=0)  # [256, 128]
                dh_p = lax.dot_general(
                    ab, dtok_both, (((0,), (0,)), ((), ())), **dot_kw
                )  # [256, 128] f32
                dh_list = [dh_p[idx * _T_TOTAL : (idx + 1) * _T_TOTAL, :] for idx in range(len(ids))]
                return eg_g, dh_list

            eg012, dh012 = _bwd_group((0, 1, 2), 0)
            eg345, dh345 = _bwd_group((3, 4, 5), 120)
            eg67, dh67 = _bwd_group((6, 7), 240)

            eg8 = jnp.concatenate([eg012, eg345, eg67], axis=0)  # [320, 256]
            dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                dout8, eg8, (((0,), (0,)), ((), ())), **dot_kw
            )
            dh8 = jnp.stack(dh012 + dh345 + dh67, axis=0)  # [8, 72, 128] f32
            dh_buf[:, pl.ds(g * 8, 8), :] = jnp.swapaxes(dh8, 0, 1)
            return None

        lax.fori_loop(0, bt // 8, _scatter_bwd_8_body, None)

        # ------------------------------------------------------------------
        # Phase 2: Fast in-VMEM forward remat of p1_buf & p2_buf (ZERO HBM!)
        # ------------------------------------------------------------------
        z_bt = jnp.zeros((bt, 128), dtype=jnp.float32)
        for j in range(4):
            hist_a[j, :, :] = z_bt
            hist_b[j, :, :] = z_bt

        def _remat_conv_chunk(ci, _):
            t_base = ci * _T_CHUNK
            pk_8bt = ev_tb_buf[pl.ds(t_base, _T_CHUNK), :]
            oh128 = _unpack_oh128_chunk(pk_8bt, mat_dtype=mat_dtype)
            x0_chunk = lax.dot_general(
                oh128, emb_128_v, (((1,), (0,)), ((), ())), **dot_kw
            )
            x_m4 = hist_a[0, :, :]
            x_m3 = hist_a[1, :, :]
            x_m2 = hist_a[2, :, :]
            x_m1 = hist_a[3, :, :]
            c1_m4 = hist_b[0, :, :]
            c1_m3 = hist_b[1, :, :]
            c1_m2 = hist_b[2, :, :]
            c1_m1 = hist_b[3, :, :]

            for k in range(_T_CHUNK):
                t_abs = t_base + k
                x_k = x0_chunk[k * bt : (k + 1) * bt, :]
                p1_k = (
                    b1[None, :, :]
                    + x_m4.reshape(bt // 8, 8, 128) * w1[0][None, :, :]
                    + x_m3.reshape(bt // 8, 8, 128) * w1[1][None, :, :]
                    + x_m2.reshape(bt // 8, 8, 128) * w1[2][None, :, :]
                    + x_m1.reshape(bt // 8, 8, 128) * w1[3][None, :, :]
                    + x_k.reshape(bt // 8, 8, 128) * w1[4][None, :, :]
                ).reshape(bt, 128)
                p1_buf[t_abs, :, :] = p1_k
                c1_k = jax.nn.silu(p1_k)

                p2_k = (
                    b2[None, :, :]
                    + c1_m4.reshape(bt // 8, 8, 128) * w2[0][None, :, :]
                    + c1_m3.reshape(bt // 8, 8, 128) * w2[1][None, :, :]
                    + c1_m2.reshape(bt // 8, 8, 128) * w2[2][None, :, :]
                    + c1_m1.reshape(bt // 8, 8, 128) * w2[3][None, :, :]
                    + c1_k.reshape(bt // 8, 8, 128) * w2[4][None, :, :]
                ).reshape(bt, 128)
                p2_buf[t_abs, :, :] = p2_k

                x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k
                c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k

            hist_a[0, :, :] = x_m4
            hist_a[1, :, :] = x_m3
            hist_a[2, :, :] = x_m2
            hist_a[3, :, :] = x_m1
            hist_b[0, :, :] = c1_m4
            hist_b[1, :, :] = c1_m3
            hist_b[2, :, :] = c1_m2
            hist_b[3, :, :] = c1_m1
            return None

        lax.fori_loop(0, _N_CHUNKS, _remat_conv_chunk, None)

        # ------------------------------------------------------------------
        # Phase 3: Reverse 9-chunk GRU + wx + 2x DWConv1d + Emb backward
        # Reuse hist_a / hist_b as anti-causal 4-frame ring buffers for dp2 / dp1
        # ------------------------------------------------------------------
        for j in range(4):
            hist_a[j, :, :] = z_bt
            hist_b[j, :, :] = z_bt
        dh_next[...] = z_bt

        def _chunk_bwd_body(rc, _):
            t_base = (_N_CHUNKS - 1 - rc) * _T_CHUNK
            pk_8bt = ev_tb_buf[pl.ds(t_base, _T_CHUNK), :]
            oh128 = _unpack_oh128_chunk(pk_8bt, mat_dtype=mat_dtype)
            x0_chunk = lax.dot_general(
                oh128, emb_128_v, (((1,), (0,)), ((), ())), **dot_kw
            )

            # Recompute c2_buf [8*bt, 128] and xg_chunk [8*bt, 384] f32
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                p2_k = p2_buf[t_abs, :, :]
                c2_k = jnp.where(t_abs < lens_v, jax.nn.silu(p2_k), 0.0)
                c2_buf[pl.ds(k * bt, bt), :] = c2_k.astype(mat_dtype)

            xg_chunk = lax.dot_general(
                c2_buf[...], wx, (((1,), (0,)), ((), ())), **dot_kw
            )

            # 3A: Reverse 8-step GRU recurrence (stage hprev/dpreh/dprex for chunk MXU GEMMs)
            dh_n = dh_next[...]
            dbx_chunk = jnp.zeros((8, 384), dtype=jnp.float32)
            dbh_chunk = jnp.zeros((8, 384), dtype=jnp.float32)

            for rev_k in range(_T_CHUNK):
                k = _T_CHUNK - 1 - rev_k
                t_abs = t_base + k
                act_m = (t_abs < lens_v).astype(jnp.float32)
                dh_tot = (dh_buf[t_abs, :, :] + dh_n) * act_m

                if k == 0:
                    prev_idx = jnp.maximum(t_base - 1, 0)
                    h_prev_m = jnp.where(
                        t_base > 0,
                        h_all_ref[prev_idx, :, :],
                        jnp.zeros((bt, 128), dtype=mat_dtype),
                    )
                else:
                    h_prev_m = h_all_ref[t_base + k - 1, :, :]
                h_prev = h_prev_m.astype(jnp.float32)
                xg_k = xg_chunk[k * bt : (k + 1) * bt, :]

                u_k = lax.dot_general(
                    h_prev_m, wh, (((1,), (0,)), ((), ())), **dot_kw
                )
                r = jax.nn.sigmoid(
                    ((xg_k[:, 0:128] + u_k[:, 0:128]).reshape(bt // 8, 8, 128) + (bx_r + bh_r)[None, :, :]).reshape(bt, 128)
                )
                z = jax.nn.sigmoid(
                    ((xg_k[:, 128:256] + u_k[:, 128:256]).reshape(bt // 8, 8, 128) + (bx_z + bh_z)[None, :, :]).reshape(bt, 128)
                )
                hn_in = (u_k[:, 256:384].reshape(bt // 8, 8, 128) + bh_n[None, :, :]).reshape(bt, 128)
                n = jnp.tanh(
                    ((xg_k[:, 256:384] + r * hn_in).reshape(bt // 8, 8, 128) + bx_n[None, :, :]).reshape(bt, 128)
                )

                dn_pre = dh_tot * (1.0 - z) * (1.0 - n * n)
                dz_pre = dh_tot * (h_prev - n) * z * (1.0 - z)
                dr_pre = dn_pre * hn_in * r * (1.0 - r)
                dhn_pre = dn_pre * r

                dpre_x = jnp.concatenate([dr_pre, dz_pre, dn_pre], axis=-1)
                dpre_h = jnp.concatenate([dr_pre, dz_pre, dhn_pre], axis=-1)

                dbx_chunk = dbx_chunk + jnp.sum(dpre_x.reshape(bt // 8, 8, 384), axis=0)
                dbh_chunk = dbh_chunk + jnp.sum(dpre_h.reshape(bt // 8, 8, 384), axis=0)

                dpre_h_m = dpre_h.astype(mat_dtype)
                hprev_buf[pl.ds(k * bt, bt), :] = h_prev_m
                dpreh_buf[pl.ds(k * bt, bt), :] = dpre_h_m
                dprex_buf[pl.ds(k * bt, bt), :] = dpre_x.astype(mat_dtype)

                dh_from_u = lax.dot_general(
                    dpre_h_m, wh, (((1,), (1,)), ((), ())), **dot_kw
                )
                dh_n = dh_tot * z + dh_from_u

            dh_next[...] = dh_n
            dbx_acc[...] = dbx_acc[...] + dbx_chunk
            dbh_acc[...] = dbh_acc[...] + dbh_chunk

            # 3B: Chunk-level MXU GEMMs for dwh, dwx, and d_c2_chunk
            dprex_all = dprex_buf[...]
            dwh_acc[...] = dwh_acc[...] + lax.dot_general(
                hprev_buf[...], dpreh_buf[...], (((0,), (0,)), ((), ())), **dot_kw
            )
            dwx_acc[...] = dwx_acc[...] + lax.dot_general(
                c2_buf[...], dprex_all, (((0,), (0,)), ((), ())), **dot_kw
            )
            dc2_chunk = lax.dot_general(
                dprex_all, wx, (((1,), (1,)), ((), ())), **dot_kw
            )  # [8*bt, 128] f32

            # 3C: Reverse 8-step anti-causal 5-tap ring backward through DWConv2 + DWConv1
            dp2_p1 = hist_a[0, :, :]
            dp2_p2 = hist_a[1, :, :]
            dp2_p3 = hist_a[2, :, :]
            dp2_p4 = hist_a[3, :, :]
            dp1_p1 = hist_b[0, :, :]
            dp1_p2 = hist_b[1, :, :]
            dp1_p3 = hist_b[2, :, :]
            dp1_p4 = hist_b[3, :, :]

            z8 = jnp.zeros((8, 128), dtype=jnp.float32)
            dw2_c = [z8, z8, z8, z8, z8]
            db2_c = z8
            dw1_c = [z8, z8, z8, z8, z8]
            db1_c = z8

            for rev_k in range(_T_CHUNK):
                k = _T_CHUNK - 1 - rev_k
                t_abs = t_base + k
                dc2_k = dc2_chunk[k * bt : (k + 1) * bt, :]
                p2_k = p2_buf[t_abs, :, :]
                sig2 = jax.nn.sigmoid(p2_k)
                dsilu2 = sig2 * (1.0 + p2_k * (1.0 - sig2))
                dp2_0 = jnp.where(t_abs < lens_v, dc2_k * dsilu2, 0.0)

                p1_k = p1_buf[t_abs, :, :]
                sig1 = jax.nn.sigmoid(p1_k)
                c1_k = p1_k * sig1

                db2_c = db2_c + jnp.sum(dp2_0.reshape(bt // 8, 8, 128), axis=0)
                dw2_c[4] = dw2_c[4] + jnp.sum((c1_k * dp2_0).reshape(bt // 8, 8, 128), axis=0)
                dw2_c[3] = dw2_c[3] + jnp.sum((c1_k * dp2_p1).reshape(bt // 8, 8, 128), axis=0)
                dw2_c[2] = dw2_c[2] + jnp.sum((c1_k * dp2_p2).reshape(bt // 8, 8, 128), axis=0)
                dw2_c[1] = dw2_c[1] + jnp.sum((c1_k * dp2_p3).reshape(bt // 8, 8, 128), axis=0)
                dw2_c[0] = dw2_c[0] + jnp.sum((c1_k * dp2_p4).reshape(bt // 8, 8, 128), axis=0)

                dc1_k = (
                    dp2_0.reshape(bt // 8, 8, 128) * w2[4][None, :, :]
                    + dp2_p1.reshape(bt // 8, 8, 128) * w2[3][None, :, :]
                    + dp2_p2.reshape(bt // 8, 8, 128) * w2[2][None, :, :]
                    + dp2_p3.reshape(bt // 8, 8, 128) * w2[1][None, :, :]
                    + dp2_p4.reshape(bt // 8, 8, 128) * w2[0][None, :, :]
                ).reshape(bt, 128)
                dp2_p4, dp2_p3, dp2_p2, dp2_p1 = dp2_p3, dp2_p2, dp2_p1, dp2_0

                dsilu1 = sig1 * (1.0 + p1_k * (1.0 - sig1))
                dp1_0 = dc1_k * dsilu1
                x0_k = x0_chunk[k * bt : (k + 1) * bt, :]

                db1_c = db1_c + jnp.sum(dp1_0.reshape(bt // 8, 8, 128), axis=0)
                dw1_c[4] = dw1_c[4] + jnp.sum((x0_k * dp1_0).reshape(bt // 8, 8, 128), axis=0)
                dw1_c[3] = dw1_c[3] + jnp.sum((x0_k * dp1_p1).reshape(bt // 8, 8, 128), axis=0)
                dw1_c[2] = dw1_c[2] + jnp.sum((x0_k * dp1_p2).reshape(bt // 8, 8, 128), axis=0)
                dw1_c[1] = dw1_c[1] + jnp.sum((x0_k * dp1_p3).reshape(bt // 8, 8, 128), axis=0)
                dw1_c[0] = dw1_c[0] + jnp.sum((x0_k * dp1_p4).reshape(bt // 8, 8, 128), axis=0)

                dx0_k = (
                    dp1_0.reshape(bt // 8, 8, 128) * w1[4][None, :, :]
                    + dp1_p1.reshape(bt // 8, 8, 128) * w1[3][None, :, :]
                    + dp1_p2.reshape(bt // 8, 8, 128) * w1[2][None, :, :]
                    + dp1_p3.reshape(bt // 8, 8, 128) * w1[1][None, :, :]
                    + dp1_p4.reshape(bt // 8, 8, 128) * w1[0][None, :, :]
                ).reshape(bt, 128)
                dp1_p4, dp1_p3, dp1_p2, dp1_p1 = dp1_p3, dp1_p2, dp1_p1, dp1_0
                dx0_buf[pl.ds(k * bt, bt), :] = dx0_k.astype(mat_dtype)

            hist_a[0, :, :] = dp2_p1
            hist_a[1, :, :] = dp2_p2
            hist_a[2, :, :] = dp2_p3
            hist_a[3, :, :] = dp2_p4
            hist_b[0, :, :] = dp1_p1
            hist_b[1, :, :] = dp1_p2
            hist_b[2, :, :] = dp1_p3
            hist_b[3, :, :] = dp1_p4

            ddw2b_acc[...] = ddw2b_acc[...] + db2_c
            ddw1b_acc[...] = ddw1b_acc[...] + db1_c
            for j in range(5):
                ddw2w_acc[j, :, :] = ddw2w_acc[j, :, :] + dw2_c[j]
                ddw1w_acc[j, :, :] = ddw1w_acc[j, :, :] + dw1_c[j]

            # 3D: Chunk-level MXU GEMM for d_emb_table [128, 128] (ZERO scatter-add collisions!)
            demb_acc[...] = demb_acc[...] + lax.dot_general(
                oh128, dx0_buf[...], (((0,), (0,)), ((), ())), **dot_kw
            )
            return None

        lax.fori_loop(0, _N_CHUNKS, _chunk_bwd_body, None)

        @pl.when(bi == n_b - 1)
        def _flush():
            demb_out[...] = demb_acc[...]
            ddw1w_out[...] = ddw1w_acc[...]
            ddw1b_out[...] = ddw1b_acc[...]
            ddw2w_out[...] = ddw2w_acc[...]
            ddw2b_out[...] = ddw2b_acc[...]
            dwx_out[...] = dwx_acc[...]
            dwh_out[...] = dwh_acc[...]
            dbx_out[...] = dbx_acc[...]
            dbh_out[...] = dbh_acc[...]
            dwout_out[...] = dwout_acc[...]

    in_specs = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((_T_TOTAL, bt, 128), lambda bi: (0, bi, 0)),
        pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((128, 128), lambda bi: (0, 0)),
        pl.BlockSpec((5, 8, 128), lambda bi: (0, 0, 0)),
        pl.BlockSpec((8, 128), lambda bi: (0, 0)),
        pl.BlockSpec((5, 8, 128), lambda bi: (0, 0, 0)),
        pl.BlockSpec((8, 128), lambda bi: (0, 0)),
        pl.BlockSpec((128, 384), lambda bi: (0, 0)),
        pl.BlockSpec((128, 384), lambda bi: (0, 0)),
        pl.BlockSpec((8, 384), lambda bi: (0, 0)),
        pl.BlockSpec((8, 384), lambda bi: (0, 0)),
        pl.BlockSpec((W, 256), lambda bi: (0, 0)),
    ]
    out_shape = (
        jax.ShapeDtypeStruct((128, 128), jnp.float32),
        jax.ShapeDtypeStruct((5, 8, 128), jnp.float32),
        jax.ShapeDtypeStruct((8, 128), jnp.float32),
        jax.ShapeDtypeStruct((5, 8, 128), jnp.float32),
        jax.ShapeDtypeStruct((8, 128), jnp.float32),
        jax.ShapeDtypeStruct((128, 384), jnp.float32),
        jax.ShapeDtypeStruct((128, 384), jnp.float32),
        jax.ShapeDtypeStruct((8, 384), jnp.float32),
        jax.ShapeDtypeStruct((8, 384), jnp.float32),
        jax.ShapeDtypeStruct((W, 256), jnp.float32),
    )
    out_specs = (
        pl.BlockSpec((128, 128), lambda bi: (0, 0)),
        pl.BlockSpec((5, 8, 128), lambda bi: (0, 0, 0)),
        pl.BlockSpec((8, 128), lambda bi: (0, 0)),
        pl.BlockSpec((5, 8, 128), lambda bi: (0, 0, 0)),
        pl.BlockSpec((8, 128), lambda bi: (0, 0)),
        pl.BlockSpec((128, 384), lambda bi: (0, 0)),
        pl.BlockSpec((128, 384), lambda bi: (0, 0)),
        pl.BlockSpec((8, 384), lambda bi: (0, 0)),
        pl.BlockSpec((8, 384), lambda bi: (0, 0)),
        pl.BlockSpec((W, 256), lambda bi: (0, 0)),
    )
    scratch = (
        # Global param gradient accumulators (~1.0 MiB total)
        pltpu.VMEM((128, 128), jnp.float32),
        pltpu.VMEM((5, 8, 128), jnp.float32),
        pltpu.VMEM((8, 128), jnp.float32),
        pltpu.VMEM((5, 8, 128), jnp.float32),
        pltpu.VMEM((8, 128), jnp.float32),
        pltpu.VMEM((128, 384), jnp.float32),
        pltpu.VMEM((128, 384), jnp.float32),
        pltpu.VMEM((8, 384), jnp.float32),
        pltpu.VMEM((8, 384), jnp.float32),
        pltpu.VMEM((W, 256), jnp.float32),
        # Per-tile VMEM working buffers (~32 MiB at bt=256 in bf16, ~16 MiB at bt=128)
        pltpu.VMEM((128, bt), jnp.uint32),
        pltpu.VMEM((_T_TOTAL, bt, 128), jnp.float32),
        pltpu.VMEM((_T_TOTAL, bt, 128), jnp.float32),
        pltpu.VMEM((_T_TOTAL, bt, 128), jnp.float32),
        pltpu.VMEM((4, bt, 128), jnp.float32),
        pltpu.VMEM((4, bt, 128), jnp.float32),
        pltpu.VMEM((bt, 128), jnp.float32),
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),
        pltpu.VMEM((_T_CHUNK * bt, 384), mat_dtype),
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),
        pltpu.VMEM((_T_CHUNK * bt, 384), mat_dtype),
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=out_shape,
        grid=(n_b,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=96, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(
        ev_bt_128, lens_128, h_all_tb, d_out_pad,
        emb_128, dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
        wx_m, wh_m, bx_8, bh_8, wout_m,
    )


def _prep_fused_inputs(
    events_u32: jax.Array,
    event_lens: jax.Array,
    emb_table: jax.Array,
    dw1_w: jax.Array,
    dw1_b: jax.Array,
    dw2_w: jax.Array,
    dw2_b: jax.Array,
    gru_wx: jax.Array,
    gru_wh: jax.Array,
    gru_bx: jax.Array,
    gru_bh: jax.Array,
    w_out_proj: jax.Array,
    *,
    fp32_matmul: bool = False,
):
    B, T = events_u32.shape
    assert T == _T_TOTAL, f"Expected T={_T_TOTAL}, got {T}"
    W = w_out_proj.shape[0]
    bt, b_pad = _choose_fused_bt(B, W)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    zero_m = jnp.float32(0.0) if fp32_matmul else jnp.bfloat16(0.0)

    ev_bt_128 = jnp.pad(events_u32.astype(jnp.uint32), ((0, b_pad - B), (0, 128 - _T_TOTAL)))
    l_pad = jnp.clip(event_lens.astype(jnp.int32), 0, _T_TOTAL)
    if b_pad > B:
        l_pad = jnp.pad(l_pad, (0, b_pad - B))
    lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))

    emb_128 = jnp.pad(emb_table.astype(mat_dtype), ((0, 128 - _EMB_ROWS), (0, 0)), constant_values=zero_m)
    dw1_w_5x8 = jnp.broadcast_to(dw1_w.astype(jnp.float32)[:, None, :], (5, 8, 128))
    dw1_b_8 = jnp.broadcast_to(dw1_b.astype(jnp.float32)[None, :], (8, 128))
    dw2_w_5x8 = jnp.broadcast_to(dw2_w.astype(jnp.float32)[:, None, :], (5, 8, 128))
    dw2_b_8 = jnp.broadcast_to(dw2_b.astype(jnp.float32)[None, :], (8, 128))
    wx_m = gru_wx.astype(mat_dtype)
    wh_m = gru_wh.astype(mat_dtype)
    bx_8 = jnp.broadcast_to(gru_bx.astype(jnp.float32)[None, :], (8, 384))
    bh_8 = jnp.broadcast_to(gru_bh.astype(jnp.float32)[None, :], (8, 384))
    wout_m = w_out_proj.astype(mat_dtype)
    return (
        bt,
        b_pad,
        ev_bt_128,
        lens_128,
        emb_128,
        dw1_w_5x8,
        dw1_b_8,
        dw2_w_5x8,
        dw2_b_8,
        wx_m,
        wh_m,
        bx_8,
        bh_8,
        wout_m,
    )


def make_event_gru_fused_vmem_op(*, interpret: bool = False, fp32_matmul: bool = False):
    """Build Wave-7 fully VMEM-fused Event-GRU operator with exact `@jax.custom_vjp`.

    Signature:
        op(events_u32, event_lens, emb_table, dw1_w, dw1_b, dw2_w, dw2_b,
           gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj) -> [B, 39, W] bf16 (or f32 if fp32_matmul)

    Inference writes ONLY `eg_proj` to HBM (zero `h_all_tb` write).
    Training (`jax.grad` / `value_and_grad`) saves ONLY `h_all_tb [72, B_pad, 128]` BF16
    and recomputes conv/scatter intermediates strictly inside VMEM.
    """
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    zero_m = jnp.float32(0.0) if fp32_matmul else jnp.bfloat16(0.0)

    @jax.custom_vjp
    def _fused_op(
        events_u32: jax.Array,
        event_lens: jax.Array,
        emb_table: jax.Array,
        dw1_w: jax.Array,
        dw1_b: jax.Array,
        dw2_w: jax.Array,
        dw2_b: jax.Array,
        gru_wx: jax.Array,
        gru_wh: jax.Array,
        gru_bx: jax.Array,
        gru_bh: jax.Array,
        w_out_proj: jax.Array,
    ) -> jax.Array:
        B = events_u32.shape[0]
        (
            bt, _, ev_bt_128, lens_128, emb_128,
            dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
        ) = _prep_fused_inputs(
            events_u32, event_lens, emb_table, dw1_w, dw1_b, dw2_w, dw2_b,
            gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj, fp32_matmul=fp32_matmul,
        )
        out_pad, _ = _fused_event_gru_fwd_pallas(
            ev_bt_128, lens_128, emb_128, dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
            bt=bt, emit_h_all=False, fp32_matmul=fp32_matmul, interpret=interpret,
        )
        return out_pad[:B, :_SEQ_LEN, :]

    def _fwd(
        events_u32, event_lens, emb_table, dw1_w, dw1_b, dw2_w, dw2_b,
        gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj,
    ):
        B = events_u32.shape[0]
        (
            bt, _, ev_bt_128, lens_128, emb_128,
            dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
        ) = _prep_fused_inputs(
            events_u32, event_lens, emb_table, dw1_w, dw1_b, dw2_w, dw2_b,
            gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj, fp32_matmul=fp32_matmul,
        )
        out_pad, h_all_tb = _fused_event_gru_fwd_pallas(
            ev_bt_128, lens_128, emb_128, dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
            bt=bt, emit_h_all=True, fp32_matmul=fp32_matmul, interpret=interpret,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (emb_table, dw1_w, dw1_b, dw2_w, dw2_b, gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj)
        )
        res = (
            ev_bt_128, lens_128, h_all_tb, emb_128,
            dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
            dt_carriers,
        )
        return out_pad[:B, :_SEQ_LEN, :], res

    def _bwd(res, d_out: jax.Array):
        (
            ev_bt_128, lens_128, h_all_tb, emb_128,
            dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
            dt_carriers,
        ) = res
        B, _, W = d_out.shape
        bt, b_pad = _choose_fused_bt(B, W)
        # Pad token dim 39 -> 40 and batch B -> b_pad with exact zeros
        d_out_pad = jnp.pad(
            d_out.astype(mat_dtype),
            ((0, b_pad - B), (0, _SEQ_PAD - _SEQ_LEN), (0, 0)),
            constant_values=zero_m,
        )
        (
            demb_128, ddw1w_5x8, ddw1b_8, ddw2w_5x8, ddw2b_8,
            dwx, dwh, dbx_8, dbh_8, dwout,
        ) = _fused_event_gru_bwd_pallas(
            ev_bt_128, lens_128, h_all_tb, d_out_pad,
            emb_128, dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
            bt=bt, fp32_matmul=fp32_matmul, interpret=interpret,
        )
        grads = (
            demb_128[:_EMB_ROWS, :],
            jnp.sum(ddw1w_5x8, axis=1),
            jnp.sum(ddw1b_8, axis=0),
            jnp.sum(ddw2w_5x8, axis=1),
            jnp.sum(ddw2b_8, axis=0),
            dwx,
            dwh,
            jnp.sum(dbx_8, axis=0),
            jnp.sum(dbh_8, axis=0),
            dwout,
        )
        typed_grads = tuple(g.astype(c.dtype) for g, c in zip(grads, dt_carriers))
        return (None, None, *typed_grads)

    _fused_op.defvjp(_fwd, _bwd)
    return _fused_op


_CACHED_FUSED_OPS: dict[tuple[bool, bool], Any] = {}


def event_gru_fused_vmem(
    params: dict[str, jax.Array],
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    save_cache: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    op: Any = None,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Drop-in Wave-7 VMEM-fused full Event-GRU entrypoint matching `model.event_gru_forward`.

    Args:
        params: Model parameter dict containing `event_gru.*` weights.
        events_u32: `[B, 72]` uint32 packed PublicEventV72 stream.
        event_lens: `[B]` int32 active event lengths in `0..72`.
        save_cache: If True, also returns `{"h_all_tb": [72, B, 128]}` for diagnostics.
        fp32_matmul: Optional pure-FP32 mode for exact numerical verification (default False = BF16 MXU).
        interpret: Run Pallas kernel under CPU interpret mode (`detect_races=True`).
        op: Optional pre-built operator from `make_event_gru_fused_vmem_op(interpret=...)`.

    Returns:
        `eg_proj` of shape `[B, 39, W]` BF16 (or FP32 if `fp32_matmul=True`), or `(eg_proj, cache)`.
    """
    if save_cache:
        B = events_u32.shape[0]
        (
            bt, _, ev_bt_128, lens_128, emb_128,
            dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
        ) = _prep_fused_inputs(
            events_u32,
            event_lens,
            params["event_gru.emb_table"],
            params["event_gru.dw1_w"],
            params["event_gru.dw1_b"],
            params["event_gru.dw2_w"],
            params["event_gru.dw2_b"],
            params["event_gru.gru_wx"],
            params["event_gru.gru_wh"],
            params["event_gru.gru_bx"],
            params["event_gru.gru_bh"],
            params["event_gru.w_out_proj"],
            fp32_matmul=fp32_matmul,
        )
        out_pad, h_all_tb = _fused_event_gru_fwd_pallas(
            ev_bt_128, lens_128, emb_128, dw1_w_5x8, dw1_b_8, dw2_w_5x8, dw2_b_8,
            wx_m, wh_m, bx_8, bh_8, wout_m,
            bt=bt, emit_h_all=True, fp32_matmul=fp32_matmul, interpret=interpret,
        )
        assert h_all_tb is not None
        return out_pad[:B, :_SEQ_LEN, :], {"h_all_tb": h_all_tb[:, :B, :]}

    if op is None:
        key = (bool(interpret), bool(fp32_matmul))
        op = _CACHED_FUSED_OPS.get(key)
        if op is None:
            op = make_event_gru_fused_vmem_op(interpret=interpret, fp32_matmul=fp32_matmul)
            _CACHED_FUSED_OPS[key] = op
    return op(
        events_u32,
        event_lens,
        params["event_gru.emb_table"],
        params["event_gru.dw1_w"],
        params["event_gru.dw1_b"],
        params["event_gru.dw2_w"],
        params["event_gru.dw2_b"],
        params["event_gru.gru_wx"],
        params["event_gru.gru_wh"],
        params["event_gru.gru_bx"],
        params["event_gru.gru_bh"],
        params["event_gru.w_out_proj"],
    )


__all__ = [
    "make_event_gru_vmem_tb_op",
    "make_event_gru_vmem_op",
    "make_event_gru_fused_vmem_op",
    "event_gru_fused_vmem",
]
