"""Vertically fused Pallas TPU kernel for Mortal v4 residual blocks."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    _INV_SEQ_LEN,
    _LOG2E,
    MORTAL_CA_HIDDEN,
    MORTAL_CA_PAD,
    MORTAL_CONV_CH,
    MORTAL_NUM_BLOCKS,
    MORTAL_SEQ_LEN,
    MortalB54VmemWeights,
    _dot_kwargs_for_precision,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _mish_vpu(x: jax.Array) -> jax.Array:
    """Numerically stable 2-SFU FP32 Mish matching PyTorch/CUDA to <= 1.9e-6."""
    xc = jnp.minimum(x, jnp.float32(12.0))
    e = jnp.exp2(xc * jnp.float32(_LOG2E))
    t = e * (e + jnp.float32(2.0))
    return x * (t * lax.reciprocal(t + jnp.float32(2.0)))


def _fast_sigmoid_tanh(x: jax.Array) -> jax.Array:
    """Single-EUP-op TPU v6e hardware `vtanh` sigmoid (`<= 1e-7` err, eliminates `exp + div`)."""
    return jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x) + jnp.float32(0.5)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


class _CohortBufs(NamedTuple):
    """Base-pointer-disjoint VMEM scratch refs for one cohort (`bt_c` games)."""

    x: Any  # [34 * bt_c, 256] f32 residual stream
    u: Any  # [34 * bt_c, 256] mat_dtype post-(BN+Mish) input
    y3: Any  # [34 * bt_c, 768] f32 fused 3-tap conv output; cols 256:512 hold h1 in-place


def _run_mortal_b54_pallas_kernel(
    x_tiled: jax.Array,  # [n_tiles, 2, 34 * bt_c, 256] or [..., 768] when stem_3tap=True
    w: MortalB54VmemWeights,
    *,
    precision: str,
    bt_c: int,
    num_blocks: int = MORTAL_NUM_BLOCKS,
    stem_3tap: bool = False,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    if num_blocks <= 0 or num_blocks > MORTAL_NUM_BLOCKS:
        raise ValueError(
            f"num_blocks must be an integer in [1, {MORTAL_NUM_BLOCKS}], got {num_blocks}"
        )
    bt_c = int(bt_c)
    if bt_c <= 0 or bt_c % 8 != 0:
        raise ValueError(f"bt_c must be a positive multiple of 8, got {bt_c}")
    n_tiles = int(x_tiled.shape[0])
    m_c = MORTAL_SEQ_LEN * bt_c
    mat_dtype = jnp.bfloat16 if precision == "bf16" else jnp.float32
    dot_kw = _dot_kwargs_for_precision(precision)
    v = 16 if (bt_c % 16 == 0) else 8
    n_sub = bt_c // v
    interior_rows = (MORTAL_SEQ_LEN - 2) * bt_c  # 32 * bt_c
    # Keep single dot_general <= 6.38 MiB output ([2176, 768]): 1 call for bt_c<=64, 2 for bt_c>64.
    mxu_ranges: tuple[tuple[int, int], ...] = (
        ((0, m_c),) if bt_c <= 64 else ((0, 17 * bt_c), (17 * bt_c, m_c))
    )

    def _mxu_conv(c: _CohortBufs, w_ref: Any) -> None:
        """Full-cohort native Conv1d GEMM (`1x` weight load, zero inner `scf.for` barriers)."""
        w_val = w_ref[...]
        for r0, r1 in mxu_ranges:
            c.y3[r0:r1, :] = lax.dot_general(
                c.u[r0:r1, :],
                w_val,
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )

    def _vpu_prologue_loop(c: _CohortBufs, bn_s: jax.Array, bn_b: jax.Array) -> None:
        """Compact looped prologue (`bn0_mish` or fused `stem3 + bn0_mish`) for minimal IMEM."""
        if stem_3tap:
            r_last = (MORTAL_SEQ_LEN - 1) * bt_c

            def _edge_body(si: Any, _: None) -> None:
                off = si * v
                hv0 = c.y3[pl.ds(off, v), 256:512] + c.y3[pl.ds(bt_c + off, v), 512:768]
                c.x[pl.ds(off, v), :] = hv0
                c.u[pl.ds(off, v), :] = _mish_vpu(hv0 * bn_s + bn_b).astype(mat_dtype)
                r = r_last + off
                hv33 = c.y3[pl.ds(r - bt_c, v), 0:256] + c.y3[pl.ds(r, v), 256:512]
                c.x[pl.ds(r, v), :] = hv33
                c.u[pl.ds(r, v), :] = _mish_vpu(hv33 * bn_s + bn_b).astype(mat_dtype)

            lax.fori_loop(0, n_sub, _edge_body, None)

            def _stem_body(i: Any, _: None) -> None:
                r = bt_c + i * v
                hv = (c.y3[pl.ds(r - bt_c, v), 0:256] + c.y3[pl.ds(r, v), 256:512]) + c.y3[
                    pl.ds(r + bt_c, v), 512:768
                ]
                c.x[pl.ds(r, v), :] = hv
                c.u[pl.ds(r, v), :] = _mish_vpu(hv * bn_s + bn_b).astype(mat_dtype)

            lax.fori_loop(0, interior_rows // v, _stem_body, None)
        else:

            def _bn_body(i: Any, _: None) -> None:
                r = i * v
                xv = c.x[pl.ds(r, v), :]
                c.u[pl.ds(r, v), :] = _mish_vpu(xv * bn_s + bn_b).astype(mat_dtype)

            lax.fori_loop(0, m_c // v, _bn_body, None)

    def _vpu_conv0_bn1_mish(c: _CohortBufs, bn1_s: jax.Array, bn1_b: jax.Array) -> None:
        """Flat-unrolled `v`-row conv0 shift-add + BN1 + Mish (`<= 16` VREGs, zero `scf.for`)."""
        for r in range(0, bt_c, v):
            hv0 = c.y3[r : r + v, 256:512] + c.y3[r + bt_c : r + bt_c + v, 512:768]
            c.u[r : r + v, :] = _mish_vpu(hv0 * bn1_s + bn1_b).astype(mat_dtype)
        for r in range(bt_c, (MORTAL_SEQ_LEN - 1) * bt_c, v):
            hv = (c.y3[r - bt_c : r - bt_c + v, 0:256] + c.y3[r : r + v, 256:512]) + c.y3[
                r + bt_c : r + bt_c + v, 512:768
            ]
            c.u[r : r + v, :] = _mish_vpu(hv * bn1_s + bn1_b).astype(mat_dtype)
        r_last = (MORTAL_SEQ_LEN - 1) * bt_c
        for off in range(0, bt_c, v):
            r = r_last + off
            hv33 = c.y3[r - bt_c : r - bt_c + v, 0:256] + c.y3[r : r + v, 256:512]
            c.u[r : r + v, :] = _mish_vpu(hv33 * bn1_s + bn1_b).astype(mat_dtype)

    def _vpu_reduce_and_ca_sub(
        c: _CohortBufs,
        sub: Any,
        blk: Any,
        ca_fc0_w_vmem: Any,
        ca_fc1_w_vmem: Any,
        ca_fc0_b_vmem: Any,
        fc1_b_2x: jax.Array,
        *,
        loop_p: bool = False,
    ) -> jax.Array:
        """Fused `conv1` shift-add + in-place `h1` + avg/max reduce + CA MLP -> gate `(v, 256)`."""
        inv_l = jnp.float32(_INV_SEQ_LEN)
        hv0 = c.y3[pl.ds(sub, v), 256:512] + c.y3[pl.ds(bt_c + sub, v), 512:768]
        c.y3[pl.ds(sub, v), 256:512] = hv0
        if loop_p:

            def _p_red_body(
                p: Any, carry: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                s_c, m_c_acc = carry
                row = p * bt_c + sub
                hv = (c.y3[pl.ds(row - bt_c, v), 0:256] + c.y3[pl.ds(row, v), 256:512]) + c.y3[
                    pl.ds(row + bt_c, v), 512:768
                ]
                c.y3[pl.ds(row, v), 256:512] = hv
                return s_c + hv, jnp.maximum(m_c_acc, hv)

            s_acc, m_acc = lax.fori_loop(1, MORTAL_SEQ_LEN - 1, _p_red_body, (hv0, hv0))
        else:
            s_acc = hv0
            m_acc = hv0
            for p in range(1, MORTAL_SEQ_LEN - 1):
                row = p * bt_c + sub
                hv = (c.y3[pl.ds(row - bt_c, v), 0:256] + c.y3[pl.ds(row, v), 256:512]) + c.y3[
                    pl.ds(row + bt_c, v), 512:768
                ]
                c.y3[pl.ds(row, v), 256:512] = hv
                s_acc = s_acc + hv
                m_acc = jnp.maximum(m_acc, hv)
        r33 = (MORTAL_SEQ_LEN - 1) * bt_c + sub
        hv33 = c.y3[pl.ds(r33 - bt_c, v), 0:256] + c.y3[pl.ds(r33, v), 256:512]
        c.y3[pl.ds(r33, v), 256:512] = hv33
        avg = (s_acc + hv33) * inv_l
        mx = jnp.maximum(m_acc, hv33)

        # Keep avg & max live in 8 VREGs -> run 16-ch CA MLP directly with zero `ca_in` VMEM.
        a0 = avg[:, 0:128]
        a1 = avg[:, 128:256]
        m0 = mx[:, 0:128]
        m1 = mx[:, 128:256]
        acc0 = jnp.broadcast_to(fc1_b_2x[:, 0:128], (v, 128))
        acc1 = jnp.broadcast_to(fc1_b_2x[:, 128:256], (v, 128))
        for h_base in (0, 8):
            w0_8 = ca_fc0_w_vmem[blk, h_base : h_base + 8, :]
            w1_8 = ca_fc1_w_vmem[blk, h_base : h_base + 8, :]
            b0_8 = ca_fc0_b_vmem[blk, h_base : h_base + 8, :]
            for hi in range(8):
                w0_0 = w0_8[hi : hi + 1, 0:128]
                w0_1 = w0_8[hi : hi + 1, 128:256]
                b0_h = b0_8[hi : hi + 1, :]
                sa = jnp.sum(a0 * w0_0 + a1 * w0_1, axis=1, keepdims=True) + b0_h
                sm = jnp.sum(m0 * w0_0 + m1 * w0_1, axis=1, keepdims=True) + b0_h
                m_am = _mish_vpu(jnp.concatenate([sa, sm], axis=1))
                s_h = m_am[:, 0:128] + m_am[:, 128:256]
                acc0 = acc0 + s_h * w1_8[hi : hi + 1, 0:128]
                acc1 = acc1 + s_h * w1_8[hi : hi + 1, 128:256]
        return jnp.concatenate([_fast_sigmoid_tanh(acc0), _fast_sigmoid_tanh(acc1)], axis=1)

    def _vpu_tail_flat(
        c: _CohortBufs,
        blk: Any,
        ca_fc0_w_vmem: Any,
        ca_fc1_w_vmem: Any,
        ca_fc0_b_vmem: Any,
        fc1_b_2x: jax.Array,
        nxt_bn0_s: jax.Array,
        nxt_bn0_b: jax.Array,
    ) -> None:
        """Flat-unrolled `conv1 reduce + CA MLP + resadd + next bn0` (`<= 21` VREGs, zero `scf.for`)."""
        for sub in range(0, bt_c, v):
            g = _vpu_reduce_and_ca_sub(
                c, sub, blk, ca_fc0_w_vmem, ca_fc1_w_vmem, ca_fc0_b_vmem, fc1_b_2x, loop_p=False
            )
            for p in range(MORTAL_SEQ_LEN):
                row = p * bt_c + sub
                nx = c.x[row : row + v, :] + c.y3[row : row + v, 256:512] * g
                c.x[row : row + v, :] = nx
                c.u[row : row + v, :] = _mish_vpu(nx * nxt_bn0_s + nxt_bn0_b).astype(mat_dtype)

    def _kernel(
        x_in_hbm: Any,
        conv_w_hbm: Any,
        ca_fc0_w_vmem: Any,
        ca_fc1_w_vmem: Any,
        ca_fc0_b_vmem: Any,
        vecs_vmem: Any,
        x_out_hbm: Any,
        # Cohort A scratch
        x_a: Any,
        u_a: Any,
        y3_a: Any,
        # Cohort B scratch
        x_b: Any,
        u_b: Any,
        y3_b: Any,
        # Double-buffered fused conv weight ring + DMA semaphores
        conv_ring: Any,
        w_sems: Any,
        io_sems: Any,
    ) -> None:
        ti = pl.program_id(0)
        ca = _CohortBufs(x_a, u_a, y3_a)
        cb = _CohortBufs(x_b, u_b, y3_b)

        def _make_w_copy(slot: Any, blk_idx: Any) -> Any:
            return pltpu.make_async_copy(
                conv_w_hbm.at[blk_idx], conv_ring.at[slot], w_sems.at[slot]
            )

        # Prologue: overlap input DMA (into y3 for stem_3tap or x for standard) + blk=0 weights.
        in_dst_a = ca.y3 if stem_3tap else ca.x
        in_dst_b = cb.y3 if stem_3tap else cb.x
        in_a_cp = pltpu.make_async_copy(x_in_hbm.at[ti, 0], in_dst_a, io_sems.at[0])
        in_b_cp = pltpu.make_async_copy(x_in_hbm.at[ti, 1], in_dst_b, io_sems.at[1])
        w0_cp = _make_w_copy(0, 0)
        in_a_cp.start()
        in_b_cp.start()
        w0_cp.start()

        v0 = vecs_vmem[0, :, :]
        bn0_s0 = v0[0:1, :]
        bn0_b0 = v0[1:2, :]
        in_a_cp.wait()
        _vpu_prologue_loop(ca, bn0_s0, bn0_b0)
        in_b_cp.wait()
        w0_cp.wait()

        # Start blk=1 weight prefetch while running conv0(A, blk=0) + compact prologue(B, blk=0).
        if num_blocks > 1:
            _make_w_copy(1, 1).start()
        _mxu_conv(ca, conv_ring.at[0, 0])
        _vpu_prologue_loop(cb, bn0_s0, bn0_b0)

        def _block_body(blk: Any, _: None) -> None:
            slot = blk & 1
            next_slot = 1 - slot
            next_blk = jnp.minimum(blk + 1, num_blocks - 1)
            v_cur = vecs_vmem[blk, :, :]
            bn1_s = v_cur[2:3, :]
            bn1_b = v_cur[3:4, :]
            fc1_b_2x = v_cur[4:5, :]

            v_nxt = vecs_vmem[next_blk, :, :]
            nxt_bn0_s = v_nxt[0:1, :]
            nxt_bn0_b = v_nxt[1:2, :]

            w0 = conv_ring.at[slot, 0]
            w1 = conv_ring.at[slot, 1]

            # Stage A: MXU(B, conv0) || VPU(A, conv0 shift-add + bn1 + mish)
            _mxu_conv(cb, w0)
            _vpu_conv0_bn1_mish(ca, bn1_s, bn1_b)

            # Stage B: MXU(A, conv1) || VPU(B, conv0 shift-add + bn1 + mish)
            _mxu_conv(ca, w1)
            _vpu_conv0_bn1_mish(cb, bn1_s, bn1_b)

            # Stage C: MXU(B, conv1) || VPU(A, conv1 reduce + CA MLP + resadd + next bn0)
            _mxu_conv(cb, w1)
            _vpu_tail_flat(
                ca,
                blk,
                ca_fc0_w_vmem,
                ca_fc1_w_vmem,
                ca_fc0_b_vmem,
                fc1_b_2x,
                nxt_bn0_s,
                nxt_bn0_b,
            )

            # Stage D: bridge to blk+1 via MXU(A, next conv0) || VPU(B, conv1 tail + CA + resadd)
            @pl.when(blk < num_blocks - 1)
            def _bridge_next() -> None:
                _make_w_copy(next_slot, next_blk).wait()

                @pl.when(blk < num_blocks - 2)
                def _start_pref_plus2() -> None:
                    _make_w_copy(slot, jnp.minimum(blk + 2, num_blocks - 1)).start()

                _mxu_conv(ca, conv_ring.at[next_slot, 0])
                _vpu_tail_flat(
                    cb,
                    blk,
                    ca_fc0_w_vmem,
                    ca_fc1_w_vmem,
                    ca_fc0_b_vmem,
                    fc1_b_2x,
                    nxt_bn0_s,
                    nxt_bn0_b,
                )

        lax.fori_loop(0, num_blocks, _block_body, None)

        # Epilogue: flush Cohort A immediately while finishing Cohort B's final block VPU+CA tail.
        out_a_cp = pltpu.make_async_copy(ca.x, x_out_hbm.at[ti, 0], io_sems.at[0])
        out_a_cp.start()

        last_blk = num_blocks - 1
        fc1_b_2x_last = vecs_vmem[last_blk, :, :][4:5, :]

        def _epi_sub(si: Any, _: None) -> None:
            sub = si * v
            g = _vpu_reduce_and_ca_sub(
                cb,
                sub,
                last_blk,
                ca_fc0_w_vmem,
                ca_fc1_w_vmem,
                ca_fc0_b_vmem,
                fc1_b_2x_last,
                loop_p=True,
            )

            def _epi_res_p(p: Any, _: None) -> None:
                sl = pl.ds(p * bt_c + sub, v)
                cb.x[sl, :] = cb.x[sl, :] + cb.y3[sl, 256:512] * g

            lax.fori_loop(0, MORTAL_SEQ_LEN, _epi_res_p, None)

        lax.fori_loop(0, n_sub, _epi_sub, None)

        out_b_cp = pltpu.make_async_copy(cb.x, x_out_hbm.at[ti, 1], io_sems.at[1])
        out_b_cp.start()
        out_a_cp.wait()
        out_b_cp.wait()

    def _cohort_scratch() -> list[Any]:
        return [
            pltpu.VMEM((m_c, MORTAL_CONV_CH), jnp.float32),  # x
            pltpu.VMEM((m_c, MORTAL_CONV_CH), mat_dtype),  # u
            pltpu.VMEM((m_c, 3 * MORTAL_CONV_CH), jnp.float32),  # y3 (+ in-place h1)
        ]

    scratch_shapes = tuple(
        _cohort_scratch()
        + _cohort_scratch()
        + [
            pltpu.VMEM((2, 2, MORTAL_CONV_CH, 3 * MORTAL_CONV_CH), mat_dtype),  # conv_ring
            pltpu.SemaphoreType.DMA((2,)),  # w_sems (slot 0, slot 1)
            pltpu.SemaphoreType.DMA((2,)),  # io_sems (cohort A: 0, cohort B: 1)
        ]
    )

    stem_tag = "_stem3" if stem_3tap else ""
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=f"mortal_b54_vmem_{precision}_bt{2 * bt_c}{stem_tag}",
        out_shape=jax.ShapeDtypeStruct((n_tiles, 2, m_c, MORTAL_CONV_CH), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),  # x_in_hbm
            pl.BlockSpec(memory_space=pltpu.HBM),  # conv_w_hbm
            pl.BlockSpec(
                (MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, MORTAL_CONV_CH), lambda i: (0, 0, 0)
            ),
            pl.BlockSpec(
                (MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, MORTAL_CONV_CH), lambda i: (0, 0, 0)
            ),
            pl.BlockSpec((MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, MORTAL_CA_PAD), lambda i: (0, 0, 0)),
            pl.BlockSpec((MORTAL_NUM_BLOCKS, 8, MORTAL_CONV_CH), lambda i: (0, 0, 0)),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(x_tiled, w.conv_w, w.ca_fc0_w, w.ca_fc1_w, w.ca_fc0_b, w.vecs)
