"""Kernel 2 (Pass-3 SOL): Zero-Spill Single-Cohort VMEM Event-GRU & K2_v3.

Pass-3 TPU v6e-1 Trillium SOL upgrades fixing all three live Pass-2 silicon regressions:
1. Full Single-Cohort `bt=256` MXU Execution (100% 256-row MXU fill, half `MATPUSH` cycles):
   - Reverts Pass-2's `half_bt=128/64` two-cohort split so every `h @ wh` and `dpreh @ wh_t`
     executes at full 256-row MXU height (`72` launches/tile instead of `144`), and maps
     rollout `B=192` (`B > 128, W <= 384`) to 1× `bt=256` tile (same `b_pad=256`, 100% MXU fill).
   - Preserves chunk-hoisted Dual-MXU Backward projections (`c2 @ wx || hprev @ wh` at
     `M = 4*bt = 1024`), separated `dh_z` / `dh_u` VMEM buffers, pre-transposed `wh_t` / `wx_t`,
     and `(32, 128)` VPU sub-tiling (peak `<= 25` VREGs, zero VREG spills, zero 3D reshapes).
2. Zero Per-Step `db4_acc` VMEM RAW Stalls:
   - Accumulates `(dbr, dbz, dbn, dbhn)` strictly in 4 `(8, 128)` registers across every
     `(32, 128)` sub-tile and all 8 steps of each chunk, issuing 1 VMEM RMW per chunk
     (`9` per tile instead of `576` back-to-back VMEM RMWs).
3. Auto-Pipelined Mosaic `BlockSpec` DMA for `out_ref` (Fwd) and `dout_ref` (Bwd):
   - Eliminates all 11 manual 24-game `make_async_copy` loops per tile while keeping explicit
     VMEM strictly `< 64 MiB` inside `vmem_limit_mib=92` (`~33 MiB` Fwd, `~61 MiB` Bwd).
   - Keeps overlapped HBM `make_async_copy` exclusively for the 10 small parameter gradient
     flushes at `bi == n_b - 1`.
4. Low-XLU, Zero-Spill Unpack & Paired 3-Game Scatter + Batched 24-Game `w_out_proj`:
   - Replaces 29-op 6-field unpack + `pk_tr_buf` VMEM roundtrip with a 3-op branchless
     disjoint-column bit-test `(((p >> shift_c) & mask_c) == target_c)` directly into pure-2D
     `oh128_buf` (zero 1D/3D reshapes).
   - Packs all 3 games (`40 + 40 + 40 + 8 = 128` rows) into ONE `(128, 128)` XLU transpose per
     triplet, bakes `inv_cnt` directly into `ab_buf` (eliminating all `inv_cnt` XLU transposes,
     `inv_buf`, and post-multiplies — 4× fewer scatter XLUs), evaluates scatter masks in
     9-VREG `[72, 128]` tiles (`<= 19` VREGs peak, zero spills), and batches `w_out_proj` /
     `dw_out_proj` across 24 games (`43 -> 11` GEMMs and `dwout_acc` RMWs per tile).
"""

from __future__ import annotations

import os
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from . import make_tpu_compiler_params, pl, pltpu

_T_TOTAL = 72
_SUPPORTED_T_TOTALS = (72, 96, 112)
_T_CHUNK = 8
_N_CHUNKS = _T_TOTAL // _T_CHUNK  # 9 (legacy default for T=72)
_EMB_ROWS = 66
_SEQ_LEN = 39
_SEQ_PAD = 40  # 40 % 8 == 0 for native TPU sublane alignment


def _event_gru_dual256_enabled() -> bool:
    """Return True when Dual-256 (`bt=512 = 256A + 256B`) MXU||VPU ping-pong is enabled."""
    return os.environ.get("HYDRA3_EVENT_GRU_DUAL256", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _event_gru_sort_lens_enabled() -> bool:
    """Return True when intra-Event-GRU local length sort + indexed HBM DMA is enabled."""
    return os.environ.get("HYDRA3_EVENT_GRU_SORT_LENS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _tile_max_len_i32(lens_128: jax.Array, *, n_b: int, bt: int, t_total: int) -> jax.Array:
    """Compute per-tile `max(event_lens)` `[n_b]` i32 in `[0, t_total]` for SMEM (0 VMEM bytes)."""
    tile_max = jnp.max(lens_128[:, 0].reshape(n_b, bt), axis=1)
    return jnp.clip(tile_max, jnp.int32(0), jnp.int32(t_total))


def _t_chunks_24(t_total: int) -> tuple[tuple[int, int], ...]:
    """Partition `0..t_total` into 8-sublane-aligned `(t0, t1)` slices of height `<= 24`."""
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_total}"
    return tuple((t0, min(t0 + 24, t_total)) for t0 in range(0, t_total, 24))


def _scatter_ab_rows(t_total: int) -> int:
    """Return 128-aligned 3-game scatter row count (`256` for `T=72`, `384` for `T in {96, 112}`)."""
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_total}"
    return 256 if (3 * t_total <= 256) else 384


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


def _choose_tb_bt(B: int, *, dual256: bool | None = None) -> tuple[int, int]:
    """Choose batch tile for K2_v3 standalone GRU, unlocking Dual-256 (`bt=512`) on `B % 512 == 0`."""
    use_dual = _event_gru_dual256_enabled() if dual256 is None else bool(dual256)
    if use_dual and B >= 512 and (B % 512 == 0):
        return 512, B
    return _choose_bt(B)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


def _resolve_interpret_arg(interpret: bool | Any) -> Any:
    if isinstance(interpret, pltpu.InterpretParams):
        return interpret
    return pltpu.InterpretParams(detect_races=True) if interpret else False


def _sum_v(v: jax.Array) -> jax.Array:
    """Balanced pure-2D sublane tree sum `(V, 128) -> (8, 128)` for `V in {8, 16, 32, 64}`."""
    n = v.shape[0]
    if n == 8:
        return v
    if n == 16:
        return v[0:8] + v[8:16]
    if n == 32:
        return (v[0:8] + v[8:16]) + (v[16:24] + v[24:32])
    if n == 64:
        return ((v[0:8] + v[8:16]) + (v[16:24] + v[24:32])) + (
            (v[32:40] + v[40:48]) + (v[48:56] + v[56:64])
        )
    raise ValueError(f"Unsupported _sum_v height={n}")


def _zero_2d_tiled(ref, rows: int, cols: int, dtype, *, step: int = 64) -> None:
    """VREG-safe tiled zero-fill of a 2D VMEM ref `[rows, cols]`."""
    tile = min(step, rows)
    z = jnp.zeros((tile, cols), dtype=dtype)
    for r0 in range(0, rows, tile):
        ref[r0 : r0 + tile, :] = z


# Part A: Upgraded K2_v3 Recurrence (Dual-256 Ping-Pong + Early-Exit, Zero-Spill)


def _gru_tb_fwd_vpu_cohort(
    xg_ref,
    u_ref,
    h_carry_ref,
    h_cur_m_ref,
    h_out_ref,
    lens_ref,
    b_r1: jax.Array,
    b_z1: jax.Array,
    bh_n1: jax.Array,
    bx_n1: jax.Array,
    *,
    k: Any,
    t_abs: Any,
    c_off: int,
    cohort_bt: int,
    v_tile: int,
) -> None:
    """Zero-spill `(v_tile, 128)` cohort GRU Fwd gate update (peak <= 20 VREGs)."""
    for sub in range(0, cohort_bt, v_tile):
        s_c = slice(sub, sub + v_tile)
        s_b = slice(c_off + sub, c_off + sub + v_tile)
        r = jax.nn.sigmoid((xg_ref[k, s_b, 0:128].astype(jnp.float32) + b_r1) + u_ref[s_c, 0:128])
        n = jnp.tanh(
            (xg_ref[k, s_b, 256:384].astype(jnp.float32) + bx_n1)
            + r * (u_ref[s_c, 256:384] + bh_n1)
        )
        z = jax.nn.sigmoid(
            (xg_ref[k, s_b, 128:256].astype(jnp.float32) + b_z1) + u_ref[s_c, 128:256]
        )
        h_prev = h_carry_ref[s_c, :]
        h_new = n + z * (h_prev - n)
        h_cur = jnp.where(t_abs < lens_ref[s_b, :], h_new, 0.0)
        h_carry_ref[s_c, :] = h_cur
        h_m = h_cur.astype(jnp.bfloat16)
        h_cur_m_ref[s_c, :] = h_m
        h_out_ref[k, s_b, :] = h_m


def _gru_fwd_pallas(
    xg_tb: jax.Array,  # [T, B_pad, 384] bf16
    wh_bf: jax.Array,  # [128, 384] bf16
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    lens_128: jax.Array,  # [B_pad, 128] i32
    *,
    bt: int,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    t_total = int(xg_tb.shape[0])
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU T={t_total}"
    n_chunks = t_total // _T_CHUNK
    B_pad = xg_tb.shape[1]
    n_b = B_pad // bt
    dual256 = bt == 512
    cohort_bt = 256 if dual256 else bt
    v_tile = min(32, cohort_bt)
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    def _kernel(*refs):
        xg_ref, wh_ref, bx_ref, bh_ref, lens_ref, tile_max_len_ref = refs[0:6]
        h_out_ref, h_bnd_ref = refs[6:8]
        bi = pl.program_id(0)
        ci = pl.program_id(1)
        t_base = ci * _T_CHUNK
        max_len = tile_max_len_ref[bi]
        c_step = min(64, cohort_bt)
        z_out = jnp.zeros((c_step, 128), dtype=jnp.bfloat16)

        if dual256:
            h_carry_a, h_carry_b, h_cur_m_a, h_cur_m_b, u_a_buf, u_b_buf = refs[8:14]

            @pl.when(ci == 0)
            def _zero_h_dual():
                _zero_2d_tiled(h_carry_a, 256, 128, jnp.float32)
                _zero_2d_tiled(h_carry_b, 256, 128, jnp.float32)
                _zero_2d_tiled(h_cur_m_a, 256, 128, jnp.bfloat16)
                _zero_2d_tiled(h_cur_m_b, 256, 128, jnp.bfloat16)
                _zero_2d_tiled(u_a_buf, 256, 384, jnp.float32)

        else:
            h_carry, h_cur_m, u_buf = refs[8:11]

            @pl.when(ci == 0)
            def _zero_h_single():
                _zero_2d_tiled(h_carry, bt, 128, jnp.float32)
                _zero_2d_tiled(h_cur_m, bt, 128, jnp.bfloat16)

        @pl.when(t_base >= max_len)
        def _skip_inactive_chunk():
            for r0 in range(0, bt, c_step):
                h_bnd_ref[0, r0 : r0 + c_step, :] = z_out
            for k in range(_T_CHUNK):
                for r0 in range(0, bt, c_step):
                    h_out_ref[k, r0 : r0 + c_step, :] = z_out

        @pl.when(t_base < max_len)
        def _run_active_chunk():
            wh = wh_ref[...]
            bx_r1 = bx_ref[:, 0:128][0:1, :]
            bx_z1 = bx_ref[:, 128:256][0:1, :]
            bx_n1 = bx_ref[:, 256:384][0:1, :]
            bh_r1 = bh_ref[:, 0:128][0:1, :]
            bh_z1 = bh_ref[:, 128:256][0:1, :]
            bh_n1 = bh_ref[:, 256:384][0:1, :]
            b_r1 = bx_r1 + bh_r1
            b_z1 = bx_z1 + bh_z1

            # Save exact chunk-entry boundary h_{t_base - 1} (VREG-safe tiled copy)
            if dual256:
                for r0 in range(0, 256, c_step):
                    h_bnd_ref[0, r0 : r0 + c_step, :] = h_cur_m_a[r0 : r0 + c_step, :]
                    h_bnd_ref[0, 256 + r0 : 256 + r0 + c_step, :] = h_cur_m_b[r0 : r0 + c_step, :]
            else:
                for r0 in range(0, bt, c_step):
                    h_bnd_ref[0, r0 : r0 + c_step, :] = h_cur_m[r0 : r0 + c_step, :]

            def _step_k(k: Any) -> None:
                t_abs = t_base + k
                if dual256:
                    u_b_buf[...] = lax.dot_general(
                        h_cur_m_b[...],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    _gru_tb_fwd_vpu_cohort(
                        xg_ref,
                        u_a_buf,
                        h_carry_a,
                        h_cur_m_a,
                        h_out_ref,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        c_off=0,
                        cohort_bt=256,
                        v_tile=v_tile,
                    )
                    u_a_buf[...] = lax.dot_general(
                        h_cur_m_a[...],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    _gru_tb_fwd_vpu_cohort(
                        xg_ref,
                        u_b_buf,
                        h_carry_b,
                        h_cur_m_b,
                        h_out_ref,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        c_off=256,
                        cohort_bt=256,
                        v_tile=v_tile,
                    )
                else:
                    u_buf[...] = lax.dot_general(
                        h_cur_m[...],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    _gru_tb_fwd_vpu_cohort(
                        xg_ref,
                        u_buf,
                        h_carry,
                        h_cur_m,
                        h_out_ref,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        c_off=0,
                        cohort_bt=bt,
                        v_tile=v_tile,
                    )

            @pl.when(t_base + _T_CHUNK <= max_len)
            def _full8():
                for k in range(_T_CHUNK):
                    _step_k(k)

            @pl.when(t_base + _T_CHUNK > max_len)
            def _partial_tail():
                rem_steps = max_len - t_base

                def _tail_step(k, _):
                    _step_k(k)

                lax.fori_loop(0, rem_steps, _tail_step, None)

                def _zero_tail_k(k, _):
                    for r0 in range(0, bt, c_step):
                        h_out_ref[k, r0 : r0 + c_step, :] = z_out

                lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_k, None)
                if dual256:
                    _zero_2d_tiled(h_carry_a, 256, 128, jnp.float32)
                    _zero_2d_tiled(h_carry_b, 256, 128, jnp.float32)
                    _zero_2d_tiled(h_cur_m_a, 256, 128, jnp.bfloat16)
                    _zero_2d_tiled(h_cur_m_b, 256, 128, jnp.bfloat16)
                    _zero_2d_tiled(u_a_buf, 256, 384, jnp.float32)
                else:
                    _zero_2d_tiled(h_carry, bt, 128, jnp.float32)
                    _zero_2d_tiled(h_cur_m, bt, 128, jnp.bfloat16)

    scratch_shapes: tuple[Any, ...]
    if dual256:
        scratch_shapes = (
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.bfloat16),
            pltpu.VMEM((256, 128), jnp.bfloat16),
            pltpu.VMEM((256, 384), jnp.float32),
            pltpu.VMEM((256, 384), jnp.float32),
        )
    else:
        scratch_shapes = (
            pltpu.VMEM((bt, 128), jnp.float32),
            pltpu.VMEM((bt, 128), jnp.bfloat16),
            pltpu.VMEM((bt, 384), jnp.float32),
        )

    interpret_arg = _resolve_interpret_arg(interpret)
    return pl.pallas_call(
        _kernel,
        name="hydra_event_gru_tb_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((t_total, B_pad, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_chunks, B_pad, 128), jnp.bfloat16),
        ),
        grid=(n_b, n_chunks),
        in_specs=[
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, ci: (ci, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((bt, 128), lambda bi, ci: (bi, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, ci: (ci, bi, 0)),
            pl.BlockSpec((1, bt, 128), lambda bi, ci: (ci, bi, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel", "arbitrary"),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(xg_tb, wh_bf, bx_8, bh_8, lens_128, tile_max_len)


def _gru_tb_bwd_vpu_cohort(
    xg_ref,
    u_buf,
    dh_ref,
    hprev_buf,
    dxg_out,
    dpreh_buf,
    dh_z_ref,
    dh_u_ref,
    db_regs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    lens_ref,
    b_r1: jax.Array,
    b_z1: jax.Array,
    bh_n1: jax.Array,
    bx_n1: jax.Array,
    *,
    k: Any,
    sk: Any,
    t_abs: Any,
    c_off: int,
    cohort_bt: int,
    v_tile: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-spill `(v_tile, 128)` cohort Bwd GRU step with pure register bias accumulation."""
    dbr, dbz, dbn, dbhn = db_regs
    for sub in range(0, cohort_bt, v_tile):
        s_c = slice(sub, sub + v_tile)
        s_b = slice(c_off + sub, c_off + sub + v_tile)
        s_sk = pl.ds(sk * cohort_bt + sub, v_tile)
        s_k = pl.ds(k * cohort_bt + sub, v_tile)

        dh_sum = dh_ref[k, s_b, :].astype(jnp.float32) + dh_z_ref[s_c, :] + dh_u_ref[s_c, :]
        dh_tot = jnp.where(t_abs < lens_ref[s_b, :], dh_sum, 0.0)

        z = jax.nn.sigmoid(
            (xg_ref[k, s_b, 128:256].astype(jnp.float32) + b_z1) + u_buf[s_sk, 128:256]
        )
        dh_z = dh_tot * z
        dh_z_ref[s_c, :] = dh_z
        dh_1mz = dh_tot - dh_z
        dz_scale = dh_z * (1.0 - z)

        r = jax.nn.sigmoid((xg_ref[k, s_b, 0:128].astype(jnp.float32) + b_r1) + u_buf[s_sk, 0:128])
        hn_in = u_buf[s_sk, 256:384] + bh_n1
        n = jnp.tanh((r * hn_in + bx_n1) + xg_ref[k, s_b, 256:384].astype(jnp.float32))

        h_prev = hprev_buf[s_k, :].astype(jnp.float32)
        dz_pre = dz_scale * (h_prev - n)
        dz_m = dz_pre.astype(jnp.bfloat16)
        dxg_out[k, s_b, 128:256] = dz_m
        dpreh_buf[s_k, 128:256] = dz_m
        dbz = dbz + _sum_v(dz_pre)

        dn_pre = dh_1mz * (1.0 - n * n)
        dxg_out[k, s_b, 256:384] = dn_pre.astype(jnp.bfloat16)
        dbn = dbn + _sum_v(dn_pre)

        dhn_pre = dn_pre * r
        dpreh_buf[s_k, 256:384] = dhn_pre.astype(jnp.bfloat16)
        dbhn = dbhn + _sum_v(dhn_pre)

        dr_pre = dhn_pre * hn_in * (1.0 - r)
        dr_m = dr_pre.astype(jnp.bfloat16)
        dxg_out[k, s_b, 0:128] = dr_m
        dpreh_buf[s_k, 0:128] = dr_m
        dbr = dbr + _sum_v(dr_pre)
    return dbr, dbz, dbn, dbhn


def _gru_bwd_pallas(
    xg_tb: jax.Array,  # [T, B_pad, 384] bf16
    h_all_tb: jax.Array,  # [T, B_pad, 128] bf16
    h_bnd_tb: jax.Array,  # [n_chunks, B_pad, 128] bf16 (exact chunk-entry h_{t_base-1})
    dh_all_tb: jax.Array,  # [T, B_pad, 128] bf16
    wh_bf: jax.Array,  # [128, 384] bf16
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    lens_128: jax.Array,  # [B_pad, 128] i32
    *,
    bt: int,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
):
    t_total = int(xg_tb.shape[0])
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU T={t_total}"
    n_chunks = t_total // _T_CHUNK
    B_pad = xg_tb.shape[1]
    n_b = B_pad // bt
    dual256 = bt == 512
    cohort_bt = 256 if dual256 else bt
    v_tile = min(32, cohort_bt)
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    def _bwd_kernel(*refs):
        (
            xg_ref,
            h_ref,
            hbnd_ref,
            dh_ref,
            wh_ref,
            bx_ref,
            bh_ref,
            lens_ref,
            tile_max_len_ref,
        ) = refs[0:9]
        dxg_out, dwh_out, dbx_out, dbh_out = refs[9:13]
        if dual256:
            (
                dh_z_a,
                dh_z_b,
                dh_u_a,
                dh_u_b,
                dwh_acc,
                db4_acc,
                hprev_a,
                hprev_b,
                dpreh_a,
                dpreh_b,
                u_a_buf,
                u_b_buf,
                wh_t_buf,
            ) = refs[13:26]
        else:
            (
                dh_z_buf,
                dh_u_buf,
                dwh_acc,
                db4_acc,
                hprev_buf,
                dpreh_buf,
                u_buf,
                wh_t_buf,
            ) = refs[13:21]

        bi = pl.program_id(0)
        rc = pl.program_id(1)
        t_base = (n_chunks - 1 - rc) * _T_CHUNK
        max_len = tile_max_len_ref[bi]
        c_step = min(64, cohort_bt)
        z_step = min(32, cohort_bt)
        z_dxg = jnp.zeros((z_step, 128), dtype=jnp.bfloat16)

        @pl.when((bi == 0) & (rc == 0))
        def _init_global():
            dwh_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            for slot in range(4):
                db4_acc[slot, :, :] = jnp.zeros((8, 128), dtype=jnp.float32)
            wh_t_buf[...] = jnp.swapaxes(wh_ref[...], 0, 1)

        @pl.when(rc == 0)
        def _init_seq():
            if dual256:
                _zero_2d_tiled(dh_z_a, 256, 128, jnp.float32)
                _zero_2d_tiled(dh_z_b, 256, 128, jnp.float32)
                _zero_2d_tiled(dh_u_a, 256, 128, jnp.float32)
                _zero_2d_tiled(dh_u_b, 256, 128, jnp.float32)
            else:
                _zero_2d_tiled(dh_z_buf, bt, 128, jnp.float32)
                _zero_2d_tiled(dh_u_buf, bt, 128, jnp.float32)

        @pl.when(t_base >= max_len)
        def _skip_inactive_bwd():
            for k in range(_T_CHUNK):
                for r0 in range(0, bt, z_step):
                    s_r = slice(r0, r0 + z_step)
                    dxg_out[k, s_r, 0:128] = z_dxg
                    dxg_out[k, s_r, 128:256] = z_dxg
                    dxg_out[k, s_r, 256:384] = z_dxg

        @pl.when(t_base < max_len)
        def _run_active_bwd():
            wh = wh_ref[...]
            wh_t = wh_t_buf[...]
            bx_r1 = bx_ref[:, 0:128][0:1, :]
            bx_z1 = bx_ref[:, 128:256][0:1, :]
            bx_n1 = bx_ref[:, 256:384][0:1, :]
            bh_r1 = bh_ref[:, 0:128][0:1, :]
            bh_z1 = bh_ref[:, 128:256][0:1, :]
            bh_n1 = bh_ref[:, 256:384][0:1, :]
            b_r1 = bx_r1 + bh_r1
            b_z1 = bx_z1 + bh_z1

            if dual256:
                for r0 in range(0, 256, c_step):
                    hprev_a[r0 : r0 + c_step, :] = hbnd_ref[0, r0 : r0 + c_step, :]
                    hprev_b[r0 : r0 + c_step, :] = hbnd_ref[0, 256 + r0 : 256 + r0 + c_step, :]
                for k in range(1, _T_CHUNK):
                    for r0 in range(0, 256, c_step):
                        dst_c = slice(k * 256 + r0, k * 256 + r0 + c_step)
                        hprev_a[dst_c, :] = h_ref[k - 1, r0 : r0 + c_step, :]
                        hprev_b[dst_c, :] = h_ref[k - 1, 256 + r0 : 256 + r0 + c_step, :]
            else:
                for r0 in range(0, bt, c_step):
                    hprev_buf[r0 : r0 + c_step, :] = hbnd_ref[0, r0 : r0 + c_step, :]
                for k in range(1, _T_CHUNK):
                    for r0 in range(0, bt, c_step):
                        hprev_buf[k * bt + r0 : k * bt + r0 + c_step, :] = h_ref[
                            k - 1, r0 : r0 + c_step, :
                        ]

            def _bwd_step_k(
                k: Any,
                sk: Any,
                db_regs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                t_abs = t_base + k
                if dual256:
                    db_regs = _gru_tb_bwd_vpu_cohort(
                        xg_ref,
                        u_a_buf,
                        dh_ref,
                        hprev_a,
                        dxg_out,
                        dpreh_a,
                        dh_z_a,
                        dh_u_a,
                        db_regs,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        sk=sk,
                        t_abs=t_abs,
                        c_off=0,
                        cohort_bt=256,
                        v_tile=v_tile,
                    )
                    dh_u_a[...] = lax.dot_general(
                        dpreh_a[pl.ds(k * 256, 256), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    db_regs = _gru_tb_bwd_vpu_cohort(
                        xg_ref,
                        u_b_buf,
                        dh_ref,
                        hprev_b,
                        dxg_out,
                        dpreh_b,
                        dh_z_b,
                        dh_u_b,
                        db_regs,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        sk=sk,
                        t_abs=t_abs,
                        c_off=256,
                        cohort_bt=256,
                        v_tile=v_tile,
                    )
                    dh_u_b[...] = lax.dot_general(
                        dpreh_b[pl.ds(k * 256, 256), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                else:
                    db_regs = _gru_tb_bwd_vpu_cohort(
                        xg_ref,
                        u_buf,
                        dh_ref,
                        hprev_buf,
                        dxg_out,
                        dpreh_buf,
                        dh_z_buf,
                        dh_u_buf,
                        db_regs,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        sk=sk,
                        t_abs=t_abs,
                        c_off=0,
                        cohort_bt=bt,
                        v_tile=v_tile,
                    )
                    dh_u_buf[...] = lax.dot_general(
                        dpreh_buf[pl.ds(k * bt, bt), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                return db_regs

            z8 = jnp.zeros((8, 128), dtype=jnp.float32)

            @pl.when(t_base + _T_CHUNK <= max_len)
            def _bwd_full8():
                db_regs = (z8, z8, z8, z8)
                for sub_off in (4, 0):
                    if dual256:
                        u_a_buf[...] = lax.dot_general(
                            hprev_a[pl.ds(sub_off * 256, 4 * 256), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        u_b_buf[...] = lax.dot_general(
                            hprev_b[pl.ds(sub_off * 256, 4 * 256), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                    else:
                        u_buf[...] = lax.dot_general(
                            hprev_buf[pl.ds(sub_off * bt, 4 * bt), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                    for rev_s in range(4):
                        sk = 3 - rev_s
                        db_regs = _bwd_step_k(sub_off + sk, sk, db_regs)
                dbr, dbz, dbn, dbhn = db_regs
                db4_acc[0, :, :] = db4_acc[0, :, :] + dbr
                db4_acc[1, :, :] = db4_acc[1, :, :] + dbz
                db4_acc[2, :, :] = db4_acc[2, :, :] + dbn
                db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn

            @pl.when(t_base + _T_CHUNK > max_len)
            def _bwd_partial_tail():
                rem_steps = max_len - t_base

                def _zero_tail_dpre(k, _):
                    for r0 in range(0, bt, z_step):
                        s_r = slice(r0, r0 + z_step)
                        dxg_out[k, s_r, 0:128] = z_dxg
                        dxg_out[k, s_r, 128:256] = z_dxg
                        dxg_out[k, s_r, 256:384] = z_dxg
                    if dual256:
                        for r0 in range(0, 256, z_step):
                            s_k = pl.ds(k * 256 + r0, z_step)
                            dpreh_a[s_k, 0:128] = z_dxg
                            dpreh_a[s_k, 128:256] = z_dxg
                            dpreh_a[s_k, 256:384] = z_dxg
                            dpreh_b[s_k, 0:128] = z_dxg
                            dpreh_b[s_k, 128:256] = z_dxg
                            dpreh_b[s_k, 256:384] = z_dxg
                    else:
                        for r0 in range(0, bt, z_step):
                            s_k = pl.ds(k * bt + r0, z_step)
                            dpreh_buf[s_k, 0:128] = z_dxg
                            dpreh_buf[s_k, 128:256] = z_dxg
                            dpreh_buf[s_k, 256:384] = z_dxg

                lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_dpre, None)

                n_hi = jnp.maximum(rem_steps - jnp.int32(4), jnp.int32(0))
                n_lo = jnp.minimum(rem_steps, jnp.int32(4))

                @pl.when(n_hi > 0)
                def _hoist_hi():
                    if dual256:
                        u_a_buf[...] = lax.dot_general(
                            hprev_a[pl.ds(4 * 256, 4 * 256), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        u_b_buf[...] = lax.dot_general(
                            hprev_b[pl.ds(4 * 256, 4 * 256), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                    else:
                        u_buf[...] = lax.dot_general(
                            hprev_buf[pl.ds(4 * bt, 4 * bt), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )

                def _hi_step(rev_s, db_regs):
                    sk = n_hi - jnp.int32(1) - rev_s
                    return _bwd_step_k(jnp.int32(4) + sk, sk, db_regs)

                db_regs = lax.fori_loop(0, n_hi, _hi_step, (z8, z8, z8, z8))

                if dual256:
                    u_a_buf[...] = lax.dot_general(
                        hprev_a[pl.ds(0, 4 * 256), :],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    u_b_buf[...] = lax.dot_general(
                        hprev_b[pl.ds(0, 4 * 256), :],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                else:
                    u_buf[...] = lax.dot_general(
                        hprev_buf[pl.ds(0, 4 * bt), :],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )

                def _lo_step(rev_s, db_regs):
                    sk = n_lo - jnp.int32(1) - rev_s
                    return _bwd_step_k(sk, sk, db_regs)

                dbr, dbz, dbn, dbhn = lax.fori_loop(0, n_lo, _lo_step, db_regs)
                db4_acc[0, :, :] = db4_acc[0, :, :] + dbr
                db4_acc[1, :, :] = db4_acc[1, :, :] + dbz
                db4_acc[2, :, :] = db4_acc[2, :, :] + dbn
                db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn

            if dual256:
                dwh_a = lax.dot_general(
                    hprev_a[...],
                    dpreh_a[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                dwh_b = lax.dot_general(
                    hprev_b[...],
                    dpreh_b[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                dwh_acc[...] = dwh_acc[...] + (dwh_a + dwh_b)
            else:
                dwh_acc[...] = dwh_acc[...] + lax.dot_general(
                    hprev_buf[...],
                    dpreh_buf[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

        @pl.when((bi == n_b - 1) & (rc == n_chunks - 1))
        def _flush():
            dwh_out[...] = dwh_acc[...]
            dbx_out[:, 0:128] = db4_acc[0, :, :]
            dbx_out[:, 128:256] = db4_acc[1, :, :]
            dbx_out[:, 256:384] = db4_acc[2, :, :]
            dbh_out[:, 0:128] = db4_acc[0, :, :]
            dbh_out[:, 128:256] = db4_acc[1, :, :]
            dbh_out[:, 256:384] = db4_acc[3, :, :]

    scratch_shapes: tuple[Any, ...]
    if dual256:
        scratch_shapes = (
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((128, 384), jnp.float32),
            pltpu.VMEM((4, 8, 128), jnp.float32),
            pltpu.VMEM((_T_CHUNK * 256, 128), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * 256, 128), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * 256, 384), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * 256, 384), jnp.bfloat16),
            pltpu.VMEM((4 * 256, 384), jnp.float32),
            pltpu.VMEM((4 * 256, 384), jnp.float32),
            pltpu.VMEM((384, 128), jnp.bfloat16),
        )
    else:
        scratch_shapes = (
            pltpu.VMEM((bt, 128), jnp.float32),
            pltpu.VMEM((bt, 128), jnp.float32),
            pltpu.VMEM((128, 384), jnp.float32),
            pltpu.VMEM((4, 8, 128), jnp.float32),
            pltpu.VMEM((_T_CHUNK * bt, 128), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * bt, 384), jnp.bfloat16),
            pltpu.VMEM((4 * bt, 384), jnp.float32),
            pltpu.VMEM((384, 128), jnp.bfloat16),
        )

    interpret_arg = _resolve_interpret_arg(interpret)
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_event_gru_tb_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((t_total, B_pad, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, 384), jnp.float32),
            jax.ShapeDtypeStruct((8, 384), jnp.float32),
            jax.ShapeDtypeStruct((8, 384), jnp.float32),
        ),
        grid=(n_b, n_chunks),
        in_specs=[
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((1, bt, 128), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((bt, 128), lambda bi, rc: (bi, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary", "arbitrary"),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(xg_tb, h_all_tb, h_bnd_tb, dh_all_tb, wh_bf, bx_8, bh_8, lens_128, tile_max_len)


def make_event_gru_vmem_tb_op(
    *,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    dual256: bool | None = None,
):
    """K2_v3 native time-major [T, B, 384] bf16 -> [T, B, 128] bf16 Event-GRU."""
    use_dual = _event_gru_dual256_enabled() if dual256 is None else bool(dual256)

    @jax.custom_vjp
    def _gru_tb_op(
        xg_tb_in: jax.Array,  # [T, B, 384] bf16
        wh: jax.Array,  # [128, 384] f32/bf16
        bx: jax.Array,  # [384] f32
        bh: jax.Array,  # [384] f32
        lens: jax.Array,  # [B] i32
    ) -> jax.Array:
        T, B, _ = xg_tb_in.shape
        assert T in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU T={T}"
        bt, b_pad = _choose_tb_bt(B, dual256=use_dual)
        xg_tb = xg_tb_in.astype(jnp.bfloat16)
        l_pad = jnp.clip(lens.astype(jnp.int32), 0, T)
        if b_pad > B:
            xg_tb = jnp.pad(
                xg_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
            l_pad = jnp.pad(l_pad, (0, b_pad - B))
        lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))
        wh_bf = wh.astype(jnp.bfloat16)
        bx_8 = jnp.broadcast_to(bx.astype(jnp.float32)[None, :], (8, 384))
        bh_8 = jnp.broadcast_to(bh.astype(jnp.float32)[None, :], (8, 384))
        h_tb, _ = _gru_fwd_pallas(
            xg_tb,
            wh_bf,
            bx_8,
            bh_8,
            lens_128,
            bt=bt,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        return h_tb[:, :B, :]

    def _fwd(xg_tb_in, wh, bx, bh, lens):
        T, B, _ = xg_tb_in.shape
        assert T in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU T={T}"
        bt, b_pad = _choose_tb_bt(B, dual256=use_dual)
        xg_tb = xg_tb_in.astype(jnp.bfloat16)
        l_pad = jnp.clip(lens.astype(jnp.int32), 0, T)
        if b_pad > B:
            xg_tb = jnp.pad(
                xg_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
            l_pad = jnp.pad(l_pad, (0, b_pad - B))
        lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))
        wh_bf = wh.astype(jnp.bfloat16)
        bx_8 = jnp.broadcast_to(bx.astype(jnp.float32)[None, :], (8, 384))
        bh_8 = jnp.broadcast_to(bh.astype(jnp.float32)[None, :], (8, 384))
        h_tb, h_bnd = _gru_fwd_pallas(
            xg_tb,
            wh_bf,
            bx_8,
            bh_8,
            lens_128,
            bt=bt,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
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
        bt, b_pad = _choose_tb_bt(B, dual256=use_dual)
        dh_tb = dh_tb_in.astype(jnp.bfloat16)
        if b_pad > B:
            dh_tb = jnp.pad(
                dh_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
        dxg_tb, dwh, dbx_8, dbh_8 = _gru_bwd_pallas(
            xg_tb,
            h_tb,
            h_bnd,
            dh_tb,
            wh_bf,
            bx_8,
            bh_8,
            lens_128,
            bt=bt,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        return (
            dxg_tb[:, :B, :].astype(dt_xg.dtype),
            dwh.astype(dt_wh.dtype),
            jnp.sum(dbx_8, axis=0).astype(dt_bx.dtype),
            jnp.sum(dbh_8, axis=0).astype(dt_bh.dtype),
            None,
        )

    _gru_tb_op.defvjp(_fwd, _bwd)
    _gru_tb_op.dual256 = use_dual  # type: ignore[attr-defined]
    return _gru_tb_op


def make_event_gru_vmem_op(
    *,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    dual256: bool | None = None,
):
    """Legacy [B, 72, 384] f32 wrapper preserved for standalone unit tests."""
    tb_op = make_event_gru_vmem_tb_op(
        interpret=interpret, lp_scheduler=lp_scheduler, dual256=dual256
    )

    def _gru_op(x_gates, wh, bx, bh, t_active):
        xg_tb = jnp.swapaxes(x_gates.astype(jnp.bfloat16), 0, 1)
        lens = jnp.sum(t_active.astype(jnp.int32), axis=-1)
        h_tb = tb_op(xg_tb, wh, bx, bh, lens)
        return jnp.swapaxes(h_tb.astype(jnp.float32), 0, 1)

    return _gru_op


# Part B: Pass-3 SOL Zero-Spill Single-Cohort VMEM-Fused Full Event-GRU


def _choose_fused_bt(
    B: int,
    W: int,
    *,
    fp32_matmul: bool = False,
    t_total: int = _T_TOTAL,
    dual256: bool | None = None,
) -> tuple[int, int]:
    """Choose Mosaic-legal batch tile `bt in {32, 64, 128, 256, 512}` fitting VMEM budget cleanly.

    - `B <= 32` (`16`, `24`, `32` tail search waves): `bt = 32` (4x less work than `bt = 128`).
    - `32 < B <= 64` (`48`, `64` tail search waves): `bt = 64` (2x less work than `bt = 128`).
    - `64 < B <= 128` (`96`, `128`): `bt = 128` (1 tile; never 2x64 which doubles MXU launches).
    - `B >= 512 and B % 512 == 0` with `HYDRA3_EVENT_GRU_DUAL256=1` (default ON), BF16 MXU, and
      `W <= 384 or (W <= 512 and t_total <= 72)`: `bt = 512` Dual-256 Ping-Pong (`256A + 256B`
      full 256-row MXU fill overlapped 100% with VPU gate math; `43.2/52.2 MiB` Fwd and
      `49.7 MiB` Bwd at `W=256, T=72` << `92 MiB` scoped VMEM).
    - Otherwise `B > 128`: `bt = 256` for `W <= 512 and not fp32_matmul`, else `bt = 128`.
    """
    use_dual = _event_gru_dual256_enabled() if dual256 is None else bool(dual256)
    if B <= 32:
        bt = 32
    elif B <= 64:
        bt = 64
    elif B <= 128 or W > 512 or fp32_matmul:
        bt = 128
    elif (
        use_dual
        and B >= 512
        and (B % 512 == 0)
        and (W <= 384 or (W <= 512 and t_total <= _T_TOTAL))
    ):
        bt = 512
    else:
        bt = 256
    b_pad = ((B + bt - 1) // bt) * bt
    return bt, b_pad


def _build_oh128_unpack_tables() -> tuple[jax.Array, jax.Array, jax.Array]:
    """Static `(1, 128)` u32 `(shift, mask, target)` tables for 3-op branchless 6-hot unpack.

    Column layout matching `model.py` (`event_gru_detail.cuh:67-86`) bit-for-bit:
      cols  0..3  : rel_seat + 1 (bits  0..2 , shift  0, mask  7, target  1..4 )
      col   4     : kind == 0    (always invalid since ev_valid = (kind != 0); mask 0, target 99)
      cols  5..13 : kind         (bits  3..6 , shift  3, mask 15, target  1..9 )
      cols 14..51 : tile37 + 1   (bits  7..12, shift  7, mask 63, target  1..38)
      cols 52..59 : turn_b + 1   (bits 13..16, shift 13, mask 15, target  1..8 )
      cols 60..61 : post_rii + 1 (bits 17..18, shift 17, mask  3, target  1..2 )
      cols 62..65 : chi_geom + 1 (bits 19..21, shift 19, mask  7, target  1..4 )
      cols 66..127: zero pad     (mask 0, target 99)
    When `kind == 0`, packed word is `0`, which never matches any non-zero target.
    """
    c = jnp.arange(128, dtype=jnp.int32)
    shift = jnp.where(
        c < 4,
        0,
        jnp.where(
            (c >= 5) & (c <= 13),
            3,
            jnp.where(
                (c >= 14) & (c <= 51),
                7,
                jnp.where(
                    (c >= 52) & (c <= 59),
                    13,
                    jnp.where(
                        (c >= 60) & (c <= 61),
                        17,
                        jnp.where((c >= 62) & (c <= 65), 19, 0),
                    ),
                ),
            ),
        ),
    ).astype(jnp.uint32)[None, :]
    mask = jnp.where(
        c < 4,
        7,
        jnp.where(
            (c >= 5) & (c <= 13),
            15,
            jnp.where(
                (c >= 14) & (c <= 51),
                63,
                jnp.where(
                    (c >= 52) & (c <= 59),
                    15,
                    jnp.where(
                        (c >= 60) & (c <= 61),
                        3,
                        jnp.where((c >= 62) & (c <= 65), 7, 0),
                    ),
                ),
            ),
        ),
    ).astype(jnp.uint32)[None, :]
    target = jnp.where(
        c < 4,
        c + 1,
        jnp.where(
            (c >= 5) & (c <= 13),
            c - 4,
            jnp.where(
                (c >= 14) & (c <= 51),
                c - 13,
                jnp.where(
                    (c >= 52) & (c <= 59),
                    c - 51,
                    jnp.where(
                        (c >= 60) & (c <= 61),
                        c - 59,
                        jnp.where((c >= 62) & (c <= 65), c - 61, 99),
                    ),
                ),
            ),
        ),
    ).astype(jnp.uint32)[None, :]
    return shift, mask, target


def _unpack_oh128_chunk_into(
    ev_tb_buf,
    oh128_dst,
    t_base: Any,
    dst_row_base: Any,
    oh_shift: jax.Array,
    oh_mask: jax.Array,
    oh_target: jax.Array,
    *,
    bt: int,
    mat_dtype: Any = jnp.bfloat16,
    col_base: int = 0,
    dst_slot: Any = None,
) -> None:
    """Zero-spill 3-op branchless unpack of `[8, bt]` u32 into `oh128_dst[dst_row_base:+8*bt, 128]`.

    Pre-cleans all 6 fields into 22 bits on 1-VREG `(8, 128)` tiles (`0` iff `kind == 0`),
    performs one XLU `(128, 128)` transpose per `(k, 128)` in registers (zero `pk_tr_buf` VMEM
    roundtrip!), and evaluates `(((p >> oh_shift) & oh_mask) == oh_target)` on
    `(min(64, bt), 128)` slices (3 VALU ops vs 29, peak <= 27 VREGs, zero 1D/3D reshapes).
    """
    u32 = jnp.uint32
    q_step = min(64, bt)
    q_end = min(bt, 128)

    for c0 in range(0, max(bt, 128), 128):
        pk_8 = ev_tb_buf[pl.ds(t_base, _T_CHUNK), pl.ds(col_base + c0, 128)]  # [8, 128]
        rel_seat = (pk_8 & u32(3)).astype(jnp.int32)
        raw_kind = ((pk_8 >> u32(2)) & u32(15)).astype(jnp.int32)
        kind = jnp.where(raw_kind > 9, 0, raw_kind)
        tile37 = jnp.minimum(((pk_8 >> u32(6)) & u32(63)).astype(jnp.int32), 37)
        post_rii = ((pk_8 >> u32(12)) & u32(1)).astype(jnp.int32)
        turn_b = ((pk_8 >> u32(13)) & u32(7)).astype(jnp.int32)
        meld_lo = ((pk_8 >> u32(16)) & u32(63)).astype(jnp.int32)

        face = jnp.where(
            tile37 < 34,
            tile37,
            jnp.where(
                tile37 == 34, 4, jnp.where(tile37 == 35, 13, jnp.where(tile37 == 36, 22, -1))
            ),
        )
        diff = face - meld_lo
        chi_ok = (
            (kind == 3) & (face >= 0) & (face < 27) & (meld_lo < 27) & (diff >= 0) & (diff <= 2)
        )
        chi_geom = jnp.where(chi_ok, diff + 1, 0)

        packed6_raw = (
            (rel_seat + 1).astype(u32)
            | (kind.astype(u32) << u32(3))
            | ((tile37 + 1).astype(u32) << u32(7))
            | ((turn_b + 1).astype(u32) << u32(13))
            | ((post_rii + 1).astype(u32) << u32(17))
            | ((chi_geom + 1).astype(u32) << u32(19))
        )
        packed6 = jnp.where(kind != 0, packed6_raw, u32(0))

        for k in range(_T_CHUNK):
            pk_tr = jnp.swapaxes(jnp.broadcast_to(packed6[k : k + 1, :], (128, 128)), 0, 1)
            row_k = dst_row_base + k * bt + c0
            for q in range(0, q_end, q_step):
                p = pk_tr[q : q + q_step, :]
                oh = (((p >> oh_shift) & oh_mask) == oh_target).astype(mat_dtype)
                if dst_slot is None:
                    oh128_dst[pl.ds(row_k + q, q_step), :] = oh
                else:
                    oh128_dst[dst_slot, pl.ds(row_k + q, q_step), :] = oh


@overload
def compute_next_info(
    events_u32: jax.Array, event_lens: jax.Array, *, return_has_next: Literal[False] = False
) -> jax.Array: ...


@overload
def compute_next_info(
    events_u32: jax.Array, event_lens: jax.Array, *, return_has_next: Literal[True]
) -> tuple[jax.Array, jax.Array]: ...


def compute_next_info(
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    return_has_next: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Compute exact retrospective next-informative event index `[B, T]` int32 (+ optional `c_t`).

    For each valid event `t < lens[b]`:
      - `t_last_valid = max(lens[b] - 1, 0)` (strictly `< lens[b]` when `lens[b] > 0`, never `T - 1`).
      - If `kind[t] in {0, 9}` (`Pad` or `DoraReveal`): `has_next[b, t] = False`,
        `next_info[b, t] = t_last_valid`.
      - Else (`1 <= kind[t] <= 8`): smallest `t' >= start_search` with `t' < lens[b]`,
        `rel_seat[t'] == rel_seat[t]`, and `kind[t'] in {1, 3, 4, 5, 6, 7, 8}` (`DiscTed`,
        `Chi`, `Pon`, `Daiminkan`, `Kakan`, `Ankan`, `Riichi`; excluding `Pad=0`, `DiscTsumo=2`,
        `DoraReveal=9`), where `start_search = t + 2` if `kind[t] == 8` (skips the paired
        Riichi declaration discard at `t + 1`) else `t + 1`.
      - Uses sentinel `T` in the reverse `associative_scan` so `has_next = is_player_ev & (raw_next < lens)`
        distinguishes a genuine informative event at `t' == lens[b] - 1` (`c_t = 1`) from a
        right-censored fallback (`c_t = 0`), while `next_info = where(has_next, raw_next, t_last_valid)`
        remains 100% bit-identical for legacy callers.
    Depends ONLY on `(rel_seat, kind, lens)` — 100% strictly S3 suit-equivariant.
    """
    B, T = events_u32.shape
    packed = events_u32.astype(jnp.uint32)
    lens = jnp.clip(event_lens.astype(jnp.int32), 0, T)
    t_last = jnp.maximum(lens - jnp.int32(1), jnp.int32(0))  # [B] i32

    rel_seat = (packed & jnp.uint32(3)).astype(jnp.int32)  # [B, T]
    raw_kind = ((packed >> jnp.uint32(2)) & jnp.uint32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)  # [B, T]

    t_idx = jnp.arange(T, dtype=jnp.int32)[None, :]  # [1, T]
    t_valid = t_idx < lens[:, None]  # [B, T]
    is_info_any = t_valid & (kind >= 1) & (kind <= 8) & (kind != 2)  # [B, T]

    t_idx_tb = jnp.arange(T, dtype=jnp.int32)[:, None]  # [T, 1]
    t_last_1b = t_last[None, :]  # [1, B]
    lens_1b = lens[None, :]  # [1, B]
    rel_tb = jnp.swapaxes(rel_seat, 0, 1)  # [T, B]
    info_tb = jnp.swapaxes(is_info_any, 0, 1)  # [T, B]
    seats_4 = jnp.arange(4, dtype=jnp.int32)[:, None, None]  # [4, 1, 1]
    is_info_4tb = info_tb[None, :, :] & (rel_tb[None, :, :] == seats_4)  # [4, T, B]
    sentinel = jnp.int32(T)
    cand_4tb = jnp.where(is_info_4tb, t_idx_tb[None, :, :], sentinel)

    # Parallel reverse suffix-min: next_ge[s, t, b] = min {t' >= t : is_info[s, t', b]} U {T}
    next_ge_4tb = lax.associative_scan(jnp.minimum, cand_4tb, axis=1, reverse=True)

    pad1 = jnp.full((4, 1, B), sentinel, dtype=jnp.int32)
    next_p1_4tb = jnp.concatenate([next_ge_4tb[:, 1:, :], pad1], axis=1) if T >= 1 else next_ge_4tb
    if T >= 2:
        pad2 = jnp.full((4, 2, B), sentinel, dtype=jnp.int32)
        next_p2_4tb = jnp.concatenate([next_ge_4tb[:, 2:, :], pad2], axis=1)
    else:
        next_p2_4tb = jnp.full((4, T, B), sentinel, dtype=jnp.int32)

    s0 = rel_tb == 0
    s1 = rel_tb == 1
    s2 = rel_tb == 2
    p1_tb = jnp.where(
        s0,
        next_p1_4tb[0],
        jnp.where(s1, next_p1_4tb[1], jnp.where(s2, next_p1_4tb[2], next_p1_4tb[3])),
    )
    p2_tb = jnp.where(
        s0,
        next_p2_4tb[0],
        jnp.where(s1, next_p2_4tb[1], jnp.where(s2, next_p2_4tb[2], next_p2_4tb[3])),
    )
    kind_tb = jnp.swapaxes(kind, 0, 1)
    t_valid_tb = jnp.swapaxes(t_valid, 0, 1)

    is_player_ev = t_valid_tb & (kind_tb >= 1) & (kind_tb <= 8)
    raw_next_tb = jnp.where(kind_tb == 8, p2_tb, p1_tb)
    has_next_tb = is_player_ev & (raw_next_tb < lens_1b)
    next_tb = jnp.where(has_next_tb, raw_next_tb, t_last_1b)
    next_bt = jnp.swapaxes(next_tb, 0, 1)
    if return_has_next:
        return next_bt, jnp.swapaxes(has_next_tb, 0, 1)
    return next_bt


def _pack_scatter_meta_n(
    ev_n: jax.Array,  # [N, 128] u32 (N % 8 == 0)
    ln_n: jax.Array,  # [N, 128] i32 (N % 8 == 0)
    *,
    t_total: int = _T_TOTAL,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
) -> jax.Array:
    """Bit-pack `(face+1) | (seat_code<<6) | (1<<9) [| ((next_info+1)<<10) [| (c_t<<17)]]` into u32."""
    u32 = jnp.uint32
    t128 = jnp.arange(128, dtype=jnp.int32)[None, :]
    t_act = (t128 < ln_n) & (t128 < t_total)
    rel_seat = (ev_n & u32(3)).astype(jnp.int32)
    raw_kind = ((ev_n >> u32(2)) & u32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)
    tile37 = jnp.minimum(((ev_n >> u32(6)) & u32(63)).astype(jnp.int32), 37)
    face = jnp.where(
        tile37 < 34,
        tile37,
        jnp.where(tile37 == 34, 4, jnp.where(tile37 == 35, 13, jnp.where(tile37 == 36, 22, -1))),
    )
    sc_valid = t_act & (kind != 0)
    # DoraReveal (kind == 9) skips seat tokens 34..37
    seat_code = jnp.where(kind <= 8, rel_seat + 1, 0)
    if retro_residual:
        next_idx = ((ev_n >> u32(22)) & u32(0x7F)).astype(jnp.int32)
        c_bit = ((ev_n >> u32(29)) & u32(1)).astype(jnp.int32)
        packed = (
            (face + 1) | (seat_code << 6) | (1 << 9) | ((next_idx + 1) << 10) | (c_bit << 17)
        ).astype(u32)
    elif retro_event_pool:
        next_idx = ((ev_n >> u32(22)) & u32(0x7F)).astype(jnp.int32)
        packed = ((face + 1) | (seat_code << 6) | (1 << 9) | ((next_idx + 1) << 10)).astype(u32)
    else:
        packed = ((face + 1) | (seat_code << 6) | (1 << 9)).astype(u32)
    return jnp.where(sc_valid, packed, u32(0))


def _build_3g_scatter_tables() -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]:
    """Static `(1, 128)` tables for 1-XLU 3-game `[72, 128]` scatter mask construction.

    3-game column layout (`128` lanes = `3*40 + 8` pad):
      cols   0..38  : game 0 tokens 0..38 (col  39 = pad)
      cols  40..78  : game 1 tokens 0..38 (col  79 = pad)
      cols  80..118 : game 2 tokens 0..38 (col 119 = pad)
      cols 120..127 : pad
    Within each game's 39 tokens:
      ctok  0..33 : face + 1   (shift 0, mask 63, target ctok + 1 in 1..34)
      ctok 34..37 : seat_code  (shift 6, mask  7, target ctok - 33 in 1..4)
      ctok 38     : glob_bit   (shift 9, mask  1, target 1)
      pad cols    : mask 0, target 99 (never matches)
    """
    c_idx = jnp.arange(128, dtype=jnp.int32)[None, :]
    ctok = jnp.where(
        c_idx < 40,
        c_idx,
        jnp.where(c_idx < 80, c_idx - 40, jnp.where(c_idx < 120, c_idx - 80, 99)),
    )
    ctok = jnp.where(ctok < _SEQ_LEN, ctok, 99)

    sc_shift = jnp.where(
        ctok < 34,
        0,
        jnp.where(ctok < 38, 6, jnp.where(ctok == 38, 9, 0)),
    ).astype(jnp.uint32)
    sc_mask = jnp.where(
        ctok < 34,
        63,
        jnp.where(ctok < 38, 7, jnp.where(ctok == 38, 1, 0)),
    ).astype(jnp.uint32)
    sc_target = jnp.where(
        ctok < 34,
        ctok + 1,
        jnp.where(ctok < 38, ctok - 33, jnp.where(ctok == 38, 1, 99)),
    ).astype(jnp.uint32)

    gm0_f = (c_idx < 40).astype(jnp.float32)
    gm1_f = ((c_idx >= 40) & (c_idx < 80)).astype(jnp.float32)
    gm2_f = ((c_idx >= 80) & (c_idx < 120)).astype(jnp.float32)
    return sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f


def _build_3g_retro_masks() -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]:
    """Static `(1, 128)` f32 tile (`0..33`) and seat/match (`34..38`) masks for 3 packed games."""
    c = jnp.arange(128, dtype=jnp.int32)[None, :]
    t0 = (c < 34).astype(jnp.float32)
    sm0 = ((c >= 34) & (c < 39)).astype(jnp.float32)
    t1 = ((c >= 40) & (c < 74)).astype(jnp.float32)
    sm1 = ((c >= 74) & (c < 79)).astype(jnp.float32)
    t2 = ((c >= 80) & (c < 114)).astype(jnp.float32)
    sm2 = ((c >= 114) & (c < 119)).astype(jnp.float32)
    return t0, sm0, t1, sm1, t2, sm2


def _apply_retro_slot0_3g(
    p_n: jax.Array,  # [N, 128] u32 with (next_info + 1) packed in bits 10..16
    i0: int,
    i1: int,
    i2: int | None,
    ab_buf,  # [2, ab_rows, 256] mat_dtype
    hp_buf,  # [2, ab_rows, 128] mat_dtype; [slot, 0:128, :] temporarily holds M_mean_3g
    z_t_h: jax.Array,
    slot: int,
    *,
    t_total: int,
    mat_dtype: Any,
) -> None:
    """Populate slot-0 `ab_buf` with `W_retro = (S - I)^T M_mean` on tile cols `0..33` only.

    Reuses `hp_buf[slot, 0:128, :]` (overwritten immediately afterward by `h_stage`) so this
    requires `0` extra VMEM, `0` extra HBM, and `<= 18` peak VREGs across `T in {72, 96, 112}`.
    Seat cols `34..37` and Match col `38` retain exact `M_mean`.
    """
    u32 = jnp.uint32
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if mat_dtype == jnp.float32
        else {"preferred_element_type": jnp.float32}
    )
    t0_m, sm0_m, t1_m, sm1_m, t2_m, sm2_m = _build_3g_retro_masks()
    u_step = 40 if t_total == _T_TOTAL else 48
    u_ranges = tuple((u0, min(u0 + u_step, t_total)) for u0 in range(0, t_total, u_step))

    for g_idx, i_g, tile_m, sm_m in (
        (0, i0, t0_m, sm0_m),
        (1, i1, t1_m, sm1_m),
        (2, i2, t2_m, sm2_m),
    ):
        g_off = g_idx * t_total
        if i_g is None:
            for u0, u1 in u_ranges:
                ab_buf[slot, g_off + u0 : g_off + u1, 0:128] = z_t_h[0 : u1 - u0, :]
            continue
        p_row = p_n[i_g : i_g + 1, :]  # [1, 128] u32
        for u0, u1 in u_ranges:
            uh = u1 - u0
            p_h = jnp.broadcast_to(p_row, (uh, 128))
            nc_h = ((p_h >> u32(10)) & u32(0x7F)).astype(jnp.int32)
            u_col = lax.broadcasted_iota(jnp.int32, (uh, 128), 0) + u0
            t_row = lax.broadcasted_iota(jnp.int32, (uh, 128), 1)
            is_next = (u_col + 1 == nc_h).astype(jnp.float32)
            is_self = ((u_col == t_row) & (nc_h != 0)).astype(jnp.float32)
            s_diff_t = (is_next - is_self).astype(mat_dtype)  # [uh, 128]
            w_retro_h = lax.dot_general(
                s_diff_t,
                hp_buf[slot, 0:128, :],
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )  # [uh, 128] f32
            m_h = hp_buf[slot, u0:u1, :].astype(jnp.float32)
            ab_buf[slot, g_off + u0 : g_off + u1, 0:128] = (w_retro_h * tile_m + m_h * sm_m).astype(
                mat_dtype
            )


def _apply_retro_obs_3g(
    p_n: jax.Array,  # [N, 128] u32 with (next_info + 1) in bits 10..16 and c_t in bit 17
    i0: int,
    i1: int,
    i2: int | None,
    dst_3d,  # [2, ab_rows, 128|256] mat_dtype (writes cols 0:128)
    m_obs_src,  # 2D [M, 128] or 3D [2, ab_rows, 128] mat_dtype holding M_obs_3g in 128 rows
    z_t_h: jax.Array,
    slot: int,
    *,
    t_total: int,
    mat_dtype: Any,
    m_obs_slot: int | None = None,
    m_obs_r0: int = 0,
) -> None:
    """Populate `dst_3d[slot, :, 0:128]` with observed-only `W_retro^obs = (S - I)_obs^T M_obs`.

    Strictly zero on Seat/Match/Pad columns (`34..39, 74..79, 114..127`) and on all right-censored
    occurrences (`c_t == 0`), keeping peak VREGs `<= 18` across `T in {72, 96, 112}`.
    """
    u32 = jnp.uint32
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if mat_dtype == jnp.float32
        else {"preferred_element_type": jnp.float32}
    )
    t0_m, _, t1_m, _, t2_m, _ = _build_3g_retro_masks()
    u_step = 40 if t_total == _T_TOTAL else 48
    u_ranges = tuple((u0, min(u0 + u_step, t_total)) for u0 in range(0, t_total, u_step))

    for g_idx, i_g, tile_m in (
        (0, i0, t0_m),
        (1, i1, t1_m),
        (2, i2, t2_m),
    ):
        g_off = g_idx * t_total
        if i_g is None:
            for u0, u1 in u_ranges:
                dst_3d[slot, g_off + u0 : g_off + u1, 0:128] = z_t_h[0 : u1 - u0, :]
            continue
        p_row = p_n[i_g : i_g + 1, :]  # [1, 128] u32
        for u0, u1 in u_ranges:
            uh = u1 - u0
            p_h = jnp.broadcast_to(p_row, (uh, 128))
            nc_h = ((p_h >> u32(10)) & u32(0x7F)).astype(jnp.int32)
            c_h = ((p_h >> u32(17)) & u32(1)) != u32(0)
            u_col = lax.broadcasted_iota(jnp.int32, (uh, 128), 0) + u0
            t_row = lax.broadcasted_iota(jnp.int32, (uh, 128), 1)
            is_next = ((u_col + 1 == nc_h) & c_h).astype(jnp.float32)
            is_self = ((u_col == t_row) & c_h).astype(jnp.float32)
            s_diff_t = (is_next - is_self).astype(mat_dtype)  # [uh, 128]
            m_obs_tile = (
                m_obs_src[m_obs_slot, 0:128, :]
                if m_obs_slot is not None
                else m_obs_src[m_obs_r0 : m_obs_r0 + 128, :]
            )
            w_retro_h = lax.dot_general(
                s_diff_t,
                m_obs_tile,
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )  # [uh, 128] f32
            dst_3d[slot, g_off + u0 : g_off + u1, 0:128] = (w_retro_h * tile_m).astype(mat_dtype)


def _build_a_both_3g_T_into(
    p_n: jax.Array,  # [N, 128] u32 bit-packed scatter metadata
    i0: int,
    i1: int,
    i2: int | None,  # None for 2-game tail (slot 2 masked to exact 0)
    sc_shift: jax.Array,
    sc_mask: jax.Array,
    sc_target: jax.Array,
    gm0_f: jax.Array,
    gm1_f: jax.Array,
    gm2_f: jax.Array,
    z40_u32: jax.Array,
    z8_u32: jax.Array,
    h_stage,
    z_t_h: jax.Array,
    ab_buf,  # [2, ab_rows, 256] mat_dtype (rows 3*t_total:ab_rows pre-zeroed)
    hp_buf,  # [2, ab_rows, 128] mat_dtype (rows 3*t_total:ab_rows pre-zeroed)
    slot: int,
    *,
    t_total: int = _T_TOTAL,
    mat_dtype: Any = jnp.bfloat16,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    m_obs_buf: Any = None,
    ab_retro_buf: Any = None,
) -> jax.Array | None:
    """1-XLU zero-spill 3-game scatter matrix builder with baked `inv_cnt` (`T in {72, 96, 112}`).

    Packs all 3 games (`40 + 40 + 40 + 8 = 128` rows) into ONE `(128, 128)` XLU transpose.
    - For `t_total == 72`: executes the exact bit-identical single-pass `[72, 128]` path (9 VREGs/tile).
    - For `t_total > 72` (`96`, `112`): uses 2-half `(48, 128)` sub-tiling (`<= 6` VREGs/tile,
      staging exact `{0.0, 1.0}` `a_h` in `ab_buf[slot, r0:r1, 128:256]` between Pass 1 and Pass 2
      so peak VREGs stay `<= 15 / 32` with `0` extra VMEM and `0` VREG spills).
    - When `retro_event_pool=True` (legacy replacement): replaces slot-0 tile cols `0..33` with
      `W_retro = (S - I)^T M_mean` using `hp_buf[slot, 0:128, :]` as zero-extra-VMEM scratch while
      keeping Seat/Match cols `34..38` and slot-1 `M_last` bit-identical.
    - When `retro_residual=True` (Report #5 §7.1-7.2): keeps standard `M_mean` in slot 0 and
      `M_last` in slot 1, computes `M_obs` (observed-only `c_t == 1` tile mean) into `m_obs_buf`
      (Fwd) or `hp_buf[slot, 0:128, :]` -> `ab_retro_buf[slot]` (Bwd), and returns `[1, 128]` f32
      tile right-censoring rate `C_f = (cnt - cnt_obs) / max(cnt, 1.0)` (zero on Seat/Match/Pad).
    """
    u32 = jnp.uint32
    p0_40 = jnp.broadcast_to(p_n[i0 : i0 + 1, :], (40, 128))
    p1_40 = jnp.broadcast_to(p_n[i1 : i1 + 1, :], (40, 128))
    p2_40 = jnp.broadcast_to(p_n[i2 : i2 + 1, :], (40, 128)) if i2 is not None else z40_u32
    p_3g = jnp.concatenate([p0_40, p1_40, p2_40, z8_u32], axis=0)  # [128, 128] u32
    p_tr_full = jnp.swapaxes(p_3g, 0, 1)  # [128, 128] u32
    tile_all_m: jax.Array | None = None
    if retro_residual:
        t0_m, _, t1_m, _, t2_m, _ = _build_3g_retro_masks()
        tile_all_m = t0_m + t1_m + t2_m

    c_rate_out: jax.Array | None = None
    if t_total <= _T_TOTAL:
        p_tr = p_tr_full[:t_total, :]  # [72, 128] u32
        a72 = ((p_tr >> sc_shift) & sc_mask) == sc_target  # [72, 128] bool

        # Mean weights with baked inv_cnt (pure axis=0 sublane reduction, ZERO XLU!)
        cnt = jnp.sum(a72.astype(jnp.float32), axis=0, keepdims=True)  # [1, 128] f32
        inv = lax.reciprocal(jnp.maximum(cnt, 1.0))  # [1, 128] f32
        a_sum_f = jnp.where(a72, inv, 0.0)  # [72, 128] f32
        if retro_event_pool and (not retro_residual):
            hp_buf[slot, 0:t_total, :] = a_sum_f.astype(mat_dtype)
            hp_buf[slot, t_total:128, :] = jnp.zeros((128 - t_total, 128), dtype=mat_dtype)
            _apply_retro_slot0_3g(
                p_n,
                i0,
                i1,
                i2,
                ab_buf,
                hp_buf,
                z_t_h,
                slot,
                t_total=t_total,
                mat_dtype=mat_dtype,
            )
        else:
            ab_buf[slot, 0:t_total, 0:128] = (a_sum_f * gm0_f).astype(mat_dtype)
            ab_buf[slot, t_total : 2 * t_total, 0:128] = (a_sum_f * gm1_f).astype(mat_dtype)
            ab_buf[slot, 2 * t_total : 3 * t_total, 0:128] = (a_sum_f * gm2_f).astype(mat_dtype)

        if retro_residual:
            assert tile_all_m is not None
            c72 = ((p_tr >> u32(17)) & u32(1)) != u32(0)
            a_obs72 = a72 & c72
            cnt_obs = jnp.sum(a_obs72.astype(jnp.float32), axis=0, keepdims=True)
            inv_obs = lax.reciprocal(jnp.maximum(cnt_obs, 1.0))
            a_obs_f = jnp.where(a_obs72, inv_obs, 0.0) * tile_all_m
            c_rate_out = (cnt - cnt_obs) * inv * tile_all_m
            z_pad_obs = jnp.zeros((128 - t_total, 128), dtype=mat_dtype)
            if m_obs_buf is not None:
                m_obs_buf[slot * 128 : slot * 128 + t_total, :] = a_obs_f.astype(mat_dtype)
                m_obs_buf[slot * 128 + t_total : slot * 128 + 128, :] = z_pad_obs
            else:
                hp_buf[slot, 0:t_total, :] = a_obs_f.astype(mat_dtype)
                hp_buf[slot, t_total:128, :] = z_pad_obs

        # Last-event selector (pure axis=0 sublane max, ZERO XLU!)
        rt72 = lax.broadcasted_iota(jnp.int32, (t_total, 128), 0)
        t_last = jnp.max(jnp.where(a72, rt72, -1), axis=0, keepdims=True)
        a_last_f = (a72 & (rt72 == t_last)).astype(jnp.float32)
        ab_buf[slot, 0:t_total, 128:256] = (a_last_f * gm0_f).astype(mat_dtype)
        ab_buf[slot, t_total : 2 * t_total, 128:256] = (a_last_f * gm1_f).astype(mat_dtype)
        ab_buf[slot, 2 * t_total : 3 * t_total, 128:256] = (a_last_f * gm2_f).astype(mat_dtype)

        if retro_residual and (ab_retro_buf is not None):
            _apply_retro_obs_3g(
                p_n,
                i0,
                i1,
                i2,
                ab_retro_buf,
                hp_buf,
                z_t_h,
                slot,
                t_total=t_total,
                mat_dtype=mat_dtype,
                m_obs_slot=slot,
            )

        # Direct sliced copy into hp_buf (rows 3*t_total:ab_rows pre-zeroed once per tile)
        hp_buf[slot, 0:t_total, :] = h_stage[i0, :, :]
        hp_buf[slot, t_total : 2 * t_total, :] = h_stage[i1, :, :]
        hp_buf[slot, 2 * t_total : 3 * t_total, :] = h_stage[i2, :, :] if i2 is not None else z_t_h
        return c_rate_out

    # T > 72 (96 or 112): 2-half (<= 48, 128) sub-tiling -> <= 16 peak VREGs in Pass 2, 0 spills!
    sub_ranges = tuple((r0, min(r0 + 48, t_total)) for r0 in range(0, t_total, 48))
    p_slices = [p_tr_full[r0:r1, :] for r0, r1 in sub_ranges]
    cnt = None
    cnt_obs = None
    t_last = None
    for (r0, r1), p_h in zip(sub_ranges, p_slices):
        a_h = ((p_h >> sc_shift) & sc_mask) == sc_target
        a_h_f = a_h.astype(jnp.float32)
        ab_buf[slot, r0:r1, 128:256] = a_h_f.astype(mat_dtype)
        c_h = jnp.sum(a_h_f, axis=0, keepdims=True)
        rt_h = lax.broadcasted_iota(jnp.int32, (r1 - r0, 128), 0) + r0
        tl_h = jnp.max(jnp.where(a_h, rt_h, -1), axis=0, keepdims=True)
        cnt = c_h if cnt is None else (cnt + c_h)
        t_last = tl_h if t_last is None else jnp.maximum(t_last, tl_h)
        if retro_residual:
            c_bit_h = ((p_h >> u32(17)) & u32(1)) != u32(0)
            a_obs_h_f = (a_h & c_bit_h).astype(jnp.float32)
            if m_obs_buf is not None:
                m_obs_buf[slot * 128 + r0 : slot * 128 + r1, :] = a_obs_h_f.astype(mat_dtype)
            else:
                hp_buf[slot, r0:r1, :] = a_obs_h_f.astype(mat_dtype)
            co_h = jnp.sum(a_obs_h_f, axis=0, keepdims=True)
            cnt_obs = co_h if cnt_obs is None else (cnt_obs + co_h)

    assert cnt is not None and t_last is not None
    inv = lax.reciprocal(jnp.maximum(cnt, 1.0))
    inv_obs: jax.Array | None = None
    if retro_residual:
        assert cnt_obs is not None and tile_all_m is not None
        inv_obs = lax.reciprocal(jnp.maximum(cnt_obs, 1.0))
        c_rate_out = (cnt - cnt_obs) * inv * tile_all_m
    for r0, r1 in sub_ranges:
        a_h_f = ab_buf[slot, r0:r1, 128:256].astype(jnp.float32)
        a_sum_f = a_h_f * inv
        if retro_event_pool and (not retro_residual):
            hp_buf[slot, r0:r1, :] = a_sum_f.astype(mat_dtype)
        else:
            ab_buf[slot, r0:r1, 0:128] = (a_sum_f * gm0_f).astype(mat_dtype)
            ab_buf[slot, t_total + r0 : t_total + r1, 0:128] = (a_sum_f * gm1_f).astype(mat_dtype)
            ab_buf[slot, 2 * t_total + r0 : 2 * t_total + r1, 0:128] = (a_sum_f * gm2_f).astype(
                mat_dtype
            )

        rt_h = lax.broadcasted_iota(jnp.int32, (r1 - r0, 128), 0) + r0
        a_last_f = jnp.where(rt_h == t_last, a_h_f, 0.0)
        ab_buf[slot, r0:r1, 128:256] = (a_last_f * gm0_f).astype(mat_dtype)
        ab_buf[slot, t_total + r0 : t_total + r1, 128:256] = (a_last_f * gm1_f).astype(mat_dtype)
        ab_buf[slot, 2 * t_total + r0 : 2 * t_total + r1, 128:256] = (a_last_f * gm2_f).astype(
            mat_dtype
        )

        if retro_residual:
            assert inv_obs is not None and tile_all_m is not None
            if m_obs_buf is not None:
                ao_h = m_obs_buf[slot * 128 + r0 : slot * 128 + r1, :].astype(jnp.float32)
                m_obs_buf[slot * 128 + r0 : slot * 128 + r1, :] = (
                    ao_h * inv_obs * tile_all_m
                ).astype(mat_dtype)
            else:
                ao_h = hp_buf[slot, r0:r1, :].astype(jnp.float32)
                hp_buf[slot, r0:r1, :] = (ao_h * inv_obs * tile_all_m).astype(mat_dtype)

    if retro_event_pool and (not retro_residual):
        hp_buf[slot, t_total:128, :] = jnp.zeros((128 - t_total, 128), dtype=mat_dtype)
        _apply_retro_slot0_3g(
            p_n,
            i0,
            i1,
            i2,
            ab_buf,
            hp_buf,
            z_t_h,
            slot,
            t_total=t_total,
            mat_dtype=mat_dtype,
        )
    elif retro_residual:
        z_pad_obs = jnp.zeros((128 - t_total, 128), dtype=mat_dtype)
        if m_obs_buf is not None:
            m_obs_buf[slot * 128 + t_total : slot * 128 + 128, :] = z_pad_obs
        else:
            hp_buf[slot, t_total:128, :] = z_pad_obs
        if ab_retro_buf is not None:
            _apply_retro_obs_3g(
                p_n,
                i0,
                i1,
                i2,
                ab_retro_buf,
                hp_buf,
                z_t_h,
                slot,
                t_total=t_total,
                mat_dtype=mat_dtype,
                m_obs_slot=slot,
            )

    for r0, r1 in sub_ranges:
        hp_buf[slot, r0:r1, :] = h_stage[i0, r0:r1, :]
        hp_buf[slot, t_total + r0 : t_total + r1, :] = h_stage[i1, r0:r1, :]
        hp_buf[slot, 2 * t_total + r0 : 2 * t_total + r1, :] = (
            h_stage[i2, r0:r1, :] if i2 is not None else z_t_h[0 : r1 - r0, :]
        )
    return c_rate_out


def _gru_fused_fwd_vpu_step(
    xg_buf,
    u_buf,
    h_carry_ref,
    h_cur_m_ref,
    h_out_target,
    lens_ref,
    b_r1: jax.Array,
    b_z1: jax.Array,
    bh_n1: jax.Array,
    bx_n1: jax.Array,
    *,
    k: Any,
    t_abs: Any,
    bt: int,
    mat_dtype: Any,
) -> None:
    """Zero-spill `(32, 128)` single-cohort Fwd GRU gate update (peak <= 20 VREGs)."""
    for sub in range(0, bt, 32):
        s_b = slice(sub, sub + 32)
        s_k = pl.ds(k * bt + sub, 32)
        r = jax.nn.sigmoid((xg_buf[s_k, 0:128] + b_r1) + u_buf[s_b, 0:128])
        n = jnp.tanh((xg_buf[s_k, 256:384] + bx_n1) + r * (u_buf[s_b, 256:384] + bh_n1))
        z = jax.nn.sigmoid((xg_buf[s_k, 128:256] + b_z1) + u_buf[s_b, 128:256])
        h_prev = h_carry_ref[s_b, :]
        h_new = n + z * (h_prev - n)
        h_cur = jnp.where(t_abs < lens_ref[s_b, :], h_new, 0.0)
        h_carry_ref[s_b, :] = h_cur
        h_m = h_cur.astype(mat_dtype)
        h_cur_m_ref[s_b, :] = h_m
        h_out_target[t_abs, s_b, :] = h_m


def _gru_fused_fwd_vpu_cohort(
    xg_c_buf,
    u_c_buf,
    h_carry_c,
    h_cur_m_c,
    h_out_target,
    lens_ref,
    b_r1: jax.Array,
    b_z1: jax.Array,
    bh_n1: jax.Array,
    bx_n1: jax.Array,
    *,
    k: Any,
    t_abs: Any,
    c_off: int,
    half_bt: int,
    mat_dtype: Any,
) -> None:
    """Zero-spill `(32, 128)` Dual-256 cohort Fwd GRU gate update (base-ptr disjoint)."""
    for sub in range(0, half_bt, 32):
        s_c = slice(sub, sub + 32)
        s_b = slice(c_off + sub, c_off + sub + 32)
        s_k = pl.ds(k * half_bt + sub, 32)
        r = jax.nn.sigmoid((xg_c_buf[s_k, 0:128] + b_r1) + u_c_buf[s_c, 0:128])
        n = jnp.tanh((xg_c_buf[s_k, 256:384] + bx_n1) + r * (u_c_buf[s_c, 256:384] + bh_n1))
        z = jax.nn.sigmoid((xg_c_buf[s_k, 128:256] + b_z1) + u_c_buf[s_c, 128:256])
        h_prev = h_carry_c[s_c, :]
        h_new = n + z * (h_prev - n)
        h_cur = jnp.where(t_abs < lens_ref[s_b, :], h_new, 0.0)
        h_carry_c[s_c, :] = h_cur
        h_m = h_cur.astype(mat_dtype)
        h_cur_m_c[s_c, :] = h_m
        h_out_target[t_abs, s_b, :] = h_m


def _fused_event_gru_fwd_dual256_pallas(
    ev_bt_128: jax.Array,  # [B_pad, 128] u32
    lens_128: jax.Array,  # [B_pad, 128] i32
    emb_128: jax.Array,  # [128, 128] mat_dtype
    dw1_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw1_b_8: jax.Array,  # [8, 128] f32
    dw2_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw2_b_8: jax.Array,  # [8, 128] f32
    wx_m: jax.Array,  # [128, 384] mat_dtype
    wh_m: jax.Array,  # [128, 384] mat_dtype
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    wout_m: jax.Array,  # [W, 256] mat_dtype
    *,
    t_total: int = _T_TOTAL,
    emit_h_all: bool,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,
    w_censor_8: jax.Array | None = None,
    perm: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Dual-256 (`bt=512 = 256A + 256B`) Fused Event-GRU Forward with full-MXU ping-pong + early-exit."""
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_total}"
    if retro_residual:
        assert retro_alpha_8 is not None and w_censor_8 is not None
    bt = 512
    half_bt = 256
    n_chunks = t_total // _T_CHUNK
    ab_rows = _scatter_ab_rows(t_total)
    t_chunks = _t_chunks_24(t_total)
    B_pad = ev_bt_128.shape[0]
    W = wout_m.shape[0]
    n_b = B_pad // bt
    use_perm_hbm = perm is not None
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    def _fwd_kernel(*refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            emb_ref,
            dw1w_ref,
            dw1b_ref,
            dw2w_ref,
            dw2b_ref,
            wx_ref,
            wh_ref,
            bx_ref,
            bh_ref,
            wout_ref,
            tile_max_len_ref,
        ) = refs[idx : idx + 13]
        idx += 13
        perm_ref: Any = None
        if use_perm_hbm:
            perm_ref = refs[idx]
            idx += 1
        retro_alpha_ref: Any = None
        w_censor_ref: Any = None
        if retro_residual:
            retro_alpha_ref, w_censor_ref = refs[idx], refs[idx + 1]
            idx += 2
        if emit_h_all:
            out_ref, h_all_out_ref = refs[idx], refs[idx + 1]
            idx += 2
            h_target = h_all_out_ref
        else:
            out_ref = refs[idx]
            idx += 1
        (
            ev_tb_buf,
            oh128_chunk_buf,
            x0_chunk_buf,
            c1_stripe_buf,
            x0_hist,
            c1_hist,
            h_carry_a,
            h_carry_b,
            h_cur_m_a,
            h_cur_m_b,
            c2_chunk_buf,
            xg_a_buf,
            xg_b_buf,
            u_a_buf,
            u_b_buf,
            h_stage,
            ab_buf,
            hp_buf,
            eg24_buf,
        ) = refs[idx : idx + 19]
        idx += 19
        out_stage: Any = None
        out_sems: Any = None
        if use_perm_hbm:
            out_stage, out_sems = refs[idx], refs[idx + 1]
            idx += 2
        if not emit_h_all:
            h_target = refs[idx]
            idx += 1
        assert idx == len(refs)

        bi = pl.program_id(0)
        tile_b0 = bi * bt
        max_len = tile_max_len_ref[bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)
        z_step = 64
        z_m = jnp.zeros((z_step, 128), dtype=mat_dtype)
        n_24 = bt // 24  # 21
        b_tail = n_24 * 24  # 504

        def _start_out_scatter(slot: int, b_off: Any, n_g: int) -> None:
            def _one(j, _):
                orig_g = perm_ref[tile_b0 + b_off + j]
                pltpu.make_async_copy(
                    out_stage.at[slot, j], out_ref.at[orig_g], out_sems.at[slot]
                ).start()

            lax.fori_loop(0, n_g, _one, None)

        def _wait_out_scatter(slot: int, b_off: Any, n_g: int) -> None:
            def _one(j, _):
                orig_g = perm_ref[tile_b0 + b_off + j]
                pltpu.make_async_copy(
                    out_stage.at[slot, j], out_ref.at[orig_g], out_sems.at[slot]
                ).wait()

            lax.fori_loop(0, n_g, _one, None)

        @pl.when(n_act_chunks == 0)
        def _zero_empty_tile():
            z_g = jnp.zeros((_SEQ_PAD, 128), dtype=mat_dtype)
            if use_perm_hbm:

                def _zero_stage0(gi, _):
                    for w0 in range(0, W, 128):
                        out_stage[0, gi, :, w0 : w0 + 128] = z_g

                lax.fori_loop(0, 24, _zero_stage0, None)

                def _zero_24_hbm(g24, _):
                    b0 = g24 * 24
                    _start_out_scatter(0, b0, 24)
                    _wait_out_scatter(0, b0, 24)

                lax.fori_loop(0, n_24, _zero_24_hbm, None)
                _start_out_scatter(0, b_tail, 8)
                _wait_out_scatter(0, b_tail, 8)
            else:

                def _zero_out_g(gi, _):
                    for w0 in range(0, W, 128):
                        out_ref[gi, :, w0 : w0 + 128] = z_g

                lax.fori_loop(0, bt, _zero_out_g, None)
            if emit_h_all:

                def _zero_h_all_t(ti, _):
                    for r0 in range(0, bt, z_step):
                        h_target[ti, r0 : r0 + z_step, :] = z_m

                lax.fori_loop(0, t_total, _zero_h_all_t, None)

        @pl.when(n_act_chunks > 0)
        def _run_active_tile():
            for c0 in range(0, bt, 128):
                ev_tb_buf[:, c0 : c0 + 128] = jnp.swapaxes(ev_ref[c0 : c0 + 128, :], 0, 1)

            emb_128_v = emb_ref[...]
            w1 = [dw1w_ref[j, :, :][0:1, :] for j in range(5)]
            b1 = dw1b_ref[...][0:1, :]
            w2 = [dw2w_ref[j, :, :][0:1, :] for j in range(5)]
            b2 = dw2b_ref[...][0:1, :]
            wx = wx_ref[...]
            wh = wh_ref[...]
            bx_r1 = bx_ref[:, 0:128][0:1, :]
            bx_z1 = bx_ref[:, 128:256][0:1, :]
            bx_n1 = bx_ref[:, 256:384][0:1, :]
            bh_r1 = bh_ref[:, 0:128][0:1, :]
            bh_z1 = bh_ref[:, 128:256][0:1, :]
            bh_n1 = bh_ref[:, 256:384][0:1, :]
            b_r1 = bx_r1 + bh_r1
            b_z1 = bx_z1 + bh_z1
            wout = wout_ref[...]
            oh_shift, oh_mask, oh_target = _build_oh128_unpack_tables()

            for j in range(4):
                _zero_2d_tiled(x0_hist.at[j], bt, 128, jnp.float32)
                _zero_2d_tiled(c1_hist.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(h_carry_a, half_bt, 128, jnp.float32)
            _zero_2d_tiled(h_carry_b, half_bt, 128, jnp.float32)
            _zero_2d_tiled(h_cur_m_a, half_bt, 128, mat_dtype)
            _zero_2d_tiled(h_cur_m_b, half_bt, 128, mat_dtype)
            _zero_2d_tiled(u_a_buf, half_bt, 384, jnp.float32)

            def _chunk_fwd_body(ci, _):
                t_base = ci * _T_CHUNK
                for c_off, xg_dst in ((0, xg_a_buf), (half_bt, xg_b_buf)):
                    _unpack_oh128_chunk_into(
                        ev_tb_buf,
                        oh128_chunk_buf,
                        t_base,
                        0,
                        oh_shift,
                        oh_mask,
                        oh_target,
                        bt=half_bt,
                        mat_dtype=mat_dtype,
                        col_base=c_off,
                    )
                    for h4 in (0, 4):
                        x0_chunk_buf[pl.ds(h4 * half_bt, 4 * half_bt), :] = lax.dot_general(
                            oh128_chunk_buf[pl.ds(h4 * half_bt, 4 * half_bt), :],
                            emb_128_v,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )

                    def _conv_fwd_stripe(si, _, _c_off=c_off):
                        r0 = si * 32
                        s_b = pl.ds(_c_off + r0, 32)
                        x_m4 = x0_hist[0, s_b, :]
                        x_m3 = x0_hist[1, s_b, :]
                        x_m2 = x0_hist[2, s_b, :]
                        x_m1 = x0_hist[3, s_b, :]
                        for k in range(_T_CHUNK):
                            x_k = x0_chunk_buf[pl.ds(k * half_bt + r0, 32), :]
                            p1_k = b1 + x_m4 * w1[0]
                            p1_k = p1_k + x_m3 * w1[1]
                            p1_k = p1_k + x_m2 * w1[2]
                            p1_k = p1_k + x_m1 * w1[3]
                            p1_k = p1_k + x_k * w1[4]
                            c1_stripe_buf[k, :, :] = jax.nn.silu(p1_k)
                            x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k
                        x0_hist[0, s_b, :] = x_m4
                        x0_hist[1, s_b, :] = x_m3
                        x0_hist[2, s_b, :] = x_m2
                        x0_hist[3, s_b, :] = x_m1

                        c1_m4 = c1_hist[0, s_b, :]
                        c1_m3 = c1_hist[1, s_b, :]
                        c1_m2 = c1_hist[2, s_b, :]
                        c1_m1 = c1_hist[3, s_b, :]
                        lens_s = lens_ref[s_b, :]
                        for k in range(_T_CHUNK):
                            t_abs = t_base + k
                            c1_k = c1_stripe_buf[k, :, :]
                            p2_k = b2 + c1_m4 * w2[0]
                            p2_k = p2_k + c1_m3 * w2[1]
                            p2_k = p2_k + c1_m2 * w2[2]
                            p2_k = p2_k + c1_m1 * w2[3]
                            p2_k = p2_k + c1_k * w2[4]
                            c2_k = jnp.where(t_abs < lens_s, jax.nn.silu(p2_k), 0.0)
                            c2_chunk_buf[pl.ds(k * half_bt + r0, 32), :] = c2_k.astype(mat_dtype)
                            c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k
                        c1_hist[0, s_b, :] = c1_m4
                        c1_hist[1, s_b, :] = c1_m3
                        c1_hist[2, s_b, :] = c1_m2
                        c1_hist[3, s_b, :] = c1_m1

                    lax.fori_loop(0, half_bt // 32, _conv_fwd_stripe, None)

                    for h4 in (0, 4):
                        xg_dst[pl.ds(h4 * half_bt, 4 * half_bt), :] = lax.dot_general(
                            c2_chunk_buf[pl.ds(h4 * half_bt, 4 * half_bt), :],
                            wx,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )

                def _dual256_gru_step(k: Any) -> None:
                    t_abs = t_base + k
                    u_b_buf[...] = lax.dot_general(
                        h_cur_m_b[...], wh, (((1,), (0,)), ((), ())), **dot_kw
                    )
                    _gru_fused_fwd_vpu_cohort(
                        xg_a_buf,
                        u_a_buf,
                        h_carry_a,
                        h_cur_m_a,
                        h_target,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        c_off=0,
                        half_bt=half_bt,
                        mat_dtype=mat_dtype,
                    )
                    u_a_buf[...] = lax.dot_general(
                        h_cur_m_a[...], wh, (((1,), (0,)), ((), ())), **dot_kw
                    )
                    _gru_fused_fwd_vpu_cohort(
                        xg_b_buf,
                        u_b_buf,
                        h_carry_b,
                        h_cur_m_b,
                        h_target,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        c_off=half_bt,
                        half_bt=half_bt,
                        mat_dtype=mat_dtype,
                    )

                @pl.when(t_base + _T_CHUNK <= max_len)
                def _gru_full8():
                    for k in range(_T_CHUNK):
                        _dual256_gru_step(k)

                @pl.when(t_base + _T_CHUNK > max_len)
                def _gru_tail():
                    rem_steps = max_len - t_base

                    def _tail_step(k, _):
                        _dual256_gru_step(k)

                    lax.fori_loop(0, rem_steps, _tail_step, None)

                    def _zero_tail_step(k, _):
                        t_abs = t_base + k
                        for r0 in range(0, bt, z_step):
                            h_target[t_abs, r0 : r0 + z_step, :] = z_m

                    lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_step, None)

            lax.fori_loop(0, n_act_chunks, _chunk_fwd_body, None)

            def _zero_h_chunk_body(ci, _):
                t_base = ci * _T_CHUNK
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    for r0 in range(0, bt, z_step):
                        h_target[t_abs, r0 : r0 + z_step, :] = z_m

            lax.fori_loop(n_act_chunks, n_chunks, _zero_h_chunk_body, None)

            # Phase 2: 1-XLU Paired 3-Game Dual-MXU Scatter + Batched w_out_proj (`n_24=21, rem=8`)
            sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
            z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
            z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
            z_t_h = jnp.zeros((t_total if t_total <= _T_TOTAL else 48, 128), dtype=mat_dtype)
            for slot in (0, 1):
                for r0 in range(3 * t_total, ab_rows, 48):
                    step = min(48, ab_rows - r0)
                    ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                    hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
            # Pre-zero inactive h_stage t_chunks once per tile so t0 >= max_len transposes can skip safely
            for t0, t1 in t_chunks:

                @pl.when(t0 >= max_len)
                def _zero_unused_h_stage(_t0=t0, _t1=t1):
                    z_ht = jnp.zeros((_t1 - _t0, 128), dtype=mat_dtype)
                    for gi_z in range(24):
                        h_stage[gi_z, _t0:_t1, :] = z_ht

            if retro_residual:
                retro_alpha_1 = retro_alpha_ref[...][0:1, :]
                ones_row0_8x128 = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(
                    mat_dtype
                )

                def _project_eg_and_censor_fwd(
                    b_start: Any, n_games: int, n_rows: int, *, stage_slot: Any = None
                ) -> None:
                    w0 = 0
                    while w0 < W:
                        w_cur = min(256, W - w0)
                        xg_a_buf[0:n_rows, 128 : 128 + w_cur] = lax.dot_general(
                            eg24_buf[0:n_rows, :],
                            wout[w0 : w0 + w_cur, :],
                            (((1,), (1,)), ((), ())),
                            **dot_kw,
                        )
                        for c_sub in range(0, w_cur, 128):
                            wc_1 = w_censor_ref[:, w0 + c_sub : w0 + c_sub + 128][0:1, :]
                            for g_i in range(n_games):
                                r0 = g_i * _SEQ_PAD
                                val = (
                                    xg_a_buf[r0 : r0 + _SEQ_PAD, 128 + c_sub : 256 + c_sub]
                                    + xg_a_buf[r0 : r0 + _SEQ_PAD, 0:128] * wc_1
                                ).astype(mat_dtype)
                                if stage_slot is not None:
                                    out_stage[
                                        stage_slot, b_start + g_i, :, w0 + c_sub : w0 + c_sub + 128
                                    ] = val
                                else:
                                    out_ref[b_start + g_i, :, w0 + c_sub : w0 + c_sub + 128] = val
                        w0 += w_cur

                def _run_dual_pair_res_fwd(
                    b_pair: Any,
                    p_n: jax.Array,
                    n_r: int,
                    n_games: int,
                    a0: int,
                    a1: int,
                    a2: int | None,
                    b0_i: int | None,
                    b1_i: int | None,
                    b2_i: int | None,
                    *,
                    stage_slot: Any = None,
                ) -> None:
                    c_rate0 = _build_a_both_3g_T_into(
                        p_n,
                        a0,
                        a1,
                        a2,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_residual=True,
                        m_obs_buf=c2_chunk_buf,
                    )
                    assert c_rate0 is not None
                    c_col0 = lax.dot_general(
                        jnp.broadcast_to(c_rate0, (8, 128)).astype(mat_dtype),
                        ones_row0_8x128,
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    xg_a_buf[0:n_r, 0:128] = c_col0[0:n_r, :]

                    has_slot1 = (b0_i is not None) and (b1_i is not None)
                    if has_slot1:
                        assert b0_i is not None and b1_i is not None
                        c_rate1 = _build_a_both_3g_T_into(
                            p_n,
                            b0_i,
                            b1_i,
                            b2_i,
                            sc_shift,
                            sc_mask,
                            sc_target,
                            gm0_f,
                            gm1_f,
                            gm2_f,
                            z40_u32,
                            z8_u32,
                            h_stage,
                            z_t_h,
                            ab_buf,
                            hp_buf,
                            1,
                            t_total=t_total,
                            mat_dtype=mat_dtype,
                            retro_residual=True,
                            m_obs_buf=c2_chunk_buf,
                        )
                        assert c_rate1 is not None
                        c_col1 = lax.dot_general(
                            jnp.broadcast_to(c_rate1, (8, 128)).astype(mat_dtype),
                            ones_row0_8x128,
                            (((0,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        xg_a_buf[n_r : 2 * n_r, 0:128] = c_col1[0:n_r, :]

                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    x0_chunk_buf[0:n_r, :] = tb0[0:n_r, :]
                    eg24_buf[0:n_r, 128:256] = tb0[128 : 128 + n_r, :].astype(mat_dtype)
                    if has_slot1:
                        tb1 = lax.dot_general(
                            ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                        )
                        x0_chunk_buf[128 : 128 + n_r, :] = tb1[0:n_r, :]
                        eg24_buf[n_r : 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :].astype(mat_dtype)

                    _apply_retro_obs_3g(
                        p_n,
                        a0,
                        a1,
                        a2,
                        ab_buf,
                        c2_chunk_buf,
                        z_t_h,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        m_obs_r0=0,
                    )
                    r0_mat = lax.dot_general(
                        ab_buf[0, :, 0:128], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    xg_a_buf[0:n_r, 128:256] = r0_mat[0:n_r, :]
                    for r_off in range(0, n_r, _SEQ_PAD):
                        eg24_buf[r_off : r_off + _SEQ_PAD, 0:128] = (
                            x0_chunk_buf[r_off : r_off + _SEQ_PAD, :]
                            + xg_a_buf[r_off : r_off + _SEQ_PAD, 128:256] * retro_alpha_1
                        ).astype(mat_dtype)

                    if has_slot1:
                        assert b0_i is not None and b1_i is not None
                        _apply_retro_obs_3g(
                            p_n,
                            b0_i,
                            b1_i,
                            b2_i,
                            ab_buf,
                            c2_chunk_buf,
                            z_t_h,
                            1,
                            t_total=t_total,
                            mat_dtype=mat_dtype,
                            m_obs_r0=128,
                        )
                        r1_mat = lax.dot_general(
                            ab_buf[1, :, 0:128],
                            hp_buf[1, :, :],
                            (((0,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        xg_a_buf[0:n_r, 128:256] = r1_mat[0:n_r, :]
                        for r_off in range(0, n_r, _SEQ_PAD):
                            eg24_buf[n_r + r_off : n_r + r_off + _SEQ_PAD, 0:128] = (
                                x0_chunk_buf[128 + r_off : 128 + r_off + _SEQ_PAD, :]
                                + xg_a_buf[r_off : r_off + _SEQ_PAD, 128:256] * retro_alpha_1
                            ).astype(mat_dtype)

                    tot_rows = (2 * n_r) if has_slot1 else n_r
                    _project_eg_and_censor_fwd(b_pair, n_games, tot_rows, stage_slot=stage_slot)

                def _scatter_24_res_body(g24, _):
                    b0 = g24 * 24
                    cur_slot = g24 & jnp.int32(1)
                    if use_perm_hbm:
                        prev_b = jnp.maximum(g24 - jnp.int32(2), jnp.int32(0)) * 24

                        @pl.when((g24 >= 2) & (cur_slot == 0))
                        def _wait_prev_res_s0():
                            _wait_out_scatter(0, prev_b, 24)

                        @pl.when((g24 >= 2) & (cur_slot == 1))
                        def _wait_prev_res_s1():
                            _wait_out_scatter(1, prev_b, 24)

                    for t0, t1 in t_chunks:

                        @pl.when(t0 < max_len)
                        def _stage_h_res(_t0=t0, _t1=t1):
                            for c8 in range(3):
                                h_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :] = jnp.swapaxes(
                                    h_target[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                                )

                    p24 = _pack_scatter_meta_n(
                        ev_ref[pl.ds(b0, 24), :],
                        lens_ref[pl.ds(b0, 24), :],
                        t_total=t_total,
                        retro_residual=True,
                    )
                    n_r3 = 3 * _SEQ_PAD
                    dst_base = 0 if use_perm_hbm else b0
                    s_slot: Any = cur_slot if use_perm_hbm else None
                    _run_dual_pair_res_fwd(
                        dst_base, p24, n_r3, 6, 0, 1, 2, 3, 4, 5, stage_slot=s_slot
                    )
                    _run_dual_pair_res_fwd(
                        dst_base + 6, p24, n_r3, 6, 6, 7, 8, 9, 10, 11, stage_slot=s_slot
                    )
                    _run_dual_pair_res_fwd(
                        dst_base + 12, p24, n_r3, 6, 12, 13, 14, 15, 16, 17, stage_slot=s_slot
                    )
                    _run_dual_pair_res_fwd(
                        dst_base + 18, p24, n_r3, 6, 18, 19, 20, 21, 22, 23, stage_slot=s_slot
                    )
                    if use_perm_hbm:

                        @pl.when(cur_slot == 0)
                        def _start_res_s0():
                            _start_out_scatter(0, b0, 24)

                        @pl.when(cur_slot == 1)
                        def _start_res_s1():
                            _start_out_scatter(1, b0, 24)

                lax.fori_loop(0, n_24, _scatter_24_res_body, None)

                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _stage_h_res_tail(_t0=t0, _t1=t1):
                        h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(
                            h_target[_t0:_t1, pl.ds(b_tail, 8), :], 0, 1
                        )

                p_tail = _pack_scatter_meta_n(
                    ev_ref[b_tail:bt, :],
                    lens_ref[b_tail:bt, :],
                    t_total=t_total,
                    retro_residual=True,
                )
                if use_perm_hbm:
                    _wait_out_scatter(1, (n_24 - 2) * 24, 24)
                    _run_dual_pair_res_fwd(
                        0, p_tail, 3 * _SEQ_PAD, 6, 0, 1, 2, 3, 4, 5, stage_slot=1
                    )
                    _run_dual_pair_res_fwd(
                        6, p_tail, 2 * _SEQ_PAD, 2, 6, 7, None, None, None, None, stage_slot=1
                    )
                    _start_out_scatter(1, b_tail, 8)
                    _wait_out_scatter(0, (n_24 - 1) * 24, 24)
                    _wait_out_scatter(1, b_tail, 8)
                else:
                    _run_dual_pair_res_fwd(b_tail, p_tail, 3 * _SEQ_PAD, 6, 0, 1, 2, 3, 4, 5)
                    _run_dual_pair_res_fwd(
                        b_tail + 6, p_tail, 2 * _SEQ_PAD, 2, 6, 7, None, None, None, None
                    )
            else:

                def _run_dual_3g_pair_eg(
                    p_n: jax.Array,
                    dst_tok: int,
                    a0: int,
                    a1: int,
                    a2: int,
                    b0_i: int,
                    b1_i: int,
                    b2_i: int,
                ) -> None:
                    _build_a_both_3g_T_into(
                        p_n,
                        a0,
                        a1,
                        a2,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    _build_a_both_3g_T_into(
                        p_n,
                        b0_i,
                        b1_i,
                        b2_i,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        1,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    tb1 = lax.dot_general(
                        ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    n_r = 3 * _SEQ_PAD
                    eg24_buf[dst_tok : dst_tok + n_r, 0:128] = tb0[0:n_r, :]
                    eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :]
                    eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = tb1[0:n_r, :]
                    eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :]

                def _scatter_24_body(g24, _):
                    b0 = g24 * 24
                    for t0, t1 in t_chunks:

                        @pl.when(t0 < max_len)
                        def _stage_h_24(_t0=t0, _t1=t1):
                            for c8 in range(3):
                                h_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :] = jnp.swapaxes(
                                    h_target[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                                )

                    p24 = _pack_scatter_meta_n(
                        ev_ref[pl.ds(b0, 24), :],
                        lens_ref[pl.ds(b0, 24), :],
                        t_total=t_total,
                        retro_event_pool=retro_event_pool,
                    )
                    _run_dual_3g_pair_eg(p24, 0, 0, 1, 2, 3, 4, 5)
                    _run_dual_3g_pair_eg(p24, 240, 6, 7, 8, 9, 10, 11)
                    _run_dual_3g_pair_eg(p24, 480, 12, 13, 14, 15, 16, 17)
                    _run_dual_3g_pair_eg(p24, 720, 18, 19, 20, 21, 22, 23)
                    proj24 = lax.dot_general(
                        eg24_buf[...], wout, (((1,), (1,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    if use_perm_hbm:
                        cur_slot = g24 & jnp.int32(1)
                        prev_b = jnp.maximum(g24 - jnp.int32(2), jnp.int32(0)) * 24

                        @pl.when((g24 >= 2) & (cur_slot == 0))
                        def _wait_prev_s0():
                            _wait_out_scatter(0, prev_b, 24)

                        @pl.when((g24 >= 2) & (cur_slot == 1))
                        def _wait_prev_s1():
                            _wait_out_scatter(1, prev_b, 24)

                        out_stage[cur_slot, :, :, :] = proj24.reshape(24, _SEQ_PAD, W)

                        @pl.when(cur_slot == 0)
                        def _start_s0():
                            _start_out_scatter(0, b0, 24)

                        @pl.when(cur_slot == 1)
                        def _start_s1():
                            _start_out_scatter(1, b0, 24)

                    else:
                        out_ref[pl.ds(b0, 24), :, :] = proj24.reshape(24, _SEQ_PAD, W)

                lax.fori_loop(0, n_24, _scatter_24_body, None)

                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _stage_h_tail(_t0=t0, _t1=t1):
                        h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(
                            h_target[_t0:_t1, pl.ds(b_tail, 8), :], 0, 1
                        )

                p_tail = _pack_scatter_meta_n(
                    ev_ref[b_tail:bt, :],
                    lens_ref[b_tail:bt, :],
                    t_total=t_total,
                    retro_event_pool=retro_event_pool,
                )
                _run_dual_3g_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
                _build_a_both_3g_T_into(
                    p_tail,
                    6,
                    7,
                    None,
                    sc_shift,
                    sc_mask,
                    sc_target,
                    gm0_f,
                    gm1_f,
                    gm2_f,
                    z40_u32,
                    z8_u32,
                    h_stage,
                    z_t_h,
                    ab_buf,
                    hp_buf,
                    0,
                    t_total=t_total,
                    mat_dtype=mat_dtype,
                    retro_event_pool=retro_event_pool,
                )
                tb0 = lax.dot_general(
                    ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                n_r2 = 2 * _SEQ_PAD
                eg24_buf[240 : 240 + n_r2, 0:128] = tb0[0:n_r2, :]
                eg24_buf[240 : 240 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
                proj8 = lax.dot_general(
                    eg24_buf[0 : 8 * _SEQ_PAD, :], wout, (((1,), (1,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                if use_perm_hbm:
                    _wait_out_scatter(1, (n_24 - 2) * 24, 24)
                    out_stage[1, 0:8, :, :] = proj8.reshape(8, _SEQ_PAD, W)
                    _start_out_scatter(1, b_tail, 8)
                    _wait_out_scatter(0, (n_24 - 1) * 24, 24)
                    _wait_out_scatter(1, b_tail, 8)
                else:
                    out_ref[b_tail:bt, :, :] = proj8.reshape(8, _SEQ_PAD, W)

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
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    call_args: list[Any] = [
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
        tile_max_len,
    ]
    if use_perm_hbm:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
        call_args.append(perm)
    if retro_residual:
        in_specs.extend(
            [
                pl.BlockSpec((8, 128), lambda bi: (0, 0)),
                pl.BlockSpec((8, W), lambda bi: (0, 0)),
            ]
        )
        call_args.extend([retro_alpha_8, w_censor_8])
    out_spec_eg = (
        pl.BlockSpec(memory_space=pltpu.HBM)
        if use_perm_hbm
        else pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0))
    )
    if emit_h_all:
        out_shape: Any = (
            jax.ShapeDtypeStruct((B_pad, _SEQ_PAD, W), mat_dtype),
            jax.ShapeDtypeStruct((t_total, B_pad, 128), mat_dtype),
        )
        out_specs: Any = (
            out_spec_eg,
            pl.BlockSpec((t_total, bt, 128), lambda bi: (0, bi, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((B_pad, _SEQ_PAD, W), mat_dtype)
        out_specs = out_spec_eg

    scratch_list: list[Any] = [
        pltpu.VMEM((128, bt), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # oh128_chunk_buf (256-cohort reused)
        pltpu.VMEM((_T_CHUNK * half_bt, 128), jnp.float32),  # x0_chunk_buf (256-cohort reused)
        pltpu.VMEM((_T_CHUNK, 32, 128), jnp.float32),  # c1_stripe_buf
        pltpu.VMEM((4, bt, 128), jnp.float32),  # x0_hist
        pltpu.VMEM((4, bt, 128), jnp.float32),  # c1_hist
        pltpu.VMEM((half_bt, 128), jnp.float32),  # h_carry_a
        pltpu.VMEM((half_bt, 128), jnp.float32),  # h_carry_b
        pltpu.VMEM((half_bt, 128), mat_dtype),  # h_cur_m_a
        pltpu.VMEM((half_bt, 128), mat_dtype),  # h_cur_m_b
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_chunk_buf (256-cohort reused)
        pltpu.VMEM((_T_CHUNK * half_bt, 384), jnp.float32),  # xg_a_buf
        pltpu.VMEM((_T_CHUNK * half_bt, 384), jnp.float32),  # xg_b_buf
        pltpu.VMEM((half_bt, 384), jnp.float32),  # u_a_buf
        pltpu.VMEM((half_bt, 384), jnp.float32),  # u_b_buf
        pltpu.VMEM((24, t_total, 128), mat_dtype),  # h_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # eg24_buf
    ]
    if use_perm_hbm:
        scratch_list.extend(
            [
                pltpu.VMEM((2, 24, _SEQ_PAD, W), mat_dtype),  # out_stage (2-slot HBM scatter)
                pltpu.SemaphoreType.DMA((2,)),  # out_sems
            ]
        )
    if not emit_h_all:
        scratch_list.append(pltpu.VMEM((t_total, bt, 128), mat_dtype))  # h_buf

    interpret_arg = _resolve_interpret_arg(interpret)
    res = pl.pallas_call(
        _fwd_kernel,
        name="hydra_event_gru_fwd",
        out_shape=out_shape,
        grid=(n_b,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)
    if emit_h_all:
        return res[0], res[1]
    return res, None


def _fused_event_gru_fwd_pallas(
    ev_bt_128: jax.Array,  # [B_pad, 128] u32
    lens_128: jax.Array,  # [B_pad, 128] i32
    emb_128: jax.Array,  # [128, 128] mat_dtype
    dw1_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw1_b_8: jax.Array,  # [8, 128] f32
    dw2_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw2_b_8: jax.Array,  # [8, 128] f32
    wx_m: jax.Array,  # [128, 384] mat_dtype
    wh_m: jax.Array,  # [128, 384] mat_dtype
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    wout_m: jax.Array,  # [W, 256] mat_dtype
    *,
    bt: int,
    t_total: int = _T_TOTAL,
    emit_h_all: bool,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,  # [8, 128] f32 (iff retro_residual)
    w_censor_8: jax.Array | None = None,  # [8, W] f32 (iff retro_residual)
    perm: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    if bt == 512:
        return _fused_event_gru_fwd_dual256_pallas(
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
            t_total=t_total,
            emit_h_all=emit_h_all,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            retro_residual=retro_residual,
            retro_alpha_8=retro_alpha_8,
            w_censor_8=w_censor_8,
            perm=perm,
        )
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_total}"
    if retro_residual:
        assert retro_alpha_8 is not None and w_censor_8 is not None
    n_chunks = t_total // _T_CHUNK
    ab_rows = _scatter_ab_rows(t_total)
    t_chunks = _t_chunks_24(t_total)
    B_pad = ev_bt_128.shape[0]
    W = wout_m.shape[0]
    n_b = B_pad // bt
    ev_tb_w = max(bt, 128)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    def _fwd_kernel(*refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            emb_ref,
            dw1w_ref,
            dw1b_ref,
            dw2w_ref,
            dw2b_ref,
            wx_ref,
            wh_ref,
            bx_ref,
            bh_ref,
            wout_ref,
            tile_max_len_ref,
        ) = refs[idx : idx + 13]
        idx += 13
        retro_alpha_ref: Any = None
        w_censor_ref: Any = None
        if retro_residual:
            retro_alpha_ref, w_censor_ref = refs[idx], refs[idx + 1]
            idx += 2
        if emit_h_all:
            out_ref, h_all_out_ref = refs[idx], refs[idx + 1]
            idx += 2
            h_target = h_all_out_ref
        else:
            out_ref = refs[idx]
            idx += 1
        (
            ev_tb_buf,
            oh128_chunk_buf,
            x0_chunk_buf,
            c1_stripe_buf,
            x0_hist,
            c1_hist,
            h_carry,
            h_cur_m,
            c2_chunk_buf,
            xg_buf,
            u_buf,
            h_stage,
            ab_buf,
            hp_buf,
            eg24_buf,
        ) = refs[idx : idx + 15]
        idx += 15
        if not emit_h_all:
            h_target = refs[idx]
            idx += 1
        assert idx == len(refs)

        bi = pl.program_id(0)
        max_len = tile_max_len_ref[bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)
        z_step = min(64, bt)
        z_m = jnp.zeros((z_step, 128), dtype=mat_dtype)

        @pl.when(n_act_chunks == 0)
        def _zero_empty_tile():
            z_g = jnp.zeros((_SEQ_PAD, 128), dtype=mat_dtype)

            def _zero_out_g(gi, _):
                for w0 in range(0, W, 128):
                    out_ref[gi, :, w0 : w0 + 128] = z_g

            lax.fori_loop(0, bt, _zero_out_g, None)
            if emit_h_all:

                def _zero_h_all_t(ti, _):
                    for r0 in range(0, bt, z_step):
                        h_target[ti, r0 : r0 + z_step, :] = z_m

                lax.fori_loop(0, t_total, _zero_h_all_t, None)

        @pl.when(n_act_chunks > 0)
        def _run_active_tile():
            # Transpose events [bt, 128] -> [128, ev_tb_w] once in VMEM (zero HBM transpose)
            if bt < 128:
                ev_pad = jnp.concatenate(
                    [ev_ref[0:bt, :], jnp.zeros((128 - bt, 128), dtype=jnp.uint32)],
                    axis=0,
                )
                ev_tb_buf[:, 0:128] = jnp.swapaxes(ev_pad, 0, 1)
            else:
                for c0 in range(0, bt, 128):
                    ev_tb_buf[:, c0 : c0 + 128] = jnp.swapaxes(ev_ref[c0 : c0 + 128, :], 0, 1)

            emb_128_v = emb_ref[...]
            w1 = [dw1w_ref[j, :, :][0:1, :] for j in range(5)]
            b1 = dw1b_ref[...][0:1, :]
            w2 = [dw2w_ref[j, :, :][0:1, :] for j in range(5)]
            b2 = dw2b_ref[...][0:1, :]
            wx = wx_ref[...]
            wh = wh_ref[...]
            bx_r1 = bx_ref[:, 0:128][0:1, :]
            bx_z1 = bx_ref[:, 128:256][0:1, :]
            bx_n1 = bx_ref[:, 256:384][0:1, :]
            bh_r1 = bh_ref[:, 0:128][0:1, :]
            bh_z1 = bh_ref[:, 128:256][0:1, :]
            bh_n1 = bh_ref[:, 256:384][0:1, :]
            b_r1 = bx_r1 + bh_r1
            b_z1 = bx_z1 + bh_z1
            wout = wout_ref[...]
            oh_shift, oh_mask, oh_target = _build_oh128_unpack_tables()

            for j in range(4):
                _zero_2d_tiled(x0_hist.at[j], bt, 128, jnp.float32)
                _zero_2d_tiled(c1_hist.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(h_carry, bt, 128, jnp.float32)
            _zero_2d_tiled(h_cur_m, bt, 128, mat_dtype)

            def _chunk_fwd_body(ci, _):
                t_base = ci * _T_CHUNK
                _unpack_oh128_chunk_into(
                    ev_tb_buf,
                    oh128_chunk_buf,
                    t_base,
                    0,
                    oh_shift,
                    oh_mask,
                    oh_target,
                    bt=bt,
                    mat_dtype=mat_dtype,
                )
                for h4 in (0, 4):
                    x0_chunk_buf[pl.ds(h4 * bt, 4 * bt), :] = lax.dot_general(
                        oh128_chunk_buf[pl.ds(h4 * bt, 4 * bt), :],
                        emb_128_v,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )

                # Stripe-outer (32, 128) DWConv1 -> DWConv2 (peak <= 22 VREGs, zero 3D reshapes)
                def _conv_fwd_stripe(si, _):
                    r0 = si * 32
                    s = pl.ds(r0, 32)
                    x_m4 = x0_hist[0, s, :]
                    x_m3 = x0_hist[1, s, :]
                    x_m2 = x0_hist[2, s, :]
                    x_m1 = x0_hist[3, s, :]
                    for k in range(_T_CHUNK):
                        x_k = x0_chunk_buf[pl.ds(k * bt + r0, 32), :]
                        p1_k = b1 + x_m4 * w1[0]
                        p1_k = p1_k + x_m3 * w1[1]
                        p1_k = p1_k + x_m2 * w1[2]
                        p1_k = p1_k + x_m1 * w1[3]
                        p1_k = p1_k + x_k * w1[4]
                        c1_stripe_buf[k, :, :] = jax.nn.silu(p1_k)
                        x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k
                    x0_hist[0, s, :] = x_m4
                    x0_hist[1, s, :] = x_m3
                    x0_hist[2, s, :] = x_m2
                    x0_hist[3, s, :] = x_m1

                    c1_m4 = c1_hist[0, s, :]
                    c1_m3 = c1_hist[1, s, :]
                    c1_m2 = c1_hist[2, s, :]
                    c1_m1 = c1_hist[3, s, :]
                    lens_s = lens_ref[s, :]
                    for k in range(_T_CHUNK):
                        t_abs = t_base + k
                        c1_k = c1_stripe_buf[k, :, :]
                        p2_k = b2 + c1_m4 * w2[0]
                        p2_k = p2_k + c1_m3 * w2[1]
                        p2_k = p2_k + c1_m2 * w2[2]
                        p2_k = p2_k + c1_m1 * w2[3]
                        p2_k = p2_k + c1_k * w2[4]
                        c2_k = jnp.where(t_abs < lens_s, jax.nn.silu(p2_k), 0.0)
                        c2_chunk_buf[pl.ds(k * bt + r0, 32), :] = c2_k.astype(mat_dtype)
                        c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k
                    c1_hist[0, s, :] = c1_m4
                    c1_hist[1, s, :] = c1_m3
                    c1_hist[2, s, :] = c1_m2
                    c1_hist[3, s, :] = c1_m1

                lax.fori_loop(0, bt // 32, _conv_fwd_stripe, None)

                # Chunk-level wx GEMM written straight to 2D VMEM xg_buf (zero VREG spill)
                for h4 in (0, 4):
                    xg_buf[pl.ds(h4 * bt, 4 * bt), :] = lax.dot_general(
                        c2_chunk_buf[pl.ds(h4 * bt, 4 * bt), :],
                        wx,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )

                @pl.when(t_base + _T_CHUNK <= max_len)
                def _gru_full8():
                    for k in range(_T_CHUNK):
                        t_abs = t_base + k
                        u_buf[...] = lax.dot_general(
                            h_cur_m[...], wh, (((1,), (0,)), ((), ())), **dot_kw
                        )
                        _gru_fused_fwd_vpu_step(
                            xg_buf,
                            u_buf,
                            h_carry,
                            h_cur_m,
                            h_target,
                            lens_ref,
                            b_r1,
                            b_z1,
                            bh_n1,
                            bx_n1,
                            k=k,
                            t_abs=t_abs,
                            bt=bt,
                            mat_dtype=mat_dtype,
                        )

                @pl.when(t_base + _T_CHUNK > max_len)
                def _gru_tail():
                    rem_steps = max_len - t_base

                    def _tail_step(k, _):
                        t_abs = t_base + k
                        u_buf[...] = lax.dot_general(
                            h_cur_m[...], wh, (((1,), (0,)), ((), ())), **dot_kw
                        )
                        _gru_fused_fwd_vpu_step(
                            xg_buf,
                            u_buf,
                            h_carry,
                            h_cur_m,
                            h_target,
                            lens_ref,
                            b_r1,
                            b_z1,
                            bh_n1,
                            bx_n1,
                            k=k,
                            t_abs=t_abs,
                            bt=bt,
                            mat_dtype=mat_dtype,
                        )

                    lax.fori_loop(0, rem_steps, _tail_step, None)

                    def _zero_tail_step(k, _):
                        t_abs = t_base + k
                        for r0 in range(0, bt, z_step):
                            h_target[t_abs, r0 : r0 + z_step, :] = z_m

                    lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_step, None)

            # Phase 1: dynamic n_act_chunks x 8 unrolled full-MXU steps (exact early exit)
            lax.fori_loop(0, n_act_chunks, _chunk_fwd_body, None)

            # Zero inactive h_target tail [n_act_chunks * 8, t_total)
            def _zero_h_chunk_body(ci, _):
                t_base = ci * _T_CHUNK
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    for r0 in range(0, bt, z_step):
                        h_target[t_abs, r0 : r0 + z_step, :] = z_m

            lax.fori_loop(n_act_chunks, n_chunks, _zero_h_chunk_body, None)

            # Phase 2: 1-XLU Paired 3-Game Dual-MXU Scatter + Batched w_out_proj (auto-pipelined BlockSpec DMA)
            sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
            z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
            z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
            z_t_h = jnp.zeros((t_total if t_total <= _T_TOTAL else 48, 128), dtype=mat_dtype)
            for slot in (0, 1):
                for r0 in range(3 * t_total, ab_rows, 48):
                    step = min(48, ab_rows - r0)
                    ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                    hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)

            n_24 = bt // 24  # 10 for bt=256, 5 for bt=128, 2 for bt=64, 1 for bt=32

            if retro_residual:
                retro_alpha_1 = retro_alpha_ref[...][0:1, :]
                ones_row0_8x128 = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(
                    mat_dtype
                )

                def _project_eg_and_censor_fwd(b_start: Any, n_games: int, n_rows: int) -> None:
                    w0 = 0
                    while w0 < W:
                        w_cur = min(256, W - w0)
                        xg_buf[0:n_rows, 128 : 128 + w_cur] = lax.dot_general(
                            eg24_buf[0:n_rows, :],
                            wout[w0 : w0 + w_cur, :],
                            (((1,), (1,)), ((), ())),
                            **dot_kw,
                        )
                        for c_sub in range(0, w_cur, 128):
                            wc_1 = w_censor_ref[:, w0 + c_sub : w0 + c_sub + 128][0:1, :]
                            for g_i in range(n_games):
                                r0 = g_i * _SEQ_PAD
                                out_ref[b_start + g_i, :, w0 + c_sub : w0 + c_sub + 128] = (
                                    xg_buf[r0 : r0 + _SEQ_PAD, 128 + c_sub : 256 + c_sub]
                                    + xg_buf[r0 : r0 + _SEQ_PAD, 0:128] * wc_1
                                ).astype(mat_dtype)
                        w0 += w_cur

                def _run_dual_pair_res_fwd(
                    b_pair: Any,
                    p_n: jax.Array,
                    n_r: int,
                    n_games: int,
                    a0: int,
                    a1: int,
                    a2: int | None,
                    b0_i: int | None,
                    b1_i: int | None,
                    b2_i: int | None,
                ) -> None:
                    c_rate0 = _build_a_both_3g_T_into(
                        p_n,
                        a0,
                        a1,
                        a2,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_residual=True,
                        m_obs_buf=c2_chunk_buf,
                    )
                    assert c_rate0 is not None
                    c_col0 = lax.dot_general(
                        jnp.broadcast_to(c_rate0, (8, 128)).astype(mat_dtype),
                        ones_row0_8x128,
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    xg_buf[0:n_r, 0:128] = c_col0[0:n_r, :]

                    has_slot1 = (b0_i is not None) and (b1_i is not None)
                    if has_slot1:
                        assert b0_i is not None and b1_i is not None
                        c_rate1 = _build_a_both_3g_T_into(
                            p_n,
                            b0_i,
                            b1_i,
                            b2_i,
                            sc_shift,
                            sc_mask,
                            sc_target,
                            gm0_f,
                            gm1_f,
                            gm2_f,
                            z40_u32,
                            z8_u32,
                            h_stage,
                            z_t_h,
                            ab_buf,
                            hp_buf,
                            1,
                            t_total=t_total,
                            mat_dtype=mat_dtype,
                            retro_residual=True,
                            m_obs_buf=c2_chunk_buf,
                        )
                        assert c_rate1 is not None
                        c_col1 = lax.dot_general(
                            jnp.broadcast_to(c_rate1, (8, 128)).astype(mat_dtype),
                            ones_row0_8x128,
                            (((0,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        xg_buf[n_r : 2 * n_r, 0:128] = c_col1[0:n_r, :]

                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    x0_chunk_buf[0:n_r, :] = tb0[0:n_r, :]
                    eg24_buf[0:n_r, 128:256] = tb0[128 : 128 + n_r, :].astype(mat_dtype)
                    if has_slot1:
                        tb1 = lax.dot_general(
                            ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                        )
                        x0_chunk_buf[128 : 128 + n_r, :] = tb1[0:n_r, :]
                        eg24_buf[n_r : 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :].astype(mat_dtype)

                    # Reuse ab_buf[slot, :, 0:128] for observed-only W_retro^obs (0 extra VMEM!)
                    _apply_retro_obs_3g(
                        p_n,
                        a0,
                        a1,
                        a2,
                        ab_buf,
                        c2_chunk_buf,
                        z_t_h,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        m_obs_r0=0,
                    )
                    r0_mat = lax.dot_general(
                        ab_buf[0, :, 0:128], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    xg_buf[0:n_r, 128:256] = r0_mat[0:n_r, :]
                    for r_off in range(0, n_r, _SEQ_PAD):
                        eg24_buf[r_off : r_off + _SEQ_PAD, 0:128] = (
                            x0_chunk_buf[r_off : r_off + _SEQ_PAD, :]
                            + xg_buf[r_off : r_off + _SEQ_PAD, 128:256] * retro_alpha_1
                        ).astype(mat_dtype)

                    if has_slot1:
                        assert b0_i is not None and b1_i is not None
                        _apply_retro_obs_3g(
                            p_n,
                            b0_i,
                            b1_i,
                            b2_i,
                            ab_buf,
                            c2_chunk_buf,
                            z_t_h,
                            1,
                            t_total=t_total,
                            mat_dtype=mat_dtype,
                            m_obs_r0=128,
                        )
                        r1_mat = lax.dot_general(
                            ab_buf[1, :, 0:128],
                            hp_buf[1, :, :],
                            (((0,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        xg_buf[0:n_r, 128:256] = r1_mat[0:n_r, :]
                        for r_off in range(0, n_r, _SEQ_PAD):
                            eg24_buf[n_r + r_off : n_r + r_off + _SEQ_PAD, 0:128] = (
                                x0_chunk_buf[128 + r_off : 128 + r_off + _SEQ_PAD, :]
                                + xg_buf[r_off : r_off + _SEQ_PAD, 128:256] * retro_alpha_1
                            ).astype(mat_dtype)

                    tot_rows = (2 * n_r) if has_slot1 else n_r
                    _project_eg_and_censor_fwd(b_pair, n_games, tot_rows)

                def _scatter_24_res_body(g24, _):
                    b0 = g24 * 24
                    for c8 in range(3):
                        for t0, t1 in t_chunks:
                            h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                                h_target[t0:t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                            )
                    p24 = _pack_scatter_meta_n(
                        ev_ref[pl.ds(b0, 24), :],
                        lens_ref[pl.ds(b0, 24), :],
                        t_total=t_total,
                        retro_residual=True,
                    )
                    n_r3 = 3 * _SEQ_PAD
                    _run_dual_pair_res_fwd(b0, p24, n_r3, 6, 0, 1, 2, 3, 4, 5)
                    _run_dual_pair_res_fwd(b0 + 6, p24, n_r3, 6, 6, 7, 8, 9, 10, 11)
                    _run_dual_pair_res_fwd(b0 + 12, p24, n_r3, 6, 12, 13, 14, 15, 16, 17)
                    _run_dual_pair_res_fwd(b0 + 18, p24, n_r3, 6, 18, 19, 20, 21, 22, 23)

                lax.fori_loop(0, n_24, _scatter_24_res_body, None)

                b_tail = n_24 * 24
                rem = bt - b_tail
                for c8 in range(rem // 8):
                    for t0, t1 in t_chunks:
                        h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                            h_target[t0:t1, pl.ds(b_tail + c8 * 8, 8), :], 0, 1
                        )
                p_tail = _pack_scatter_meta_n(
                    ev_ref[b_tail:bt, :],
                    lens_ref[b_tail:bt, :],
                    t_total=t_total,
                    retro_residual=True,
                )
                n_r3 = 3 * _SEQ_PAD
                n_r2 = 2 * _SEQ_PAD
                if rem == 16:
                    _run_dual_pair_res_fwd(b_tail, p_tail, n_r3, 6, 0, 1, 2, 3, 4, 5)
                    _run_dual_pair_res_fwd(b_tail + 6, p_tail, n_r3, 6, 6, 7, 8, 9, 10, 11)
                    _run_dual_pair_res_fwd(b_tail + 12, p_tail, n_r2, 4, 12, 13, None, 14, 15, None)
                elif rem == 8:
                    _run_dual_pair_res_fwd(b_tail, p_tail, n_r3, 6, 0, 1, 2, 3, 4, 5)
                    _run_dual_pair_res_fwd(
                        b_tail + 6, p_tail, n_r2, 2, 6, 7, None, None, None, None
                    )
                else:
                    raise ValueError(
                        f"Unsupported Event-GRU bt={bt} (expected bt in {{32, 64, 128, 256}})"
                    )
            else:

                def _run_dual_3g_pair_eg(
                    p_n: jax.Array,
                    dst_tok: int,
                    a0: int,
                    a1: int,
                    a2: int,
                    b0_i: int,
                    b1_i: int,
                    b2_i: int,
                ) -> None:
                    _build_a_both_3g_T_into(
                        p_n,
                        a0,
                        a1,
                        a2,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    _build_a_both_3g_T_into(
                        p_n,
                        b0_i,
                        b1_i,
                        b2_i,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        1,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    tb1 = lax.dot_general(
                        ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    n_r = 3 * _SEQ_PAD  # 120
                    eg24_buf[dst_tok : dst_tok + n_r, 0:128] = tb0[0:n_r, :]
                    eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :]
                    eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = tb1[0:n_r, :]
                    eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :]

                def _scatter_24_body(g24, _):
                    b0 = g24 * 24
                    for c8 in range(3):
                        for t0, t1 in t_chunks:
                            h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                                h_target[t0:t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                            )
                    p24 = _pack_scatter_meta_n(
                        ev_ref[pl.ds(b0, 24), :],
                        lens_ref[pl.ds(b0, 24), :],
                        t_total=t_total,
                        retro_event_pool=retro_event_pool,
                    )
                    _run_dual_3g_pair_eg(p24, 0, 0, 1, 2, 3, 4, 5)
                    _run_dual_3g_pair_eg(p24, 240, 6, 7, 8, 9, 10, 11)
                    _run_dual_3g_pair_eg(p24, 480, 12, 13, 14, 15, 16, 17)
                    _run_dual_3g_pair_eg(p24, 720, 18, 19, 20, 21, 22, 23)
                    proj24 = lax.dot_general(
                        eg24_buf[...], wout, (((1,), (1,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    out_ref[pl.ds(b0, 24), :, :] = proj24.reshape(24, _SEQ_PAD, W)

                lax.fori_loop(0, n_24, _scatter_24_body, None)

                # Aligned tail (16 games for bt=256/64, 8 games for bt=128/32)
                b_tail = n_24 * 24
                rem = bt - b_tail
                for c8 in range(rem // 8):
                    for t0, t1 in t_chunks:
                        h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                            h_target[t0:t1, pl.ds(b_tail + c8 * 8, 8), :], 0, 1
                        )
                p_tail = _pack_scatter_meta_n(
                    ev_ref[b_tail:bt, :],
                    lens_ref[b_tail:bt, :],
                    t_total=t_total,
                    retro_event_pool=retro_event_pool,
                )
                n_r2 = 2 * _SEQ_PAD  # 80
                if rem == 16:
                    _run_dual_3g_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
                    _run_dual_3g_pair_eg(p_tail, 240, 6, 7, 8, 9, 10, 11)
                    _build_a_both_3g_T_into(
                        p_tail,
                        12,
                        13,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    _build_a_both_3g_T_into(
                        p_tail,
                        14,
                        15,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        1,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    tb1 = lax.dot_general(
                        ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    eg24_buf[480 : 480 + n_r2, 0:128] = tb0[0:n_r2, :]
                    eg24_buf[480 : 480 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
                    eg24_buf[560 : 560 + n_r2, 0:128] = tb1[0:n_r2, :]
                    eg24_buf[560 : 560 + n_r2, 128:256] = tb1[128 : 128 + n_r2, :]
                    proj16 = lax.dot_general(
                        eg24_buf[0 : 16 * _SEQ_PAD, :], wout, (((1,), (1,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    out_ref[b_tail:bt, :, :] = proj16.reshape(16, _SEQ_PAD, W)
                elif rem == 8:
                    _run_dual_3g_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
                    _build_a_both_3g_T_into(
                        p_tail,
                        6,
                        7,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    eg24_buf[240 : 240 + n_r2, 0:128] = tb0[0:n_r2, :]
                    eg24_buf[240 : 240 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
                    proj8 = lax.dot_general(
                        eg24_buf[0 : 8 * _SEQ_PAD, :], wout, (((1,), (1,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    out_ref[b_tail:bt, :, :] = proj8.reshape(8, _SEQ_PAD, W)
                else:
                    raise ValueError(
                        f"Unsupported Event-GRU bt={bt} (expected bt in {{32, 64, 128, 256}})"
                    )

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
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    call_args: list[Any] = [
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
        tile_max_len,
    ]
    if retro_residual:
        in_specs.extend(
            [
                pl.BlockSpec((8, 128), lambda bi: (0, 0)),
                pl.BlockSpec((8, W), lambda bi: (0, 0)),
            ]
        )
        call_args.extend([retro_alpha_8, w_censor_8])
    if emit_h_all:
        out_shape: Any = (
            jax.ShapeDtypeStruct((B_pad, _SEQ_PAD, W), mat_dtype),
            jax.ShapeDtypeStruct((t_total, B_pad, 128), mat_dtype),
        )
        out_specs: Any = (
            pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((t_total, bt, 128), lambda bi: (0, bi, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((B_pad, _SEQ_PAD, W), mat_dtype)
        out_specs = pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0))

    scratch_list: list[Any] = [
        pltpu.VMEM((128, ev_tb_w), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # oh128_chunk_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), jnp.float32),  # x0_chunk_buf
        pltpu.VMEM((_T_CHUNK, 32, 128), jnp.float32),  # c1_stripe_buf (128 KiB)
        pltpu.VMEM((4, bt, 128), jnp.float32),  # x0_hist
        pltpu.VMEM((4, bt, 128), jnp.float32),  # c1_hist
        pltpu.VMEM((bt, 128), jnp.float32),  # h_carry
        pltpu.VMEM((bt, 128), mat_dtype),  # h_cur_m
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # c2_chunk_buf
        pltpu.VMEM((_T_CHUNK * bt, 384), jnp.float32),  # xg_buf
        pltpu.VMEM((bt, 384), jnp.float32),  # u_buf
        pltpu.VMEM((24, t_total, 128), mat_dtype),  # h_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # eg24_buf (0.47 MiB)
    ]
    if not emit_h_all:
        scratch_list.append(pltpu.VMEM((t_total, bt, 128), mat_dtype))  # h_buf

    interpret_arg = _resolve_interpret_arg(interpret)
    res = pl.pallas_call(
        _fwd_kernel,
        name="hydra_event_gru_fwd",
        out_shape=out_shape,
        grid=(n_b,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)
    if emit_h_all:
        return res[0], res[1]
    return res, None


def _gru_fused_bwd_vpu_step(
    xg_buf,
    u_buf,
    dh_buf,
    hprev_buf,
    dprex_buf,
    dpreh_buf,
    dh_z_ref,
    dh_u_ref,
    db_regs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    lens_ref,
    b_r1: jax.Array,
    b_z1: jax.Array,
    bh_n1: jax.Array,
    bx_n1: jax.Array,
    *,
    k: Any,
    sk: Any,
    t_abs: Any,
    bt: int,
    mat_dtype: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-spill `(32, 128)` single-cohort Bwd GRU step with pure register bias accumulation."""
    dbr, dbz, dbn, dbhn = db_regs
    for sub in range(0, bt, 32):
        s_b = slice(sub, sub + 32)
        s_sk = pl.ds(sk * bt + sub, 32)
        s_k = pl.ds(k * bt + sub, 32)

        dh_sum = dh_buf[t_abs, s_b, :].astype(jnp.float32) + dh_z_ref[s_b, :] + dh_u_ref[s_b, :]
        dh_tot = jnp.where(t_abs < lens_ref[s_b, :], dh_sum, 0.0)

        z = jax.nn.sigmoid((xg_buf[s_sk, 128:256] + b_z1) + u_buf[s_sk, 128:256])
        dh_z = dh_tot * z
        dh_z_ref[s_b, :] = dh_z
        dh_1mz = dh_tot - dh_z
        dz_scale = dh_z * (1.0 - z)

        r = jax.nn.sigmoid((xg_buf[s_sk, 0:128] + b_r1) + u_buf[s_sk, 0:128])
        hn_in = u_buf[s_sk, 256:384] + bh_n1
        n = jnp.tanh((r * hn_in + bx_n1) + xg_buf[s_sk, 256:384])

        h_prev = hprev_buf[s_k, :].astype(jnp.float32)
        dz_pre = dz_scale * (h_prev - n)
        dz_m = dz_pre.astype(mat_dtype)
        dprex_buf[s_k, 128:256] = dz_m
        dpreh_buf[s_k, 128:256] = dz_m
        dbz = dbz + _sum_v(dz_pre)

        dn_pre = dh_1mz * (1.0 - n * n)
        dprex_buf[s_k, 256:384] = dn_pre.astype(mat_dtype)
        dbn = dbn + _sum_v(dn_pre)

        dhn_pre = dn_pre * r
        dpreh_buf[s_k, 256:384] = dhn_pre.astype(mat_dtype)
        dbhn = dbhn + _sum_v(dhn_pre)

        dr_pre = dhn_pre * hn_in * (1.0 - r)
        dr_m = dr_pre.astype(mat_dtype)
        dprex_buf[s_k, 0:128] = dr_m
        dpreh_buf[s_k, 0:128] = dr_m
        dbr = dbr + _sum_v(dr_pre)
    return dbr, dbz, dbn, dbhn


def _gru_fused_bwd_vpu_cohort(
    xg_c_buf,
    u_c_buf,
    dh_buf,
    hprev_c,
    dprex_c,
    dpreh_c,
    dh_z_c,
    dh_u_c,
    db_regs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    lens_ref,
    b_r1: jax.Array,
    b_z1: jax.Array,
    bh_n1: jax.Array,
    bx_n1: jax.Array,
    *,
    k: Any,
    sk: Any,
    t_abs: Any,
    c_off: int,
    half_bt: int,
    mat_dtype: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-spill `(32, 128)` Dual-256 cohort Bwd GRU step with pure register bias accumulation."""
    dbr, dbz, dbn, dbhn = db_regs
    for sub in range(0, half_bt, 32):
        s_c = slice(sub, sub + 32)
        s_b = slice(c_off + sub, c_off + sub + 32)
        s_sk = pl.ds(sk * half_bt + sub, 32)
        s_k = pl.ds(k * half_bt + sub, 32)

        dh_sum = dh_buf[t_abs, s_b, :].astype(jnp.float32) + dh_z_c[s_c, :] + dh_u_c[s_c, :]
        dh_tot = jnp.where(t_abs < lens_ref[s_b, :], dh_sum, 0.0)

        z = jax.nn.sigmoid((xg_c_buf[s_sk, 128:256] + b_z1) + u_c_buf[s_sk, 128:256])
        dh_z = dh_tot * z
        dh_z_c[s_c, :] = dh_z
        dh_1mz = dh_tot - dh_z
        dz_scale = dh_z * (1.0 - z)

        r = jax.nn.sigmoid((xg_c_buf[s_sk, 0:128] + b_r1) + u_c_buf[s_sk, 0:128])
        hn_in = u_c_buf[s_sk, 256:384] + bh_n1
        n = jnp.tanh((r * hn_in + bx_n1) + xg_c_buf[s_sk, 256:384])

        h_prev = hprev_c[s_k, :].astype(jnp.float32)
        dz_pre = dz_scale * (h_prev - n)
        dz_m = dz_pre.astype(mat_dtype)
        dprex_c[s_k, 128:256] = dz_m
        dpreh_c[s_k, 128:256] = dz_m
        dbz = dbz + _sum_v(dz_pre)

        dn_pre = dh_1mz * (1.0 - n * n)
        dprex_c[s_k, 256:384] = dn_pre.astype(mat_dtype)
        dbn = dbn + _sum_v(dn_pre)

        dhn_pre = dn_pre * r
        dpreh_c[s_k, 256:384] = dhn_pre.astype(mat_dtype)
        dbhn = dbhn + _sum_v(dhn_pre)

        dr_pre = dhn_pre * hn_in * (1.0 - r)
        dr_m = dr_pre.astype(mat_dtype)
        dprex_c[s_k, 0:128] = dr_m
        dpreh_c[s_k, 0:128] = dr_m
        dbr = dbr + _sum_v(dr_pre)
    return dbr, dbz, dbn, dbhn


def _fused_event_gru_bwd_dual256_pallas(
    ev_bt_128: jax.Array,  # [B_pad, 128] u32
    lens_128: jax.Array,  # [B_pad, 128] i32
    h_all_tb: jax.Array,  # [T, B_pad, 128] mat_dtype
    d_out_pad: jax.Array,  # [B_pad, 40, W] mat_dtype
    emb_128: jax.Array,  # [128, 128] mat_dtype
    dw1_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw1_b_8: jax.Array,  # [8, 128] f32
    dw2_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw2_b_8: jax.Array,  # [8, 128] f32
    wx_m: jax.Array,  # [128, 384] mat_dtype
    wh_m: jax.Array,  # [128, 384] mat_dtype
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    wout_m: jax.Array,  # [W, 256] mat_dtype
    *,
    t_total: int | None = None,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,
    perm: jax.Array | None = None,
):
    """Dual-256 (`bt=512 = 256A + 256B`) Fused Event-GRU Backward (`~49.7 MiB` at `W=256, T=72`).

    Uses Sliding-Window Reverse Conv Remat (eliminating 36 MiB full-T `oh128/x0/p1/p2` buffers),
    2-slot HBM-streamed `dout_stage` (with direct indexed HBM gather when `perm` is provided),
    1-slot HBM-loaded `h_tile_buf`, base-pointer-disjoint Dual-256 MXU||VPU ping-pong with pure
    register bias accumulation, exact `tile_max_len` early-exit + `max_len == 0` full-tile skip,
    and `t_chunks` scatter transpose skip.
    """
    t_eff = int(h_all_tb.shape[0]) if t_total is None else int(t_total)
    assert t_eff in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_eff}"
    if retro_residual:
        assert retro_alpha_8 is not None
    bt = 512
    half_bt = 256
    ab_rows = _scatter_ab_rows(t_eff)
    t_chunks = _t_chunks_24(t_eff)
    B_pad = ev_bt_128.shape[0]
    W = wout_m.shape[0]
    n_b = B_pad // bt
    use_perm_hbm = perm is not None
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_eff)

    def _bwd_kernel(*refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            h_all_ref,
            dout_ref,
            emb_ref,
            dw1w_ref,
            dw1b_ref,
            dw2w_ref,
            dw2b_ref,
            wx_ref,
            wh_ref,
            bx_ref,
            bh_ref,
            wout_ref,
            tile_max_len_ref,
        ) = refs[idx : idx + 15]
        idx += 15
        perm_ref: Any = None
        if use_perm_hbm:
            perm_ref = refs[idx]
            idx += 1
        retro_alpha_ref: Any = None
        if retro_residual:
            retro_alpha_ref = refs[idx]
            idx += 1
        (
            demb_out,
            ddw1w_out,
            ddw1b_out,
            ddw2w_out,
            ddw2b_out,
            dwx_out,
            dwh_out,
            dbx_out,
            dbh_out,
            dwout_out,
        ) = refs[idx : idx + 10]
        idx += 10
        dalpha_out: Any = None
        dw_censor_out: Any = None
        if retro_residual:
            dalpha_out, dw_censor_out = refs[idx], refs[idx + 1]
            idx += 2
        (
            demb_acc,
            ddw1w_acc,
            ddw1b_acc,
            ddw2w_acc,
            ddw2b_acc,
            dwx_acc,
            dwh_acc,
            dbx_acc,
            dbh_acc,
            dwout_acc,
            db4_acc,
            ev_tb_buf,
            h_tile_buf,
            dh_buf,
            oh128_win,
            x0_win,
            p1_chunk,
            p2_chunk,
            hist_a,
            hist_b,
            dh_z_a,
            dh_z_b,
            dh_u_a,
            dh_u_b,
            hprev_a,
            hprev_b,
            dpreh_a,
            dpreh_b,
            c2_a,
            c2_b,
            dprex_a,
            dprex_b,
            xg_a_buf,
            xg_b_buf,
            u_a_buf,
            u_b_buf,
            dc2_buf,
            stripe_a,
            stripe_b,
            wh_t_buf,
            wx_t_buf,
            h_stage,
            dh_stage,
            ab_buf,
            hp_buf,
            dtok_buf,
            eg24_buf,
            deg24_buf,
            dout_stage,
            dma_sems,
        ) = refs[idx : idx + 50]
        idx += 50
        dalpha_acc: Any = None
        dw_censor_acc: Any = None
        ab_retro_buf: Any = None
        if retro_residual:
            dalpha_acc, dw_censor_acc, ab_retro_buf = refs[idx], refs[idx + 1], refs[idx + 2]
            idx += 3
        assert idx == len(refs)

        bi = pl.program_id(0)
        tile_b0 = bi * bt
        max_len = tile_max_len_ref[bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)

        @pl.when(bi == 0)
        def _init_global():
            demb_acc[...] = jnp.zeros((128, 128), dtype=jnp.float32)
            ddw1w_acc[...] = jnp.zeros((5, 8, 128), dtype=jnp.float32)
            ddw1b_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
            ddw2w_acc[...] = jnp.zeros((5, 8, 128), dtype=jnp.float32)
            ddw2b_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
            dwx_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dwh_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dwout_acc[...] = jnp.zeros((W, 256), dtype=jnp.float32)
            for slot in range(4):
                db4_acc[slot, :, :] = jnp.zeros((8, 128), dtype=jnp.float32)
            if retro_residual:
                dalpha_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
                dw_censor_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            wh_t_buf[...] = jnp.swapaxes(wh_ref[...], 0, 1)
            wx_t_buf[...] = jnp.swapaxes(wx_ref[...], 0, 1)

        @pl.when(n_act_chunks > 0)
        def _run_active_tile():
            def _start_dout_gather(slot: int, b_off: Any, n_g: int) -> None:
                if use_perm_hbm:

                    def _one(j, _):
                        orig_g = perm_ref[tile_b0 + b_off + j]
                        pltpu.make_async_copy(
                            dout_ref.at[orig_g], dout_stage.at[slot, j], dma_sems.at[slot]
                        ).start()

                    lax.fori_loop(0, n_g, _one, None)
                else:
                    dst = dout_stage.at[slot] if n_g == 24 else dout_stage.at[slot, 0:n_g]
                    pltpu.make_async_copy(
                        dout_ref.at[pl.ds(tile_b0 + b_off, n_g)], dst, dma_sems.at[slot]
                    ).start()

            def _wait_dout_gather(slot: int, b_off: Any, n_g: int) -> None:
                if use_perm_hbm:

                    def _one(j, _):
                        orig_g = perm_ref[tile_b0 + b_off + j]
                        pltpu.make_async_copy(
                            dout_ref.at[orig_g], dout_stage.at[slot, j], dma_sems.at[slot]
                        ).wait()

                    lax.fori_loop(0, n_g, _one, None)
                else:
                    dst = dout_stage.at[slot] if n_g == 24 else dout_stage.at[slot, 0:n_g]
                    pltpu.make_async_copy(
                        dout_ref.at[pl.ds(tile_b0 + b_off, n_g)], dst, dma_sems.at[slot]
                    ).wait()

            # Overlap 1-slot h_tile_buf DMA & dout_stage[0] prefetch behind ev_tb_buf transpose
            c_h = pltpu.make_async_copy(
                h_all_ref.at[:, pl.ds(tile_b0, bt), :], h_tile_buf, dma_sems.at[2]
            )
            c_h.start()
            _start_dout_gather(0, 0, 24)

            for c0 in range(0, bt, 128):
                ev_tb_buf[:, c0 : c0 + 128] = jnp.swapaxes(ev_ref[c0 : c0 + 128, :], 0, 1)

            emb_128_v = emb_ref[...]
            w1 = [dw1w_ref[j, :, :][0:1, :] for j in range(5)]
            b1 = dw1b_ref[...][0:1, :]
            w2 = [dw2w_ref[j, :, :][0:1, :] for j in range(5)]
            b2 = dw2b_ref[...][0:1, :]
            wx = wx_ref[...]
            wh = wh_ref[...]
            wh_t = wh_t_buf[...]
            wx_t = wx_t_buf[...]
            bx_r1 = bx_ref[:, 0:128][0:1, :]
            bx_z1 = bx_ref[:, 128:256][0:1, :]
            bx_n1 = bx_ref[:, 256:384][0:1, :]
            bh_r1 = bh_ref[:, 0:128][0:1, :]
            bh_z1 = bh_ref[:, 128:256][0:1, :]
            bh_n1 = bh_ref[:, 256:384][0:1, :]
            b_r1 = bx_r1 + bh_r1
            b_z1 = bx_z1 + bh_z1
            wout = wout_ref[...]
            oh_shift, oh_mask, oh_target = _build_oh128_unpack_tables()

            # Phase 1: 2-Slot HBM-Streamed 24-Game w_out_proj + 3-Game Dual-MXU Scatter Bwd
            sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
            z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
            z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
            z_t_h = jnp.zeros((t_eff if t_eff <= _T_TOTAL else 48, 128), dtype=mat_dtype)
            z8_d = jnp.zeros((128 - 3 * _SEQ_PAD, 128), dtype=mat_dtype)
            z48_d = jnp.zeros((128 - 2 * _SEQ_PAD, 128), dtype=mat_dtype)
            for slot in (0, 1):
                for r0 in range(3 * t_eff, ab_rows, 48):
                    step = min(48, ab_rows - r0)
                    ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                    hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
                    if retro_residual:
                        ab_retro_buf[slot, r0 : r0 + step, :] = jnp.zeros(
                            (step, 128), dtype=mat_dtype
                        )
                dtok_buf[slot, 3 * _SEQ_PAD : 128, :] = z8_d
                dtok_buf[slot, 128 + 3 * _SEQ_PAD : 256, :] = z8_d
            # Pre-zero inactive h_stage t_chunks once per tile so t0 >= max_len transposes skip safely
            for t0, t1 in t_chunks:

                @pl.when(t0 >= max_len)
                def _zero_unused_h_stage_bwd(_t0=t0, _t1=t1):
                    z_ht = jnp.zeros((_t1 - _t0, 128), dtype=mat_dtype)
                    for gi_z in range(24):
                        h_stage[gi_z, _t0:_t1, :] = z_ht

            c_h.wait()

            n_24 = bt // 24  # 21 (odd => last g24=20 is slot 0, tail rem=8 is slot 1)
            b_tail = n_24 * 24  # 504

            if retro_residual:
                retro_alpha_1 = retro_alpha_ref[...][0:1, :]
                row0_m = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(jnp.float32)
                z8_f32 = jnp.zeros((8, 128), dtype=jnp.float32)

                def _accum_dw_censor_triplet(
                    in_slot: Any,
                    local_src: int,
                    c_rate_3g: jax.Array,
                    n_g: int,
                    n_r: int,
                    z_pad_d: jax.Array,
                ) -> None:
                    c_r0_m = (c_rate_3g * row0_m).astype(mat_dtype)
                    for w0 in range(0, W, 128):
                        d_w = jnp.concatenate(
                            [
                                dout_stage[
                                    in_slot, local_src : local_src + n_g, :, w0 : w0 + 128
                                ].reshape(n_r, 128),
                                z_pad_d,
                            ],
                            axis=0,
                        )
                        dw_censor_acc[:, w0 : w0 + 128] = dw_censor_acc[
                            :, w0 : w0 + 128
                        ] + lax.dot_general(c_r0_m, d_w, (((1,), (0,)), ((), ())), **dot_kw)

                def _finish_bwd_slot_res(
                    s_i: int,
                    d_off: int,
                    n_r: int,
                    g0: int,
                    g1: int,
                    g2: int | None,
                    pad_dtok_tail: bool,
                ) -> None:
                    tb_s = lax.dot_general(
                        ab_buf[s_i, :, :], hp_buf[s_i, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    dc2_buf[0:n_r, :] = tb_s[0:n_r, :]
                    eg24_buf[d_off : d_off + n_r, 128:256] = tb_s[128 : 128 + n_r, :].astype(
                        mat_dtype
                    )

                    r_s = lax.dot_general(
                        ab_retro_buf[s_i, :, :],
                        hp_buf[s_i, :, :],
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    dc2_buf[128 : 128 + n_r, :] = r_s[0:n_r, :]
                    da_s = z8_f32
                    for r0 in range(0, n_r, _SEQ_PAD):
                        r_g = dc2_buf[128 + r0 : 128 + r0 + _SEQ_PAD, :]
                        eg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128] = (
                            dc2_buf[r0 : r0 + _SEQ_PAD, :] + r_g * retro_alpha_1
                        ).astype(mat_dtype)
                        de0_g = deg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128].astype(
                            jnp.float32
                        )
                        prod_g = de0_g * r_g
                        da_s = da_s + _sum_v(prod_g[0:32, :]) + prod_g[32:40, :]
                    dalpha_acc[...] = dalpha_acc[...] + da_s

                    dtok_buf[s_i, 0:n_r, :] = deg24_buf[d_off : d_off + n_r, 0:128]
                    dtok_buf[s_i, 128 : 128 + n_r, :] = deg24_buf[d_off : d_off + n_r, 128:256]
                    if pad_dtok_tail:
                        dtok_buf[s_i, n_r:128, :] = z48_d
                        dtok_buf[s_i, 128 + n_r : 256, :] = z48_d
                    dh_base = lax.dot_general(
                        ab_buf[s_i, :, :], dtok_buf[s_i, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    )
                    xg_a_buf[0:t_eff, 0:128] = dh_base[0:t_eff, :]
                    xg_a_buf[0:t_eff, 128:256] = dh_base[t_eff : 2 * t_eff, :]
                    if g2 is not None:
                        xg_a_buf[0:t_eff, 256:384] = dh_base[2 * t_eff : 3 * t_eff, :]

                    for r0 in range(0, n_r, _SEQ_PAD):
                        dtok_buf[s_i, r0 : r0 + _SEQ_PAD, :] = (
                            deg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128].astype(jnp.float32)
                            * retro_alpha_1
                        ).astype(mat_dtype)
                    dh_retro = lax.dot_general(
                        ab_retro_buf[s_i, :, :],
                        dtok_buf[s_i, 0:128, :],
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    u_a_buf[0:t_eff, 0:128] = dh_retro[0:t_eff, :]
                    u_a_buf[0:t_eff, 128:256] = dh_retro[t_eff : 2 * t_eff, :]
                    if g2 is not None:
                        u_a_buf[0:t_eff, 256:384] = dh_retro[2 * t_eff : 3 * t_eff, :]

                    for t0, t1 in t_chunks:
                        dh_stage[g0, t0:t1, :] = (
                            xg_a_buf[t0:t1, 0:128] + u_a_buf[t0:t1, 0:128]
                        ).astype(mat_dtype)
                        dh_stage[g1, t0:t1, :] = (
                            xg_a_buf[t0:t1, 128:256] + u_a_buf[t0:t1, 128:256]
                        ).astype(mat_dtype)
                        if g2 is not None:
                            dh_stage[g2, t0:t1, :] = (
                                xg_a_buf[t0:t1, 256:384] + u_a_buf[t0:t1, 256:384]
                            ).astype(mat_dtype)

                def _run_dual_3g_bwd_pair_res(
                    in_slot: Any,
                    local_base: int,
                    p_n: jax.Array,
                    dst_tok: int,
                    a0: int,
                    a1: int,
                    a2: int,
                    b0_i: int,
                    b1_i: int,
                    b2_i: int,
                ) -> None:
                    n_r = 3 * _SEQ_PAD
                    c_rate0 = _build_a_both_3g_T_into(
                        p_n,
                        a0,
                        a1,
                        a2,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_residual=True,
                        ab_retro_buf=ab_retro_buf,
                    )
                    assert c_rate0 is not None
                    _accum_dw_censor_triplet(in_slot, local_base, c_rate0, 3, n_r, z8_d)
                    c_rate1 = _build_a_both_3g_T_into(
                        p_n,
                        b0_i,
                        b1_i,
                        b2_i,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        1,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_residual=True,
                        ab_retro_buf=ab_retro_buf,
                    )
                    assert c_rate1 is not None
                    _accum_dw_censor_triplet(in_slot, local_base + 3, c_rate1, 3, n_r, z8_d)
                    _finish_bwd_slot_res(0, dst_tok, n_r, a0, a1, a2, False)
                    _finish_bwd_slot_res(1, dst_tok + n_r, n_r, b0_i, b1_i, b2_i, False)

                def _scatter_bwd_24_pipelined(g24, _):
                    b0 = g24 * 24
                    cur_slot = g24 & jnp.int32(1)
                    b_next = jnp.minimum((g24 + jnp.int32(1)) * 24, (n_24 - 1) * 24)

                    @pl.when((g24 + 1 < n_24) & (cur_slot == 0))
                    def _pref_s1():
                        _start_dout_gather(1, b_next, 24)

                    @pl.when((g24 + 1 < n_24) & (cur_slot == 1))
                    def _pref_s0():
                        _start_dout_gather(0, b_next, 24)

                    @pl.when(g24 == n_24 - 1)
                    def _pref_tail():
                        _start_dout_gather(1, b_tail, 8)

                    @pl.when(cur_slot == 0)
                    def _wait_s0():
                        _wait_dout_gather(0, b0, 24)

                    @pl.when(cur_slot == 1)
                    def _wait_s1():
                        _wait_dout_gather(1, b0, 24)

                    dout24 = dout_stage[cur_slot, :, :, :].reshape(24 * _SEQ_PAD, W)
                    deg24_buf[...] = lax.dot_general(
                        dout24, wout, (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    for t0, t1 in t_chunks:

                        @pl.when(t0 < max_len)
                        def _stage_h_bwd_res(_t0=t0, _t1=t1):
                            for c8 in range(3):
                                h_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :] = jnp.swapaxes(
                                    h_tile_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                                )

                    p24 = _pack_scatter_meta_n(
                        ev_ref[pl.ds(b0, 24), :],
                        lens_ref[pl.ds(b0, 24), :],
                        t_total=t_eff,
                        retro_residual=True,
                    )
                    _run_dual_3g_bwd_pair_res(cur_slot, 0, p24, 0, 0, 1, 2, 3, 4, 5)
                    _run_dual_3g_bwd_pair_res(cur_slot, 6, p24, 240, 6, 7, 8, 9, 10, 11)
                    _run_dual_3g_bwd_pair_res(cur_slot, 12, p24, 480, 12, 13, 14, 15, 16, 17)
                    _run_dual_3g_bwd_pair_res(cur_slot, 18, p24, 720, 18, 19, 20, 21, 22, 23)
                    dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                        dout24, eg24_buf[...], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    for t0, t1 in t_chunks:

                        @pl.when(t0 < max_len)
                        def _scatter_dh_bwd_res(_t0=t0, _t1=t1):
                            for c8 in range(3):
                                dh_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                                    dh_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :], 0, 1
                                )

                lax.fori_loop(0, n_24, _scatter_bwd_24_pipelined, None)

                _wait_dout_gather(1, b_tail, 8)

                dout8 = dout_stage[1, 0:8, :, :].reshape(8 * _SEQ_PAD, W)
                deg24_buf[0 : 8 * _SEQ_PAD, :] = lax.dot_general(
                    dout8, wout, (((1,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _stage_h_bwd_res_tail(_t0=t0, _t1=t1):
                        h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(
                            h_tile_buf[_t0:_t1, pl.ds(b_tail, 8), :], 0, 1
                        )

                p_tail = _pack_scatter_meta_n(
                    ev_ref[b_tail:bt, :],
                    lens_ref[b_tail:bt, :],
                    t_total=t_eff,
                    retro_residual=True,
                )
                n_r2 = 2 * _SEQ_PAD
                _run_dual_3g_bwd_pair_res(1, 0, p_tail, 0, 0, 1, 2, 3, 4, 5)
                c_r6 = _build_a_both_3g_T_into(
                    p_tail,
                    6,
                    7,
                    None,
                    sc_shift,
                    sc_mask,
                    sc_target,
                    gm0_f,
                    gm1_f,
                    gm2_f,
                    z40_u32,
                    z8_u32,
                    h_stage,
                    z_t_h,
                    ab_buf,
                    hp_buf,
                    0,
                    t_total=t_eff,
                    mat_dtype=mat_dtype,
                    retro_residual=True,
                    ab_retro_buf=ab_retro_buf,
                )
                assert c_r6 is not None
                _accum_dw_censor_triplet(1, 6, c_r6, 2, n_r2, z48_d)
                _finish_bwd_slot_res(0, 240, n_r2, 6, 7, None, True)
                dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                    dout8, eg24_buf[0 : 8 * _SEQ_PAD, :], (((0,), (0,)), ((), ())), **dot_kw
                )
                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _scatter_dh_bwd_res_tail(_t0=t0, _t1=t1):
                        dh_buf[_t0:_t1, pl.ds(b_tail, 8), :] = jnp.swapaxes(
                            dh_stage[0:8, _t0:_t1, :], 0, 1
                        )
            else:

                def _run_dual_3g_bwd_pair_eg(
                    p_n: jax.Array,
                    dst_tok: int,
                    a0: int,
                    a1: int,
                    a2: int,
                    b0_i: int,
                    b1_i: int,
                    b2_i: int,
                ) -> None:
                    _build_a_both_3g_T_into(
                        p_n,
                        a0,
                        a1,
                        a2,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    _build_a_both_3g_T_into(
                        p_n,
                        b0_i,
                        b1_i,
                        b2_i,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        1,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    tb1 = lax.dot_general(
                        ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    n_r = 3 * _SEQ_PAD
                    eg24_buf[dst_tok : dst_tok + n_r, 0:128] = tb0[0:n_r, :]
                    eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :]
                    eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = tb1[0:n_r, :]
                    eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :]

                    dtok_buf[0, 0:n_r, :] = deg24_buf[dst_tok : dst_tok + n_r, 0:128]
                    dtok_buf[0, 128 : 128 + n_r, :] = deg24_buf[dst_tok : dst_tok + n_r, 128:256]
                    dtok_buf[1, 0:n_r, :] = deg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128]
                    dtok_buf[1, 128 : 128 + n_r, :] = deg24_buf[
                        dst_tok + n_r : dst_tok + 2 * n_r, 128:256
                    ]

                    dh0 = lax.dot_general(
                        ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    dh1 = lax.dot_general(
                        ab_buf[1, :, :], dtok_buf[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)

                    dh_stage[a0, :, :] = dh0[0:t_eff, :]
                    dh_stage[a1, :, :] = dh0[t_eff : 2 * t_eff, :]
                    dh_stage[a2, :, :] = dh0[2 * t_eff : 3 * t_eff, :]
                    dh_stage[b0_i, :, :] = dh1[0:t_eff, :]
                    dh_stage[b1_i, :, :] = dh1[t_eff : 2 * t_eff, :]
                    dh_stage[b2_i, :, :] = dh1[2 * t_eff : 3 * t_eff, :]

                def _scatter_bwd_24_pipelined(g24, _):
                    b0 = g24 * 24
                    cur_slot = g24 & jnp.int32(1)
                    b_next = jnp.minimum((g24 + jnp.int32(1)) * 24, (n_24 - 1) * 24)

                    @pl.when((g24 + 1 < n_24) & (cur_slot == 0))
                    def _pref_s1():
                        _start_dout_gather(1, b_next, 24)

                    @pl.when((g24 + 1 < n_24) & (cur_slot == 1))
                    def _pref_s0():
                        _start_dout_gather(0, b_next, 24)

                    @pl.when(g24 == n_24 - 1)
                    def _pref_tail():
                        _start_dout_gather(1, b_tail, 8)

                    @pl.when(cur_slot == 0)
                    def _wait_s0():
                        _wait_dout_gather(0, b0, 24)

                    @pl.when(cur_slot == 1)
                    def _wait_s1():
                        _wait_dout_gather(1, b0, 24)

                    dout24 = dout_stage[cur_slot, :, :, :].reshape(24 * _SEQ_PAD, W)
                    deg24_buf[...] = lax.dot_general(
                        dout24, wout, (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    for t0, t1 in t_chunks:

                        @pl.when(t0 < max_len)
                        def _stage_h_bwd(_t0=t0, _t1=t1):
                            for c8 in range(3):
                                h_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :] = jnp.swapaxes(
                                    h_tile_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                                )

                    p24 = _pack_scatter_meta_n(
                        ev_ref[pl.ds(b0, 24), :],
                        lens_ref[pl.ds(b0, 24), :],
                        t_total=t_eff,
                        retro_event_pool=retro_event_pool,
                    )
                    _run_dual_3g_bwd_pair_eg(p24, 0, 0, 1, 2, 3, 4, 5)
                    _run_dual_3g_bwd_pair_eg(p24, 240, 6, 7, 8, 9, 10, 11)
                    _run_dual_3g_bwd_pair_eg(p24, 480, 12, 13, 14, 15, 16, 17)
                    _run_dual_3g_bwd_pair_eg(p24, 720, 18, 19, 20, 21, 22, 23)
                    dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                        dout24, eg24_buf[...], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    for t0, t1 in t_chunks:

                        @pl.when(t0 < max_len)
                        def _scatter_dh_bwd(_t0=t0, _t1=t1):
                            for c8 in range(3):
                                dh_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                                    dh_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :], 0, 1
                                )

                lax.fori_loop(0, n_24, _scatter_bwd_24_pipelined, None)

                _wait_dout_gather(1, b_tail, 8)

                dout8 = dout_stage[1, 0:8, :, :].reshape(8 * _SEQ_PAD, W)
                deg24_buf[0 : 8 * _SEQ_PAD, :] = lax.dot_general(
                    dout8, wout, (((1,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _stage_h_bwd_tail(_t0=t0, _t1=t1):
                        h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(
                            h_tile_buf[_t0:_t1, pl.ds(b_tail, 8), :], 0, 1
                        )

                p_tail = _pack_scatter_meta_n(
                    ev_ref[b_tail:bt, :],
                    lens_ref[b_tail:bt, :],
                    t_total=t_eff,
                    retro_event_pool=retro_event_pool,
                )
                n_r2 = 2 * _SEQ_PAD
                _run_dual_3g_bwd_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
                _build_a_both_3g_T_into(
                    p_tail,
                    6,
                    7,
                    None,
                    sc_shift,
                    sc_mask,
                    sc_target,
                    gm0_f,
                    gm1_f,
                    gm2_f,
                    z40_u32,
                    z8_u32,
                    h_stage,
                    z_t_h,
                    ab_buf,
                    hp_buf,
                    0,
                    t_total=t_eff,
                    mat_dtype=mat_dtype,
                    retro_event_pool=retro_event_pool,
                )
                tb0 = lax.dot_general(
                    ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                eg24_buf[240 : 240 + n_r2, 0:128] = tb0[0:n_r2, :]
                eg24_buf[240 : 240 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
                dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                    dout8, eg24_buf[0 : 8 * _SEQ_PAD, :], (((0,), (0,)), ((), ())), **dot_kw
                )
                dtok_buf[0, 0:n_r2, :] = deg24_buf[240 : 240 + n_r2, 0:128]
                dtok_buf[0, n_r2:128, :] = z48_d
                dtok_buf[0, 128 : 128 + n_r2, :] = deg24_buf[240 : 240 + n_r2, 128:256]
                dtok_buf[0, 128 + n_r2 : 256, :] = z48_d
                dh0 = lax.dot_general(
                    ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                dh_stage[6, :, :] = dh0[0:t_eff, :]
                dh_stage[7, :, :] = dh0[t_eff : 2 * t_eff, :]
                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _scatter_dh_bwd_tail(_t0=t0, _t1=t1):
                        dh_buf[_t0:_t1, pl.ds(b_tail, 8), :] = jnp.swapaxes(
                            dh_stage[0:8, _t0:_t1, :], 0, 1
                        )

            # Phase 3: Reverse Sliding-Window Conv Remat + Dual-256 Ping-Pong GRU/Conv/Emb Bwd
            for j in range(4):
                _zero_2d_tiled(hist_a.at[j], bt, 128, jnp.float32)
                _zero_2d_tiled(hist_b.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(dh_z_a, half_bt, 128, jnp.float32)
            _zero_2d_tiled(dh_z_b, half_bt, 128, jnp.float32)
            _zero_2d_tiled(dh_u_a, half_bt, 128, jnp.float32)
            _zero_2d_tiled(dh_u_b, half_bt, 128, jnp.float32)

            z64_m = jnp.zeros((64, 128), dtype=mat_dtype)
            z32_m = jnp.zeros((32, 128), dtype=mat_dtype)
            z32_f = jnp.zeros((32, 128), dtype=jnp.float32)
            z8 = jnp.zeros((8, 128), dtype=jnp.float32)

            def _fill_oh_x0_slot(slot: Any, chunk_idx: Any) -> None:
                t_b_c = chunk_idx * _T_CHUNK

                def _fill_cohort(ci_c, _):
                    c_off = ci_c * half_bt
                    win_off = ci_c * (_T_CHUNK * half_bt)
                    _unpack_oh128_chunk_into(
                        ev_tb_buf,
                        oh128_win,
                        t_b_c,
                        win_off,
                        oh_shift,
                        oh_mask,
                        oh_target,
                        bt=half_bt,
                        mat_dtype=mat_dtype,
                        col_base=c_off,
                        dst_slot=slot,
                    )
                    for h4 in (0, 4):
                        x0_win[slot, pl.ds(win_off + h4 * half_bt, 4 * half_bt), :] = (
                            lax.dot_general(
                                oh128_win[slot, pl.ds(win_off + h4 * half_bt, 4 * half_bt), :],
                                emb_128_v,
                                (((1,), (0,)), ((), ())),
                                **dot_kw,
                            )
                        )

                lax.fori_loop(0, 2, _fill_cohort, None)

            def _chunk_bwd_body(rc, _):
                ci = n_act_chunks - jnp.int32(1) - rc
                t_base = ci * _T_CHUNK
                prev_idx = jnp.maximum(t_base - jnp.int32(1), jnp.int32(0))
                cur_slot = rc & jnp.int32(1)
                prev_slot = jnp.int32(1) - cur_slot
                n_fill = (rc == jnp.int32(0)).astype(jnp.int32) + (ci > jnp.int32(0)).astype(
                    jnp.int32
                )

                def _do_fill(fi, _):
                    is_init = (rc == jnp.int32(0)) & (fi == jnp.int32(0))
                    f_slot = jnp.where(is_init, cur_slot, prev_slot)
                    f_chunk = jnp.where(is_init, ci, ci - jnp.int32(1))
                    _fill_oh_x0_slot(f_slot, f_chunk)

                lax.fori_loop(0, n_fill, _do_fill, None)

                # 3.0 Sliding-Window DWConv1 -> DWConv2 remat into p1_chunk, p2_chunk, c2_a/b
                for c_off, win_off, c2_dst in (
                    (0, 0, c2_a),
                    (half_bt, _T_CHUNK * half_bt, c2_b),
                ):

                    def _remat_conv_stripe(si, _, _c_off=c_off, _win_off=win_off, _c2_dst=c2_dst):
                        r0 = si * 32
                        b_s = pl.ds(_c_off + r0, 32)

                        @pl.when(ci > 0)
                        def _halo_prev():
                            x_m4 = x0_win[prev_slot, pl.ds(_win_off + 0 * half_bt + r0, 32), :]
                            x_m3 = x0_win[prev_slot, pl.ds(_win_off + 1 * half_bt + r0, 32), :]
                            x_m2 = x0_win[prev_slot, pl.ds(_win_off + 2 * half_bt + r0, 32), :]
                            x_m1 = x0_win[prev_slot, pl.ds(_win_off + 3 * half_bt + r0, 32), :]
                            for jh in range(4):
                                x_k = x0_win[
                                    prev_slot, pl.ds(_win_off + (4 + jh) * half_bt + r0, 32), :
                                ]
                                p1_h = b1 + x_m4 * w1[0]
                                p1_h = p1_h + x_m3 * w1[1]
                                p1_h = p1_h + x_m2 * w1[2]
                                p1_h = p1_h + x_m1 * w1[3]
                                p1_h = p1_h + x_k * w1[4]
                                stripe_b[jh, :, :] = jax.nn.silu(p1_h)
                                stripe_b[4 + jh, :, :] = x_k
                                x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k

                        @pl.when(ci == 0)
                        def _halo_zero():
                            for jh in range(8):
                                stripe_b[jh, :, :] = z32_f

                        x_m4 = stripe_b[4, :, :]
                        x_m3 = stripe_b[5, :, :]
                        x_m2 = stripe_b[6, :, :]
                        x_m1 = stripe_b[7, :, :]
                        for k in range(_T_CHUNK):
                            x_k = x0_win[cur_slot, pl.ds(_win_off + k * half_bt + r0, 32), :]
                            p1_k = b1 + x_m4 * w1[0]
                            p1_k = p1_k + x_m3 * w1[1]
                            p1_k = p1_k + x_m2 * w1[2]
                            p1_k = p1_k + x_m1 * w1[3]
                            p1_k = p1_k + x_k * w1[4]
                            p1_chunk[k, b_s, :] = p1_k.astype(mat_dtype)
                            stripe_a[k, :, :] = jax.nn.silu(p1_k)
                            x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k

                        c1_m4 = stripe_b[0, :, :]
                        c1_m3 = stripe_b[1, :, :]
                        c1_m2 = stripe_b[2, :, :]
                        c1_m1 = stripe_b[3, :, :]
                        lens_s = lens_ref[b_s, :]
                        for k in range(_T_CHUNK):
                            t_abs = t_base + k
                            c1_k = stripe_a[k, :, :]
                            p2_k = b2 + c1_m4 * w2[0]
                            p2_k = p2_k + c1_m3 * w2[1]
                            p2_k = p2_k + c1_m2 * w2[2]
                            p2_k = p2_k + c1_m1 * w2[3]
                            p2_k = p2_k + c1_k * w2[4]
                            p2_chunk[k, b_s, :] = p2_k.astype(mat_dtype)
                            c2_k = jnp.where(t_abs < lens_s, jax.nn.silu(p2_k), 0.0)
                            _c2_dst[pl.ds(k * half_bt + r0, 32), :] = c2_k.astype(mat_dtype)
                            c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k

                    lax.fori_loop(0, half_bt // 32, _remat_conv_stripe, None)

                # 3.1 Stage disjoint hprev_a / hprev_b [8*256, 128]
                for k in range(_T_CHUNK):
                    for r0 in range(0, half_bt, 64):
                        sa = slice(r0, r0 + 64)
                        sb = slice(half_bt + r0, half_bt + r0 + 64)
                        dst_c = slice(k * half_bt + r0, k * half_bt + r0 + 64)
                        if k == 0:
                            hprev_a[dst_c, :] = jnp.where(
                                t_base > 0, h_tile_buf[prev_idx, sa, :], z64_m
                            )
                            hprev_b[dst_c, :] = jnp.where(
                                t_base > 0, h_tile_buf[prev_idx, sb, :], z64_m
                            )
                        else:
                            hprev_a[dst_c, :] = h_tile_buf[t_base + k - 1, sa, :]
                            hprev_b[dst_c, :] = h_tile_buf[t_base + k - 1, sb, :]

                def _dual256_bwd_step(
                    k: Any,
                    sk: Any,
                    db_regs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
                ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                    t_abs = t_base + k
                    db_regs = _gru_fused_bwd_vpu_cohort(
                        xg_a_buf,
                        u_a_buf,
                        dh_buf,
                        hprev_a,
                        dprex_a,
                        dpreh_a,
                        dh_z_a,
                        dh_u_a,
                        db_regs,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        sk=sk,
                        t_abs=t_abs,
                        c_off=0,
                        half_bt=half_bt,
                        mat_dtype=mat_dtype,
                    )
                    dh_u_a[...] = lax.dot_general(
                        dpreh_a[pl.ds(k * half_bt, half_bt), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    db_regs = _gru_fused_bwd_vpu_cohort(
                        xg_b_buf,
                        u_b_buf,
                        dh_buf,
                        hprev_b,
                        dprex_b,
                        dpreh_b,
                        dh_z_b,
                        dh_u_b,
                        db_regs,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        sk=sk,
                        t_abs=t_abs,
                        c_off=half_bt,
                        half_bt=half_bt,
                        mat_dtype=mat_dtype,
                    )
                    dh_u_b[...] = lax.dot_general(
                        dpreh_b[pl.ds(k * half_bt, half_bt), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    return db_regs

                # 3A: Dual-256 Ping-Pong GRU Backward (full 8-step unrolled vs exact partial tail)
                @pl.when(t_base + _T_CHUNK <= max_len)
                def _bwd_full8():
                    def _sub4_bwd_body(sub_i, db_regs):
                        sub_off = 4 - sub_i * 4
                        xg_a_buf[...] = lax.dot_general(
                            c2_a[pl.ds(sub_off * half_bt, 4 * half_bt), :],
                            wx,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        u_a_buf[...] = lax.dot_general(
                            hprev_a[pl.ds(sub_off * half_bt, 4 * half_bt), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        xg_b_buf[...] = lax.dot_general(
                            c2_b[pl.ds(sub_off * half_bt, 4 * half_bt), :],
                            wx,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        u_b_buf[...] = lax.dot_general(
                            hprev_b[pl.ds(sub_off * half_bt, 4 * half_bt), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        for rev_s in range(4):
                            sk = 3 - rev_s
                            db_regs = _dual256_bwd_step(sub_off + sk, sk, db_regs)
                        return db_regs

                    dbr_c, dbz_c, dbn_c, dbhn_c = lax.fori_loop(
                        0, 2, _sub4_bwd_body, (z8, z8, z8, z8)
                    )
                    db4_acc[0, :, :] = db4_acc[0, :, :] + dbr_c
                    db4_acc[1, :, :] = db4_acc[1, :, :] + dbz_c
                    db4_acc[2, :, :] = db4_acc[2, :, :] + dbn_c
                    db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn_c

                @pl.when(t_base + _T_CHUNK > max_len)
                def _bwd_tail():
                    rem_steps = max_len - t_base

                    def _zero_tail_dpre(k, _):
                        for r0 in range(0, half_bt, 32):
                            s_k = pl.ds(k * half_bt + r0, 32)
                            dprex_a[s_k, 0:128] = z32_m
                            dprex_a[s_k, 128:256] = z32_m
                            dprex_a[s_k, 256:384] = z32_m
                            dprex_b[s_k, 0:128] = z32_m
                            dprex_b[s_k, 128:256] = z32_m
                            dprex_b[s_k, 256:384] = z32_m
                            dpreh_a[s_k, 0:128] = z32_m
                            dpreh_a[s_k, 128:256] = z32_m
                            dpreh_a[s_k, 256:384] = z32_m
                            dpreh_b[s_k, 0:128] = z32_m
                            dpreh_b[s_k, 128:256] = z32_m
                            dpreh_b[s_k, 256:384] = z32_m

                    lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_dpre, None)

                    n_hi = jnp.maximum(rem_steps - jnp.int32(4), jnp.int32(0))
                    n_lo = jnp.minimum(rem_steps, jnp.int32(4))

                    @pl.when(n_hi > 0)
                    def _hoist_hi():
                        xg_a_buf[...] = lax.dot_general(
                            c2_a[pl.ds(4 * half_bt, 4 * half_bt), :],
                            wx,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        u_a_buf[...] = lax.dot_general(
                            hprev_a[pl.ds(4 * half_bt, 4 * half_bt), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        xg_b_buf[...] = lax.dot_general(
                            c2_b[pl.ds(4 * half_bt, 4 * half_bt), :],
                            wx,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        u_b_buf[...] = lax.dot_general(
                            hprev_b[pl.ds(4 * half_bt, 4 * half_bt), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )

                    def _hi_step(rev_s, db_regs):
                        sk = n_hi - jnp.int32(1) - rev_s
                        return _dual256_bwd_step(jnp.int32(4) + sk, sk, db_regs)

                    db_regs = lax.fori_loop(0, n_hi, _hi_step, (z8, z8, z8, z8))

                    xg_a_buf[...] = lax.dot_general(
                        c2_a[pl.ds(0, 4 * half_bt), :], wx, (((1,), (0,)), ((), ())), **dot_kw
                    )
                    u_a_buf[...] = lax.dot_general(
                        hprev_a[pl.ds(0, 4 * half_bt), :], wh, (((1,), (0,)), ((), ())), **dot_kw
                    )
                    xg_b_buf[...] = lax.dot_general(
                        c2_b[pl.ds(0, 4 * half_bt), :], wx, (((1,), (0,)), ((), ())), **dot_kw
                    )
                    u_b_buf[...] = lax.dot_general(
                        hprev_b[pl.ds(0, 4 * half_bt), :], wh, (((1,), (0,)), ((), ())), **dot_kw
                    )

                    def _lo_step(rev_s, db_regs):
                        sk = n_lo - jnp.int32(1) - rev_s
                        return _dual256_bwd_step(sk, sk, db_regs)

                    dbr_c, dbz_c, dbn_c, dbhn_c = lax.fori_loop(0, n_lo, _lo_step, db_regs)
                    db4_acc[0, :, :] = db4_acc[0, :, :] + dbr_c
                    db4_acc[1, :, :] = db4_acc[1, :, :] + dbz_c
                    db4_acc[2, :, :] = db4_acc[2, :, :] + dbn_c
                    db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn_c

                # 3B: Dual-MXU Chunk-level GEMMs for dwh_a||dwh_b and dwx_a||dwx_b
                dwh_a = lax.dot_general(
                    hprev_a[...], dpreh_a[...], (((0,), (0,)), ((), ())), **dot_kw
                )
                dwh_b = lax.dot_general(
                    hprev_b[...], dpreh_b[...], (((0,), (0,)), ((), ())), **dot_kw
                )
                dwh_acc[...] = dwh_acc[...] + (dwh_a + dwh_b)
                dwx_a = lax.dot_general(c2_a[...], dprex_a[...], (((0,), (0,)), ((), ())), **dot_kw)
                dwx_b = lax.dot_general(c2_b[...], dprex_b[...], (((0,), (0,)), ((), ())), **dot_kw)
                dwx_acc[...] = dwx_acc[...] + (dwx_a + dwx_b)

                # 3C + 3D: Cohort-by-cohort dc2 -> DWConv2/1 Bwd -> dx0 (reusing c2_a/b) -> demb
                for c_off, win_off, dprex_c, dx0_c in (
                    (0, 0, dprex_a, c2_a),
                    (half_bt, _T_CHUNK * half_bt, dprex_b, c2_b),
                ):
                    for h4 in (0, 4):
                        dc2_buf[pl.ds(h4 * half_bt, 4 * half_bt), :] = lax.dot_general(
                            dprex_c[pl.ds(h4 * half_bt, 4 * half_bt), :],
                            wx_t,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )

                    def _conv_bwd_stripe(si, _, _c_off=c_off, _win_off=win_off, _dx0_c=dx0_c):
                        r0 = si * 32
                        b_s = pl.ds(_c_off + r0, 32)
                        lens_s = lens_ref[b_s, :]

                        for j in range(4):
                            stripe_a[8 + j, :, :] = hist_a[j, b_s, :]
                            stripe_b[8 + j, :, :] = hist_b[j, b_s, :]

                        db2_s = z8
                        for k in range(_T_CHUNK):
                            t_abs = t_base + k
                            p2_k = p2_chunk[k, b_s, :].astype(jnp.float32)
                            sig2 = jax.nn.sigmoid(p2_k)
                            dsilu2 = sig2 * (1.0 + p2_k * (1.0 - sig2))
                            dp2_k = jnp.where(
                                t_abs < lens_s,
                                dc2_buf[pl.ds(k * half_bt + r0, 32), :] * dsilu2,
                                0.0,
                            )
                            stripe_a[k, :, :] = dp2_k
                            db2_s = db2_s + _sum_v(dp2_k)
                        ddw2b_acc[...] = ddw2b_acc[...] + db2_s

                        dw2_s = [z8, z8, z8, z8, z8]
                        db1_s = z8
                        for k in range(_T_CHUNK):
                            p1_k = p1_chunk[k, b_s, :].astype(jnp.float32)
                            sig1 = jax.nn.sigmoid(p1_k)
                            c1_k = p1_k * sig1
                            dsilu1 = sig1 * (1.0 + p1_k * (1.0 - sig1))
                            d_tap0 = stripe_a[k, :, :]
                            dw2_s[4] = dw2_s[4] + _sum_v(c1_k * d_tap0)
                            dc1_k = d_tap0 * w2[4]
                            for off in range(1, 5):
                                tap = 4 - off
                                d_tap = stripe_a[k + off, :, :]
                                dw2_s[tap] = dw2_s[tap] + _sum_v(c1_k * d_tap)
                                dc1_k = dc1_k + d_tap * w2[tap]
                            dp1_k = dc1_k * dsilu1
                            stripe_b[k, :, :] = dp1_k
                            db1_s = db1_s + _sum_v(dp1_k)
                        ddw1b_acc[...] = ddw1b_acc[...] + db1_s
                        for j in range(5):
                            ddw2w_acc[j, :, :] = ddw2w_acc[j, :, :] + dw2_s[j]

                        for j in range(4):
                            hist_a[j, b_s, :] = stripe_a[j, :, :]
                            hist_b[j, b_s, :] = stripe_b[j, :, :]

                        dw1_s = [z8, z8, z8, z8, z8]
                        for k in range(_T_CHUNK):
                            x0_k = x0_win[cur_slot, pl.ds(_win_off + k * half_bt + r0, 32), :]
                            d_tap0 = stripe_b[k, :, :]
                            dw1_s[4] = dw1_s[4] + _sum_v(x0_k * d_tap0)
                            dx0_k = d_tap0 * w1[4]
                            for off in range(1, 5):
                                tap = 4 - off
                                d_tap = stripe_b[k + off, :, :]
                                dw1_s[tap] = dw1_s[tap] + _sum_v(x0_k * d_tap)
                                dx0_k = dx0_k + d_tap * w1[tap]
                            _dx0_c[pl.ds(k * half_bt + r0, 32), :] = dx0_k.astype(mat_dtype)
                        for j in range(5):
                            ddw1w_acc[j, :, :] = ddw1w_acc[j, :, :] + dw1_s[j]

                    lax.fori_loop(0, half_bt // 32, _conv_bwd_stripe, None)

                    demb_acc[...] = demb_acc[...] + lax.dot_general(
                        oh128_win[cur_slot, pl.ds(win_off, _T_CHUNK * half_bt), :],
                        dx0_c[...],
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )

            lax.fori_loop(0, n_act_chunks, _chunk_bwd_body, None)

        @pl.when(bi == n_b - 1)
        def _flush():
            dbx_acc[:, 0:128] = db4_acc[0, :, :]
            dbx_acc[:, 128:256] = db4_acc[1, :, :]
            dbx_acc[:, 256:384] = db4_acc[2, :, :]
            dbh_acc[:, 0:128] = db4_acc[0, :, :]
            dbh_acc[:, 128:256] = db4_acc[1, :, :]
            dbh_acc[:, 256:384] = db4_acc[3, :, :]
            pairs: tuple[tuple[Any, Any], ...] = (
                (demb_acc, demb_out),
                (ddw1w_acc, ddw1w_out),
                (ddw1b_acc, ddw1b_out),
                (ddw2w_acc, ddw2w_out),
                (ddw2b_acc, ddw2b_out),
                (dwx_acc, dwx_out),
                (dwh_acc, dwh_out),
                (dbx_acc, dbx_out),
                (dbh_acc, dbh_out),
                (dwout_acc, dwout_out),
            )
            if retro_residual:
                pairs = (
                    *pairs,
                    (dalpha_acc, dalpha_out),
                    (dw_censor_acc, dw_censor_out),
                )
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx_c])
                for idx_c, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    in_specs = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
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
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    call_args: list[Any] = [
        ev_bt_128,
        lens_128,
        h_all_tb,
        d_out_pad,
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
        tile_max_len,
    ]
    if use_perm_hbm:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
        call_args.append(perm)
    out_shape_list: list[Any] = [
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
    ]
    if retro_residual:
        in_specs.append(pl.BlockSpec((8, 128), lambda bi: (0, 0)))
        call_args.append(retro_alpha_8)
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((8, 128), jnp.float32),
                jax.ShapeDtypeStruct((8, W), jnp.float32),
            ]
        )
    out_shape = tuple(out_shape_list)
    out_specs = tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(len(out_shape_list)))
    scratch_list: list[Any] = [
        # Global param gradient accumulators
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
        pltpu.VMEM((4, 8, 128), jnp.float32),  # db4_acc
        # Per-tile VMEM working buffers (~49.7 MiB total at W=256, T=72)
        pltpu.VMEM((128, bt), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # h_tile_buf (1x VMEM)
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # dh_buf
        pltpu.VMEM((2, _T_CHUNK * bt, 128), mat_dtype),  # oh128_win (2-slot sliding window)
        pltpu.VMEM((2, _T_CHUNK * bt, 128), jnp.float32),  # x0_win (2-slot f32 sliding window)
        pltpu.VMEM((_T_CHUNK, bt, 128), mat_dtype),  # p1_chunk
        pltpu.VMEM((_T_CHUNK, bt, 128), mat_dtype),  # p2_chunk
        pltpu.VMEM((4, bt, 128), jnp.float32),  # hist_a
        pltpu.VMEM((4, bt, 128), jnp.float32),  # hist_b
        pltpu.VMEM((half_bt, 128), jnp.float32),  # dh_z_a
        pltpu.VMEM((half_bt, 128), jnp.float32),  # dh_z_b
        pltpu.VMEM((half_bt, 128), jnp.float32),  # dh_u_a
        pltpu.VMEM((half_bt, 128), jnp.float32),  # dh_u_b
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # hprev_a
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # hprev_b
        pltpu.VMEM((_T_CHUNK * half_bt, 384), mat_dtype),  # dpreh_a
        pltpu.VMEM((_T_CHUNK * half_bt, 384), mat_dtype),  # dpreh_b
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_a (reused for dx0_a)
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_b (reused for dx0_b)
        pltpu.VMEM((_T_CHUNK * half_bt, 384), mat_dtype),  # dprex_a
        pltpu.VMEM((_T_CHUNK * half_bt, 384), mat_dtype),  # dprex_b
        pltpu.VMEM((4 * half_bt, 384), jnp.float32),  # xg_a_buf
        pltpu.VMEM((4 * half_bt, 384), jnp.float32),  # xg_b_buf
        pltpu.VMEM((4 * half_bt, 384), jnp.float32),  # u_a_buf
        pltpu.VMEM((4 * half_bt, 384), jnp.float32),  # u_b_buf
        pltpu.VMEM((_T_CHUNK * half_bt, 128), jnp.float32),  # dc2_buf
        pltpu.VMEM((_T_CHUNK + 4, 32, 128), jnp.float32),  # stripe_a
        pltpu.VMEM((_T_CHUNK + 4, 32, 128), jnp.float32),  # stripe_b
        pltpu.VMEM((384, 128), mat_dtype),  # wh_t_buf
        pltpu.VMEM((384, 128), mat_dtype),  # wx_t_buf
        pltpu.VMEM((24, t_eff, 128), mat_dtype),  # h_stage
        pltpu.VMEM((24, t_eff, 128), mat_dtype),  # dh_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((2, 256, 128), mat_dtype),  # dtok_buf
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # eg24_buf
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # deg24_buf
        pltpu.VMEM((2, 24, _SEQ_PAD, W), mat_dtype),  # dout_stage (2-slot HBM prefetch)
        pltpu.SemaphoreType.DMA((12 if retro_residual else 10,)),  # dma_sems
    ]
    if retro_residual:
        scratch_list.extend(
            [
                pltpu.VMEM((8, 128), jnp.float32),
                pltpu.VMEM((8, W), jnp.float32),
                pltpu.VMEM((2, ab_rows, 128), mat_dtype),
            ]
        )
    interpret_arg = _resolve_interpret_arg(interpret)
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_event_gru_bwd",
        out_shape=out_shape,
        grid=(n_b,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)


def _fused_event_gru_bwd_pallas(
    ev_bt_128: jax.Array,  # [B_pad, 128] u32
    lens_128: jax.Array,  # [B_pad, 128] i32
    h_all_tb: jax.Array,  # [T, B_pad, 128] mat_dtype
    d_out_pad: jax.Array,  # [B_pad, 40, W] mat_dtype (token 39 and b >= B zeroed)
    emb_128: jax.Array,  # [128, 128] mat_dtype
    dw1_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw1_b_8: jax.Array,  # [8, 128] f32
    dw2_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw2_b_8: jax.Array,  # [8, 128] f32
    wx_m: jax.Array,  # [128, 384] mat_dtype
    wh_m: jax.Array,  # [128, 384] mat_dtype
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    wout_m: jax.Array,  # [W, 256] mat_dtype
    *,
    bt: int,
    t_total: int | None = None,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,  # [8, 128] f32 (iff retro_residual)
    perm: jax.Array | None = None,
):
    if bt == 512:
        return _fused_event_gru_bwd_dual256_pallas(
            ev_bt_128,
            lens_128,
            h_all_tb,
            d_out_pad,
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
            t_total=t_total,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            retro_residual=retro_residual,
            retro_alpha_8=retro_alpha_8,
            perm=perm,
        )
    t_eff = int(h_all_tb.shape[0]) if t_total is None else int(t_total)
    assert t_eff in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_eff}"
    if retro_residual:
        assert retro_alpha_8 is not None
    ab_rows = _scatter_ab_rows(t_eff)
    t_chunks = _t_chunks_24(t_eff)
    B_pad = ev_bt_128.shape[0]
    W = wout_m.shape[0]
    n_b = B_pad // bt
    ev_tb_w = max(bt, 128)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_eff)

    def _bwd_kernel(*refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            h_all_ref,
            dout_ref,
            emb_ref,
            dw1w_ref,
            dw1b_ref,
            dw2w_ref,
            dw2b_ref,
            wx_ref,
            wh_ref,
            bx_ref,
            bh_ref,
            wout_ref,
            tile_max_len_ref,
        ) = refs[idx : idx + 15]
        idx += 15
        retro_alpha_ref: Any = None
        if retro_residual:
            retro_alpha_ref = refs[idx]
            idx += 1
        (
            demb_out,
            ddw1w_out,
            ddw1b_out,
            ddw2w_out,
            ddw2b_out,
            dwx_out,
            dwh_out,
            dbx_out,
            dbh_out,
            dwout_out,
        ) = refs[idx : idx + 10]
        idx += 10
        dalpha_out: Any = None
        dw_censor_out: Any = None
        if retro_residual:
            dalpha_out, dw_censor_out = refs[idx], refs[idx + 1]
            idx += 2
        (
            demb_acc,
            ddw1w_acc,
            ddw1b_acc,
            ddw2w_acc,
            ddw2b_acc,
            dwx_acc,
            dwh_acc,
            dbx_acc,
            dbh_acc,
            dwout_acc,
            db4_acc,
            ev_tb_buf,
            dh_buf,
            p1_buf,
            p2_buf,
            x0_buf,
            oh128_buf,
            hist_a,
            hist_b,
            dh_z_buf,
            dh_u_buf,
            hprev_buf,
            dpreh_buf,
            c2_buf,
            dprex_buf,
            dx0_buf,
            xg_buf,
            u_buf,
            dc2_buf,
            stripe_a,
            stripe_b,
            wh_t_buf,
            wx_t_buf,
            h_stage,
            dh_stage,
            ab_buf,
            hp_buf,
            dtok_buf,
            eg24_buf,
            deg24_buf,
            dma_sems,
        ) = refs[idx : idx + 41]
        idx += 41
        dalpha_acc: Any = None
        dw_censor_acc: Any = None
        ab_retro_buf: Any = None
        if retro_residual:
            dalpha_acc, dw_censor_acc, ab_retro_buf = refs[idx], refs[idx + 1], refs[idx + 2]
            idx += 3
        assert idx == len(refs)

        bi = pl.program_id(0)
        max_len = tile_max_len_ref[bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)

        @pl.when(bi == 0)
        def _init_global():
            demb_acc[...] = jnp.zeros((128, 128), dtype=jnp.float32)
            ddw1w_acc[...] = jnp.zeros((5, 8, 128), dtype=jnp.float32)
            ddw1b_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
            ddw2w_acc[...] = jnp.zeros((5, 8, 128), dtype=jnp.float32)
            ddw2b_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
            dwx_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dwh_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dwout_acc[...] = jnp.zeros((W, 256), dtype=jnp.float32)
            for slot in range(4):
                db4_acc[slot, :, :] = jnp.zeros((8, 128), dtype=jnp.float32)
            if retro_residual:
                dalpha_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
                dw_censor_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            wh_t_buf[...] = jnp.swapaxes(wh_ref[...], 0, 1)
            wx_t_buf[...] = jnp.swapaxes(wx_ref[...], 0, 1)

        if bt < 128:
            ev_pad = jnp.concatenate(
                [ev_ref[0:bt, :], jnp.zeros((128 - bt, 128), dtype=jnp.uint32)],
                axis=0,
            )
            ev_tb_buf[:, 0:128] = jnp.swapaxes(ev_pad, 0, 1)
        else:
            for c0 in range(0, bt, 128):
                ev_tb_buf[:, c0 : c0 + 128] = jnp.swapaxes(ev_ref[c0 : c0 + 128, :], 0, 1)

        emb_128_v = emb_ref[...]
        w1 = [dw1w_ref[j, :, :][0:1, :] for j in range(5)]
        b1 = dw1b_ref[...][0:1, :]
        w2 = [dw2w_ref[j, :, :][0:1, :] for j in range(5)]
        b2 = dw2b_ref[...][0:1, :]
        wx = wx_ref[...]
        wh = wh_ref[...]
        wh_t = wh_t_buf[...]
        wx_t = wx_t_buf[...]
        bx_r1 = bx_ref[:, 0:128][0:1, :]
        bx_z1 = bx_ref[:, 128:256][0:1, :]
        bx_n1 = bx_ref[:, 256:384][0:1, :]
        bh_r1 = bh_ref[:, 0:128][0:1, :]
        bh_z1 = bh_ref[:, 128:256][0:1, :]
        bh_n1 = bh_ref[:, 256:384][0:1, :]
        b_r1 = bx_r1 + bh_r1
        b_z1 = bx_z1 + bh_z1
        wout = wout_ref[...]
        oh_shift, oh_mask, oh_target = _build_oh128_unpack_tables()

        # Phase 1: Batched 24-Game w_out_proj + 1-XLU Paired 3-Game Dual-MXU Scatter Bwd
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
        z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
        z_t_h = jnp.zeros((t_eff if t_eff <= _T_TOTAL else 48, 128), dtype=mat_dtype)
        z8_d = jnp.zeros((128 - 3 * _SEQ_PAD, 128), dtype=mat_dtype)
        z48_d = jnp.zeros((128 - 2 * _SEQ_PAD, 128), dtype=mat_dtype)
        for slot in (0, 1):
            for r0 in range(3 * t_eff, ab_rows, 48):
                step = min(48, ab_rows - r0)
                ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
                if retro_residual:
                    ab_retro_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
            dtok_buf[slot, 3 * _SEQ_PAD : 128, :] = z8_d
            dtok_buf[slot, 128 + 3 * _SEQ_PAD : 256, :] = z8_d

        n_24 = bt // 24

        if retro_residual:
            retro_alpha_1 = retro_alpha_ref[...][0:1, :]
            row0_m = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(jnp.float32)
            z8_f32 = jnp.zeros((8, 128), dtype=jnp.float32)

            def _accum_dw_censor_triplet(
                b_tr: Any, c_rate_3g: jax.Array, n_g: int, n_r: int, z_pad_d: jax.Array
            ) -> None:
                c_r0_m = (c_rate_3g * row0_m).astype(mat_dtype)
                for w0 in range(0, W, 128):
                    d_w = jnp.concatenate(
                        [dout_ref[pl.ds(b_tr, n_g), :, w0 : w0 + 128].reshape(n_r, 128), z_pad_d],
                        axis=0,
                    )
                    dw_censor_acc[:, w0 : w0 + 128] = dw_censor_acc[
                        :, w0 : w0 + 128
                    ] + lax.dot_general(c_r0_m, d_w, (((1,), (0,)), ((), ())), **dot_kw)

            def _finish_bwd_slot_res(
                s_i: int,
                d_off: int,
                n_r: int,
                g0: int,
                g1: int,
                g2: int | None,
                pad_dtok_tail: bool,
            ) -> None:
                tb_s = lax.dot_general(
                    ab_buf[s_i, :, :], hp_buf[s_i, :, :], (((0,), (0,)), ((), ())), **dot_kw
                )
                dc2_buf[0:n_r, :] = tb_s[0:n_r, :]
                eg24_buf[d_off : d_off + n_r, 128:256] = tb_s[128 : 128 + n_r, :].astype(mat_dtype)

                r_s = lax.dot_general(
                    ab_retro_buf[s_i, :, :], hp_buf[s_i, :, :], (((0,), (0,)), ((), ())), **dot_kw
                )
                dc2_buf[128 : 128 + n_r, :] = r_s[0:n_r, :]
                da_s = z8_f32
                for r0 in range(0, n_r, _SEQ_PAD):
                    r_g = dc2_buf[128 + r0 : 128 + r0 + _SEQ_PAD, :]
                    eg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128] = (
                        dc2_buf[r0 : r0 + _SEQ_PAD, :] + r_g * retro_alpha_1
                    ).astype(mat_dtype)
                    de0_g = deg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128].astype(jnp.float32)
                    prod_g = de0_g * r_g
                    da_s = da_s + _sum_v(prod_g[0:32, :]) + prod_g[32:40, :]
                dalpha_acc[...] = dalpha_acc[...] + da_s

                dtok_buf[s_i, 0:n_r, :] = deg24_buf[d_off : d_off + n_r, 0:128]
                dtok_buf[s_i, 128 : 128 + n_r, :] = deg24_buf[d_off : d_off + n_r, 128:256]
                if pad_dtok_tail:
                    dtok_buf[s_i, n_r:128, :] = z48_d
                    dtok_buf[s_i, 128 + n_r : 256, :] = z48_d
                dh_base = lax.dot_general(
                    ab_buf[s_i, :, :], dtok_buf[s_i, :, :], (((1,), (0,)), ((), ())), **dot_kw
                )
                xg_buf[0:t_eff, 0:128] = dh_base[0:t_eff, :]
                xg_buf[0:t_eff, 128:256] = dh_base[t_eff : 2 * t_eff, :]
                if g2 is not None:
                    xg_buf[0:t_eff, 256:384] = dh_base[2 * t_eff : 3 * t_eff, :]

                for r0 in range(0, n_r, _SEQ_PAD):
                    dtok_buf[s_i, r0 : r0 + _SEQ_PAD, :] = (
                        deg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128].astype(jnp.float32)
                        * retro_alpha_1
                    ).astype(mat_dtype)
                dh_retro = lax.dot_general(
                    ab_retro_buf[s_i, :, :],
                    dtok_buf[s_i, 0:128, :],
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                u_buf[0:t_eff, 0:128] = dh_retro[0:t_eff, :]
                u_buf[0:t_eff, 128:256] = dh_retro[t_eff : 2 * t_eff, :]
                if g2 is not None:
                    u_buf[0:t_eff, 256:384] = dh_retro[2 * t_eff : 3 * t_eff, :]

                for t0, t1 in t_chunks:
                    dh_stage[g0, t0:t1, :] = (xg_buf[t0:t1, 0:128] + u_buf[t0:t1, 0:128]).astype(
                        mat_dtype
                    )
                    dh_stage[g1, t0:t1, :] = (
                        xg_buf[t0:t1, 128:256] + u_buf[t0:t1, 128:256]
                    ).astype(mat_dtype)
                    if g2 is not None:
                        dh_stage[g2, t0:t1, :] = (
                            xg_buf[t0:t1, 256:384] + u_buf[t0:t1, 256:384]
                        ).astype(mat_dtype)

            def _run_dual_3g_bwd_pair_res(
                b_pair: Any,
                p_n: jax.Array,
                dst_tok: int,
                a0: int,
                a1: int,
                a2: int,
                b0_i: int,
                b1_i: int,
                b2_i: int,
            ) -> None:
                n_r = 3 * _SEQ_PAD
                c_rate0 = _build_a_both_3g_T_into(
                    p_n,
                    a0,
                    a1,
                    a2,
                    sc_shift,
                    sc_mask,
                    sc_target,
                    gm0_f,
                    gm1_f,
                    gm2_f,
                    z40_u32,
                    z8_u32,
                    h_stage,
                    z_t_h,
                    ab_buf,
                    hp_buf,
                    0,
                    t_total=t_eff,
                    mat_dtype=mat_dtype,
                    retro_residual=True,
                    ab_retro_buf=ab_retro_buf,
                )
                assert c_rate0 is not None
                _accum_dw_censor_triplet(b_pair, c_rate0, 3, n_r, z8_d)
                c_rate1 = _build_a_both_3g_T_into(
                    p_n,
                    b0_i,
                    b1_i,
                    b2_i,
                    sc_shift,
                    sc_mask,
                    sc_target,
                    gm0_f,
                    gm1_f,
                    gm2_f,
                    z40_u32,
                    z8_u32,
                    h_stage,
                    z_t_h,
                    ab_buf,
                    hp_buf,
                    1,
                    t_total=t_eff,
                    mat_dtype=mat_dtype,
                    retro_residual=True,
                    ab_retro_buf=ab_retro_buf,
                )
                assert c_rate1 is not None
                _accum_dw_censor_triplet(b_pair + 3, c_rate1, 3, n_r, z8_d)
                _finish_bwd_slot_res(0, dst_tok, n_r, a0, a1, a2, False)
                _finish_bwd_slot_res(1, dst_tok + n_r, n_r, b0_i, b1_i, b2_i, False)

            def _scatter_bwd_24_res_body(g24, _):
                b0 = g24 * 24
                deg24_buf[...] = lax.dot_general(
                    dout_ref[pl.ds(b0, 24), :, :].reshape(24 * _SEQ_PAD, W),
                    wout,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                ).astype(mat_dtype)
                for c8 in range(3):
                    for t0, t1 in t_chunks:
                        h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                            h_all_ref[t0:t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                        )
                p24 = _pack_scatter_meta_n(
                    ev_ref[pl.ds(b0, 24), :],
                    lens_ref[pl.ds(b0, 24), :],
                    t_total=t_eff,
                    retro_residual=True,
                )
                _run_dual_3g_bwd_pair_res(b0, p24, 0, 0, 1, 2, 3, 4, 5)
                _run_dual_3g_bwd_pair_res(b0 + 6, p24, 240, 6, 7, 8, 9, 10, 11)
                _run_dual_3g_bwd_pair_res(b0 + 12, p24, 480, 12, 13, 14, 15, 16, 17)
                _run_dual_3g_bwd_pair_res(b0 + 18, p24, 720, 18, 19, 20, 21, 22, 23)
                dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                    dout_ref[pl.ds(b0, 24), :, :].reshape(24 * _SEQ_PAD, W),
                    eg24_buf[...],
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                for c8 in range(3):
                    for t0, t1 in t_chunks:
                        dh_buf[t0:t1, pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                            dh_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :], 0, 1
                        )

            @pl.when(n_act_chunks > 0)
            def _run_phase1_res_bwd():
                lax.fori_loop(0, n_24, _scatter_bwd_24_res_body, None)

                b_tail = n_24 * 24
                rem = bt - b_tail
                deg24_buf[0 : rem * _SEQ_PAD, :] = lax.dot_general(
                    dout_ref[b_tail:bt, :, :].reshape(rem * _SEQ_PAD, W),
                    wout,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                ).astype(mat_dtype)
                for c8 in range(rem // 8):
                    for t0, t1 in t_chunks:
                        h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                            h_all_ref[t0:t1, pl.ds(b_tail + c8 * 8, 8), :], 0, 1
                        )
                p_tail = _pack_scatter_meta_n(
                    ev_ref[b_tail:bt, :],
                    lens_ref[b_tail:bt, :],
                    t_total=t_eff,
                    retro_residual=True,
                )
                n_r2 = 2 * _SEQ_PAD  # 80
                if rem == 16:
                    _run_dual_3g_bwd_pair_res(b_tail, p_tail, 0, 0, 1, 2, 3, 4, 5)
                    _run_dual_3g_bwd_pair_res(b_tail + 6, p_tail, 240, 6, 7, 8, 9, 10, 11)
                    c_r12 = _build_a_both_3g_T_into(
                        p_tail,
                        12,
                        13,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_residual=True,
                        ab_retro_buf=ab_retro_buf,
                    )
                    assert c_r12 is not None
                    _accum_dw_censor_triplet(b_tail + 12, c_r12, 2, n_r2, z48_d)
                    c_r14 = _build_a_both_3g_T_into(
                        p_tail,
                        14,
                        15,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        1,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_residual=True,
                        ab_retro_buf=ab_retro_buf,
                    )
                    assert c_r14 is not None
                    _accum_dw_censor_triplet(b_tail + 14, c_r14, 2, n_r2, z48_d)
                    _finish_bwd_slot_res(0, 480, n_r2, 12, 13, None, True)
                    _finish_bwd_slot_res(1, 560, n_r2, 14, 15, None, True)
                    dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                        dout_ref[b_tail:bt, :, :].reshape(16 * _SEQ_PAD, W),
                        eg24_buf[0 : 16 * _SEQ_PAD, :],
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                elif rem == 8:
                    _run_dual_3g_bwd_pair_res(b_tail, p_tail, 0, 0, 1, 2, 3, 4, 5)
                    c_r6 = _build_a_both_3g_T_into(
                        p_tail,
                        6,
                        7,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_residual=True,
                        ab_retro_buf=ab_retro_buf,
                    )
                    assert c_r6 is not None
                    _accum_dw_censor_triplet(b_tail + 6, c_r6, 2, n_r2, z48_d)
                    _finish_bwd_slot_res(0, 240, n_r2, 6, 7, None, True)
                    dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                        dout_ref[b_tail:bt, :, :].reshape(8 * _SEQ_PAD, W),
                        eg24_buf[0 : 8 * _SEQ_PAD, :],
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                else:
                    raise ValueError(
                        f"Unsupported Event-GRU bt={bt} (expected bt in {{32, 64, 128, 256}})"
                    )

                for c8 in range(rem // 8):
                    for t0, t1 in t_chunks:
                        dh_buf[t0:t1, pl.ds(b_tail + c8 * 8, 8), :] = jnp.swapaxes(
                            dh_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :], 0, 1
                        )
        else:

            def _run_dual_3g_bwd_pair_eg(
                p_n: jax.Array,
                dst_tok: int,
                a0: int,
                a1: int,
                a2: int,
                b0_i: int,
                b1_i: int,
                b2_i: int,
            ) -> None:
                _build_a_both_3g_T_into(
                    p_n,
                    a0,
                    a1,
                    a2,
                    sc_shift,
                    sc_mask,
                    sc_target,
                    gm0_f,
                    gm1_f,
                    gm2_f,
                    z40_u32,
                    z8_u32,
                    h_stage,
                    z_t_h,
                    ab_buf,
                    hp_buf,
                    0,
                    t_total=t_eff,
                    mat_dtype=mat_dtype,
                    retro_event_pool=retro_event_pool,
                )
                _build_a_both_3g_T_into(
                    p_n,
                    b0_i,
                    b1_i,
                    b2_i,
                    sc_shift,
                    sc_mask,
                    sc_target,
                    gm0_f,
                    gm1_f,
                    gm2_f,
                    z40_u32,
                    z8_u32,
                    h_stage,
                    z_t_h,
                    ab_buf,
                    hp_buf,
                    1,
                    t_total=t_eff,
                    mat_dtype=mat_dtype,
                    retro_event_pool=retro_event_pool,
                )
                tb0 = lax.dot_general(
                    ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                tb1 = lax.dot_general(
                    ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                n_r = 3 * _SEQ_PAD  # 120
                eg24_buf[dst_tok : dst_tok + n_r, 0:128] = tb0[0:n_r, :]
                eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :]
                eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = tb1[0:n_r, :]
                eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :]

                dtok_buf[0, 0:n_r, :] = deg24_buf[dst_tok : dst_tok + n_r, 0:128]
                dtok_buf[0, 128 : 128 + n_r, :] = deg24_buf[dst_tok : dst_tok + n_r, 128:256]
                dtok_buf[1, 0:n_r, :] = deg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128]
                dtok_buf[1, 128 : 128 + n_r, :] = deg24_buf[
                    dst_tok + n_r : dst_tok + 2 * n_r, 128:256
                ]

                dh0 = lax.dot_general(
                    ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)
                dh1 = lax.dot_general(
                    ab_buf[1, :, :], dtok_buf[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)

                dh_stage[a0, :, :] = dh0[0:t_eff, :]
                dh_stage[a1, :, :] = dh0[t_eff : 2 * t_eff, :]
                dh_stage[a2, :, :] = dh0[2 * t_eff : 3 * t_eff, :]
                dh_stage[b0_i, :, :] = dh1[0:t_eff, :]
                dh_stage[b1_i, :, :] = dh1[t_eff : 2 * t_eff, :]
                dh_stage[b2_i, :, :] = dh1[2 * t_eff : 3 * t_eff, :]

            def _scatter_bwd_24_body(g24, _):
                b0 = g24 * 24
                deg24_buf[...] = lax.dot_general(
                    dout_ref[pl.ds(b0, 24), :, :].reshape(24 * _SEQ_PAD, W),
                    wout,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                ).astype(mat_dtype)
                for c8 in range(3):
                    for t0, t1 in t_chunks:
                        h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                            h_all_ref[t0:t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                        )
                p24 = _pack_scatter_meta_n(
                    ev_ref[pl.ds(b0, 24), :],
                    lens_ref[pl.ds(b0, 24), :],
                    t_total=t_eff,
                    retro_event_pool=retro_event_pool,
                )
                _run_dual_3g_bwd_pair_eg(p24, 0, 0, 1, 2, 3, 4, 5)
                _run_dual_3g_bwd_pair_eg(p24, 240, 6, 7, 8, 9, 10, 11)
                _run_dual_3g_bwd_pair_eg(p24, 480, 12, 13, 14, 15, 16, 17)
                _run_dual_3g_bwd_pair_eg(p24, 720, 18, 19, 20, 21, 22, 23)
                dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                    dout_ref[pl.ds(b0, 24), :, :].reshape(24 * _SEQ_PAD, W),
                    eg24_buf[...],
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                for c8 in range(3):
                    for t0, t1 in t_chunks:
                        dh_buf[t0:t1, pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                            dh_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :], 0, 1
                        )

            @pl.when(n_act_chunks > 0)
            def _run_phase1_bwd():
                lax.fori_loop(0, n_24, _scatter_bwd_24_body, None)

                # Aligned tail (16 games for bt=256/64, 8 games for bt=128/32)
                b_tail = n_24 * 24
                rem = bt - b_tail
                deg24_buf[0 : rem * _SEQ_PAD, :] = lax.dot_general(
                    dout_ref[b_tail:bt, :, :].reshape(rem * _SEQ_PAD, W),
                    wout,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                ).astype(mat_dtype)
                for c8 in range(rem // 8):
                    for t0, t1 in t_chunks:
                        h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                            h_all_ref[t0:t1, pl.ds(b_tail + c8 * 8, 8), :], 0, 1
                        )
                p_tail = _pack_scatter_meta_n(
                    ev_ref[b_tail:bt, :],
                    lens_ref[b_tail:bt, :],
                    t_total=t_eff,
                    retro_event_pool=retro_event_pool,
                )
                n_r2 = 2 * _SEQ_PAD  # 80
                if rem == 16:
                    _run_dual_3g_bwd_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
                    _run_dual_3g_bwd_pair_eg(p_tail, 240, 6, 7, 8, 9, 10, 11)
                    _build_a_both_3g_T_into(
                        p_tail,
                        12,
                        13,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    _build_a_both_3g_T_into(
                        p_tail,
                        14,
                        15,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        1,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    tb1 = lax.dot_general(
                        ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    eg24_buf[480 : 480 + n_r2, 0:128] = tb0[0:n_r2, :]
                    eg24_buf[480 : 480 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
                    eg24_buf[560 : 560 + n_r2, 0:128] = tb1[0:n_r2, :]
                    eg24_buf[560 : 560 + n_r2, 128:256] = tb1[128 : 128 + n_r2, :]
                    dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                        dout_ref[b_tail:bt, :, :].reshape(16 * _SEQ_PAD, W),
                        eg24_buf[0 : 16 * _SEQ_PAD, :],
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    dtok_buf[0, 0:n_r2, :] = deg24_buf[480 : 480 + n_r2, 0:128]
                    dtok_buf[0, n_r2:128, :] = z48_d
                    dtok_buf[0, 128 : 128 + n_r2, :] = deg24_buf[480 : 480 + n_r2, 128:256]
                    dtok_buf[0, 128 + n_r2 : 256, :] = z48_d
                    dtok_buf[1, 0:n_r2, :] = deg24_buf[560 : 560 + n_r2, 0:128]
                    dtok_buf[1, n_r2:128, :] = z48_d
                    dtok_buf[1, 128 : 128 + n_r2, :] = deg24_buf[560 : 560 + n_r2, 128:256]
                    dtok_buf[1, 128 + n_r2 : 256, :] = z48_d
                    dh0 = lax.dot_general(
                        ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    dh1 = lax.dot_general(
                        ab_buf[1, :, :], dtok_buf[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    dh_stage[12, :, :] = dh0[0:t_eff, :]
                    dh_stage[13, :, :] = dh0[t_eff : 2 * t_eff, :]
                    dh_stage[14, :, :] = dh1[0:t_eff, :]
                    dh_stage[15, :, :] = dh1[t_eff : 2 * t_eff, :]
                elif rem == 8:
                    _run_dual_3g_bwd_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
                    _build_a_both_3g_T_into(
                        p_tail,
                        6,
                        7,
                        None,
                        sc_shift,
                        sc_mask,
                        sc_target,
                        gm0_f,
                        gm1_f,
                        gm2_f,
                        z40_u32,
                        z8_u32,
                        h_stage,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_eff,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    eg24_buf[240 : 240 + n_r2, 0:128] = tb0[0:n_r2, :]
                    eg24_buf[240 : 240 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
                    dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                        dout_ref[b_tail:bt, :, :].reshape(8 * _SEQ_PAD, W),
                        eg24_buf[0 : 8 * _SEQ_PAD, :],
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    dtok_buf[0, 0:n_r2, :] = deg24_buf[240 : 240 + n_r2, 0:128]
                    dtok_buf[0, n_r2:128, :] = z48_d
                    dtok_buf[0, 128 : 128 + n_r2, :] = deg24_buf[240 : 240 + n_r2, 128:256]
                    dtok_buf[0, 128 + n_r2 : 256, :] = z48_d
                    dh0 = lax.dot_general(
                        ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    dh_stage[6, :, :] = dh0[0:t_eff, :]
                    dh_stage[7, :, :] = dh0[t_eff : 2 * t_eff, :]
                else:
                    raise ValueError(
                        f"Unsupported Event-GRU bt={bt} (expected bt in {{32, 64, 128, 256}})"
                    )

                for c8 in range(rem // 8):
                    for t0, t1 in t_chunks:
                        dh_buf[t0:t1, pl.ds(b_tail + c8 * 8, 8), :] = jnp.swapaxes(
                            dh_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :], 0, 1
                        )

        # Phase 2: Zero-Spill in-VMEM Conv Remat -> p1_buf, p2_buf, x0_buf, oh128_buf (pure 2D)
        for j in range(4):
            _zero_2d_tiled(hist_a.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(hist_b.at[j], bt, 128, jnp.float32)

        def _remat_chunk_body(ci, _):
            t_base = ci * _T_CHUNK
            row_base = t_base * bt
            _unpack_oh128_chunk_into(
                ev_tb_buf,
                oh128_buf,
                t_base,
                row_base,
                oh_shift,
                oh_mask,
                oh_target,
                bt=bt,
                mat_dtype=mat_dtype,
            )
            # Reuse dc2_buf [8*bt, 128] f32 as transient x0_chunk_buf during Phase 2
            for h4 in (0, 4):
                dc2_buf[pl.ds(h4 * bt, 4 * bt), :] = lax.dot_general(
                    oh128_buf[pl.ds(row_base + h4 * bt, 4 * bt), :],
                    emb_128_v,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )

            # Stripe-outer (32, 128) DWConv1 -> DWConv2 remat (peak <= 21 VREGs, zero 3D reshapes)
            def _remat_conv_stripe(si, _):
                r0 = si * 32
                s = pl.ds(r0, 32)
                x_m4 = hist_a[0, s, :]
                x_m3 = hist_a[1, s, :]
                x_m2 = hist_a[2, s, :]
                x_m1 = hist_a[3, s, :]
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    x_k = dc2_buf[pl.ds(k * bt + r0, 32), :]
                    x0_buf[t_abs, s, :] = x_k.astype(mat_dtype)
                    p1_k = b1 + x_m4 * w1[0]
                    p1_k = p1_k + x_m3 * w1[1]
                    p1_k = p1_k + x_m2 * w1[2]
                    p1_k = p1_k + x_m1 * w1[3]
                    p1_k = p1_k + x_k * w1[4]
                    p1_buf[t_abs, s, :] = p1_k.astype(mat_dtype)
                    stripe_a[k, :, :] = jax.nn.silu(p1_k)
                    x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k
                hist_a[0, s, :] = x_m4
                hist_a[1, s, :] = x_m3
                hist_a[2, s, :] = x_m2
                hist_a[3, s, :] = x_m1

                c1_m4 = hist_b[0, s, :]
                c1_m3 = hist_b[1, s, :]
                c1_m2 = hist_b[2, s, :]
                c1_m1 = hist_b[3, s, :]
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    c1_k = stripe_a[k, :, :]
                    p2_k = b2 + c1_m4 * w2[0]
                    p2_k = p2_k + c1_m3 * w2[1]
                    p2_k = p2_k + c1_m2 * w2[2]
                    p2_k = p2_k + c1_m1 * w2[3]
                    p2_k = p2_k + c1_k * w2[4]
                    p2_buf[t_abs, s, :] = p2_k.astype(mat_dtype)
                    c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k
                hist_b[0, s, :] = c1_m4
                hist_b[1, s, :] = c1_m3
                hist_b[2, s, :] = c1_m2
                hist_b[3, s, :] = c1_m1

            lax.fori_loop(0, bt // 32, _remat_conv_stripe, None)

        lax.fori_loop(0, n_act_chunks, _remat_chunk_body, None)

        # Phase 3: Reverse n_act_chunks Single-Cohort Full-MXU GRU + wx + 2x DWConv1d + Emb Backward
        for j in range(4):
            _zero_2d_tiled(hist_a.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(hist_b.at[j], bt, 128, jnp.float32)
        _zero_2d_tiled(dh_z_buf, bt, 128, jnp.float32)
        _zero_2d_tiled(dh_u_buf, bt, 128, jnp.float32)
        z_step = min(64, bt)
        z_m = jnp.zeros((z_step, 128), dtype=mat_dtype)

        def _chunk_bwd_body(rc, _):
            t_base = (n_act_chunks - 1 - rc) * _T_CHUNK
            prev_idx = jnp.maximum(t_base - 1, 0)

            # Prepare contiguous single-cohort c2_buf & hprev_buf [8*bt, 128]
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                for r0 in range(0, bt, z_step):
                    s = slice(r0, r0 + z_step)
                    dst = slice(k * bt + r0, k * bt + r0 + z_step)
                    p2_s = p2_buf[t_abs, s, :].astype(jnp.float32)
                    c2_buf[dst, :] = jnp.where(
                        t_abs < lens_ref[s, :], jax.nn.silu(p2_s), 0.0
                    ).astype(mat_dtype)
                    if k == 0:
                        hprev_buf[dst, :] = jnp.where(t_base > 0, h_all_ref[prev_idx, s, :], z_m)
                    else:
                        hprev_buf[dst, :] = h_all_ref[t_base + k - 1, s, :]

            # 3A: Two 4-step sub-chunks -> Dual-MXU hoisted (c2@wx || hprev@wh at M=4*bt=1024)
            # + single-cohort full-MXU dh_u + pure register-accumulated db4 + exact partial tail!
            z8 = jnp.zeros((8, 128), dtype=jnp.float32)
            z32_m = jnp.zeros((32, 128), dtype=mat_dtype)

            @pl.when(t_base + _T_CHUNK <= max_len)
            def _bwd_full8():
                def _sub4_bwd_body(sub_i, db_regs):
                    sub_off = 4 - sub_i * 4
                    xg_buf[...] = lax.dot_general(
                        c2_buf[pl.ds(sub_off * bt, 4 * bt), :],
                        wx,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    u_buf[...] = lax.dot_general(
                        hprev_buf[pl.ds(sub_off * bt, 4 * bt), :],
                        wh,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    for rev_s in range(4):
                        sk = 3 - rev_s
                        k = sub_off + sk
                        t_abs = t_base + k
                        db_regs = _gru_fused_bwd_vpu_step(
                            xg_buf,
                            u_buf,
                            dh_buf,
                            hprev_buf,
                            dprex_buf,
                            dpreh_buf,
                            dh_z_buf,
                            dh_u_buf,
                            db_regs,
                            lens_ref,
                            b_r1,
                            b_z1,
                            bh_n1,
                            bx_n1,
                            k=k,
                            sk=sk,
                            t_abs=t_abs,
                            bt=bt,
                            mat_dtype=mat_dtype,
                        )
                        dh_u_buf[...] = lax.dot_general(
                            dpreh_buf[pl.ds(k * bt, bt), :],
                            wh_t,
                            (((1,), (0,)), ((), ())),
                            **dot_kw,
                        )
                    return db_regs

                dbr_c, dbz_c, dbn_c, dbhn_c = lax.fori_loop(0, 2, _sub4_bwd_body, (z8, z8, z8, z8))
                db4_acc[0, :, :] = db4_acc[0, :, :] + dbr_c
                db4_acc[1, :, :] = db4_acc[1, :, :] + dbz_c
                db4_acc[2, :, :] = db4_acc[2, :, :] + dbn_c
                db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn_c

            @pl.when(t_base + _T_CHUNK > max_len)
            def _bwd_tail():
                rem_steps = max_len - t_base

                def _zero_tail_dpre(k, _):
                    for r0 in range(0, bt, 32):
                        s_k = pl.ds(k * bt + r0, 32)
                        dprex_buf[s_k, 0:128] = z32_m
                        dprex_buf[s_k, 128:256] = z32_m
                        dprex_buf[s_k, 256:384] = z32_m
                        dpreh_buf[s_k, 0:128] = z32_m
                        dpreh_buf[s_k, 128:256] = z32_m
                        dpreh_buf[s_k, 256:384] = z32_m

                lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_dpre, None)

                n_hi = jnp.maximum(rem_steps - jnp.int32(4), jnp.int32(0))
                n_lo = jnp.minimum(rem_steps, jnp.int32(4))

                @pl.when(n_hi > 0)
                def _hoist_hi():
                    xg_buf[...] = lax.dot_general(
                        c2_buf[pl.ds(4 * bt, 4 * bt), :], wx, (((1,), (0,)), ((), ())), **dot_kw
                    )
                    u_buf[...] = lax.dot_general(
                        hprev_buf[pl.ds(4 * bt, 4 * bt), :], wh, (((1,), (0,)), ((), ())), **dot_kw
                    )

                def _hi_step(rev_s, db_regs):
                    sk = n_hi - jnp.int32(1) - rev_s
                    k = jnp.int32(4) + sk
                    db_regs = _gru_fused_bwd_vpu_step(
                        xg_buf,
                        u_buf,
                        dh_buf,
                        hprev_buf,
                        dprex_buf,
                        dpreh_buf,
                        dh_z_buf,
                        dh_u_buf,
                        db_regs,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        sk=sk,
                        t_abs=t_base + k,
                        bt=bt,
                        mat_dtype=mat_dtype,
                    )
                    dh_u_buf[...] = lax.dot_general(
                        dpreh_buf[pl.ds(k * bt, bt), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    return db_regs

                db_regs = lax.fori_loop(0, n_hi, _hi_step, (z8, z8, z8, z8))

                xg_buf[...] = lax.dot_general(
                    c2_buf[pl.ds(0, 4 * bt), :], wx, (((1,), (0,)), ((), ())), **dot_kw
                )
                u_buf[...] = lax.dot_general(
                    hprev_buf[pl.ds(0, 4 * bt), :], wh, (((1,), (0,)), ((), ())), **dot_kw
                )

                def _lo_step(rev_s, db_regs):
                    sk = n_lo - jnp.int32(1) - rev_s
                    db_regs = _gru_fused_bwd_vpu_step(
                        xg_buf,
                        u_buf,
                        dh_buf,
                        hprev_buf,
                        dprex_buf,
                        dpreh_buf,
                        dh_z_buf,
                        dh_u_buf,
                        db_regs,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=sk,
                        sk=sk,
                        t_abs=t_base + sk,
                        bt=bt,
                        mat_dtype=mat_dtype,
                    )
                    dh_u_buf[...] = lax.dot_general(
                        dpreh_buf[pl.ds(sk * bt, bt), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    return db_regs

                dbr_c, dbz_c, dbn_c, dbhn_c = lax.fori_loop(0, n_lo, _lo_step, db_regs)
                db4_acc[0, :, :] = db4_acc[0, :, :] + dbr_c
                db4_acc[1, :, :] = db4_acc[1, :, :] + dbz_c
                db4_acc[2, :, :] = db4_acc[2, :, :] + dbn_c
                db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn_c

            # 3B: Chunk-level Dual-MXU GEMMs for dwh || dwx (K=8*bt=2048) and dc2_buf
            dwh_acc[...] = dwh_acc[...] + lax.dot_general(
                hprev_buf[...], dpreh_buf[...], (((0,), (0,)), ((), ())), **dot_kw
            )
            dwx_acc[...] = dwx_acc[...] + lax.dot_general(
                c2_buf[...], dprex_buf[...], (((0,), (0,)), ((), ())), **dot_kw
            )
            for h4 in (0, 4):
                dc2_buf[pl.ds(h4 * bt, 4 * bt), :] = lax.dot_general(
                    dprex_buf[pl.ds(h4 * bt, 4 * bt), :], wx_t, (((1,), (0,)), ((), ())), **dot_kw
                )

            # 3C: Zero-spill stripe-outer (32, 128) DWConv2 + DWConv1 backward (peak <= 22 VREGs)
            def _conv_bwd_stripe(si, _):
                r0 = si * 32
                s = pl.ds(r0, 32)
                lens_s = lens_ref[s, :]

                for j in range(4):
                    stripe_a[8 + j, :, :] = hist_a[j, s, :]
                    stripe_b[8 + j, :, :] = hist_b[j, s, :]

                # Pass 1: dp2[0..7] & db2 (peak <= 17 VREGs)
                db2_s = z8
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    p2_k = p2_buf[t_abs, s, :].astype(jnp.float32)
                    sig2 = jax.nn.sigmoid(p2_k)
                    dsilu2 = sig2 * (1.0 + p2_k * (1.0 - sig2))
                    dp2_k = jnp.where(
                        t_abs < lens_s,
                        dc2_buf[pl.ds(k * bt + r0, 32), :] * dsilu2,
                        0.0,
                    )
                    stripe_a[k, :, :] = dp2_k
                    db2_s = db2_s + _sum_v(dp2_k)
                ddw2b_acc[...] = ddw2b_acc[...] + db2_s

                # Pass 2: dw2[0..4], dc1, dp1[0..7] & db1 (peak <= 22 VREGs)
                dw2_s = [z8, z8, z8, z8, z8]
                db1_s = z8
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    p1_k = p1_buf[t_abs, s, :].astype(jnp.float32)
                    sig1 = jax.nn.sigmoid(p1_k)
                    c1_k = p1_k * sig1
                    dsilu1 = sig1 * (1.0 + p1_k * (1.0 - sig1))
                    d_tap0 = stripe_a[k, :, :]
                    dw2_s[4] = dw2_s[4] + _sum_v(c1_k * d_tap0)
                    dc1_k = d_tap0 * w2[4]
                    for off in range(1, 5):
                        tap = 4 - off
                        d_tap = stripe_a[k + off, :, :]
                        dw2_s[tap] = dw2_s[tap] + _sum_v(c1_k * d_tap)
                        dc1_k = dc1_k + d_tap * w2[tap]
                    dp1_k = dc1_k * dsilu1
                    stripe_b[k, :, :] = dp1_k
                    db1_s = db1_s + _sum_v(dp1_k)
                ddw1b_acc[...] = ddw1b_acc[...] + db1_s
                for j in range(5):
                    ddw2w_acc[j, :, :] = ddw2w_acc[j, :, :] + dw2_s[j]

                for j in range(4):
                    hist_a[j, s, :] = stripe_a[j, :, :]
                    hist_b[j, s, :] = stripe_b[j, :, :]

                # Pass 3: dw1[0..4] & dx0_buf (peak <= 18 VREGs)
                dw1_s = [z8, z8, z8, z8, z8]
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    x0_k = x0_buf[t_abs, s, :].astype(jnp.float32)
                    d_tap0 = stripe_b[k, :, :]
                    dw1_s[4] = dw1_s[4] + _sum_v(x0_k * d_tap0)
                    dx0_k = d_tap0 * w1[4]
                    for off in range(1, 5):
                        tap = 4 - off
                        d_tap = stripe_b[k + off, :, :]
                        dw1_s[tap] = dw1_s[tap] + _sum_v(x0_k * d_tap)
                        dx0_k = dx0_k + d_tap * w1[tap]
                    dx0_buf[pl.ds(k * bt + r0, 32), :] = dx0_k.astype(mat_dtype)
                for j in range(5):
                    ddw1w_acc[j, :, :] = ddw1w_acc[j, :, :] + dw1_s[j]

            lax.fori_loop(0, bt // 32, _conv_bwd_stripe, None)

            # 3D: Chunk-level MXU GEMM for d_emb_table [128, 128] using pure-2D cached oh128_buf
            demb_acc[...] = demb_acc[...] + lax.dot_general(
                oh128_buf[pl.ds(t_base * bt, _T_CHUNK * bt), :],
                dx0_buf[...],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            )

        lax.fori_loop(0, n_act_chunks, _chunk_bwd_body, None)

        @pl.when(bi == n_b - 1)
        def _flush():
            dbx_acc[:, 0:128] = db4_acc[0, :, :]
            dbx_acc[:, 128:256] = db4_acc[1, :, :]
            dbx_acc[:, 256:384] = db4_acc[2, :, :]
            dbh_acc[:, 0:128] = db4_acc[0, :, :]
            dbh_acc[:, 128:256] = db4_acc[1, :, :]
            dbh_acc[:, 256:384] = db4_acc[3, :, :]
            pairs: tuple[tuple[Any, Any], ...] = (
                (demb_acc, demb_out),
                (ddw1w_acc, ddw1w_out),
                (ddw1b_acc, ddw1b_out),
                (ddw2w_acc, ddw2w_out),
                (ddw2b_acc, ddw2b_out),
                (dwx_acc, dwx_out),
                (dwh_acc, dwh_out),
                (dbx_acc, dbx_out),
                (dbh_acc, dbh_out),
                (dwout_acc, dwout_out),
            )
            if retro_residual:
                pairs = (
                    *pairs,
                    (dalpha_acc, dalpha_out),
                    (dw_censor_acc, dw_censor_out),
                )
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx_c])
                for idx_c, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    in_specs = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((t_eff, bt, 128), lambda bi: (0, bi, 0)),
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
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    call_args: list[Any] = [
        ev_bt_128,
        lens_128,
        h_all_tb,
        d_out_pad,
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
        tile_max_len,
    ]
    out_shape_list: list[Any] = [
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
    ]
    if retro_residual:
        in_specs.append(pl.BlockSpec((8, 128), lambda bi: (0, 0)))
        call_args.append(retro_alpha_8)
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((8, 128), jnp.float32),
                jax.ShapeDtypeStruct((8, W), jnp.float32),
            ]
        )
    out_shape = tuple(out_shape_list)
    out_specs = tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(len(out_shape_list)))
    scratch_list: list[Any] = [
        # Global param gradient accumulators (~0.90 MiB total)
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
        pltpu.VMEM((4, 8, 128), jnp.float32),  # db4_acc (16 KiB)
        # Per-tile VMEM working buffers
        pltpu.VMEM((128, ev_tb_w), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # dh_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # p1_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # p2_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # x0_buf
        pltpu.VMEM((t_eff * bt, 128), mat_dtype),  # oh128_buf (pure 2D)
        pltpu.VMEM((4, bt, 128), jnp.float32),  # hist_a
        pltpu.VMEM((4, bt, 128), jnp.float32),  # hist_b
        pltpu.VMEM((bt, 128), jnp.float32),  # dh_z_buf
        pltpu.VMEM((bt, 128), jnp.float32),  # dh_u_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # hprev_buf
        pltpu.VMEM((_T_CHUNK * bt, 384), mat_dtype),  # dpreh_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # c2_buf
        pltpu.VMEM((_T_CHUNK * bt, 384), mat_dtype),  # dprex_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # dx0_buf
        pltpu.VMEM((4 * bt, 384), jnp.float32),  # xg_buf (1.5 MiB)
        pltpu.VMEM((4 * bt, 384), jnp.float32),  # u_buf (1.5 MiB)
        pltpu.VMEM((_T_CHUNK * bt, 128), jnp.float32),  # dc2_buf (1.0 MiB, reused in Ph2)
        pltpu.VMEM((_T_CHUNK + 4, 32, 128), jnp.float32),  # stripe_a (192 KiB)
        pltpu.VMEM((_T_CHUNK + 4, 32, 128), jnp.float32),  # stripe_b (192 KiB)
        pltpu.VMEM((384, 128), mat_dtype),  # wh_t_buf (96 KiB)
        pltpu.VMEM((384, 128), mat_dtype),  # wx_t_buf (96 KiB)
        pltpu.VMEM((24, t_eff, 128), mat_dtype),  # h_stage
        pltpu.VMEM((24, t_eff, 128), mat_dtype),  # dh_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((2, 256, 128), mat_dtype),  # dtok_buf (0.125 MiB)
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # eg24_buf (0.47 MiB)
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # deg24_buf (0.47 MiB)
        pltpu.SemaphoreType.DMA((12 if retro_residual else 10,)),  # dma_sems
    ]
    if retro_residual:
        scratch_list.extend(
            [
                pltpu.VMEM((8, 128), jnp.float32),  # dalpha_acc (4 KiB)
                pltpu.VMEM((8, W), jnp.float32),  # dw_censor_acc (8..16 KiB)
                pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # ab_retro_buf (0.125..0.1875 MiB)
            ]
        )
    interpret_arg = _resolve_interpret_arg(interpret)
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_event_gru_bwd",
        out_shape=out_shape,
        grid=(n_b,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)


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
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    dual256: bool | None = None,
    sort_lens: bool | None = None,
):
    B, T = events_u32.shape
    t_total = int(T)
    assert t_total in _SUPPORTED_T_TOTALS, f"Expected T in {_SUPPORTED_T_TOTALS}, got {t_total}"
    W = w_out_proj.shape[0]
    bt, b_pad = _choose_fused_bt(B, W, fp32_matmul=fp32_matmul, t_total=t_total, dual256=dual256)
    use_sort = _event_gru_sort_lens_enabled() if sort_lens is None else bool(sort_lens)
    want_sort = use_sort and (bt == 512) and (b_pad // bt >= 2)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    zero_m = jnp.float32(0.0) if fp32_matmul else jnp.bfloat16(0.0)

    ev_u32 = events_u32.astype(jnp.uint32)
    l_pad = jnp.clip(event_lens.astype(jnp.int32), 0, t_total)
    if b_pad > B:
        ev_u32 = jnp.pad(ev_u32, ((0, b_pad - B), (0, 0)))
        l_pad = jnp.pad(l_pad, (0, b_pad - B))

    perm: jax.Array | None = None
    if want_sort:
        l_pad, perm = lax.sort_key_val(l_pad, lax.iota(jnp.int32, b_pad))
        ev_u32 = ev_u32[perm]

    if retro_residual:
        next_info, has_next = compute_next_info(ev_u32, l_pad, return_has_next=True)
        # Pack next_info (bits 22..28) and exact 1-bit right-censor indicator c_t (bit 29) for 0 HBM!
        ev_u32 = (
            (ev_u32 & jnp.uint32(0xC03FFFFF))
            | ((next_info.astype(jnp.uint32) & jnp.uint32(0x7F)) << jnp.uint32(22))
            | (has_next.astype(jnp.uint32) << jnp.uint32(29))
        )
    elif retro_event_pool:
        next_info = compute_next_info(ev_u32, l_pad)
        # Pack next_info (0..T-1 < 128) into unused reserved bits 22..28 so Bwd gets it for 0 HBM!
        ev_u32 = (ev_u32 & jnp.uint32(0xE03FFFFF)) | (
            (next_info.astype(jnp.uint32) & jnp.uint32(0x7F)) << jnp.uint32(22)
        )
    ev_bt_128 = jnp.pad(ev_u32, ((0, 0), (0, 128 - t_total)))
    lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))

    emb_128 = jnp.pad(
        emb_table.astype(mat_dtype), ((0, 128 - _EMB_ROWS), (0, 0)), constant_values=zero_m
    )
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
        perm,
    )


def make_event_gru_fused_vmem_op(
    *,
    interpret: bool | Any = False,
    fp32_matmul: bool = False,
    lp_scheduler: bool | None = None,
    return_padded_40: bool = False,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    dual256: bool | None = None,
    sort_lens: bool | None = None,
):
    """Build Pass-3 fully VMEM-fused Event-GRU operator with exact `@jax.custom_vjp`.

    Signatures:
    - `retro_residual=False` (standard or legacy hard-replacement `retro_event_pool=True`):
        op(events_u32, event_lens, emb_table, dw1_w, dw1_b, dw2_w, dw2_b,
           gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj)
    - `retro_residual=True` (Report #5 §7.1-7.2 residual `retro_alpha` + right-censoring `w_censor`):
        op(events_u32, event_lens, emb_table, dw1_w, dw1_b, dw2_w, dw2_b,
           gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj, retro_alpha, w_censor)

    Returns `[B, 39, W]` (default) or `[B_pad, 40, W]` (`return_padded_40=True`, zero HBM slice/pad!).
    Inference writes ONLY `eg_proj` to HBM (zero `h_all_tb` write).
    Training (`jax.grad` / `value_and_grad`) saves ONLY `h_all_tb [T, B_pad, 128]` BF16
    and recomputes conv/scatter intermediates strictly inside VMEM.
    """
    use_dual = _event_gru_dual256_enabled() if dual256 is None else bool(dual256)
    use_sort = _event_gru_sort_lens_enabled() if sort_lens is None else bool(sort_lens)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16

    if retro_residual:

        @jax.custom_vjp
        def _fused_res_op(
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
            retro_alpha: jax.Array,
            w_censor: jax.Array,
        ) -> jax.Array:
            B, T = events_u32.shape
            t_total = int(T)
            W = w_out_proj.shape[0]
            (
                bt,
                _,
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
                perm,
            ) = _prep_fused_inputs(
                events_u32,
                event_lens,
                emb_table,
                dw1_w,
                dw1_b,
                dw2_w,
                dw2_b,
                gru_wx,
                gru_wh,
                gru_bx,
                gru_bh,
                w_out_proj,
                fp32_matmul=fp32_matmul,
                retro_residual=True,
                dual256=use_dual,
                sort_lens=use_sort,
            )
            retro_alpha_8 = jnp.broadcast_to(retro_alpha.astype(jnp.float32)[None, :], (8, 128))
            w_censor_8 = jnp.broadcast_to(w_censor.astype(jnp.float32)[None, :], (8, W))
            out_pad, _ = _fused_event_gru_fwd_pallas(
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
                bt=bt,
                t_total=t_total,
                emit_h_all=False,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
                retro_residual=True,
                retro_alpha_8=retro_alpha_8,
                w_censor_8=w_censor_8,
                perm=perm,
            )
            return out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]

        def _fwd_res(
            events_u32,
            event_lens,
            emb_table,
            dw1_w,
            dw1_b,
            dw2_w,
            dw2_b,
            gru_wx,
            gru_wh,
            gru_bx,
            gru_bh,
            w_out_proj,
            retro_alpha,
            w_censor,
        ):
            B, T = events_u32.shape
            t_total = int(T)
            W = w_out_proj.shape[0]
            (
                bt,
                _,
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
                perm,
            ) = _prep_fused_inputs(
                events_u32,
                event_lens,
                emb_table,
                dw1_w,
                dw1_b,
                dw2_w,
                dw2_b,
                gru_wx,
                gru_wh,
                gru_bx,
                gru_bh,
                w_out_proj,
                fp32_matmul=fp32_matmul,
                retro_residual=True,
                dual256=use_dual,
                sort_lens=use_sort,
            )
            retro_alpha_8 = jnp.broadcast_to(retro_alpha.astype(jnp.float32)[None, :], (8, 128))
            w_censor_8 = jnp.broadcast_to(w_censor.astype(jnp.float32)[None, :], (8, W))
            out_pad, h_all_tb = _fused_event_gru_fwd_pallas(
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
                bt=bt,
                t_total=t_total,
                emit_h_all=True,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
                retro_residual=True,
                retro_alpha_8=retro_alpha_8,
                w_censor_8=w_censor_8,
                perm=perm,
            )
            dt_carriers = tuple(
                jnp.empty((0,), dtype=a.dtype)
                for a in (
                    emb_table,
                    dw1_w,
                    dw1_b,
                    dw2_w,
                    dw2_b,
                    gru_wx,
                    gru_wh,
                    gru_bx,
                    gru_bh,
                    w_out_proj,
                    retro_alpha,
                    w_censor,
                )
            )
            res = (
                ev_bt_128,
                lens_128,
                h_all_tb,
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
                retro_alpha_8,
                perm,
                dt_carriers,
            )
            return (out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]), res

        def _bwd_res(res, d_out: jax.Array):
            (
                ev_bt_128,
                lens_128,
                h_all_tb,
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
                retro_alpha_8,
                perm,
                dt_carriers,
            ) = res
            if return_padded_40:
                b_pad_in, s_in, W = d_out.shape
                assert s_in == _SEQ_PAD and b_pad_in == ev_bt_128.shape[0], (
                    f"Expected padded d_out ({ev_bt_128.shape[0]}, {_SEQ_PAD}, {W}), got {d_out.shape}"
                )
                bt, _ = _choose_fused_bt(
                    b_pad_in,
                    W,
                    fp32_matmul=fp32_matmul,
                    t_total=int(h_all_tb.shape[0]),
                    dual256=use_dual,
                )
                d_out_pad = d_out.astype(mat_dtype)
            else:
                B, _, W = d_out.shape
                bt, b_pad = _choose_fused_bt(
                    B,
                    W,
                    fp32_matmul=fp32_matmul,
                    t_total=int(h_all_tb.shape[0]),
                    dual256=use_dual,
                )
                d_out_pad = jnp.pad(
                    d_out.astype(mat_dtype),
                    ((0, b_pad - B), (0, _SEQ_PAD - _SEQ_LEN), (0, 0)),
                    constant_values=jnp.zeros((), dtype=mat_dtype),
                )
            (
                demb_128,
                ddw1w_5x8,
                ddw1b_8,
                ddw2w_5x8,
                ddw2b_8,
                dwx,
                dwh,
                dbx_8,
                dbh_8,
                dwout,
                dalpha_8,
                dw_censor_8,
            ) = _fused_event_gru_bwd_pallas(
                ev_bt_128,
                lens_128,
                h_all_tb,
                d_out_pad,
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
                bt=bt,
                t_total=int(h_all_tb.shape[0]),
                fp32_matmul=fp32_matmul,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
                retro_residual=True,
                retro_alpha_8=retro_alpha_8,
                perm=perm,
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
                jnp.sum(dalpha_8, axis=0),
                jnp.sum(dw_censor_8, axis=0),
            )
            typed_grads = tuple(g.astype(c.dtype) for g, c in zip(grads, dt_carriers))
            return (None, None, *typed_grads)

        _fused_res_op.defvjp(_fwd_res, _bwd_res)
        _fused_res_op.retro_event_pool = False  # type: ignore[attr-defined]
        _fused_res_op.retro_residual = True  # type: ignore[attr-defined]
        _fused_res_op.dual256 = use_dual  # type: ignore[attr-defined]
        _fused_res_op.sort_lens = use_sort  # type: ignore[attr-defined]
        if not return_padded_40:
            _fused_res_op.padded_40 = make_event_gru_fused_vmem_op(  # type: ignore[attr-defined]
                interpret=interpret,
                fp32_matmul=fp32_matmul,
                lp_scheduler=lp_scheduler,
                return_padded_40=True,
                retro_residual=True,
                dual256=use_dual,
                sort_lens=use_sort,
            )
        return _fused_res_op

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
        B, T = events_u32.shape
        t_total = int(T)
        (
            bt,
            _,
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
            perm,
        ) = _prep_fused_inputs(
            events_u32,
            event_lens,
            emb_table,
            dw1_w,
            dw1_b,
            dw2_w,
            dw2_b,
            gru_wx,
            gru_wh,
            gru_bx,
            gru_bh,
            w_out_proj,
            fp32_matmul=fp32_matmul,
            retro_event_pool=retro_event_pool,
            dual256=use_dual,
            sort_lens=use_sort,
        )
        out_pad, _ = _fused_event_gru_fwd_pallas(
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
            bt=bt,
            t_total=t_total,
            emit_h_all=False,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            perm=perm,
        )
        return out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]

    def _fwd(
        events_u32,
        event_lens,
        emb_table,
        dw1_w,
        dw1_b,
        dw2_w,
        dw2_b,
        gru_wx,
        gru_wh,
        gru_bx,
        gru_bh,
        w_out_proj,
    ):
        B, T = events_u32.shape
        t_total = int(T)
        (
            bt,
            _,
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
            perm,
        ) = _prep_fused_inputs(
            events_u32,
            event_lens,
            emb_table,
            dw1_w,
            dw1_b,
            dw2_w,
            dw2_b,
            gru_wx,
            gru_wh,
            gru_bx,
            gru_bh,
            w_out_proj,
            fp32_matmul=fp32_matmul,
            retro_event_pool=retro_event_pool,
            dual256=use_dual,
            sort_lens=use_sort,
        )
        out_pad, h_all_tb = _fused_event_gru_fwd_pallas(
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
            bt=bt,
            t_total=t_total,
            emit_h_all=True,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            perm=perm,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (
                emb_table,
                dw1_w,
                dw1_b,
                dw2_w,
                dw2_b,
                gru_wx,
                gru_wh,
                gru_bx,
                gru_bh,
                w_out_proj,
            )
        )
        res = (
            ev_bt_128,
            lens_128,
            h_all_tb,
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
            perm,
            dt_carriers,
        )
        return (out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]), res

    def _bwd(res, d_out: jax.Array):
        (
            ev_bt_128,
            lens_128,
            h_all_tb,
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
            perm,
            dt_carriers,
        ) = res
        if return_padded_40:
            b_pad_in, s_in, W = d_out.shape
            assert s_in == _SEQ_PAD and b_pad_in == ev_bt_128.shape[0], (
                f"Expected padded d_out ({ev_bt_128.shape[0]}, {_SEQ_PAD}, {W}), got {d_out.shape}"
            )
            bt, _ = _choose_fused_bt(
                b_pad_in,
                W,
                fp32_matmul=fp32_matmul,
                t_total=int(h_all_tb.shape[0]),
                dual256=use_dual,
            )
            d_out_pad = d_out.astype(mat_dtype)
        else:
            B, _, W = d_out.shape
            bt, b_pad = _choose_fused_bt(
                B,
                W,
                fp32_matmul=fp32_matmul,
                t_total=int(h_all_tb.shape[0]),
                dual256=use_dual,
            )
            d_out_pad = jnp.pad(
                d_out.astype(mat_dtype),
                ((0, b_pad - B), (0, _SEQ_PAD - _SEQ_LEN), (0, 0)),
                constant_values=jnp.zeros((), dtype=mat_dtype),
            )
        (
            demb_128,
            ddw1w_5x8,
            ddw1b_8,
            ddw2w_5x8,
            ddw2b_8,
            dwx,
            dwh,
            dbx_8,
            dbh_8,
            dwout,
        ) = _fused_event_gru_bwd_pallas(
            ev_bt_128,
            lens_128,
            h_all_tb,
            d_out_pad,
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
            bt=bt,
            t_total=int(h_all_tb.shape[0]),
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            perm=perm,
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
    _fused_op.retro_event_pool = bool(retro_event_pool)  # type: ignore[attr-defined]
    _fused_op.retro_residual = False  # type: ignore[attr-defined]
    _fused_op.dual256 = use_dual  # type: ignore[attr-defined]
    _fused_op.sort_lens = use_sort  # type: ignore[attr-defined]
    if not return_padded_40:
        _fused_op.padded_40 = make_event_gru_fused_vmem_op(  # type: ignore[attr-defined]
            interpret=interpret,
            fp32_matmul=fp32_matmul,
            lp_scheduler=lp_scheduler,
            return_padded_40=True,
            retro_event_pool=retro_event_pool,
            dual256=use_dual,
            sort_lens=use_sort,
        )
    if not retro_event_pool:
        _fused_op.retro = make_event_gru_fused_vmem_op(  # type: ignore[attr-defined]
            interpret=interpret,
            fp32_matmul=fp32_matmul,
            lp_scheduler=lp_scheduler,
            return_padded_40=return_padded_40,
            retro_event_pool=True,
            dual256=use_dual,
            sort_lens=use_sort,
        )
        _fused_op.retro_res = make_event_gru_fused_vmem_op(  # type: ignore[attr-defined]
            interpret=interpret,
            fp32_matmul=fp32_matmul,
            lp_scheduler=lp_scheduler,
            return_padded_40=return_padded_40,
            retro_residual=True,
            dual256=use_dual,
            sort_lens=use_sort,
        )
    return _fused_op


_CACHED_FUSED_OPS: dict[tuple[Any, bool, bool | None, bool, bool, bool, bool, bool], Any] = {}


def event_gru_fused_vmem(
    params: dict[str, jax.Array],
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    save_cache: bool = False,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    op: Any = None,
    lp_scheduler: bool | None = None,
    return_padded_40: bool = False,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    dual256: bool | None = None,
    sort_lens: bool | None = None,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Drop-in Pass-3 VMEM-fused full Event-GRU entrypoint matching `model.event_gru_forward`.

    Args:
        params: Model parameter dict containing `event_gru.*` weights.
        events_u32: `[B, T]` uint32 packed PublicEventV72 stream (`T in {72, 96, 112}`).
        event_lens: `[B]` int32 active event lengths in `0..T`.
        save_cache: If True, also returns `{"h_all_tb": [T, B, 128]}` for diagnostics.
        fp32_matmul: Optional pure-FP32 mode for exact numerical verification (default False = BF16 MXU).
        interpret: Run Pallas kernel under CPU interpret mode (`detect_races=True`).
        op: Optional pre-built operator from `make_event_gru_fused_vmem_op(interpret=...)`.
        lp_scheduler: Optional override for `make_tpu_compiler_params(lp_scheduler=...)`.
        return_padded_40: If True, returns `[B_pad, 40, W]` directly (zero slice in Fwd & zero
            39->40 pad in Bwd, for direct handoff into `stem_pack_3g_vmem`).
        retro_event_pool: If True (and `retro_residual=False`), enables legacy hard-replacement
            Retrospective Event Pooling on tile tokens `0..33`.
        retro_residual: If True, enables Report #5 §7.1-7.2 residual `retro_alpha` + right-censoring
            `R_f^obs` / `C_f * w_censor` pooling on tile tokens `0..33`.
        dual256: Optional override for `HYDRA3_EVENT_GRU_DUAL256` Dual-256 (`bt=512`) mode.
        sort_lens: Optional override for `HYDRA3_EVENT_GRU_SORT_LENS` local length sort + indexed HBM DMA.

    Returns:
        `eg_proj` of shape `[B, 39, W]` (or `[B_pad, 40, W]` if `return_padded_40=True`),
        or `(eg_proj, cache)`.
    """
    want_res = bool(retro_residual)
    want_retro = bool(retro_event_pool) and (not want_res)
    use_dual = _event_gru_dual256_enabled() if dual256 is None else bool(dual256)
    use_sort = _event_gru_sort_lens_enabled() if sort_lens is None else bool(sort_lens)

    if save_cache:
        B, T = events_u32.shape
        t_total = int(T)
        W = params["event_gru.w_out_proj"].shape[0]
        (
            bt,
            _,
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
            _,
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
            retro_event_pool=want_retro,
            retro_residual=want_res,
            dual256=use_dual,
            sort_lens=False,
        )
        ra_8 = (
            jnp.broadcast_to(params["event_gru.retro_alpha"].astype(jnp.float32)[None, :], (8, 128))
            if want_res
            else None
        )
        wc_8 = (
            jnp.broadcast_to(params["event_gru.w_censor"].astype(jnp.float32)[None, :], (8, W))
            if want_res
            else None
        )
        out_pad, h_all_tb = _fused_event_gru_fwd_pallas(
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
            bt=bt,
            t_total=t_total,
            emit_h_all=True,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=want_retro,
            retro_residual=want_res,
            retro_alpha_8=ra_8,
            w_censor_8=wc_8,
        )
        assert h_all_tb is not None
        out_ret = out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]
        return out_ret, {"h_all_tb": h_all_tb[:, :B, :]}

    if op is not None:
        if want_res:
            if not getattr(op, "retro_residual", False):
                op = getattr(op, "retro_res", None)
        elif want_retro:
            if getattr(op, "retro_residual", False) or (not getattr(op, "retro_event_pool", False)):
                op = getattr(op, "retro", None)
        else:
            if getattr(op, "retro_residual", False) or getattr(op, "retro_event_pool", False):
                op = None
    is_interp = bool(interpret)
    if op is None:
        key = (
            is_interp if isinstance(interpret, bool) else interpret,
            bool(fp32_matmul),
            lp_scheduler,
            bool(return_padded_40),
            want_retro,
            want_res,
            use_dual,
            use_sort,
        )
        op = _CACHED_FUSED_OPS.get(key)
        if op is None:
            op = make_event_gru_fused_vmem_op(
                interpret=interpret,
                fp32_matmul=fp32_matmul,
                lp_scheduler=lp_scheduler,
                return_padded_40=return_padded_40,
                retro_event_pool=want_retro,
                retro_residual=want_res,
                dual256=use_dual,
                sort_lens=use_sort,
            )
            _CACHED_FUSED_OPS[key] = op
    elif return_padded_40 and hasattr(op, "padded_40"):
        op = op.padded_40
    base_args = (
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
    if want_res:
        return op(*base_args, params["event_gru.retro_alpha"], params["event_gru.w_censor"])
    return op(*base_args)


__all__ = [
    "compute_next_info",
    "event_gru_fused_vmem",
    "make_event_gru_fused_vmem_op",
    "make_event_gru_vmem_op",
    "make_event_gru_vmem_tb_op",
]
