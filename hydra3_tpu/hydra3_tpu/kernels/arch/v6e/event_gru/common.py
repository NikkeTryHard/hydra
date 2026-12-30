from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels import pl, pltpu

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
