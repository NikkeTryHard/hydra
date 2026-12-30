from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.event_gru.common import _T_TOTAL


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
