"""State token embedding VMEM Pallas kernel."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_FIXED,
    EPS_HIDDEN,
    _align_up,
    _choose_bt,
    _pack_8_rows,
    _vperm_axis1,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _CAT_PAD_E,
    _CAT_PAD_G,
    _CAT_PAD_P,
    _CAT_PAD_T,
    _FOH_E,
    _FOH_G,
    _FOH_P,
    _FOH_T,
    _OH_FLDS_E,
    _OH_FLDS_G,
    _OH_FLDS_P,
    _OH_FLDS_T,
    _OH_STR_E,
    _OH_STR_G,
    _OH_STR_P,
    _OH_STR_T,
    _fill_onehot_128,
    _gemm_lhs_t_pallas,
    _precontract_embed_matrix_t,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def eps_state_embed_pallas(
    round_cat: jax.Array | None,
    round_scalar: jax.Array | None,
    seat_cat: jax.Array | None,
    seat_scalar: jax.Array | None,
    tile_cat: jax.Array | None,
    event_cat: jax.Array | None,
    event_scalar: jax.Array | None,
    n_events: jax.Array,
    rel_attr: jax.Array | None,
    *,
    tab_g: jax.Array,
    proj_g_w: jax.Array,
    proj_g_b: jax.Array,
    tab_p: jax.Array,
    proj_p_w: jax.Array,
    proj_p_b: jax.Array,
    tab_t: jax.Array,
    proj_t_w: jax.Array,
    proj_t_b: jax.Array,
    tab_e: jax.Array,
    proj_e_w: jax.Array,
    proj_e_b: jax.Array,
    use_bf16: bool = False,
    gemm_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
    packed_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
    bsz_override: int | None = None,
    e_max_override: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-XLU MXU one-hot G/P/T/E embedding + int16 `rel_attr` VMEM cast -> `(h0_T, attr_16)`.

    Eliminates all G/P/T/E categorical `vperm`s, all T/E 256-ch concat/shift `vperm`s, all
    `attr_16` scalar `vperm`s, all XLA flag-concat bloat (`g/p/t/e_cont_t` computed inside VMEM),
    and `s32[B, S, 9]` VMEM evictions (keeps `rel_attr` in `int16` through VMEM DMA).
    Accepts either raw dict tensors or zero-copy 2D-packed `(gp_cat_256, t_cat_256, e_cat_256,
    scl_256, ra_i16_256)` via `packed_inputs`.
    """
    if packed_inputs is not None:
        assert bsz_override is not None and e_max_override is not None
        bsz = int(bsz_override)
        e_max = int(e_max_override)
    else:
        assert round_cat is not None and event_cat is not None
        bsz = int(round_cat.shape[0])
        e_max = int(event_cat.shape[1])
    s_len = EPS_FIXED + e_max
    s128 = _align_up(s_len, 128)
    s_chunks = s128 // 128
    b_pad = _align_up(bsz, 8)
    bg = _choose_bt(b_pad, 16 if s_len <= 128 else 8)
    n_tiles = b_pad // bg
    n_pairs = bg // 2
    n_t_256 = bg // 4
    has_e = e_max > 0
    e_per_blk = 4 if e_max <= 32 else (2 if e_max <= 64 else 1)
    e_slot = 128 // e_per_blk
    n_e_blk = bg // e_per_blk if has_e else 2
    n_e_256 = n_e_blk // 2
    n_scl_rows = 16 if has_e else 8
    n_ra_256 = (bg // 2) if s_chunks == 1 else bg

    def _pad_b(x: jax.Array) -> jax.Array:
        if int(x.shape[0]) == b_pad:
            return x
        return jnp.pad(x, ((0, b_pad - int(x.shape[0])),) + ((0, 0),) * (x.ndim - 1))

    # Pre-contract all 4 embedding+bias+cont matrices in exact FP32 (< 0.72 MiB pinned total!).
    w_g_t = _precontract_embed_matrix_t(tab_g, proj_g_w, proj_g_b, _FOH_G, _CAT_PAD_G, 16)
    w_p_t = _precontract_embed_matrix_t(tab_p, proj_p_w, proj_p_b, _FOH_P, _CAT_PAD_P, 8)
    w_t_t = _precontract_embed_matrix_t(tab_t, proj_t_w, proj_t_b, _FOH_T, _CAT_PAD_T, 8)
    w_e_t = _precontract_embed_matrix_t(tab_e, proj_e_w, proj_e_b, _FOH_E, _CAT_PAD_E, 8)

    if packed_inputs is not None:
        gp_cat_256, t_cat_256, e_cat_256, scl_256, ra_i16_256 = packed_inputs
        # Slice only 3 rows x 5 cols in int16 (~7.5 KB) for SMEM attr_16 metadata!
        if s_chunks == 1:
            ra_h0 = ra_i16_256[:, :, 1:4, 0:5]
            ra_h1 = ra_i16_256[:, :, 1:4, 128:133]
            ra_h5 = jnp.stack([ra_h0, ra_h1], axis=2).reshape(b_pad, 3, 5).astype(jnp.int32)
        else:
            ra_h5 = ra_i16_256[:, :, 1:4, 0:5].reshape(b_pad, 3, 5).astype(jnp.int32)
        ep1_1d = ra_h5[:, 1, 0]
        rk1_1d = ra_h5[:, 2, 1]
        rk2_1d = ra_h5[:, 2, 2]
        rk3_1d = ra_h5[:, 2, 3]
        rk4_1d = ra_h5[:, 2, 4]
        ok_14 = jnp.clip(ra_h5[:, 0, 1:5], jnp.int32(0), jnp.int32(4))
    else:
        assert (
            round_cat is not None
            and round_scalar is not None
            and seat_cat is not None
            and seat_scalar is not None
            and tile_cat is not None
            and event_cat is not None
            and event_scalar is not None
            and rel_attr is not None
        )
        # Pack G (cols 0..bg-1) and P (cols 128+16..128+16+4*bg-1) into one [n_tiles, 24, 256].
        rc_p = _pad_b(round_cat.astype(jnp.int32)).reshape(n_tiles, bg, 21)
        g_cat_128 = jnp.pad(
            jnp.transpose(rc_p, (0, 2, 1)), ((0, 0), (0, 3), (0, 128 - bg))
        )  # [n_tiles, 24, 128]
        sc_p = _pad_b(seat_cat.astype(jnp.int32)).reshape(n_tiles, bg * 4, 21)
        p_cat_128 = jnp.pad(
            jnp.transpose(sc_p, (0, 2, 1)), ((0, 0), (0, 3), (16, 128 - 16 - bg * 4))
        )  # [n_tiles, 24, 128]
        gp_cat_256 = jnp.concatenate([g_cat_128, p_cat_128], axis=2)  # [n_tiles, 24, 256]

        # Transpose T BEFORE padding minor dims, keeping axis=-2 a multiple of 8 (0% T(8,128) bloat!).
        tc_2g = _pad_b(tile_cat.astype(jnp.int32)).reshape(n_tiles, n_pairs, 68, 18)
        tc_h = jnp.pad(
            jnp.transpose(tc_2g, (0, 1, 3, 2)),
            ((0, 0), (0, 0), (0, 6), (0, 128 - 68)),
        )  # [n_tiles, n_pairs, 24, 128]
        t_cat_256 = jnp.concatenate(
            [tc_h[:, 0::2, :, :], tc_h[:, 1::2, :, :]], axis=-1
        )  # [n_tiles, n_t_256, 24, 256]

        # Transpose E BEFORE padding minor dims (no 16 MB e_flg / e_cont_t!).
        if has_e:
            ec_raw = _pad_b(event_cat.astype(jnp.int32))
            if e_slot == e_max:
                e_cat_256 = jnp.pad(
                    jnp.transpose(ec_raw.reshape(n_tiles, n_e_256, 256, 12), (0, 1, 3, 2)),
                    ((0, 0), (0, 0), (0, 4), (0, 0)),
                )
            else:
                ec_t = jnp.transpose(ec_raw, (0, 2, 1))
                ec_p = jnp.pad(ec_t, ((0, 0), (0, 4), (0, e_slot - e_max)))
                e_cat_256 = jnp.transpose(
                    ec_p.reshape(n_tiles, n_e_256, 2 * e_per_blk, 16, e_slot),
                    (0, 1, 3, 2, 4),
                ).reshape(n_tiles, n_e_256, 16, 256)
        else:
            e_cat_256 = jnp.zeros((n_tiles, 1, 16, 256), dtype=jnp.int32)

        # Pack all scalars (round_scalar, seat_scalar, event_scalar) into [n_tiles, 8/16, 256].
        rs_row = jnp.pad(
            _pad_b(round_scalar.astype(jnp.float32)).reshape(n_tiles, 1, bg),
            ((0, 0), (0, 0), (0, 256 - bg)),
        )
        ss_rows = jnp.pad(
            jnp.transpose(
                _pad_b(seat_scalar.astype(jnp.float32)).reshape(n_tiles, bg * 4, 2), (0, 2, 1)
            ),
            ((0, 0), (0, 0), (128 + 16, 128 - 16 - bg * 4)),
        )
        gp_scl_8 = jnp.pad(
            jnp.concatenate([rs_row, ss_rows], axis=1), ((0, 0), (0, 5), (0, 0))
        )  # [n_tiles, 8, 256]
        if has_e:
            es_2d = _pad_b(event_scalar.astype(jnp.float32)).reshape(b_pad, e_max)
            if e_slot > e_max:
                es_2d = jnp.pad(es_2d, ((0, 0), (0, e_slot - e_max)))
            e_scl_8 = jnp.pad(
                es_2d.reshape(n_tiles, n_e_256, 256), ((0, 0), (0, 8 - n_e_256), (0, 0))
            )
            scl_256 = jnp.concatenate([gp_scl_8, e_scl_8], axis=1)  # [n_tiles, 16, 256]
        else:
            scl_256 = gp_scl_8  # [n_tiles, 8, 256]

        # Keep rel_attr strictly int16 (never materialize 27 MB s32[B, S, 9]!).
        ra_h5 = _pad_b(rel_attr[:, :5, :]).astype(jnp.int32)  # [b_pad, 5, 9] (~1 MB phys)
        ep1_1d = ra_h5[:, 0, 2]
        rk1_1d = ra_h5[:, 1, 3]
        rk2_1d = ra_h5[:, 2, 3]
        rk3_1d = ra_h5[:, 3, 3]
        rk4_1d = ra_h5[:, 4, 3]
        ok_14 = jnp.clip(ra_h5[:, 1:5, 1], jnp.int32(0), jnp.int32(4))

        ra_i16 = _pad_b(rel_attr.astype(jnp.int16))  # [b_pad, s_len, 9] int16
        ra_p16 = jnp.pad(
            jnp.transpose(ra_i16, (0, 2, 1)), ((0, 0), (0, 7), (0, s128 - s_len))
        )  # [b_pad, 16, s128] int16 (2 MB phys!)
        if s_chunks == 1:
            ra_by_tile = ra_p16.reshape(n_tiles, bg, 16, 128)
            ra_i16_256 = jnp.concatenate(
                [ra_by_tile[:, 0::2, :, :], ra_by_tile[:, 1::2, :, :]], axis=-1
            )  # [n_tiles, n_ra_256, 16, 256] (0% T(8,128) bloat!)
        else:
            ra_i16_256 = ra_p16.reshape(n_tiles, bg, 16, 256)

    # Pre-pack per-game scalar attr_16 metadata in SMEM (16 KB, 0 XLU vperms for attr_16!).
    vs_1d = jnp.minimum(EPS_FIXED + _pad_b(n_events.astype(jnp.int32)), jnp.int32(s_len))
    ok_pk_1d = (
        ok_14[:, 0]
        | (ok_14[:, 1] << jnp.int32(4))
        | (ok_14[:, 2] << jnp.int32(8))
        | (ok_14[:, 3] << jnp.int32(12))
    )
    ra_meta_smem = jnp.stack(
        [vs_1d, ep1_1d, rk1_1d, rk2_1d, rk3_1d, rk4_1d, ok_pk_1d, jnp.zeros_like(vs_1d)],
        axis=-1,
    ).reshape(n_tiles, bg, 8)  # [n_tiles, bg, 8] int32 in SMEM

    k_g = _CAT_PAD_G + 16
    k_p = _CAT_PAD_P + 8
    k_t = _CAT_PAD_T + 8
    k_e = _CAT_PAD_E + 8

    def _kernel(
        gp_cat_ref,
        t_cat_ref,
        e_cat_ref,
        scl_ref,
        ra_ref,
        w_g_ref,
        w_p_ref,
        w_t_ref,
        w_e_ref,
        ra_meta_ref,
        h0_out_ref,
        attr_out_ref,
        x_gp_buf,
        x_t_buf,
        x_e_buf,
        gp_buf,
        y_t_a,
        y_e_a,
        y_t_b,
        y_e_b,
    ) -> None:
        pid = pl.program_id(0)
        col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
        col24 = lax.broadcasted_iota(jnp.int32, (24, 128), 1)
        col16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        col8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        z1_f = jnp.zeros((1, 128), dtype=jnp.float32)

        # 1. Zero-XLU MXU embed for G (cols 0..bg-1) and P (cols 16..16+4*bg-1) -> gp_buf.
        g_cat = gp_cat_ref[0, 0:24, 0:128]
        g_scl = scl_ref[0, 0:1, 0:128]
        _fill_onehot_128(g_cat, _OH_FLDS_G, _OH_STR_G, 149, x_gp_buf, 0)
        x_gp_buf[_CAT_PAD_G : _CAT_PAD_G + 8, :] = _pack_8_rows(
            g_cat[7:8, :].astype(jnp.float32),
            g_cat[8:9, :].astype(jnp.float32),
            g_cat[9:10, :].astype(jnp.float32),
            g_cat[10:11, :].astype(jnp.float32),
            g_cat[11:12, :].astype(jnp.float32),
            g_cat[12:13, :].astype(jnp.float32),
            g_cat[13:14, :].astype(jnp.float32),
            g_cat[17:18, :].astype(jnp.float32),
        )
        x_gp_buf[_CAT_PAD_G + 8 : k_g, :] = _pack_8_rows(
            g_cat[18:19, :].astype(jnp.float32),
            g_cat[20:21, :].astype(jnp.float32),
            g_scl,
            z1_f,
            z1_f,
            z1_f,
            z1_f,
            z1_f,
        )
        gp_buf[...] = _gemm_lhs_t_pallas(
            w_g_ref[...], x_gp_buf[0:k_g, :], use_bf16=use_bf16, prec=gemm_prec
        )

        p_cat = gp_cat_ref[0, 0:24, 128:256]
        p_scl0 = scl_ref[0, 1:2, 128:256]
        p_scl1 = scl_ref[0, 2:3, 128:256]
        _fill_onehot_128(p_cat, _OH_FLDS_P, _OH_STR_P, 238, x_gp_buf, 0)
        x_gp_buf[_CAT_PAD_P:k_p, :] = _pack_8_rows(
            p_cat[4:5, :].astype(jnp.float32),
            p_cat[5:6, :].astype(jnp.float32),
            p_cat[6:7, :].astype(jnp.float32),
            p_cat[12:13, :].astype(jnp.float32),
            p_cat[13:14, :].astype(jnp.float32),
            p_cat[15:16, :].astype(jnp.float32),
            p_scl0,
            p_scl1,
        )
        # Reuse y_t_a[:, 0:128] as temp P output before merging cols 16..127 into gp_buf.
        y_t_a[:, 0:128] = _gemm_lhs_t_pallas(
            w_p_ref[...], x_gp_buf[0:k_p, :], use_bf16=use_bf16, prec=gemm_prec
        )
        for r0 in range(0, 256, 32):
            r1 = r0 + 32
            gp_buf[r0:r1, :] = jnp.where(
                col32 >= jnp.int32(16), y_t_a[r0:r1, 0:128], gp_buf[r0:r1, :]
            )

        e_scl_lo = scl_ref[0, 8:16, 0:128] if has_e else None
        e_scl_hi = scl_ref[0, 8:16, 128:256] if has_e else None

        def _pack_attr_game(g: int) -> None:
            vs_g = ra_meta_ref[pid, g, 0]
            e_p1 = ra_meta_ref[pid, g, 1]
            rk1 = ra_meta_ref[pid, g, 2]
            rk2 = ra_meta_ref[pid, g, 3]
            rk3 = ra_meta_ref[pid, g, 4]
            rk4 = ra_meta_ref[pid, g, 5]
            ok_pk = ra_meta_ref[pid, g, 6]
            for sc in range(s_chunks):
                c0 = sc * 128
                c1 = c0 + 128
                if s_chunks == 1:
                    ra_blk = g // 2
                    ra_c0 = (g % 2) * 128
                    raw16 = ra_ref[0, ra_blk, 0:16, ra_c0 : ra_c0 + 128].astype(jnp.int32)
                else:
                    raw16 = ra_ref[0, g, 0:16, c0:c1].astype(jnp.int32)
                r_lo = raw16[0:8, :]
                r_hi = raw16[8:16, :]
                pos_c = col1 + jnp.int32(c0)
                in_s = pos_c < jnp.int32(s_len)
                a0_c = jnp.clip(r_lo[0:1, :], jnp.int32(0), jnp.int32(34))
                a1_c = jnp.clip(r_lo[1:2, :], jnp.int32(0), jnp.int32(4))
                kv_c = (pos_c < vs_g).astype(jnp.int32)
                ep1_c = jnp.where(in_s, e_p1, jnp.int32(0))
                attr_out_ref[0, g, 0:8, c0:c1] = _pack_8_rows(
                    a0_c, a1_c, r_lo[2:3, :], r_lo[3:4, :], r_lo[4:5, :], r_lo[5:6, :], kv_c, ep1_c
                )
                a6_c = jnp.clip(r_lo[6:7, :], jnp.int32(0), jnp.int32(3))
                a7_c = jnp.clip(r_lo[7:8, :], jnp.int32(0), jnp.int32(3))
                a8_c = jnp.clip(r_hi[0:1, :], jnp.int32(0), jnp.int32(3))
                attr_out_ref[0, g, 8:16, c0:c1] = _pack_8_rows(
                    a6_c,
                    a7_c,
                    a8_c,
                    jnp.where(in_s, rk1, jnp.int32(0)),
                    jnp.where(in_s, rk2, jnp.int32(0)),
                    jnp.where(in_s, rk3, jnp.int32(0)),
                    jnp.where(in_s, rk4, jnp.int32(0)),
                    jnp.where(in_s, ok_pk, jnp.int32(0)),
                )

        idx_t_g0 = jnp.clip(col24 - jnp.int32(5), jnp.int32(0), jnp.int32(127))
        idx_t_g1 = jnp.clip(col24 + jnp.int32(34 - 5), jnp.int32(0), jnp.int32(127))

        def _build_pair_t(pair_idx: int) -> None:
            # Shift raw 24-row T block to final cols 5..38 (3 VREG vperms/game) & extract flags!
            tb = pair_idx // 2
            tc_c0 = (pair_idx % 2) * 128
            tc_raw_p = t_cat_ref[0, tb, 0:24, tc_c0 : tc_c0 + 128]
            for sub, idx_t in ((0, idx_t_g0), (1, idx_t_g1)):
                c0 = sub * 128
                tc_s = _vperm_axis1(tc_raw_p, idx_t)
                _fill_onehot_128(tc_s, _OH_FLDS_T, _OH_STR_T, 91, x_t_buf, c0)
                x_t_buf[_CAT_PAD_T:k_t, c0 : c0 + 128] = _pack_8_rows(
                    tc_s[2:3, :].astype(jnp.float32),
                    tc_s[3:4, :].astype(jnp.float32),
                    tc_s[7:8, :].astype(jnp.float32),
                    tc_s[8:9, :].astype(jnp.float32),
                    tc_s[16:17, :].astype(jnp.float32),
                    tc_s[17:18, :].astype(jnp.float32),
                    z1_f,
                    z1_f,
                )

        def _fill_e_half(ec_s: jax.Array, es_s: jax.Array, c0: int) -> None:
            _fill_onehot_128(ec_s, _OH_FLDS_E, _OH_STR_E, 193, x_e_buf, c0)
            x_e_buf[_CAT_PAD_E:k_e, c0 : c0 + 128] = _pack_8_rows(
                ec_s[3:4, :].astype(jnp.float32),
                ec_s[4:5, :].astype(jnp.float32),
                ec_s[5:6, :].astype(jnp.float32),
                ec_s[11:12, :].astype(jnp.float32),
                es_s,
                z1_f,
                z1_f,
                z1_f,
            )

        if s_chunks == 1:
            # 2a. Short sequence (E <= 89, s128 = 128): ping-pong pair p MXU || pair p-1 XLU(v_gp)!
            def _compute_pair_short(pair_idx: int, yt_dst: Any, ye_dst: Any) -> None:
                _build_pair_t(pair_idx)
                yt_dst[...] = _gemm_lhs_t_pallas(
                    w_t_ref[...], x_t_buf[...], use_bf16=use_bf16, prec=gemm_prec
                )
                if has_e:
                    assert e_scl_lo is not None and e_scl_hi is not None
                    for sub in (0, 1):
                        g = 2 * pair_idx + sub
                        e_blk = g // e_per_blk
                        eb2 = e_blk // 2
                        eh256 = e_blk % 2
                        ec_c0 = eh256 * 128
                        e_off = (g % e_per_blk) * e_slot
                        idx_e16 = jnp.clip(
                            jnp.int32(e_off - EPS_FIXED) + col16, jnp.int32(0), jnp.int32(127)
                        )
                        idx_e8 = jnp.clip(
                            jnp.int32(e_off - EPS_FIXED) + col8, jnp.int32(0), jnp.int32(127)
                        )
                        ec_s = _vperm_axis1(e_cat_ref[0, eb2, 0:16, ec_c0 : ec_c0 + 128], idx_e16)
                        es_blk = e_scl_lo if eh256 == 0 else e_scl_hi
                        es_s = _vperm_axis1(es_blk, idx_e8)[eb2 : eb2 + 1, :]
                        _fill_e_half(ec_s, es_s, sub * 128)
                    ye_dst[...] = _gemm_lhs_t_pallas(
                        w_e_ref[...], x_e_buf[...], use_bf16=use_bf16, prec=gemm_prec
                    )

            def _merge_store_short(pair_idx: int, yt_src: Any, ye_src: Any) -> None:
                for sub in (0, 1):
                    g = 2 * pair_idx + sub
                    c0 = sub * 128
                    c1 = c0 + 128
                    vs_g = ra_meta_ref[pid, g, 0]
                    m_valid0 = col32 < vs_g
                    idx_gp = jnp.where(
                        col32 == jnp.int32(0),
                        jnp.int32(g),
                        jnp.clip(jnp.int32(16 + 4 * g - 1) + col32, jnp.int32(0), jnp.int32(127)),
                    )
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        v_gp = _vperm_axis1(gp_buf[r0:r1, :], idx_gp)
                        v_fix = jnp.where(col32 < jnp.int32(5), v_gp, yt_src[r0:r1, c0:c1])
                        if has_e:
                            v_all = jnp.where(
                                col32 < jnp.int32(EPS_FIXED), v_fix, ye_src[r0:r1, c0:c1]
                            )
                        else:
                            v_all = v_fix
                        h0_out_ref[0, g, r0:r1, 0:128] = jnp.where(
                            m_valid0, v_all, jnp.float32(0.0)
                        )
                    _pack_attr_game(g)

            _compute_pair_short(0, y_t_a, y_e_a)
            for p_i in range(1, n_pairs):
                if (p_i & 1) == 1:
                    _compute_pair_short(p_i, y_t_b, y_e_b)
                    _merge_store_short(p_i - 1, y_t_a, y_e_a)
                else:
                    _compute_pair_short(p_i, y_t_a, y_e_a)
                    _merge_store_short(p_i - 1, y_t_b, y_e_b)
            if ((n_pairs - 1) & 1) == 0:
                _merge_store_short(n_pairs - 1, y_t_a, y_e_a)
            else:
                _merge_store_short(n_pairs - 1, y_t_b, y_e_b)
        else:
            # 2b. Long sequence (90 <= E <= 128, s128 = 256): each game's E fills [208, 256] directly!
            assert has_e and e_scl_lo is not None and e_scl_hi is not None
            idx_e0_16 = jnp.clip(col16 - jnp.int32(EPS_FIXED), jnp.int32(0), jnp.int32(127))
            idx_e0_8 = jnp.clip(col8 - jnp.int32(EPS_FIXED), jnp.int32(0), jnp.int32(127))
            idx_e1_16 = jnp.clip(col16 + jnp.int32(128 - EPS_FIXED), jnp.int32(0), jnp.int32(127))
            idx_e1_8 = jnp.clip(col8 + jnp.int32(128 - EPS_FIXED), jnp.int32(0), jnp.int32(127))

            for p_i in range(n_pairs):
                g0 = 2 * p_i
                g1 = g0 + 1
                _build_pair_t(p_i)
                y_t_a[...] = _gemm_lhs_t_pallas(
                    w_t_ref[...], x_t_buf[...], use_bf16=use_bf16, prec=gemm_prec
                )
                for eh256, ye_dst in ((0, y_e_a), (1, y_e_b)):
                    ec_c0 = eh256 * 128
                    ec_raw_g = e_cat_ref[0, p_i, 0:16, ec_c0 : ec_c0 + 128]
                    es_blk = e_scl_lo if eh256 == 0 else e_scl_hi
                    _fill_e_half(
                        _vperm_axis1(ec_raw_g, idx_e0_16),
                        _vperm_axis1(es_blk, idx_e0_8)[p_i : p_i + 1, :],
                        0,
                    )
                    _fill_e_half(
                        _vperm_axis1(ec_raw_g, idx_e1_16),
                        _vperm_axis1(es_blk, idx_e1_8)[p_i : p_i + 1, :],
                        128,
                    )
                    ye_dst[...] = _gemm_lhs_t_pallas(
                        w_e_ref[...], x_e_buf[...], use_bf16=use_bf16, prec=gemm_prec
                    )

                for sub, g_loc, ye_src in ((0, g0, y_e_a), (1, g1, y_e_b)):
                    c0 = sub * 128
                    c1 = c0 + 128
                    vs_g = ra_meta_ref[pid, g_loc, 0]
                    m_valid0 = col32 < vs_g
                    m_valid1 = (col32 + jnp.int32(128)) < vs_g
                    idx_gp = jnp.where(
                        col32 == jnp.int32(0),
                        jnp.int32(g_loc),
                        jnp.clip(
                            jnp.int32(16 + 4 * g_loc - 1) + col32, jnp.int32(0), jnp.int32(127)
                        ),
                    )
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        v_gp = _vperm_axis1(gp_buf[r0:r1, :], idx_gp)
                        v_fix = jnp.where(col32 < jnp.int32(5), v_gp, y_t_a[r0:r1, c0:c1])
                        v_all = jnp.where(col32 < jnp.int32(EPS_FIXED), v_fix, ye_src[r0:r1, 0:128])
                        h0_out_ref[0, g_loc, r0:r1, 0:128] = jnp.where(
                            m_valid0, v_all, jnp.float32(0.0)
                        )
                        h0_out_ref[0, g_loc, r0:r1, 128:256] = jnp.where(
                            m_valid1, ye_src[r0:r1, 128:256], jnp.float32(0.0)
                        )
                    _pack_attr_game(g_loc)

    scratch_shapes = (
        pltpu.VMEM((k_p, 128), jnp.float32),  # x_gp_buf (reused for G [0:k_g] and P [0:k_p])
        pltpu.VMEM((k_t, 256), jnp.float32),  # x_t_buf
        pltpu.VMEM((k_e, 256), jnp.float32),  # x_e_buf
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # gp_buf
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # y_t_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # y_e_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # y_t_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # y_e_b
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    h0_out, attr_out = pl.pallas_call(
        _kernel,
        name=f"eps_state_embed_e{e_max}_bg{bg}",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, bg, EPS_HIDDEN, s128), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles, bg, 16, s128), jnp.int32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((1, 24, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, n_t_256, 24, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, n_e_256, 16, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, n_scl_rows, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, n_ra_256, 16, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((k_g, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((k_p, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((k_t, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((k_e, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((1, bg, EPS_HIDDEN, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, bg, 16, s128), lambda i: (i, 0, 0, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=32,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        gp_cat_256,
        t_cat_256,
        e_cat_256,
        scl_256,
        ra_i16_256,
        w_g_t,
        w_p_t,
        w_t_t,
        w_e_t,
        ra_meta_smem,
    )
    return h0_out.reshape(b_pad, EPS_HIDDEN, s128), attr_out.reshape(b_pad, 16, s128)
