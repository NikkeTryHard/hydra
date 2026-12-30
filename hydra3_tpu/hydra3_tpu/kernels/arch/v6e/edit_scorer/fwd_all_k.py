from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _HEAD_CH_PAD,
    _HEAD_CH_PAD_QB4,
    _SB_PER_TILE_K,
    _SHARED_PAD,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.decode import (
    _decode_all_k_compact,
    _expand_all_k_subblock,
)


def _silu_l1_fwd_sb_64(
    a_ref,
    a_slot: int | None,
    h1_ref,
    r0: int,
    *,
    W: int,
    mat_dtype: Any,
    overwrite_a_with_dsilu: bool = False,
) -> None:
    """Zero-spill `(64, 128)` Layer-1 SiLU Fwd across one 256-row sub-block (`<= 24` VREGs).

    When `overwrite_a_with_dsilu=True` (Bwd remat), reuses `sig_a` immediately to overwrite
    `a_ref` in-place with `dsilu(a)` — cutting Bwd Layer-1 SFU `exp`/`div` ops to ZERO!
    """
    for q in range(0, 256, 64):
        r_dst = r0 + q
        for c in range(0, W, 128):
            a_qc = (
                a_ref[a_slot, q : q + 64, c : c + 128]
                if a_slot is not None
                else a_ref[r_dst : r_dst + 64, c : c + 128]
            )
            if overwrite_a_with_dsilu:
                sig_a = jax.nn.sigmoid(a_qc)
                h1_ref[r_dst : r_dst + 64, c : c + 128] = (a_qc * sig_a).astype(mat_dtype)
                a_ref[r_dst : r_dst + 64, c : c + 128] = sig_a * (1.0 + a_qc * (1.0 - sig_a))
            else:
                h1_ref[r_dst : r_dst + 64, c : c + 128] = jax.nn.silu(a_qc).astype(mat_dtype)


def _silu_l2_fwd_all_64(
    mid_ref,
    h1_ref,
    bmid_ref,
    h2_ref,
    *,
    N: int,
    W: int,
    mat_dtype: Any,
    h2_col_offset: int = 0,
    dsilu_out_ref: Any = None,
    r_step: int = 64,
) -> None:
    """Zero-spill `(r_step<=64, 128)` Layer-2 Residual + Bias + SiLU Fwd (`c` outer -> `bm_c` = 1 VREG).

    When `dsilu_out_ref` is provided (Bwd remat), caches `dsilu(v)` directly into the already-
    allocated `dh1_mm_buf` — eliminating all `exp`/`div` and `v` recomputation in Layer-2 Bwd!
    """
    assert N % r_step == 0 and r_step % 8 == 0
    n_sub8 = r_step // 8
    for c in range(0, W, 128):
        bm_c = bmid_ref[:, c : c + 128][None, :, :]
        c_dst = h2_col_offset + c
        for r in range(0, N, r_step):
            mm_c = mid_ref[r : r + r_step, c : c + 128].astype(jnp.float32)
            h1_c = h1_ref[r : r + r_step, c : c + 128].astype(jnp.float32)
            v_c = ((mm_c + h1_c).reshape(n_sub8, 8, 128) + bm_c).reshape(r_step, 128)
            if dsilu_out_ref is not None:
                sig_v = jax.nn.sigmoid(v_c)
                h2_ref[r : r + r_step, c_dst : c_dst + 128] = (v_c * sig_v).astype(mat_dtype)
                dsilu_out_ref[r : r + r_step, c : c + 128] = sig_v * (1.0 + v_c * (1.0 - sig_v))
            else:
                h2_ref[r : r + r_step, c_dst : c_dst + 128] = jax.nn.silu(v_c).astype(mat_dtype)


def _silu_l2_bwd_cached_64(
    dv_f_ref,
    dsilu_v_ref,
    dv_m_ref,
    dbmid_acc,
    *,
    N: int,
    W: int,
    mat_dtype: Any,
    r_step: int = 64,
) -> None:
    """Zero-spill, zero-SFU `(r_step<=64, 128)` Layer-2 SiLU Bwd using cached `dsilu(v)` (`<= 17` VREGs, 1 RMW/tile!)."""
    assert N % r_step == 0 and r_step % 8 == 0
    n_sub8 = r_step // 8
    for c in range(0, W, 128):
        db_c = jnp.zeros((8, 128), dtype=jnp.float32)
        for r in range(0, N, r_step):
            dv_c = dv_f_ref[r : r + r_step, c : c + 128] * dsilu_v_ref[r : r + r_step, c : c + 128]
            dv_f_ref[r : r + r_step, c : c + 128] = dv_c
            dv_m_ref[r : r + r_step, c : c + 128] = dv_c.astype(mat_dtype)
            db_c = db_c + jnp.sum(dv_c.reshape(n_sub8, 8, 128), axis=0)
        dbmid_acc[:, c : c + 128] = dbmid_acc[:, c : c + 128] + db_c


def _silu_l1_bwd_cached_sb_64(
    dh1_mm_ref,
    dv_f_ref,
    dsilu_a_ref,
    da_ref,
    r0: int,
    *,
    W: int,
    mat_dtype: Any,
) -> None:
    """Zero-spill, zero-SFU `(64, 128)` Layer-1 residual-skip + SiLU Bwd using cached `dsilu(a)` (`<= 16` VREGs)."""
    for q in range(0, 256, 64):
        r_abs = r0 + q
        for c in range(0, W, 128):
            dh1_c = (
                dh1_mm_ref[r_abs : r_abs + 64, c : c + 128]
                + dv_f_ref[r_abs : r_abs + 64, c : c + 128]
            )
            da_c = dh1_c * dsilu_a_ref[r_abs : r_abs + 64, c : c + 128]
            da_ref[r_abs : r_abs + 64, c : c + 128] = da_c.astype(mat_dtype)


def _edit_scorer_all_k_fwd_pallas(
    tiles_pad: jax.Array,  # [n_tiles, n_sb*256, W] mat_dtype
    seats_pad: jax.Array,  # [n_tiles, n_sb*32, W] mat_dtype
    glob_pad: jax.Array,  # [n_tiles, n_sb*8, W] mat_dtype
    desc_w4: jax.Array,  # [n_tiles, 4, 2*n_sb, 128] u32
    w_tpe: jax.Array,  # [2*W, W] mat_dtype (stacked [w_tp; w_te])
    w_seat: jax.Array,  # [W, W] mat_dtype
    w_glob: jax.Array,  # [W, W] mat_dtype
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_40: jax.Array,  # [40, W] mat_dtype
    w_head_8: jax.Array,  # [head_ch_pad, W] mat_dtype (8 default, 24 for qboost4)
    *,
    n_sb: int = _SB_PER_TILE_K,
    fp32_matmul: bool = False,
    interpret: bool = False,
    hero_pad: jax.Array | None = None,  # [n_tiles, n_sb*8, W] mat_dtype (v7.3)
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, n_sb*256, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
    head_ch_pad: int = _HEAD_CH_PAD,
) -> jax.Array:
    n_tiles, N, W = tiles_pad.shape
    assert N == n_sb * 256, f"Expected N={n_sb * 256}, got {N}"
    assert head_ch_pad in (_HEAD_CH_PAD, _HEAD_CH_PAD_QB4), (
        f"Expected head_ch_pad in ({_HEAD_CH_PAD}, {_HEAD_CH_PAD_QB4}), got {head_ch_pad}"
    )
    assert w_head_8.shape == (head_ch_pad, W), (
        f"w_head shape {w_head_8.shape} != {(head_ch_pad, W)}"
    )
    has_v73 = hero_pad is not None
    r_desc = 2 * n_sb
    n_seats = n_sb * 32
    n_glob = n_sb * 8
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    # Defensive mat_dtype enforcement: guarantees ZERO mixed F32 x BF16 tpu.matmul even on direct calls!
    w_tpe = w_tpe.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_40 = shared_40.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert cand_feat_pad is not None and w_hero is not None and w_cf_t is not None
        hero_pad = hero_pad.astype(mat_dtype)
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _fwd_kernel(*refs):
        idx = 0
        tiles_ref = refs[idx]
        idx += 1
        seats_ref = refs[idx]
        idx += 1
        glob_ref = refs[idx]
        idx += 1
        hero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        desc_ref = refs[idx]
        idx += 1
        wtpe_ref = refs[idx]
        idx += 1
        wseat_ref = refs[idx]
        idx += 1
        wglob_ref = refs[idx]
        idx += 1
        whero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1
        out_ref = refs[idx]
        idx += 1
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        mpri_sub = refs[idx]
        idx += 1
        med_sub = refs[idx]
        idx += 1
        msh_sub = refs[idx]
        idx += 1
        s128_buf = refs[idx]
        idx += 1
        tpe_buf = refs[idx]
        idx += 1
        sp_buf = refs[idx]
        idx += 1
        gp_buf = refs[idx]
        idx += 1
        hp_buf = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        a_sub_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]

        # 1. Fused [N, W] @ [2*W, W]^T tile projection (100% MXU width fill!) || 1-shot compact decode
        tpe_buf[...] = lax.dot_general(
            tiles_ref[...], wtpe_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _decode_all_k_compact(desc_ref, meta_buf, n_sb=n_sb, include_chi_geom=has_v73)
        sp_buf[...] = lax.dot_general(
            seats_ref[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        gp_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            hp_buf[...] = lax.dot_general(
                hero_ref[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        # Pre-populate invariant rows of ping-pong s128_buf ([0:40]=shared, [80/88:128]=0) ONCE per tile
        sh40 = sh_ref[...]
        z_off = _SHARED_PAD + (48 if has_v73 else 40)
        z_tail = jnp.zeros((128 - z_off, W), dtype=mat_dtype)
        for slot_i in range(2):
            s128_buf[slot_i, 0:_SHARED_PAD, :] = sh40
            s128_buf[slot_i, z_off:128, :] = z_tail

        # 2. Software-pipelined Python-unrolled sub-blocks (ZERO scf.for fences, 100% VPU/XLU || MXU!)
        meta_fb_8 = meta_buf[0, 0:8, :]
        meta_cnt_8 = meta_buf[1, 0:8, :]
        meta_idx_8 = meta_buf[2, 0:8, :]
        _expand_all_k_subblock(
            meta_fb_8,
            meta_cnt_8,
            meta_idx_8,
            0,
            tr_buf,
            0,
            mpri_sub,
            med_sub,
            msh_sub,
            0,
            mat_dtype=mat_dtype,
            has_v73=has_v73,
        )

        for s in range(n_sb):
            slot = s & 1
            r0 = s * 256
            s128_buf[slot, _SHARED_PAD : _SHARED_PAD + 32, :] = sp_buf[s * 32 : s * 32 + 32, :]
            s128_buf[slot, _SHARED_PAD + 32 : _SHARED_PAD + 40, :] = gp_buf[s * 8 : s * 8 + 8, :]
            if has_v73:
                s128_buf[slot, _SHARED_PAD + 40 : _SHARED_PAD + 48, :] = hp_buf[
                    s * 8 : s * 8 + 8, :
                ]

            a_s = lax.dot_general(
                mpri_sub[slot, :, :],
                tpe_buf[r0 : r0 + 256, 0:W],
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )
            a_s = a_s + lax.dot_general(
                med_sub[slot, :, :],
                tpe_buf[r0 : r0 + 256, W : 2 * W],
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )
            a_s = a_s + lax.dot_general(
                msh_sub[slot, :, :], s128_buf[slot, :, :], (((1,), (0,)), ((), ())), **dot_kw
            )
            if has_v73:
                a_s = a_s + lax.dot_general(
                    cf_ref[r0 : r0 + 256, :],
                    wcf_t_ref[...],
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
            a_sub_buf[slot, :, :] = a_s

            # Overlap sub-block s+1 selector expansion (XLU/VPU) with sub-block s MXU matmuls!
            if s + 1 < n_sb:
                ns = s + 1
                if ns == 4:
                    meta_fb_8 = meta_buf[0, 8:16, :]
                    meta_cnt_8 = meta_buf[1, 8:16, :]
                    meta_idx_8 = meta_buf[2, 8:16, :]
                ns_slot = ns & 1
                _expand_all_k_subblock(
                    meta_fb_8,
                    meta_cnt_8,
                    meta_idx_8,
                    ns & 3,
                    tr_buf,
                    ns_slot,
                    mpri_sub,
                    med_sub,
                    msh_sub,
                    ns_slot,
                    mat_dtype=mat_dtype,
                    has_v73=has_v73,
                )

            _silu_l1_fwd_sb_64(a_sub_buf, slot, h1_buf, r0, W=W, mat_dtype=mat_dtype)

        # 3. Batched Layer-2 MLP (reuses dead tpe_buf[:, 0:W] for mid and tpe_buf[:, W:2*W] for h2!)
        tpe_buf[:, 0:W] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_all_64(
            tpe_buf, h1_buf, bmid_ref, tpe_buf, N=N, W=W, mat_dtype=mat_dtype, h2_col_offset=W
        )

        # 4. Head Projection: pure mat_dtype [8, W] @ [N, W]^T -> [8, N] f32
        whead_v = whead_ref[...].astype(mat_dtype)
        out_ref[...] = lax.dot_general(
            whead_v, tpe_buf[:, W : 2 * W], (((1,), (1,)), ((), ())), **dot_kw
        )

    in_specs: list[Any] = [
        pl.BlockSpec((None, N, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_seats, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)),
    ]
    in_args: list[Any] = [tiles_pad, seats_pad, glob_pad]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)))
        in_specs.append(pl.BlockSpec((None, N, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.extend([hero_pad, cand_feat_pad])
    in_specs.extend(
        [
            pl.BlockSpec((None, 4, r_desc, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([desc_w4, w_tpe, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((head_ch_pad, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_40, w_head_8])

    scratch_list: list[Any] = [
        pltpu.VMEM((3, r_desc, 128), jnp.uint32),  # meta_buf (12-24 KiB)
        pltpu.VMEM((2, 3, 128, 128), jnp.uint32),  # tr_buf (0.375 MiB ping-pong)
        pltpu.VMEM((2, 256, 256), mat_dtype),  # mpri_sub (0.25 MiB ping-pong)
        pltpu.VMEM((2, 256, 256), mat_dtype),  # med_sub (0.25 MiB ping-pong)
        pltpu.VMEM((2, 256, 128), mat_dtype),  # msh_sub (0.125 MiB ping-pong)
        pltpu.VMEM((2, 128, W), mat_dtype),  # s128_buf (0.19 MiB ping-pong)
        pltpu.VMEM((N, 2 * W), mat_dtype),  # tpe_buf -> reused for [mid | h2]!
        pltpu.VMEM((n_seats, W), mat_dtype),  # sp_buf
        pltpu.VMEM((n_glob, W), mat_dtype),  # gp_buf
    ]
    if has_v73:
        scratch_list.append(pltpu.VMEM((n_glob, W), mat_dtype))  # hp_buf
    scratch_list.extend(
        [
            pltpu.VMEM((2, 256, W), jnp.float32),  # a_sub_buf (0.75 MiB ping-pong)
            pltpu.VMEM((N, W), mat_dtype),  # h1_buf
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    k_name = (
        "edit_scorer_all_k_vmem_fwd"
        if head_ch_pad == _HEAD_CH_PAD
        else "edit_scorer_all_k_qb4_vmem_fwd"
    )
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, head_ch_pad, N), jnp.float32),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, head_ch_pad, N), lambda bi: (bi, 0, 0)),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name=k_name,
    )(*in_args)
