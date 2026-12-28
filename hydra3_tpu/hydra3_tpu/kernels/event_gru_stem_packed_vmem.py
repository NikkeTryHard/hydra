"""Wave-148D (Option 2C): Single-Kernel Fused Event-GRU + Bit-Packed Stem + RMSNorm + 3-Game Pack.

Eliminates 100% of the `[B, 40, W]` `eg_40` HBM round-trip between `event_gru_fused_vmem` and
`stem_pack_3g_packed_vmem` by fusing:
- Phase 1 (FWD) / Phase 3 (BWD): Dual-256 (`bt=512 = 256A + 256B`) Ping-Pong Event-GRU with
  Sliding-Window Reverse Conv Remat and exact `tile_max_len` early-exit.
- Phase 2 (FWD) / Phase 1 (BWD): 2-slot HBM-streamed 24-game (`8`-SB) loop combining Event-GRU
  3-game scatter (`t_chunks` early-exit), Wave-147A feature-major 4-game `TokPubPacked` unpacking,
  full-width `(960, 128)/(960, 256)` Stem + `w_out_proj` MXU GEMMs, RMSNorm, and contiguous
  3-game super-block (`r0_sb [n_sb, 128, W]`) packing directly in VMEM.

Exact `bt=512` vs 3-game SB boundary handling (`512 % 3 == 2`):
- FWD (`dimension_semantics=("arbitrary",)`): maintains a `40 KiB` (`carry_r0 [2, 40, W]` bf16)
  persistent VMEM carry buffer across tiles `bi = 0..n_b-1`, emitting contiguous 8-SB chunks
  for all 3 phases (`bi % 3 in {0, 1, 2}`), plus the final partial SB and `align_sb` tail zeros.
- BWD (`dimension_semantics=("arbitrary",)`): reads `dr0_sb [n_sb, 128, W]` directly from HBM
  in 2-slot ping-pong `dr0_stage [2, 9, 128, W]` (`8` SBs on `phase == 0`, `9` SBs on `phase != 0`,
  zero carry buffer), slicing each tile's exact owned game rows.

Target physical VMEM (`bt=512, T=72, W=256`):
- FWD Rollout `~26.2 MiB`, FWD Train `~35.2 MiB`, BWD `~52.2 MiB` (all well inside `92 MiB`).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import SEQ_LEN, V72ModelConfig
from . import make_tpu_compiler_params, pl, pltpu
from .event_gru_vmem import (
    _EMB_ROWS,
    _SEQ_PAD,
    _SUPPORTED_T_TOTALS,
    _T_CHUNK,
    _T_TOTAL,
    _apply_retro_obs_3g,
    _build_3g_scatter_tables,
    _build_a_both_3g_T_into,
    _build_oh128_unpack_tables,
    _gru_fused_bwd_vpu_cohort,
    _gru_fused_fwd_vpu_cohort,
    _lp_kw,
    _pack_scatter_meta_n,
    _resolve_interpret_arg,
    _scatter_ab_rows,
    _sum_v,
    _t_chunks_24,
    _tile_max_len_i32,
    _unpack_oh128_chunk_into,
    _zero_2d_tiled,
    compute_next_info,
)
from .stem_pack_3g_packed_vmem import (
    _PACKED_FEAT_LUT_U32_NP,
    PACKED_FEAT_LUT_ROWS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    _apply_dama_4g_to_feat_buf,
    _apply_dama_tail_to_feat_buf,
    _as_u16_tokens,
    _extract_w07_pair4g,
    _log_bytes,
    _phys_bytes,
    _roll,
    _unpack_128_rows_to_feat_buf,
)

_BT_DUAL256: int = 512
_HALF_BT: int = 256
_N_24: int = _BT_DUAL256 // 24  # 21
_B_TAIL: int = _N_24 * 24  # 504
_N_TAIL: int = _BT_DUAL256 - _B_TAIL  # 8
_ROWS_24: int = 24 * _SEQ_PAD  # 960 (= 15 * 64)
_VMEM_SUPPORT_MAX_MIB: float = 78.0
_SUPPORTED_K_PUB: tuple[int, ...] = (112, 128)


def estimate_event_gru_stem_packed_vmem_mib(
    *,
    W: int,
    t_total: int = _T_TOTAL,
    emit_h_all: bool = False,
    is_bwd: bool = False,
    has_priv: bool = False,
    k_priv: int = 16,
    has_ext: bool = False,
    k_ext: int = 16,
    retro_residual: bool = False,
    fp32_matmul: bool = False,
) -> dict[str, float]:
    """Compute exact logical & `(8, 128)`-tiled physical VMEM footprint in MiB (inside 92 MiB)."""
    bt = _BT_DUAL256
    half_bt = _HALF_BT
    ab_rows = _scatter_ab_rows(t_total)
    mat_eb = 4 if fp32_matmul else 2

    # Double-buffered BlockSpec I/O (tile-varying along grid dim)
    io_specs: list[tuple[tuple[int, ...], int]] = [
        ((bt, 128), 4),  # ev_ref u32
        ((bt, 128), 4),  # lens_ref i32
    ]
    if (not is_bwd) and emit_h_all:
        io_specs.append(((t_total, bt, 128), mat_eb))  # h_all_out_ref

    # Static 1x BlockSpec weights & LUT tables (grid-invariant lambda bi: (0, ...))
    static_specs: list[tuple[tuple[int, ...], int]] = [
        ((128, 128), mat_eb),  # emb_ref
        ((5, 8, 128), 4),  # dw1w_ref
        ((8, 128), 4),  # dw1b_ref
        ((5, 8, 128), 4),  # dw2w_ref
        ((8, 128), 4),  # dw2b_ref
        ((128, 384), mat_eb),  # wx_ref
        ((128, 384), mat_eb),  # wh_ref
        ((8, 384), 4),  # bx_ref
        ((8, 384), 4),  # bh_ref
        ((W, 256), mat_eb),  # wout_ref
        ((128, W), 2),  # w_pub_t bf16
        ((_SEQ_PAD, W), 2),  # pos_40 bf16
        ((8, W), 2),  # gam_8 bf16
        ((PACKED_FEAT_LUT_ROWS, 128), 4),  # lut_feat_u32
    ]
    if retro_residual:
        static_specs.append(((8, 128), 4))  # retro_alpha_ref
        static_specs.append(((8, W), 4))  # w_censor_ref
    if has_priv:
        static_specs.append(((k_priv, W), 2))
    if has_ext:
        static_specs.append(((k_ext, W), 2))

    # 1x VMEM scratch buffers
    scratch_specs: list[tuple[tuple[int, ...], int]] = [
        # Shared packed-stem unpack + streaming staging buffers
        ((2, 24, TOK_TILE_U32_COLS), 4),  # tile_stage u32
        ((2, 24, TOK_META_ROWS, 128), 2),  # meta_stage bf16
        ((128, 128), 4),  # s2_tr_buf u32
        ((128, 128), 2),  # feat_buf bf16
        ((64, 128), 2),  # tail_bf_buf bf16
        ((6 * 128, 128), 2),  # rows32_buf bf16
        ((24, 128), 4),  # s2_pad_buf u32
        ((_ROWS_24, 128), 2),  # tok_24_buf bf16
        ((_ROWS_24, W), 2),  # pre_24_buf bf16
        ((_ROWS_24, W), 2),  # aux_24_buf bf16 (eg_proj / dr0_24)
    ]
    if has_priv:
        scratch_specs.append(((2, 24, SEQ_LEN, k_priv), 2))  # priv_stage
        scratch_specs.append(((_ROWS_24, k_priv), 2))  # priv_24_buf
    if has_ext:
        scratch_specs.append(((2, 24, SEQ_LEN, k_ext), 2))  # ext_stage
        scratch_specs.append(((_ROWS_24, k_ext), 2))  # ext_24_buf

    if not is_bwd:
        scratch_specs.extend(
            [
                ((128, bt), 4),  # ev_tb_buf
                ((_T_CHUNK * half_bt, 128), mat_eb),  # oh128_chunk_buf
                ((_T_CHUNK * half_bt, 128), 4),  # x0_chunk_buf
                ((_T_CHUNK, 32, 128), 4),  # c1_stripe_buf
                ((4, bt, 128), 4),  # x0_hist
                ((4, bt, 128), 4),  # c1_hist
                ((half_bt, 128), 4),  # h_carry_a
                ((half_bt, 128), 4),  # h_carry_b
                ((half_bt, 128), mat_eb),  # h_cur_m_a
                ((half_bt, 128), mat_eb),  # h_cur_m_b
                ((_T_CHUNK * half_bt, 128), mat_eb),  # c2_chunk_buf
                ((_T_CHUNK * half_bt, 384), 4),  # xg_a_buf
                ((_T_CHUNK * half_bt, 384), 4),  # xg_b_buf
                ((half_bt, 384), 4),  # u_a_buf
                ((half_bt, 384), 4),  # u_b_buf
                ((24, t_total, 128), mat_eb),  # h_stage
                ((2, ab_rows, 256), mat_eb),  # ab_buf
                ((2, ab_rows, 128), mat_eb),  # hp_buf
                ((_ROWS_24, 256), mat_eb),  # eg24_buf
                ((2, 8, 128, W), 2),  # r0_stage bf16
                ((2, _SEQ_PAD, W), 2),  # carry_r0 bf16
            ]
        )
        if not emit_h_all:
            scratch_specs.append(((t_total, bt, 128), mat_eb))  # h_buf
    else:
        scratch_specs.extend(
            [
                # Global Event-GRU + Stem gradient accumulators
                ((128, 128), 4),  # demb_acc
                ((5, 8, 128), 4),  # ddw1w_acc
                ((8, 128), 4),  # ddw1b_acc
                ((5, 8, 128), 4),  # ddw2w_acc
                ((8, 128), 4),  # ddw2b_acc
                ((128, 384), 4),  # dwx_acc
                ((128, 384), 4),  # dwh_acc
                ((8, 384), 4),  # dbx_acc
                ((8, 384), 4),  # dbh_acc
                ((W, 256), 4),  # dwout_acc
                ((4, 8, 128), 4),  # db4_acc
                ((W, 128), 4),  # dw_pub_acc
                ((_SEQ_PAD, W), 4),  # dpos_40_acc
                ((8, W), 4),  # dgam_8_acc
                # Per-tile Event-GRU BWD working buffers + dr0_stage
                ((128, bt), 4),  # ev_tb_buf
                ((t_total, bt, 128), mat_eb),  # h_tile_buf
                ((t_total, bt, 128), mat_eb),  # dh_buf
                ((2, _T_CHUNK * bt, 128), mat_eb),  # oh128_win
                ((2, _T_CHUNK * bt, 128), 4),  # x0_win
                ((_T_CHUNK, bt, 128), mat_eb),  # p1_chunk
                ((_T_CHUNK, bt, 128), mat_eb),  # p2_chunk
                ((4, bt, 128), 4),  # hist_a
                ((4, bt, 128), 4),  # hist_b
                ((half_bt, 128), 4),  # dh_z_a
                ((half_bt, 128), 4),  # dh_z_b
                ((half_bt, 128), 4),  # dh_u_a
                ((half_bt, 128), 4),  # dh_u_b
                ((_T_CHUNK * half_bt, 128), mat_eb),  # hprev_a
                ((_T_CHUNK * half_bt, 128), mat_eb),  # hprev_b
                ((_T_CHUNK * half_bt, 384), mat_eb),  # dpreh_a
                ((_T_CHUNK * half_bt, 384), mat_eb),  # dpreh_b
                ((_T_CHUNK * half_bt, 128), mat_eb),  # c2_a
                ((_T_CHUNK * half_bt, 128), mat_eb),  # c2_b
                ((_T_CHUNK * half_bt, 384), mat_eb),  # dprex_a
                ((_T_CHUNK * half_bt, 384), mat_eb),  # dprex_b
                ((4 * half_bt, 384), 4),  # xg_a_buf
                ((4 * half_bt, 384), 4),  # xg_b_buf
                ((4 * half_bt, 384), 4),  # u_a_buf
                ((4 * half_bt, 384), 4),  # u_b_buf
                ((_T_CHUNK * half_bt, 128), 4),  # dc2_buf
                ((_T_CHUNK + 4, 32, 128), 4),  # stripe_a
                ((_T_CHUNK + 4, 32, 128), 4),  # stripe_b
                ((384, 128), mat_eb),  # wh_t_buf
                ((384, 128), mat_eb),  # wx_t_buf
                ((24, t_total, 128), mat_eb),  # h_stage
                ((24, t_total, 128), mat_eb),  # dh_stage
                ((2, ab_rows, 256), mat_eb),  # ab_buf
                ((2, ab_rows, 128), mat_eb),  # hp_buf
                ((2, 256, 128), mat_eb),  # dtok_buf
                ((_ROWS_24, 256), mat_eb),  # eg24_buf
                ((_ROWS_24, 256), mat_eb),  # deg24_buf
                ((2, 9, 128, W), 2),  # dr0_stage bf16
            ]
        )
        if has_priv:
            scratch_specs.append(((W, k_priv), 4))  # dw_priv_acc
        if has_ext:
            scratch_specs.append(((W, k_ext), 4))  # dw_ext_acc
        if retro_residual:
            scratch_specs.extend(
                [
                    ((8, 128), 4),  # dalpha_acc
                    ((8, W), 4),  # dw_censor_acc
                    ((2, ab_rows, 128), mat_eb),  # ab_retro_buf
                ]
            )

    mib = float(1024 * 1024)
    io_phys = 2 * sum(_phys_bytes(sh, eb) for sh, eb in io_specs)
    io_log = 2 * sum(_log_bytes(sh, eb) for sh, eb in io_specs)
    st_phys = sum(_phys_bytes(sh, eb) for sh, eb in static_specs)
    st_log = sum(_log_bytes(sh, eb) for sh, eb in static_specs)
    sc_phys = sum(_phys_bytes(sh, eb) for sh, eb in scratch_specs)
    sc_log = sum(_log_bytes(sh, eb) for sh, eb in scratch_specs)
    tot_phys = (io_phys + st_phys + sc_phys) / mib
    tot_log = (io_log + st_log + sc_log) / mib
    return {
        "io_2x_mib": io_phys / mib,
        "static_1x_mib": st_phys / mib,
        "scratch_1x_mib": sc_phys / mib,
        "total_logical_mib": tot_log,
        "total_physical_mib": tot_phys,
        "total_mib": tot_phys,
    }


def supports_event_gru_stem_packed(
    *,
    B: int,
    W: int,
    t_total: int = _T_TOTAL,
    k_pub: int = 128,
    has_priv: bool = False,
    k_priv: int = 16,
    has_ext: bool = False,
    k_ext: int = 16,
    align_sb: int | None = None,
    retro_residual: bool = False,
    fp32_matmul: bool = False,
    vmem_max_mib: float = _VMEM_SUPPORT_MAX_MIB,
) -> bool:
    """Return True iff Option 2C fused Event-GRU + Packed-Stem is legal and within VMEM budget."""
    if fp32_matmul:
        return False
    if B < _BT_DUAL256 or (B % _BT_DUAL256) != 0:
        return False
    if W < 128 or (W % 128) != 0:
        return False
    if int(t_total) not in _SUPPORTED_T_TOTALS:
        return False
    if int(k_pub) not in _SUPPORTED_K_PUB:
        return False
    if has_priv and int(k_priv) <= 0:
        return False
    if has_ext and int(k_ext) <= 0:
        return False
    align_eff = 8 if align_sb is None else int(align_sb)
    if align_eff < 1:
        return False
    bwd_mib = estimate_event_gru_stem_packed_vmem_mib(
        W=W,
        t_total=int(t_total),
        is_bwd=True,
        has_priv=has_priv,
        k_priv=int(k_priv) if has_priv else 0,
        has_ext=has_ext,
        k_ext=int(k_ext) if has_ext else 0,
        retro_residual=retro_residual,
        fp32_matmul=False,
    )["total_physical_mib"]
    if bwd_mib > vmem_max_mib:
        return False
    fwd_mib = estimate_event_gru_stem_packed_vmem_mib(
        W=W,
        t_total=int(t_total),
        emit_h_all=True,
        is_bwd=False,
        has_priv=has_priv,
        k_priv=int(k_priv) if has_priv else 0,
        has_ext=has_ext,
        k_ext=int(k_ext) if has_ext else 0,
        retro_residual=retro_residual,
        fp32_matmul=False,
    )["total_physical_mib"]
    return bool(fwd_mib <= vmem_max_mib)


def _tile_info_smem(lens_128: jax.Array, *, n_b: int, bt: int, t_total: int) -> jax.Array:
    """Build `[3, n_b]` int32 SMEM table: `(tile_max_len, phase = bi % 3, sb_base = (bi*bt)//3)`."""
    max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)
    bi_arr = lax.iota(jnp.int32, n_b)
    phase = bi_arr % jnp.int32(3)
    sb_base = (bi_arr * jnp.int32(bt)) // jnp.int32(3)
    return jnp.stack([max_len, phase, sb_base], axis=0)


def _unpack_packed_n_to_tok40(
    tile_stage: Any,
    meta_stage: Any,
    priv_stage: Any,
    ext_stage: Any,
    slot: Any,
    tok_24_buf: Any,
    priv_24_buf: Any,
    ext_24_buf: Any,
    s2_tr_buf: Any,
    feat_buf: Any,
    tail_bf_buf: Any,
    rows32_buf: Any,
    s2_pad_buf: Any,
    lut_r: Any,
    *,
    n_g: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    has_priv: bool,
    has_ext: bool,
    s3_zero_suited_green: bool,
) -> None:
    """Unpack `n_g` (`24` or `8`) bit-packed games from `*_stage[slot]` into `[n_g*40, ...]` VMEM.

    Reuses Wave-147A's exact feature-major 4-game unpacker (`_extract_w07_pair4g`,
    `_unpack_128_rows_to_feat_buf`, `_apply_dama_4g_to_feat_buf`, `_apply_dama_tail_to_feat_buf`)
    with zero duplicated bitfield math. Row 39 of every 40-row game slot is zero-padded.
    """
    assert n_g in (24, 8), f"n_g must be 24 or 8, got {n_g}"
    u32 = jnp.uint32

    # 1. S2 transpose once for all n_g games.
    s2_pad = tile_stage[slot, 0:n_g, 256:384]
    s2_pad_buf[0:n_g, :] = s2_pad
    s2_128 = jnp.concatenate([s2_pad, jnp.zeros((128 - n_g, 128), dtype=jnp.uint32)], axis=0)
    s2_tr_buf[...] = jnp.swapaxes(s2_128, 0, 1)

    r24 = lax.broadcasted_iota(jnp.int32, (24, 128), 0)
    dense_tr = jnp.where(r24 < 17, s2_tr_buf[104:128, :], u32(0))
    has_dense_bg_1x128 = jnp.sum((dense_tr != u32(0)).astype(jnp.int32), axis=0, keepdims=True)
    c_s2 = lax.broadcasted_iota(jnp.int32, (n_g, 128), 1)
    is_dama_s2 = ((c_s2 >= 16) & (c_s2 < 96)) | ((c_s2 >= 104) & (c_s2 < 121))
    tile_has_dama = jnp.any(jnp.where(is_dama_s2, s2_pad != u32(0), False))

    # 2. Unpack rows 32..33 for all n_g games simultaneously -> 1 BF16 transpose.
    s2_lo8 = s2_tr_buf[0:8, :]
    s2_hi8 = s2_tr_buf[8:16, :]
    s2_lo8_r32 = _roll(s2_lo8, 32, 1)
    s2_hi8_r32 = _roll(s2_hi8, 32, 1)
    c1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    in_32 = c1 < 32
    w_tail_list: list[jax.Array] = []
    for sb_blk, sb_r32 in ((s2_lo8, s2_lo8_r32), (s2_hi8, s2_hi8_r32)):
        for wk in range(4):
            w_r32 = sb_blk[2 * wk : 2 * wk + 1, :]
            w_r33 = sb_r32[2 * wk + 1 : 2 * wk + 2, :]
            w_tail_list.append(jnp.where(in_32, w_r32, w_r33))
    inv_du_n = lax.bitcast_convert_type(s2_tr_buf[100:101, :], jnp.float32)
    inv_du_tail = jnp.where(in_32, inv_du_n, _roll(inv_du_n, 32, 1))
    _unpack_128_rows_to_feat_buf(
        tuple(w_tail_list), inv_du_tail, in_32, lut_r, feat_buf, k_pub=k_pub
    )
    if k_pub >= 128:

        @pl.when(tile_has_dama)
        def _dama_tail():
            _apply_dama_tail_to_feat_buf(s2_tr_buf, feat_buf, has_dense_bg_1x128, bg=n_g)

    tail_bf_buf[...] = jnp.swapaxes(feat_buf[...], 0, 1)[0:64, :]

    # 3. Unpack rows 0..31 in 4-game groups (n_g // 4 BF16 transposes).
    s0_pad = tile_stage[slot, 0:n_g, 0:128]
    s1_pad = tile_stage[slot, 0:n_g, 128:256]
    blk1 = c1 >> 5
    r32_1 = c1 & 31
    green_r32 = (
        None
        if s3_zero_suited_green
        else ((r32_1 == 19) | (r32_1 == 20) | (r32_1 == 21) | (r32_1 == 23) | (r32_1 == 25))
    )
    r8_d = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    c8_d = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    is_dama_031 = ((c8_d >= 16) & (c8_d < 96)) | ((c8_d >= 104) & (c8_d < 120))

    grp_idx = 0
    for g8 in range(0, n_g, 8):
        v0 = s0_pad[g8 : g8 + 8, :]
        v1 = s1_pad[g8 : g8 + 8, :]
        ws_a, ws_b = _extract_w07_pair4g(v0, v1)
        s2_8 = s2_pad_buf[g8 : g8 + 8, :]
        for half_i, ws_grp in ((0, ws_a), (1, ws_b)):
            g_base = g8 + 4 * half_i
            inv_vals = [
                lax.bitcast_convert_type(s2_tr_buf[100, g_base + gk], jnp.float32)
                for gk in range(4)
            ]
            inv_du_4g = jnp.where(
                blk1 == 0,
                jnp.broadcast_to(inv_vals[0], (1, 128)),
                jnp.where(
                    blk1 == 1,
                    jnp.broadcast_to(inv_vals[1], (1, 128)),
                    jnp.where(
                        blk1 == 2,
                        jnp.broadcast_to(inv_vals[2], (1, 128)),
                        jnp.broadcast_to(inv_vals[3], (1, 128)),
                    ),
                ),
            )
            _unpack_128_rows_to_feat_buf(ws_grp, inv_du_4g, green_r32, lut_r, feat_buf, k_pub=k_pub)
            if k_pub >= 128:
                in_h = (r8_d < 4) if half_i == 0 else (r8_d >= 4)
                grp_has_dama = jnp.any(jnp.where(in_h & is_dama_031, s2_8 != u32(0), False))
                s2_4_aligned = (
                    s2_8
                    if half_i == 0
                    else jnp.concatenate(
                        [s2_8[4:8, :], jnp.zeros((4, 128), dtype=jnp.uint32)], axis=0
                    )
                )

                @pl.when(grp_has_dama)
                def _dama_4g(
                    _s2_4: jax.Array = s2_4_aligned,
                    _gb: int = g_base,
                ):
                    _apply_dama_4g_to_feat_buf(
                        _s2_4, s2_tr_buf, feat_buf, has_dense_bg_1x128, _gb, bg=n_g
                    )

            rows32_buf[grp_idx * 128 : (grp_idx + 1) * 128, :] = jnp.swapaxes(feat_buf[...], 0, 1)
            grp_idx += 1

    # 4. Assemble 40-row game slots [0 : n_g * 40, ...] (row 39 = 0 pad).
    tail_lo = tail_bf_buf[0:32, :]
    tail_hi = tail_bf_buf[32:64, :]
    z1_128 = jnp.zeros((1, 128), dtype=jnp.bfloat16)
    k_mask = (jnp.arange(128, dtype=jnp.int32)[None, :] < k_pub) if k_pub < 128 else None
    z1_priv = jnp.zeros((1, k_priv), dtype=jnp.bfloat16) if has_priv else None
    z1_ext = jnp.zeros((1, k_ext), dtype=jnp.bfloat16) if has_ext else None

    for gi in range(n_g):
        r0_31 = rows32_buf[gi * 32 : (gi + 1) * 32, :]
        r32 = tail_lo[gi : gi + 1, :]
        r33 = tail_hi[gi : gi + 1, :]
        meta_g = meta_stage[slot, gi, :, :]
        if k_mask is not None:
            meta_g = jnp.where(k_mask, meta_g, jnp.bfloat16(0.0))
        tok_24_buf[gi * _SEQ_PAD : (gi + 1) * _SEQ_PAD, :] = jnp.concatenate(
            [r0_31, r32, r33, meta_g, z1_128], axis=0
        )
        if has_priv:
            assert z1_priv is not None
            priv_24_buf[gi * _SEQ_PAD : (gi + 1) * _SEQ_PAD, :] = jnp.concatenate(
                [priv_stage[slot, gi, :, :], z1_priv], axis=0
            )
        if has_ext:
            assert z1_ext is not None
            ext_24_buf[gi * _SEQ_PAD : (gi + 1) * _SEQ_PAD, :] = jnp.concatenate(
                [ext_stage[slot, gi, :, :], z1_ext], axis=0
            )


def _sum40_to_8(v40: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU sum `(40, 128) -> (8, 128)` with zero 3D reshapes."""
    return ((v40[0:8] + v40[8:16]) + (v40[16:24] + v40[24:32])) + v40[32:40]


def _rmsnorm_fwd_n_games(
    pre_24_buf: Any,
    aux_24_buf: Any | None,
    pos_40_r: Any,
    gam_r: Any,
    *,
    n_g: int,
    W: int,
    eps: float,
    add_aux: bool,
) -> None:
    """Fuse `(pre [+ eg_proj] + pos_40)` + RMSNorm per 40-row game slot, overwriting `pre_24_buf`."""
    inv_w = 1.0 / float(W)
    v_mask = jnp.arange(_SEQ_PAD, dtype=jnp.int32)[:, None] < SEQ_LEN

    def _one_game(gi, _):
        r0 = gi * _SEQ_PAD
        s_r = pl.ds(r0, _SEQ_PAD)
        sq_acc = jnp.zeros((_SEQ_PAD, 128), dtype=jnp.float32)
        for c0 in range(0, W, 128):
            s_f = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32) + pos_40_r[
                :, c0 : c0 + 128
            ].astype(jnp.float32)
            if add_aux:
                assert aux_24_buf is not None
                s_f = s_f + aux_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            s_bf = s_f.astype(jnp.bfloat16)
            pre_24_buf[s_r, c0 : c0 + 128] = s_bf
            sf_q = s_bf.astype(jnp.float32)
            sq_acc = sq_acc + sf_q * sf_q
        rstd = jnp.where(
            v_mask,
            lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps),
            jnp.float32(0.0),
        )
        for c0 in range(0, W, 128):
            sf_q = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
            out_f = jnp.where(v_mask, sf_q * rstd * gh, jnp.float32(0.0))
            pre_24_buf[s_r, c0 : c0 + 128] = out_f.astype(jnp.bfloat16)

    lax.fori_loop(0, n_g, _one_game, None)


def _pack_r0_24_to_sb_stage(
    pre_24_buf: Any,
    carry_r0: Any,
    r0_stage: Any,
    slot: Any,
    phase: Any,
    *,
    W: int,
) -> None:
    """Pack 24 games in `pre_24_buf [960, W]` + `carry_r0 [2, 40, W]` into `r0_stage[slot, 0:8]`."""
    z11 = jnp.zeros((11, 128), dtype=jnp.bfloat16)

    @pl.when(phase == 0)
    def _p0():
        for c0 in range(0, W, 128):
            for sb in range(8):
                g0 = sb * 3
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)

    @pl.when(phase == 1)
    def _p1():
        for c0 in range(0, W, 128):
            c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
            c_1 = carry_r0[1, :, c0 : c0 + 128][0:SEQ_LEN, :]
            g_0 = pre_24_buf[0:_SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            r0_stage[slot, 0, :, c0 : c0 + 128] = jnp.concatenate([c_0, c_1, g_0, z11], axis=0)
            for sb in range(1, 8):
                g0 = sb * 3 - 2
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)
            carry_r0[0, :, c0 : c0 + 128] = pre_24_buf[22 * _SEQ_PAD : 23 * _SEQ_PAD, c0 : c0 + 128]
            carry_r0[1, :, c0 : c0 + 128] = pre_24_buf[23 * _SEQ_PAD : 24 * _SEQ_PAD, c0 : c0 + 128]

    @pl.when(phase == 2)
    def _p2():
        for c0 in range(0, W, 128):
            c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
            g_0 = pre_24_buf[0:_SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            g_1 = pre_24_buf[_SEQ_PAD : 2 * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            r0_stage[slot, 0, :, c0 : c0 + 128] = jnp.concatenate([c_0, g_0, g_1, z11], axis=0)
            for sb in range(1, 8):
                g0 = sb * 3 - 1
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)
            carry_r0[0, :, c0 : c0 + 128] = pre_24_buf[23 * _SEQ_PAD : 24 * _SEQ_PAD, c0 : c0 + 128]


def _pack_r0_8_tail_to_sb_stage(
    pre_24_buf: Any,
    carry_r0: Any,
    r0_stage: Any,
    slot: int,
    phase: Any,
    *,
    W: int,
) -> None:
    """Pack tail 8 games (`504..511`) + `carry_r0` into `r0_stage[slot, 0:2]` (`p=0`) or `0:3` (`p>0`)."""
    z11 = jnp.zeros((11, 128), dtype=jnp.bfloat16)

    @pl.when(phase == 0)
    def _p0():
        for c0 in range(0, W, 128):
            for sb in range(2):
                g0 = sb * 3
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)
            carry_r0[0, :, c0 : c0 + 128] = pre_24_buf[6 * _SEQ_PAD : 7 * _SEQ_PAD, c0 : c0 + 128]
            carry_r0[1, :, c0 : c0 + 128] = pre_24_buf[7 * _SEQ_PAD : 8 * _SEQ_PAD, c0 : c0 + 128]

    @pl.when(phase == 1)
    def _p1():
        for c0 in range(0, W, 128):
            c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
            c_1 = carry_r0[1, :, c0 : c0 + 128][0:SEQ_LEN, :]
            g_0 = pre_24_buf[0:_SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            r0_stage[slot, 0, :, c0 : c0 + 128] = jnp.concatenate([c_0, c_1, g_0, z11], axis=0)
            for sb in (1, 2):
                g0 = sb * 3 - 2
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)
            carry_r0[0, :, c0 : c0 + 128] = pre_24_buf[7 * _SEQ_PAD : 8 * _SEQ_PAD, c0 : c0 + 128]

    @pl.when(phase == 2)
    def _p2():
        for c0 in range(0, W, 128):
            c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
            g_0 = pre_24_buf[0:_SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            g_1 = pre_24_buf[_SEQ_PAD : 2 * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            r0_stage[slot, 0, :, c0 : c0 + 128] = jnp.concatenate([c_0, g_0, g_1, z11], axis=0)
            for sb in (1, 2):
                g0 = sb * 3 - 1
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)


def _unpack_dr0_sb_to_24(
    dr0_stage: Any,
    slot: Any,
    dst_24_buf: Any,
    phase: Any,
    *,
    n_g: int,
    W: int,
) -> None:
    """Unpack `dr0_stage[slot]` into `dst_24_buf [0 : n_g*40, W]` with zeroed row 39."""
    assert n_g in (24, 8), f"n_g must be 24 or 8, got {n_g}"
    z1 = jnp.zeros((1, 128), dtype=jnp.bfloat16)

    def _put(g_idx: int, v39: jax.Array, c0: int) -> None:
        dst_24_buf[g_idx * _SEQ_PAD : (g_idx + 1) * _SEQ_PAD, c0 : c0 + 128] = jnp.concatenate(
            [v39, z1], axis=0
        )

    @pl.when(phase == 0)
    def _p0():
        for c0 in range(0, W, 128):
            if n_g == 24:
                for sb in range(8):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb + 1, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb + 2, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
            else:
                for sb in range(2):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb + 1, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb + 2, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
                s2 = dr0_stage[slot, 2, :, c0 : c0 + 128]
                _put(6, s2[0:SEQ_LEN, :], c0)
                _put(7, s2[SEQ_LEN : 2 * SEQ_LEN, :], c0)

    @pl.when(phase == 1)
    def _p1():
        for c0 in range(0, W, 128):
            s0 = dr0_stage[slot, 0, :, c0 : c0 + 128]
            _put(0, s0[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
            if n_g == 24:
                for sb in range(1, 8):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb - 2, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb - 1, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
                s8 = dr0_stage[slot, 8, :, c0 : c0 + 128]
                _put(22, s8[0:SEQ_LEN, :], c0)
                _put(23, s8[SEQ_LEN : 2 * SEQ_LEN, :], c0)
            else:
                for sb in (1, 2):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb - 2, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb - 1, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
                s3 = dr0_stage[slot, 3, :, c0 : c0 + 128]
                _put(7, s3[0:SEQ_LEN, :], c0)

    @pl.when(phase == 2)
    def _p2():
        for c0 in range(0, W, 128):
            s0 = dr0_stage[slot, 0, :, c0 : c0 + 128]
            _put(0, s0[SEQ_LEN : 2 * SEQ_LEN, :], c0)
            _put(1, s0[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
            if n_g == 24:
                for sb in range(1, 8):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb - 1, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb + 1, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
                s8 = dr0_stage[slot, 8, :, c0 : c0 + 128]
                _put(23, s8[0:SEQ_LEN, :], c0)
            else:
                for sb in (1, 2):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb - 1, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb + 1, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)


def _rmsnorm_bwd_n_games(
    pre_24_buf: Any,
    dr0_24_buf: Any,
    gam_r: Any,
    dgam_8_acc: Any,
    dpos_40_acc: Any,
    *,
    g_start: Any = 0,
    n_g: int,
    W: int,
    eps: float,
) -> None:
    """In-place RMSNorm backward for games `g_start..g_start+n_g-1`, writing `d_pre` into `pre_24_buf`."""
    inv_w = 1.0 / float(W)
    v_mask = jnp.arange(_SEQ_PAD, dtype=jnp.int32)[:, None] < SEQ_LEN

    def _one_game(gi, _):
        r0 = (g_start + gi) * _SEQ_PAD
        s_r = pl.ds(r0, _SEQ_PAD)
        sq_acc = jnp.zeros((_SEQ_PAD, 128), dtype=jnp.float32)
        for c0 in range(0, W, 128):
            sf = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            sq_acc = sq_acc + sf * sf
        rstd = lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps)

        dot_acc = jnp.zeros((_SEQ_PAD, 128), dtype=jnp.float32)
        for c0 in range(0, W, 128):
            sf = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            xu = sf * rstd
            dy = jnp.where(
                v_mask,
                dr0_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32),
                jnp.float32(0.0),
            )
            p = dy * xu
            dgam_8_acc[:, c0 : c0 + 128] = dgam_8_acc[:, c0 : c0 + 128] + _sum40_to_8(p)
            gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
            dot_acc = dot_acc + p * gh
        dot = jnp.sum(dot_acc, axis=-1, keepdims=True) * inv_w

        for c0 in range(0, W, 128):
            sf = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            xu = sf * rstd
            dy = jnp.where(
                v_mask,
                dr0_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32),
                jnp.float32(0.0),
            )
            gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
            d_pre = jnp.where(v_mask, (dy * gh - xu * dot) * rstd, jnp.float32(0.0))
            dpos_40_acc[:, c0 : c0 + 128] = dpos_40_acc[:, c0 : c0 + 128] + d_pre
            pre_24_buf[s_r, c0 : c0 + 128] = d_pre.astype(jnp.bfloat16)

    lax.fori_loop(0, n_g, _one_game, None)


def _event_gru_stem_packed_fwd_pallas(
    ev_bt_128: jax.Array,  # [B, 128] u32
    lens_128: jax.Array,  # [B, 128] i32
    tok_tile_u32: jax.Array,  # [B, 384] u32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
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
    w_pub_t: jax.Array,  # [128, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_40: jax.Array,  # [40, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    lut_feat_u32: jax.Array,  # [456, 128] u32
    *,
    t_total: int,
    n_sb: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    eps: float,
    s3_zero_suited_green: bool,
    emit_h_all: bool,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,
    w_censor_8: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Single-kernel Option 2C Forward: Event-GRU + Bit-Packed Stem + RMSNorm -> `r0_sb [n_sb, 128, W]`."""
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_total}"
    bt = _BT_DUAL256
    half_bt = _HALF_BT
    B = ev_bt_128.shape[0]
    assert B >= bt and B % bt == 0, f"Option 2C requires B % 512 == 0, got B={B}"
    W = wout_m.shape[0]
    assert W % 128 == 0, f"Width W={W} must be divisible by 128"
    if retro_residual:
        assert retro_alpha_8 is not None and w_censor_8 is not None
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    n_b = B // bt
    n_chunks = t_total // _T_CHUNK
    ab_rows = _scatter_ab_rows(t_total)
    t_chunks = _t_chunks_24(t_total)
    n_sb_raw = (B + 2) // 3
    assert n_sb >= n_sb_raw, f"n_sb={n_sb} < n_sb_raw={n_sb_raw}"
    n_tail_zero_sb = n_sb - n_sb_raw
    final_rem = n_b % 3  # 1 => 2 carry games; 2 => 1 carry game; 0 => 0 carry games

    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_info = _tile_info_smem(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    def _fwd_kernel(*refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            tile_hbm_ref,
            meta_hbm_ref,
        ) = refs[idx : idx + 4]
        idx += 4
        priv_hbm_ref: Any = None
        if has_priv:
            priv_hbm_ref = refs[idx]
            idx += 1
        ext_hbm_ref: Any = None
        if has_ext:
            ext_hbm_ref = refs[idx]
            idx += 1
        (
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
            wp_t_r,
        ) = refs[idx : idx + 11]
        idx += 11
        wpr_t_r: Any = None
        if has_priv:
            wpr_t_r = refs[idx]
            idx += 1
        wext_t_r: Any = None
        if has_ext:
            wext_t_r = refs[idx]
            idx += 1
        pos_40_r, gam_r, lut_r, tile_info_ref = refs[idx : idx + 4]
        idx += 4
        retro_alpha_ref: Any = None
        w_censor_ref: Any = None
        if retro_residual:
            retro_alpha_ref, w_censor_ref = refs[idx], refs[idx + 1]
            idx += 2

        if emit_h_all:
            r0_out_ref, h_all_out_ref = refs[idx], refs[idx + 1]
            idx += 2
            h_target = h_all_out_ref
        else:
            r0_out_ref = refs[idx]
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
            tile_stage,
            meta_stage,
            s2_tr_buf,
            feat_buf,
            tail_bf_buf,
            rows32_buf,
            s2_pad_buf,
            tok_24_buf,
            pre_24_buf,
            aux_24_buf,
            r0_stage,
            carry_r0,
            dma_sems,
        ) = refs[idx : idx + 32]
        idx += 32
        priv_stage: Any = None
        priv_24_buf: Any = None
        if has_priv:
            priv_stage, priv_24_buf = refs[idx], refs[idx + 1]
            idx += 2
        ext_stage: Any = None
        ext_24_buf: Any = None
        if has_ext:
            ext_stage, ext_24_buf = refs[idx], refs[idx + 1]
            idx += 2
        if not emit_h_all:
            h_target = refs[idx]
            idx += 1
        assert idx == len(refs)

        bi = pl.program_id(0)
        tile_b0 = bi * bt
        max_len = tile_info_ref[0, bi]
        phase = tile_info_ref[1, bi]
        sb_base = tile_info_ref[2, bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)
        z_step = 64
        z_m = jnp.zeros((z_step, 128), dtype=mat_dtype)

        def _start_in_gather(slot: int, b_off: Any, n_g: int) -> None:
            sem = dma_sems.at[slot]
            g_start = tile_b0 + b_off
            t_dst = tile_stage.at[slot] if n_g == 24 else tile_stage.at[slot, 0:n_g]
            m_dst = meta_stage.at[slot] if n_g == 24 else meta_stage.at[slot, 0:n_g]
            pltpu.make_async_copy(tile_hbm_ref.at[pl.ds(g_start, n_g), :], t_dst, sem).start()
            pltpu.make_async_copy(meta_hbm_ref.at[pl.ds(g_start, n_g), :, :], m_dst, sem).start()
            if has_priv:
                p_dst = priv_stage.at[slot] if n_g == 24 else priv_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(
                    priv_hbm_ref.at[pl.ds(g_start, n_g), :, :], p_dst, sem
                ).start()
            if has_ext:
                e_dst = ext_stage.at[slot] if n_g == 24 else ext_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(ext_hbm_ref.at[pl.ds(g_start, n_g), :, :], e_dst, sem).start()

        def _wait_in_gather(slot: int, b_off: Any, n_g: int) -> None:
            sem = dma_sems.at[slot]
            g_start = tile_b0 + b_off
            t_dst = tile_stage.at[slot] if n_g == 24 else tile_stage.at[slot, 0:n_g]
            m_dst = meta_stage.at[slot] if n_g == 24 else meta_stage.at[slot, 0:n_g]
            pltpu.make_async_copy(tile_hbm_ref.at[pl.ds(g_start, n_g), :], t_dst, sem).wait()
            pltpu.make_async_copy(meta_hbm_ref.at[pl.ds(g_start, n_g), :, :], m_dst, sem).wait()
            if has_priv:
                p_dst = priv_stage.at[slot] if n_g == 24 else priv_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(priv_hbm_ref.at[pl.ds(g_start, n_g), :, :], p_dst, sem).wait()
            if has_ext:
                e_dst = ext_stage.at[slot] if n_g == 24 else ext_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(ext_hbm_ref.at[pl.ds(g_start, n_g), :, :], e_dst, sem).wait()

        def _start_out_sb(slot: int, sb_off: Any, n_s: int) -> None:
            sem = dma_sems.at[2 + slot]
            src = r0_stage.at[slot] if n_s == 8 else r0_stage.at[slot, 0:n_s]
            pltpu.make_async_copy(src, r0_out_ref.at[pl.ds(sb_off, n_s), :, :], sem).start()

        def _wait_out_sb(slot: int, sb_off: Any, n_s: int) -> None:
            sem = dma_sems.at[2 + slot]
            src = r0_stage.at[slot] if n_s == 8 else r0_stage.at[slot, 0:n_s]
            pltpu.make_async_copy(src, r0_out_ref.at[pl.ds(sb_off, n_s), :, :], sem).wait()

        # Phase 1: Dual-256 Ping-Pong Event-GRU Recurrence (skipped entirely if n_act_chunks == 0)
        @pl.when(n_act_chunks == 0)
        def _zero_empty_h_all():
            if emit_h_all:

                def _zero_h_all_t(ti, _):
                    for r0 in range(0, bt, z_step):
                        h_target[ti, r0 : r0 + z_step, :] = z_m

                lax.fori_loop(0, t_total, _zero_h_all_t, None)

        @pl.when(n_act_chunks > 0)
        def _run_gru_phase1():
            def _tr_ev(ci_e, _):
                c0 = ci_e * 128
                ev_tb_buf[:, pl.ds(c0, 128)] = jnp.swapaxes(ev_ref[pl.ds(c0, 128), :], 0, 1)

            lax.fori_loop(0, bt // 128, _tr_ev, None)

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

        # Phase 2: 2-Slot Pipelined Packed-Stem + Event-GRU Scatter + RMSNorm -> r0_sb
        _start_in_gather(0, 0, 24)

        wout = wout_ref[...]
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
        z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
        z_t_h = jnp.zeros((t_total if t_total <= _T_TOTAL else 48, 128), dtype=mat_dtype)

        @pl.when(n_act_chunks > 0)
        def _prep_scatter_bufs():
            for slot in (0, 1):
                for r0 in range(3 * t_total, ab_rows, 48):
                    step = min(48, ab_rows - r0)
                    ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                    hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
            for t0, t1 in t_chunks:

                @pl.when(t0 >= max_len)
                def _zero_unused_h_stage(_t0=t0, _t1=t1):
                    z_ht = jnp.zeros((_t1 - _t0, 128), dtype=mat_dtype)
                    for gi_z in range(24):
                        h_stage[gi_z, _t0:_t1, :] = z_ht

        def _compute_eg_proj_n_games(b0: Any, n_g: int) -> None:
            """Compute `aux_24_buf[0 : n_g*40, W]` = Event-GRU projected tokens (`bf16`)."""
            n_rows = n_g * _SEQ_PAD
            if t_total % 24 == 0:
                n_tc = t_total // 24

                def _stage_tc_fwd(tc, _):
                    t0 = tc * 24

                    @pl.when(t0 < max_len)
                    def _do_stage():
                        if n_g == 24:

                            def _c8_fwd(c8, _):
                                h_stage[pl.ds(c8 * 8, 8), pl.ds(t0, 24), :] = jnp.swapaxes(
                                    h_target[pl.ds(t0, 24), pl.ds(b0 + c8 * 8, 8), :], 0, 1
                                )

                            lax.fori_loop(0, 3, _c8_fwd, None)
                        else:
                            h_stage[0:8, pl.ds(t0, 24), :] = jnp.swapaxes(
                                h_target[pl.ds(t0, 24), pl.ds(b0, 8), :], 0, 1
                            )

                lax.fori_loop(0, n_tc, _stage_tc_fwd, None)
            else:
                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _stage_h(_t0=t0, _t1=t1):
                        if n_g == 24:

                            def _c8_fwd_g(c8, _):
                                h_stage[pl.ds(c8 * 8, 8), _t0:_t1, :] = jnp.swapaxes(
                                    h_target[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                                )

                            lax.fori_loop(0, 3, _c8_fwd_g, None)
                        else:
                            h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(
                                h_target[_t0:_t1, pl.ds(b0, 8), :], 0, 1
                            )

            p_n = _pack_scatter_meta_n(
                ev_ref[pl.ds(b0, n_g), :],
                lens_ref[pl.ds(b0, n_g), :],
                t_total=t_total,
                retro_event_pool=retro_event_pool,
                retro_residual=retro_residual,
            )

            if retro_residual:
                retro_alpha_1 = retro_alpha_ref[...][0:1, :]
                ones_row0_8x128 = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(
                    mat_dtype
                )

                def _res_pair(
                    dst_tok: int,
                    n_r: int,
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
                    xg_a_buf[dst_tok : dst_tok + n_r, 0:128] = c_col0[0:n_r, :]

                    has_s1 = (b0_i is not None) and (b1_i is not None)
                    if has_s1:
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
                        xg_a_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = c_col1[0:n_r, :]

                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    x0_chunk_buf[0:n_r, :] = tb0[0:n_r, :]
                    eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :].astype(
                        mat_dtype
                    )
                    if has_s1:
                        tb1 = lax.dot_general(
                            ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                        )
                        x0_chunk_buf[128 : 128 + n_r, :] = tb1[0:n_r, :]
                        eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[
                            128 : 128 + n_r, :
                        ].astype(mat_dtype)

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
                    xg_b_buf[0:n_r, 0:128] = r0_mat[0:n_r, :]
                    for r_off in range(0, n_r, _SEQ_PAD):
                        eg24_buf[dst_tok + r_off : dst_tok + r_off + _SEQ_PAD, 0:128] = (
                            x0_chunk_buf[r_off : r_off + _SEQ_PAD, :]
                            + xg_b_buf[r_off : r_off + _SEQ_PAD, 0:128] * retro_alpha_1
                        ).astype(mat_dtype)

                    if has_s1:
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
                        xg_b_buf[0:n_r, 0:128] = r1_mat[0:n_r, :]
                        for r_off in range(0, n_r, _SEQ_PAD):
                            eg24_buf[
                                dst_tok + n_r + r_off : dst_tok + n_r + r_off + _SEQ_PAD, 0:128
                            ] = (
                                x0_chunk_buf[128 + r_off : 128 + r_off + _SEQ_PAD, :]
                                + xg_b_buf[r_off : r_off + _SEQ_PAD, 0:128] * retro_alpha_1
                            ).astype(mat_dtype)

                n_r3 = 3 * _SEQ_PAD
                if n_g == 24:
                    _res_pair(0, n_r3, 0, 1, 2, 3, 4, 5)
                    _res_pair(240, n_r3, 6, 7, 8, 9, 10, 11)
                    _res_pair(480, n_r3, 12, 13, 14, 15, 16, 17)
                    _res_pair(720, n_r3, 18, 19, 20, 21, 22, 23)
                else:
                    _res_pair(0, n_r3, 0, 1, 2, 3, 4, 5)
                    _res_pair(240, 2 * _SEQ_PAD, 6, 7, None, None, None, None)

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
                        for r0 in range(0, n_rows, 64):
                            val = (
                                xg_a_buf[r0 : r0 + 64, 128 + c_sub : 256 + c_sub]
                                + xg_a_buf[r0 : r0 + 64, 0:128] * wc_1
                            ).astype(jnp.bfloat16)
                            aux_24_buf[r0 : r0 + 64, w0 + c_sub : w0 + c_sub + 128] = val
                    w0 += w_cur
            else:

                def _std_pair(
                    dst_tok: int, a0: int, a1: int, a2: int, b0_i: int, b1_i: int, b2_i: int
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

                if n_g == 24:
                    _std_pair(0, 0, 1, 2, 3, 4, 5)
                    _std_pair(240, 6, 7, 8, 9, 10, 11)
                    _std_pair(480, 12, 13, 14, 15, 16, 17)
                    _std_pair(720, 18, 19, 20, 21, 22, 23)
                else:
                    _std_pair(0, 0, 1, 2, 3, 4, 5)
                    _build_a_both_3g_T_into(
                        p_n,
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

                aux_24_buf[0:n_rows, :] = lax.dot_general(
                    eg24_buf[0:n_rows, :], wout, (((1,), (1,)), ((), ())), **dot_kw
                ).astype(jnp.bfloat16)

        def _compute_stem_and_rmsnorm(slot: Any, b0: Any, n_g: int) -> None:
            n_rows = n_g * _SEQ_PAD
            _unpack_packed_n_to_tok40(
                tile_stage,
                meta_stage,
                priv_stage,
                ext_stage,
                slot,
                tok_24_buf,
                priv_24_buf,
                ext_24_buf,
                s2_tr_buf,
                feat_buf,
                tail_bf_buf,
                rows32_buf,
                s2_pad_buf,
                lut_r,
                n_g=n_g,
                k_pub=k_pub,
                k_priv=k_priv,
                k_ext=k_ext,
                has_priv=has_priv,
                has_ext=has_ext,
                s3_zero_suited_green=s3_zero_suited_green,
            )
            sp_f32 = lax.dot_general(
                tok_24_buf[0:n_rows, :],
                wp_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if has_priv:
                sp_f32 = sp_f32 + lax.dot_general(
                    priv_24_buf[0:n_rows, :],
                    wpr_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            if has_ext:
                sp_f32 = sp_f32 + lax.dot_general(
                    ext_24_buf[0:n_rows, :],
                    wext_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            pre_24_buf[0:n_rows, :] = sp_f32.astype(jnp.bfloat16)

            @pl.when(n_act_chunks > 0)
            def _with_eg():
                _compute_eg_proj_n_games(b0, n_g)
                _rmsnorm_fwd_n_games(
                    pre_24_buf, aux_24_buf, pos_40_r, gam_r, n_g=n_g, W=W, eps=eps, add_aux=True
                )

            @pl.when(n_act_chunks == 0)
            def _no_eg():
                _rmsnorm_fwd_n_games(
                    pre_24_buf, None, pos_40_r, gam_r, n_g=n_g, W=W, eps=eps, add_aux=False
                )

        def _fused_24_fwd_body(g24, _):
            b0 = g24 * 24
            cur_slot = g24 & jnp.int32(1)
            b_next = jnp.minimum((g24 + jnp.int32(1)) * 24, (_N_24 - 1) * 24)
            prev_sb = sb_base + jnp.maximum(g24 - jnp.int32(2), jnp.int32(0)) * 8
            cur_sb = sb_base + g24 * 8

            @pl.when((g24 + 1 < _N_24) & (cur_slot == 0))
            def _pref_s1():
                _start_in_gather(1, b_next, 24)

            @pl.when((g24 + 1 < _N_24) & (cur_slot == 1))
            def _pref_s0():
                _start_in_gather(0, b_next, 24)

            @pl.when(g24 == _N_24 - 1)
            def _pref_tail():
                _start_in_gather(1, _B_TAIL, _N_TAIL)

            @pl.when(cur_slot == 0)
            def _wait_in0():
                _wait_in_gather(0, b0, 24)

            @pl.when(cur_slot == 1)
            def _wait_in1():
                _wait_in_gather(1, b0, 24)

            _compute_stem_and_rmsnorm(cur_slot, b0, 24)

            @pl.when((g24 >= 2) & (cur_slot == 0))
            def _wait_out0():
                _wait_out_sb(0, prev_sb, 8)

            @pl.when((g24 >= 2) & (cur_slot == 1))
            def _wait_out1():
                _wait_out_sb(1, prev_sb, 8)

            _pack_r0_24_to_sb_stage(pre_24_buf, carry_r0, r0_stage, cur_slot, phase, W=W)

            @pl.when(cur_slot == 0)
            def _start_out0():
                _start_out_sb(0, cur_sb, 8)

            @pl.when(cur_slot == 1)
            def _start_out1():
                _start_out_sb(1, cur_sb, 8)

        lax.fori_loop(0, _N_24, _fused_24_fwd_body, None)

        # Tail 8 games (504..511)
        _wait_in_gather(1, _B_TAIL, _N_TAIL)
        _compute_stem_and_rmsnorm(1, _B_TAIL, _N_TAIL)
        _wait_out_sb(1, sb_base + (_N_24 - 2) * 8, 8)
        _pack_r0_8_tail_to_sb_stage(pre_24_buf, carry_r0, r0_stage, 1, phase, W=W)
        sb_t = sb_base + _N_24 * 8

        @pl.when(phase == 0)
        def _tail_dma_p0():
            _start_out_sb(1, sb_t, 2)
            _wait_out_sb(1, sb_t, 2)

        @pl.when(phase != 0)
        def _tail_dma_p12():
            _start_out_sb(1, sb_t, 3)
            _wait_out_sb(1, sb_t, 3)

        _wait_out_sb(0, sb_base + (_N_24 - 1) * 8, 8)

        # Final tile: emit partial final SB (if B % 3 != 0) + zero align_sb tail SBs
        if final_rem != 0 or n_tail_zero_sb > 0:

            @pl.when(bi == n_b - 1)
            def _flush_final_sbs():
                z11 = jnp.zeros((11, 128), dtype=jnp.bfloat16)
                z39 = jnp.zeros((SEQ_LEN, 128), dtype=jnp.bfloat16)
                if final_rem == 1:
                    for c0 in range(0, W, 128):
                        c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
                        c_1 = carry_r0[1, :, c0 : c0 + 128][0:SEQ_LEN, :]
                        r0_stage[0, 0, :, c0 : c0 + 128] = jnp.concatenate(
                            [c_0, c_1, z39, z11], axis=0
                        )
                    _start_out_sb(0, n_sb_raw - 1, 1)
                    _wait_out_sb(0, n_sb_raw - 1, 1)
                elif final_rem == 2:
                    for c0 in range(0, W, 128):
                        c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
                        r0_stage[0, 0, :, c0 : c0 + 128] = jnp.concatenate(
                            [c_0, z39, z39, z11], axis=0
                        )
                    _start_out_sb(0, n_sb_raw - 1, 1)
                    _wait_out_sb(0, n_sb_raw - 1, 1)

                if n_tail_zero_sb > 0:
                    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
                    n_z_fill = min(8, n_tail_zero_sb)
                    for sb_z in range(n_z_fill):
                        for c0 in range(0, W, 128):
                            r0_stage[0, sb_z, 0:64, c0 : c0 + 128] = z64
                            r0_stage[0, sb_z, 64:128, c0 : c0 + 128] = z64
                    rem_z = n_tail_zero_sb
                    off_z = 0
                    while rem_z > 0:
                        chunk_z = min(8, rem_z)
                        _start_out_sb(0, n_sb_raw + off_z, chunk_z)
                        _wait_out_sb(0, n_sb_raw + off_z, chunk_z)
                        off_z += chunk_z
                        rem_z -= chunk_z

    in_specs: list[Any] = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    call_args: list[Any] = [ev_bt_128, lens_128, tok_tile_u32, tok_meta_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        call_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        call_args.append(ext_bf16)
    in_specs.extend(
        [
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
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
        ]
    )
    call_args.extend(
        [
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
            w_pub_t,
        ]
    )
    if has_priv:
        in_specs.append(pl.BlockSpec((k_priv, W), lambda bi: (0, 0)))
        call_args.append(w_priv_t)
    if has_ext:
        in_specs.append(pl.BlockSpec((k_ext, W), lambda bi: (0, 0)))
        call_args.append(w_ext_t)
    in_specs.extend(
        [
            pl.BlockSpec((_SEQ_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((PACKED_FEAT_LUT_ROWS, 128), lambda bi: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ]
    )
    call_args.extend([pos_40, gam_8, lut_feat_u32, tile_info])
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
            jax.ShapeDtypeStruct((n_sb, 128, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_total, B, 128), mat_dtype),
        )
        out_specs: Any = (
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((t_total, bt, 128), lambda bi: (0, bi, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((n_sb, 128, W), jnp.bfloat16)
        out_specs = pl.BlockSpec(memory_space=pltpu.HBM)

    scratch_list: list[Any] = [
        pltpu.VMEM((128, bt), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # oh128_chunk_buf
        pltpu.VMEM((_T_CHUNK * half_bt, 128), jnp.float32),  # x0_chunk_buf
        pltpu.VMEM((_T_CHUNK, 32, 128), jnp.float32),  # c1_stripe_buf
        pltpu.VMEM((4, bt, 128), jnp.float32),  # x0_hist
        pltpu.VMEM((4, bt, 128), jnp.float32),  # c1_hist
        pltpu.VMEM((half_bt, 128), jnp.float32),  # h_carry_a
        pltpu.VMEM((half_bt, 128), jnp.float32),  # h_carry_b
        pltpu.VMEM((half_bt, 128), mat_dtype),  # h_cur_m_a
        pltpu.VMEM((half_bt, 128), mat_dtype),  # h_cur_m_b
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_chunk_buf
        pltpu.VMEM((_T_CHUNK * half_bt, 384), jnp.float32),  # xg_a_buf
        pltpu.VMEM((_T_CHUNK * half_bt, 384), jnp.float32),  # xg_b_buf
        pltpu.VMEM((half_bt, 384), jnp.float32),  # u_a_buf
        pltpu.VMEM((half_bt, 384), jnp.float32),  # u_b_buf
        pltpu.VMEM((24, t_total, 128), mat_dtype),  # h_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((_ROWS_24, 256), mat_dtype),  # eg24_buf
        pltpu.VMEM((2, 24, TOK_TILE_U32_COLS), jnp.uint32),  # tile_stage
        pltpu.VMEM((2, 24, TOK_META_ROWS, 128), jnp.bfloat16),  # meta_stage
        pltpu.VMEM((128, 128), jnp.uint32),  # s2_tr_buf
        pltpu.VMEM((128, 128), jnp.bfloat16),  # feat_buf
        pltpu.VMEM((64, 128), jnp.bfloat16),  # tail_bf_buf
        pltpu.VMEM((6 * 128, 128), jnp.bfloat16),  # rows32_buf
        pltpu.VMEM((24, 128), jnp.uint32),  # s2_pad_buf
        pltpu.VMEM((_ROWS_24, 128), jnp.bfloat16),  # tok_24_buf
        pltpu.VMEM((_ROWS_24, W), jnp.bfloat16),  # pre_24_buf
        pltpu.VMEM((_ROWS_24, W), jnp.bfloat16),  # aux_24_buf
        pltpu.VMEM((2, 8, 128, W), jnp.bfloat16),  # r0_stage
        pltpu.VMEM((2, _SEQ_PAD, W), jnp.bfloat16),  # carry_r0 (40 KiB persistent carry!)
        pltpu.SemaphoreType.DMA((4,)),  # dma_sems
    ]
    if has_priv:
        scratch_list.extend(
            [
                pltpu.VMEM((2, 24, SEQ_LEN, k_priv), jnp.bfloat16),
                pltpu.VMEM((_ROWS_24, k_priv), jnp.bfloat16),
            ]
        )
    if has_ext:
        scratch_list.extend(
            [
                pltpu.VMEM((2, 24, SEQ_LEN, k_ext), jnp.bfloat16),
                pltpu.VMEM((_ROWS_24, k_ext), jnp.bfloat16),
            ]
        )
    if not emit_h_all:
        scratch_list.append(pltpu.VMEM((t_total, bt, 128), mat_dtype))  # h_buf

    interpret_arg = _resolve_interpret_arg(interpret)
    res = pl.pallas_call(
        _fwd_kernel,
        name="hydra_event_gru_stem_packed_fwd",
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
    if emit_h_all:
        return res[0], res[1]
    return res, None


def _event_gru_stem_packed_bwd_pallas(
    ev_bt_128: jax.Array,  # [B, 128] u32
    lens_128: jax.Array,  # [B, 128] i32
    h_all_tb: jax.Array,  # [T, B, 128] mat_dtype
    tok_tile_u32: jax.Array,  # [B, 384] u32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
    d_r0_sb: jax.Array,  # [n_sb, 128, W] bf16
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
    w_pub_t: jax.Array,  # [128, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_40: jax.Array,  # [40, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    lut_feat_u32: jax.Array,  # [456, 128] u32
    *,
    t_total: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    eps: float,
    s3_zero_suited_green: bool,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,
    w_censor_8: jax.Array | None = None,
):
    """Single-kernel Option 2C Backward: zero `d_eg_40` HBM traffic, zero carry buffer."""
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_total}"
    bt = _BT_DUAL256
    half_bt = _HALF_BT
    B = ev_bt_128.shape[0]
    assert B >= bt and B % bt == 0, f"Option 2C requires B % 512 == 0, got B={B}"
    W = wout_m.shape[0]
    assert W % 128 == 0, f"Width W={W} must be divisible by 128"
    if retro_residual:
        assert retro_alpha_8 is not None and w_censor_8 is not None
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    n_b = B // bt
    ab_rows = _scatter_ab_rows(t_total)
    t_chunks = _t_chunks_24(t_total)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_info = _tile_info_smem(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    def _bwd_kernel(*refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            h_all_ref,
            tile_hbm_ref,
            meta_hbm_ref,
        ) = refs[idx : idx + 5]
        idx += 5
        priv_hbm_ref: Any = None
        if has_priv:
            priv_hbm_ref = refs[idx]
            idx += 1
        ext_hbm_ref: Any = None
        if has_ext:
            ext_hbm_ref = refs[idx]
            idx += 1
        (
            dr0_hbm_ref,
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
            wp_t_r,
        ) = refs[idx : idx + 12]
        idx += 12
        wpr_t_r: Any = None
        if has_priv:
            wpr_t_r = refs[idx]
            idx += 1
        wext_t_r: Any = None
        if has_ext:
            wext_t_r = refs[idx]
            idx += 1
        pos_40_r, gam_r, lut_r, tile_info_ref = refs[idx : idx + 4]
        idx += 4
        retro_alpha_ref: Any = None
        w_censor_ref: Any = None
        if retro_residual:
            retro_alpha_ref, w_censor_ref = refs[idx], refs[idx + 1]
            idx += 2

        # Output HBM gradient refs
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
        dw_pub_out = refs[idx]
        idx += 1
        dw_priv_out: Any = None
        if has_priv:
            dw_priv_out = refs[idx]
            idx += 1
        dw_ext_out: Any = None
        if has_ext:
            dw_ext_out = refs[idx]
            idx += 1
        dpos_40_out, dgam_8_out = refs[idx], refs[idx + 1]
        idx += 2

        # VMEM scratch refs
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
            dw_pub_acc,
            dpos_40_acc,
            dgam_8_acc,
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
            tile_stage,
            meta_stage,
            dr0_stage,
            s2_tr_buf,
            feat_buf,
            tail_bf_buf,
            rows32_buf,
            s2_pad_buf,
            tok_24_buf,
            pre_24_buf,
            aux_24_buf,
            dma_sems,
        ) = refs[idx : idx + 63]
        idx += 63
        dw_priv_acc: Any = None
        priv_stage: Any = None
        priv_24_buf: Any = None
        if has_priv:
            dw_priv_acc, priv_stage, priv_24_buf = refs[idx], refs[idx + 1], refs[idx + 2]
            idx += 3
        dw_ext_acc: Any = None
        ext_stage: Any = None
        ext_24_buf: Any = None
        if has_ext:
            dw_ext_acc, ext_stage, ext_24_buf = refs[idx], refs[idx + 1], refs[idx + 2]
            idx += 3
        dalpha_acc: Any = None
        dw_censor_acc: Any = None
        ab_retro_buf: Any = None
        if retro_residual:
            dalpha_acc, dw_censor_acc, ab_retro_buf = refs[idx], refs[idx + 1], refs[idx + 2]
            idx += 3
        assert idx == len(refs)

        bi = pl.program_id(0)
        tile_b0 = bi * bt
        max_len = tile_info_ref[0, bi]
        phase = tile_info_ref[1, bi]
        sb_base = tile_info_ref[2, bi]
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
            for slot_b in range(4):
                db4_acc[slot_b, :, :] = jnp.zeros((8, 128), dtype=jnp.float32)
            dw_pub_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dpos_40_acc[...] = jnp.zeros((_SEQ_PAD, W), dtype=jnp.float32)
            dgam_8_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            if has_priv:
                dw_priv_acc[...] = jnp.zeros((W, k_priv), dtype=jnp.float32)
            if has_ext:
                dw_ext_acc[...] = jnp.zeros((W, k_ext), dtype=jnp.float32)
            if retro_residual:
                dalpha_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
                dw_censor_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            wh_t_buf[...] = jnp.swapaxes(wh_ref[...], 0, 1)
            wx_t_buf[...] = jnp.swapaxes(wx_ref[...], 0, 1)

        def _start_bwd_in_gather(slot: int, b_off: Any, n_g: int, sb_off: Any) -> None:
            sem = dma_sems.at[slot]
            g_start = tile_b0 + b_off
            t_dst = tile_stage.at[slot] if n_g == 24 else tile_stage.at[slot, 0:n_g]
            m_dst = meta_stage.at[slot] if n_g == 24 else meta_stage.at[slot, 0:n_g]
            pltpu.make_async_copy(tile_hbm_ref.at[pl.ds(g_start, n_g), :], t_dst, sem).start()
            pltpu.make_async_copy(meta_hbm_ref.at[pl.ds(g_start, n_g), :, :], m_dst, sem).start()
            if has_priv:
                p_dst = priv_stage.at[slot] if n_g == 24 else priv_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(
                    priv_hbm_ref.at[pl.ds(g_start, n_g), :, :], p_dst, sem
                ).start()
            if has_ext:
                e_dst = ext_stage.at[slot] if n_g == 24 else ext_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(ext_hbm_ref.at[pl.ds(g_start, n_g), :, :], e_dst, sem).start()
            if n_g == 24:

                @pl.when(phase == 0)
                def _d24_p0():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 8), :, :], dr0_stage.at[slot, 0:8], sem
                    ).start()

                @pl.when(phase != 0)
                def _d24_p12():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 9), :, :], dr0_stage.at[slot], sem
                    ).start()
            else:

                @pl.when(phase == 1)
                def _d8_p1():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 4), :, :], dr0_stage.at[slot, 0:4], sem
                    ).start()

                @pl.when(phase != 1)
                def _d8_p02():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 3), :, :], dr0_stage.at[slot, 0:3], sem
                    ).start()

        def _wait_bwd_in_gather(slot: int, b_off: Any, n_g: int, sb_off: Any) -> None:
            sem = dma_sems.at[slot]
            g_start = tile_b0 + b_off
            t_dst = tile_stage.at[slot] if n_g == 24 else tile_stage.at[slot, 0:n_g]
            m_dst = meta_stage.at[slot] if n_g == 24 else meta_stage.at[slot, 0:n_g]
            pltpu.make_async_copy(tile_hbm_ref.at[pl.ds(g_start, n_g), :], t_dst, sem).wait()
            pltpu.make_async_copy(meta_hbm_ref.at[pl.ds(g_start, n_g), :, :], m_dst, sem).wait()
            if has_priv:
                p_dst = priv_stage.at[slot] if n_g == 24 else priv_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(priv_hbm_ref.at[pl.ds(g_start, n_g), :, :], p_dst, sem).wait()
            if has_ext:
                e_dst = ext_stage.at[slot] if n_g == 24 else ext_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(ext_hbm_ref.at[pl.ds(g_start, n_g), :, :], e_dst, sem).wait()
            if n_g == 24:

                @pl.when(phase == 0)
                def _w24_p0():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 8), :, :], dr0_stage.at[slot, 0:8], sem
                    ).wait()

                @pl.when(phase != 0)
                def _w24_p12():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 9), :, :], dr0_stage.at[slot], sem
                    ).wait()
            else:

                @pl.when(phase == 1)
                def _w8_p1():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 4), :, :], dr0_stage.at[slot, 0:4], sem
                    ).wait()

                @pl.when(phase != 1)
                def _w8_p02():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 3), :, :], dr0_stage.at[slot, 0:3], sem
                    ).wait()

        # Prefetch input slot 0 immediately; overlap h_tile_buf DMA + ev_tb_buf transpose when active
        _start_bwd_in_gather(0, 0, 24, sb_base)

        wout = wout_ref[...]
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
        z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
        z_t_h = jnp.zeros((t_total if t_total <= _T_TOTAL else 48, 128), dtype=mat_dtype)
        z8_d = jnp.zeros((128 - 3 * _SEQ_PAD, 128), dtype=mat_dtype)
        z48_d = jnp.zeros((128 - 2 * _SEQ_PAD, 128), dtype=mat_dtype)

        @pl.when(n_act_chunks > 0)
        def _prep_active_bwd():
            c_h = pltpu.make_async_copy(
                h_all_ref.at[:, pl.ds(tile_b0, bt), :], h_tile_buf, dma_sems.at[2]
            )
            c_h.start()

            def _tr_ev_bwd(ci_e, _):
                c0 = ci_e * 128
                ev_tb_buf[:, pl.ds(c0, 128)] = jnp.swapaxes(ev_ref[pl.ds(c0, 128), :], 0, 1)

            lax.fori_loop(0, bt // 128, _tr_ev_bwd, None)
            for slot in (0, 1):
                for r0 in range(3 * t_total, ab_rows, 48):
                    step = min(48, ab_rows - r0)
                    ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                    hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
                    if retro_residual:
                        ab_retro_buf[slot, r0 : r0 + step, :] = jnp.zeros(
                            (step, 128), dtype=mat_dtype
                        )
                dtok_buf[slot, 3 * _SEQ_PAD : 128, :] = z8_d
                dtok_buf[slot, 128 + 3 * _SEQ_PAD : 256, :] = z8_d
            for t0, t1 in t_chunks:

                @pl.when(t0 >= max_len)
                def _zero_unused_h_stage_bwd(_t0=t0, _t1=t1):
                    z_ht = jnp.zeros((_t1 - _t0, 128), dtype=mat_dtype)
                    for gi_z in range(24):
                        h_stage[gi_z, _t0:_t1, :] = z_ht

            c_h.wait()

        def _eg_fused_scatter_rmsnorm_bwd_n_games(b0: Any, n_g: int) -> None:
            """Single-pass 6-game fused Event-GRU scatter FWD -> RMSNorm BWD -> scatter BWD.

            Builds `p_n`, `ab_buf[0:2]`, `hp_buf[0:2]` (and `ab_retro_buf[0:2]`, `r0_m`/`r1_m`)
            ONCE per 6-game pair (eliminating 2x Event-GRU scatter recomputation and halving XLU
            transposes), while preserving exact `(pre + pos) + eg` FP32 addition order and full
            `n_rows x W` MXU `dwout_acc` accumulation.
            """
            n_rows = n_g * _SEQ_PAD
            if t_total % 24 == 0:
                n_tc = t_total // 24

                def _stage_tc_bwd(tc, _):
                    t0 = tc * 24

                    @pl.when(t0 < max_len)
                    def _do_stage():
                        if n_g == 24:

                            def _c8_bwd(c8, _):
                                h_stage[pl.ds(c8 * 8, 8), pl.ds(t0, 24), :] = jnp.swapaxes(
                                    h_tile_buf[pl.ds(t0, 24), pl.ds(b0 + c8 * 8, 8), :], 0, 1
                                )

                            lax.fori_loop(0, 3, _c8_bwd, None)
                        else:
                            h_stage[0:8, pl.ds(t0, 24), :] = jnp.swapaxes(
                                h_tile_buf[pl.ds(t0, 24), pl.ds(b0, 8), :], 0, 1
                            )

                lax.fori_loop(0, n_tc, _stage_tc_bwd, None)
            else:
                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _stage_h_bwd(_t0=t0, _t1=t1):
                        if n_g == 24:

                            def _c8_bwd_g(c8, _):
                                h_stage[pl.ds(c8 * 8, 8), _t0:_t1, :] = jnp.swapaxes(
                                    h_tile_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                                )

                            lax.fori_loop(0, 3, _c8_bwd_g, None)
                        else:
                            h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(
                                h_tile_buf[_t0:_t1, pl.ds(b0, 8), :], 0, 1
                            )

            p_n = _pack_scatter_meta_n(
                ev_ref[pl.ds(b0, n_g), :],
                lens_ref[pl.ds(b0, n_g), :],
                t_total=t_total,
                retro_event_pool=retro_event_pool,
                retro_residual=retro_residual,
            )

            def _proj_add_and_rmsnorm_bwd_pair(local_base: Any, n_grp: int) -> None:
                dst_tok = local_base * _SEQ_PAD
                n_r_pair = n_grp * _SEQ_PAD
                w0 = 0
                while w0 < W:
                    w_cur = min(256, W - w0)
                    xg_b_buf[0:n_r_pair, 128 : 128 + w_cur] = lax.dot_general(
                        eg24_buf[pl.ds(dst_tok, n_r_pair), :],
                        wout[w0 : w0 + w_cur, :],
                        (((1,), (1,)), ((), ())),
                        **dot_kw,
                    )

                    def _add_pair_w(gi, _, _w0=w0, _w_cur=w_cur):
                        s_loc = pl.ds(gi * _SEQ_PAD, _SEQ_PAD)
                        s_dst = pl.ds(dst_tok + gi * _SEQ_PAD, _SEQ_PAD)
                        for c_sub in range(0, _w_cur, 128):
                            c0 = _w0 + c_sub
                            eg_f = xg_b_buf[s_loc, 128 + c_sub : 256 + c_sub]
                            if retro_residual:
                                wc_1 = w_censor_ref[:, c0 : c0 + 128][0:1, :]
                                eg_f = eg_f + xg_b_buf[s_loc, 0:128] * wc_1
                            eg_bf = eg_f.astype(jnp.bfloat16)
                            # Exact FWD addition order: (pre + pos) + eg_bf
                            s_f = (
                                pre_24_buf[s_dst, c0 : c0 + 128].astype(jnp.float32)
                                + pos_40_r[:, c0 : c0 + 128].astype(jnp.float32)
                            ) + eg_bf.astype(jnp.float32)
                            pre_24_buf[s_dst, c0 : c0 + 128] = s_f.astype(jnp.bfloat16)

                    lax.fori_loop(0, n_grp, _add_pair_w, None)
                    w0 += w_cur

                _rmsnorm_bwd_n_games(
                    pre_24_buf,
                    aux_24_buf,
                    gam_r,
                    dgam_8_acc,
                    dpos_40_acc,
                    g_start=local_base,
                    n_g=n_grp,
                    W=W,
                    eps=eps,
                )
                d_pre_pair = pre_24_buf[pl.ds(dst_tok, n_r_pair), :]
                d_pre_m = d_pre_pair.astype(mat_dtype) if fp32_matmul else d_pre_pair
                deg24_buf[pl.ds(dst_tok, n_r_pair), :] = lax.dot_general(
                    d_pre_m, wout, (((1,), (0,)), ((), ())), **dot_kw
                ).astype(mat_dtype)

            if retro_residual:
                retro_alpha_1 = retro_alpha_ref[...][0:1, :]
                ones_row0_8x128 = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(
                    mat_dtype
                )
                row0_m = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(jnp.float32)
                z8_f32 = jnp.zeros((8, 128), dtype=jnp.float32)

                def _accum_dw_censor_grp(
                    local_src: Any, c_rate_3g: jax.Array, n_r: int, z_pad_d: jax.Array
                ) -> None:
                    c_r0_m = (c_rate_3g * row0_m).astype(mat_dtype)
                    r_start = local_src * _SEQ_PAD
                    for w0 in range(0, W, 128):
                        d_slice = pre_24_buf[pl.ds(r_start, n_r), w0 : w0 + 128]
                        d_m = d_slice.astype(mat_dtype) if fp32_matmul else d_slice
                        d_w = jnp.concatenate([d_m, z_pad_d], axis=0)
                        dw_censor_acc[:, w0 : w0 + 128] = dw_censor_acc[
                            :, w0 : w0 + 128
                        ] + lax.dot_general(c_r0_m, d_w, (((1,), (0,)), ((), ())), **dot_kw)

                def _finish_res_slot_bwd(
                    s_i: int,
                    d_off: Any,
                    r_dc_off: int,
                    n_r: int,
                    dh_sub: Any,
                    g0: int,
                    g1: int,
                    g2: int | None,
                    pad_tail: bool,
                ) -> None:
                    da_s = z8_f32
                    for r0 in range(0, n_r, _SEQ_PAD):
                        r_g = dc2_buf[r_dc_off + r0 : r_dc_off + r0 + _SEQ_PAD, :]
                        de0_g = deg24_buf[pl.ds(d_off + r0, _SEQ_PAD), 0:128].astype(jnp.float32)
                        prod_g = de0_g * r_g
                        da_s = da_s + _sum_v(prod_g[0:32, :]) + prod_g[32:40, :]
                    dalpha_acc[...] = dalpha_acc[...] + da_s

                    dtok_buf[s_i, 0:n_r, :] = deg24_buf[pl.ds(d_off, n_r), 0:128]
                    dtok_buf[s_i, 128 : 128 + n_r, :] = deg24_buf[pl.ds(d_off, n_r), 128:256]
                    if pad_tail:
                        dtok_buf[s_i, n_r:128, :] = z48_d
                        dtok_buf[s_i, 128 + n_r : 256, :] = z48_d
                    dh_base = lax.dot_general(
                        ab_buf[s_i, :, :], dtok_buf[s_i, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    )
                    xg_a_buf[0:t_total, 0:128] = dh_base[0:t_total, :]
                    xg_a_buf[0:t_total, 128:256] = dh_base[t_total : 2 * t_total, :]
                    if g2 is not None:
                        xg_a_buf[0:t_total, 256:384] = dh_base[2 * t_total : 3 * t_total, :]

                    for r0 in range(0, n_r, _SEQ_PAD):
                        dtok_buf[s_i, r0 : r0 + _SEQ_PAD, :] = (
                            deg24_buf[pl.ds(d_off + r0, _SEQ_PAD), 0:128].astype(jnp.float32)
                            * retro_alpha_1
                        ).astype(mat_dtype)
                    dh_retro = lax.dot_general(
                        ab_retro_buf[s_i, :, :],
                        dtok_buf[s_i, 0:128, :],
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    u_a_buf[0:t_total, 0:128] = dh_retro[0:t_total, :]
                    u_a_buf[0:t_total, 128:256] = dh_retro[t_total : 2 * t_total, :]
                    if g2 is not None:
                        u_a_buf[0:t_total, 256:384] = dh_retro[2 * t_total : 3 * t_total, :]

                    for t0, t1 in t_chunks:
                        dh_sub[g0, t0:t1, :] = (
                            xg_a_buf[t0:t1, 0:128] + u_a_buf[t0:t1, 0:128]
                        ).astype(mat_dtype)
                        dh_sub[g1, t0:t1, :] = (
                            xg_a_buf[t0:t1, 128:256] + u_a_buf[t0:t1, 128:256]
                        ).astype(mat_dtype)
                        if g2 is not None:
                            dh_sub[g2, t0:t1, :] = (
                                xg_a_buf[t0:t1, 256:384] + u_a_buf[t0:t1, 256:384]
                            ).astype(mat_dtype)

                def _res_fused_pair(
                    p_sub: jax.Array,
                    h_sub: Any,
                    dh_sub: Any,
                    local_base: Any,
                    n_r: int,
                    n_grp: int,
                    a0: int,
                    a1: int,
                    a2: int | None,
                    b0_i: int | None,
                    b1_i: int | None,
                    b2_i: int | None,
                ) -> None:
                    dst_tok = local_base * _SEQ_PAD
                    c_r0 = _build_a_both_3g_T_into(
                        p_sub,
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
                        h_sub,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_residual=True,
                        ab_retro_buf=ab_retro_buf,
                    )
                    assert c_r0 is not None
                    c_col0 = lax.dot_general(
                        jnp.broadcast_to(c_r0, (8, 128)).astype(mat_dtype),
                        ones_row0_8x128,
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    xg_b_buf[0:n_r, 0:128] = c_col0[0:n_r, :]

                    has_s1 = (b0_i is not None) and (b1_i is not None)
                    c_r1: jax.Array | None = None
                    if has_s1:
                        assert b0_i is not None and b1_i is not None
                        c_r1 = _build_a_both_3g_T_into(
                            p_sub,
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
                            h_sub,
                            z_t_h,
                            ab_buf,
                            hp_buf,
                            1,
                            t_total=t_total,
                            mat_dtype=mat_dtype,
                            retro_residual=True,
                            ab_retro_buf=ab_retro_buf,
                        )
                        assert c_r1 is not None
                        c_col1 = lax.dot_general(
                            jnp.broadcast_to(c_r1, (8, 128)).astype(mat_dtype),
                            ones_row0_8x128,
                            (((0,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        xg_b_buf[n_r : 2 * n_r, 0:128] = c_col1[0:n_r, :]

                    # Keep r0_m in dc2_buf[0:n_r] and r1_m in dc2_buf[128:128+n_r] for dalpha_acc
                    tb0 = lax.dot_general(
                        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    r0_m = lax.dot_general(
                        ab_retro_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    dc2_buf[0:n_r, :] = r0_m[0:n_r, :]
                    dc2_buf[256 : 256 + n_r, :] = tb0[0:n_r, :]
                    eg24_buf[pl.ds(dst_tok, n_r), 128:256] = tb0[128 : 128 + n_r, :].astype(
                        mat_dtype
                    )
                    for r_off in range(0, n_r, _SEQ_PAD):
                        eg24_buf[pl.ds(dst_tok + r_off, _SEQ_PAD), 0:128] = (
                            dc2_buf[256 + r_off : 256 + r_off + _SEQ_PAD, :]
                            + dc2_buf[r_off : r_off + _SEQ_PAD, :] * retro_alpha_1
                        ).astype(mat_dtype)

                    if has_s1:
                        tb1 = lax.dot_general(
                            ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                        )
                        r1_m = lax.dot_general(
                            ab_retro_buf[1, :, :],
                            hp_buf[1, :, :],
                            (((0,), (0,)), ((), ())),
                            **dot_kw,
                        )
                        dc2_buf[128 : 128 + n_r, :] = r1_m[0:n_r, :]
                        dc2_buf[256 : 256 + n_r, :] = tb1[0:n_r, :]
                        eg24_buf[pl.ds(dst_tok + n_r, n_r), 128:256] = tb1[
                            128 : 128 + n_r, :
                        ].astype(mat_dtype)
                        for r_off in range(0, n_r, _SEQ_PAD):
                            eg24_buf[pl.ds(dst_tok + n_r + r_off, _SEQ_PAD), 0:128] = (
                                dc2_buf[256 + r_off : 256 + r_off + _SEQ_PAD, :]
                                + dc2_buf[128 + r_off : 128 + r_off + _SEQ_PAD, :] * retro_alpha_1
                            ).astype(mat_dtype)

                    _proj_add_and_rmsnorm_bwd_pair(local_base, n_grp)

                    pad_tail = not has_s1
                    _accum_dw_censor_grp(local_base, c_r0, n_r, z48_d if pad_tail else z8_d)
                    _finish_res_slot_bwd(0, dst_tok, 0, n_r, dh_sub, a0, a1, a2, pad_tail)
                    if has_s1:
                        assert b0_i is not None and b1_i is not None and c_r1 is not None
                        _accum_dw_censor_grp(local_base + 3, c_r1, n_r, z8_d)
                        _finish_res_slot_bwd(
                            1, dst_tok + n_r, 128, n_r, dh_sub, b0_i, b1_i, b2_i, False
                        )

                n_r3 = 3 * _SEQ_PAD
                if n_g == 24:

                    def _res_pair_loop(pi, _):
                        g_b = pi * 6
                        p6 = jnp.where(
                            pi == 0,
                            p_n[0:6, :],
                            jnp.where(
                                pi == 1,
                                p_n[6:12, :],
                                jnp.where(pi == 2, p_n[12:18, :], p_n[18:24, :]),
                            ),
                        )
                        _res_fused_pair(
                            p6,
                            h_stage.at[pl.ds(g_b, 6)],
                            dh_stage.at[pl.ds(g_b, 6)],
                            g_b,
                            n_r3,
                            6,
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                        )

                    lax.fori_loop(0, 4, _res_pair_loop, None)
                else:
                    _res_fused_pair(p_n, h_stage, dh_stage, 0, n_r3, 6, 0, 1, 2, 3, 4, 5)
                    _res_fused_pair(
                        p_n, h_stage, dh_stage, 6, 2 * _SEQ_PAD, 2, 6, 7, None, None, None, None
                    )
            else:

                def _std_fused_pair(
                    p_sub: jax.Array,
                    h_sub: Any,
                    dh_sub: Any,
                    local_base: Any,
                    a0: int,
                    a1: int,
                    a2: int,
                    b0_i: int,
                    b1_i: int,
                    b2_i: int,
                ) -> None:
                    dst_tok = local_base * _SEQ_PAD
                    _build_a_both_3g_T_into(
                        p_sub,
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
                        h_sub,
                        z_t_h,
                        ab_buf,
                        hp_buf,
                        0,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        retro_event_pool=retro_event_pool,
                    )
                    _build_a_both_3g_T_into(
                        p_sub,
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
                        h_sub,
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
                    eg24_buf[pl.ds(dst_tok, n_r), 0:128] = tb0[0:n_r, :]
                    eg24_buf[pl.ds(dst_tok, n_r), 128:256] = tb0[128 : 128 + n_r, :]
                    eg24_buf[pl.ds(dst_tok + n_r, n_r), 0:128] = tb1[0:n_r, :]
                    eg24_buf[pl.ds(dst_tok + n_r, n_r), 128:256] = tb1[128 : 128 + n_r, :]

                    _proj_add_and_rmsnorm_bwd_pair(local_base, 6)

                    dtok_buf[0, 0:n_r, :] = deg24_buf[pl.ds(dst_tok, n_r), 0:128]
                    dtok_buf[0, 128 : 128 + n_r, :] = deg24_buf[pl.ds(dst_tok, n_r), 128:256]
                    dtok_buf[1, 0:n_r, :] = deg24_buf[pl.ds(dst_tok + n_r, n_r), 0:128]
                    dtok_buf[1, 128 : 128 + n_r, :] = deg24_buf[pl.ds(dst_tok + n_r, n_r), 128:256]
                    dh0 = lax.dot_general(
                        ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    dh1 = lax.dot_general(
                        ab_buf[1, :, :], dtok_buf[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    dh_sub[a0, :, :] = dh0[0:t_total, :]
                    dh_sub[a1, :, :] = dh0[t_total : 2 * t_total, :]
                    dh_sub[a2, :, :] = dh0[2 * t_total : 3 * t_total, :]
                    dh_sub[b0_i, :, :] = dh1[0:t_total, :]
                    dh_sub[b1_i, :, :] = dh1[t_total : 2 * t_total, :]
                    dh_sub[b2_i, :, :] = dh1[2 * t_total : 3 * t_total, :]

                if n_g == 24:

                    def _std_pair_loop(pi, _):
                        g_b = pi * 6
                        p6 = jnp.where(
                            pi == 0,
                            p_n[0:6, :],
                            jnp.where(
                                pi == 1,
                                p_n[6:12, :],
                                jnp.where(pi == 2, p_n[12:18, :], p_n[18:24, :]),
                            ),
                        )
                        _std_fused_pair(
                            p6,
                            h_stage.at[pl.ds(g_b, 6)],
                            dh_stage.at[pl.ds(g_b, 6)],
                            g_b,
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                        )

                    lax.fori_loop(0, 4, _std_pair_loop, None)
                else:
                    _std_fused_pair(p_n, h_stage, dh_stage, 0, 0, 1, 2, 3, 4, 5)
                    n_r2 = 2 * _SEQ_PAD
                    _build_a_both_3g_T_into(
                        p_n,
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

                    _proj_add_and_rmsnorm_bwd_pair(6, 2)

                    dtok_buf[0, 0:n_r2, :] = deg24_buf[240 : 240 + n_r2, 0:128]
                    dtok_buf[0, n_r2:128, :] = z48_d
                    dtok_buf[0, 128 : 128 + n_r2, :] = deg24_buf[240 : 240 + n_r2, 128:256]
                    dtok_buf[0, 128 + n_r2 : 256, :] = z48_d
                    dh0 = lax.dot_general(
                        ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
                    ).astype(mat_dtype)
                    dh_stage[6, :, :] = dh0[0:t_total, :]
                    dh_stage[7, :, :] = dh0[t_total : 2 * t_total, :]

            d_pre_n = pre_24_buf[0:n_rows, :]
            d_pre_m = d_pre_n.astype(mat_dtype) if fp32_matmul else d_pre_n
            dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                d_pre_m, eg24_buf[0:n_rows, :], (((0,), (0,)), ((), ())), **dot_kw
            )

            if t_total % 24 == 0:
                n_tc = t_total // 24

                def _scatter_tc_bwd(tc, _):
                    t0 = tc * 24

                    @pl.when(t0 < max_len)
                    def _do_scatter():
                        if n_g == 24:

                            def _c8_sc(c8, _):
                                dh_buf[pl.ds(t0, 24), pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                                    dh_stage[pl.ds(c8 * 8, 8), pl.ds(t0, 24), :], 0, 1
                                )

                            lax.fori_loop(0, 3, _c8_sc, None)
                        else:
                            dh_buf[pl.ds(t0, 24), pl.ds(b0, 8), :] = jnp.swapaxes(
                                dh_stage[0:8, pl.ds(t0, 24), :], 0, 1
                            )

                lax.fori_loop(0, n_tc, _scatter_tc_bwd, None)
            else:
                for t0, t1 in t_chunks:

                    @pl.when(t0 < max_len)
                    def _scatter_dh(_t0=t0, _t1=t1):
                        if n_g == 24:

                            def _c8_sc_g(c8, _):
                                dh_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                                    dh_stage[pl.ds(c8 * 8, 8), _t0:_t1, :], 0, 1
                                )

                            lax.fori_loop(0, 3, _c8_sc_g, None)
                        else:
                            dh_buf[_t0:_t1, pl.ds(b0, 8), :] = jnp.swapaxes(
                                dh_stage[0:8, _t0:_t1, :], 0, 1
                            )

        def _fused_bwd_step_n_games(slot: Any, b0: Any, n_g: int) -> None:
            n_rows = n_g * _SEQ_PAD
            _unpack_packed_n_to_tok40(
                tile_stage,
                meta_stage,
                priv_stage,
                ext_stage,
                slot,
                tok_24_buf,
                priv_24_buf,
                ext_24_buf,
                s2_tr_buf,
                feat_buf,
                tail_bf_buf,
                rows32_buf,
                s2_pad_buf,
                lut_r,
                n_g=n_g,
                k_pub=k_pub,
                k_priv=k_priv,
                k_ext=k_ext,
                has_priv=has_priv,
                has_ext=has_ext,
                s3_zero_suited_green=s3_zero_suited_green,
            )
            sp_f32 = lax.dot_general(
                tok_24_buf[0:n_rows, :],
                wp_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if has_priv:
                sp_f32 = sp_f32 + lax.dot_general(
                    priv_24_buf[0:n_rows, :],
                    wpr_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            if has_ext:
                sp_f32 = sp_f32 + lax.dot_general(
                    ext_24_buf[0:n_rows, :],
                    wext_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            pre_24_buf[0:n_rows, :] = sp_f32.astype(jnp.bfloat16)

            # Unpack dr0_stage[slot] into aux_24_buf ONCE before RMSNorm BWD
            _unpack_dr0_sb_to_24(dr0_stage, slot, aux_24_buf, phase, n_g=n_g, W=W)

            @pl.when(n_act_chunks > 0)
            def _active_fused_bwd():
                _eg_fused_scatter_rmsnorm_bwd_n_games(b0, n_g)

            @pl.when(n_act_chunks == 0)
            def _empty_stem_only_bwd():
                def _add_g_pos(gi, _):
                    s_r = pl.ds(gi * _SEQ_PAD, _SEQ_PAD)
                    for c0 in range(0, W, 128):
                        s_f = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32) + pos_40_r[
                            :, c0 : c0 + 128
                        ].astype(jnp.float32)
                        pre_24_buf[s_r, c0 : c0 + 128] = s_f.astype(jnp.bfloat16)

                lax.fori_loop(0, n_g, _add_g_pos, None)
                _rmsnorm_bwd_n_games(
                    pre_24_buf,
                    aux_24_buf,
                    gam_r,
                    dgam_8_acc,
                    dpos_40_acc,
                    g_start=0,
                    n_g=n_g,
                    W=W,
                    eps=eps,
                )

            # Full-width Stem weight gradient GEMMs (unconditional for active & empty tiles)
            dw_pub_acc[...] = dw_pub_acc[...] + lax.dot_general(
                pre_24_buf[0:n_rows, :],
                tok_24_buf[0:n_rows, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if has_priv:
                dw_priv_acc[...] = dw_priv_acc[...] + lax.dot_general(
                    pre_24_buf[0:n_rows, :],
                    priv_24_buf[0:n_rows, :],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            if has_ext:
                dw_ext_acc[...] = dw_ext_acc[...] + lax.dot_general(
                    pre_24_buf[0:n_rows, :],
                    ext_24_buf[0:n_rows, :],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

        # Phase 1: 2-slot pipelined 24-game + 8-game Stem & Event-GRU Scatter Backward
        sb_t = sb_base + _N_24 * 8

        def _bwd_24_pipelined(g24, _):
            b0 = g24 * 24
            cur_slot = g24 & jnp.int32(1)
            b_next = jnp.minimum((g24 + jnp.int32(1)) * 24, (_N_24 - 1) * 24)
            sb_cur = sb_base + g24 * 8
            sb_next = sb_base + jnp.minimum(g24 + jnp.int32(1), jnp.int32(_N_24 - 1)) * 8

            @pl.when((g24 + 1 < _N_24) & (cur_slot == 0))
            def _pref_s1():
                _start_bwd_in_gather(1, b_next, 24, sb_next)

            @pl.when((g24 + 1 < _N_24) & (cur_slot == 1))
            def _pref_s0():
                _start_bwd_in_gather(0, b_next, 24, sb_next)

            @pl.when(g24 == _N_24 - 1)
            def _pref_tail():
                _start_bwd_in_gather(1, _B_TAIL, _N_TAIL, sb_t)

            @pl.when(cur_slot == 0)
            def _wait_s0():
                _wait_bwd_in_gather(0, b0, 24, sb_cur)

            @pl.when(cur_slot == 1)
            def _wait_s1():
                _wait_bwd_in_gather(1, b0, 24, sb_cur)

            _fused_bwd_step_n_games(cur_slot, b0, 24)

        lax.fori_loop(0, _N_24, _bwd_24_pipelined, None)

        _wait_bwd_in_gather(1, _B_TAIL, _N_TAIL, sb_t)
        _fused_bwd_step_n_games(1, _B_TAIL, _N_TAIL)

        # Phase 3: Reverse Sliding-Window Conv Remat + Dual-256 Ping-Pong GRU/Conv/Emb Backward
        @pl.when(n_act_chunks > 0)
        def _run_gru_phase3_bwd():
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
            oh_shift, oh_mask, oh_target = _build_oh128_unpack_tables()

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
            pairs: list[tuple[Any, Any]] = [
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
            ]
            if retro_residual:
                pairs.extend([(dalpha_acc, dalpha_out), (dw_censor_acc, dw_censor_out)])
            pairs.append((dw_pub_acc, dw_pub_out))
            if has_priv:
                pairs.append((dw_priv_acc, dw_priv_out))
            if has_ext:
                pairs.append((dw_ext_acc, dw_ext_out))
            pairs.extend([(dpos_40_acc, dpos_40_out), (dgam_8_acc, dgam_8_out)])
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx_c])
                for idx_c, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    in_specs: list[Any] = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    call_args: list[Any] = [ev_bt_128, lens_128, h_all_tb, tok_tile_u32, tok_meta_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        call_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        call_args.append(ext_bf16)
    in_specs.extend(
        [
            pl.BlockSpec(memory_space=pltpu.HBM),  # dr0_hbm_ref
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
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
        ]
    )
    call_args.extend(
        [
            d_r0_sb,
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
            w_pub_t,
        ]
    )
    if has_priv:
        in_specs.append(pl.BlockSpec((k_priv, W), lambda bi: (0, 0)))
        call_args.append(w_priv_t)
    if has_ext:
        in_specs.append(pl.BlockSpec((k_ext, W), lambda bi: (0, 0)))
        call_args.append(w_ext_t)
    in_specs.extend(
        [
            pl.BlockSpec((_SEQ_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((PACKED_FEAT_LUT_ROWS, 128), lambda bi: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ]
    )
    call_args.extend([pos_40, gam_8, lut_feat_u32, tile_info])
    if retro_residual:
        in_specs.extend(
            [
                pl.BlockSpec((8, 128), lambda bi: (0, 0)),
                pl.BlockSpec((8, W), lambda bi: (0, 0)),
            ]
        )
        call_args.extend([retro_alpha_8, w_censor_8])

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
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((8, 128), jnp.float32),
                jax.ShapeDtypeStruct((8, W), jnp.float32),
            ]
        )
    out_shape_list.append(jax.ShapeDtypeStruct((W, 128), jnp.float32))
    if has_priv:
        out_shape_list.append(jax.ShapeDtypeStruct((W, k_priv), jnp.float32))
    if has_ext:
        out_shape_list.append(jax.ShapeDtypeStruct((W, k_ext), jnp.float32))
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((_SEQ_PAD, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
        ]
    )
    n_flush_sems = max(len(out_shape_list), 3)
    out_specs = tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(len(out_shape_list)))

    scratch_list: list[Any] = [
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
        pltpu.VMEM((W, 128), jnp.float32),  # dw_pub_acc
        pltpu.VMEM((_SEQ_PAD, W), jnp.float32),  # dpos_40_acc
        pltpu.VMEM((8, W), jnp.float32),  # dgam_8_acc
        pltpu.VMEM((128, bt), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((t_total, bt, 128), mat_dtype),  # h_tile_buf
        pltpu.VMEM((t_total, bt, 128), mat_dtype),  # dh_buf
        pltpu.VMEM((2, _T_CHUNK * bt, 128), mat_dtype),  # oh128_win
        pltpu.VMEM((2, _T_CHUNK * bt, 128), jnp.float32),  # x0_win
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
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_a
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_b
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
        pltpu.VMEM((24, t_total, 128), mat_dtype),  # h_stage
        pltpu.VMEM((24, t_total, 128), mat_dtype),  # dh_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((2, 256, 128), mat_dtype),  # dtok_buf
        pltpu.VMEM((_ROWS_24, 256), mat_dtype),  # eg24_buf
        pltpu.VMEM((_ROWS_24, 256), mat_dtype),  # deg24_buf
        pltpu.VMEM((2, 24, TOK_TILE_U32_COLS), jnp.uint32),  # tile_stage
        pltpu.VMEM((2, 24, TOK_META_ROWS, 128), jnp.bfloat16),  # meta_stage
        pltpu.VMEM((2, 9, 128, W), jnp.bfloat16),  # dr0_stage
        pltpu.VMEM((128, 128), jnp.uint32),  # s2_tr_buf
        pltpu.VMEM((128, 128), jnp.bfloat16),  # feat_buf
        pltpu.VMEM((64, 128), jnp.bfloat16),  # tail_bf_buf
        pltpu.VMEM((6 * 128, 128), jnp.bfloat16),  # rows32_buf
        pltpu.VMEM((24, 128), jnp.uint32),  # s2_pad_buf
        pltpu.VMEM((_ROWS_24, 128), jnp.bfloat16),  # tok_24_buf
        pltpu.VMEM((_ROWS_24, W), jnp.bfloat16),  # pre_24_buf
        pltpu.VMEM((_ROWS_24, W), jnp.bfloat16),  # aux_24_buf
        pltpu.SemaphoreType.DMA((n_flush_sems,)),  # dma_sems
    ]
    if has_priv:
        scratch_list.extend(
            [
                pltpu.VMEM((W, k_priv), jnp.float32),
                pltpu.VMEM((2, 24, SEQ_LEN, k_priv), jnp.bfloat16),
                pltpu.VMEM((_ROWS_24, k_priv), jnp.bfloat16),
            ]
        )
    if has_ext:
        scratch_list.extend(
            [
                pltpu.VMEM((W, k_ext), jnp.float32),
                pltpu.VMEM((2, 24, SEQ_LEN, k_ext), jnp.bfloat16),
                pltpu.VMEM((_ROWS_24, k_ext), jnp.bfloat16),
            ]
        )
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
        name="hydra_event_gru_stem_packed_bwd",
        out_shape=tuple(out_shape_list),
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


def _prep_gru_stem_inputs(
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
    stem_w: jax.Array,
    w_ext: jax.Array | None,
    pos_emb: jax.Array,
    gamma: jax.Array,
    *,
    k_pub: int,
    has_priv: bool,
    fp32_matmul: bool,
    retro_event_pool: bool,
    retro_residual: bool,
):
    """Prepare all Event-GRU + Packed-Stem inputs/weights/tables once per call."""
    B, T = events_u32.shape
    t_total = int(T)
    assert t_total in _SUPPORTED_T_TOTALS, f"Expected T in {_SUPPORTED_T_TOTALS}, got {t_total}"
    assert B >= _BT_DUAL256 and B % _BT_DUAL256 == 0, (
        f"Option 2C fused Event-GRU+Stem requires B % 512 == 0, got B={B}"
    )
    W = w_out_proj.shape[0]
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    zero_m = jnp.zeros((), dtype=mat_dtype)

    ev_u32 = events_u32.astype(jnp.uint32)
    l_i32 = jnp.clip(event_lens.astype(jnp.int32), 0, t_total)
    if retro_residual:
        next_info, has_next = compute_next_info(ev_u32, l_i32, return_has_next=True)
        ev_u32 = (
            (ev_u32 & jnp.uint32(0xC03FFFFF))
            | ((next_info.astype(jnp.uint32) & jnp.uint32(0x7F)) << jnp.uint32(22))
            | (has_next.astype(jnp.uint32) << jnp.uint32(29))
        )
    elif retro_event_pool:
        next_info = compute_next_info(ev_u32, l_i32)
        ev_u32 = (ev_u32 & jnp.uint32(0xE03FFFFF)) | (
            (next_info.astype(jnp.uint32) & jnp.uint32(0x7F)) << jnp.uint32(22)
        )
    ev_bt_128 = jnp.pad(ev_u32, ((0, 0), (0, 128 - t_total)))
    lens_128 = jnp.broadcast_to(l_i32[:, None], (B, 128))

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

    w_pub_t = jnp.swapaxes(stem_w[:, :k_pub].astype(jnp.bfloat16), 0, 1)
    if k_pub < 128:
        w_pub_t = jnp.pad(w_pub_t, ((0, 128 - k_pub), (0, 0)), constant_values=jnp.bfloat16(0.0))
    w_priv_t = jnp.swapaxes(stem_w[:, k_pub:].astype(jnp.bfloat16), 0, 1) if has_priv else None
    w_ext_t = jnp.swapaxes(w_ext.astype(jnp.bfloat16), 0, 1) if w_ext is not None else None
    pos_40 = jnp.pad(
        pos_emb.astype(jnp.bfloat16), ((0, 1), (0, 0)), constant_values=jnp.bfloat16(0.0)
    )
    gam_8 = jnp.broadcast_to(gamma.astype(jnp.bfloat16)[None, :], (8, W))
    lut_feat_u32 = jnp.asarray(_PACKED_FEAT_LUT_U32_NP)
    return (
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
    )


@partial(
    jax.custom_vjp,
    nondiff_argnums=(22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33),
)
def _event_gru_stem_packed_op(
    # Differentiable Event-GRU params (0..9, plus optional 10..11)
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
    retro_alpha: jax.Array | None,
    w_censor: jax.Array | None,
    # Differentiable Stem params (12..15)
    stem_w: jax.Array,
    pos_emb: jax.Array,
    gamma: jax.Array,
    w_ext: jax.Array | None,
    # Non-differentiable integer/bitcast inputs (16..21)
    events_u32: jax.Array,
    event_lens: jax.Array,
    tok_tile_u32: jax.Array,
    tok_meta_u16: jax.Array,
    priv_u16: jax.Array | None,
    ext_u16: jax.Array | None,
    # Static nondiff args (22..33)
    n_sb: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    eps: float,
    s3_zero_suited_green: bool,
    fp32_matmul: bool,
    retro_event_pool: bool,
    retro_residual: bool,
    interpret: bool | Any,
    lp_scheduler: bool | None,
    t_total: int,
) -> jax.Array:
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    W = w_out_proj.shape[0]
    (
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
    ) = _prep_gru_stem_inputs(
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
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        k_pub=k_pub,
        has_priv=has_priv,
        fp32_matmul=fp32_matmul,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
    )
    retro_alpha_8 = (
        jnp.broadcast_to(retro_alpha.astype(jnp.float32)[None, :], (8, 128))
        if (retro_residual and retro_alpha is not None)
        else None
    )
    w_censor_8 = (
        jnp.broadcast_to(w_censor.astype(jnp.float32)[None, :], (8, W))
        if (retro_residual and w_censor is not None)
        else None
    )
    r0_sb, _ = _event_gru_stem_packed_fwd_pallas(
        ev_bt_128,
        lens_128,
        tok_tile_u32,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
        t_total=t_total,
        n_sb=n_sb,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        emit_h_all=False,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        retro_alpha_8=retro_alpha_8,
        w_censor_8=w_censor_8,
    )
    return r0_sb


def _event_gru_stem_packed_fwd(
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
    stem_w,
    pos_emb,
    gamma,
    w_ext,
    events_u32,
    event_lens,
    tok_tile_u32,
    tok_meta_u16,
    priv_u16,
    ext_u16,
    n_sb,
    k_pub,
    k_priv,
    k_ext,
    eps,
    s3_zero_suited_green,
    fp32_matmul,
    retro_event_pool,
    retro_residual,
    interpret,
    lp_scheduler,
    t_total,
):
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    W = w_out_proj.shape[0]
    (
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
    ) = _prep_gru_stem_inputs(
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
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        k_pub=k_pub,
        has_priv=has_priv,
        fp32_matmul=fp32_matmul,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
    )
    retro_alpha_8 = (
        jnp.broadcast_to(retro_alpha.astype(jnp.float32)[None, :], (8, 128))
        if (retro_residual and retro_alpha is not None)
        else None
    )
    w_censor_8 = (
        jnp.broadcast_to(w_censor.astype(jnp.float32)[None, :], (8, W))
        if (retro_residual and w_censor is not None)
        else None
    )
    r0_sb, h_all_tb = _event_gru_stem_packed_fwd_pallas(
        ev_bt_128,
        lens_128,
        tok_tile_u32,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
        t_total=t_total,
        n_sb=n_sb,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        emit_h_all=True,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        retro_alpha_8=retro_alpha_8,
        w_censor_8=w_censor_8,
    )
    assert h_all_tb is not None
    # Zero-element dtype carriers preserve exact param dtypes without extra HBM
    dts = (
        jnp.empty((0,), dtype=emb_table.dtype),
        jnp.empty((0,), dtype=dw1_w.dtype),
        jnp.empty((0,), dtype=dw1_b.dtype),
        jnp.empty((0,), dtype=dw2_w.dtype),
        jnp.empty((0,), dtype=dw2_b.dtype),
        jnp.empty((0,), dtype=gru_wx.dtype),
        jnp.empty((0,), dtype=gru_wh.dtype),
        jnp.empty((0,), dtype=gru_bx.dtype),
        jnp.empty((0,), dtype=gru_bh.dtype),
        jnp.empty((0,), dtype=w_out_proj.dtype),
        jnp.empty((0,), dtype=retro_alpha.dtype)
        if (retro_residual and retro_alpha is not None)
        else None,
        jnp.empty((0,), dtype=w_censor.dtype)
        if (retro_residual and w_censor is not None)
        else None,
        jnp.empty((0,), dtype=stem_w.dtype),
        jnp.empty((0,), dtype=pos_emb.dtype),
        jnp.empty((0,), dtype=gamma.dtype),
        jnp.empty((0,), dtype=w_ext.dtype) if (has_ext and w_ext is not None) else None,
    )
    res = (
        ev_bt_128,
        lens_128,
        h_all_tb,
        tok_tile_u32,
        tok_meta_u16,
        priv_u16,
        ext_u16 if has_ext else None,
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
        w_censor_8,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
        dts,
    )
    return r0_sb, res


def _event_gru_stem_packed_bwd(
    n_sb,
    k_pub,
    k_priv,
    k_ext,
    eps,
    s3_zero_suited_green,
    fp32_matmul,
    retro_event_pool,
    retro_residual,
    interpret,
    lp_scheduler,
    t_total,
    res,
    d_r0_sb,
):
    del n_sb
    (
        ev_bt_128,
        lens_128,
        h_all_tb,
        tok_tile_u32,
        tok_meta_u16,
        priv_u16,
        ext_u16,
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
        w_censor_8,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
        dts,
    ) = res
    has_priv = priv_u16 is not None
    has_ext = ext_u16 is not None
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    d_r0_bf = d_r0_sb if d_r0_sb.dtype == jnp.bfloat16 else d_r0_sb.astype(jnp.bfloat16)

    outs = _event_gru_stem_packed_bwd_pallas(
        ev_bt_128,
        lens_128,
        h_all_tb,
        tok_tile_u32,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
        d_r0_bf,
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
        t_total=t_total,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        retro_alpha_8=retro_alpha_8,
        w_censor_8=w_censor_8,
    )

    (
        d_emb128,
        d_dw1w_5x8,
        d_dw1b_8,
        d_dw2w_5x8,
        d_dw2b_8,
        d_wx,
        d_wh,
        d_bx8,
        d_bh8,
        d_wout,
    ) = outs[0:10]
    o_i = 10
    d_alpha8 = outs[o_i] if retro_residual else None
    d_wcensor8 = outs[o_i + 1] if retro_residual else None
    if retro_residual:
        o_i += 2
    dw_pub_raw = outs[o_i]
    o_i += 1
    dw_priv_raw = outs[o_i] if has_priv else None
    if has_priv:
        o_i += 1
    dw_ext_raw = outs[o_i] if has_ext else None
    if has_ext:
        o_i += 1
    dpos_40 = outs[o_i]
    dgam_8 = outs[o_i + 1]

    d_emb = d_emb128[:_EMB_ROWS, :].astype(dts[0].dtype)
    d_dw1_w = jnp.sum(d_dw1w_5x8, axis=1).astype(dts[1].dtype)
    d_dw1_b = jnp.sum(d_dw1b_8, axis=0).astype(dts[2].dtype)
    d_dw2_w = jnp.sum(d_dw2w_5x8, axis=1).astype(dts[3].dtype)
    d_dw2_b = jnp.sum(d_dw2b_8, axis=0).astype(dts[4].dtype)
    d_gru_wx = d_wx.astype(dts[5].dtype)
    d_gru_wh = d_wh.astype(dts[6].dtype)
    d_gru_bx = jnp.sum(d_bx8, axis=0).astype(dts[7].dtype)
    d_gru_bh = jnp.sum(d_bh8, axis=0).astype(dts[8].dtype)
    d_w_out_proj = d_wout.astype(dts[9].dtype)
    d_retro_alpha = (
        jnp.sum(d_alpha8, axis=0).astype(dts[10].dtype)
        if (retro_residual and d_alpha8 is not None and dts[10] is not None)
        else None
    )
    d_w_censor = (
        jnp.sum(d_wcensor8, axis=0).astype(dts[11].dtype)
        if (retro_residual and d_wcensor8 is not None and dts[11] is not None)
        else None
    )

    dw_pub = dw_pub_raw[:, :k_pub] if k_pub < 128 else dw_pub_raw
    if has_priv:
        assert dw_priv_raw is not None
        d_stem_w = jnp.concatenate([dw_pub, dw_priv_raw], axis=1).astype(dts[12].dtype)
    else:
        d_stem_w = dw_pub.astype(dts[12].dtype)
    d_pos_emb = dpos_40[:SEQ_LEN, :].astype(dts[13].dtype)
    d_gamma = jnp.sum(dgam_8, axis=0).astype(dts[14].dtype)
    d_w_ext = (
        dw_ext_raw.astype(dts[15].dtype)
        if (has_ext and dw_ext_raw is not None and dts[15] is not None)
        else None
    )

    return (
        d_emb,
        d_dw1_w,
        d_dw1_b,
        d_dw2_w,
        d_dw2_b,
        d_gru_wx,
        d_gru_wh,
        d_gru_bx,
        d_gru_bh,
        d_w_out_proj,
        d_retro_alpha,
        d_w_censor,
        d_stem_w,
        d_pos_emb,
        d_gamma,
        d_w_ext,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_event_gru_stem_packed_op.defvjp(_event_gru_stem_packed_fwd, _event_gru_stem_packed_bwd)


def event_gru_stem_packed_vmem(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    events_u32: jax.Array,  # [B, T] u32
    event_lens: jax.Array,  # [B] i32
    tok_tile_u32: jax.Array,  # [B, 384] u32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16/u16
    *,
    tokens_priv_extra_bf16: jax.Array | None = None,  # [B, 39, k_priv] bf16/u16 or None
    tokens_ext_bf16: jax.Array | None = None,  # [B, 39, k_ext] bf16/u16 or None
    s3_zero_suited_green: bool = False,
    align_sb: int | None = None,
    fp32_matmul: bool = False,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, int, int]:
    """Option 2C Fused Single-Kernel `Event-GRU + Bit-Packed Stem + RMSNorm + 3-Game Pack`.

    Eliminates 100% of `eg_40 [B, 40, W]` HBM traffic and returns `(r0_sb [n_sb, 128, W], n_sb, B)`
    layout-identical to `stem_pack_3g_packed_vmem`.
    """
    B, T = events_u32.shape
    t_total = int(T)
    if t_total not in _SUPPORTED_T_TOTALS:
        raise ValueError(f"Expected T in {_SUPPORTED_T_TOTALS}, got {t_total}")
    if B < _BT_DUAL256 or (B % _BT_DUAL256) != 0:
        raise ValueError(f"Option 2C fused Event-GRU+Stem requires B % 512 == 0, got B={B}")
    assert tok_tile_u32.shape == (B, TOK_TILE_U32_COLS), (
        f"Expected tok_tile_u32 shape {(B, TOK_TILE_U32_COLS)}, got {tok_tile_u32.shape}"
    )
    assert tok_meta_bf16.shape == (B, TOK_META_ROWS, 128), (
        f"Expected tok_meta_bf16 shape {(B, TOK_META_ROWS, 128)}, got {tok_meta_bf16.shape}"
    )
    assert event_lens.shape == (B,), f"Expected event_lens shape {(B,)}, got {event_lens.shape}"

    W = cfg.width
    if W < 128 or (W % 128) != 0:
        raise ValueError(f"Width W={W} must be a positive multiple of 128")
    stem_w = params["stem.w"]
    pos_emb = params["stem.pos_emb"]
    gamma = params["stem.gamma"]
    w_out_proj = params["event_gru.w_out_proj"]
    assert stem_w.shape[0] == W and pos_emb.shape == (SEQ_LEN, W) and gamma.shape == (W,)
    assert w_out_proj.shape == (W, 256), f"w_out_proj shape {w_out_proj.shape} != {(W, 256)}"

    if tokens_priv_extra_bf16 is not None:
        assert tokens_priv_extra_bf16.shape[0] == B and tokens_priv_extra_bf16.shape[1] == SEQ_LEN
        k_priv = int(tokens_priv_extra_bf16.shape[2])
        k_pub = int(stem_w.shape[1]) - k_priv
        priv_u16 = _as_u16_tokens(tokens_priv_extra_bf16)
    else:
        k_priv = 0
        k_pub = int(stem_w.shape[1])
        priv_u16 = None
    if k_pub not in _SUPPORTED_K_PUB:
        raise ValueError(f"Option 2C requires k_pub in {_SUPPORTED_K_PUB}, got k_pub={k_pub}")

    if tokens_ext_bf16 is not None and ("stem.w_ext" in params):
        assert tokens_ext_bf16.shape[0] == B and tokens_ext_bf16.shape[1] == SEQ_LEN
        k_ext = int(tokens_ext_bf16.shape[2])
        w_ext = params["stem.w_ext"]
        assert w_ext.shape == (W, k_ext), f"stem.w_ext shape {w_ext.shape} != {(W, k_ext)}"
        ext_u16 = _as_u16_tokens(tokens_ext_bf16)
    else:
        k_ext = 0
        w_ext = None
        ext_u16 = None

    align_eff = 8 if align_sb is None else int(align_sb)
    if align_eff < 1:
        raise ValueError(f"align_sb must be >= 1, got {align_eff}")

    bwd_vmem = estimate_event_gru_stem_packed_vmem_mib(
        W=W,
        t_total=t_total,
        is_bwd=True,
        has_priv=priv_u16 is not None,
        k_priv=k_priv,
        has_ext=ext_u16 is not None,
        k_ext=k_ext,
        retro_residual=retro_residual,
        fp32_matmul=fp32_matmul,
    )["total_physical_mib"]
    if bwd_vmem > _VMEM_SUPPORT_MAX_MIB:
        raise ValueError(
            f"Option 2C VMEM budget exceeded ({bwd_vmem:.2f} MiB > {_VMEM_SUPPORT_MAX_MIB:.1f} MiB) "
            f"for W={W}, T={t_total}, fp32_matmul={fp32_matmul}, retro_residual={retro_residual}; "
            "check supports_event_gru_stem_packed(...) and fall back to unfused."
        )

    retro_alpha = params["event_gru.retro_alpha"] if retro_residual else None
    w_censor = params["event_gru.w_censor"] if retro_residual else None

    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_eff - 1) // align_eff) * align_eff

    r0_sb = _event_gru_stem_packed_op(
        params["event_gru.emb_table"],
        params["event_gru.dw1_w"],
        params["event_gru.dw1_b"],
        params["event_gru.dw2_w"],
        params["event_gru.dw2_b"],
        params["event_gru.gru_wx"],
        params["event_gru.gru_wh"],
        params["event_gru.gru_bx"],
        params["event_gru.gru_bh"],
        w_out_proj,
        retro_alpha,
        w_censor,
        stem_w,
        pos_emb,
        gamma,
        w_ext,
        events_u32.astype(jnp.uint32),
        event_lens.astype(jnp.int32),
        tok_tile_u32.astype(jnp.uint32),
        _as_u16_tokens(tok_meta_bf16),
        priv_u16,
        ext_u16,
        n_sb,
        k_pub,
        k_priv,
        k_ext,
        float(cfg.rms_eps),
        bool(s3_zero_suited_green),
        bool(fp32_matmul),
        bool(retro_event_pool),
        bool(retro_residual),
        interpret,
        lp_scheduler,
        t_total,
    )
    return r0_sb, n_sb, B


event_gru_stem_packed_vmem_op = event_gru_stem_packed_vmem

__all__ = [
    "estimate_event_gru_stem_packed_vmem_mib",
    "event_gru_stem_packed_vmem",
    "event_gru_stem_packed_vmem_op",
    "supports_event_gru_stem_packed",
]
