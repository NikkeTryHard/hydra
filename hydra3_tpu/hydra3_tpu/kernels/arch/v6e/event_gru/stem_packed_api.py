from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _SUPPORTED_T_TOTALS,
    _T_CHUNK,
    _T_TOTAL,
    _scatter_ab_rows,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_common import (
    _BT_DUAL256,
    _HALF_BT,
    _ROWS_24,
    _SUPPORTED_K_PUB,
    _VMEM_SUPPORT_MAX_MIB,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_ops import _event_gru_stem_packed_op
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    PACKED_FEAT_LUT_ROWS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    _as_u16_tokens,
    _log_bytes,
    _phys_bytes,
)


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
