"""2D-packed Epsilon batch layout and VMEM budget helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.attn_cand import _cand_pack_params
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_ATTN_DIM,
    EPS_FFN,
    EPS_FIXED,
    EPS_HEAD_DIM,
    EPS_HEADS,
    EPS_HIDDEN,
    _align_up,
    _choose_bt,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _CAT_PAD_C,
    _CAT_PAD_E,
    _CAT_PAD_G,
    _CAT_PAD_P,
    _CAT_PAD_T,
)


def estimate_epsilon_vmem_bytes(
    *,
    bsz: int,
    e_max: int,
    t_max: int,
    bt: int | None = None,
) -> dict[str, dict[str, int]]:
    """Compute exact VMEM budgets (explicit + worst-case 2x double-buffered BlockSpecs)."""
    s_len = EPS_FIXED + e_max
    s8 = _align_up(s_len, 8)
    s128 = _align_up(s_len, 128)
    ev_rows = max(8, s8 - 32)
    rel_pinned = (EPS_HEADS * 40 * 128 + EPS_HEADS * 128) * 4

    def _rel_budget(q_len: int) -> dict[str, int]:
        if s_len <= 128:
            if q_len <= 64:
                n_sp = _align_up(bsz, 4) // 4
                eff_sp = _choose_bt(n_sp, 2 if bt is None else max(1, bt // 4))
                io_stream = (
                    eff_sp * EPS_HEADS * EPS_HEAD_DIM * 256 * 4 * 2  # q + out
                    + eff_sp * 4 * EPS_HEADS * EPS_HEAD_DIM * 128 * 4 * 2  # k + v
                    + eff_sp * (4 * 16 * 128 + 16 * 256) * 4  # attr_k + attr_q
                )
                scratch = (
                    128 * 256
                    + EPS_HEADS * 40 * 256
                    + 2 * (512 * 256 * 2 + 256 * 256 * 2 + 128 * 256 * 2)
                    + 2 * s8 * 128
                    + 2 * 2 * ev_rows * 128
                ) * 4
            else:
                n_sp = _align_up(bsz, 2) // 2
                eff_sp = _choose_bt(n_sp, 4 if bt is None else max(1, bt // 2))
                io_stream = (
                    eff_sp * 2 * EPS_HEADS * EPS_HEAD_DIM * 128 * 4 * 4  # q, k, v, out
                    + eff_sp * 2 * 16 * 128 * 4  # attr
                )
                scratch = (
                    128 * 256
                    + EPS_HEADS * 40 * 256
                    + 2 * (256 * 256 * 4 + 64 * 256 * 2)
                    + 2 * s8 * 128
                    + 2 * 2 * ev_rows * 128
                ) * 4
        elif q_len <= 64:
            n_sp = _align_up(bsz, 2) // 2
            eff_sp = _choose_bt(n_sp, 2 if bt is None else max(1, bt // 2))
            io_stream = (
                eff_sp * EPS_HEADS * EPS_HEAD_DIM * 128 * 4 * 2
                + eff_sp * 2 * EPS_HEADS * EPS_HEAD_DIM * s128 * 4 * 2
                + eff_sp * (2 * 16 * s128 + 16 * 128) * 4
            )
            scratch = (
                128 * 128
                + EPS_HEADS * 40 * 128
                + 2 * (128 * s128 + 128 * 128 + s128 * 128 * 2 + 32 * s128 + 32 * 128)
                + s8 * 128
                + 2 * ev_rows * 128
            ) * 4
        else:
            q128 = _align_up(q_len, 128)
            eff_bt = _choose_bt(bsz, 4) if bt is None else int(bt)
            io_stream = (
                eff_bt * EPS_HEADS * EPS_HEAD_DIM * q128 * 4 * 2
                + eff_bt * EPS_HEADS * EPS_HEAD_DIM * s128 * 4 * 2
                + eff_bt * 16 * s128 * 4
            )
            scratch = (
                128 * q128
                + EPS_HEADS * 40 * q128
                + 2 * (64 * q128 + 64 * s128 + 2 * s128 * q128)
                + s8 * 128
                + 2 * ev_rows * q128
            ) * 4
        return {
            "io_single_bytes": io_stream,
            "pinned_bytes": rel_pinned,
            "scratch_bytes": scratch,
            "total_single_bytes": io_stream + rel_pinned + scratch,
            "total_db_bytes": 2 * io_stream + rel_pinned + scratch,
        }

    eff_t = min(t_max, 128)
    _, g_pack, _, n_hgrp, m_grp, k_grp = _cand_pack_params(eff_t)
    n_super = _align_up(bsz, g_pack) // g_pack
    eff_st = _choose_bt(n_super, 4 if bt is None else max(1, bt // g_pack))
    cand_io = (
        eff_st * EPS_HEADS * EPS_HEAD_DIM * 256 * 4 * 2  # q + out
        + eff_st * n_hgrp * 40 * k_grp * 4 * 2  # kf + vf
        + eff_st * 40 * 256 * 4  # tc
    )
    cand_pinned = (4 * 32 * 256 + EPS_HEAD_DIM * EPS_HEADS * 128) * 4
    cand_scratch = (
        3 * 128 * 128
        + 2 * 256 * 256
        + 128 * 128
        + EPS_HEADS * 40 * 256
        + 2 * (m_grp * k_grp + 2 * k_grp * 256 + m_grp * 256)
        + n_hgrp * m_grp * 256
        + EPS_HEADS * EPS_HEAD_DIM * 256
        + 40 * EPS_HEADS * 128
        + EPS_HEAD_DIM * EPS_HEADS * 128
    ) * 4
    # SOL-P10 fused kernel budgets (all strictly <= 16 MiB DB VMEM, int16 rel_attr DMA).
    b_pad8 = _align_up(bsz, 8)
    bg_emb = _choose_bt(b_pad8, 16 if s_len <= 128 else 8)
    n_t_256 = bg_emb // 4
    e_per_blk = 4 if e_max <= 32 else (2 if e_max <= 64 else 1)
    n_e_256 = (bg_emb // e_per_blk) // 2 if e_max > 0 else 1
    n_scl_rows = 16 if e_max > 0 else 8
    n_ra_256 = (bg_emb // 2) if s128 == 128 else bg_emb
    k_g = _CAT_PAD_G + 16
    k_p = _CAT_PAD_P + 8
    k_t = _CAT_PAD_T + 8
    k_e = _CAT_PAD_E + 8
    emb_io = (
        (24 + n_t_256 * 24 + n_e_256 * 16 + n_scl_rows) * 256 * 4
        + n_ra_256 * 16 * 256 * 2
        + bg_emb * (EPS_HIDDEN + 16) * s128 * 4
    )
    emb_pinned = (k_g + k_p + k_t + k_e) * EPS_HIDDEN * 4
    emb_scratch = (k_p * 128 + (k_t + k_e) * 256 + EPS_HIDDEN * 128 + 4 * EPS_HIDDEN * 256) * 4

    enc_w_pinned = (384 * 256 + 256 * 128 + 512 * 256 + 256 * 512 + 1920 * 128) * 4 + rel_pinned
    if s_len <= 128:
        eff_q0 = _choose_bt(b_pad8 // 4, 2)
        enc0_f_io = (eff_q0 * 4 * (2 * EPS_HIDDEN + 16) * 128) * 4
        enc0_f_scratch = (
            2 * (EPS_HIDDEN * 256 * 2 + 384 * 256 + EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + 128 * 256
            + EPS_HEADS * 40 * 256
            + 2 * (256 * 256 * 4 + 64 * 256 * 2)
            + 2 * s8 * 128
            + 2 * 2 * ev_rows * 128
        ) * 4
        enc1_f_io = (8 * (EPS_HIDDEN + 16) * 128 + 2 * 2 * EPS_HIDDEN * 256 + 8 * EPS_HIDDEN) * 4
        enc1_f_scratch = (
            2 * (EPS_HIDDEN * 256 * 2 + EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + 2 * EPS_HIDDEN * 256
            + EPS_ATTN_DIM * 256
            + 16 * 256
            + EPS_HIDDEN * 128
            + 128 * 256
            + EPS_HEADS * 40 * 256
            + 2 * (512 * 256 * 2 + 256 * 256 * 2 + 128 * 256 * 2)
            + 2 * s8 * 128
            + 2 * 2 * ev_rows * 128
        ) * 4
    else:
        eff_p0 = _choose_bt(b_pad8 // 2, 2)
        enc0_f_io = (eff_p0 * 2 * (2 * EPS_HIDDEN + 16) * s128) * 4
        enc0_f_scratch = (
            2 * (EPS_HIDDEN * 256 * 2 + 384 * 256 + EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + 128 * s128
            + EPS_HEADS * 40 * s128
            + 2 * (64 * s128 * 2 + 2 * s128 * s128)
            + s8 * 128
            + 2 * ev_rows * s128
        ) * 4
        enc1_f_io = (8 * (EPS_HIDDEN + 16) * s128 + 2 * 2 * EPS_HIDDEN * 256 + 8 * EPS_HIDDEN) * 4
        enc1_f_scratch = (
            2 * (EPS_HIDDEN * 256 * 2 + EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + 2 * EPS_HIDDEN * s128
            + EPS_ATTN_DIM * 128
            + EPS_HIDDEN * 128 * 2
            + 16 * 128
            + 128 * 128
            + EPS_HEADS * 40 * 128
            + 2 * (128 * s128 + 128 * 128 + 2 * s128 * 128 + 32 * s128 + 32 * 128)
            + s8 * 128
            + 2 * ev_rows * 128
        ) * 4
    enc1_w_pinned = enc_w_pinned + (2 * 256 * 256 + 512 * 128) * 4

    n_sup8 = b_pad8 // g_pack
    eff_st_f = _choose_bt(n_sup8, 2)
    n_kv_f = eff_st_f * 2 if g_pack == 8 else (eff_st_f if g_pack == 4 else 1)
    k_c = _CAT_PAD_C + 16
    cand_f_io = (
        2 * n_kv_f * EPS_HIDDEN * 256 + eff_st_f * (40 + 24 + 16 + EPS_HIDDEN + 8) * 256
    ) * 4
    cand_f_pinned = (
        cand_pinned
        + (
            k_c * EPS_HIDDEN
            + 128 * 256
            + 256 * 128
            + 512 * 256
            + 256 * 512
            + 256 * 256
            + 2688 * 128
            + 8 * 128
        )
        * 4
    )
    cand_f_scratch = (
        cand_scratch
        + (
            2 * (2 * EPS_HIDDEN * 256 + 2 * EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + k_c * 256
            + EPS_HEADS * EPS_HEAD_DIM * 256
            + 40 * EPS_HEADS * 128
            - EPS_HEAD_DIM * EPS_HEADS * 128
        )
        * 4
    )

    n_z_oct = 8 // g_pack
    vgh_io = (n_z_oct * (EPS_HIDDEN + 8) * 256 + 8 * EPS_HIDDEN + 2 * (8 + 16 + 8) * 256) * 4
    vgh_pinned = (2 * EPS_HIDDEN * EPS_HIDDEN + 4 * EPS_HIDDEN * 128 + 16 * 128) * 4
    vgh_scratch = (
        2 * 128 * 128 + 2 * (4 * EPS_HIDDEN * 256 + 128 * 256 + 8 * 256) + EPS_HIDDEN * 128
    ) * 4

    def _entry(io_b: int, pin_b: int, scr_b: int) -> dict[str, int]:
        return {
            "io_single_bytes": io_b,
            "pinned_bytes": pin_b,
            "scratch_bytes": scr_b,
            "total_single_bytes": io_b + pin_b + scr_b,
            "total_db_bytes": 2 * io_b + pin_b + scr_b,
        }

    return {
        "enc0_rel_self_attn": _rel_budget(s_len),
        "enc1_rel_self_attn": _rel_budget(EPS_FIXED),
        "cand_cross_attn": _entry(cand_io, cand_pinned, cand_scratch),
        "state_embed_fused": _entry(emb_io, emb_pinned, emb_scratch),
        "enc0_fused": _entry(enc0_f_io, enc_w_pinned, enc0_f_scratch),
        "enc1_fused": _entry(enc1_f_io, enc1_w_pinned, enc1_f_scratch),
        "cand_dv_fused": _entry(cand_f_io, cand_f_pinned, cand_f_scratch),
        "value_graph_head_fused": _entry(vgh_io, vgh_pinned, vgh_scratch),
    }


def eps_pack_2d_spec(
    bsz: int,
    max_ev: int,
    max_tr: int,
    max_act: int,
) -> dict[str, Any]:
    """Compute exact 8-row-aligned, 256-col `T(8,128)`-native 2D packing layout for Epsilon TPU.

    Every tensor slice along `axis=0` starts and ends on a multiple of 8 rows with minor dim 256,
    allowing zero-copy HBM slicing directly into `eps_state_embed_pallas`,
    `eps_cand_dv_fused_pallas`, and `eps_value_graph_head_pallas` (0 `T(1024)->T(8,128)` reshapes,
    0 XLA transposes/pads/concats).
    """
    if max_ev > 128 or max_tr > 128 or max_act > 63:
        raise ValueError(
            f"eps_pack_2d_spec requires E<=128, T<=128, A<=63; got {(max_ev, max_tr, max_act)}"
        )
    s_len = EPS_FIXED + max_ev
    s128 = _align_up(s_len, 128)
    s_chunks = s128 // 128
    b_pad = _align_up(bsz, 8)
    bg = _choose_bt(b_pad, 16 if s_len <= 128 else 8)
    n_tiles = b_pad // bg
    n_t_256 = bg // 4
    has_e = max_ev > 0
    e_per_blk = 4 if max_ev <= 32 else (2 if max_ev <= 64 else 1)
    e_slot = 128 // e_per_blk
    n_e_blk = bg // e_per_blk if has_e else 2
    n_e_256 = n_e_blk // 2
    n_scl_rows = 16 if has_e else 8
    n_ra_256 = (bg // 2) if s_chunks == 1 else bg
    t_slot, g_pack, _, _, _, _ = _cand_pack_params(max_tr)
    n_super = b_pad // g_pack
    n_sp4 = b_pad // 4
    n_oct = b_pad // 8
    n_b256 = max(1, (b_pad + 255) // 256)
    n_meta_rows = _align_up(2 * n_b256, 8)

    def _pack_rows(
        items: tuple[tuple[str, int, tuple[int, ...]], ...],
    ) -> tuple[dict[str, tuple[int, int, tuple[int, ...]]], int]:
        cur = 0
        out: dict[str, tuple[int, int, tuple[int, ...]]] = {}
        for name, n_rows, shp in items:
            out[name] = (cur, cur + n_rows, shp)
            cur += n_rows
        return out, cur

    i32_slices, total_i32_rows = _pack_rows(
        (
            ("gp_cat", n_tiles * 24, (n_tiles, 24, 256)),
            ("t_cat", n_tiles * n_t_256 * 24, (n_tiles, n_t_256, 24, 256)),
            (
                "e_cat",
                n_tiles * n_e_256 * 16 if has_e else 0,
                (n_tiles, n_e_256, 16, 256),
            ),
            ("tc_st", n_super * 40, (n_super, 40, 256)),
            ("cand_cat_st", n_super * 24, (n_super, 24, 256)),
            ("ac_4g", n_sp4 * 8, (n_oct, 2, 8, 256)),
            ("meta", n_meta_rows, (n_meta_rows, 256)),
        )
    )
    f32_slices, total_f32_rows = _pack_rows(
        (
            ("scl_st", n_tiles * n_scl_rows, (n_tiles, n_scl_rows, 256)),
            ("cand_cont_st", n_super * 16, (n_super, 16, 256)),
            ("ae_4g", n_sp4 * 16, (n_oct, 2, 16, 256)),
        )
    )
    i16_slices, total_i16_rows = _pack_rows(
        (("ra_i16", n_tiles * n_ra_256 * 16, (n_tiles, n_ra_256, 16, 256)),)
    )
    return {
        "bsz": bsz,
        "b_pad": b_pad,
        "max_ev": max_ev,
        "max_tr": max_tr,
        "max_act": max_act,
        "s_len": s_len,
        "s128": s128,
        "s_chunks": s_chunks,
        "bg": bg,
        "n_tiles": n_tiles,
        "n_t_256": n_t_256,
        "e_per_blk": e_per_blk,
        "e_slot": e_slot,
        "n_e_256": n_e_256,
        "n_scl_rows": n_scl_rows,
        "n_ra_256": n_ra_256,
        "t_slot": t_slot,
        "g_pack": g_pack,
        "n_super": n_super,
        "n_sp4": n_sp4,
        "n_oct": n_oct,
        "n_b256": n_b256,
        "i32_slices": i32_slices,
        "f32_slices": f32_slices,
        "i16_slices": i16_slices,
        "i32_shape": (total_i32_rows, 256),
        "f32_shape": (total_f32_rows, 256),
        "i16_shape": (total_i16_rows, 256),
    }


def pack_eps_dict_to_2d(batch: dict[str, Any]) -> dict[str, Any]:
    """Pack a standard 18-key Epsilon dict into 3 `T(8,128)`-native `[R, 256]` NumPy arrays."""
    rc = np.asarray(batch["round_cat"], dtype=np.int32)
    rs = np.asarray(batch["round_scalar"], dtype=np.float32).reshape(rc.shape[0])
    sc = np.asarray(batch["seat_cat"], dtype=np.int32)
    ss = np.asarray(batch["seat_scalar"], dtype=np.float32).reshape(rc.shape[0], 4, 2)
    tc = np.asarray(batch["tile_cat"], dtype=np.int32)
    ec = np.asarray(batch["event_cat"], dtype=np.int32)
    es = np.asarray(batch["event_scalar"], dtype=np.float32).reshape(rc.shape[0], ec.shape[1])
    ne = np.asarray(batch["n_events"], dtype=np.int32).reshape(rc.shape[0])
    ra = np.asarray(batch["rel_attr"], dtype=np.int16)
    tcat = np.asarray(batch["trans_cat"], dtype=np.int32)
    tscl = np.asarray(batch["trans_scalar"], dtype=np.float32)
    tcod = np.asarray(batch["trans_code"], dtype=np.int32)
    dex = np.asarray(batch["discard_exact"], dtype=np.float32)
    acol = np.asarray(batch["action_col"], dtype=np.int32)
    aex = np.asarray(batch["action_exact"], dtype=np.float32)
    prio = np.asarray(batch["prior"], dtype=np.float32)
    nact = np.asarray(batch["n_actions"], dtype=np.int32).reshape(rc.shape[0])

    bsz = int(rc.shape[0])
    max_ev = int(ec.shape[1])
    max_tr = int(tcat.shape[1])
    max_act = int(acol.shape[1])
    sp = eps_pack_2d_spec(bsz, max_ev, max_tr, max_act)
    b_pad = int(sp["b_pad"])
    bg = int(sp["bg"])
    n_tiles = int(sp["n_tiles"])
    n_t_256 = int(sp["n_t_256"])
    e_slot = int(sp["e_slot"])
    n_e_256 = int(sp["n_e_256"])
    s_len = int(sp["s_len"])
    s_chunks = int(sp["s_chunks"])
    n_ra_256 = int(sp["n_ra_256"])
    t_slot = int(sp["t_slot"])
    n_super = int(sp["n_super"])
    n_oct = int(sp["n_oct"])
    n_b256 = int(sp["n_b256"])

    def _pad_np(x: np.ndarray) -> np.ndarray:
        if x.shape[0] == b_pad:
            return x
        return np.pad(x, ((0, b_pad - x.shape[0]),) + ((0, 0),) * (x.ndim - 1))

    i32_2d = np.zeros(sp["i32_shape"], dtype=np.int32)
    f32_2d = np.zeros(sp["f32_shape"], dtype=np.float32)
    i16_2d = np.zeros(sp["i16_shape"], dtype=np.int16)

    # 1. gp_cat [n_tiles, 24, 256]
    r0, r1, shp = sp["i32_slices"]["gp_cat"]
    gp = i32_2d[r0:r1].reshape(shp)
    gp[:, 0:21, 0:bg] = np.transpose(_pad_np(rc).reshape(n_tiles, bg, 21), (0, 2, 1))
    gp[:, 0:21, 128 + 16 : 128 + 16 + bg * 4] = np.transpose(
        _pad_np(sc).reshape(n_tiles, bg * 4, 21), (0, 2, 1)
    )

    # 2. t_cat [n_tiles, n_t_256, 24, 256]
    r0, r1, shp = sp["i32_slices"]["t_cat"]
    t_v = i32_2d[r0:r1].reshape(shp)
    tc_4 = np.transpose(_pad_np(tc).reshape(n_tiles, n_t_256, 2, 68, 18), (0, 1, 4, 2, 3))
    t_v[:, :, 0:18, 0:68] = tc_4[:, :, :, 0, :]
    t_v[:, :, 0:18, 128 : 128 + 68] = tc_4[:, :, :, 1, :]

    # 3. e_cat [n_tiles, n_e_256, 16, 256]
    if max_ev > 0:
        r0, r1, shp = sp["i32_slices"]["e_cat"]
        e_v = i32_2d[r0:r1].reshape(shp)
        ec_p = _pad_np(ec)
        if e_slot > max_ev:
            ec_p = np.pad(ec_p, ((0, 0), (0, e_slot - max_ev), (0, 0)))
        e_v[:, :, 0:12, :] = np.transpose(ec_p.reshape(n_tiles, n_e_256, 256, 12), (0, 1, 3, 2))

    # 4. tc_st [n_super, 40, 256] & cand_cat_st [n_super, 24, 256]
    r0, r1, shp = sp["i32_slices"]["tc_st"]
    tc_v = i32_2d[r0:r1].reshape(shp)
    tcod_p = _pad_np(tcod)
    if t_slot > max_tr:
        tcod_p = np.pad(tcod_p, ((0, 0), (0, t_slot - max_tr), (0, 0)))
    tc_v[:, 0:39, :] = np.transpose(tcod_p.reshape(n_super, 256, 39), (0, 2, 1))

    r0, r1, shp = sp["i32_slices"]["cand_cat_st"]
    cc_v = i32_2d[r0:r1].reshape(shp)
    tcat_p = _pad_np(tcat)
    if t_slot > max_tr:
        tcat_p = np.pad(tcat_p, ((0, 0), (0, t_slot - max_tr), (0, 0)))
    cc_v[:, 0:18, :] = np.transpose(tcat_p.reshape(n_super, 256, 18), (0, 2, 1))

    # 5. ac_4g [n_oct, 2, 8, 256]
    r0, r1, shp = sp["i32_slices"]["ac_4g"]
    ac_v = i32_2d[r0:r1].reshape(shp)
    ac_p = np.pad(_pad_np(acol), ((0, 0), (0, 64 - max_act), (0, 0)))
    ac_v[:, :, 0:6, :] = np.transpose(ac_p.reshape(n_oct, 2, 256, 6), (0, 1, 3, 2))

    # 6. meta [n_meta_rows, 256]: n_events then n_actions
    r0, r1, _ = sp["i32_slices"]["meta"]
    meta_v = i32_2d[r0:r1]
    meta_v[0:n_b256].reshape(-1)[:b_pad] = _pad_np(ne)
    meta_v[n_b256 : 2 * n_b256].reshape(-1)[:b_pad] = _pad_np(nact)

    # 7. scl_st [n_tiles, n_scl_rows, 256]
    r0, r1, shp = sp["f32_slices"]["scl_st"]
    scl_v = f32_2d[r0:r1].reshape(shp)
    scl_v[:, 0, 0:bg] = _pad_np(rs).reshape(n_tiles, bg)
    scl_v[:, 1:3, 128 + 16 : 128 + 16 + bg * 4] = np.transpose(
        _pad_np(ss).reshape(n_tiles, bg * 4, 2), (0, 2, 1)
    )
    if max_ev > 0:
        es_p = _pad_np(es)
        if e_slot > max_ev:
            es_p = np.pad(es_p, ((0, 0), (0, e_slot - max_ev)))
        scl_v[:, 8 : 8 + n_e_256, :] = es_p.reshape(n_tiles, n_e_256, 256)

    # 8. cand_cont_st [n_super, 16, 256] (rows 2..7 = trans_scalar, 8..15 = discard_exact)
    r0, r1, shp = sp["f32_slices"]["cand_cont_st"]
    cf_v = f32_2d[r0:r1].reshape(shp)
    tscl_p = _pad_np(tscl)
    dex_p = _pad_np(dex)
    if t_slot > max_tr:
        tscl_p = np.pad(tscl_p, ((0, 0), (0, t_slot - max_tr), (0, 0)))
        dex_p = np.pad(dex_p, ((0, 0), (0, t_slot - max_tr), (0, 0)))
    cf_v[:, 2:8, :] = np.transpose(tscl_p.reshape(n_super, 256, 6), (0, 2, 1))
    cf_v[:, 8:16, :] = np.transpose(dex_p.reshape(n_super, 256, 8), (0, 2, 1))

    # 9. ae_4g [n_oct, 2, 16, 256] (rows 0..9 = action_exact, row 10 = prior)
    r0, r1, shp = sp["f32_slices"]["ae_4g"]
    ae_v = f32_2d[r0:r1].reshape(shp)
    ae_p = np.pad(_pad_np(aex), ((0, 0), (0, 64 - max_act), (0, 0)))
    ae_v[:, :, 0:10, :] = np.transpose(ae_p.reshape(n_oct, 2, 256, 10), (0, 1, 3, 2))
    pr_p = np.pad(_pad_np(prio), ((0, 0), (0, 64 - max_act)))
    ae_v[:, :, 10, :] = pr_p.reshape(n_oct, 2, 256)

    # 10. ra_i16 [n_tiles, n_ra_256, 16, 256]
    r0, r1, shp = sp["i16_slices"]["ra_i16"]
    ra_v = i16_2d[r0:r1].reshape(shp)
    ra_p = np.transpose(_pad_np(ra), (0, 2, 1))  # [b_pad, 9, s_len]
    if s_chunks == 1:
        ra_pairs = ra_p.reshape(n_tiles, n_ra_256, 2, 9, s_len)
        ra_v[:, :, 0:9, 0:s_len] = ra_pairs[:, :, 0, :, :]
        ra_v[:, :, 0:9, 128 : 128 + s_len] = ra_pairs[:, :, 1, :, :]
    else:
        ra_v[:, :, 0:9, 0:s_len] = ra_p.reshape(n_tiles, bg, 9, s_len)

    return {
        "eps_i32_2d": i32_2d,
        "eps_f32_2d": f32_2d,
        "eps_i16_2d": i16_2d,
        "bsz": bsz,
        "max_ev": max_ev,
        "max_tr": max_tr,
        "max_act": max_act,
    }
