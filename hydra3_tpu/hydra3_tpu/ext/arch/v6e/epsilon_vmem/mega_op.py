"""Full fused CandidateLayer + DiscardValue VMEM Pallas kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.attn_cand import _cand_pack_params
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    _LOG2E,
    EPS_ATTN_DIM,
    EPS_CAND_CODES,
    EPS_FFN,
    EPS_FIXED,
    EPS_HEAD_DIM,
    EPS_HEADS,
    EPS_HIDDEN,
    _choose_bt,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.mega_op_helpers import make_cdv_helpers
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _CAT_PAD_C,
    _COFF_DOWN_B,
    _COFF_DV_NORM,
    _COFF_FFN_NORM,
    _COFF_OUT_B,
    _COFF_Q_B,
    _COFF_QNORM,
    _COFF_UP_B,
    _FOH_C,
    _add_bias_2d_vmem,
    _ffn_out_epilogue_single,
    _gemm_pallas,
    _pack_cand_vec_t,
    _precontract_embed_matrix_t,
    _res_add_bias_256_vmem,
    _res_add_bias_rmsnorm_256_vmem,
    _rmsnorm_256_vmem,
    _silu_bias_512_vmem,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def eps_cand_dv_fused_pallas(
    kv_4g: jax.Array,
    tile_proj_4g: jax.Array,
    trans_cat: jax.Array | None,
    trans_scalar: jax.Array | None,
    discard_exact: jax.Array | None,
    safe_tc: jax.Array | None,
    *,
    cand_tab: jax.Array,
    cand_proj_w: jax.Array,
    cand_proj_b: jax.Array,
    cand_qnorm: jax.Array,
    cand_q_w: jax.Array,
    cand_q_b: jax.Array,
    cand_code_k: jax.Array,
    cand_code_v: jax.Array,
    cand_out_w: jax.Array,
    cand_out_b: jax.Array,
    cand_ffn_norm: jax.Array,
    cand_up_w: jax.Array,
    cand_up_b: jax.Array,
    cand_down_w: jax.Array,
    cand_down_b: jax.Array,
    dv_norm: jax.Array,
    dv_hid_w: jax.Array,
    dv_hid_b: jax.Array,
    dv_out: jax.Array,
    dv_exact: jax.Array,
    use_bf16: bool = False,
    gemm_prec: lax.Precision = lax.Precision.HIGH,
    head_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
    packed_inputs: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    bsz_override: int | None = None,
    t_max_override: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Full fused VMEM `CandidateLayer + DiscardValue` (`T <= 128`, 0 intermediate HBM writes).

    Fuses: `CandEmbed` (zero-XLU MXU one-hot + VMEM flag extract + 16-cont) + `TileSel` (1-op
    `vperm`) + `QNorm + Q` (0.25 baked) + `CandCrossAttn` (256-cand Dual-MXU + 8-for-8 flat-BB
    `v_code` XLU||MXU overlap + in-VMEM `trans_code` clip) + `Out + Res + FFN + Res` +
    `DiscardValue`. Accepts either raw dict tensors or zero-copy 2D-packed `(tc_st, cand_cat_st,
    cand_cont_st)` via `packed_inputs`.

    Returns `(cand_z_st [n_super, 256, 256], b_val_st [n_super, 8, 256])` ready for direct
    ingestion by `eps_value_graph_head_pallas`.
    """
    if packed_inputs is not None:
        assert bsz_override is not None and t_max_override is not None
        bsz = int(bsz_override)
        t_max = int(t_max_override)
    else:
        assert trans_cat is not None
        bsz, t_max, _ = trans_cat.shape
    if t_max > 128:
        raise ValueError(f"eps_cand_dv_fused_pallas requires t_max <= 128, got {t_max}")
    t_slot, g_pack, h_grp, n_hgrp, m_grp, k_grp = _cand_pack_params(t_max)
    b_pad = int(kv_4g.shape[0]) * 4
    n_super = b_pad // g_pack
    eff_st = _choose_bt(n_super, 2)
    dual_st = eff_st == 2
    n_tiles = n_super // eff_st

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    if packed_inputs is not None:
        tc_st, cand_cat_st, cand_cont_st = packed_inputs
    else:
        assert (
            trans_cat is not None
            and trans_scalar is not None
            and discard_exact is not None
            and safe_tc is not None
        )

        # Transpose BEFORE padding feature dims so TPU T(8,128) never allocates 16 MB padded temps!
        def _pack_cand_feat(x_3d: jax.Array, f_pad_lo: int, f_pad_hi: int) -> jax.Array:
            f_in = int(x_3d.shape[2])
            f_out = f_in + f_pad_lo + f_pad_hi
            xp_b = _pad_b(x_3d)
            if t_slot == t_max:
                xt = jnp.transpose(xp_b.reshape(n_super, 256, f_in), (0, 2, 1))
                if f_pad_lo == 0 and f_pad_hi == 0:
                    return xt
                return jnp.pad(xt, ((0, 0), (f_pad_lo, f_pad_hi), (0, 0)))
            xt = jnp.transpose(xp_b, (0, 2, 1))  # [b_pad, f_in, t_max]
            xp = jnp.pad(xt, ((0, 0), (f_pad_lo, f_pad_hi), (0, t_slot - t_max)))
            return jnp.transpose(xp.reshape(n_super, g_pack, f_out, t_slot), (0, 2, 1, 3)).reshape(
                n_super, f_out, 256
            )

        tc_st = _pack_cand_feat(safe_tc.astype(jnp.int32), 0, 1)  # [n_super, 40, 256]
        cand_cat_st = _pack_cand_feat(trans_cat.astype(jnp.int32), 0, 6)  # [n_super, 24, 256]
        # Rows 0..1 filled in VMEM from ccat_ref[4:6]; rows 2..7 = trans_scalar; 8..15 = discard_exact.
        ts_st = _pack_cand_feat(trans_scalar.astype(jnp.float32), 2, 0)  # [n_super, 8, 256]
        de_st = _pack_cand_feat(discard_exact.astype(jnp.float32), 0, 0)  # [n_super, 8, 256]
        cand_cont_st = jnp.concatenate([ts_st, de_st], axis=1)  # [n_super, 16, 256]

    # Map enc1's [n_sp4, 256, 256] outputs directly into [n_tiles, n_kv_per_tile, 256, 256] (0 copy!).
    if g_pack == 8:
        kv_in = kv_4g.reshape(n_tiles, eff_st * 2, EPS_HIDDEN, 256)
        tp_in = tile_proj_4g.reshape(n_tiles, eff_st * 2, EPS_HIDDEN, 256)
    elif g_pack == 4:
        kv_in = kv_4g.reshape(n_tiles, eff_st, EPS_HIDDEN, 256)
        tp_in = tile_proj_4g.reshape(n_tiles, eff_st, EPS_HIDDEN, 256)
    else:
        # g_pack == 2 -> eff_st == 2 -> 4 games/tile = exactly 1 4g block per tile!
        kv_in = kv_4g.reshape(n_tiles, 1, EPS_HIDDEN, 256)
        tp_in = tile_proj_4g.reshape(n_tiles, 1, EPS_HIDDEN, 256)
    n_kv_blk = int(kv_in.shape[1])

    # Pre-contract CandEmbed [255 cat + 1 bias + 16 cont, 256] in exact FP32 (0.27 MiB, 0 vperms!).
    k_c = _CAT_PAD_C + 16
    w_c_t = _precontract_embed_matrix_t(
        cand_tab, cand_proj_w, cand_proj_b, _FOH_C, _CAT_PAD_C, 16
    )  # [272, 256]
    w_q_t = cand_q_w.astype(jnp.float32).T * jnp.float32(0.25)  # [128, 256]
    w_out_t = cand_out_w.astype(jnp.float32).T  # [256, 128]
    w_up_t = cand_up_w.astype(jnp.float32).T  # [512, 256]
    w_down_t = cand_down_w.astype(jnp.float32).T  # [256, 512]
    w_dv_hid_t = dv_hid_w.astype(jnp.float32).T  # [256, 256]
    vec_c_t = _pack_cand_vec_t(
        cand_proj_b,
        cand_qnorm,
        cand_q_b,
        cand_out_b,
        cand_ffn_norm,
        cand_up_b,
        cand_down_b,
        dv_norm,
        dv_hid_b,
        dv_out,
    )
    dv_ex_t = jnp.broadcast_to(dv_exact.astype(jnp.float32)[:, None], (8, 128))

    ck_3d = cand_code_k.astype(jnp.float32).reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    cv_3d = cand_code_v.astype(jnp.float32).reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    ck_pad = jnp.pad(jnp.transpose(ck_3d, (1, 2, 0)), ((0, 0), (0, 0), (0, 128 - EPS_CAND_CODES)))
    ck_pair = jnp.zeros((4, 32, 256), dtype=jnp.float32)
    for p in range(4):
        ck_pair = ck_pair.at[p, 0:16, 0:128].set(ck_pad[2 * p])
        ck_pair = ck_pair.at[p, 16:32, 128:256].set(ck_pad[2 * p + 1])
    cv_d = jnp.pad(
        jnp.transpose(cv_3d, (2, 1, 0)), ((0, 0), (0, 0), (0, 128 - EPS_CAND_CODES))
    )  # [16, 8, 128]

    def _kernel(
        kv_ref,
        tp_ref,
        tc_ref,
        ccat_ref,
        ccont_ref,
        w_c_ref,
        w_q_ref,
        ck_ref,
        cv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        w_dv_hid_ref,
        vec_ref,
        dv_ex_ref,
        cand_z_out_ref,
        b_val_out_ref,
        ch_a,
        x_a,
        q_a,
        o_a,
        mid_a,
        ch_b,
        x_b,
        q_b,
        o_b,
        mid_b,
        x_c_buf,
        tc_pad_buf,
        tc_t0_buf,
        tc_t1_buf,
        q_ck_a,
        q_ck_b,
        tmp128_buf,
        qk_code_buf,
        kf_bd_a,
        q_bd_a,
        qk_fix_a,
        o_grp_a,
        kf_bd_b,
        q_bd_b,
        qk_fix_b,
        o_grp_b,
        w_h_buf,
        vfix_a,
        vfix_b,
        w_s_buf,
    ) -> None:
        log2e = jnp.float32(_LOG2E)
        neg_inf = jnp.float32(-1.0e30)
        use_exact = gemm_prec == lax.Precision.HIGHEST
        row_valid39 = lax.broadcasted_iota(jnp.int32, (40, 128), 0) < jnp.int32(EPS_FIXED)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        sh_r64_40 = jnp.bitwise_and(iota_c40 - jnp.int32(64), jnp.int32(127))
        sh_l64_40 = jnp.bitwise_and(iota_c40 + jnp.int32(64), jnp.int32(127))
        z_40_128 = jnp.zeros((40, 128), dtype=jnp.float32)

        tc_pad_buf[40:128, :] = jnp.zeros((88, 128), dtype=jnp.int32)
        for qbd in (q_bd_a, q_bd_b):
            for r0 in range(0, k_grp, 32):
                qbd[r0 : r0 + 32, 0:128] = jnp.zeros((32, 128), dtype=jnp.float32)
                qbd[r0 : r0 + 32, 128:256] = jnp.zeros((32, 128), dtype=jnp.float32)

        tc_max_i = jnp.int32(EPS_CAND_CODES - 1)
        (
            _cand_embed_mxu,
            _tile_sel_add,
            _fill_kv_bd_from_4g,
            _fill_q_bd,
            _extract_vfix,
            _prep_tc,
            _q_ck_one,
            _gather_qk_code_pair,
            _qk_fix_pair,
            _softmax_hgrp,
            _v_fix_pair,
            _pack_ws_256,
            _run_vcode_dhalf,
            _dv_epilogue_store,
        ) = make_cdv_helpers(
            b_val_out_ref=b_val_out_ref,
            ccat_ref=ccat_ref,
            ccont_ref=ccont_ref,
            ck_ref=ck_ref,
            col1=col1,
            col32=col32,
            cv_ref=cv_ref,
            dv_ex_ref=dv_ex_ref,
            g_pack=g_pack,
            gemm_prec=gemm_prec,
            h_grp=h_grp,
            head_prec=head_prec,
            iota_c16=iota_c16,
            iota_c40=iota_c40,
            k_c=k_c,
            kf_bd_a=kf_bd_a,
            kf_bd_b=kf_bd_b,
            kv_ref=kv_ref,
            log2e=log2e,
            neg_inf=neg_inf,
            o_grp_a=o_grp_a,
            o_grp_b=o_grp_b,
            q_bd_a=q_bd_a,
            q_bd_b=q_bd_b,
            qk_code_buf=qk_code_buf,
            qk_fix_a=qk_fix_a,
            qk_fix_b=qk_fix_b,
            row_valid39=row_valid39,
            sh_l64_40=sh_l64_40,
            sh_r64_40=sh_r64_40,
            tc_max_i=tc_max_i,
            tc_pad_buf=tc_pad_buf,
            tc_ref=tc_ref,
            tc_t0_buf=tc_t0_buf,
            tc_t1_buf=tc_t1_buf,
            tmp128_buf=tmp128_buf,
            tp_ref=tp_ref,
            use_bf16=use_bf16,
            use_exact=use_exact,
            vec_ref=vec_ref,
            w_c_ref=w_c_ref,
            w_h_buf=w_h_buf,
            w_s_buf=w_s_buf,
            x_c_buf=x_c_buf,
            z_40_128=z_40_128,
        )

        if dual_st:
            # Stage 0 & 1: Prepare A up to w_s_buf + vfix_a (zero-XLU MXU embed + q_ck || qk_code).
            _cand_embed_mxu(0, ch_a)
            _tile_sel_add(0, ch_a)
            _rmsnorm_256_vmem(ch_a, x_a, vec_ref, _COFF_QNORM, 256)
            q_a[...] = _gemm_pallas(w_q_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _add_bias_2d_vmem(q_a, vec_ref, _COFF_Q_B, 128, 256)

            _prep_tc(0)
            _q_ck_one(q_a, 0, q_ck_a)
            _q_ck_one(q_a, 1, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 0, 1)
            _q_ck_one(q_a, 2, q_ck_a)
            _gather_qk_code_pair(q_ck_b, 2, 3)
            _q_ck_one(q_a, 3, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 4, 5)
            _qk_fix_pair(0, q_a, 0, 1)
            _gather_qk_code_pair(q_ck_b, 6, 7)
            _softmax_hgrp(qk_fix_a, 0)
            _softmax_hgrp(qk_fix_b, 1)
            _v_fix_pair(0, 0, 1, vfix_a)
            for hga in range(2, n_hgrp, 2):
                hgb = hga + 1
                _qk_fix_pair(0, q_a, hga, hgb)
                _softmax_hgrp(qk_fix_a, hga)
                _softmax_hgrp(qk_fix_b, hgb)
                _v_fix_pair(0, hga, hgb, vfix_a)
            _pack_ws_256()

            # Stage 2: 4-for-4 overlap v_code(A) XLU || B's CandEmbed, Q+q_ck, qk_fix, v_fix MXU!
            _cand_embed_mxu(1, ch_b)
            _run_vcode_dhalf(0, 0, 0, vfix_a, o_a)
            _tile_sel_add(1, ch_b)
            _rmsnorm_256_vmem(ch_b, x_b, vec_ref, _COFF_QNORM, 256)
            q_b[...] = _gemm_pallas(w_q_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
            _add_bias_2d_vmem(q_b, vec_ref, _COFF_Q_B, 128, 256)
            _prep_tc(1)
            _q_ck_one(q_b, 0, q_ck_a)
            _q_ck_one(q_b, 1, q_ck_b)
            _run_vcode_dhalf(0, 0, 8, vfix_a, o_a)
            _gather_qk_code_pair(q_ck_a, 0, 1)
            _q_ck_one(q_b, 2, q_ck_a)
            _gather_qk_code_pair(q_ck_b, 2, 3)
            _q_ck_one(q_b, 3, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 4, 5)
            _gather_qk_code_pair(q_ck_b, 6, 7)
            _qk_fix_pair(1, q_b, 0, 1)
            _run_vcode_dhalf(0, 128, 0, vfix_a, o_a)
            _softmax_hgrp(qk_fix_a, 0)
            _softmax_hgrp(qk_fix_b, 1)
            _v_fix_pair(1, 0, 1, vfix_b)
            for hga in range(2, n_hgrp, 2):
                hgb = hga + 1
                _qk_fix_pair(1, q_b, hga, hgb)
                _softmax_hgrp(qk_fix_a, hga)
                _softmax_hgrp(qk_fix_b, hgb)
                _v_fix_pair(1, hga, hgb, vfix_b)
            _run_vcode_dhalf(0, 128, 8, vfix_a, o_a)

            # Stage 3: Pack B's w_h_buf -> w_s_buf, then overlap Out+Up+Down+DV(A) MXU || v_code(B) XLU!
            _pack_ws_256()
            use_exact_ffn = (not use_bf16) and (gemm_prec == lax.Precision.HIGHEST)
            x_a[...] = _gemm_pallas(w_out_ref[...], o_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _run_vcode_dhalf(1, 0, 0, vfix_b, o_b)
            _res_add_bias_rmsnorm_256_vmem(
                ch_a, x_a, vec_ref, _COFF_OUT_B, _COFF_FFN_NORM, x_a, 256
            )
            mid_a[...] = _gemm_pallas(w_up_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _run_vcode_dhalf(1, 0, 8, vfix_b, o_b)
            _silu_bias_512_vmem(mid_a, vec_ref, _COFF_UP_B, 256, use_exact=use_exact_ffn)
            x_a[...] = _gemm_pallas(w_down_ref[...], mid_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _run_vcode_dhalf(1, 128, 0, vfix_b, o_b)
            _res_add_bias_256_vmem(ch_a, x_a, vec_ref, _COFF_DOWN_B, 256)
            cand_z_out_ref[0, :, :] = ch_a[...]
            _rmsnorm_256_vmem(ch_a, x_a, vec_ref, _COFF_DV_NORM, 256)
            ch_a[...] = _gemm_pallas(w_dv_hid_ref[...], x_a[...], use_bf16=False, prec=head_prec)
            _run_vcode_dhalf(1, 128, 8, vfix_b, o_b)
            _dv_epilogue_store(0, ch_a)

            # Stage 4: Final Out+FFN+DV for B (full 256-col MXU efficiency).
            _ffn_out_epilogue_single(
                o_b,
                ch_b,
                x_b,
                mid_b,
                w_out_ref,
                w_up_ref,
                w_down_ref,
                vec_ref,
                off_out_b=_COFF_OUT_B,
                off_ffn_norm=_COFF_FFN_NORM,
                off_up_b=_COFF_UP_B,
                off_down_b=_COFF_DOWN_B,
                n_cols=256,
                use_bf16=use_bf16,
                gemm_prec=gemm_prec,
            )
            cand_z_out_ref[1, :, :] = ch_b[...]
            _rmsnorm_256_vmem(ch_b, x_b, vec_ref, _COFF_DV_NORM, 256)
            ch_b[...] = _gemm_pallas(w_dv_hid_ref[...], x_b[...], use_bf16=False, prec=head_prec)
            _dv_epilogue_store(1, ch_b)
        else:
            _cand_embed_mxu(0, ch_a)
            _tile_sel_add(0, ch_a)
            _rmsnorm_256_vmem(ch_a, x_a, vec_ref, _COFF_QNORM, 256)
            q_a[...] = _gemm_pallas(w_q_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _add_bias_2d_vmem(q_a, vec_ref, _COFF_Q_B, 128, 256)

            _prep_tc(0)
            _q_ck_one(q_a, 0, q_ck_a)
            _q_ck_one(q_a, 1, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 0, 1)
            _q_ck_one(q_a, 2, q_ck_a)
            _gather_qk_code_pair(q_ck_b, 2, 3)
            _q_ck_one(q_a, 3, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 4, 5)
            _qk_fix_pair(0, q_a, 0, 1)
            _gather_qk_code_pair(q_ck_b, 6, 7)
            _softmax_hgrp(qk_fix_a, 0)
            _softmax_hgrp(qk_fix_b, 1)
            _v_fix_pair(0, 0, 1, vfix_a)
            for hga in range(2, n_hgrp, 2):
                hgb = hga + 1
                _qk_fix_pair(0, q_a, hga, hgb)
                _softmax_hgrp(qk_fix_a, hga)
                _softmax_hgrp(qk_fix_b, hgb)
                _v_fix_pair(0, hga, hgb, vfix_a)
            _pack_ws_256()
            _run_vcode_dhalf(0, 0, 0, vfix_a, o_a)
            _run_vcode_dhalf(0, 0, 8, vfix_a, o_a)
            _run_vcode_dhalf(0, 128, 0, vfix_a, o_a)
            _run_vcode_dhalf(0, 128, 8, vfix_a, o_a)

            _ffn_out_epilogue_single(
                o_a,
                ch_a,
                x_a,
                mid_a,
                w_out_ref,
                w_up_ref,
                w_down_ref,
                vec_ref,
                off_out_b=_COFF_OUT_B,
                off_ffn_norm=_COFF_FFN_NORM,
                off_up_b=_COFF_UP_B,
                off_down_b=_COFF_DOWN_B,
                n_cols=256,
                use_bf16=use_bf16,
                gemm_prec=gemm_prec,
            )
            cand_z_out_ref[0, :, :] = ch_a[...]
            _rmsnorm_256_vmem(ch_a, x_a, vec_ref, _COFF_DV_NORM, 256)
            ch_a[...] = _gemm_pallas(w_dv_hid_ref[...], x_a[...], use_bf16=False, prec=head_prec)
            _dv_epilogue_store(0, ch_a)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # ch_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # q_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # ch_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # q_b
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((k_c, 256), jnp.float32),  # x_c_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_pad_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_t0_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_t1_buf
        pltpu.VMEM((256, 256), jnp.float32),  # q_ck_a
        pltpu.VMEM((256, 256), jnp.float32),  # q_ck_b
        pltpu.VMEM((128, 128), jnp.float32),  # tmp128_buf
        pltpu.VMEM((EPS_HEADS, 40, 256), jnp.float32),  # qk_code_buf
        pltpu.VMEM((m_grp, k_grp), jnp.float32),  # kf_bd_a
        pltpu.VMEM((k_grp, 256), jnp.float32),  # q_bd_a
        pltpu.VMEM((m_grp, 256), jnp.float32),  # qk_fix_a
        pltpu.VMEM((k_grp, 256), jnp.float32),  # o_grp_a
        pltpu.VMEM((m_grp, k_grp), jnp.float32),  # kf_bd_b
        pltpu.VMEM((k_grp, 256), jnp.float32),  # q_bd_b
        pltpu.VMEM((m_grp, 256), jnp.float32),  # qk_fix_b
        pltpu.VMEM((k_grp, 256), jnp.float32),  # o_grp_b
        pltpu.VMEM((n_hgrp, m_grp, 256), jnp.float32),  # w_h_buf
        pltpu.VMEM((EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),  # vfix_a
        pltpu.VMEM((EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),  # vfix_b
        pltpu.VMEM((40, EPS_HEADS, 256), jnp.float32),  # w_s_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    cand_z_st, b_val_st = pl.pallas_call(
        _kernel,
        name=f"eps_cand_dv_fused_t{t_max}_gp{g_pack}_st{eff_st}",
        out_shape=(
            jax.ShapeDtypeStruct((n_super, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((n_super, 8, 256), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((1, n_kv_blk, EPS_HIDDEN, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, n_kv_blk, EPS_HIDDEN, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_st, 40, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((eff_st, 24, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((eff_st, 16, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((k_c, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_ATTN_DIM, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((4, 32, 256), lambda i: (0, 0, 0)),
            pl.BlockSpec((EPS_HEAD_DIM, EPS_HEADS, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_c_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((8, 128), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((eff_st, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((eff_st, 8, 256), lambda i: (i, 0, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        kv_in,
        tp_in,
        tc_st,
        cand_cat_st,
        cand_cont_st,
        w_c_t,
        w_q_t,
        ck_pair,
        cv_d,
        w_out_t,
        w_up_t,
        w_down_t,
        w_dv_hid_t,
        vec_c_t,
        dv_ex_t,
    )
    return cand_z_st, b_val_st
