"""Short-sequence fused encoder1 VMEM Pallas kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_ATTN_DIM,
    EPS_FFN,
    EPS_FIXED,
    EPS_HEADS,
    EPS_HIDDEN,
    _align_up,
    _make_k_strips,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.encoder1_short_helpers import (
    make_enc1_short_helpers,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.pack_weights import (
    _pack_rel_bias_tables,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _EOFF_CAND_KV_B,
    _EOFF_DOWN_B,
    _EOFF_FFN_NORM,
    _EOFF_FINAL_GAIN,
    _EOFF_OUT_B,
    _EOFF_UP_B,
    _extract_8g_st0,
    _ffn_out_epilogue_dual,
    _gemm_pallas,
    _pack_enc_vec_t,
    _rmsnorm_256_vmem,
    _store_masked_kv_4g,
    _store_masked_tile_proj_4g,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _eps_encoder1_short_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    final_gain: jax.Array,
    cand_kv_w: jax.Array,
    cand_kv_b: jax.Array,
    cand_tile_entry_w: jax.Array,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full fused `encoder1` (`Q=39, S<=128`) + `finalNorm + cand_kv + tile_proj + st0`."""
    b_pad = int(h_in_t.shape[0])
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    # b_pad is multiple of 8 -> n_sp4 = b_pad // 4 is ALWAYS even -> n_oct = b_pad // 8 >= 1.
    n_sp4 = b_pad // 4
    n_oct = b_pad // 8
    eff_oct = 1
    n_tiles = n_oct

    h_oct = h_in_t.reshape(n_oct, 2, 4, EPS_HIDDEN, 128)
    attr_oct = attr_16.reshape(n_oct, 2, 4, 16, 128)

    w_q_t = qkv_w[:, :128].astype(jnp.float32).T * jnp.float32(0.25)  # [128, 256]
    w_kv_t = qkv_w[:, 128:].astype(jnp.float32).T  # [256, 256]
    w_out_t = out_w.astype(jnp.float32).T
    w_up_t = up_w.astype(jnp.float32).T
    w_down_t = down_w.astype(jnp.float32).T
    w_ckv_t = cand_kv_w.astype(jnp.float32).T  # [256, 256]
    w_tile_t = cand_tile_entry_w.astype(jnp.float32).T  # [256, 256]
    vec_t = _pack_enc_vec_t(
        attn_norm,
        qkv_b,
        out_b,
        ffn_norm,
        up_b,
        down_b,
        final_gain=final_gain,
        cand_kv_b=cand_kv_b,
    )
    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        h_ref,
        attr_ref,
        w_q_ref,
        w_kv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        w_ckv_ref,
        w_tile_ref,
        vec_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        kv_4g_out_ref,
        tile_proj_out_ref,
        st0_out_ref,
        h_q_a,
        x_a,
        o_a,
        mid_a,
        h_q_b,
        x_b,
        o_b,
        mid_b,
        kv_01_buf,
        kv_23_buf,
        q_4g_buf,
        aq_buf,
        tmp_st0,
        uq_buf,
        eq_buf,
        k_mat_a,
        q_mat_a,
        s_buf_a,
        p_buf_a,
        v_mat_a,
        o_buf_a,
        k_mat_b,
        q_mat_b,
        s_buf_b,
        p_buf_b,
        v_mat_b,
        o_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = gemm_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)
        z16_128 = jnp.zeros((16, 128), dtype=jnp.float32)
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        local_q1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))
        sh8 = jnp.maximum(iota_c8 - jnp.int32(64), jnp.int32(0))
        loc8 = jnp.where(iota_c8 < jnp.int32(64), iota_c8, iota_c8 - jnp.int32(64))

        uq_buf[40:128, 0:128] = jnp.zeros((88, 128), dtype=jnp.float32)
        uq_buf[40:128, 128:256] = jnp.zeros((88, 128), dtype=jnp.float32)
        for km, qm, vm, pb in (
            (k_mat_a, q_mat_a, v_mat_a, p_buf_a),
            (k_mat_b, q_mat_b, v_mat_b, p_buf_b),
        ):
            for r0, c_zero in (
                (0, 128),
                (64, 128),
                (128, 0),
                (192, 0),
                (256, 128),
                (320, 128),
                (384, 0),
                (448, 0),
            ):
                km[r0 : r0 + 64, c_zero : c_zero + 128] = z64_128
            for r0 in (0, 64, 128, 192):
                qm[r0 : r0 + 64, 128:256] = z64_128
            for r0 in (256, 320, 384, 448):
                qm[r0 : r0 + 64, 0:128] = z64_128
            for r0, c_zero in (
                (0, 128),
                (16, 128),
                (32, 0),
                (48, 0),
                (64, 128),
                (80, 128),
                (96, 0),
                (112, 0),
            ):
                vm[r0 : r0 + 16, c_zero : c_zero + 128] = z16_128
            if s8 < 128:
                zt = jnp.zeros((128 - s8, 128), dtype=jnp.float32)
                pb[s8:128, 0:128] = zt
                pb[s8:128, 128:256] = zt
                pb[128 + s8 : 256, 0:128] = zt
                pb[128 + s8 : 256, 128:256] = zt

        (_prep_and_attn_4g,) = make_enc1_short_helpers(
            aq_buf=aq_buf,
            attr_ref=attr_ref,
            d4x_idx_buf=d4x_idx_buf,
            eq_buf=eq_buf,
            ev_idx_buf=ev_idx_buf,
            gemm_prec=gemm_prec,
            h_ref=h_ref,
            has_events=has_events,
            iota_c16=iota_c16,
            iota_c40=iota_c40,
            iota_c8=iota_c8,
            k_mat_a=k_mat_a,
            k_mat_b=k_mat_b,
            k_strips=k_strips,
            kv_01_buf=kv_01_buf,
            kv_23_buf=kv_23_buf,
            kv_col_buf=kv_col_buf,
            loc8=loc8,
            local_q1=local_q1,
            m40_ref=m40_ref,
            mid_a=mid_a,
            o_buf_a=o_buf_a,
            o_buf_b=o_buf_b,
            p_buf_a=p_buf_a,
            p_buf_b=p_buf_b,
            q_4g_buf=q_4g_buf,
            q_mat_a=q_mat_a,
            q_mat_b=q_mat_b,
            rt_ref=rt_ref,
            s_buf_a=s_buf_a,
            s_buf_b=s_buf_b,
            s_len=s_len,
            sh8=sh8,
            t56_all=t56_all,
            uq_buf=uq_buf,
            use_bf16=use_bf16,
            use_exact=use_exact,
            v_mat_a=v_mat_a,
            v_mat_b=v_mat_b,
            vec_ref=vec_ref,
            w_kv_ref=w_kv_ref,
            w_q_ref=w_q_ref,
            x_a=x_a,
            x_b=x_b,
        )

        # Process 2x 4g super-tiles (8 games) -> Dual-MXU Out+FFN+FinalNorm+CandKV+TileProj+st0!
        _prep_and_attn_4g(0, h_q_a, o_a)
        _prep_and_attn_4g(1, h_q_b, o_b)

        _ffn_out_epilogue_dual(
            o_a,
            h_q_a,
            x_a,
            mid_a,
            o_b,
            h_q_b,
            x_b,
            mid_b,
            w_out_ref,
            w_up_ref,
            w_down_ref,
            vec_ref,
            off_out_b=_EOFF_OUT_B,
            off_ffn_norm=_EOFF_FFN_NORM,
            off_up_b=_EOFF_UP_B,
            off_down_b=_EOFF_DOWN_B,
            n_cols=256,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
        )

        # Fused finalNorm -> states_4g (in x_a, x_b) -> st0 + cand_kv + tile_states_proj!
        _rmsnorm_256_vmem(h_q_a, x_a, vec_ref, _EOFF_FINAL_GAIN, 256)
        _rmsnorm_256_vmem(h_q_b, x_b, vec_ref, _EOFF_FINAL_GAIN, 256)
        _extract_8g_st0(x_a, x_b, tmp_st0, st0_out_ref)

        h_q_a[...] = _gemm_pallas(w_ckv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        h_q_b[...] = _gemm_pallas(w_ckv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_kv_4g(h_q_a, vec_ref, _EOFF_CAND_KV_B, kv_4g_out_ref, 0)
        h_q_a[...] = _gemm_pallas(w_tile_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_kv_4g(h_q_b, vec_ref, _EOFF_CAND_KV_B, kv_4g_out_ref, 1)
        h_q_b[...] = _gemm_pallas(w_tile_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_tile_proj_4g(h_q_a, tile_proj_out_ref, 0)
        _store_masked_tile_proj_4g(h_q_b, tile_proj_out_ref, 1)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_q_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_q_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # kv_01_buf
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # kv_23_buf
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # q_4g_buf
        pltpu.VMEM((16, 256), jnp.int32),  # aq_buf
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # tmp_st0
        pltpu.VMEM((128, 256), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 256), jnp.float32),  # eq_buf
        pltpu.VMEM((512, 256), jnp.float32),  # k_mat_a
        pltpu.VMEM((512, 256), jnp.float32),  # q_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_a
        pltpu.VMEM((128, 256), jnp.float32),  # v_mat_a
        pltpu.VMEM((128, 256), jnp.float32),  # o_buf_a
        pltpu.VMEM((512, 256), jnp.float32),  # k_mat_b
        pltpu.VMEM((512, 256), jnp.float32),  # q_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_b
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_b
        pltpu.VMEM((128, 256), jnp.float32),  # v_mat_b
        pltpu.VMEM((128, 256), jnp.float32),  # o_buf_b
        pltpu.VMEM((2, s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    kv_4g_out, tile_proj_out, st0_out = pl.pallas_call(
        _kernel,
        name=f"eps_enc1_fused_s{s_len}_eo{eff_oct}",
        out_shape=(
            jax.ShapeDtypeStruct((n_sp4, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((n_sp4, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, EPS_HIDDEN), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((1, 2, 4, EPS_HIDDEN, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((1, 2, 4, 16, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((EPS_ATTN_DIM, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((2, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((2, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((8, EPS_HIDDEN), lambda i: (i, 0)),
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
        h_oct,
        attr_oct,
        w_q_t,
        w_kv_t,
        w_out_t,
        w_up_t,
        w_down_t,
        w_ckv_t,
        w_tile_t,
        vec_t,
        m40_all,
        t56_tbl,
        rt_smem,
    )
    return kv_4g_out, tile_proj_out, st0_out
