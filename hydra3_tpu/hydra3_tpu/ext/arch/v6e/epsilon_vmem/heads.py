"""Fused VMEM ValueGraphHead Pallas kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.attn_cand import _cand_pack_params
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_GATE_KINDS,
    EPS_HIDDEN,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.heads_helpers import make_vgh_helpers
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _gemm_pallas,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def eps_value_graph_head_pallas(
    cand_z_st: jax.Array,
    b_val_st: jax.Array,
    st0: jax.Array,
    action_col: jax.Array | None,
    action_exact: jax.Array | None,
    n_actions: jax.Array,
    *,
    t_max: int,
    g_norm: jax.Array,
    g_hid_w: jax.Array,
    g_hid_b: jax.Array,
    g_kind_off: jax.Array,
    g_exact_proj_t: jax.Array,
    g_out: jax.Array,
    g_out_bias: jax.Array,
    g_exact_out: jax.Array,
    head_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
    packed_inputs: tuple[jax.Array, jax.Array] | None = None,
    bsz_override: int | None = None,
    a_max_override: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused VMEM `ValueGraphHead` (`T <= 128, A <= 63`, 0 `[B, A, 768]` / `[B, 2A+1, 256]` HBM).

    Computes `disc_b/disc_w/disc_w_t`, `span_w` (zero-XLU `axis=0` softmax), `chosen_v`/`bar`,
    `base_z` (1-op `vperm`), 3x `RMSNorm`, split `g_hid` + once-per-game `st0` proj, `aux`,
    `SiLU`, exact FP32 `g_out` / `g_exact_out` / `g_out_bias`, plus `rep_b`, `base_b`, and
    `base_rep_valid` for zero-gather score composition. Passes `n_actions` via `pltpu.SMEM`
    (eliminating 16 MB broadcast+concat) and accepts zero-copy 2D-packed `(ac_4g, ae_4g)`.
    """
    if packed_inputs is not None:
        assert bsz_override is not None and a_max_override is not None
        bsz = int(bsz_override)
        a_max = int(a_max_override)
    else:
        assert action_col is not None
        bsz, a_max, _ = action_col.shape
    if a_max > 63 or t_max > 128:
        raise ValueError(
            f"eps_value_graph_head_pallas requires A<=63, T<=128; got A={a_max}, T={t_max}"
        )
    _t_slot, g_pack, _, _, _, _ = _cand_pack_params(t_max)
    b_pad = int(st0.shape[0])
    n_sp4 = b_pad // 4
    n_oct = b_pad // 8  # 8 games = 2x 4g blocks (Cohort A & Cohort B!)
    n_z_per_oct = 8 // g_pack  # 1 (g_pack=8), 2 (g_pack=4), 4 (g_pack=2)

    def _pad_b(x: jax.Array) -> jax.Array:
        if int(x.shape[0]) == b_pad:
            return x
        return jnp.pad(x, ((0, b_pad - int(x.shape[0])),) + ((0, 0),) * (x.ndim - 1))

    # Precompute st0 @ g_hid_w[512:768] ONCE per game (48x fewer FLOPs than per-action concat!).
    st0_proj = jnp.matmul(
        st0.astype(jnp.float32),
        g_hid_w[512:768].astype(jnp.float32),
        precision=head_prec,
    )  # [b_pad, 256]

    na_smem = _pad_b(n_actions.astype(jnp.int32)).reshape(n_oct, 8)  # 2 KB in SMEM!
    if packed_inputs is not None:
        ac_4g, ae_4g = packed_inputs
    else:
        assert action_col is not None and action_exact is not None
        # Transpose BEFORE padding feature dims (eliminates 16 MB broadcast + concat!).
        ac_t = jnp.transpose(_pad_b(action_col.astype(jnp.int32)), (0, 2, 1))  # [b_pad, 6, a_max]
        ac_p = jnp.pad(ac_t, ((0, 0), (0, 2), (0, 64 - a_max)))  # [b_pad, 8, 64]
        ac_4g = jnp.transpose(ac_p.reshape(n_oct, 2, 4, 8, 64), (0, 1, 3, 2, 4)).reshape(
            n_oct, 2, 8, 256
        )

        ae_t = jnp.transpose(
            _pad_b(action_exact.astype(jnp.float32)), (0, 2, 1)
        )  # [b_pad, 10, a_max]
        ae_p = jnp.pad(ae_t, ((0, 0), (0, 6), (0, 64 - a_max)))  # [b_pad, 16, 64]
        ae_4g = jnp.transpose(ae_p.reshape(n_oct, 2, 4, 16, 64), (0, 1, 3, 2, 4)).reshape(
            n_oct, 2, 16, 256
        )

    cz_in = cand_z_st.reshape(n_oct, n_z_per_oct, EPS_HIDDEN, 256)
    bv_in = b_val_st.reshape(n_oct, n_z_per_oct, 8, 256)

    # Pinned VMEM weights (< 1.4 MiB total).
    w_gh0_t = g_hid_w[0:256].astype(jnp.float32).T  # [256, 256]
    w_gh1_t = g_hid_w[256:512].astype(jnp.float32).T  # [256, 256]
    aux_w_raw = jnp.concatenate(
        [
            g_exact_proj_t.astype(jnp.float32).reshape(EPS_GATE_KINDS * 10, EPS_HIDDEN),
            g_kind_off.astype(jnp.float32),
        ],
        axis=0,
    ).T  # [256, 66]
    w_aux_t = jnp.pad(aux_w_raw, ((0, 0), (0, 128 - 66)))  # [256, 128]
    g_norm_t = jnp.broadcast_to(g_norm.astype(jnp.float32)[:, None], (EPS_HIDDEN, 128))
    g_hid_b_t = jnp.broadcast_to(g_hid_b.astype(jnp.float32)[:, None], (EPS_HIDDEN, 128))
    g_out_t = jnp.pad(
        g_out.astype(jnp.float32).T, ((0, 0), (0, 128 - EPS_GATE_KINDS))
    )  # [256, 128]
    # Pack g_exact_out [10, 6] + g_out_bias [1, 6] -> [16, 128]
    g_ex_bias = jnp.zeros((16, 128), dtype=jnp.float32)
    g_ex_bias = g_ex_bias.at[0:10, 0:EPS_GATE_KINDS].set(g_exact_out.astype(jnp.float32).T)
    g_ex_bias = g_ex_bias.at[10, 0:EPS_GATE_KINDS].set(g_out_bias.astype(jnp.float32))

    def _kernel(
        cz_ref,
        bv_ref,
        st0p_ref,
        ac_ref,
        ae_ref,
        w_gh0_ref,
        w_gh1_ref,
        w_aux_ref,
        g_norm_ref,
        g_hid_b_ref,
        g_out_ref,
        g_ex_bias_ref,
        na_ref,
        out_vals_ref,
        w_mat_0,
        w_mat_1,
        cz_a,
        ch_a,
        bn_a,
        gh_a,
        aux_in_a,
        cz_b,
        ch_b,
        bn_b,
        gh_b,
        aux_in_b,
        st0_t_buf,
        meta_a,
        meta_b,
    ) -> None:
        pid = pl.program_id(0)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
        col64 = lax.broadcasted_iota(jnp.int32, (64, 128), 1)
        row64 = lax.broadcasted_iota(jnp.int32, (64, 128), 0)
        ai_loc1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))
        g_off1 = jnp.where(col1 < jnp.int32(64), jnp.int32(0), jnp.int32(64))
        bar_idx32 = jnp.where(col32 < jnp.int32(64), jnp.int32(63), jnp.int32(127))
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)

        # Pre-zero unused rows of aux_in_a/b [128, 256] (rows 66..127 -> 72..127).
        for ab in (aux_in_a, aux_in_b):
            ab[64:128, 0:128] = z64_128
            ab[64:128, 128:256] = z64_128

        # Transpose 8 games' st0_proj [8, 256] -> st0_t_buf [256, 128] (cols 0..7 = games 0..7).
        w_mat_0[0:8, :] = st0p_ref[0:8, 0:128]
        w_mat_0[8:128, :] = jnp.zeros((120, 128), dtype=jnp.float32)
        st0_t_buf[0:128, :] = jnp.swapaxes(w_mat_0[...], 0, 1)
        w_mat_0[0:8, :] = st0p_ref[0:8, 128:256]
        st0_t_buf[128:256, :] = jnp.swapaxes(w_mat_0[...], 0, 1)

        (
            _prep_4g_cohort,
            _finish_4g_cohort,
        ) = make_vgh_helpers(
            a_max=a_max,
            ac_ref=ac_ref,
            ae_ref=ae_ref,
            ai_loc1=ai_loc1,
            bar_idx32=bar_idx32,
            bv_ref=bv_ref,
            col1=col1,
            col32=col32,
            col64=col64,
            cz_ref=cz_ref,
            g_ex_bias_ref=g_ex_bias_ref,
            g_hid_b_ref=g_hid_b_ref,
            g_norm_ref=g_norm_ref,
            g_off1=g_off1,
            g_out_ref=g_out_ref,
            g_pack=g_pack,
            head_prec=head_prec,
            na_ref=na_ref,
            out_vals_ref=out_vals_ref,
            pid=pid,
            row64=row64,
            st0_t_buf=st0_t_buf,
            t_max=t_max,
            w_mat_0=w_mat_0,
            w_mat_1=w_mat_1,
            z64_128=z64_128,
        )

        # Dual-MXU across Cohort A (games 0..3) and Cohort B (games 4..7)!
        _prep_4g_cohort(0, cz_a, ch_a, bn_a, aux_in_a, meta_a)
        _prep_4g_cohort(1, cz_b, ch_b, bn_b, aux_in_b, meta_b)

        gh_a[...] = _gemm_pallas(w_gh0_ref[...], ch_a[...], use_bf16=False, prec=head_prec)
        gh_b[...] = _gemm_pallas(w_gh0_ref[...], ch_b[...], use_bf16=False, prec=head_prec)
        ch_a[...] = _gemm_pallas(w_gh1_ref[...], bn_a[...], use_bf16=False, prec=head_prec)
        ch_b[...] = _gemm_pallas(w_gh1_ref[...], bn_b[...], use_bf16=False, prec=head_prec)
        for c0 in (0, 128):
            c1 = c0 + 128
            for r0 in range(0, 256, 32):
                r1 = r0 + 32
                gh_a[r0:r1, c0:c1] = gh_a[r0:r1, c0:c1] + ch_a[r0:r1, c0:c1]
                gh_b[r0:r1, c0:c1] = gh_b[r0:r1, c0:c1] + ch_b[r0:r1, c0:c1]
        bn_a[...] = _gemm_pallas(w_aux_ref[...], aux_in_a[...], use_bf16=False, prec=head_prec)
        bn_b[...] = _gemm_pallas(w_aux_ref[...], aux_in_b[...], use_bf16=False, prec=head_prec)

        _finish_4g_cohort(0, gh_a, bn_a, meta_a)
        _finish_4g_cohort(1, gh_b, bn_b, meta_b)

    scratch_shapes = (
        pltpu.VMEM((128, 128), jnp.float32),  # w_mat_0
        pltpu.VMEM((128, 128), jnp.float32),  # w_mat_1
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # cz_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # ch_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # bn_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # gh_a
        pltpu.VMEM((128, 256), jnp.float32),  # aux_in_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # cz_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # ch_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # bn_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # gh_b
        pltpu.VMEM((128, 256), jnp.float32),  # aux_in_b
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # st0_t_buf
        pltpu.VMEM((8, 256), jnp.float32),  # meta_a
        pltpu.VMEM((8, 256), jnp.float32),  # meta_b
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_vals = pl.pallas_call(
        _kernel,
        name=f"eps_vgh_fused_t{t_max}_a{a_max}_gp{g_pack}",
        out_shape=jax.ShapeDtypeStruct((n_sp4, 8, 256), jnp.float32),
        grid=(n_oct,),
        in_specs=[
            pl.BlockSpec((1, n_z_per_oct, EPS_HIDDEN, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, n_z_per_oct, 8, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((8, EPS_HIDDEN), lambda i: (i, 0)),
            pl.BlockSpec((1, 2, 8, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, 2, 16, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, 128), lambda i: (0, 0)),
            pl.BlockSpec((16, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((2, 8, 256), lambda i: (i, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=32,
            fuse_transposed_lhs=False,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        cz_in,
        bv_in,
        st0_proj,
        ac_4g,
        ae_4g,
        w_gh0_t,
        w_gh1_t,
        w_aux_t,
        g_norm_t,
        g_hid_b_t,
        g_out_t,
        g_ex_bias,
        na_smem,
    )
    # Unpack [n_sp4, 8, 4, 64] -> [bsz, a_max] for (delta_val, rep_b, base_b, base_rep_valid).
    ov = jnp.transpose(out_vals.reshape(n_sp4, 8, 4, 64), (0, 2, 1, 3)).reshape(b_pad, 8, 64)
    ov_b = ov[:bsz, :, :a_max]
    return ov_b[:, 0, :], ov_b[:, 1, :], ov_b[:, 2, :], ov_b[:, 3, :] > jnp.float32(0.5)
