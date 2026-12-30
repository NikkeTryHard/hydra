"""TPU v6e backbone Pallas kernels: mini_bwd_kernel2l."""

from __future__ import annotations

import jax.numpy as jnp

from hydra3_tpu.kernels import pl, pltpu

from .mini_bwd_attn import _attn_bwd_noar_tile
from .mini_bwd_ffn import _ffn_bwd_noar_tile, _rmsnorm_bwd_accum_tile, _rmsnorm_recomp_tile
from .mini_common import _init_paired_2sb_zeros


def _make_mini_2l_bwd_kernel(
    F,
    H,
    W,
    dual,
    eps,
    has_fin,
    is_s0,
    n_acts,
    n_coh,
    n_dw_outs,
    n_pairs_sb,
    n_pref,
    n_slots,
    n_tiles_fwd,
    sb_c,
):
    def _bwd_kernel(*args):
        pos = 0
        # 1. Activation inputs (HBM refs when dual=True; BlockSpec VMEM refs when dual=False)
        acts_per_coh = []
        for _ in range(n_coh):
            acts_per_coh.append(tuple(args[pos : pos + n_acts]))
            pos += n_acts
        if not has_fin:
            dh_in_ref = args[pos]
            pos += 1
        else:
            dh_in_ref = None
        lse_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if has_fin:
            denc_r = args[pos]
            pos += 1
        else:
            denc_r = None

        # 2. 2-layer weights
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r = args[pos : pos + 6]
        pos += 6
        gpa_t_r, gqt_r, gkt_r, gpf_t_r = args[pos : pos + 4]
        pos += 4
        bht_r = args[pos]
        pos += 1
        if has_fin:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None

        # 3. Single streaming gradient output + HBM dW outputs
        if is_s0:
            dh0_out = args[pos]
            pos += 1
            dh_out_ref = None
        else:
            dh0_out = None
            dh_out_ref = args[pos]
            pos += 1

        dw_outs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs

        # 4. 2-layer FP32 dW accumulators
        dw_accs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs
        if has_fin:
            (
                dwqgkv_t_acc,
                dwo_acc,
                dwgu_t_acc,
                dwdn_acc,
                dgpa_t_acc,
                dgqt_acc,
                dgkt_acc,
                dgpf_t_acc,
                dgfin_t_acc,
                dssum_acc,
            ) = dw_accs
        else:
            (
                dwqgkv_t_acc,
                dwo_acc,
                dwgu_t_acc,
                dwdn_acc,
                dgpa_t_acc,
                dgqt_acc,
                dgkt_acc,
                dgpf_t_acc,
                dssum_acc,
            ) = dw_accs
            dgfin_t_acc = None

        # 5. Single-512 workspace scratch buffers (zero AttnRes caches!)
        dh_t_acc, rstd_buf, ln_t_buf, dy_t_buf, dln_t_buf = args[pos : pos + 5]
        pos += 5
        big_a_buf, big_b_buf, act_t_buf, dact_t_buf = args[pos : pos + 4]
        pos += 4
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf = args[pos : pos + 9]
        pos += 9

        # 6. Dual-cohort 2-slot async DMA prefetch ring (only when dual=True)
        if dual:
            r_rings = tuple(args[pos : pos + n_acts])
            pos += n_acts
            lse_ring = args[pos]
            pos += 1
            pref_sems = args[pos]
            pos += 1
        else:
            r_rings = ()
            lse_ring = None
            pref_sems = None

        dma_sems = args[pos]
        pos += 1
        assert pos == len(args)

        ti = pl.program_id(0)
        if dual:
            ci = pl.program_id(1)
            is_first_tile = (ti == 0) & (ci == 0)
            is_last_tile = (ti == n_tiles_fwd - 1) & (ci == 1)
        else:
            ci = None
            is_first_tile = ti == 0
            is_last_tile = ti == n_tiles_fwd - 1

        def _make_pref_copies(slot: int, t_idx):
            hbm_srcs = (*acts_per_coh[slot], lse_per_coh[slot])
            vmem_dsts = (*r_rings, lse_ring)
            sem_base = slot * n_pref
            return [
                pltpu.make_async_copy(src_h.at[t_idx], dst_v.at[slot], pref_sems.at[sem_base + k_i])
                for k_i, (src_h, dst_v) in enumerate(zip(hbm_srcs, vmem_dsts))
            ]

        @pl.when(is_first_tile)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((2, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((2, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((2, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((2, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            if has_fin:
                dgfin_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((2, H, 128, 128), dtype=jnp.float32)
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_slots)
            if dual:
                cps = _make_pref_copies(0, 0)
                for cp in cps:
                    cp.start()
                for cp in cps:
                    cp.wait()

        if dual:

            @pl.when(ci == 0)
            def _pref_b_start():
                for cp in _make_pref_copies(1, ti):
                    cp.start()

            if n_tiles_fwd > 1:

                @pl.when((ci == 1) & (ti + 1 < n_tiles_fwd))
                def _pref_a_next_start():
                    for cp in _make_pref_copies(0, ti + 1):
                        cp.start()

            acts_cur = tuple(r.at[ci] for r in r_rings)
            lse_cur = lse_ring.at[ci]
        else:
            acts_cur = acts_per_coh[0]
            lse_cur = lse_per_coh[0]

        h0_cur = acts_cur[0]
        h1_cur = acts_cur[1]
        h2_cur = acts_cur[2]
        h3_cur = acts_cur[3]
        h4_cur = acts_cur[4] if has_fin else None

        if has_fin:
            # Fused 117/128 pad-mask + transpose d_enc -> dln_t_buf
            tok_ok_64_f = (
                jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (64, 128)) < 117
            ).astype(jnp.float32)
            for sb in range(sb_c):
                s0 = sb * 128
                for ch in range(0, W, 128):
                    de_bf = jnp.swapaxes(denc_r[s0 : s0 + 128, ch : ch + 128], 0, 1)
                    dln_t_buf[ch : ch + 64, s0 : s0 + 128] = (
                        de_bf[0:64, :].astype(jnp.float32) * tok_ok_64_f
                    )
                    dln_t_buf[ch + 64 : ch + 128, s0 : s0 + 128] = (
                        de_bf[64:128, :].astype(jnp.float32) * tok_ok_64_f
                    )

            # Step 0: final_norm backward (no residual skip -> init_src="zero")
            _rmsnorm_recomp_tile(h4_cur, gfin_t_r, None, None, rstd_buf, W=W, sb_c=sb_c, eps=eps)
            _rmsnorm_bwd_accum_tile(
                h4_cur,
                gfin_t_r,
                None,
                dln_t_buf,
                rstd_buf,
                dgfin_t_acc,
                dh_t_acc,
                W=W,
                sb_c=sb_c,
                init_src="zero",
            )

        # Step 1: Upper layer (l_loc=1): FFN -> ATTN
        _ffn_bwd_noar_tile(
            h3_cur,
            dh_t_acc,
            1,
            gpf_t_r,
            wgu_r,
            wgu_t_r,
            wdn_t_r,
            dgpf_t_acc,
            dwgu_t_acc,
            dwdn_acc,
            rstd_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            W=W,
            F=F,
            sb_c=sb_c,
            eps=eps,
            dy_src_bf16=None if has_fin else dh_in_ref,
        )
        _attn_bwd_noar_tile(
            h2_cur,
            dh_t_acc,
            lse_cur,
            1,
            gpa_t_r,
            wqgkv_r,
            wqgkv_t_r,
            gqt_r,
            gkt_r,
            bht_r,
            wo_t_r,
            dgpa_t_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            rstd_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            q_mat,
            k_mat,
            v_mat,
            do_mat,
            s_buf,
            dv_buf,
            pT_buf,
            r_buf,
            D_buf,
            W=W,
            H=H,
            sb_c=sb_c,
            n_pairs_sb=n_pairs_sb,
            eps=eps,
        )

        # Step 2: Lower layer (l_loc=0): FFN -> ATTN (fused residual add + stage exit!)
        _ffn_bwd_noar_tile(
            h1_cur,
            dh_t_acc,
            0,
            gpf_t_r,
            wgu_r,
            wgu_t_r,
            wdn_t_r,
            dgpf_t_acc,
            dwgu_t_acc,
            dwdn_acc,
            rstd_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            W=W,
            F=F,
            sb_c=sb_c,
            eps=eps,
        )
        _attn_bwd_noar_tile(
            h0_cur,
            dh_t_acc,
            lse_cur,
            0,
            gpa_t_r,
            wqgkv_r,
            wqgkv_t_r,
            gqt_r,
            gkt_r,
            bht_r,
            wo_t_r,
            dgpa_t_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            rstd_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            q_mat,
            k_mat,
            v_mat,
            do_mat,
            s_buf,
            dv_buf,
            pT_buf,
            r_buf,
            D_buf,
            W=W,
            H=H,
            sb_c=sb_c,
            n_pairs_sb=n_pairs_sb,
            eps=eps,
            out_bf16=dh_out_ref,
            transpose_out=dh0_out,
        )

        if dual:

            @pl.when(ci == 0)
            def _pref_b_wait():
                for cp in _make_pref_copies(1, ti):
                    cp.wait()

            if n_tiles_fwd > 1:

                @pl.when((ci == 1) & (ti + 1 < n_tiles_fwd))
                def _pref_a_next_wait():
                    for cp in _make_pref_copies(0, ti + 1):
                        cp.wait()

        @pl.when(is_last_tile)
        def _flush():
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx])
                for idx, (src_r, dst_r) in enumerate(zip(dw_accs, dw_outs))
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    return _bwd_kernel
