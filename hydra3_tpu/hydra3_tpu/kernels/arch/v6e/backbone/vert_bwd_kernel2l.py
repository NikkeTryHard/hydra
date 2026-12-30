"""TPU v6e backbone Pallas kernels: vert_bwd_kernel2l."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from hydra3_tpu.kernels import pl, pltpu

from .vert_bwd_attn import _attn_bwd_sublayer_tile
from .vert_bwd_ffn import _ar_rmsnorm_bwd_accum_tile, _ffn_bwd_sublayer_tile
from .vert_common import _cache_logits_mxu, _cache_rstd_vpu, _init_paired_2sb_zeros
from .vert_norm_fwd import _ar_rmsnorm_recomp_tile


def _make_vert_2l_bwd_kernel(
    F,
    H,
    W,
    dr_in_present,
    dual,
    eps,
    has_fin,
    has_loop_emb,
    is_s0,
    loop_entry_mask,
    n_acts,
    n_cache,
    n_coh,
    n_dr_in,
    n_dr_out,
    n_dw_outs,
    n_pairs_sb,
    n_pref,
    n_qar_out,
    n_slots,
    n_tiles_fwd,
    rpa2_slot,
    sb_c,
    sub_base,
):
    def _bwd_kernel(*args):
        pos = 0
        # 1. Activation inputs (HBM refs when dual=True; BlockSpec VMEM refs when dual=False)
        acts_per_coh = []
        for _ in range(n_coh):
            acts_per_coh.append(tuple(args[pos : pos + n_acts]))
            pos += n_acts
        dr_in_refs = tuple(args[pos : pos + n_dr_in])
        pos += n_dr_in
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
        qar_t_r, qar8_r, bht_r = args[pos : pos + 3]
        pos += 3
        if has_fin:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None
        if has_loop_emb:
            loop_emb_t_r = args[pos]
            pos += 1
        else:
            loop_emb_t_r = None

        # 3. Streaming gradient outputs + HBM dW outputs
        if is_s0:
            dr0_out = args[pos]
            pos += 1
            dr_out_refs: tuple[Any, ...] = ()
        else:
            dr0_out = None
            dr_out_refs = tuple(args[pos : pos + n_dr_out])
            pos += n_dr_out

        dw_outs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs

        # 4. 2-layer FP32 dW accumulators (base 10 always [0..9], optional dgfin_t, optional dloop_emb_t)
        dw_accs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs
        (
            dwqgkv_t_acc,
            dwo_acc,
            dwgu_t_acc,
            dwdn_acc,
            dgpa_t_acc,
            dgqt_acc,
            dgkt_acc,
            dgpf_t_acc,
            dqar_t_acc,
            dssum_acc,
        ) = dw_accs[:10]
        opt_pos = 10
        if has_fin:
            dgfin_t_acc = dw_accs[opt_pos]
            opt_pos += 1
        else:
            dgfin_t_acc = None
        if has_loop_emb:
            dloop_emb_t_acc = dw_accs[opt_pos]
            opt_pos += 1
        else:
            dloop_emb_t_acc = None
        assert opt_pos == n_dw_outs

        # 5. Single-512 workspace scratch buffers
        dr_acc_base = tuple(args[pos : pos + n_cache])
        pos += n_cache
        dcur_t_acc = args[pos]
        pos += 1
        rstd_cache, logits_cache = args[pos : pos + 2]
        pos += 2
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf = args[pos : pos + 5]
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
            is_first = (ti == 0) & (ci == 0)
            is_last_tile = (ti == n_tiles_fwd - 1) & (ci == 1)
        else:
            ci = None
            is_first = ti == 0
            is_last_tile = ti == n_tiles_fwd - 1

        def _make_pref_copies(slot: int, t_idx):
            hbm_srcs = (*acts_per_coh[slot], lse_per_coh[slot])
            vmem_dsts = (*r_rings, lse_ring)
            sem_base = slot * n_pref
            return [
                pltpu.make_async_copy(src_h.at[t_idx], dst_v.at[slot], pref_sems.at[sem_base + k_i])
                for k_i, (src_h, dst_v) in enumerate(zip(hbm_srcs, vmem_dsts))
            ]

        @pl.when(is_first)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((2, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((2, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((2, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((2, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dqar_t_acc[...] = jnp.zeros((n_qar_out, W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((2, H, 128, 128), dtype=jnp.float32)
            if has_fin:
                dgfin_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            if has_loop_emb:
                dloop_emb_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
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

        r_base = acts_cur[0:n_cache]
        r_low_ffn = acts_cur[n_cache]  # r_{4s+1}
        r_hi_attn = acts_cur[n_cache + 1]  # r_{4s+2}
        r_hi_ffn = acts_cur[n_cache + 2]  # r_{4s+3}
        r_fin_cur = acts_cur[n_cache + 3] if has_fin else None  # r_{4s+4}
        base_cids: tuple[int | None, ...] = tuple(range(n_cache))

        # Prologue: cache rstd + AttnRes logits ONCE for both layers in this 2L stage!
        for slot in range(n_cache):
            rs = _cache_rstd_vpu(
                r_base[slot], rstd_cache, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=True
            )
            _cache_logits_mxu(r_base[slot], qar8_r, rs, logits_cache, slot)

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

            # Step 0: Fused sub_fin (sub=sub_base+4, logit_row=4, dq_slot=4) + final_norm backward
            srcs_fin = (*r_base, r_fin_cur)
            if n_dr_in > 0:
                dr_fin_iter = iter(dr_in_refs)
                d_dsts_fin = tuple(
                    (acc, next(dr_fin_iter) if present else "zero", None)
                    for acc, present in zip((*dr_acc_base, dcur_t_acc), dr_in_present)
                )
            else:
                d_dsts_fin = tuple((acc, "zero", None) for acc in (*dr_acc_base, dcur_t_acc))
            _ar_rmsnorm_recomp_tile(
                srcs_fin,
                (*base_cids, None),
                sub_base + 4,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                rstd_cache,
                logits_cache,
                xin_t_buf,
                None,
                meta_t_buf,
                W=W,
                sb_c=sb_c,
                eps=eps,
            )
            _ar_rmsnorm_bwd_accum_tile(
                srcs_fin,
                d_dsts_fin,
                qar_t_r,
                sub_base + 4,
                4,
                gfin_t_r,
                None,
                dln_t_buf,
                xin_t_buf,
                meta_t_buf,
                rpa2_slot,
                dqar_t_acc,
                dgfin_t_acc,
                W=W,
                sb_c=sb_c,
            )

        # Step 1: Upper layer (l_loc=1): FFN -> ATTN (skip=True)
        if has_fin:
            d_dsts_hi_f = tuple((acc, None, None) for acc in (*dr_acc_base, dcur_t_acc))
            dy_entry_bf16 = None
        else:
            dr_in_iter = iter(dr_in_refs)
            d_dsts_hi_f_list = []
            dy_entry_bf16 = None
            for idx_a, (acc, present) in enumerate(zip((*dr_acc_base, dcur_t_acc), dr_in_present)):
                if present:
                    init_r = next(dr_in_iter)
                    d_dsts_hi_f_list.append((acc, init_r, None))
                    if idx_a == n_cache:
                        dy_entry_bf16 = init_r
                else:
                    d_dsts_hi_f_list.append((acc, "zero", None))
            d_dsts_hi_f = tuple(d_dsts_hi_f_list)
            assert dy_entry_bf16 is not None, "Expected incoming stage-output gradient dr_{4*(s+1)}"

        _ffn_bwd_sublayer_tile(
            (*r_base, r_hi_ffn),
            (*base_cids, None),
            d_dsts_hi_f,
            dcur_t_acc,
            1,
            sub_base + 3,
            3,
            3,
            qar_t_r,
            gpf_t_r,
            wgu_r,
            wgu_t_r,
            wdn_t_r,
            dqar_t_acc,
            dgpf_t_acc,
            dwgu_t_acc,
            dwdn_acc,
            rstd_cache,
            logits_cache,
            xin_t_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            meta_t_buf,
            rpa2_slot,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            W=W,
            F=F,
            sb_c=sb_c,
            eps=eps,
            dy_src_bf16=dy_entry_bf16,
        )
        d_dsts_accum = tuple((acc, None, None) for acc in (*dr_acc_base, dcur_t_acc))
        _attn_bwd_sublayer_tile(
            (*r_base, r_hi_attn),
            (*base_cids, None),
            d_dsts_accum,
            dcur_t_acc,
            lse_cur,
            1,
            sub_base + 2,
            2,
            2,
            qar_t_r,
            gpa_t_r,
            wqgkv_r,
            wqgkv_t_r,
            gqt_r,
            gkt_r,
            bht_r,
            wo_t_r,
            dqar_t_acc,
            dgpa_t_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            rstd_cache,
            logits_cache,
            xin_t_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            meta_t_buf,
            rpa2_slot,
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
            loop_emb_t_ref=loop_emb_t_r if (has_loop_emb and loop_entry_mask[1]) else None,
            dloop_emb_t_acc=dloop_emb_t_acc if (has_loop_emb and loop_entry_mask[1]) else None,
        )

        # Step 2: Lower layer (l_loc=0): FFN -> ATTN (skip=False, FUSED EXIT!)
        _ffn_bwd_sublayer_tile(
            (*r_base, r_low_ffn),
            (*base_cids, None),
            d_dsts_accum,
            dcur_t_acc,
            0,
            sub_base + 1,
            1,
            1,
            qar_t_r,
            gpf_t_r,
            wgu_r,
            wgu_t_r,
            wdn_t_r,
            dqar_t_acc,
            dgpf_t_acc,
            dwgu_t_acc,
            dwdn_acc,
            rstd_cache,
            logits_cache,
            xin_t_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            meta_t_buf,
            rpa2_slot,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            W=W,
            F=F,
            sb_c=sb_c,
            eps=eps,
        )
        if is_s0:
            d_dsts_exit: tuple[tuple[Any, Any, Any], ...] = ((dr_acc_base[0], None, None),)
        else:
            d_dsts_exit = tuple((acc, None, out_r) for acc, out_r in zip(dr_acc_base, dr_out_refs))
        _attn_bwd_sublayer_tile(
            r_base,
            base_cids,
            d_dsts_exit,
            dcur_t_acc,
            lse_cur,
            0,
            sub_base,
            0,
            0,
            qar_t_r,
            gpa_t_r,
            wqgkv_r,
            wqgkv_t_r,
            gqt_r,
            gkt_r,
            bht_r,
            wo_t_r,
            dqar_t_acc,
            dgpa_t_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            rstd_cache,
            logits_cache,
            xin_t_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            meta_t_buf,
            rpa2_slot,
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
            transpose_out_m1=dr0_out,
            loop_emb_t_ref=loop_emb_t_r if (has_loop_emb and loop_entry_mask[0]) else None,
            dloop_emb_t_acc=dloop_emb_t_acc if (has_loop_emb and loop_entry_mask[0]) else None,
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
