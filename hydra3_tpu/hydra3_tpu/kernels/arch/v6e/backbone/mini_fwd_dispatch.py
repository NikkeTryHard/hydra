"""TPU v6e backbone Pallas kernels: mini_fwd_dispatch."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .mini_common import (
    _effective_dual512_stage_depths,
    _resolve_tiling,
    _supports_dual512_bwd_shape,
    _use_fwd_dual1024,
)
from .mini_fwd_dual1024 import _stage_fwd_packed_noar_pallas
from .mini_fwd_single import _stage_fwd_2l_noar_pallas


def _make_mini_run_fwd_stages(
    use_dual_bwd_cfg,
    fwd_sd_cfg,
    bwd_sd_cfg,
    fwd_dual1024,
    interpret,
    lp_scheduler,
):
    def _run_fwd_stages(
        r0_sb: jax.Array,
        wq,
        wo,
        wg,
        wd,
        gpa_t,
        gq_t,
        gk_t,
        gpf_t,
        gfin_bf,
        bht,
        depth: int,
        H: int,
        F: int,
        eps: float,
    ):
        n_sb_orig, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig, W)
        m_tile = sb_per_tile * 128
        n_tiles = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            r0_bf = jnp.pad(r0_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0))

        eff_fwd_sd, _ = _effective_dual512_stage_depths(W, F, H, fwd_sd_cfg, bwd_sd_cfg)
        use_packed_fwd = (
            use_dual_bwd_cfg
            and _supports_dual512_bwd_shape(depth, W, F, H, dual)
            and eff_fwd_sd in (3, 6)
        )
        if use_packed_fwd:
            if eff_fwd_sd == 6:
                use_d1024 = (
                    W == 256
                    and _use_fwd_dual1024(fwd_dual1024)
                    and n_sb_orig >= 16
                    and (n_sb_orig % 16 == 0)
                )
                if use_d1024:
                    n_tiles_d1024 = n_sb_orig // 16
                    r0_tiled = r0_bf.reshape(n_tiles_d1024, 2048, W)
                    out = _stage_fwd_packed_noar_pallas(
                        0,
                        (r0_tiled,),
                        wq,
                        wo,
                        wg,
                        wd,
                        gpa_t,
                        gq_t,
                        gk_t,
                        gpf_t,
                        bht,
                        gfin_bf,
                        depth=depth,
                        stage_depth=6,
                        is_last=True,
                        H=H,
                        F=F,
                        eps=eps,
                        sb_c=8,
                        interpret=interpret,
                        lp_scheduler=lp_scheduler,
                    )
                    # Zero-copy bitcast `(n_tiles_d1024, 2, ...)` -> `(n_tiles_bwd, ...)`
                    n_tiles_bwd = n_tiles_d1024 * 2
                    H_pad = ((H + 7) // 8) * 8
                    h_all_a = out[0].reshape(n_tiles_bwd, 12, W, 512)
                    h_all_b = out[1].reshape(n_tiles_bwd, 12, W, 512)
                    h_fin_a = out[2].reshape(n_tiles_bwd, W, 512)
                    h_fin_b = out[3].reshape(n_tiles_bwd, W, 512)
                    lse_a = out[4].reshape(n_tiles_bwd, 6, 4, H_pad, 128)
                    lse_b = out[5].reshape(n_tiles_bwd, 6, 4, H_pad, 128)
                    saved_acts: Any = ((h_all_a, h_fin_a), (h_all_b, h_fin_b))
                    saved_lses: Any = ((lse_a,), (lse_b,))
                    enc_tiled = out[6]
                else:
                    r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)
                    out = _stage_fwd_packed_noar_pallas(
                        0,
                        (r0_tiled,),
                        wq,
                        wo,
                        wg,
                        wd,
                        gpa_t,
                        gq_t,
                        gk_t,
                        gpf_t,
                        bht,
                        gfin_bf,
                        depth=depth,
                        stage_depth=6,
                        is_last=True,
                        H=H,
                        F=F,
                        eps=eps,
                        sb_c=sb_c,
                        interpret=interpret,
                        lp_scheduler=lp_scheduler,
                    )
                    # (h_all_a, h_all_b, h_fin_a, h_fin_b, lse_a, lse_b, enc_tiled)
                    saved_acts = ((out[0], out[2]), (out[1], out[3]))
                    saved_lses = ((out[4],), (out[5],))
                    enc_tiled = out[6]
            else:
                r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)
                out0 = _stage_fwd_packed_noar_pallas(
                    0,
                    (r0_tiled,),
                    wq,
                    wo,
                    wg,
                    wd,
                    gpa_t,
                    gq_t,
                    gk_t,
                    gpf_t,
                    bht,
                    None,
                    depth=depth,
                    stage_depth=3,
                    is_last=False,
                    H=H,
                    F=F,
                    eps=eps,
                    sb_c=sb_c,
                    interpret=interpret,
                    lp_scheduler=lp_scheduler,
                )
                # out0: (h_s0_a, h_s0_b, h6_a, h6_b, lse_s0_a, lse_s0_b)
                out1 = _stage_fwd_packed_noar_pallas(
                    1,
                    (out0[2], out0[3]),
                    wq,
                    wo,
                    wg,
                    wd,
                    gpa_t,
                    gq_t,
                    gk_t,
                    gpf_t,
                    bht,
                    gfin_bf,
                    depth=depth,
                    stage_depth=3,
                    is_last=True,
                    H=H,
                    F=F,
                    eps=eps,
                    sb_c=sb_c,
                    interpret=interpret,
                    lp_scheduler=lp_scheduler,
                )
                # out1: (h_s1_a, h_s1_b, lse_s1_a, lse_s1_b, enc_tiled)
                saved_acts = ((out0[0], out0[2], out1[0]), (out0[1], out0[3], out1[1]))
                saved_lses = ((out0[4], out1[2]), (out0[5], out1[3]))
                enc_tiled = out1[4]

            enc_sb = enc_tiled.reshape(n_sb_pad, 128, W)
            if pad_sb > 0:
                enc_sb = enc_sb[:n_sb_orig]
            return enc_sb, saved_acts, saved_lses

        r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)

        n_stages = depth // 2
        acts_per_coh: list[list[jax.Array]] = [[] for _ in range(n_coh)]
        lses_per_coh: list[list[jax.Array]] = [[] for _ in range(n_coh)]
        cur_inputs: tuple[jax.Array, ...] = (r0_tiled,)
        enc_tiled = None

        for stage_idx in range(n_stages):
            is_last = stage_idx == n_stages - 1
            out = _stage_fwd_2l_noar_pallas(
                stage_idx,
                cur_inputs,
                wq,
                wo,
                wg,
                wd,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                bht,
                gfin_bf if is_last else None,
                depth=depth,
                is_last=is_last,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=dual,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            pos = 0
            if stage_idx == 0:
                for ci in range(n_coh):
                    acts_per_coh[ci].append(out[pos])
                    pos += 1
            for ci in range(n_coh):
                acts_per_coh[ci].extend(out[pos : pos + 4])
                pos += 4
            for ci in range(n_coh):
                lses_per_coh[ci].append(out[pos])
                pos += 1
            if is_last:
                enc_tiled = out[pos]
                pos += 1
            assert pos == len(out)
            if not is_last:
                cur_inputs = tuple(acts_per_coh[ci][-1] for ci in range(n_coh))

        assert enc_tiled is not None
        saved_acts = tuple(tuple(a) for a in acts_per_coh)
        saved_lses = tuple(tuple(lse) for lse in lses_per_coh)
        enc_sb = enc_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            enc_sb = enc_sb[:n_sb_orig]
        return enc_sb, saved_acts, saved_lses

    return _run_fwd_stages
