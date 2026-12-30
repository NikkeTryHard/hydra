"""TPU v6e backbone Pallas kernels: vert_fwd_dispatch."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from hydra3_tpu.config import attnres_source_slots, attnres_stage_base_slots

from .vert_common import _final_ar_rmsnorm_wm_cohorts, _resolve_tiling
from .vert_fwd import _stage_fwd_2l_pallas


def _make_vert_run_fwd_stages(interpret, lp_scheduler):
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
        qar_t,
        qarm,
        gfin_bf,
        bht,
        le_t,
        eff_d: int,
        H: int,
        F: int,
        eps: float,
        max_sources: int,
        pin_prelude: bool,
        loop_entry_flags: tuple[bool, ...],
        tap_stage: int | None,
        coda_start_stage: int,
    ):
        n_sb_orig, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig, W)
        m_tile = sb_per_tile * 128
        n_tiles = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1
        n_stages = eff_d // 2

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            r0_bf = jnp.pad(r0_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0))
        r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)

        saved_acts_list: list[list[jax.Array]] = [[] for _ in range(n_coh)]
        saved_lses_list: list[list[jax.Array]] = [[] for _ in range(n_coh)]
        enc_tiled: jax.Array | None = None

        for s in range(n_stages):
            is_last = s == n_stages - 1
            base_slots = attnres_stage_base_slots(s, max_sources, pin_prelude=pin_prelude)
            n_cache = len(base_slots)
            stage_loop_mask = (loop_entry_flags[2 * s], loop_entry_flags[2 * s + 1])
            if s == 0:
                stage_inputs: tuple[jax.Array, ...] = (r0_tiled,)
            else:
                stage_inputs = tuple(
                    saved_acts_list[ci][slot] for ci in range(n_coh) for slot in base_slots
                )
            res_s = _stage_fwd_2l_pallas(
                s,
                n_stages,
                n_cache,
                stage_inputs,
                wq,
                wo,
                wg,
                wd,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                qar_t,
                qarm,
                bht,
                gfin_bf if is_last else None,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=dual,
                loop_emb_t_all=le_t,
                loop_entry_mask=stage_loop_mask,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            pos = 0
            if s == 0:
                for ci in range(n_coh):
                    saved_acts_list[ci].append(res_s[pos])
                    pos += 1
            for ci in range(n_coh):
                saved_acts_list[ci].extend(res_s[pos : pos + 4])
                pos += 4
            for ci in range(n_coh):
                saved_lses_list[ci].append(res_s[pos])
                pos += 1
            if is_last:
                enc_tiled = res_s[pos]
                pos += 1
            assert pos == len(res_s)

        assert enc_tiled is not None
        saved_acts = tuple(tuple(a) for a in saved_acts_list)
        saved_lses = tuple(tuple(lse) for lse in saved_lses_list)

        enc_sb = enc_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            enc_sb = enc_sb[:n_sb_orig]

        tap_sb: jax.Array | None = None
        tap_coda_saved: tuple[
            tuple[tuple[tuple[jax.Array, ...], ...], tuple[jax.Array, ...]], ...
        ] = ()
        if tap_stage is not None:
            if tap_stage == n_stages - 1:
                tap_sb = enc_sb
            elif coda_start_stage == n_stages:
                tap_fin_slots = tuple(
                    attnres_source_slots(
                        4 * (tap_stage + 1),
                        2 * (tap_stage + 1),
                        max_sources=max_sources,
                        pin_prelude=pin_prelude,
                    )
                )
                src_wm_tuple = tuple(
                    jnp.stack([saved_acts[0][slot], saved_acts[1][slot]], axis=1)
                    if dual
                    else saved_acts[0][slot][:, None, :, :]
                    for slot in tap_fin_slots
                )
                enc_tap_tiled = _final_ar_rmsnorm_wm_cohorts(
                    src_wm_tuple, qar_t[-1, :, 0], gfin_bf[:, 0], eps, dual
                )
                tap_sb = enc_tap_tiled.reshape(n_sb_pad, 128, W)
                if pad_sb > 0:
                    tap_sb = tap_sb[:n_sb_orig]
            else:
                assert tap_stage < coda_start_stage, (
                    f"tap_stage={tap_stage} must be < coda_start_stage={coda_start_stage}"
                )
                tap_acts_by_slot: list[dict[int, jax.Array]] = [
                    {4 * k: saved_acts[ci][4 * k] for k in range(tap_stage + 2)}
                    for ci in range(n_coh)
                ]
                tap_coda_saved_list: list[
                    tuple[tuple[tuple[jax.Array, ...], ...], tuple[jax.Array, ...]]
                ] = []
                enc_tap_tiled = None
                for j, c_s in enumerate(range(coda_start_stage, n_stages)):
                    is_last_c = c_s == n_stages - 1
                    v_s = tap_stage + 1 + j
                    coda_base_slots = attnres_stage_base_slots(
                        v_s, max_sources, pin_prelude=pin_prelude
                    )
                    n_cache_c = len(coda_base_slots)
                    coda_inputs = tuple(
                        tap_acts_by_slot[ci][slot]
                        for ci in range(n_coh)
                        for slot in coda_base_slots
                    )
                    res_c = _stage_fwd_2l_pallas(
                        c_s,
                        n_stages,
                        n_cache_c,
                        coda_inputs,
                        wq,
                        wo,
                        wg,
                        wd,
                        gpa_t,
                        gq_t,
                        gk_t,
                        gpf_t,
                        qar_t,
                        qarm,
                        bht,
                        gfin_bf if is_last_c else None,
                        H=H,
                        F=F,
                        eps=eps,
                        sb_c=sb_c,
                        dual=dual,
                        loop_emb_t_all=None,
                        loop_entry_mask=(False, False),
                        interpret=interpret,
                        lp_scheduler=lp_scheduler,
                    )
                    pos = 0
                    r_outs_c: list[tuple[jax.Array, ...]] = []
                    for _ in range(n_coh):
                        r_outs_c.append(tuple(res_c[pos : pos + 4]))
                        pos += 4
                    lse_c = tuple(res_c[pos : pos + n_coh])
                    pos += n_coh
                    if is_last_c:
                        enc_tap_tiled = res_c[pos]
                        pos += 1
                    assert pos == len(res_c)

                    coh_acts_c = tuple(
                        (
                            *(tap_acts_by_slot[ci][slot] for slot in coda_base_slots),
                            *(r_outs_c[ci][:4] if is_last_c else r_outs_c[ci][:3]),
                        )
                        for ci in range(n_coh)
                    )
                    tap_coda_saved_list.append((coh_acts_c, lse_c))
                    if not is_last_c:
                        for ci in range(n_coh):
                            tap_acts_by_slot[ci][4 * (v_s + 1)] = r_outs_c[ci][3]
                assert enc_tap_tiled is not None
                tap_sb = enc_tap_tiled.reshape(n_sb_pad, 128, W)
                if pad_sb > 0:
                    tap_sb = tap_sb[:n_sb_orig]
                tap_coda_saved = tuple(tap_coda_saved_list)

        return enc_sb, tap_sb, saved_acts, saved_lses, tap_coda_saved

    return _run_fwd_stages
