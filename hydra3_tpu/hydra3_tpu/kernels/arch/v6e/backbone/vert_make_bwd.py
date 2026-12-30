"""TPU v6e backbone Pallas kernels: vert_make_bwd."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from hydra3_tpu.config import attnres_source_slots, attnres_stage_base_slots

from .vert_bwd_stage import _stage_bwd_2l_pallas
from .vert_common import (
    StackedBackboneStage01Weights,
    _final_ar_rmsnorm_wm_cohorts,
    _resolve_tiling,
)


def _make_vert_bwd(interpret, lp_scheduler):
    def _bwd(
        eff_d: int,
        H: int,
        F: int,
        eps: float,
        max_sources: int,
        pin_prelude: bool,
        loop_entry_flags: tuple[bool, ...],
        tap_stage: int | None,
        coda_start_stage: int,
        stop_grad_tap_tail: bool,
        res,
        cotangent,
    ):
        (
            saved_acts,
            saved_lses,
            tap_coda_saved,
            wq,
            wq_t,
            wo_t,
            wg,
            wg_t,
            wd_t,
            gpa_t,
            gq_t,
            gk_t,
            gpf_t,
            qar_t,
            qarm,
            gfin_bf,
            bht,
            le_t,
            dt_r0,
            dt_sw,
        ) = res
        if tap_stage is None:
            d_enc_sb = cotangent
            d_tap_sb = None
        else:
            d_enc_sb, d_tap_sb = cotangent

        n_sb_orig, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig, W)
        m_c = sb_c * 128
        n_tiles_fwd = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1
        n_stages = eff_d // 2

        if tap_stage is not None and tap_stage == n_stages - 1:
            assert d_tap_sb is not None
            d_enc_bf = (d_enc_sb.astype(jnp.float32) + d_tap_sb.astype(jnp.float32)).astype(
                jnp.bfloat16
            )
        else:
            d_enc_bf = d_enc_sb if d_enc_sb.dtype == jnp.bfloat16 else d_enc_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            d_enc_bf = jnp.pad(
                d_enc_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
        # Zero-copy metadata reshape: (n_sb_pad, 128, W) -> (n_tiles_fwd, 2, 512, W) when dual=True!
        d_enc_tiled = (
            d_enc_bf.reshape(n_tiles_fwd, 2, m_c, W)
            if dual
            else d_enc_bf.reshape(n_tiles_fwd, m_c, W)
        )

        tap_dr_inject: dict[int, jax.Array] = {}
        tap_dw_by_stage: dict[int, tuple[jax.Array, ...]] = {}
        tap_dgfin_t: jax.Array | None = None
        tap_dqfin_1d: jax.Array | None = None
        tap_dgfin_1d: jax.Array | None = None

        if tap_stage is not None and tap_stage < n_stages - 1:
            assert d_tap_sb is not None
            d_tap_bf = d_tap_sb if d_tap_sb.dtype == jnp.bfloat16 else d_tap_sb.astype(jnp.bfloat16)
            if coda_start_stage == n_stages:
                tok_ok = (jnp.arange(128, dtype=jnp.int32) < 117)[None, :, None]
                d_tap_bf = jnp.where(tok_ok, d_tap_bf, jnp.bfloat16(0.0))
                if pad_sb > 0:
                    d_tap_bf = jnp.pad(
                        d_tap_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
                    )
                d_tap_tiled_fin = d_tap_bf.reshape(n_tiles_fwd, sb_per_tile * 128, W)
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
                _, vjp_fin = jax.vjp(
                    lambda srcs, qf, gf: _final_ar_rmsnorm_wm_cohorts(srcs, qf, gf, eps, dual),
                    src_wm_tuple,
                    qar_t[-1, :, 0].astype(jnp.float32),
                    gfin_bf[:, 0].astype(jnp.float32),
                )
                d_srcs_wm, d_qfin_1d, d_gfin_1d = vjp_fin(d_tap_tiled_fin)
                for slot, d_arr in zip(tap_fin_slots, d_srcs_wm):
                    tap_dr_inject[slot] = (
                        d_arr.astype(jnp.bfloat16)
                        if dual
                        else d_arr[:, 0, :, :].astype(jnp.bfloat16)
                    )
                if not stop_grad_tap_tail:
                    tap_dqfin_1d = d_qfin_1d.astype(jnp.float32)
                    tap_dgfin_1d = d_gfin_1d.astype(jnp.float32)
            else:
                if pad_sb > 0:
                    d_tap_bf = jnp.pad(
                        d_tap_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
                    )
                d_tap_tiled = (
                    d_tap_bf.reshape(n_tiles_fwd, 2, m_c, W)
                    if dual
                    else d_tap_bf.reshape(n_tiles_fwd, m_c, W)
                )
                coda_meta = [
                    (
                        c_s,
                        tap_stage + 1 + j,
                        attnres_stage_base_slots(
                            tap_stage + 1 + j, max_sources, pin_prelude=pin_prelude
                        ),
                    )
                    for j, c_s in enumerate(range(coda_start_stage, n_stages))
                ]
                assert len(coda_meta) == len(tap_coda_saved)
                for (c_s, v_s, coda_base_slots), (coh_acts_c, lse_c) in reversed(
                    list(zip(coda_meta, tap_coda_saved))
                ):
                    is_last_c = c_s == n_stages - 1
                    n_cache_c = len(coda_base_slots)
                    if is_last_c:
                        dr_inputs_c: tuple[jax.Array, ...] = ()
                        dr_in_present_c: tuple[bool, ...] = tuple(
                            False for _ in range(n_cache_c + 1)
                        )
                    else:
                        expected_c_slots = (*coda_base_slots, 4 * (v_s + 1))
                        dr_in_c_list: list[jax.Array] = []
                        dr_pres_c_list: list[bool] = []
                        for slot in expected_c_slots:
                            if slot in tap_dr_inject:
                                dr_in_c_list.append(tap_dr_inject.pop(slot))
                                dr_pres_c_list.append(True)
                            else:
                                dr_pres_c_list.append(False)
                        dr_inputs_c = tuple(dr_in_c_list)
                        dr_in_present_c = tuple(dr_pres_c_list)

                    res_c = _stage_bwd_2l_pallas(
                        c_s,
                        n_stages,
                        n_cache_c,
                        coh_acts_c,
                        dr_inputs_c,
                        dr_in_present_c,
                        lse_c,
                        d_tap_tiled if is_last_c else None,
                        wq,
                        wq_t,
                        wo_t,
                        wg,
                        wg_t,
                        wd_t,
                        gpa_t,
                        gq_t,
                        gk_t,
                        gpf_t,
                        qar_t,
                        qarm,
                        gfin_bf if is_last_c else None,
                        bht,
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
                    dr_out_c = res_c[:n_cache_c]
                    dw_c = res_c[n_cache_c:]
                    for slot, grad_arr in zip(coda_base_slots, dr_out_c):
                        if slot in tap_dr_inject:
                            tap_dr_inject[slot] = (
                                tap_dr_inject[slot].astype(jnp.float32)
                                + grad_arr.astype(jnp.float32)
                            ).astype(jnp.bfloat16)
                        else:
                            tap_dr_inject[slot] = grad_arr
                    if not stop_grad_tap_tail:
                        tap_dw_by_stage[c_s] = dw_c[:10]
                        if is_last_c:
                            tap_dgfin_t = dw_c[10]

        dw_by_stage: dict[int, tuple[jax.Array, ...]] = {}
        dle_by_stage: dict[int, jax.Array] = {}
        dgfin_t: jax.Array | None = None
        dr_map: dict[int, jax.Array] = {}
        dr0_tiled: jax.Array | None = None

        for stg_idx in range(n_stages - 1, -1, -1):
            is_last = stg_idx == n_stages - 1
            base_slots = attnres_stage_base_slots(stg_idx, max_sources, pin_prelude=pin_prelude)
            n_cache = len(base_slots)
            stage_loop_mask = (loop_entry_flags[2 * stg_idx], loop_entry_flags[2 * stg_idx + 1])
            stage_has_le = (le_t is not None) and any(stage_loop_mask)

            if tap_stage is not None and stg_idx == tap_stage and tap_dr_inject:
                expected_tap_slots = (*base_slots, 4 * (stg_idx + 1))
                assert set(tap_dr_inject).issubset(expected_tap_slots), (
                    f"tap_dr_inject slots {sorted(tap_dr_inject)} not subset of "
                    f"expected {expected_tap_slots} at stage {stg_idx}"
                )
                for slot, d_arr in tap_dr_inject.items():
                    if slot in dr_map:
                        dr_map[slot] = (
                            dr_map[slot].astype(jnp.float32) + d_arr.astype(jnp.float32)
                        ).astype(jnp.bfloat16)
                    else:
                        dr_map[slot] = d_arr
                tap_dr_inject.clear()

            if is_last:
                fin_slot = 4 * n_stages
                if fin_slot in dr_map:
                    dr_inputs: tuple[jax.Array, ...] = (dr_map.pop(fin_slot),)
                    dr_in_present: tuple[bool, ...] = (*(False for _ in base_slots), True)
                else:
                    dr_inputs = ()
                    dr_in_present = tuple(False for _ in range(n_cache + 1))
            else:
                expected_slots = (*base_slots, 4 * (stg_idx + 1))
                dr_in_list = []
                dr_pres_list = []
                for slot in expected_slots:
                    if slot in dr_map:
                        dr_in_list.append(dr_map.pop(slot))
                        dr_pres_list.append(True)
                    else:
                        dr_pres_list.append(False)
                dr_inputs = tuple(dr_in_list)
                dr_in_present = tuple(dr_pres_list)

            sub_base = 4 * stg_idx
            act_idxs = (
                *base_slots,
                sub_base + 1,
                sub_base + 2,
                sub_base + 3,
                *((sub_base + 4,) if is_last else ()),
            )
            coh_acts = tuple(tuple(saved_acts[ci][k] for k in act_idxs) for ci in range(n_coh))
            coh_lses = tuple(saved_lses[ci][stg_idx] for ci in range(n_coh))

            res_s = _stage_bwd_2l_pallas(
                stg_idx,
                n_stages,
                n_cache,
                coh_acts,
                dr_inputs,
                dr_in_present,
                coh_lses,
                d_enc_tiled if is_last else None,
                wq,
                wq_t,
                wo_t,
                wg,
                wg_t,
                wd_t,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                qar_t,
                qarm,
                gfin_bf if is_last else None,
                bht,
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
            if stg_idx == 0:
                dr0_tiled = res_s[0]
                dw_s = res_s[1:]
            else:
                dr_out_s = res_s[:n_cache]
                dw_s = res_s[n_cache:]
                for slot, grad_arr in zip(base_slots, dr_out_s):
                    if slot in dr_map:
                        dr_map[slot] = (
                            dr_map[slot].astype(jnp.float32) + grad_arr.astype(jnp.float32)
                        ).astype(jnp.bfloat16)
                    else:
                        dr_map[slot] = grad_arr

            dw_by_stage[stg_idx] = dw_s[:10]
            opt_idx = 10
            if is_last:
                dgfin_t = dw_s[opt_idx]
                opt_idx += 1
            if stage_has_le:
                dle_by_stage[stg_idx] = dw_s[opt_idx]
                opt_idx += 1
            assert opt_idx == len(dw_s)

        assert not dr_map, f"Unconsumed dr_map carries after stage 0: {sorted(dr_map)}"
        assert not tap_dr_inject, f"Unconsumed tap_dr_inject carries: {sorted(tap_dr_inject)}"
        assert dr0_tiled is not None and dgfin_t is not None

        if not stop_grad_tap_tail:
            for c_s, dw_c10 in tap_dw_by_stage.items():
                dw_by_stage[c_s] = tuple(a + b for a, b in zip(dw_by_stage[c_s], dw_c10))
            if tap_dgfin_t is not None:
                dgfin_t = dgfin_t + tap_dgfin_t
            if tap_dqfin_1d is not None:
                dw_last = list(dw_by_stage[n_stages - 1])
                dw_last[8] = dw_last[8].at[4, :, 0].add(tap_dqfin_1d)
                dw_by_stage[n_stages - 1] = tuple(dw_last)
            if tap_dgfin_1d is not None:
                dgfin_t = dgfin_t.at[:, 0].add(tap_dgfin_1d)

        dr0_sb = dr0_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            dr0_sb = dr0_sb[:n_sb_orig]

        d_loop_emb_t_all: jax.Array | None = None
        if dt_sw.loop_emb_t_all is not None:
            z_le2 = jnp.zeros((2, W, 128), dtype=jnp.float32)
            d_loop_emb_t_all = jnp.concatenate(
                [dle_by_stage.get(s, z_le2) for s in range(n_stages)], axis=0
            )

        raw_dsw = StackedBackboneStage01Weights(
            wqgkv_all=jnp.zeros((eff_d, 4 * W, W), dtype=jnp.float32),
            wqgkv_t_all=jnp.concatenate([dw_by_stage[s][0] for s in range(n_stages)], axis=0),
            wo_all=jnp.concatenate([dw_by_stage[s][1] for s in range(n_stages)], axis=0),
            wo_t_all=jnp.zeros((eff_d, W, W), dtype=jnp.float32),
            wgu_all=jnp.zeros((eff_d, 2 * F, W), dtype=jnp.float32),
            wgu_t_all=jnp.concatenate([dw_by_stage[s][2] for s in range(n_stages)], axis=0),
            wdn_all=jnp.concatenate([dw_by_stage[s][3] for s in range(n_stages)], axis=0),
            wdn_t_all=jnp.zeros((eff_d, F, W), dtype=jnp.float32),
            gpa_t_all=jnp.concatenate([dw_by_stage[s][4] for s in range(n_stages)], axis=0),
            gqt_all=jnp.concatenate([dw_by_stage[s][5] for s in range(n_stages)], axis=0),
            gkt_all=jnp.concatenate([dw_by_stage[s][6] for s in range(n_stages)], axis=0),
            gpf_t_all=jnp.concatenate([dw_by_stage[s][7] for s in range(n_stages)], axis=0),
            qar_t_all=jnp.concatenate([dw_by_stage[s][8] for s in range(n_stages)], axis=0),
            qar_mat_all=jnp.zeros((n_stages * 8, W), dtype=jnp.float32),
            gfin_t=dgfin_t,
            bht_all=jnp.concatenate([dw_by_stage[s][9] for s in range(n_stages)], axis=0),
            loop_emb_t_all=d_loop_emb_t_all,
        )
        dsw_cast = jax.tree.map(lambda g, dt: g.astype(dt.dtype), raw_dsw, dt_sw)
        return (dr0_sb.astype(dt_r0.dtype), dsw_cast)

    return _bwd
