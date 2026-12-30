"""Exact live-wall <= 3 analytical solver pass for Stage-2 roots."""

from __future__ import annotations

import numpy as np


def _run_lw3_solver(
    _run_stage2_post_chunked,
    cb_np,
    compute_dealin_fn,
    desc_np,
    di_bk_hard,
    fallback_di,
    g_idx,
    hard_ids,
    is_lw_hard,
    k2_w,
    lat_frac_hard,
    lc_np,
    lw3_fn,
    lw_h_list,
    stage2_used_np,
    tact_high_np,
    tok_pub_128,
    valid_np,
) -> tuple[int, set[int]]:
    from hydra3_v8.eval_search.stage0 import _extract_hero_top2_south_np, _map_dealin_to_bk_np

    n_lw_solved = 0
    lw_solved_set: set[int] = set()
    if lw_h_list and lw3_fn is not None:
        lw_h_arr = np.asarray(lw_h_list, dtype=np.int32)
        lw_g_all = hard_ids[lw_h_arr]
        lw3_res = lw3_fn(g_idx[lw_g_all], k2_w)
        lw3_active = np.asarray(lw3_res["is_active"], dtype=np.uint8) > 0
        if bool(np.any(lw3_active)):
            act_sub = np.flatnonzero(lw3_active)
            lw_solved_h = lw_h_arr[act_sub]
            lw_solved_g = hard_ids[lw_solved_h]
            n_lw_solved = int(lw_solved_h.size)
            lw_solved_set = set(lw_solved_h.tolist())
            if stage2_used_np is not None:
                stage2_used_np[lw_solved_g] = True
            if is_lw_hard is not None:
                is_lw_hard[lw_solved_h] = True
            if lat_frac_hard is not None:
                lat_frac_hard[lw_solved_h] = 1.0
            sl_lw = valid_np[lw_solved_g] & (~cb_np[lw_solved_g])
            sl_lw = np.where(np.any(sl_lw, axis=-1, keepdims=True), sl_lw, valid_np[lw_solved_g])
            u_lw = np.asarray(lw3_res["action_util"], dtype=np.float32)[act_sub]
            lat_lw = np.ones(u_lw.shape, dtype=np.bool_)
            # PathB-P2-3: pass dealin_bk_arr + hero_top2_arr so strong_di_drop & risky_disc work on lw==0.
            deal_in_lw: np.ndarray | None = None
            if compute_dealin_fn is not None:
                di_lw_res = compute_dealin_fn(g_idx[lw_solved_g], k2_w, compute_ron_util=False)
                deal_in_lw = di_lw_res.get("deal_in_prob")
            elif fallback_di:
                di_lw_rows = [fallback_di.get(int(hi), (None, None, None))[0] for hi in lw_solved_h]
                if all(r is not None for r in di_lw_rows):
                    deal_in_lw = np.stack(di_lw_rows, axis=0)
            dealin_bk_lw = (
                _map_dealin_to_bk_np(deal_in_lw, desc_np[lw_solved_g], lc_np[lw_solved_g])
                if deal_in_lw is not None
                else None
            )
            hero_top2_lw = (
                _extract_hero_top2_south_np(tok_pub_128[lw_solved_g])
                if dealin_bk_lw is not None
                else None
            )
            if di_bk_hard is not None and dealin_bk_lw is not None:
                di_bk_hard[lw_solved_h] = dealin_bk_lw
            _run_stage2_post_chunked(
                lw_solved_h,
                sl_lw,
                u_lw,
                lat_lw,
                None,
                None,
                dealin_bk_arr=dealin_bk_lw,
                hero_top2_arr=hero_top2_lw,
                tact_high_arr=tact_high_np[lw_solved_g],
                sigma_epi_val=0.005,
                mfmc_gamma_max_val=0.0,
                skip_stage1_val=True,
            )
    return n_lw_solved, lw_solved_set
