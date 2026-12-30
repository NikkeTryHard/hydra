"""Escalated Stage-2 DealIn, shortlist, and rollout passes."""

from __future__ import annotations

import numpy as np


def _run_esc_stage2(
    self,
    _run_stage2_post_chunked,
    cb_np,
    cert_cand_hard,
    compute_dealin_fn,
    desc_np,
    di_bk_hard,
    do_stage2_esc,
    esc_h_list,
    fallback_di,
    g_idx,
    hard_ids,
    k1_w,
    k2_w,
    lat_frac_hard,
    lc_np,
    lg_np,
    lw_est_np,
    lw_solved_set,
    need_dealin,
    oo_np,
    p2_records,
    q_bar_0_hard,
    sash_slot_hard,
    skip_s1,
    stage2_used_np,
    tact_high_np,
    tok_pub_128,
    use_rb_ply0,
) -> tuple[int, int]:
    from hydra3_v8.eval_search.stage0 import (
        _extract_hero_rank_np,
        _extract_hero_top2_south_np,
        _map_dealin_to_bk_np,
        _map_ron_util_to_bk_np,
    )

    esc_h_final = [hi for hi in esc_h_list if hi not in lw_solved_set]
    n_esc_tot = len(esc_h_final)
    n_sash_batch = 0
    if do_stage2_esc and n_esc_tot > 0:
        esc_h_arr = np.asarray(esc_h_final, dtype=np.int32)
        esc_g_ids = hard_ids[esc_h_arr]
        if stage2_used_np is not None:
            stage2_used_np[esc_g_ids] = True

        hero_rank_esc = _extract_hero_rank_np(tok_pub_128[esc_g_ids])
        deal_in_esc: np.ndarray | None = None
        rud_esc: np.ndarray | None = None
        rud5_esc: np.ndarray | None = None
        q_cv_ply0_esc: np.ndarray | None = None
        if need_dealin and compute_dealin_fn is not None:
            if use_rb_ply0:
                # Share one exact CRN seed across K1 and K2 so ura-dora draws cancel cleanly
                # on the overlapping 0..K2-1 worlds. Note: C++ `inject_worlds_priv_extra_and_dealin_batch`
                # averages uniformly over `world_valid == 1` worlds (does not accept `w_norm`).
                if not self._warned_rb_unweighted:
                    wn_chk = np.stack([p2_records[int(hi)][1] for hi in esc_h_arr], axis=0)
                    pos_w = wn_chk > np.float32(0.0)
                    n_pos = np.maximum(np.sum(pos_w, axis=-1, keepdims=True), 1).astype(np.float32)
                    unif_w = np.where(pos_w, np.float32(1.0) / n_pos, np.float32(0.0))
                    if float(np.max(np.abs(wn_chk - unif_w))) > 1.0e-3:
                        print(
                            "[eval-search-tpu] WARNING: --rao-blackwell-ply0-dealin uses "
                            "unweighted valid-world DealIn averages in C++, while escalated "
                            "roots have non-uniform Bayes/IS world weights.",
                            flush=True,
                        )
                        self._warned_rb_unweighted = True
                self._rb_dealin_seq += 1
                rb_seed = (int(self.cfg.seed) ^ (self._rb_dealin_seq * 0x632BE59BD9B4E019)) & (
                    (1 << 64) - 1
                )
                try:
                    di_k1 = compute_dealin_fn(
                        g_idx[esc_g_ids], k1_w, compute_ron_util=True, seed=rb_seed
                    )
                    di_k2 = compute_dealin_fn(
                        g_idx[esc_g_ids], k2_w, compute_ron_util=True, seed=rb_seed
                    )
                except TypeError:
                    di_k1 = compute_dealin_fn(g_idx[esc_g_ids], k1_w, compute_ron_util=True)
                    di_k2 = compute_dealin_fn(g_idx[esc_g_ids], k2_w, compute_ron_util=True)
                deal_in_esc = di_k1.get("deal_in_prob")
                rud_esc = di_k1.get("ron_util_delta")
                rud5_esc = di_k1.get("ron_util_delta_red5")
                if "ron_util_delta" in di_k1 and "ron_util_delta" in di_k2:
                    rud_bk_k1 = _map_ron_util_to_bk_np(
                        di_k1["ron_util_delta"],
                        di_k1.get("ron_util_delta_red5"),
                        desc_np[esc_g_ids],
                        lc_np[esc_g_ids],
                    )
                    rud_bk_k2 = _map_ron_util_to_bk_np(
                        di_k2["ron_util_delta"],
                        di_k2.get("ron_util_delta_red5"),
                        desc_np[esc_g_ids],
                        lc_np[esc_g_ids],
                    )
                    q_cv_ply0_esc = (rud_bk_k1 - rud_bk_k2).astype(np.float32)
            else:
                need_rud = bool(
                    self.cfg.enable_sashikomi_shortlist
                    and np.any(oo_np[esc_g_ids] & (hero_rank_esc <= 3))
                )
                di_res = compute_dealin_fn(g_idx[esc_g_ids], k2_w, compute_ron_util=need_rud)
                deal_in_esc = di_res.get("deal_in_prob")
                rud_esc = di_res.get("ron_util_delta")
                rud5_esc = di_res.get("ron_util_delta_red5")
        elif need_dealin and fallback_di:
            di_rows = [fallback_di.get(int(hi), (None, None, None)) for hi in esc_h_arr]
            if all(r[0] is not None for r in di_rows):
                deal_in_esc = np.stack([r[0] for r in di_rows], axis=0)
            if all(r[1] is not None for r in di_rows):
                rud_esc = np.stack([r[1] for r in di_rows], axis=0)
            if all(r[2] is not None for r in di_rows):
                rud5_esc = np.stack([r[2] for r in di_rows], axis=0)

        sl_m = self._build_shortlist_mask(
            lg_np[esc_g_ids],
            q_bar_0_hard[esc_h_arr],
            lc_np[esc_g_ids],
            cb_np[esc_g_ids],
            desc_arr=desc_np[esc_g_ids],
            deal_in_prob=deal_in_esc,
            ron_util_delta=rud_esc,
            ron_util_delta_red5=rud5_esc,
            is_oorasu=oo_np[esc_g_ids],
            hero_rank=hero_rank_esc,
        )
        n_sash_batch = int(self._last_sashikomi_count)
        sash_mask_esc = np.zeros((n_esc_tot, 32), dtype=np.bool_)
        if n_sash_batch > 0:
            s_rows = np.flatnonzero(self._last_sashikomi_slot >= 0)
            sash_mask_esc[s_rows, self._last_sashikomi_slot[s_rows]] = True
        if sash_slot_hard is not None:
            sash_slot_hard[esc_h_arr] = self._last_sashikomi_slot
        dealin_bk_esc: np.ndarray | None = None
        hero_top2_esc: np.ndarray | None = None
        if deal_in_esc is not None:
            dealin_bk_esc = _map_dealin_to_bk_np(deal_in_esc, desc_np[esc_g_ids], lc_np[esc_g_ids])
            hero_top2_esc = _extract_hero_top2_south_np(tok_pub_128[esc_g_ids])
            if di_bk_hard is not None:
                di_bk_hard[esc_h_arr] = dealin_bk_esc
        deep_esc_mask = oo_np[esc_g_ids] | (lw_est_np[esc_g_ids] <= 12)
        r2 = self.search_pool.rollout_shortlist(
            g_idx[esc_g_ids],
            sl_m,
            k2_w,
            int(self.cfg.rollout_depth),
            vgrp_oracle=self.vgrp_oracle,
            desc_bk=desc_np[esc_g_ids],
            legal_counts=lc_np[esc_g_ids],
            oorasu_rollout_depth=self.cfg.resolved_oorasu_rollout_depth(),
            deep_root_mask=deep_esc_mask,
            open_leaf_mode=self.cfg.open_leaf_mode,
            compact_active_lanes=bool(self.cfg.compact_active_lanes),
        )
        ct_raw = r2.get("cert_top_mask")
        q1_raw = r2.get("q_1ply")
        lat_raw = r2.get("leaf_latched")
        if lat_frac_hard is not None and lat_raw is not None:
            lat_b = np.asarray(lat_raw, dtype=np.bool_)
            sl_cnt = np.maximum(np.sum(sl_m, axis=-1), 1).astype(np.float32)
            lat_num = np.sum(lat_b & sl_m[:, None, :], axis=(1, 2)).astype(np.float32)
            lat_frac_hard[esc_h_arr] = lat_num / (float(max(1, int(lat_b.shape[1]))) * sl_cnt)
        u_leaf_s2 = np.asarray(r2["u_leaf"], dtype=np.float32)
        s2_mfmc_gamma_max = 0.0 if skip_s1 else 0.90
        if q_cv_ply0_esc is not None:
            # PathB-P1-3: Force mfmc_gamma_max=0.0 when Rao-Blackwell ply-0 deal-in CV is active
            # so double-counting with Stage-1 PrivQ MFMC CV is impossible.
            if s2_mfmc_gamma_max > 0.0:
                s2_mfmc_gamma_max = 0.0
                if not self._warned_rb_mfmc:
                    print(
                        "[eval-search-tpu] WARNING: --rao-blackwell-ply0-dealin forces "
                        "mfmc_gamma_max=0.0 to prevent Stage-1/ply-0 double-counting.",
                        flush=True,
                    )
                    self._warned_rb_mfmc = True
            wn_esc_s2 = np.stack([p2_records[int(hi)][1][:k2_w] for hi in esc_h_arr], axis=0)
            valid_w_s2 = wn_esc_s2 > np.float32(0.0)
            rud_masked = np.where(sl_m, q_cv_ply0_esc, np.float32(0.0))[:, None, :]
            u_leaf_s2 = np.where(valid_w_s2[:, :, None], u_leaf_s2 + rud_masked, u_leaf_s2).astype(
                np.float32
            )
        elif bool(self.cfg.rao_blackwell_ply0_dealin) and s2_mfmc_gamma_max > 0.0:
            s2_mfmc_gamma_max = 0.0
            if not self._warned_rb_mfmc:
                print(
                    "[eval-search-tpu] WARNING: --rao-blackwell-ply0-dealin forces "
                    "mfmc_gamma_max=0.0 to prevent Stage-1/ply-0 double-counting.",
                    flush=True,
                )
                self._warned_rb_mfmc = True
        _run_stage2_post_chunked(
            esc_h_arr,
            sl_m,
            u_leaf_s2,
            lat_raw,
            ct_raw,
            q1_raw,
            dealin_bk_arr=dealin_bk_esc,
            hero_top2_arr=hero_top2_esc,
            sashikomi_mask_arr=sash_mask_esc,
            tact_high_arr=tact_high_np[esc_g_ids],
            sigma_epi_val=float(self.cfg.sigma_epi_s2),
            mfmc_gamma_max_val=s2_mfmc_gamma_max,
            skip_stage1_val=skip_s1,
        )
        if ct_raw is not None:
            cert_cand_hard[esc_h_arr] |= np.any(np.asarray(ct_raw), axis=-1)
    return n_esc_tot, n_sash_batch
