"""Analytical lw==0 direct world sampling pass."""

from __future__ import annotations

import numpy as np


def _run_lw0_sampling(
    self,
    b1_np,
    b2_bias,
    b2d_np,
    b2w_l_np,
    b2w_l_on_dev,
    b2w_logits_all,
    b2w_p_np,
    def_count,
    enc_all,
    enc_on_dev,
    ess_hard,
    g_idx,
    g_wave,
    gather_enc_b2w_jit,
    gather_enc_jit,
    hard_ids,
    has_bnet_sp_all,
    has_infonce_sp_all,
    k1_w,
    k2_w,
    lw0_h_ids,
    lw_h_list,
    n_lw0,
    oo_np,
    oo_tau,
    oracle_s1_k1,
    p2_records,
    riichi_inv_tot,
    search_pool,
    tok_pub_128,
    use_unique_pps_sp,
) -> tuple[int, int]:
    from hydra3_v8.eval_search.constants import _INFONCE_G_BUCKETS
    from hydra3_v8.eval_search.planning import (
        _device_put_tuple,
        _pick_infonce_g_bucket,
        _resolve_defensive_count,
    )
    from hydra3_v8.eval_search.stage0 import _compute_ess_bayes_weights_np

    n_lw0_worlds = 0
    if n_lw0 > 0:
        has_bnet_sp = has_bnet_sp_all
        has_infonce_sp = has_infonce_sp_all
        has_enc_belief_sp = has_bnet_sp or has_infonce_sp
        lw0_g_all = hard_ids[lw0_h_ids]
        k_rec_lw = k2_w if oracle_s1_k1 else k1_w
        if has_enc_belief_sp:
            chunk_sz_lw = g_wave if has_bnet_sp else _INFONCE_G_BUCKETS[-1]
            k_sample_lw = k1_w if has_bnet_sp else k2_w
            def_count_lw = (
                def_count
                if has_bnet_sp
                else (
                    0
                    if self.cfg.oracle_belief
                    else _resolve_defensive_count(k2_w, float(self.cfg.opd_defensive_anchor_frac))
                )
            )
            for lw_off in range(0, n_lw0, chunk_sz_lw):
                h_sub_lw = lw0_h_ids[lw_off : lw_off + chunk_sz_lw]
                g_sub_lw = hard_ids[h_sub_lw]
                nr_lw = int(g_sub_lw.size)
                if has_bnet_sp and nr_lw < g_wave:
                    w_ids_lw = np.concatenate(
                        [g_sub_lw, np.repeat(g_sub_lw[-1:], g_wave - nr_lw)]
                    ).astype(np.int32)
                elif has_infonce_sp and (not has_bnet_sp):
                    b_ic_lw = _pick_infonce_g_bucket(nr_lw)
                    w_ids_lw = (
                        np.concatenate(
                            [g_sub_lw, np.repeat(g_sub_lw[-1:], b_ic_lw - nr_lw)]
                        ).astype(np.int32)
                        if nr_lw < b_ic_lw
                        else g_sub_lw.astype(np.int32)
                    )
                else:
                    w_ids_lw = g_sub_lw.astype(np.int32)
                self._s1_wave_seq += 1
                lw_seed = (int(self.cfg.seed) ^ (self._s1_wave_seq * 0x9E3779B97F4A7C15)) & (
                    (1 << 64) - 1
                )
                if enc_on_dev:
                    assert enc_all is not None
                    dev_sh = self.sharding if self.sharding is not None else enc_all.sharding
                    (w_ids_d,) = _device_put_tuple((w_ids_lw,), dev_sh)
                    if b2w_l_on_dev:
                        enc_lw, b2w_l_lw = gather_enc_b2w_jit(enc_all, b2w_logits_all, w_ids_d)
                    else:
                        enc_lw = gather_enc_jit(enc_all, w_ids_d)
                        b2w_l_lw = (
                            None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_lw])
                        )
                else:
                    enc_lw = (
                        None
                        if enc_all is None
                        else np.ascontiguousarray(np.asarray(enc_all)[w_ids_lw])
                    )
                    b2w_l_lw = (
                        None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_lw])
                    )
                ws_lw = search_pool.sample_worlds(
                    np.ascontiguousarray(g_idx[w_ids_lw], dtype=np.int32),
                    k_sample_lw,
                    n_real=nr_lw,
                    k2_worlds=k2_w,
                    defensive_count=def_count_lw,
                    compute_dealin=False,
                    compute_ron_util=False,
                    encode_priv_extra=False,
                    b2_logit_bias=b2_bias,
                    oracle_belief=bool(self.cfg.oracle_belief),
                    seed=lw_seed,
                    tok_pub_128=np.ascontiguousarray(tok_pub_128[w_ids_lw]),
                    encoded=enc_lw,
                    b1_probs=None if b1_np is None else np.ascontiguousarray(b1_np[w_ids_lw]),
                    b2_wait_logits=b2w_l_lw,
                    b2_wait_probs=(
                        None if b2w_p_np is None else np.ascontiguousarray(b2w_p_np[w_ids_lw])
                    ),
                    b2_danger_logits=(
                        None if b2d_np is None else np.ascontiguousarray(b2d_np[w_ids_lw])
                    ),
                )
                use_ht_lw = use_unique_pps_sp and ("infonce_ess_frac" in ws_lw)
                if "infonce_ess_frac" in ws_lw:
                    self.telemetry.record_infonce(np.asarray(ws_lw["infonce_ess_frac"])[:nr_lw])
                wv_lw_all = (np.asarray(ws_lw["world_valid"])[:nr_lw] > 0).astype(np.uint8)
                riichi_inv_tot += int(np.sum(wv_lw_all <= 0))
                n_lw0_worlds += nr_lw * int(wv_lw_all.shape[1])
                wv_lw_k2 = wv_lw_all[:, :k2_w]
                ll_lw_k2 = np.ascontiguousarray(
                    ws_lw["log_lik_delta"][:nr_lw, :k2_w], dtype=np.float32
                )
                wn_lw, ess_lw, vf_lw = _compute_ess_bayes_weights_np(
                    ll_lw_k2,
                    wv_lw_k2,
                    float(self.cfg.target_ess_ratio),
                    bypass_ess_temper=use_ht_lw,
                )
                ess_hard[h_sub_lw] = ess_lw
                for loc_i in range(nr_lw):
                    h_i = int(h_sub_lw[loc_i])
                    g_i = int(g_sub_lw[loc_i])
                    wn_pad = np.zeros((k_rec_lw,), dtype=np.float32)
                    wn_pad[:k2_w] = wn_lw[loc_i]
                    tau_i = float(oo_tau) if bool(oo_np[g_i]) else float(self.cfg.tau)
                    p2_records[h_i] = (
                        np.zeros((k_rec_lw, 32), dtype=np.float32),
                        wn_pad,
                        float(ess_lw[loc_i]),
                        float(vf_lw[loc_i]),
                        tau_i,
                    )
                    lw_h_list.append(h_i)
        else:
            self._s1_wave_seq += 1
            lw_seed = (int(self.cfg.seed) ^ (self._s1_wave_seq * 0x9E3779B97F4A7C15)) & (
                (1 << 64) - 1
            )
            def_count_k2 = (
                0
                if self.cfg.oracle_belief
                else _resolve_defensive_count(k2_w, float(self.cfg.opd_defensive_anchor_frac))
            )
            ws_lw = search_pool.sample_worlds(
                np.ascontiguousarray(g_idx[lw0_g_all], dtype=np.int32),
                k2_w,
                n_real=n_lw0,
                k2_worlds=k2_w,
                defensive_count=def_count_k2,
                compute_dealin=False,
                compute_ron_util=False,
                encode_priv_extra=False,
                b2_logit_bias=b2_bias,
                oracle_belief=bool(self.cfg.oracle_belief),
                seed=lw_seed,
                tok_pub_128=np.ascontiguousarray(tok_pub_128[lw0_g_all]),
                encoded=None,
                b1_probs=None if b1_np is None else np.ascontiguousarray(b1_np[lw0_g_all]),
                b2_wait_logits=(
                    None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[lw0_g_all])
                ),
                b2_wait_probs=(
                    None if b2w_p_np is None else np.ascontiguousarray(b2w_p_np[lw0_g_all])
                ),
                b2_danger_logits=(
                    None if b2d_np is None else np.ascontiguousarray(b2d_np[lw0_g_all])
                ),
            )
            use_ht_lw = use_unique_pps_sp and ("infonce_ess_frac" in ws_lw)
            if "infonce_ess_frac" in ws_lw:
                self.telemetry.record_infonce(np.asarray(ws_lw["infonce_ess_frac"])[:n_lw0])
            wv_lw_k2 = (np.asarray(ws_lw["world_valid"])[:n_lw0, :k2_w] > 0).astype(np.uint8)
            ll_lw_k2 = np.ascontiguousarray(ws_lw["log_lik_delta"][:n_lw0, :k2_w], dtype=np.float32)
            riichi_inv_tot += int(np.sum(wv_lw_k2 <= 0))
            n_lw0_worlds += n_lw0 * k2_w
            wn_lw, ess_lw, vf_lw = _compute_ess_bayes_weights_np(
                ll_lw_k2,
                wv_lw_k2,
                float(self.cfg.target_ess_ratio),
                bypass_ess_temper=use_ht_lw,
            )
            ess_hard[lw0_h_ids] = ess_lw
            for loc_i in range(n_lw0):
                h_i = int(lw0_h_ids[loc_i])
                g_i = int(lw0_g_all[loc_i])
                wn_pad = np.zeros((k_rec_lw,), dtype=np.float32)
                wn_pad[:k2_w] = wn_lw[loc_i]
                tau_i = float(oo_tau) if bool(oo_np[g_i]) else float(self.cfg.tau)
                p2_records[h_i] = (
                    np.zeros((k_rec_lw, 32), dtype=np.float32),
                    wn_pad,
                    float(ess_lw[loc_i]),
                    float(vf_lw[loc_i]),
                    tau_i,
                )
                lw_h_list.append(h_i)
    return riichi_inv_tot, n_lw0_worlds
