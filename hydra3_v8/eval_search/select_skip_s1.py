"""Path-B skip-Stage-1 direct Stage-2 world sampling pass."""

from __future__ import annotations

import numpy as np


def _run_skip_s1_sampling(
    self,
    b1_np,
    b2_bias,
    b2d_np,
    b2w_l_np,
    b2w_l_on_dev,
    b2w_logits_all,
    b2w_p_np,
    compute_dealin_fn,
    do_stage2_esc,
    enc_all,
    enc_on_dev,
    esc_h_list,
    ess_hard,
    fallback_di,
    g_idx,
    g_wave,
    gather_enc_b2w_jit,
    gather_enc_jit,
    hard_ids,
    has_bnet_sp_all,
    has_infonce_sp_all,
    k1_w,
    k2_w,
    lw3_fn,
    lw_exact_np,
    lw_h_list,
    n_hard,
    oo_np,
    oo_tau,
    p2_records,
    search_pool,
    skip_s1,
    tok_pub_128,
    use_rb_ply0,
    use_unique_pps_sp,
) -> tuple[int, int]:
    from hydra3_v8.eval_search.constants import _INFONCE_G_BUCKETS
    from hydra3_v8.eval_search.planning import (
        _device_put_tuple,
        _pick_infonce_g_bucket,
        _resolve_defensive_count,
    )
    from hydra3_v8.eval_search.stage0 import _compute_ess_bayes_weights_np

    riichi_inv_tot = 0
    n_skip_s1_worlds = 0
    if skip_s1:
        # PathB-P0-2: Completely bypass Stage-1 PrivQ and tier1_resolved filtering.
        # Sample Stage-2 worlds directly with encode_priv_extra=False and escalate all hard turns.
        k_sample_skip = k1_w if use_rb_ply0 else k2_w
        def_count_skip = (
            0
            if self.cfg.oracle_belief
            else _resolve_defensive_count(k_sample_skip, float(self.cfg.opd_defensive_anchor_frac))
        )
        has_bnet_sp = has_bnet_sp_all
        has_infonce_sp = has_infonce_sp_all
        chunk_sz_skip = (
            g_wave
            if has_bnet_sp
            else (_INFONCE_G_BUCKETS[-1] if has_infonce_sp else max(1, n_hard))
        )
        for s_off in range(0, n_hard, chunk_sz_skip):
            h_sub = np.arange(s_off, min(n_hard, s_off + chunk_sz_skip), dtype=np.int32)
            g_sub = hard_ids[h_sub]
            nr_sub = int(g_sub.size)
            if has_bnet_sp and nr_sub < g_wave:
                w_ids_sub = np.concatenate([g_sub, np.repeat(g_sub[-1:], g_wave - nr_sub)]).astype(
                    np.int32
                )
            elif has_infonce_sp and (not has_bnet_sp):
                b_ic = _pick_infonce_g_bucket(nr_sub)
                w_ids_sub = (
                    np.concatenate([g_sub, np.repeat(g_sub[-1:], b_ic - nr_sub)]).astype(np.int32)
                    if nr_sub < b_ic
                    else g_sub.astype(np.int32)
                )
            else:
                w_ids_sub = g_sub.astype(np.int32)
            self._s1_wave_seq += 1
            sk_seed = (int(self.cfg.seed) ^ (self._s1_wave_seq * 0x9E3779B97F4A7C15)) & (
                (1 << 64) - 1
            )
            if enc_on_dev:
                assert enc_all is not None
                dev_sh = self.sharding if self.sharding is not None else enc_all.sharding
                (w_ids_d,) = _device_put_tuple((w_ids_sub,), dev_sh)
                if b2w_l_on_dev:
                    enc_sub, b2w_l_sub = gather_enc_b2w_jit(enc_all, b2w_logits_all, w_ids_d)
                else:
                    enc_sub = gather_enc_jit(enc_all, w_ids_d)
                    b2w_l_sub = (
                        None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_sub])
                    )
            else:
                enc_sub = (
                    None
                    if enc_all is None
                    else np.ascontiguousarray(np.asarray(enc_all)[w_ids_sub])
                )
                b2w_l_sub = None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_sub])
            ws_sk = search_pool.sample_worlds(
                np.ascontiguousarray(g_idx[w_ids_sub], dtype=np.int32),
                k_sample_skip,
                n_real=nr_sub,
                k2_worlds=k2_w,
                defensive_count=def_count_skip,
                compute_dealin=False,
                compute_ron_util=False,
                encode_priv_extra=False,
                b2_logit_bias=b2_bias,
                oracle_belief=bool(self.cfg.oracle_belief),
                store_all_worlds=use_rb_ply0,
                seed=sk_seed,
                tok_pub_128=np.ascontiguousarray(tok_pub_128[w_ids_sub]),
                encoded=enc_sub,
                b1_probs=None if b1_np is None else np.ascontiguousarray(b1_np[w_ids_sub]),
                b2_wait_logits=b2w_l_sub,
                b2_wait_probs=(
                    None if b2w_p_np is None else np.ascontiguousarray(b2w_p_np[w_ids_sub])
                ),
                b2_danger_logits=(
                    None if b2d_np is None else np.ascontiguousarray(b2d_np[w_ids_sub])
                ),
            )
            use_ht_sk = use_unique_pps_sp and ("infonce_ess_frac" in ws_sk)
            if "infonce_ess_frac" in ws_sk:
                self.telemetry.record_infonce(np.asarray(ws_sk["infonce_ess_frac"])[:nr_sub])
            wv_sk_all = (np.asarray(ws_sk["world_valid"])[:nr_sub] > 0).astype(np.uint8)
            riichi_inv_tot += int(np.sum(wv_sk_all <= 0))
            n_skip_s1_worlds += nr_sub * int(wv_sk_all.shape[1])
            wv_sk_k2 = wv_sk_all[:, :k2_w]
            ll_sk_k2 = np.ascontiguousarray(
                ws_sk["log_lik_delta"][:nr_sub, :k2_w], dtype=np.float32
            )
            wn_sk, ess_sk, vf_sk = _compute_ess_bayes_weights_np(
                ll_sk_k2,
                wv_sk_k2,
                float(self.cfg.target_ess_ratio),
                bypass_ess_temper=use_ht_sk,
            )
            ess_hard[h_sub] = ess_sk
            di_raw_sk = ws_sk.get("deal_in_prob") if compute_dealin_fn is None else None
            rud_raw_sk = ws_sk.get("ron_util_delta") if compute_dealin_fn is None else None
            rud5_raw_sk = ws_sk.get("ron_util_delta_red5") if compute_dealin_fn is None else None
            for loc_i in range(nr_sub):
                h_i = int(h_sub[loc_i])
                g_i = int(g_sub[loc_i])
                tau_i = float(oo_tau) if bool(oo_np[g_i]) else float(self.cfg.tau)
                p2_records[h_i] = (
                    np.zeros((k2_w, 32), dtype=np.float32),
                    wn_sk[loc_i].copy(),
                    float(ess_sk[loc_i]),
                    float(vf_sk[loc_i]),
                    tau_i,
                )
                if di_raw_sk is not None or rud_raw_sk is not None or rud5_raw_sk is not None:
                    fallback_di[h_i] = (
                        None if di_raw_sk is None else np.asarray(di_raw_sk)[loc_i].copy(),
                        None if rud_raw_sk is None else np.asarray(rud_raw_sk)[loc_i].copy(),
                        None if rud5_raw_sk is None else np.asarray(rud5_raw_sk)[loc_i].copy(),
                    )
                if lw3_fn is not None and bool(lw_exact_np[g_i]):
                    lw_h_list.append(h_i)
                elif do_stage2_esc:
                    esc_h_list.append(h_i)
    return riichi_inv_tot, n_skip_s1_worlds
