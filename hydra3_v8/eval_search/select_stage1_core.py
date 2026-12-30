"""Stage-1 PrivQ wave sampling, async prefetch, and post-processing passes."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from typing import Any

import numpy as np

from hydra3_v8.eval_search.search_inputs import Stage1PassesInputs


def _run_stage1_passes_impl(inputs: Stage1PassesInputs) -> int:
    self = inputs.runner
    b1_np = inputs.b1_np
    b2_bias = inputs.b2_bias
    b2d_np = inputs.b2d_np
    b2w_l_np = inputs.b2w_l_np
    b2w_l_on_dev = inputs.b2w_l_on_dev
    b2w_logits_all = inputs.b2w_logits_all
    b2w_p_np = inputs.b2w_p_np
    best_hard = inputs.best_hard
    can_async_prefetch = inputs.can_async_prefetch
    cand_feat_u16 = inputs.cand_feat_u16
    cb_np = inputs.cb_np
    compute_dealin_fn = inputs.compute_dealin_fn
    ct_np = inputs.ct_np
    dedup_gate = inputs.dedup_gate
    def_count = inputs.def_count
    desc_np = inputs.desc_np
    do_stage2_esc = inputs.do_stage2_esc
    enc_all = inputs.enc_all
    enc_on_dev = inputs.enc_on_dev
    eq_lg_hard_np = inputs.eq_lg_hard_np
    esc_h_list = inputs.esc_h_list
    ess_hard = inputs.ess_hard
    event_lens = inputs.event_lens
    events_u32 = inputs.events_u32
    fallback_di = inputs.fallback_di
    g_idx = inputs.g_idx
    g_wave = inputs.g_wave
    gather_enc_b2w_jit = inputs.gather_enc_b2w_jit
    gather_enc_jit = inputs.gather_enc_jit
    guard_kw = inputs.guard_kw
    hard_ids = inputs.hard_ids
    has_bnet_sp_all = inputs.has_bnet_sp_all
    has_infonce_sp_all = inputs.has_infonce_sp_all
    has_v73_in = inputs.has_v73_in
    jen_hard = inputs.jen_hard
    k1_s1 = inputs.k1_s1
    k2_w = inputs.k2_w
    lc_np = inputs.lc_np
    lg_np = inputs.lg_np
    lw3_fn = inputs.lw3_fn
    lw_exact_np = inputs.lw_exact_np
    lw_h_list = inputs.lw_h_list
    n_waves = inputs.n_waves
    need_p2_state = inputs.need_p2_state
    obscuro_k = inputs.obscuro_k
    obscuro_min_p = inputs.obscuro_min_p
    oo_np = inputs.oo_np
    oo_tau = inputs.oo_tau
    oracle_s1_k1 = inputs.oracle_s1_k1
    ov_hard = inputs.ov_hard
    p2_records = inputs.p2_records
    pur_hard = inputs.pur_hard
    q_bar_0_hard = inputs.q_bar_0_hard
    rii_np = inputs.rii_np
    s1_h_ids = inputs.s1_h_ids
    safe_prior = inputs.safe_prior
    search_pool = inputs.search_pool
    skip_s2_mask = inputs.skip_s2_mask
    sparta_kw = inputs.sparta_kw
    stage1_post_jit = inputs.stage1_post_jit
    starts = inputs.starts
    tact_high_np = inputs.tact_high_np
    tok_ext_u16 = inputs.tok_ext_u16
    tok_pub_128 = inputs.tok_pub_128
    use_rb_ply0 = inputs.use_rb_ply0
    use_s1_tail16 = inputs.use_s1_tail16
    use_s1_tail32 = inputs.use_s1_tail32
    use_unique_pps_sp = inputs.use_unique_pps_sp
    z_hard = inputs.z_hard
    import jax
    import jax.numpy as jnp

    from hydra3_v8.eval_search.constants import _INFONCE_G_BUCKETS
    from hydra3_v8.eval_search.planning import (
        _device_put_tuple,
        _pad_to_gwave,
        _pick_infonce_g_bucket,
        _prefetch_d2h,
    )

    riichi_inv_tot = 0

    def _prep_cpu_wave(
        start_i: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        int,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Any,
        np.ndarray | None,
        Any,
        np.ndarray | None,
        np.ndarray | None,
        int,
    ]:
        h_chunk_i = s1_h_ids[start_i : start_i + g_wave]
        chunk_i = hard_ids[h_chunk_i]
        n_real_i = int(chunk_i.size)
        # H3 + PathB-P2-4: G=16 (1024-row at K=64) or G=32 tail bucket halves Stage-1 padding.
        if use_s1_tail16 and n_real_i <= 16:
            g_cur_i = 16
        elif use_s1_tail32 and n_real_i <= 32:
            g_cur_i = 32
        else:
            g_cur_i = g_wave
        w_ids_i = (
            np.concatenate([chunk_i, np.repeat(chunk_i[-1:], g_cur_i - n_real_i)])
            if n_real_i < g_cur_i
            else chunk_i
        ).astype(np.int32)
        self._s1_wave_seq += 1
        wave_seed_i = (int(self.cfg.seed) ^ (self._s1_wave_seq * 0x9E3779B97F4A7C15)) & (
            (1 << 64) - 1
        )
        g_idx_w = np.ascontiguousarray(g_idx[w_ids_i], dtype=np.int32)
        tok_w = np.ascontiguousarray(tok_pub_128[w_ids_i])
        b1_w = None if b1_np is None else np.ascontiguousarray(b1_np[w_ids_i])
        b2w_p_w = None if b2w_p_np is None else np.ascontiguousarray(b2w_p_np[w_ids_i])
        b2d_w = None if b2d_np is None else np.ascontiguousarray(b2d_np[w_ids_i])
        if enc_on_dev:
            assert enc_all is not None
            dev_sh = self.sharding if self.sharding is not None else enc_all.sharding
            if (
                has_infonce_sp_all
                and (not has_bnet_sp_all)
                and (not b2w_l_on_dev)
                and n_real_i <= _INFONCE_G_BUCKETS[-1]
            ):
                b_ic_i = _pick_infonce_g_bucket(n_real_i)
                w_ids_enc_i = (
                    np.concatenate([chunk_i, np.repeat(chunk_i[-1:], b_ic_i - n_real_i)]).astype(
                        np.int32
                    )
                    if n_real_i < b_ic_i
                    else chunk_i.astype(np.int32)
                )
            else:
                w_ids_enc_i = w_ids_i
            (w_ids_d,) = _device_put_tuple((w_ids_enc_i,), dev_sh)
            if b2w_l_on_dev:
                enc_w, b2w_l_w = gather_enc_b2w_jit(enc_all, b2w_logits_all, w_ids_d)
            else:
                enc_w = gather_enc_jit(enc_all, w_ids_d)
                b2w_l_w = None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_i])
        else:
            enc_w = None if enc_all is None else np.ascontiguousarray(np.asarray(enc_all)[w_ids_i])
            b2w_l_w = None if b2w_l_np is None else np.ascontiguousarray(b2w_l_np[w_ids_i])
        return (
            h_chunk_i,
            chunk_i,
            n_real_i,
            g_cur_i,
            w_ids_i,
            g_idx_w,
            tok_w,
            enc_w,
            b1_w,
            b2w_l_w,
            b2w_p_w,
            b2d_w,
            wave_seed_i,
        )

    def _run_sample_worlds(
        g_idx_w: np.ndarray,
        n_real_i: int,
        tok_w: np.ndarray,
        enc_w: Any,
        b1_w: np.ndarray | None,
        b2w_l_w: Any,
        b2w_p_w: np.ndarray | None,
        b2d_w: np.ndarray | None,
        wave_seed_i: int,
    ) -> dict[str, np.ndarray]:
        return search_pool.sample_worlds(
            g_idx_w,
            k1_s1,
            n_real=n_real_i,
            k2_worlds=k2_w,
            defensive_count=def_count,
            compute_dealin=False,
            compute_ron_util=False,
            b2_logit_bias=b2_bias,
            oracle_belief=bool(self.cfg.oracle_belief),
            store_all_worlds=use_rb_ply0,
            seed=wave_seed_i,
            tok_pub_128=tok_w,
            encoded=enc_w,
            b1_probs=b1_w,
            b2_wait_logits=b2w_l_w,
            b2_wait_probs=b2w_p_w,
            b2_danger_logits=b2d_w,
        )

    def _enqueue_s1_wave(
        cur_prep_i: tuple[
            np.ndarray,
            np.ndarray,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Any,
            np.ndarray | None,
            Any,
            np.ndarray | None,
            np.ndarray | None,
            int,
        ],
        ws_i: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray], Any]:
        nonlocal riichi_inv_tot
        h_chunk, chunk, n_real, g_cur, w_ids, tok_w_h = (
            cur_prep_i[0],
            cur_prep_i[1],
            cur_prep_i[2],
            cur_prep_i[3],
            cur_prep_i[4],
            cur_prep_i[6],
        )
        if "infonce_ess_frac" in ws_i:
            self.telemetry.record_infonce(np.asarray(ws_i["infonce_ess_frac"])[:n_real])
        w_val_full = (np.asarray(ws_i["world_valid"]) > 0).astype(np.uint8)
        riichi_inv_tot += int(np.sum(w_val_full[:n_real] <= 0))
        ll_full = np.ascontiguousarray(ws_i["log_lik_delta"], dtype=np.float32)

        ev_w_h = np.ascontiguousarray(events_u32[w_ids], dtype=np.uint32)
        el_w_h = np.ascontiguousarray(event_lens[w_ids], dtype=np.int32)
        desc_w_h = np.ascontiguousarray(desc_np[w_ids], dtype=np.int8)
        lc_w_h = np.ascontiguousarray(lc_np[w_ids], dtype=np.int32)
        eq_w_h = None if eq_lg_hard_np is None else _pad_to_gwave(eq_lg_hard_np[h_chunk], g_cur)

        s1_put_raw: tuple[Any, ...] = (
            tok_w_h,
            ev_w_h,
            el_w_h,
            desc_w_h,
            lc_w_h,
            np.ascontiguousarray(ws_i["priv_extra"]),
            ll_full,
            w_val_full,
            np.ascontiguousarray(lg_np[w_ids], dtype=np.float32),
            eq_w_h,
            np.ascontiguousarray(cb_np[w_ids], dtype=np.bool_),
            np.ascontiguousarray(ct_np[w_ids], dtype=np.bool_),
            np.ascontiguousarray(rii_np[w_ids], dtype=np.bool_),
            np.ascontiguousarray(oo_np[w_ids], dtype=np.bool_),
            np.ascontiguousarray(tact_high_np[w_ids], dtype=np.bool_),
        )
        if has_v73_in:
            assert tok_ext_u16 is not None and cand_feat_u16 is not None
            s1_put_raw = s1_put_raw + (
                np.ascontiguousarray(tok_ext_u16[w_ids]),
                np.ascontiguousarray(cand_feat_u16[w_ids]),
            )
        s1_put_dev = _device_put_tuple(s1_put_raw, self.sharding)
        (
            tok_w_d,
            ev_w_d,
            el_w_d,
            desc_w_d,
            lc_w_d,
            priv_w_d,
            ll_w_d,
            wv_w_d,
            lg_w_d,
            eq_lg_w_d,
            cb_w_d,
            ct_w_d,
            rii_w_d,
            oo_w_d,
            tact_w_d,
        ) = s1_put_dev[:15]

        assert self.stage1_privq_fn is not None
        if has_v73_in:
            q_priv_w = self.stage1_privq_fn(
                self.privq_params,
                tok_w_d,
                ev_w_d,
                el_w_d,
                desc_w_d,
                lc_w_d,
                priv_w_d,
                s1_put_dev[15],
                s1_put_dev[16],
            )
        else:
            q_priv_w = self.stage1_privq_fn(
                self.privq_params,
                tok_w_d,
                ev_w_d,
                el_w_d,
                desc_w_d,
                lc_w_d,
                priv_w_d,
            )
        # PathB-P2-2: Oracle belief runs Stage-1 PrivQ at K=1 (64x faster), then tiles K=1->2
        # on device so stage1_post_jit sees n_ess=2>1 with identical var=0, se=sigma_epi.
        if oracle_s1_k1 and int(q_priv_w.shape[1]) == 1:
            q_priv_post = jnp.repeat(q_priv_w, 2, axis=1)
            ll_post = jnp.repeat(ll_w_d, 2, axis=1)
            wv_post = jnp.repeat(wv_w_d, 2, axis=1)
        else:
            q_priv_post, ll_post, wv_post = q_priv_w, ll_w_d, wv_w_d
        use_ht_s1 = use_unique_pps_sp and ("infonce_ess_frac" in ws_i)
        host_s1_dev, dev_s1_state = stage1_post_jit(
            q_priv_post,
            ll_post,
            wv_post,
            lg_w_d,
            eq_lg_w_d,
            lc_w_d,
            desc_w_d,
            cb_w_d,
            ct_w_d,
            rii_w_d,
            oo_w_d,
            tact_w_d,
            target_ess_ratio=float(self.cfg.target_ess_ratio),
            bypass_ess_temper=use_ht_s1,
            tau=float(self.cfg.tau),
            oorasu_tau=oo_tau,
            margin_delta=float(self.cfg.margin_delta),
            dedup_margin_gate=dedup_gate,
            s1_disagree_z_min=float(self.cfg.s1_disagree_z_min),
            beta_mag=float(self.cfg.beta_mag),
            c_q=float(self.cfg.c_q),
            sigma_epi=float(self.cfg.sigma_epi_s1),
            welch_z0=float(self.cfg.welch_z0),
            do_stage2_esc=do_stage2_esc,
            obscuro_k=obscuro_k,
            obscuro_min_p=obscuro_min_p,
            allow_self_eq=bool(self.cfg.allow_self_eq),
            enable_safety_guard=bool(self.cfg.enable_safety_guard),
            use_split_half_guard=bool(self.cfg.use_split_half_guard),
            **sparta_kw,
            **guard_kw,
        )
        w_norm_w, _ess_w_d, vfrac_w_d, tau_w_d = dev_s1_state
        # H3: Single bundled D2H fetch per wave (eliminates 2nd serial device_get!).
        fetch_bundle = (
            (host_s1_dev, q_priv_w, w_norm_w, vfrac_w_d, tau_w_d)
            if need_p2_state
            else (host_s1_dev,)
        )
        for item in host_s1_dev:
            _prefetch_d2h(item)
        if need_p2_state:
            for item in (q_priv_w, w_norm_w, vfrac_w_d, tau_w_d):
                _prefetch_d2h(item)
        return h_chunk, chunk, n_real, ws_i, fetch_bundle

    def _drain_s1_wave(
        inflight_i: tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray], Any],
    ) -> None:
        h_chunk, chunk, n_real, ws_i, fetch_bundle = inflight_i
        got_bundle = jax.device_get(fetch_bundle)
        best_h, ov_h, esc_h, jen_h, pur_h, ess_h, q_bar_0_h, z_s1_h = got_bundle[0]

        if self.cfg.allow_stage1_override:
            best_c = np.array(best_h[:n_real], dtype=np.int32, copy=True)
            best_hard[h_chunk] = best_c
            if obscuro_k > 0:
                ov_hard[h_chunk] = (lc_np[chunk] >= 2) & (best_c != safe_prior[chunk])
            else:
                ov_hard[h_chunk] = np.asarray(ov_h[:n_real], dtype=np.bool_)
        jen_hard[h_chunk] = np.asarray(jen_h[:n_real], dtype=np.float32)
        pur_hard[h_chunk] = np.asarray(pur_h[:n_real], dtype=np.float32)
        ess_c = np.asarray(ess_h[:n_real], dtype=np.float32)
        ess_hard[h_chunk] = ess_c
        q_bar_0_hard[h_chunk] = np.asarray(q_bar_0_h[:n_real], dtype=np.float32)
        if z_hard is not None:
            z_hard[h_chunk] = np.asarray(z_s1_h[:n_real], dtype=np.float32)

        is_lw_c = lw_exact_np[chunk] if lw3_fn is not None else np.zeros((n_real,), dtype=np.bool_)
        is_esc_c = (
            np.asarray(esc_h[:n_real], dtype=np.bool_)
            if do_stage2_esc
            else np.zeros((n_real,), dtype=np.bool_)
        )
        if skip_s2_mask is not None:
            is_esc_c = is_esc_c & (~skip_s2_mask[chunk])
        p2_loc = np.flatnonzero(is_lw_c | is_esc_c)
        if p2_loc.size > 0:
            q_priv_np = np.asarray(got_bundle[1], dtype=np.float32)
            w_norm_np = np.asarray(got_bundle[2], dtype=np.float32)
            vfrac_np = np.asarray(got_bundle[3], dtype=np.float32)
            tau_np = np.asarray(got_bundle[4], dtype=np.float32)
            di_raw = ws_i.get("deal_in_prob") if compute_dealin_fn is None else None
            rud_raw = ws_i.get("ron_util_delta") if compute_dealin_fn is None else None
            rud5_raw = ws_i.get("ron_util_delta_red5") if compute_dealin_fn is None else None
            for loc_i in p2_loc.tolist():
                h_i = int(h_chunk[loc_i])
                if oracle_s1_k1 and int(q_priv_np.shape[1]) == 1:
                    q_rec = np.broadcast_to(q_priv_np[loc_i, :1, :], (k2_w, 32)).copy()
                    vf_i = float(vfrac_np[loc_i])
                    wn_rec = (
                        np.full((k2_w,), 1.0 / float(k2_w), dtype=np.float32)
                        if vf_i > 0.0
                        else np.zeros((k2_w,), dtype=np.float32)
                    )
                else:
                    q_rec = q_priv_np[loc_i].copy()
                    wn_rec = w_norm_np[loc_i].copy()
                p2_records[h_i] = (
                    q_rec,
                    wn_rec,
                    float(ess_c[loc_i]),
                    float(vfrac_np[loc_i]),
                    float(tau_np[loc_i]),
                )
                if di_raw is not None or rud_raw is not None or rud5_raw is not None:
                    fallback_di[h_i] = (
                        None if di_raw is None else np.asarray(di_raw)[loc_i].copy(),
                        None if rud_raw is None else np.asarray(rud_raw)[loc_i].copy(),
                        None if rud5_raw is None else np.asarray(rud5_raw)[loc_i].copy(),
                    )
                if bool(is_lw_c[loc_i]):
                    lw_h_list.append(h_i)
                if bool(is_esc_c[loc_i]):
                    esc_h_list.append(h_i)

    pending_fut: Future[dict[str, np.ndarray]] | None = None
    next_prep: (
        tuple[
            np.ndarray,
            np.ndarray,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Any,
            np.ndarray | None,
            Any,
            np.ndarray | None,
            np.ndarray | None,
            int,
        ]
        | None
    ) = None
    inflight_prev: tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray], Any] | None = None
    try:
        # H3: Inter-wave Stage-1 pipeline — enqueue wave i+1 BEFORE calling device_get(wave i).
        for w_i, start in enumerate(starts):
            if can_async_prefetch:
                if w_i == 0:
                    cur_prep = _prep_cpu_wave(start)
                    ws = _run_sample_worlds(
                        cur_prep[5],
                        cur_prep[2],
                        cur_prep[6],
                        cur_prep[7],
                        cur_prep[8],
                        cur_prep[9],
                        cur_prep[10],
                        cur_prep[11],
                        cur_prep[12],
                    )
                else:
                    assert pending_fut is not None and next_prep is not None
                    cur_prep = next_prep
                    ws = pending_fut.result()
                    pending_fut = None
                    next_prep = None
                if w_i + 1 < n_waves:
                    next_prep = _prep_cpu_wave(starts[w_i + 1])
                    if self._prefetch_pool is None:
                        self._prefetch_pool = ThreadPoolExecutor(
                            max_workers=1, thread_name_prefix="s1-prefetch"
                        )
                    pending_fut = self._prefetch_pool.submit(
                        _run_sample_worlds,
                        next_prep[5],
                        next_prep[2],
                        next_prep[6],
                        next_prep[7],
                        next_prep[8],
                        next_prep[9],
                        next_prep[10],
                        next_prep[11],
                        next_prep[12],
                    )
            else:
                cur_prep = _prep_cpu_wave(start)
                ws = _run_sample_worlds(
                    cur_prep[5],
                    cur_prep[2],
                    cur_prep[6],
                    cur_prep[7],
                    cur_prep[8],
                    cur_prep[9],
                    cur_prep[10],
                    cur_prep[11],
                    cur_prep[12],
                )
            inflight_cur = _enqueue_s1_wave(cur_prep, ws)
            if inflight_prev is not None:
                _drain_s1_wave(inflight_prev)
            inflight_prev = inflight_cur
        if inflight_prev is not None:
            _drain_s1_wave(inflight_prev)
    finally:
        if pending_fut is not None:
            wait_futures((pending_fut,))
    return riichi_inv_tot
