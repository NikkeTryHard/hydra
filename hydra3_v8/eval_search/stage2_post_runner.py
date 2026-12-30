"""Chunked Stage-2 post-processing runner for the search coordinator."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydra3_v8.eval_search.planning import _device_put_tuple, _pad_to_gwave
from hydra3_v8.eval_search.stage2_post import _run_stage2_post_np


class _Stage2PostRunner:
    """Closure context for chunked Stage-2 host/device post-processing."""

    def __init__(self, owner: Any, **captured: Any) -> None:
        self._owner = owner
        self.best_hard = captured["best_hard"]
        self.cand_feat_u16 = captured["cand_feat_u16"]
        self.cb_np = captured["cb_np"]
        self.ct_np = captured["ct_np"]
        self.desc_np = captured["desc_np"]
        self.eq_lg_hard_np = captured["eq_lg_hard_np"]
        self.event_lens = captured["event_lens"]
        self.events_u32 = captured["events_u32"]
        self.g_wave = captured["g_wave"]
        self.guard_kw = captured["guard_kw"]
        self.hard_ids = captured["hard_ids"]
        self.jen_hard = captured["jen_hard"]
        self.lc_np = captured["lc_np"]
        self.lg_np = captured["lg_np"]
        self.obscuro_k = captured["obscuro_k"]
        self.obscuro_min_p = captured["obscuro_min_p"]
        self.ov_hard = captured["ov_hard"]
        self.p2_records = captured["p2_records"]
        self.pur_hard = captured["pur_hard"]
        self.q_s2_hard = captured["q_s2_hard"]
        self.safe_prior = captured["safe_prior"]
        self.sparta_kw = captured["sparta_kw"]
        self.stage2_post_jit = captured["stage2_post_jit"]
        self.tok_ext_u16 = captured["tok_ext_u16"]
        self.tok_pub_128 = captured["tok_pub_128"]
        self.z_hard = captured["z_hard"]

    def __call__(
        self,
        h_ids_arr: np.ndarray,
        sl_m_arr: np.ndarray,
        u_leaf_arr: np.ndarray,
        lat_arr: np.ndarray | None,
        ct_raw_arr: np.ndarray | None,
        q1_raw_arr: np.ndarray | None,
        *,
        dealin_bk_arr: np.ndarray | None = None,
        hero_top2_arr: np.ndarray | None = None,
        sashikomi_mask_arr: np.ndarray | None = None,
        tact_high_arr: np.ndarray | None = None,
        sigma_epi_val: float,
        mfmc_gamma_max_val: float,
        skip_stage1_val: bool = False,
    ) -> None:
        import jax

        best_hard = self.best_hard
        cand_feat_u16 = self.cand_feat_u16
        cb_np = self.cb_np
        ct_np = self.ct_np
        desc_np = self.desc_np
        eq_lg_hard_np = self.eq_lg_hard_np
        event_lens = self.event_lens
        events_u32 = self.events_u32
        g_wave = self.g_wave
        guard_kw = self.guard_kw
        hard_ids = self.hard_ids
        jen_hard = self.jen_hard
        lc_np = self.lc_np
        lg_np = self.lg_np
        obscuro_k = self.obscuro_k
        obscuro_min_p = self.obscuro_min_p
        ov_hard = self.ov_hard
        p2_records = self.p2_records
        pur_hard = self.pur_hard
        q_s2_hard = self.q_s2_hard
        safe_prior = self.safe_prior
        sparta_kw = self.sparta_kw
        stage2_post_jit = self.stage2_post_jit
        tok_ext_u16 = self.tok_ext_u16
        tok_pub_128 = self.tok_pub_128
        z_hard = self.z_hard
        n_tot = int(h_ids_arr.size)
        if n_tot == 0:
            return
        if bool(self._owner.cfg.host_stage2_post):
            g_all = hard_ids[h_ids_arr]
            q_all = np.stack([p2_records[int(hi)][0] for hi in h_ids_arr], axis=0)
            wn_all = np.stack([p2_records[int(hi)][1] for hi in h_ids_arr], axis=0)
            es_all = np.array([p2_records[int(hi)][2] for hi in h_ids_arr], dtype=np.float32)
            vf_all = np.array([p2_records[int(hi)][3] for hi in h_ids_arr], dtype=np.float32)
            tu_all = np.array([p2_records[int(hi)][4] for hi in h_ids_arr], dtype=np.float32)
            eq_all = None if eq_lg_hard_np is None else eq_lg_hard_np[h_ids_arr]
            ct_comb = (
                ct_np[g_all]
                if ct_raw_arr is None
                else (ct_np[g_all] | np.asarray(ct_raw_arr, dtype=np.bool_))
            )
            k2_loc = int(u_leaf_arr.shape[1])
            q1_use = (
                q_all[:, :k2_loc, :]
                if (
                    q1_raw_arr is None
                    and (int(q_all.shape[1]) > k2_loc or float(mfmc_gamma_max_val) <= 0.0)
                )
                else q1_raw_arr
            )
            s2_np = _run_stage2_post_np(
                lg_np[g_all],
                lc_np[g_all],
                q_all,
                wn_all,
                es_all,
                vf_all,
                shortlist_mask=sl_m_arr,
                u_leaf=u_leaf_arr,
                q_1ply=q1_use,
                eq_logits=eq_all,
                cert_bottom_mask=cb_np[g_all],
                cert_top_mask=ct_comb,
                desc_bk=desc_np[g_all],
                leaf_latched=lat_arr,
                dealin_probs_bk=dealin_bk_arr,
                hero_top2_south=hero_top2_arr,
                is_sashikomi=sashikomi_mask_arr,
                is_tactical_high=tact_high_arr,
                tau_opd=tu_all,
                beta_eq=float(self._owner.cfg.beta_mag),
                c_q=float(self._owner.cfg.c_q),
                sigma_epi=float(sigma_epi_val),
                welch_z0=float(self._owner.cfg.welch_z0),
                stage2_rollout_blend=float(self._owner.cfg.stage2_rollout_blend),
                mfmc_gamma_min=min(0.60, float(mfmc_gamma_max_val)),
                mfmc_gamma_max=float(mfmc_gamma_max_val),
                allow_self_eq=bool(self._owner.cfg.allow_self_eq),
                enable_safety_guard=bool(self._owner.cfg.enable_safety_guard),
                use_split_half_guard=bool(self._owner.cfg.use_split_half_guard),
                di_guard_delta=float(self._owner.cfg.di_guard_delta),
                di_guard_z_min=float(self._owner.cfg.di_guard_z_min),
                obscuro_k=obscuro_k,
                obscuro_min_p=obscuro_min_p,
                skip_stage1_privq=bool(skip_stage1_val),
                **sparta_kw,
                **guard_kw,
            )
            b_s2 = s2_np["best_action"]
            best_hard[h_ids_arr] = b_s2
            if obscuro_k > 0:
                ov_hard[h_ids_arr] = (lc_np[g_all] >= 2) & (b_s2 != safe_prior[g_all])
            else:
                ov_hard[h_ids_arr] = s2_np["override"]
            jen_hard[h_ids_arr] = s2_np["delta_jensen"]
            pur_hard[h_ids_arr] = s2_np["gamma"]
            if z_hard is not None:
                z_hard[h_ids_arr] = s2_np["z_crn"]
            if q_s2_hard is not None:
                q_s2_hard[h_ids_arr] = s2_np["q_completed"]
            if self._owner.opd_shard_writer is not None:
                self._owner.opd_shard_writer.append(
                    tok_pub_128=tok_pub_128[g_all],
                    events_u32=events_u32[g_all],
                    event_lens=event_lens[g_all],
                    desc_bk=desc_np[g_all],
                    legal_counts=lc_np[g_all],
                    sigma_star=s2_np["sigma_star"],
                    q_completed=s2_np["q_completed"],
                    old_logits=lg_np[g_all],
                    override_mask=s2_np["override_mask"],
                    dq_gain=s2_np["dq_gain"],
                    gamma_purif=s2_np["gamma"],
                    delta_jensen=s2_np["delta_jensen"],
                    tok_ext_u16=(tok_ext_u16[g_all] if tok_ext_u16 is not None else None),
                    cand_feat_u16=(cand_feat_u16[g_all] if cand_feat_u16 is not None else None),
                )
                self._owner.telemetry.opd_roots_dumped = self._owner.opd_shard_writer.total_written
                self._owner.telemetry.opd_shards_written = (
                    self._owner.opd_shard_writer.shards_written
                )
            return

        esc_id_pad = np.arange(g_wave, dtype=np.int32)
        want_extra = self._owner.opd_shard_writer is not None
        for s_off in range(0, n_tot, g_wave):
            e_off = min(n_tot, s_off + g_wave)
            m_n = e_off - s_off
            h_sub = h_ids_arr[s_off:e_off]
            g_sub = hard_ids[h_sub]
            q_sub = np.stack([p2_records[int(hi)][0] for hi in h_sub], axis=0)
            wn_sub = np.stack([p2_records[int(hi)][1] for hi in h_sub], axis=0)
            es_sub = np.array([p2_records[int(hi)][2] for hi in h_sub], dtype=np.float32)
            vf_sub = np.array([p2_records[int(hi)][3] for hi in h_sub], dtype=np.float32)
            tu_sub = np.array([p2_records[int(hi)][4] for hi in h_sub], dtype=np.float32)
            eq_sub = None if eq_lg_hard_np is None else _pad_to_gwave(eq_lg_hard_np[h_sub], g_wave)
            lat_sub = (
                None
                if lat_arr is None
                else _pad_to_gwave(np.asarray(lat_arr[s_off:e_off], dtype=np.bool_), g_wave)
            )
            ct_sub = (
                None
                if ct_raw_arr is None
                else _pad_to_gwave(np.asarray(ct_raw_arr[s_off:e_off], dtype=np.bool_), g_wave)
            )
            q1_sub = (
                None
                if q1_raw_arr is None
                else _pad_to_gwave(np.asarray(q1_raw_arr[s_off:e_off], dtype=np.float32), g_wave)
            )
            di_sub = (
                None
                if dealin_bk_arr is None
                else _pad_to_gwave(np.asarray(dealin_bk_arr[s_off:e_off], dtype=np.float32), g_wave)
            )
            top2_sub = (
                None
                if hero_top2_arr is None
                else _pad_to_gwave(np.asarray(hero_top2_arr[s_off:e_off], dtype=np.bool_), g_wave)
            )
            sash_sub = (
                None
                if sashikomi_mask_arr is None
                else _pad_to_gwave(
                    np.asarray(sashikomi_mask_arr[s_off:e_off], dtype=np.bool_), g_wave
                )
            )
            tact_sub = (
                None
                if tact_high_arr is None
                else _pad_to_gwave(np.asarray(tact_high_arr[s_off:e_off], dtype=np.bool_), g_wave)
            )
            (
                esc_pad_d,
                lg_s2_d,
                eq_s2_d,
                lc_s2_d,
                desc_s2_d,
                q_s2_d,
                wn_s2_d,
                es_s2_d,
                vf_s2_d,
                cb_s2_d,
                ct_s2_d,
                tu_s2_d,
                sl_s2_d,
                u_s2_d,
                lat_s2_d,
                ct_raw_s2_d,
                q1_raw_s2_d,
                di_s2_d,
                top2_s2_d,
                sash_s2_d,
                tact_s2_d,
            ) = _device_put_tuple(
                (
                    esc_id_pad,
                    _pad_to_gwave(np.ascontiguousarray(lg_np[g_sub], dtype=np.float32), g_wave),
                    eq_sub,
                    _pad_to_gwave(np.ascontiguousarray(lc_np[g_sub], dtype=np.int32), g_wave),
                    _pad_to_gwave(np.ascontiguousarray(desc_np[g_sub], dtype=np.int8), g_wave),
                    _pad_to_gwave(q_sub, g_wave),
                    _pad_to_gwave(wn_sub, g_wave),
                    _pad_to_gwave(es_sub, g_wave),
                    _pad_to_gwave(vf_sub, g_wave),
                    _pad_to_gwave(np.ascontiguousarray(cb_np[g_sub], dtype=np.bool_), g_wave),
                    _pad_to_gwave(np.ascontiguousarray(ct_np[g_sub], dtype=np.bool_), g_wave),
                    _pad_to_gwave(tu_sub, g_wave),
                    _pad_to_gwave(np.asarray(sl_m_arr[s_off:e_off], dtype=np.bool_), g_wave),
                    _pad_to_gwave(np.asarray(u_leaf_arr[s_off:e_off], dtype=np.float32), g_wave),
                    lat_sub,
                    ct_sub,
                    q1_sub,
                    di_sub,
                    top2_sub,
                    sash_sub,
                    tact_sub,
                ),
                self._owner.sharding,
            )
            s2_host = jax.device_get(
                stage2_post_jit(
                    esc_pad_d,
                    lg_s2_d,
                    eq_s2_d,
                    lc_s2_d,
                    desc_s2_d,
                    q_s2_d,
                    wn_s2_d,
                    es_s2_d,
                    vf_s2_d,
                    cb_s2_d,
                    ct_s2_d,
                    tu_s2_d,
                    sl_s2_d,
                    u_s2_d,
                    lat_s2_d,
                    ct_raw_s2_d,
                    q1_raw_s2_d,
                    di_s2_d,
                    top2_s2_d,
                    sash_s2_d,
                    tact_s2_d,
                    beta_mag=float(self._owner.cfg.beta_mag),
                    c_q=float(self._owner.cfg.c_q),
                    sigma_epi=float(sigma_epi_val),
                    welch_z0=float(self._owner.cfg.welch_z0),
                    obscuro_k=obscuro_k,
                    obscuro_min_p=obscuro_min_p,
                    stage2_rollout_blend=float(self._owner.cfg.stage2_rollout_blend),
                    mfmc_gamma_max=float(mfmc_gamma_max_val),
                    allow_self_eq=bool(self._owner.cfg.allow_self_eq),
                    enable_safety_guard=bool(self._owner.cfg.enable_safety_guard),
                    use_split_half_guard=bool(self._owner.cfg.use_split_half_guard),
                    di_guard_delta=float(self._owner.cfg.di_guard_delta),
                    di_guard_z_min=float(self._owner.cfg.di_guard_z_min),
                    skip_stage1_privq=bool(skip_stage1_val),
                    return_extra=want_extra,
                    **sparta_kw,
                    **guard_kw,
                )
            )
            b_s2 = np.asarray(s2_host[0][:m_n], dtype=np.int32)
            best_hard[h_sub] = b_s2
            ov_sub = (
                (lc_np[g_sub] >= 2) & (b_s2 != safe_prior[g_sub])
                if obscuro_k > 0
                else np.asarray(s2_host[1][:m_n], dtype=np.bool_)
            )
            ov_hard[h_sub] = ov_sub
            jen_sub = np.asarray(s2_host[2][:m_n], dtype=np.float32)
            pur_sub = np.asarray(s2_host[3][:m_n], dtype=np.float32)
            jen_hard[h_sub] = jen_sub
            pur_hard[h_sub] = pur_sub
            if z_hard is not None:
                z_hard[h_sub] = np.asarray(s2_host[4][:m_n], dtype=np.float32)
            q_comp_sub = np.asarray(s2_host[5][:m_n], dtype=np.float32)
            if q_s2_hard is not None:
                q_s2_hard[h_sub] = q_comp_sub
            if self._owner.opd_shard_writer is not None:
                self._owner.opd_shard_writer.append(
                    tok_pub_128=tok_pub_128[g_sub],
                    events_u32=events_u32[g_sub],
                    event_lens=event_lens[g_sub],
                    desc_bk=desc_np[g_sub],
                    legal_counts=lc_np[g_sub],
                    sigma_star=np.asarray(s2_host[6][:m_n], dtype=np.float32),
                    q_completed=q_comp_sub,
                    old_logits=lg_np[g_sub],
                    override_mask=np.asarray(s2_host[1][:m_n], dtype=np.bool_),
                    dq_gain=np.asarray(s2_host[7][:m_n], dtype=np.float32),
                    gamma_purif=pur_sub,
                    delta_jensen=jen_sub,
                    tok_ext_u16=(tok_ext_u16[g_sub] if tok_ext_u16 is not None else None),
                    cand_feat_u16=(cand_feat_u16[g_sub] if cand_feat_u16 is not None else None),
                )
                self._owner.telemetry.opd_roots_dumped = self._owner.opd_shard_writer.total_written
                self._owner.telemetry.opd_shards_written = (
                    self._owner.opd_shard_writer.shards_written
                )
