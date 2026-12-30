"""Action selection mixin for the Design-C search coordinator."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydra3_v8.eval_search.compat import resolve_patchable
from hydra3_v8.eval_search.constants import _EQ_BUCKETS
from hydra3_v8.eval_search.jits import _get_search_jits
from hydra3_v8.eval_search.planning import (
    _device_put_tuple,
    _empty_debug_meta,
    _pad_to_gwave,
    _pick_s2_bucket,
    _prefetch_d2h,
    _resolve_defensive_count,
)
from hydra3_v8.eval_search.select_esc import _run_esc_stage2
from hydra3_v8.eval_search.select_lw0 import _run_lw0_sampling
from hydra3_v8.eval_search.select_lw3 import _run_lw3_solver
from hydra3_v8.eval_search.select_skip_s1 import _run_skip_s1_sampling
from hydra3_v8.eval_search.select_stage1 import _run_stage1_passes
from hydra3_v8.eval_search.stage0 import (
    _compute_safe_early_s2_skip_mask_np,
)
from hydra3_v8.eval_search.stage2_post_runner import _Stage2PostRunner


class _CoordinatorSelectMixin:
    def select_actions(
        self,
        tok_pub_128: np.ndarray,
        events_u32: np.ndarray,
        event_lens: np.ndarray,
        desc_bk: np.ndarray,
        legal_counts: np.ndarray,
        game_indices: np.ndarray | None = None,
        *,
        tok_ext_u16: np.ndarray | None = None,
        cand_feat_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select Hero action indices `[B]` int32 across Stage 0 -> Stage 1 -> Stage 2."""
        import jax

        (
            bsz,
            g_idx,
            has_v73_in,
            enc_all,
            enc_on_dev,
            b2w_logits_all,
            b2w_l_on_dev,
            lg_np,
            b1_np,
            b2w_l_np,
            b2w_p_np,
            b2d_np,
            lc_np,
            desc_np,
            cb_np,
            ct_np,
            rii_np,
            oo_np,
            valid_np,
            lw_exact_np,
            lw_est_np,
            lw_exact_max,
            tact_high_np,
            hard_np,
            raw_prior,
            safe_prior,
            has_ct,
            chosen,
        ) = self._prepare_select_batch(
            tok_pub_128,
            events_u32,
            event_lens,
            desc_bk,
            legal_counts,
            game_indices,
            tok_ext_u16,
            cand_feat_u16,
        )

        if self.cfg.search_mode == "0ply":
            if not self.cfg.apply_cert_bottom_0ply:
                self.telemetry.record_stage0(
                    lc_ge2_count=int(np.sum(lc_np >= 2)), hard_count=0, cert_count=0
                )
                if self.record_debug_meta:
                    self.last_batch_debug = _empty_debug_meta(
                        bsz,
                        lg_np,
                        raw_prior,
                        raw_prior,
                        np.zeros((bsz,), dtype=np.bool_),
                        np.zeros((bsz,), dtype=np.bool_),
                    )
                return raw_prior
            cert_fired = (np.any(cb_np, axis=-1) | has_ct) & (chosen != raw_prior)
            self.telemetry.record_stage0(
                lc_ge2_count=int(np.sum(lc_np >= 2)),
                hard_count=0,
                cert_count=int(np.sum(cert_fired)),
            )
            if self.record_debug_meta:
                self.last_batch_debug = _empty_debug_meta(
                    bsz,
                    lg_np,
                    raw_prior,
                    chosen,
                    np.zeros((bsz,), dtype=np.bool_),
                    np.zeros((bsz,), dtype=np.bool_),
                )
            return chosen

        skip_s1 = bool(self.cfg.skip_stage1_privq) and (self.cfg.search_mode == "design_c_2stage")
        if ((not skip_s1) and self.stage1_privq_fn is None) or self.search_pool is None:
            raise RuntimeError(
                f"search_mode={self.cfg.search_mode!r} requires stage1_privq_fn and search_pool"
            )

        hard_ids = np.flatnonzero(hard_np)
        nonhard_cert = (~hard_np) & (np.any(cb_np, axis=-1) | has_ct) & (chosen != raw_prior)
        self.telemetry.record_stage0(
            lc_ge2_count=int(np.sum(lc_np >= 2)),
            hard_count=int(hard_ids.size),
            cert_count=int(np.sum(nonhard_cert)),
        )
        if hard_ids.size == 0:
            if self.record_debug_meta:
                self.last_batch_debug = _empty_debug_meta(
                    bsz,
                    lg_np,
                    raw_prior,
                    chosen,
                    hard_np,
                    np.zeros((bsz,), dtype=np.bool_),
                )
            return chosen

        stage2_used_np = np.zeros((bsz,), dtype=np.bool_) if self.record_debug_meta else None
        gather_enc_jit, gather_enc_b2w_jit, stage1_post_jit, stage2_post_jit = resolve_patchable(
            "_get_search_jits", _get_search_jits
        )()

        n_hard = int(hard_ids.size)
        k1_w = self.cfg.resolved_k1_worlds()
        k2_w = int(self.cfg.k_worlds)
        oracle_s1_k1 = bool(self.cfg.oracle_belief) and (not skip_s1)
        k1_s1 = 1 if oracle_s1_k1 else k1_w
        g_wave = (
            min(int(self.cfg.wave_size), 128)
            if oracle_s1_k1
            else max(1, int(self.cfg.wave_size) // k1_w)
        )
        sparta_ev_mode = self.cfg.guard_mode == "sparta_ev"
        sparta_kw: dict[str, Any] = {
            "sparta_ev_mode": sparta_ev_mode,
            "sparta_dq_min": float(self.cfg.sparta_dq_min),
            "sparta_dq_min_tactical": float(self.cfg.sparta_dq_min_tactical),
            "sparta_z_min": float(self.cfg.sparta_z_min),
            "sparta_risky_di_dq_min": float(self.cfg.sparta_risky_di_dq_min),
            "sparta_risky_di_z_min": float(self.cfg.sparta_risky_di_z_min),
        }
        use_rb_ply0 = bool(self.cfg.rao_blackwell_ply0_dealin) and (k1_w > k2_w)
        def_count = (
            0
            if self.cfg.oracle_belief
            else _resolve_defensive_count(k1_s1, float(self.cfg.opd_defensive_anchor_frac))
        )
        obscuro_k = int(self.cfg.obscuro_topk)
        obscuro_min_p = float(self.cfg.obscuro_min_prob)
        oo_tau = self.cfg.resolved_oorasu_tau()
        dedup_gate = self.cfg.resolved_dedup_margin_gate()
        b2_bias = float(self.cfg.resolved_b2_logit_bias())
        do_stage2_esc = (
            self.cfg.search_mode == "design_c_2stage" and int(self.cfg.rollout_depth) > 0
        )
        need_dealin = do_stage2_esc and (
            use_rb_ply0
            or float(self.cfg.opd_defensive_anchor_frac) > 0.0
            or self.cfg.enable_sashikomi_shortlist
            or (
                bool(self.cfg.enable_safety_guard)
                and (float(self.cfg.di_guard_z_min) > 0.0 or sparta_ev_mode)
            )
        )
        skip_s2_mask = (
            _compute_safe_early_s2_skip_mask_np(
                lg_np, lc_np, desc_np, tok_pub_128, valid_np, rii_np, oo_np, lw_est_np
            )
            if (do_stage2_esc and bool(self.cfg.skip_safe_early_s2) and (not skip_s1))
            else None
        )
        lw3_fn = (
            getattr(self.search_pool, "eval_live_wall_le3", None)
            if (self.cfg.enable_live_wall_le3_solver and lw_exact_max >= 0)
            else None
        )
        compute_dealin_fn = getattr(self.search_pool, "compute_dealin_batch", None)
        guard_kw: dict[str, float] = {
            "guard_z_min": float(self.cfg.guard_z_min),
            "guard_min_pi": float(self.cfg.guard_min_pi),
            "guard_kan_min_pi": float(self.cfg.guard_kan_min_pi),
            "guard_kan_z_min": float(self.cfg.guard_kan_z_min),
            "guard_blueprint_veto_pi": float(self.cfg.guard_blueprint_veto_pi),
            "guard_blueprint_veto_z": float(self.cfg.guard_blueprint_veto_z),
        }

        # Pass 1a: Run equilibrium magnet ONCE across ALL hard_ids (skipped when beta_mag == 0.0),
        # overlapping chunk i+1 H2D + enqueue behind chunk i TPU execution when n_hard > max_eq_b.
        eq_lg_hard_np: np.ndarray | None = None
        if float(self.cfg.beta_mag) > 0.0 and self.eq_forward_fn is not None:
            eq_lg_hard_np = np.zeros((n_hard, 32), dtype=np.float32)
            max_eq_b = _EQ_BUCKETS[-1]
            eq_inflight: tuple[int, int, Any] | None = None
            for off in range(0, n_hard, max_eq_b):
                c_ids = hard_ids[off : off + max_eq_b]
                c_sz = int(c_ids.size)
                b_eq = _pick_s2_bucket(c_sz, _EQ_BUCKETS)
                eq_raw_in: tuple[np.ndarray, ...] = (
                    _pad_to_gwave(np.ascontiguousarray(tok_pub_128[c_ids]), b_eq),
                    _pad_to_gwave(np.ascontiguousarray(events_u32[c_ids], dtype=np.uint32), b_eq),
                    _pad_to_gwave(np.ascontiguousarray(event_lens[c_ids], dtype=np.int32), b_eq),
                    _pad_to_gwave(np.ascontiguousarray(desc_np[c_ids], dtype=np.int8), b_eq),
                    _pad_to_gwave(np.ascontiguousarray(lc_np[c_ids], dtype=np.int32), b_eq),
                )
                if has_v73_in:
                    assert tok_ext_u16 is not None and cand_feat_u16 is not None
                    eq_raw_in = eq_raw_in + (
                        _pad_to_gwave(np.ascontiguousarray(tok_ext_u16[c_ids]), b_eq),
                        _pad_to_gwave(np.ascontiguousarray(cand_feat_u16[c_ids]), b_eq),
                    )
                eq_dev_in = _device_put_tuple(eq_raw_in, self.sharding)
                eq_raw = self.eq_forward_fn(*eq_dev_in)
                eq_val = eq_raw["action_logits"] if isinstance(eq_raw, dict) else eq_raw
                if isinstance(eq_val, jax.Array):
                    _prefetch_d2h(eq_val)
                if eq_inflight is not None:
                    p_off, p_sz, p_val = eq_inflight
                    eq_h = np.asarray(
                        jax.device_get(p_val) if isinstance(p_val, jax.Array) else p_val,
                        dtype=np.float32,
                    )
                    eq_lg_hard_np[p_off : p_off + p_sz] = eq_h[:p_sz]
                eq_inflight = (off, c_sz, eq_val)
            if eq_inflight is not None:
                p_off, p_sz, p_val = eq_inflight
                eq_h = np.asarray(
                    jax.device_get(p_val) if isinstance(p_val, jax.Array) else p_val,
                    dtype=np.float32,
                )
                eq_lg_hard_np[p_off : p_off + p_sz] = eq_h[:p_sz]
        elif float(self.cfg.beta_mag) > 0.0 and (
            self.cfg.allow_self_eq or str(self.cfg.eq_ckpt or "").strip().lower() == "self"
        ):
            eq_lg_hard_np = np.ascontiguousarray(lg_np[hard_ids], dtype=np.float32)

        # Pass 1b: Stage-1 across ALL hard_ids in g_wave chunks (compute_dealin=False skips 95%+
        # of DealIn/V_GRP CPU work!), with async CPU||TPU prefetch of wave i+1 while TPU runs i.
        best_hard = np.array(chosen[hard_ids], dtype=np.int32, copy=True)
        ov_hard = np.zeros((n_hard,), dtype=np.bool_)
        jen_hard = np.zeros((n_hard,), dtype=np.float32)
        pur_hard = np.zeros((n_hard,), dtype=np.float32)
        ess_hard = np.zeros((n_hard,), dtype=np.float32)
        q_bar_0_hard = np.zeros((n_hard, 32), dtype=np.float32)
        cert_cand_hard = (np.any(cb_np[hard_ids], axis=-1) | has_ct[hard_ids]).copy()
        riichi_inv_tot = 0

        z_hard = np.zeros((n_hard,), dtype=np.float32) if self.record_debug_meta else None
        q_s2_hard = np.zeros((n_hard, 32), dtype=np.float32) if self.record_debug_meta else None
        lat_frac_hard = np.zeros((n_hard,), dtype=np.float32) if self.record_debug_meta else None
        di_bk_hard = np.zeros((n_hard, 32), dtype=np.float32) if self.record_debug_meta else None
        is_lw_hard = np.zeros((n_hard,), dtype=np.bool_) if self.record_debug_meta else None
        sash_slot_hard = np.full((n_hard,), -1, dtype=np.int32) if self.record_debug_meta else None

        lw_h_list: list[int] = []
        esc_h_list: list[int] = []
        p2_records: dict[int, tuple[np.ndarray, np.ndarray, float, float, float]] = {}
        fallback_di: dict[int, tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]] = {}

        # Bypass Stage-1 PrivQ on lw == 0 analytical roots (and all roots under --skip-stage1-privq).
        lw0_bypass_np = (
            lw_exact_np & (lw_est_np == 0)
            if (lw3_fn is not None and lw_exact_max >= 0 and self.cfg.enable_live_wall_le3_solver)
            else np.zeros((bsz,), dtype=np.bool_)
        )
        if skip_s1:
            s1_h_ids = np.zeros((0,), dtype=np.int32)
            lw0_h_ids = np.zeros((0,), dtype=np.int32)
        else:
            s1_h_ids = np.flatnonzero(~lw0_bypass_np[hard_ids]).astype(np.int32)
            lw0_h_ids = np.flatnonzero(lw0_bypass_np[hard_ids]).astype(np.int32)
        n_s1 = int(s1_h_ids.size)
        n_lw0 = int(lw0_h_ids.size)
        n_skip_s1_worlds = 0

        starts = list(range(0, n_s1, g_wave))
        n_waves = len(starts)
        use_s1_tail32 = (g_wave > 32) and ((32 * k1_s1) % 128 == 0)
        use_s1_tail16 = (g_wave > 16) and (g_wave <= 32) and ((16 * k1_s1) % 128 == 0)
        can_async_prefetch = (
            (n_waves > 1)
            and (not enc_on_dev)
            and (getattr(self.search_pool, "bnet_sample_fn", None) is None)
            and (getattr(self.search_pool, "infonce_score_fn", None) is None)
        )
        need_p2_state = do_stage2_esc or (lw3_fn is not None)
        search_pool = self.search_pool
        assert search_pool is not None

        has_bnet_sp_all = getattr(search_pool, "bnet_sample_fn", None) is not None
        has_infonce_sp_all = getattr(search_pool, "infonce_score_fn", None) is not None
        use_unique_pps_sp = bool(
            getattr(search_pool, "infonce_unique_pps", self.cfg.infonce_unique_pps)
        )
        if skip_s1:
            riichi_inv_tot, n_skip_s1_worlds = _run_skip_s1_sampling(
                self,
                b1_np=b1_np,
                b2_bias=b2_bias,
                b2d_np=b2d_np,
                b2w_l_np=b2w_l_np,
                b2w_l_on_dev=b2w_l_on_dev,
                b2w_logits_all=b2w_logits_all,
                b2w_p_np=b2w_p_np,
                compute_dealin_fn=compute_dealin_fn,
                do_stage2_esc=do_stage2_esc,
                enc_all=enc_all,
                enc_on_dev=enc_on_dev,
                esc_h_list=esc_h_list,
                ess_hard=ess_hard,
                fallback_di=fallback_di,
                g_idx=g_idx,
                g_wave=g_wave,
                gather_enc_b2w_jit=gather_enc_b2w_jit,
                gather_enc_jit=gather_enc_jit,
                hard_ids=hard_ids,
                has_bnet_sp_all=has_bnet_sp_all,
                has_infonce_sp_all=has_infonce_sp_all,
                k1_w=k1_w,
                k2_w=k2_w,
                lw3_fn=lw3_fn,
                lw_exact_np=lw_exact_np,
                lw_h_list=lw_h_list,
                n_hard=n_hard,
                oo_np=oo_np,
                oo_tau=oo_tau,
                p2_records=p2_records,
                search_pool=search_pool,
                skip_s1=skip_s1,
                tok_pub_128=tok_pub_128,
                use_rb_ply0=use_rb_ply0,
                use_unique_pps_sp=use_unique_pps_sp,
            )
        else:
            riichi_inv_tot = _run_stage1_passes(
                self,
                b1_np=b1_np,
                b2_bias=b2_bias,
                b2d_np=b2d_np,
                b2w_l_np=b2w_l_np,
                b2w_l_on_dev=b2w_l_on_dev,
                b2w_logits_all=b2w_logits_all,
                b2w_p_np=b2w_p_np,
                best_hard=best_hard,
                can_async_prefetch=can_async_prefetch,
                cand_feat_u16=cand_feat_u16,
                cb_np=cb_np,
                compute_dealin_fn=compute_dealin_fn,
                ct_np=ct_np,
                dedup_gate=dedup_gate,
                def_count=def_count,
                desc_np=desc_np,
                do_stage2_esc=do_stage2_esc,
                enc_all=enc_all,
                enc_on_dev=enc_on_dev,
                eq_lg_hard_np=eq_lg_hard_np,
                esc_h_list=esc_h_list,
                ess_hard=ess_hard,
                event_lens=event_lens,
                events_u32=events_u32,
                fallback_di=fallback_di,
                g_idx=g_idx,
                g_wave=g_wave,
                gather_enc_b2w_jit=gather_enc_b2w_jit,
                gather_enc_jit=gather_enc_jit,
                guard_kw=guard_kw,
                hard_ids=hard_ids,
                has_bnet_sp_all=has_bnet_sp_all,
                has_infonce_sp_all=has_infonce_sp_all,
                has_v73_in=has_v73_in,
                jen_hard=jen_hard,
                k1_s1=k1_s1,
                k2_w=k2_w,
                lc_np=lc_np,
                lg_np=lg_np,
                lw3_fn=lw3_fn,
                lw_exact_np=lw_exact_np,
                lw_h_list=lw_h_list,
                n_waves=n_waves,
                need_p2_state=need_p2_state,
                obscuro_k=obscuro_k,
                obscuro_min_p=obscuro_min_p,
                oo_np=oo_np,
                oo_tau=oo_tau,
                oracle_s1_k1=oracle_s1_k1,
                ov_hard=ov_hard,
                p2_records=p2_records,
                pur_hard=pur_hard,
                q_bar_0_hard=q_bar_0_hard,
                rii_np=rii_np,
                s1_h_ids=s1_h_ids,
                safe_prior=safe_prior,
                search_pool=search_pool,
                skip_s2_mask=skip_s2_mask,
                sparta_kw=sparta_kw,
                stage1_post_jit=stage1_post_jit,
                starts=starts,
                tact_high_np=tact_high_np,
                tok_ext_u16=tok_ext_u16,
                tok_pub_128=tok_pub_128,
                use_rb_ply0=use_rb_ply0,
                use_s1_tail16=use_s1_tail16,
                use_s1_tail32=use_s1_tail32,
                use_unique_pps_sp=use_unique_pps_sp,
                z_hard=z_hard,
            )

        riichi_inv_tot, n_lw0_worlds = _run_lw0_sampling(
            self,
            b1_np=b1_np,
            b2_bias=b2_bias,
            b2d_np=b2d_np,
            b2w_l_np=b2w_l_np,
            b2w_l_on_dev=b2w_l_on_dev,
            b2w_logits_all=b2w_logits_all,
            b2w_p_np=b2w_p_np,
            def_count=def_count,
            enc_all=enc_all,
            enc_on_dev=enc_on_dev,
            ess_hard=ess_hard,
            g_idx=g_idx,
            g_wave=g_wave,
            gather_enc_b2w_jit=gather_enc_b2w_jit,
            gather_enc_jit=gather_enc_jit,
            hard_ids=hard_ids,
            has_bnet_sp_all=has_bnet_sp_all,
            has_infonce_sp_all=has_infonce_sp_all,
            k1_w=k1_w,
            k2_w=k2_w,
            lw0_h_ids=lw0_h_ids,
            lw_h_list=lw_h_list,
            n_lw0=n_lw0,
            oo_np=oo_np,
            oo_tau=oo_tau,
            oracle_s1_k1=oracle_s1_k1,
            p2_records=p2_records,
            riichi_inv_tot=riichi_inv_tot,
            search_pool=search_pool,
            tok_pub_128=tok_pub_128,
            use_unique_pps_sp=use_unique_pps_sp,
        )

        post_runner = _Stage2PostRunner(
            self,
            best_hard=best_hard,
            cand_feat_u16=cand_feat_u16,
            cb_np=cb_np,
            ct_np=ct_np,
            desc_np=desc_np,
            eq_lg_hard_np=eq_lg_hard_np,
            event_lens=event_lens,
            events_u32=events_u32,
            g_wave=g_wave,
            guard_kw=guard_kw,
            hard_ids=hard_ids,
            jen_hard=jen_hard,
            lc_np=lc_np,
            lg_np=lg_np,
            obscuro_k=obscuro_k,
            obscuro_min_p=obscuro_min_p,
            ov_hard=ov_hard,
            p2_records=p2_records,
            pur_hard=pur_hard,
            q_s2_hard=q_s2_hard,
            safe_prior=safe_prior,
            sparta_kw=sparta_kw,
            stage2_post_jit=stage2_post_jit,
            tok_ext_u16=tok_ext_u16,
            tok_pub_128=tok_pub_128,
            z_hard=z_hard,
        )

        n_lw_solved, lw_solved_set = _run_lw3_solver(
            _run_stage2_post_chunked=post_runner,
            cb_np=cb_np,
            compute_dealin_fn=compute_dealin_fn,
            desc_np=desc_np,
            di_bk_hard=di_bk_hard,
            fallback_di=fallback_di,
            g_idx=g_idx,
            hard_ids=hard_ids,
            is_lw_hard=is_lw_hard,
            k2_w=k2_w,
            lat_frac_hard=lat_frac_hard,
            lc_np=lc_np,
            lw3_fn=lw3_fn,
            lw_h_list=lw_h_list,
            stage2_used_np=stage2_used_np,
            tact_high_np=tact_high_np,
            tok_pub_128=tok_pub_128,
            valid_np=valid_np,
        )

        n_esc_tot, n_sash_batch = _run_esc_stage2(
            self,
            _run_stage2_post_chunked=post_runner,
            cb_np=cb_np,
            cert_cand_hard=cert_cand_hard,
            compute_dealin_fn=compute_dealin_fn,
            desc_np=desc_np,
            di_bk_hard=di_bk_hard,
            do_stage2_esc=do_stage2_esc,
            esc_h_list=esc_h_list,
            fallback_di=fallback_di,
            g_idx=g_idx,
            hard_ids=hard_ids,
            k1_w=k1_w,
            k2_w=k2_w,
            lat_frac_hard=lat_frac_hard,
            lc_np=lc_np,
            lg_np=lg_np,
            lw_est_np=lw_est_np,
            lw_solved_set=lw_solved_set,
            need_dealin=need_dealin,
            oo_np=oo_np,
            p2_records=p2_records,
            q_bar_0_hard=q_bar_0_hard,
            sash_slot_hard=sash_slot_hard,
            skip_s1=skip_s1,
            stage2_used_np=stage2_used_np,
            tact_high_np=tact_high_np,
            tok_pub_128=tok_pub_128,
            use_rb_ply0=use_rb_ply0,
        )
        chosen[hard_ids] = best_hard
        cert_fired_hard = cert_cand_hard & (best_hard != raw_prior[hard_ids])
        self.telemetry.record_search_batch(
            n_searched=n_hard,
            n_tier1_resolved=n_hard - n_esc_tot - n_lw_solved,
            n_stage2=n_esc_tot,
            n_lw3=n_lw_solved,
            n_sashikomi=n_sash_batch,
            n_overrides=int(np.sum(ov_hard)),
            n_riichi_invalid=riichi_inv_tot,
            n_worlds_total=n_s1 * k1_s1 + n_lw0_worlds + n_skip_s1_worlds,
            ess_ratio_sum=float(np.sum(ess_hard.astype(np.float64))),
            jensen_gap_sum=float(np.sum(jen_hard.astype(np.float64))),
            purif_gamma_sum=float(np.sum(pur_hard.astype(np.float64))),
            n_cert_applied=int(np.sum(cert_fired_hard)),
        )
        if self.record_debug_meta:
            assert (
                stage2_used_np is not None
                and z_hard is not None
                and q_s2_hard is not None
                and lat_frac_hard is not None
                and di_bk_hard is not None
                and is_lw_hard is not None
                and sash_slot_hard is not None
            )
            dbg = _empty_debug_meta(bsz, lg_np, raw_prior, chosen, hard_np, stage2_used_np)
            h_rows = np.arange(n_hard, dtype=np.int32)
            base_h = np.clip(raw_prior[hard_ids], 0, 31)
            cand_h = np.clip(best_hard, 0, 31)
            dbg["q_s1_base"][hard_ids] = q_bar_0_hard[h_rows, base_h]
            dbg["q_s1_cand"][hard_ids] = q_bar_0_hard[h_rows, cand_h]
            dbg["q_s2_base"][hard_ids] = q_s2_hard[h_rows, base_h]
            dbg["q_s2_cand"][hard_ids] = q_s2_hard[h_rows, cand_h]
            dbg["z_crn"][hard_ids] = z_hard
            dbg["gamma"][hard_ids] = pur_hard
            dbg["latched_frac"][hard_ids] = lat_frac_hard
            dbg["di_base"][hard_ids] = di_bk_hard[h_rows, base_h]
            dbg["di_cand"][hard_ids] = di_bk_hard[h_rows, cand_h]
            dbg["is_lw"][hard_ids] = is_lw_hard
            dbg["is_sashikomi"][hard_ids] = (sash_slot_hard >= 0) & (best_hard == sash_slot_hard)
            self.last_batch_debug = dbg
        return chosen
