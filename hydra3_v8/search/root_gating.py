"""Root hard-turn gating, finalization, and host encoding slicing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    INFONCE_G_BUCKETS,
    align_residual_cv_to_candidates_np,
    apply_prior_kl_floor_np,
    apply_root_agari_and_twin_gate_np,
    detect_oorasu_4th_must_push_np,
    detect_s4w_roots_np,
    extract_shortlist_has_non_discard_np,
    extract_shortlist_tile_faces_np,
    extract_top2_cand_tile_mask_np,
    fetch_hero_riichi_snaps,
    pick_bucket,
    select_hard_turn_shortlists_np,
)
from hydra3_v8.joint_dfa_proposal import resolve_resampler
from hydra3_v8.search.common import (
    V8SearchConfig,
    _extract_hero_seats_from_tok_np,
    _make_root_copy_id,
)
from hydra3_v8.search.halving import _cfg_anti_gridlock_active
from hydra3_v8.search.selection import _cpp_root_gate_enabled


class _RootGatingMixin:
    def _gate_cohort_hard_roots(
        self,
        cohort_idx: int,
        n_hero: int,
        tok_h: np.ndarray,
        desc_h: np.ndarray,
        lc: np.ndarray,
        logits: np.ndarray,
        b1_all: np.ndarray | None,
        b2_wait_all: np.ndarray | None,
        b2_danger_all: np.ndarray | None,
        enc_all: Any | None,
        *,
        enc_row_offset: int = 0,
        event_lens_h: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        job_id_c = self._job_id_for_vc(cohort_idx)
        cfg_c = self._cfg_for_vc(cohort_idx)
        seed_job_c = self._seed_for_vc(cohort_idx)
        tel_c = self._telemetry_for_job(job_id_c)
        anti_gl = _cfg_anti_gridlock_active(cfg_c)

        margin_thr_f = float(cfg_c.margin_thr)
        threat_margin_thr_f = float(cfg_c.threat_margin_thr)
        b2_danger_thr_f = float(getattr(cfg_c, "hard_gate_b2_danger_thr", 0.0))
        min_prior_f = float(cfg_c.min_prior)
        prior_kl_floor_f = float(cfg_c.prior_kl_floor)
        shortlist_m_i = int(cfg_c.shortlist_m)

        use_cpp_gate = (
            _cpp_root_gate_enabled(self.mext)
            and n_hero > 0
            and 1 <= shortlist_m_i <= 32
            and tok_h.ndim == 3
            and tok_h.shape == (n_hero, 39, 128)
            and tok_h.dtype == np.uint16
            and desc_h.ndim == 3
            and desc_h.shape == (n_hero, 32, 16)
            and desc_h.dtype == np.int8
            and logits.ndim == 2
            and logits.shape == (n_hero, 32)
            and lc.ndim == 1
            and lc.shape == (n_hero,)
            and (
                b2_danger_all is None
                or (b2_danger_all.ndim == 3 and b2_danger_all.shape == (n_hero, 3, 34))
            )
            and math.isfinite(margin_thr_f)
            and math.isfinite(threat_margin_thr_f)
            and math.isfinite(b2_danger_thr_f)
            and b2_danger_thr_f >= 0.0
            and math.isfinite(min_prior_f)
            and min_prior_f >= 0.0
            and math.isfinite(prior_kl_floor_f)
            and prior_kl_floor_f <= 0.0
        )

        is_s4w_hard: np.ndarray | None = None
        if use_cpp_gate:
            rg = self.mext.gate_and_build_shortlists_batch(
                np.ascontiguousarray(logits, dtype=np.float32),
                np.ascontiguousarray(desc_h, dtype=np.int8),
                np.ascontiguousarray(lc, dtype=np.int32),
                np.ascontiguousarray(tok_h, dtype=np.uint16),
                b2_danger=(
                    None
                    if b2_danger_all is None
                    else np.ascontiguousarray(b2_danger_all, dtype=np.float32)
                ),
                margin_thr=margin_thr_f,
                threat_margin_thr=threat_margin_thr_f,
                hard_gate_b2_danger_thr=b2_danger_thr_f,
                min_prior=min_prior_f,
                prior_kl_floor=prior_kl_floor_f,
                shortlist_m=shortlist_m_i,
                agari_certified=bool(cfg_c.agari_certified),
                collapse_red5_dominated=bool(cfg_c.collapse_red5_dominated),
                hard_gate_threat_only=bool(getattr(cfg_c, "hard_gate_threat_only", False)),
                hard_gate_exclude_calm_hero_rc=bool(
                    getattr(cfg_c, "hard_gate_exclude_calm_hero_rc", False)
                ),
                inject_safe_shortlist=bool(cfg_c.inject_safe_shortlist),
                stratify_defensive=bool(cfg_c.stratify_defensive),
                oorasu_4th_kl_guard=bool(cfg_c.oorasu_4th_kl_guard),
                num_threads=max(0, int(getattr(self.cfg, "num_threads", 0))),
            )
            chosen = np.asarray(rg["chosen"], dtype=np.int32)
            n_forced = int(rg["n_forced"])
            tel_c.forced_turns += n_forced
            tel_c.decision_turns += n_hero - n_forced
            n_hard = int(rg["n_hard"])
            if n_hard == 0:
                return chosen, None
            tel_c.hard_turns += n_hard
            tel_c.safe_shortlist_injections += int(rg["n_injected"])
            h_slots = np.asarray(rg["hard_slots"], dtype=np.int32)
            h_slots_l = [int(x) for x in h_slots]
            cands_mat = np.asarray(rg["cands"], dtype=np.int32)
            cand_cnt = np.asarray(rg["cand_cnt"], dtype=np.int32)
            lps_mat = np.asarray(rg["log_pis"], dtype=np.float64)
            h_cands = [cands_mat[i, : int(cand_cnt[i])] for i in range(n_hard)]
            h_lps = [lps_mat[i, : int(cand_cnt[i])] for i in range(n_hard)]
            cand_mask = np.asarray(rg["cand_tile_mask"], dtype=np.float32)
            sl_faces_raw = np.asarray(rg["sl_faces"], dtype=np.int32)
            valid_fcols = np.flatnonzero(np.any(sl_faces_raw >= 0, axis=0))
            m_faces_out = int(valid_fcols[-1]) + 1 if valid_fcols.size > 0 else 0
            sl_faces = np.ascontiguousarray(sl_faces_raw[:, :m_faces_out], dtype=np.int32)
            sl_has_non_discard = np.asarray(rg["sl_has_non_discard"], dtype=np.bool_)
            is_s4w_hard = np.asarray(rg["is_s4w_hard"], dtype=np.bool_)
            hero_seats = np.asarray(rg["hero_seats"], dtype=np.int32) if anti_gl else None
            desc_hard = desc_h[h_slots]
            tok_hard = tok_h[h_slots]
        else:
            eff_logits, chosen, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(
                logits,
                desc_h,
                lc,
                tok_h,
                agari_certified=cfg_c.agari_certified,
                collapse_red5_dominated=cfg_c.collapse_red5_dominated,
            )
            n_forced = int(np.sum(lc < 2))
            tel_c.forced_turns += n_forced
            tel_c.decision_turns += n_hero - n_forced

            h_slots_l, h_cands, h_lps, n_inj = select_hard_turn_shortlists_np(
                eff_logits,
                desc_h,
                lc,
                tok_h,
                has_ct,
                eff_cnt,
                margin_thr=cfg_c.margin_thr,
                shortlist_m=cfg_c.shortlist_m,
                min_prior=cfg_c.min_prior,
                threat_margin_thr=cfg_c.threat_margin_thr,
                inject_safe_shortlist=cfg_c.inject_safe_shortlist,
                stratify_defensive=cfg_c.stratify_defensive,
                zero_risk_3x34=None,
                b2_danger_3x34=b2_danger_all,
                hard_gate_threat_only=bool(getattr(cfg_c, "hard_gate_threat_only", False)),
                hard_gate_b2_danger_thr=b2_danger_thr_f,
                hard_gate_exclude_calm_hero_rc=bool(
                    getattr(cfg_c, "hard_gate_exclude_calm_hero_rc", False)
                ),
            )
            n_hard = len(h_slots_l)
            if n_hard == 0:
                return chosen, None
            tel_c.hard_turns += n_hard
            tel_c.safe_shortlist_injections += n_inj

            h_slots = np.asarray(h_slots_l, dtype=np.int32)
            if prior_kl_floor_f < 0.0:
                if cfg_c.oorasu_4th_kl_guard:
                    skip_floor_m = detect_oorasu_4th_must_push_np(tok_h[h_slots])
                    h_lps = [
                        apply_prior_kl_floor_np(
                            lp, cfg_c.prior_kl_floor, skip_floor=bool(skip_floor_m[g])
                        )
                        for g, lp in enumerate(h_lps)
                    ]
                else:
                    h_lps = [apply_prior_kl_floor_np(lp, cfg_c.prior_kl_floor) for lp in h_lps]
            desc_hard = desc_h[h_slots]
            tok_hard = tok_h[h_slots]
            cand_mask = extract_top2_cand_tile_mask_np(desc_hard, h_cands)
            sl_faces = extract_shortlist_tile_faces_np(
                desc_hard, h_cands, max_m=max(4, shortlist_m_i)
            )
            sl_has_non_discard = extract_shortlist_has_non_discard_np(desc_hard, h_cands)
            hero_seats = _extract_hero_seats_from_tok_np(tok_hard) if anti_gl else None

        sb_raw, aids_32 = self.eval_pool.get_hero_state_bytes_and_actions(cohort_idx, h_slots)
        sb_list, aids = [bytes(b) for b in sb_raw], np.asarray(aids_32, dtype=np.int32)
        b1_h = b1_all[h_slots] if b1_all is not None else None
        b2_h = b2_wait_all[h_slots] if b2_wait_all is not None else None
        b2_danger_h = b2_danger_all[h_slots] if b2_danger_all is not None else None
        enc_idx = (
            (h_slots + np.int32(enc_row_offset))
            if (enc_all is not None and int(enc_row_offset) != 0)
            else (h_slots if enc_all is not None else None)
        )

        seq_c, seed_c = self._next_cohort_seed(cohort_idx, base_seed=seed_job_c)
        snaps_bytes, snap_mask = fetch_hero_riichi_snaps(self.eval_pool, cohort_idx, h_slots, cfg_c)
        root_steps = (
            (
                np.asarray(event_lens_h[h_slots], dtype=np.int32)
                if event_lens_h is not None
                else np.zeros((n_hard,), dtype=np.int32)
            )
            if anti_gl
            else None
        )
        return chosen, {
            "cohort_idx": int(cohort_idx),
            "job_id": job_id_c,
            "job_cfg": cfg_c,
            "job_seed": seed_job_c,
            "h_slots_l": h_slots_l,
            "h_slots": h_slots,
            "h_cands": h_cands,
            "h_lps": h_lps,
            "sb_list": sb_list,
            "aids": aids,
            "tok_hard": tok_hard,
            "desc_hard": desc_hard,
            "b1_h": b1_h,
            "b2_h": b2_h,
            "b2_danger_h": b2_danger_h,
            "enc_all": enc_all,
            "enc_idx": enc_idx,
            "seq_c": seq_c,
            "seed_c": seed_c,
            "cand_mask": cand_mask,
            "sl_faces": sl_faces,
            "sl_has_non_discard": sl_has_non_discard,
            "is_s4w_hard": is_s4w_hard,
            "snaps_bytes": snaps_bytes,
            "snap_mask": snap_mask,
            "hero_seats": hero_seats,
            "root_steps": root_steps,
        }

    def _finalize_cohort_hard_roots(
        self,
        gated: dict[str, Any],
        *,
        precomputed_proposal: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]
        | None = None,
        precomputed_phys: np.ndarray | None = None,
        precomputed_sc_ic: np.ndarray | None = None,
    ) -> dict[str, Any]:
        cfg_c: V8SearchConfig = gated.get("job_cfg", self.cfg)
        job_id_c = int(gated.get("job_id", 0))
        seed_job_c = int(gated.get("job_seed", int(cfg_c.seed)))
        tel_c = self._telemetry_for_job(job_id_c)
        resamp_mode = resolve_resampler(
            getattr(cfg_c, "resampler", ""), bool(getattr(cfg_c, "cube_compress", False))
        )
        want_s2_ctx = (resamp_mode == "rank_cube") and (not cfg_c.oracle_belief)
        want_cv = bool(getattr(cfg_c, "use_residual_cv", False)) and (not cfg_c.oracle_belief)
        defer_rc_s1 = (
            want_s2_ctx
            and bool(cfg_c.seq_halving)
            and (not bool(cfg_c.adaptive_k))
            and int(cfg_c.k_worlds) >= 32
            and (int(cfg_c.k_worlds) % 2) == 0
        )
        s2_ctx: dict[str, Any] | None = {} if want_s2_ctx else None
        cv_ctx: dict[str, Any] | None = {} if want_cv else None
        shw_kw: dict[str, Any] = {
            "cand_tile_mask": gated["cand_mask"],
            "snaps_bytes": gated["snaps_bytes"],
            "snap_mask": gated["snap_mask"],
            "shortlist_tile_faces": gated["sl_faces"],
            "enc_indices": gated["enc_idx"],
            "b2_danger_h": gated.get("b2_danger_h"),
            "cfg_override": cfg_c,
            "telemetry_override": tel_c,
        }
        sl_hnd = gated.get("sl_has_non_discard")
        if sl_hnd is not None and bool(np.any(sl_hnd)):
            shw_kw["shortlist_has_non_discard"] = sl_hnd
        if want_s2_ctx:
            shw_kw["rank_cube_stage2_ctx"] = s2_ctx
        if want_cv:
            shw_kw["residual_cv_ctx"] = cv_ctx
        if defer_rc_s1:
            shw_kw["rank_cube_stage0_only"] = True
        if precomputed_proposal is not None:
            shw_kw["precomputed_proposal"] = precomputed_proposal
        if precomputed_phys is not None:
            shw_kw["precomputed_phys"] = precomputed_phys
        if precomputed_sc_ic is not None:
            shw_kw["precomputed_sc_ic"] = precomputed_sc_ic
        worlds, wv, weights = self._sample_hard_worlds(
            gated["sb_list"],
            gated["tok_hard"],
            gated["b1_h"],
            gated["b2_h"],
            gated["enc_all"],
            gated["seed_c"],
            **shw_kw,
        )
        desc_hard = gated["desc_hard"]
        h_cands = gated["h_cands"]
        cv_aligned = (
            align_residual_cv_to_candidates_np(cv_ctx, desc_hard, h_cands) if want_cv else None
        )
        cohort_idx = int(gated["cohort_idx"])
        local_c = self._local_c_for_vc(cohort_idx)
        seq_c = int(gated["seq_c"])
        copy_ids = np.asarray(
            [_make_root_copy_id(local_c, int(si), seq_c) for si in gated["h_slots_l"]],
            dtype=np.int32,
        )
        is_s4w_hard = (
            gated["is_s4w_hard"]
            if gated.get("is_s4w_hard") is not None
            else detect_s4w_roots_np(gated["tok_hard"])
        )
        return {
            "cohort_idx": cohort_idx,
            "job_id": job_id_c,
            "job_cfg": cfg_c,
            "job_seed": seed_job_c,
            "h_slots": gated["h_slots"],
            "h_cands": h_cands,
            "h_lps": gated["h_lps"],
            "sb_list": gated["sb_list"],
            "aids": gated["aids"],
            "worlds": worlds,
            "wv": wv,
            "weights": weights,
            "copy_ids": copy_ids,
            "is_s4w_hard": is_s4w_hard,
            "desc_hard": desc_hard,
            "rank_cube_stage2_ctx": s2_ctx if (s2_ctx is not None and len(s2_ctx) > 0) else None,
            "cv_bank_mean": None if cv_aligned is None else cv_aligned[0],
            "cv_sel": None if cv_aligned is None else cv_aligned[1],
            "hero_seats": gated.get("hero_seats"),
            "root_steps": gated.get("root_steps"),
        }

    def _prepare_cohort_hard_roots(
        self,
        cohort_idx: int,
        n_hero: int,
        tok_h: np.ndarray,
        desc_h: np.ndarray,
        lc: np.ndarray,
        logits: np.ndarray,
        b1_all: np.ndarray | None,
        b2_wait_all: np.ndarray | None,
        b2_danger_all: np.ndarray | None,
        enc_all: Any | None,
        *,
        enc_row_offset: int = 0,
        event_lens_h: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        chosen, gated = self._gate_cohort_hard_roots(
            cohort_idx,
            n_hero,
            tok_h,
            desc_h,
            lc,
            logits,
            b1_all,
            b2_wait_all,
            b2_danger_all,
            enc_all,
            enc_row_offset=enc_row_offset,
            event_lens_h=event_lens_h,
        )
        if gated is None:
            return chosen, None
        return chosen, self._finalize_cohort_hard_roots(gated)

    def _slice_hard_encodings_host(
        self, enc_full: Any | None, enc_idx: np.ndarray | None
    ) -> np.ndarray | None:
        """Extract only `[n_hard, 39, W]` hard-root encodings to host with 0 dynamic XLA compiles."""
        if enc_full is None or enc_idx is None:
            return None
        idx_i32 = np.asarray(enc_idx, dtype=np.int32).reshape(-1)
        n_h = int(idx_i32.size)
        if n_h == 0:
            return None
        if self.sharding is None or isinstance(enc_full, np.ndarray):
            return np.ascontiguousarray(np.asarray(enc_full)[idx_i32])
        import jax

        gather_jit = getattr(self.infonce_indexed_fn, "gather_jit", None)
        if gather_jit is not None:
            parts: list[np.ndarray] = []
            max_gb = INFONCE_G_BUCKETS[-1]
            for off in range(0, n_h, max_gb):
                end = min(n_h, off + max_gb)
                m_n = end - off
                b_ic = pick_bucket(m_n, INFONCE_G_BUCKETS)
                pad_idx = np.empty((b_ic,), dtype=np.int32)
                pad_idx[:m_n] = idx_i32[off:end]
                if m_n < b_ic:
                    pad_idx[m_n:] = idx_i32[off]
                sub_d = gather_jit(enc_full, jax.device_put(pad_idx, self.sharding))
                parts.append(np.asarray(jax.device_get(sub_d))[:m_n])
            return np.ascontiguousarray(np.concatenate(parts, axis=0))
        return np.ascontiguousarray(np.asarray(jax.device_get(enc_full))[idx_i32])
