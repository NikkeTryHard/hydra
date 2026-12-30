"""Configuration-on-bank evaluation helper."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.blind_fork.calibration import shortlist_proposal_capacity_stages
from hydra3_v8.blind_fork.collect import _make_engine
from hydra3_v8.blind_fork.common import (
    _SEARCH_CHUNK,
    _SEMI_ORACLE_MODES,
    compare_shortlist_danger_sources,
    decode_world_physics_masks,
    proposal_coverage_metrics,
)
from hydra3_v8.blind_fork.sampling import (
    _sample_worlds_semi_oracle_chunk,
    _validate_cfg_override_keys,
)
from hydra3_v8.blind_fork.seb import _apply_seb_shortlist_weights
from hydra3_v8.blind_fork.settlement import _extract_shortlist_tile_mask_np
from hydra3_v8.joint_dfa_proposal import resolve_resampler


def _eval_config_on_bank(
    label: str,
    cfg_dict: Mapping[str, Any],
    base_cfg: sv8.V8SearchConfig,
    bank: Mapping[str, np.ndarray],
    sb_all: list[bytes],
    actor_out: Mapping[str, np.ndarray],
    mod: Any,
    mext: Any,
    sp: Any,
    u4: np.ndarray,
    *,
    semi_oracle_mode: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    _validate_cfg_override_keys(cfg_dict)
    if semi_oracle_mode is not None and semi_oracle_mode not in _SEMI_ORACLE_MODES:
        raise ValueError(
            f"Unsupported semi_oracle_mode={semi_oracle_mode!r}; expected {_SEMI_ORACLE_MODES}"
        )
    seb_lam, seb_ef = (
        float(cfg_dict.get("seb_lam", 0.0)),
        float(cfg_dict.get("seb_ess_floor", 0.25)),
    )
    cfg = replace(
        base_cfg,
        **{k: cfg_dict[k] for k in sv8.V8SearchConfig.__dataclass_fields__ if k in cfg_dict},
    )
    rt.validate_v8_config(cfg, sv8._VALID_OPP_TYPES, allow_zero_k=True)
    tok, db, lc, aids = bank["tok_pub"], bank["desc_bk"], bank["legal_counts"], bank["cand_actions"]
    opp_rii_all = (
        bank["opp_riichi"].astype(bool)
        if "opp_riichi" in bank
        else decode_world_physics_masks(bank["phys_true"])[3]
    )
    eff_lg, chosen, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
        actor_out["action_logits"],
        db,
        lc,
        tok,
        agari_certified=cfg.agari_certified,
        collapse_red5_dominated=cfg.collapse_red5_dominated,
    )
    if int(cfg.k_worlds) <= 0:
        return aids[np.arange(aids.shape[0]), chosen].astype(np.int32), {
            "label": label,
            "is_zero_ply": True,
            "k_worlds": 0,
            "effective_k_worlds": 0,
            "effective_tau": None,
            "use_residual_cv": bool(cfg.use_residual_cv),
            "n_hard": 0,
            "hard_roots": 0,
            "coverage": {},
            "danger": {},
            "capacity_stages": {},
        }
    zr_all = (
        rt.extract_zero_risk_np(tok)
        if (cfg.inject_safe_shortlist or cfg.stratify_defensive)
        else None
    )
    want_b2d_gate = bool(getattr(cfg, "hard_gate_threat_only", False)) and (
        float(getattr(cfg, "hard_gate_b2_danger_thr", 0.0)) > 0.0
    )
    b2d_all = (
        actor_out.get("b2_danger_probs")
        if ((cfg.inject_safe_shortlist or want_b2d_gate) and not cfg.oracle_belief)
        else None
    )
    h_sl, h_cands, h_lps, _ = rt.select_hard_turn_shortlists_np(
        eff_lg,
        db,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=cfg.margin_thr,
        shortlist_m=cfg.shortlist_m,
        min_prior=cfg.min_prior,
        threat_margin_thr=cfg.threat_margin_thr,
        inject_safe_shortlist=cfg.inject_safe_shortlist,
        stratify_defensive=cfg.stratify_defensive,
        zero_risk_3x34=zr_all,
        b2_danger_3x34=b2d_all,
        hard_gate_threat_only=bool(getattr(cfg, "hard_gate_threat_only", False)),
        hard_gate_b2_danger_thr=float(getattr(cfg, "hard_gate_b2_danger_thr", 0.0)),
        hard_gate_exclude_calm_hero_rc=bool(getattr(cfg, "hard_gate_exclude_calm_hero_rc", False)),
    )
    if float(cfg.prior_kl_floor) < 0.0:
        if cfg.oorasu_4th_kl_guard and h_sl:
            skip_floor_m = rt.detect_oorasu_4th_must_push_np(tok[np.asarray(h_sl, dtype=np.int32)])
            h_lps = [
                rt.apply_prior_kl_floor_np(lp, cfg.prior_kl_floor, skip_floor=bool(skip_floor_m[g]))
                for g, lp in enumerate(h_lps)
            ]
        else:
            h_lps = [rt.apply_prior_kl_floor_np(lp, cfg.prior_kl_floor) for lp in h_lps]
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta)
    engine = _make_engine(cfg, mext, sp, mod, u4, b2_bias)
    pp_l, pt_l, rii_l, wtv_l, w_l, db_l, b2d_l, cs_all = [], [], [], [], [], [], [], []
    so_stats_l: list[dict[str, float]] = []
    k_tot, empty_i32 = int(cfg.k_worlds), np.zeros((0,), np.int32)
    try:
        for ch_i, off in enumerate(range(0, len(h_sl), _SEARCH_CHUNK)):
            sl = np.asarray(h_sl[off : off + _SEARCH_CHUNK], np.int32)
            cands_c, lps_c, g_n = (
                h_cands[off : off + _SEARCH_CHUNK],
                h_lps[off : off + _SEARCH_CHUNK],
                int(sl.size),
            )
            sb_c = [sb_all[int(i)] for i in sl.tolist()]
            b1_c = actor_out["b1_probs"][sl] if "b1_probs" in actor_out else None
            b2_c = actor_out["b2_wait_probs"][sl] if "b2_wait_probs" in actor_out else None
            b2d_c = actor_out["b2_danger_probs"][sl] if "b2_danger_probs" in actor_out else None
            enc_c = None
            if mod.infonce_jit is not None and "encoded" in actor_out:
                enc_c = np.ascontiguousarray(actor_out["encoded"][sl])
            seed_c = (int(cfg.seed) ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
            sb_sn = bank["snaps_bytes"][sl] if cfg.safebayes_eta > 0.0 else None
            sb_mk = bank["snap_mask"][sl] if cfg.safebayes_eta > 0.0 else None
            ctm = rt.extract_top2_cand_tile_mask_np(db[sl], cands_c)
            sl_faces = rt.extract_shortlist_tile_faces_np(
                db[sl], cands_c, max_m=max(4, int(cfg.shortlist_m))
            )
            sl_has_non_discard = rt.extract_shortlist_has_non_discard_np(db[sl], cands_c)
            resamp_mode_cfg = resolve_resampler(cfg.resampler, cfg.cube_compress)
            want_s2_ctx = (
                resamp_mode_cfg == "rank_cube"
                and bool(cfg.seq_halving)
                and (not cfg.adaptive_k)
                and seb_lam <= 0.0
                and semi_oracle_mode is None
                and (not cfg.oracle_belief)
            )
            want_cv = bool(cfg.use_residual_cv) and (not cfg.oracle_belief)
            s2_ctx: dict[str, Any] | None = {} if want_s2_ctx else None
            cv_ctx: dict[str, Any] | None = {} if want_cv else None
            if semi_oracle_mode is not None and not cfg.oracle_belief:
                sl_mask = _extract_shortlist_tile_mask_np(db[sl], cands_c)
                so_kw: dict[str, Any] = {
                    "shortlist_tile_faces": sl_faces,
                    "payoff": u4,
                    "b2d_c": b2d_c,
                }
                if bool(np.any(sl_has_non_discard)):
                    so_kw["shortlist_has_non_discard"] = sl_has_non_discard
                if want_cv:
                    so_kw["residual_cv_ctx"] = cv_ctx
                worlds, wv, weights, c_st = _sample_worlds_semi_oracle_chunk(
                    cfg=cfg,
                    mext=mext,
                    sp=sp,
                    mod=mod,
                    b2_bias=b2_bias,
                    sb_c=sb_c,
                    tok_c=tok[sl],
                    b1_c=b1_c,
                    b2_c=b2_c,
                    enc_c=enc_c,
                    seed_c=seed_c,
                    ctm=ctm,
                    sl_mask=sl_mask,
                    sb_sn=sb_sn,
                    sb_mk=sb_mk,
                    w_true_c=bank["w_true"][sl],
                    phys_true_c=bank["phys_true"][sl],
                    wtv_c=bank["w_true_valid"][sl] if "w_true_valid" in bank else None,
                    mode=semi_oracle_mode,
                    **so_kw,
                )
                so_stats_l.append(c_st)
            else:
                shw_kw: dict[str, Any] = {"shortlist_tile_faces": sl_faces, "b2_danger_h": b2d_c}
                if bool(np.any(sl_has_non_discard)):
                    shw_kw["shortlist_has_non_discard"] = sl_has_non_discard
                if want_s2_ctx:
                    shw_kw["rank_cube_stage2_ctx"] = s2_ctx
                if want_cv:
                    shw_kw["residual_cv_ctx"] = cv_ctx
                worlds, wv, weights = engine._sample_hard_worlds(
                    sb_c,
                    tok[sl],
                    b1_c,
                    b2_c,
                    enc_c,
                    seed_c,
                    ctm,
                    sb_sn,
                    sb_mk,
                    **shw_kw,
                )
            cv_aligned = (
                rt.align_residual_cv_to_candidates_np(cv_ctx, db[sl], cands_c) if want_cv else None
            )
            cv_mean_c = None if cv_aligned is None else cv_aligned[0]
            cv_sel_c = None if cv_aligned is None else cv_aligned[1]
            if seb_lam > 0.0:
                phys_p = np.asarray(
                    mext.compute_world_physics_batch(sp, sb_c, worlds, wv, True), np.uint32
                )
                if b2d_c is None:
                    raise ValueError(
                        "SEB shortlist weighting (seb_lam > 0.0) requires calibrated "
                        "b2_danger_probs; refusing to substitute b2_wait_probs."
                    )
                weights = _apply_seb_shortlist_weights(
                    phys_p, weights, b2d_c, db[sl], cands_c, seb_lam, seb_ef
                )
                pp_l.append(phys_p)
                w_l.append(weights)
            pt_l.append(bank["phys_true"][sl])
            rii_l.append(opp_rii_all[sl])
            wtv_l.append(
                bank["w_true_valid"][sl] if "w_true_valid" in bank else np.ones(g_n, dtype=np.uint8)
            )
            db_l.append(db[sl])
            cs_all.extend(cands_c)
            if b2d_c is not None:
                b2d_l.append(b2d_c)

            surv = [np.arange(int(c.size), dtype=np.int32) for c in cands_c]
            eval_s, k_used = [s.copy() for s in surv], [0] * g_n
            q_acc = [np.full((int(c.size), k_tot), np.nan, np.float64) for c in cands_c]
            w_seed = (seed_c ^ 0x517CC1B727220A95) & ((1 << 64) - 1)
            max_m = max(int(c.size) for c in cands_c)
            if cfg.adaptive_k:
                stages = rt.plan_adaptive_k_stages(cfg.adaptive_k_min, k_tot)
            else:
                sh = sv8.plan_seq_halving_stages(max_m, k_tot, seq_halving=cfg.seq_halving)
                stages = tuple((ws, we) for ws, we, _ in sh)
            for r_i, (ws, we) in enumerate(stages):
                act_g = [g for g in range(g_n) if (not cfg.adaptive_k) or surv[g].size >= 2]
                if not act_g:
                    break
                aset = set(act_g)
                s_cp = [surv[g] if g in aset else empty_i32 for g in range(g_n)]
                s_ca = [
                    aids[int(sl[g]), cands_c[g][surv[g]]] if g in aset else empty_i32
                    for g in range(g_n)
                ]
                for g in act_g:
                    eval_s[g], k_used[g] = surv[g].copy(), we
                engine._run_stage_rollouts(
                    sb_c, worlds[:, ws:we], wv[:, ws:we], s_cp, s_ca, ws, we, w_seed, q_acc
                )
                if we == k_tot:
                    break
                for g in act_g if cfg.adaptive_k else range(g_n):
                    wc = weights[g, :we]
                    if cfg.adaptive_k and float(np.sum(wc)) > 0.0:
                        if cv_mean_c is not None and cv_sel_c is not None:
                            kl = rt.asympcs_prune_survivors(
                                lps_c[g][surv[g]],
                                q_acc[g][surv[g], :we],
                                wc,
                                cfg.tau,
                                cfg.adaptive_alpha,
                                m_init=int(cands_c[g].size),
                                ctrl_bank_mean=cv_mean_c[g][surv[g]],
                                ctrl_worlds=cv_sel_c[g][surv[g], :we],
                            )
                        else:
                            kl = rt.asympcs_prune_survivors(
                                lps_c[g][surv[g]],
                                q_acc[g][surv[g], :we],
                                wc,
                                cfg.tau,
                                cfg.adaptive_alpha,
                                m_init=int(cands_c[g].size),
                            )
                        surv[g] = surv[g][kl]
                    elif not cfg.adaptive_k:
                        r0_3, m0 = (len(stages) == 3 and r_i == 0), int(cands_c[g].size)
                        keep = math.ceil(m0 / 2) if r0_3 else 2
                        if ((r0_3 and m0 >= 5) or ((not r0_3) and m0 >= 4)) and surv[g].size > keep:
                            wc_u = wc if float(np.sum(wc)) > 0.0 else np.ones(we, np.float64)
                            if cv_mean_c is not None and cv_sel_c is not None:
                                ds = sv8.select_v8_search_action(
                                    lps_c[g][surv[g]],
                                    q_acc[g][surv[g], :we],
                                    wc_u,
                                    cfg.tau,
                                    ctrl_bank_mean=cv_mean_c[g][surv[g]],
                                    ctrl_worlds=cv_sel_c[g][surv[g], :we],
                                )
                            else:
                                ds = sv8.select_v8_search_action(
                                    lps_c[g][surv[g]], q_acc[g][surv[g], :we], wc_u, cfg.tau
                                )
                            surv[g] = np.sort(surv[g][np.argsort(-ds.scores, kind="stable")[:keep]])
                if (
                    s2_ctx
                    and (not cfg.adaptive_k)
                    and (r_i + 1) < len(stages)
                    and stages[r_i + 1] == (we, k_tot)
                    and int(s2_ctx.get("k0", -1)) == we
                    and int(s2_ctx.get("k1", -1)) == (k_tot - we)
                ):
                    g_pair = [g for g in range(g_n) if int(surv[g].size) == 2]
                    if g_pair:
                        rc_kw: dict[str, Any] = {
                            "global_roots": g_pair,
                            "local_roots": g_pair,
                            "surv": surv,
                            "h_cands": cands_c,
                            "desc_hard": db[sl],
                        }
                        if cv_sel_c is not None:
                            rc_kw["cv_sel_list"] = cv_sel_c
                        rt.recompress_rank_cube_stage2_survivors_np(
                            s2_ctx, worlds, wv, weights, **rc_kw
                        )
            if seb_lam <= 0.0:
                phys_p = np.asarray(
                    mext.compute_world_physics_batch(sp, sb_c, worlds, wv, True), np.uint32
                )
                pp_l.append(phys_p)
                w_l.append(weights)
            for g in range(g_n):
                ku, wg = k_used[g], weights[g, : k_used[g]]
                if ku > 0 and float(np.sum(wg)) > 0.0:
                    sf = eval_s[g] if cfg.adaptive_k else surv[g]
                    if cv_mean_c is not None and cv_sel_c is not None:
                        dec = sv8.select_v8_search_action(
                            lps_c[g][sf],
                            q_acc[g][sf, :ku],
                            wg,
                            cfg.tau,
                            ctrl_bank_mean=cv_mean_c[g][sf],
                            ctrl_worlds=cv_sel_c[g][sf, :ku],
                        )
                    else:
                        dec = sv8.select_v8_search_action(
                            lps_c[g][sf], q_acc[g][sf, :ku], wg, cfg.tau
                        )
                    chosen[int(sl[g])] = int(cands_c[g][int(sf[dec.best_m])])
    finally:
        engine.close()

    wtv_all = np.concatenate(wtv_l) if wtv_l else None
    pp_all = np.concatenate(pp_l) if pp_l else None
    pt_all = np.concatenate(pt_l) if pt_l else None
    w_all = np.concatenate(w_l) if w_l else None
    db_all = np.concatenate(db_l) if db_l else None
    cov = (
        proposal_coverage_metrics(
            pp_all,
            pt_all,
            np.concatenate(rii_l),
            valid_true=wtv_all,
        )
        if pp_all is not None and pt_all is not None
        else {}
    )
    danger = (
        compare_shortlist_danger_sources(
            pp_all,
            w_all,
            pt_all,
            db_all,
            cs_all,
            np.concatenate(b2d_l) if b2d_l else None,
            valid_true=wtv_all,
        )
        if pp_all is not None and pt_all is not None and w_all is not None and db_all is not None
        else {}
    )
    cap_stages = (
        shortlist_proposal_capacity_stages(
            None,
            pp_all,
            pt_all,
            db_all,
            cs_all,
            weights_post=w_all,
            valid_true=wtv_all,
        )
        if pp_all is not None and pt_all is not None and w_all is not None and db_all is not None
        else {}
    )
    act_ids = aids[np.arange(aids.shape[0]), chosen].astype(np.int32)
    diag: dict[str, Any] = {
        "label": label,
        "is_zero_ply": False,
        "k_worlds": int(cfg.k_worlds),
        "effective_k_worlds": int(cfg.k_worlds),
        "effective_tau": float(cfg.tau),
        "use_residual_cv": bool(cfg.use_residual_cv),
        "n_hard": len(h_sl),
        "hard_roots": len(h_sl),
        "coverage": cov,
        "danger": danger,
        "capacity_stages": cap_stages,
    }
    tel_obj = getattr(engine, "telemetry", None)
    if tel_obj is not None:
        td_j = tel_obj.to_dict()
        if int(getattr(tel_obj, "joint_dfa_roots", 0)) > 0:
            diag["joint_dfa"] = {k: v for k, v in td_j.items() if k.startswith("joint_dfa_")}
        if int(getattr(tel_obj, "mis_roots", 0)) > 0:
            diag["defensive_mis"] = {k: v for k, v in td_j.items() if k.startswith("mis_")}
        if int(getattr(tel_obj, "cube_ess_roots", 0)) > 0:
            diag["cube_ess"] = {k: v for k, v in td_j.items() if k.startswith("cube_ess_")}
    if so_stats_l:
        tot_r = sum(d["n_roots"] for d in so_stats_l)
        den_r = max(tot_r, 1.0)
        diag["semi_oracle_mode"] = semi_oracle_mode
        diag["semi_oracle_stats"] = {
            "n_roots": tot_r,
            "mean_match_frac": sum(d["mean_match_frac"] * d["n_roots"] for d in so_stats_l) / den_r,
            "matched_root_rate": sum(d["matched_root_rate"] * d["n_roots"] for d in so_stats_l)
            / den_r,
            "fallback_true_rate": sum(d["fallback_true_rate"] * d["n_roots"] for d in so_stats_l)
            / den_r,
            "mean_matched_worlds": sum(d["mean_matched_worlds"] * d["n_roots"] for d in so_stats_l)
            / den_r,
        }
    return act_ids, diag
