"""The `diagnose-gap` gap-attribution subcommand."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.blind_fork.collect import (
    _load_bank,
    _run_root_actor_batched,
    _tpu_ext,
    _validate_bank_wire_compat,
)
from hydra3_v8.blind_fork.common import (
    _SEARCH_CHUNK,
    _resolve_cv_group_ids,
    decode_world_physics_masks,
    grade_paired_disagreements_symmetric,
    resolve_eval_rollout_portfolio,
    validate_blind_fork_seed,
)
from hydra3_v8.blind_fork.compare import (
    _run_hreal_eval_pairs,
    compute_compare_stratum_splits,
    extract_bank_ht_weights,
)
from hydra3_v8.blind_fork.diagnose_bank import _sample_diagnose_bank_chunk
from hydra3_v8.blind_fork.diagnose_helpers import _compute_weighted_dealin_batch
from hydra3_v8.blind_fork.eval_config import _eval_config_on_bank
from hydra3_v8.blind_fork.matched_bank import compute_matched_bank_calibration_decomp
from hydra3_v8.blind_fork.sampling import _validate_cfg_override_keys
from hydra3_v8.blind_fork.seb import _apply_seb_shortlist_weights, _load_config_override
from hydra3_v8.blind_fork.settlement_metrics import compute_stage0_settlement_and_reversal_metrics


def run_diagnose_gap(args: argparse.Namespace) -> dict[str, Any]:
    """Belief gap attribution: Stage-0 zero-rollout settlement/reversal + optional Stage-1 ladder."""
    seed = validate_blind_fork_seed(args.seed)
    k_eval = int(args.k_eval)
    if k_eval < 1:
        raise ValueError(f"--k-eval must be >= 1, got {k_eval}")
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    from hydra3_tpu.config import payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

    meta = json.loads(str(bank["meta_json"])) if "meta_json" in bank else {}
    sb_all = [row.tobytes() for row in bank["state_bytes"]]
    wv, vgrp_path = int(args.wire_version), rt.resolve_vgrp_ckpt_path(args.vgrp_ckpt)
    cfg_over = _load_config_override(args.config)
    _validate_cfg_override_keys(cfg_over)
    base_cfg = sv8.V8SearchConfig(
        args.cand_ckpt,
        "__offline__",
        args.tables_dir,
        args.rollout_ckpts,
        str(vgrp_path),
        wire_version=wv,
        seed=seed,
        max_rollout_ply=int(args.max_rollout_ply),
        proposal_mode=str(getattr(args, "proposal_mode", "")),
        resampler=str(getattr(args, "resampler", "")),
        lpl_calib_json=str(getattr(args, "lpl_calib_json", "")),
        joint_dfa_mode=str(getattr(args, "joint_dfa_mode", "scarcity_imh")),
        bernoulli_ep_tau=float(getattr(args, "bernoulli_ep_tau", 0.0)),
        bernoulli_ep_eta=float(getattr(args, "bernoulli_ep_eta", 0.70)),
        bernoulli_ep_include_tenpai=bool(getattr(args, "bernoulli_ep_include_tenpai", False)),
        num_threads=int(args.num_threads),
    )
    cfg = replace(
        base_cfg,
        **{k: cfg_over[k] for k in sv8.V8SearchConfig.__dataclass_fields__ if k in cfg_over},
    )
    rt.validate_v8_config(cfg, sv8._VALID_OPP_TYPES, allow_zero_k=False)
    pf_base = cfg.portfolio_paths()
    eval_pf = resolve_eval_rollout_portfolio(
        args.cand_ckpt, getattr(args, "eval_rollout_ckpts", "")
    )
    k_max = max(int(cfg.k_worlds), k_eval, 16)
    mod = rt.load_tpu_search_models(
        mext=mext,
        cand_ckpt=cfg.cand_ckpt,
        portfolio_paths=pf_base,
        wire_v=wv,
        k_worlds=k_max,
        shortlist_m=int(cfg.shortlist_m),
        oracle_belief=False,
        infonce_ckpt=cfg.infonce_ckpt,
    )
    _validate_bank_wire_compat(bank, mod, label="hero")
    run_tele = bool(args.run_telescopic)
    mod_eval = mod
    if run_tele:
        eval_norm = (
            str(Path(args.cand_ckpt).resolve()),
            tuple(str(Path(p).resolve()) for p in eval_pf),
        )
        base_norm = (
            str(Path(cfg.cand_ckpt).resolve()),
            tuple(str(Path(p).resolve()) for p in pf_base),
        )
        if eval_norm != base_norm:
            mod_eval = rt.load_tpu_search_models(
                mext=mext,
                cand_ckpt=str(args.cand_ckpt),
                portfolio_paths=eval_pf,
                wire_v=wv,
                k_worlds=k_max,
                shortlist_m=int(cfg.shortlist_m),
                oracle_belief=True,
                infonce_ckpt="",
            )
    sp = rt.create_belief_search_pool(
        mext,
        args.tables_dir,
        batch_size=max(mod.wave_cap, mod_eval.wave_cap),
        num_threads=int(args.num_threads),
        wire_version=wv,
        num_slots=6 if run_tele else 1,
    )
    sp.load_vgrp(str(vgrp_path))
    u_mode_diag: Any = getattr(cfg, "utility_mode", "arena") or "arena"
    u4 = np.asarray(payoff_vector(u_mode_diag), dtype=np.float32)

    actor_out = _run_root_actor_batched(
        mod, bank, None, want_encoded=(mod.infonce_jit is not None), want_b2_danger=True
    )
    tok, db, lc = bank["tok_pub"], bank["desc_bk"], bank["legal_counts"]
    n_roots = int(tok.shape[0])
    wtv_all = bank["w_true_valid"] if "w_true_valid" in bank else np.ones(n_roots, dtype=np.uint8)
    is_thr_all = (
        bank["is_threat"].astype(bool)
        if "is_threat" in bank
        else rt.detect_threat_turns_np(tok, db, lc)[0]
    )
    eff_lg, _, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
        actor_out["action_logits"],
        db,
        lc,
        tok,
        agari_certified=cfg.agari_certified,
        collapse_red5_dominated=cfg.collapse_red5_dominated,
    )
    zr_all = (
        rt.extract_zero_risk_np(tok)
        if (cfg.inject_safe_shortlist or cfg.stratify_defensive)
        else None
    )
    b2d_all = actor_out.get("b2_danger_probs")
    all_sl, all_cands, _, _ = rt.select_hard_turn_shortlists_np(
        eff_lg,
        db,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=0.0,
        shortlist_m=cfg.shortlist_m,
        min_prior=cfg.min_prior,
        threat_margin_thr=-1.0,
        inject_safe_shortlist=cfg.inject_safe_shortlist,
        stratify_defensive=cfg.stratify_defensive,
        zero_risk_3x34=zr_all,
        b2_danger_3x34=b2d_all if cfg.inject_safe_shortlist else None,
    )
    hard_sl_set = set(
        rt.select_hard_turn_shortlists_np(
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
            b2_danger_3x34=b2d_all if cfg.inject_safe_shortlist else None,
        )[0]
    )

    b2_bias = rt.resolve_b2_logit_bias(hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta)
    seb_lam = float(cfg_over.get("seb_lam", 0.0))
    seb_ef = float(cfg_over.get("seb_ess_floor", 0.25))
    sl_idx = np.asarray(all_sl, dtype=np.int32)
    sc_true_ic_all: np.ndarray | None = None
    if (
        sl_idx.size > 0
        and mod.infonce_jit is not None
        and mod.infonce_params is not None
        and "encoded" in actor_out
    ):
        pt_all_sl = (
            np.ascontiguousarray(bank["phys_true"][sl_idx, None], dtype=np.uint32)
            if mod.infonce_use_physics
            else None
        )
        sc_true_ic_all = rt.score_worlds_infonce_batched(
            mod.infonce_jit,
            mod.infonce_params,
            np.ascontiguousarray(actor_out["encoded"][sl_idx]),
            np.ascontiguousarray(bank["w_true"][sl_idx, None], dtype=np.uint8),
            pt_all_sl,
            use_physics=mod.infonce_use_physics,
            sharding=mod.sharding,
        )[:, 0]

    pt_p, spt_p, dut_p, dut_r5_p = [], [], [], []
    pw_p, spw_p, duw_p, duw_r5_p = [], [], [], []
    mb_pb_p, mb_wv_p, mb_sb_p, mb_st_p, mb_vt_p = [], [], [], [], []
    mb_bid_p, mb_pe_p, mb_pv_p, mb_ine_p, mb_inv_p = [], [], [], [], []
    for ch_i, off in enumerate(range(0, len(all_sl), _SEARCH_CHUNK)):
        sl = np.asarray(all_sl[off : off + _SEARCH_CHUNK], np.int32)
        cands_c = all_cands[off : off + _SEARCH_CHUNK]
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
        ch_res = _sample_diagnose_bank_chunk(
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
            sc_true_ic_c=None if sc_true_ic_all is None else sc_true_ic_all[off : off + sl.size],
            seed_c=seed_c,
            ctm=ctm,
            sl_faces=sl_faces,
            sb_sn=sb_sn,
            sb_mk=sb_mk,
            w_true_c=bank["w_true"][sl],
            phys_true_c=bank["phys_true"][sl],
            wtv_c=wtv_all[sl],
            u4=u4,
            b2d_c=b2d_c,
            shortlist_has_non_discard=sl_has_non_discard
            if bool(np.any(sl_has_non_discard))
            else None,
        )
        worlds = ch_res["worlds_post"]
        wv = ch_res["wv_post"]
        weights = ch_res["weights_post"]
        mb_pb_p.append(ch_res["phys_bank"])
        mb_wv_p.append(ch_res["wv_bank"])
        mb_sb_p.append(ch_res["scores_bank"])
        mb_st_p.append(ch_res["score_true"])
        mb_vt_p.append(ch_res["valid_true_score"])
        if ch_res["mis_meta"] is not None:
            mm_c = ch_res["mis_meta"]
            mb_bid_p.append(mm_c["branch_id_u8"])
            mb_pe_p.append(mm_c["p_e_f64"])
            mb_pv_p.append(mm_c["p_v_f64"])
            mb_ine_p.append(mm_c["in_e_true"])
            mb_inv_p.append(mm_c["in_v_true"])

        if seb_lam > 0.0:
            if b2d_c is None:
                raise ValueError(
                    "SEB shortlist weighting (seb_lam > 0.0) requires calibrated b2_danger_probs."
                )
            phys_c = np.asarray(
                mext.compute_world_physics_batch(sp, sb_c, worlds, wv, True), np.uint32
            )
            weights = _apply_seb_shortlist_weights(
                phys_c, weights, b2d_c, db[sl], cands_c, seb_lam, seb_ef
            )
        inj_t = mext.inject_worlds_priv_extra_and_dealin_batch(
            sp,
            sb_c,
            np.ascontiguousarray(bank["w_true"][sl, None], dtype=np.uint8),
            np.ascontiguousarray(wtv_all[sl, None], dtype=np.uint8),
            seed=seed_c,
            payoff=u4,
            compute_dealin=True,
            compute_ron_util=True,
            encode_priv_extra=False,
        )
        pw_c, spw_c, duw_c, duw_r5_c = _compute_weighted_dealin_batch(
            mext, sp, sb_c, worlds, wv, weights, seed_c, u4
        )
        pt_p.append(np.asarray(inj_t["deal_in_prob"], dtype=np.float32))
        spt_p.append(np.asarray(inj_t["expected_ron_pts"], dtype=np.float32))
        dut_p.append(np.asarray(inj_t["ron_util_delta"], dtype=np.float32))
        dut_r5_p.append(np.asarray(inj_t["ron_util_delta_red5"], dtype=np.float32))
        pw_p.append(pw_c)
        spw_p.append(spw_c)
        duw_p.append(duw_c)
        duw_r5_p.append(duw_r5_c)

    stage0_all: dict[str, Any] = {}
    stage0_hard: dict[str, Any] = {}
    matched_bank_all: dict[str, Any] = {}
    matched_bank_hard: dict[str, Any] = {}
    if sl_idx.size > 0:
        pt_cat, spt_cat = np.concatenate(pt_p), np.concatenate(spt_p)
        dut_cat, dut_r5_cat = np.concatenate(dut_p), np.concatenate(dut_r5_p)
        pw_cat, spw_cat = np.concatenate(pw_p), np.concatenate(spw_p)
        duw_cat, duw_r5_cat = np.concatenate(duw_p), np.concatenate(duw_r5_p)
        b2d_sl = None if b2d_all is None else b2d_all[sl_idx]
        stage0_all = compute_stage0_settlement_and_reversal_metrics(
            p_true_34=pt_cat,
            s_pts_true_34=spt_cat,
            du_true_34=dut_cat,
            p_worlds_34=pw_cat,
            s_pts_worlds_34=spw_cat,
            du_worlds_34=duw_cat,
            desc_bk=db[sl_idx],
            cand_slots=all_cands,
            is_threat=is_thr_all[sl_idx],
            du_true_red5_3=dut_r5_cat,
            du_worlds_red5_3=duw_r5_cat,
            b2_danger_probs=b2d_sl,
            valid_true=wtv_all[sl_idx],
        )
        mb_pb = np.concatenate(mb_pb_p)
        mb_wv = np.concatenate(mb_wv_p)
        mb_sb = np.concatenate(mb_sb_p)
        mb_st = np.concatenate(mb_st_p)
        mb_vt = np.concatenate(mb_vt_p)
        mb_has_mis = len(mb_bid_p) == len(mb_pb_p)
        mb_bid = np.concatenate(mb_bid_p) if mb_has_mis else None
        mb_pe = np.concatenate(mb_pe_p) if mb_has_mis else None
        mb_pv = np.concatenate(mb_pv_p) if mb_has_mis else None
        mb_ine = np.concatenate(mb_ine_p) if mb_has_mis else None
        mb_inv = np.concatenate(mb_inv_p) if mb_has_mis else None
        mb_cids, mb_cl_by = _resolve_cv_group_ids(bank, sl_idx)
        mb_seed = (seed ^ 0x243F6A8885A308D3) & ((1 << 64) - 1)
        matched_bank_all = compute_matched_bank_calibration_decomp(
            phys_bank_u32=mb_pb,
            phys_true_u32=bank["phys_true"][sl_idx],
            scores_bank=mb_sb,
            score_true=mb_st,
            world_valid=mb_wv,
            desc_bk=db[sl_idx],
            cand_slots=all_cands,
            valid_true=mb_vt,
            branch_id_u8=mb_bid,
            p_e_f64=mb_pe,
            p_v_f64=mb_pv,
            in_e_true=mb_ine,
            in_v_true=mb_inv,
            tok_pub=tok[sl_idx],
            cluster_ids=mb_cids,
            seed=mb_seed,
        )
        matched_bank_all["clustered_by"] = mb_cl_by
        hard_loc = np.asarray([i for i, gi in enumerate(all_sl) if gi in hard_sl_set], np.int32)
        if hard_loc.size > 0:
            stage0_hard = compute_stage0_settlement_and_reversal_metrics(
                p_true_34=pt_cat[hard_loc],
                s_pts_true_34=spt_cat[hard_loc],
                du_true_34=dut_cat[hard_loc],
                p_worlds_34=pw_cat[hard_loc],
                s_pts_worlds_34=spw_cat[hard_loc],
                du_worlds_34=duw_cat[hard_loc],
                desc_bk=db[sl_idx[hard_loc]],
                cand_slots=[all_cands[int(i)] for i in hard_loc.tolist()],
                is_threat=is_thr_all[sl_idx[hard_loc]],
                du_true_red5_3=dut_r5_cat[hard_loc],
                du_worlds_red5_3=duw_r5_cat[hard_loc],
                b2_danger_probs=None if b2d_sl is None else b2d_sl[hard_loc],
                valid_true=wtv_all[sl_idx[hard_loc]],
            )
            matched_bank_hard = compute_matched_bank_calibration_decomp(
                phys_bank_u32=mb_pb[hard_loc],
                phys_true_u32=bank["phys_true"][sl_idx[hard_loc]],
                scores_bank=mb_sb[hard_loc],
                score_true=mb_st[hard_loc],
                world_valid=mb_wv[hard_loc],
                desc_bk=db[sl_idx[hard_loc]],
                cand_slots=[all_cands[int(i)] for i in hard_loc.tolist()],
                valid_true=mb_vt[hard_loc],
                branch_id_u8=None if mb_bid is None else mb_bid[hard_loc],
                p_e_f64=None if mb_pe is None else mb_pe[hard_loc],
                p_v_f64=None if mb_pv is None else mb_pv[hard_loc],
                in_e_true=None if mb_ine is None else mb_ine[hard_loc],
                in_v_true=None if mb_inv is None else mb_inv[hard_loc],
                tok_pub=tok[sl_idx[hard_loc]],
                cluster_ids=None if mb_cids is None else mb_cids[hard_loc],
                seed=mb_seed,
            )
            matched_bank_hard["clustered_by"] = mb_cl_by

    t_s0 = time.monotonic() - t0
    if stage0_all:
        p_st, v_st, rv = stage0_all["pts"], stage0_all["vgrp"], stage0_all["reversals"]
        print(
            f"[diagnose-gap Stage-0] n_pairs={int(p_st['n_pairs'])} t={t_s0:.1f}s "
            f"pts_RMSE={p_st['rmse_total']:.1f} (ron_brier={p_st['binary_ron_brier']:.5f}, "
            f"cond_sev_true={p_st['cond_sev_true']:.0f}, worlds={p_st['cond_sev_worlds']:.0f}, "
            f"bias={p_st['cond_sev_bias']:+.0f}, cov_gap={p_st['wait_value_cov_gap']:+.1f}) "
            f"vgrp_RMSE={v_st['rmse_total']:.4f} (cond_sev_bias={v_st['cond_sev_bias']:+.4f})",
            flush=True,
        )
        r_pw = rv["true_vgrp_vs_p_worlds"]
        r_b2 = rv.get("true_vgrp_vs_b2_danger", {})
        r_wv = rv["worlds_vgrp_vs_p_worlds"]
        print(
            f"  [reversals threat>=2 n={rv['n_threat_roots_ge2']}] "
            f"true_vgrp_vs_p_worlds={100 * r_pw['reversal_rate']:.2f}% "
            f"(nontriv={100 * r_pw['reversal_rate_nontrivial']:.1f}%, n={int(r_pw['n_nontrivial'])}) "
            f"vs_b2={100 * r_b2.get('reversal_rate', 0.0):.2f}% "
            f"worlds_vgrp_vs_p_worlds={100 * r_wv['reversal_rate']:.2f}%",
            flush=True,
        )
    if matched_bank_all and matched_bank_all.get("moments"):
        mb_m = matched_bank_all["moments"]
        lr_m, hv_m = mb_m["legal_ron"], mb_m["high_value_ron"]
        print(
            f"  [matched-bank B vs B^+ mode={matched_bank_all['mode']} "
            f"roots={matched_bank_all['n_roots_valid']}/{matched_bank_all['n_roots_total']} "
            f"K={matched_bank_all['k_bank']}] "
            f"legal_ron(tot={lr_m['total_err']:+.5f} = proto={lr_m['protocol_err']:+.5f} + "
            f"calib={lr_m['calib_err']:+.5f} +/- {lr_m['calib_se']:.5f}) "
            f"hv_ron(tot={hv_m['total_err']:+.5f} = proto={hv_m['protocol_err']:+.5f} + "
            f"calib={hv_m['calib_err']:+.5f} +/- {hv_m['calib_se']:.5f})",
            flush=True,
        )

    stage1_out: dict[str, Any] | None = None
    if run_tele:
        rungs: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        rungs["M0_base"] = _eval_config_on_bank(
            "M0_base", cfg_over, base_cfg, bank, sb_all, actor_out, mod, mext, sp, u4
        )
        for rk, mode_s in (
            ("M1_tenpai_non_rii", "tenpai_non_rii"),
            ("M2_lr_shortlist", "lr_shortlist"),
            ("M3_lr_shortlist_value", "lr_shortlist_value"),
        ):
            rungs[rk] = _eval_config_on_bank(
                rk,
                cfg_over,
                base_cfg,
                bank,
                sb_all,
                actor_out,
                mod,
                mext,
                sp,
                u4,
                semi_oracle_mode=mode_s,
            )
        oracle_over = {**cfg_over, "oracle_belief": True}
        rungs["M4_oracle"] = _eval_config_on_bank(
            "M4_oracle", oracle_over, base_cfg, bank, sb_all, actor_out, mod, mext, sp, u4
        )

        m_thr = float(meta.get("margin_thr", args.margin_thr))
        cids, margins = bank["match_cluster_id"], bank["margin"]
        opp_rii = (
            bank["opp_riichi"].astype(bool)
            if "opp_riichi" in bank
            else decode_world_physics_masks(bank["phys_true"])[3]
        )
        ht_weights, ht_stratum_w = extract_bank_ht_weights(bank, meta, m_thr)
        steps_spec = (
            ("Delta_c_tenpai_non_rii", "M0_base", "M1_tenpai_non_rii"),
            ("Delta_a_lr_shortlist", "M1_tenpai_non_rii", "M2_lr_shortlist"),
            ("Delta_b_lr_shortlist_value", "M2_lr_shortlist", "M3_lr_shortlist_value"),
            ("Delta_d_residual_oracle", "M3_lr_shortlist_value", "M4_oracle"),
            ("Delta_total_base_to_oracle", "M0_base", "M4_oracle"),
        )
        ladder: dict[str, Any] = {}
        hreal_return_cache: dict[tuple[int, int], np.ndarray] = {}
        for step_nm, k_from, k_to in steps_spec:
            d_step, dm_step = grade_paired_disagreements_symmetric(
                rungs[k_from][0],
                rungs[k_to][0],
                wtv_all,
                lambda di, rca: _run_hreal_eval_pairs(
                    base_cfg,
                    mext,
                    sp,
                    mod_eval,
                    u4,
                    bank,
                    sb_all,
                    k_eval,
                    seed,
                    di,
                    rca,
                    return_cache=hreal_return_cache,
                ),
            )
            bm_sp = compute_compare_stratum_splits(
                d_step, cids, margins, opp_rii, is_thr_all, wtv_all, dm_step, m_thr
            )
            ht_sp = (
                compute_compare_stratum_splits(
                    d_step,
                    cids,
                    margins,
                    opp_rii,
                    is_thr_all,
                    wtv_all,
                    dm_step,
                    m_thr,
                    weights=ht_weights,
                )
                if ht_weights is not None
                else None
            )
            ladder[step_nm] = {
                "from": k_from,
                "to": k_to,
                "bank_mixture": bm_sp,
                "ht_deployment": ht_sp,
            }
            st_a = bm_sp["all"]
            print(
                f"[diagnose-gap Stage-1] {step_nm:26s} delta={st_a['paired_decision_utility_delta']:+.3f} "
                f"+/- {st_a['paired_decision_utility_se']:.3f} (z={st_a['z_score']:+.2f}, "
                f"dis={int(st_a['n_disagree'])}/{int(st_a['n_total'])})",
                flush=True,
            )
        step_keys = (
            "Delta_c_tenpai_non_rii",
            "Delta_a_lr_shortlist",
            "Delta_b_lr_shortlist_value",
            "Delta_d_residual_oracle",
        )
        tele_sum_bm = sum(
            ladder[sk]["bank_mixture"]["all"]["paired_decision_utility_delta"] for sk in step_keys
        )
        tele_tot_bm = ladder["Delta_total_base_to_oracle"]["bank_mixture"]["all"][
            "paired_decision_utility_delta"
        ]
        stage1_out = {
            "eval_rollout_portfolio": list(eval_pf),
            "k_eval": k_eval,
            "ht_stratum_weights": ht_stratum_w,
            "telescopic_sum_bank_mixture_all": tele_sum_bm,
            "telescopic_err_bank_mixture_all": abs(tele_sum_bm - tele_tot_bm),
            "hreal_cache_size": len(hreal_return_cache),
            "rungs": {k: v[1] for k, v in rungs.items()},
            "ladder": ladder,
        }

    summary = {
        "bank": str(args.bank),
        "config": cfg_over,
        "elapsed_s": time.monotonic() - t0,
        "stage0_elapsed_s": t_s0,
        "stage0_all": stage0_all,
        "stage0_hard_gate": stage0_hard,
        "matched_bank_decomp": matched_bank_all,
        "matched_bank_decomp_hard_gate": matched_bank_hard,
        "stage1_telescopic": stage1_out,
    }
    if args.json_out:
        atomic_write_json(args.json_out, summary)
    return summary
