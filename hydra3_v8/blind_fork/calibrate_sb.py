"""The `calibrate-sb` SafeBayes calibration subcommand."""

from __future__ import annotations

import argparse
import math
import time
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.blind_fork.calibration import (
    _softmax_valid_weights_np,
    extract_world_summary_physics_4d,
    fit_infonce_safebayes_calibration,
    shortlist_proposal_capacity_stages,
)
from hydra3_v8.blind_fork.collect import (
    _load_bank,
    _load_models_and_pool,
    _run_root_actor_batched,
    _tpu_ext,
    _validate_bank_wire_compat,
)
from hydra3_v8.blind_fork.common import (
    _HERO_BUCKETS,
    _resolve_cv_group_ids,
    validate_blind_fork_seed,
)
from hydra3_v8.blind_fork.dep_phys import fit_dep_phys_frozen_scale, fit_deployment_pool_residual
from hydra3_v8.blind_fork.diagnose_helpers import (
    _build_calibrate_base_offset_chunk,
    _sample_defensive_mis_with_truth,
    _sample_joint_dfa_with_truth,
)
from hydra3_v8.blind_fork.settlement import evaluate_runtime_ess_tempered_oof
from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    load_lpl_calibration_cached,
    resolve_proposal_mode,
    resolve_resampler,
    sample_joint_dfa_lpl_worlds,
)


def run_calibrate_sb(args: argparse.Namespace) -> dict[str, Any]:
    """60s held-out `(alpha, beta)` InfoNCE + SafeBayes calibration on Riichi-active bank roots."""
    seed, k_prop = validate_blind_fork_seed(args.seed), int(args.k_prop)
    if k_prop < 2:
        raise ValueError(f"--k-prop must be >= 2, got {k_prop}")
    prop_mode = resolve_proposal_mode(
        getattr(args, "proposal_mode", ""), bool(getattr(args, "constructive_tenpai", False))
    )
    resamp_mode = resolve_resampler(getattr(args, "resampler", ""), False)
    jdfa_mode = str(getattr(args, "joint_dfa_mode", "scarcity_imh")).strip().lower()
    if jdfa_mode not in VALID_JOINT_DFA_MODES:
        raise ValueError(
            f"Unsupported --joint-dfa-mode={jdfa_mode!r}; valid={VALID_JOINT_DFA_MODES}"
        )
    sb_eta_arg = getattr(args, "safebayes_eta", None)
    if sb_eta_arg is not None and (not math.isfinite(float(sb_eta_arg)) or float(sb_eta_arg) < 0.0):
        raise ValueError(f"--safebayes-eta must be finite and >= 0.0, got {sb_eta_arg!r}")
    if (
        prop_mode in ("joint_dfa_lpl", "defensive_mis")
        and sb_eta_arg is not None
        and float(sb_eta_arg) > 0.0
    ):
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    disable_sb = (prop_mode in ("joint_dfa_lpl", "defensive_mis")) or (
        sb_eta_arg is not None and float(sb_eta_arg) == 0.0
    )
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

    if disable_sb:
        rii_idx = np.flatnonzero(bank["w_true_valid"] > 0)
        if rii_idx.size == 0:
            raise ValueError("No valid roots (`w_true_valid > 0`) found in root bank.")
    else:
        rii_idx = np.flatnonzero((bank["snap_mask"] != 0) & (bank["w_true_valid"] > 0))
        if rii_idx.size == 0:
            raise ValueError("No Riichi-active valid roots (`snap_mask != 0`) found in root bank.")
    wv = int(args.wire_version)
    models, sp = _load_models_and_pool(
        mext,
        args.cand_ckpt,
        (args.cand_ckpt,),
        wv,
        64,
        4,
        False,
        args.infonce_ckpt,
        args.tables_dir,
        int(args.num_threads),
    )
    if models.infonce_jit is None or models.infonce_params is None:
        raise ValueError("--infonce-ckpt is required for calibrate-sb.")
    _validate_bank_wire_compat(bank, models, label="hero")
    b2_is_nwm = rt.is_nwm_b2_meta(models.hero_meta)
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)
    act = _run_root_actor_batched(models, bank, rii_idx, want_encoded=True)
    sb_fn = rt.make_sb_actor_wrapper(models)
    sb_rii = [bank["state_bytes"][int(i)].tobytes() for i in rii_idx.tolist()]
    snaps_rii = None if disable_sb else bank["snaps_bytes"][rii_idx]
    w_true_r, tok_r = bank["w_true"][rii_idx], bank["tok_pub"][rii_idx]
    s_parts, l_parts, d_parts, pf_parts, pf6_parts, vp_parts = [], [], [], [], [], []
    p_pre_parts, p_true_parts, db_parts, cs_parts, wv_parts, tk_parts = [], [], [], [], [], []
    base_offset_parts: list[np.ndarray] = []
    seq_lw_parts: list[np.ndarray] = []
    kept_bank_idx_parts: list[np.ndarray] = []
    offset_modes_seen: set[str] = set()
    n_true_invalid_dropped = 0
    ic_offset_mode = rt.resolve_infonce_score_offset_mode(models.infonce_meta)
    lpl_cal = (
        load_lpl_calibration_cached(str(getattr(args, "lpl_calib_json", "") or ""))
        if prop_mode in ("defensive_mis", "joint_dfa_lpl")
        else None
    )
    eff_lg_r, _, _, _ = rt.apply_root_agari_and_twin_gate_np(
        act["action_logits"], bank["desc_bk"][rii_idx], bank["legal_counts"][rii_idx], tok_r
    )
    for ch_i, off in enumerate(range(0, int(rii_idx.size), rt.INFONCE_G_BUCKETS[-1])):
        end = min(int(rii_idx.size), off + rt.INFONCE_G_BUCKETS[-1])
        sb_c, seed_c = sb_rii[off:end], (seed ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        b1_ch = np.ascontiguousarray(act["b1_probs"][off:end], np.float32)
        b2_ch = np.ascontiguousarray(act["b2_wait_probs"][off:end], np.float32)
        genb_c = rt.extract_genbutsu_np(tok_r[off:end])
        sl_faces_pre: np.ndarray | None = None
        seq_lw_ch: np.ndarray | None = None
        if prop_mode == "defensive_mis":
            db_pre = bank["desc_bk"][rii_idx[off:end]]
            lc_pre = bank["legal_counts"][rii_idx[off:end]]
            lg_pre = eff_lg_r[off:end]
            cs_pre = [
                sv8.build_shortlist(lg_pre[g_i], int(lc_pre[g_i]), 4, 0.01)[0]
                for g_i in range(end - off)
            ]
            sl_faces_pre = rt.extract_shortlist_tile_faces_np(db_pre, cs_pre, max_m=4)
            sw = _sample_defensive_mis_with_truth(
                mext,
                sp,
                sb_c,
                b1_ch,
                b2_ch,
                sl_faces_pre,
                k_sample=k_prop - 1,
                seed=seed_c,
                genbutsu_3x34=genb_c,
                b2_logit_bias=0.0 if b2_is_nwm else b2_bias,
                b2_is_nwm=b2_is_nwm,
                lpl=lpl_cal,
                w_true_c=w_true_r[off:end],
            )
            if "log_w_mis_f64" in sw:
                lw_mis_ch = np.asarray(sw["log_w_mis_f64"], dtype=np.float64)
                wv_ch_mis = np.asarray(sw["world_valid"], dtype=np.uint8)
                if ic_offset_mode == "ratio_only" and "log_w_base_f64" in sw:
                    lw_base_ch = np.asarray(sw["log_w_base_f64"], dtype=np.float64)
                    with np.errstate(invalid="ignore"):
                        seq_lw_ch = np.where(wv_ch_mis > 0, lw_mis_ch - lw_base_ch, 0.0)
                else:
                    seq_lw_ch = np.where(wv_ch_mis > 0, lw_mis_ch, 0.0)
        elif prop_mode == "joint_dfa_lpl":
            if jdfa_mode == "scarcity_seq" and ic_offset_mode != "ratio_only":
                sw = _sample_joint_dfa_with_truth(
                    mext,
                    sp,
                    sb_c,
                    b1_ch,
                    b2_ch,
                    k_sample=k_prop - 1,
                    seed=seed_c,
                    genbutsu_3x34=genb_c,
                    b2_logit_bias=0.0 if b2_is_nwm else b2_bias,
                    b2_is_nwm=b2_is_nwm,
                    lpl=lpl_cal,
                    mode=jdfa_mode,
                    w_true_c=w_true_r[off:end],
                )
            else:
                assert lpl_cal is not None
                sw = sample_joint_dfa_lpl_worlds(
                    mext,
                    sp,
                    sb_c,
                    b1_ch,
                    b2_ch,
                    k_sample=k_prop - 1,
                    seed=seed_c,
                    genbutsu_3x34=genb_c,
                    b2_logit_bias=0.0 if b2_is_nwm else b2_bias,
                    b2_is_nwm=b2_is_nwm,
                    lpl=lpl_cal,
                    mode=jdfa_mode,
                )
            if (
                jdfa_mode == "scarcity_seq"
                and ic_offset_mode != "ratio_only"
                and "log_weight_f64" in sw
            ):
                wv_ch_j = np.asarray(sw["world_valid"], dtype=np.uint8)
                seq_lw_ch = np.where(
                    wv_ch_j > 0, np.asarray(sw["log_weight_f64"], dtype=np.float64), 0.0
                )
        else:
            sw_kw: dict[str, Any] = {
                "K": k_prop - 1,
                "seed": seed_c,
                "defensive_temp": 1.35,
                "defensive_count": 0,
                "genbutsu_3x34": genb_c,
                "b2_logit_bias": b2_bias,
                "constructive_tenpai": prop_mode == "constructive",
            }
            if b2_is_nwm:
                sw_kw["b2_is_nwm"] = True
            sw = mext.sample_conserved_worlds_b1_b2_batch(sp, sb_c, b1_ch, b2_ch, **sw_kw)
        wp, wvp = np.asarray(sw["worlds_4x37"], np.uint8), np.asarray(sw["world_valid"], np.uint8)
        wt = w_true_r[off:end, None]
        w_all = np.ascontiguousarray(np.concatenate([wt, wp], 1))
        wv_all = np.ascontiguousarray(np.concatenate([np.ones((end - off, 1), np.uint8), wvp], 1))
        dup = np.zeros((end - off, k_prop), bool)
        dup[:, 1:] = (wvp == 0) | np.all(wp == wt, axis=(-2, -1))
        phys_all = np.asarray(
            mext.compute_world_physics_batch(sp, sb_c, w_all, wv_all, True), np.uint32
        )
        base_off_ch, true_valid_ch, ch_offset_mode = _build_calibrate_base_offset_chunk(
            sw,
            prop_mode=prop_mode,
            jdfa_mode=jdfa_mode,
            ic_offset_mode=ic_offset_mode,
            wvp=wvp,
            phys_true_u32=phys_all[:, 0],
            genbutsu_3x34=genb_c,
            sl_faces=sl_faces_pre,
        )
        offset_modes_seen.add(ch_offset_mode)
        phys_ic = phys_all if models.infonce_use_physics else None
        enc_d = np.ascontiguousarray(act["encoded"][off:end])
        sc = rt.score_worlds_infonce_batched(
            models.infonce_jit,
            models.infonce_params,
            enc_d,
            w_all,
            phys_ic,
            use_physics=models.infonce_use_physics,
            sharding=models.sharding,
        )
        if disable_sb:
            ll_s = np.zeros_like(sc, dtype=np.float64)
            hrm = np.ones((end - off,), dtype=np.uint8)
        else:
            assert snaps_rii is not None
            ll_s, hrm, _, _ = rt.score_safebayes_riichi_batched(
                mext=mext,
                sp=sp,
                sb_list=sb_c,
                snaps_bytes=snaps_rii[off:end],
                worlds_4x37=w_all,
                world_valid=wv_all,
                seed=seed_c,
                root_actor_fn=sb_fn,
                hero_buckets=_HERO_BUCKETS,
                sharding=models.sharding,
                eps=float(args.safebayes_eps),
            )
        hrm_ok = hrm > 0
        n_true_invalid_dropped += int(np.sum(hrm_ok & (~true_valid_ch)))
        keep = hrm_ok & true_valid_ch
        if bool(np.any(keep)):
            kept_bank_idx_parts.append(rii_idx[off:end][keep])
            s_parts.append(sc[keep])
            l_parts.append(ll_s[keep])
            d_parts.append(dup[keep])
            if base_off_ch is not None:
                base_offset_parts.append(base_off_ch[keep])
            if seq_lw_ch is not None:
                seq_lw_parts.append(seq_lw_ch[keep])
            pf_parts.append(extract_world_summary_physics_4d(phys_all[keep]))
            vp_parts.append(wvp[keep] > 0)
            p_pre_parts.append(phys_all[keep, 1:])
            p_true_parts.append(phys_all[keep, 0])
            db_ch = bank["desc_bk"][rii_idx[off:end]][keep]
            lc_ch = bank["legal_counts"][rii_idx[off:end]][keep]
            lg_ch = eff_lg_r[off:end][keep]
            db_parts.append(db_ch)
            wv_parts.append(wvp[keep])
            cs_ch = [
                sv8.build_shortlist(lg_ch[g_i], int(lc_ch[g_i]), 4, 0.01)[0]
                for g_i in range(int(db_ch.shape[0]))
            ]
            cs_parts.extend(cs_ch)
            ctm_ch = rt.extract_top2_cand_tile_mask_np(db_ch, cs_ch)
            pf6_parts.append(
                rt.extract_dep_phys_6d_np(
                    phys_all[keep], tok_r[off:end][keep], cand_tile_mask=ctm_ch
                )
            )
            tk_parts.append(
                rt.compute_world_threat_keys_np(
                    wp[keep],
                    tok_r[off:end][keep],
                    phys=phys_all[keep, 1:] if models.infonce_use_physics else None,
                    cand_tile_mask=ctm_ch,
                )
            )
    if not s_parts:
        if n_true_invalid_dropped > 0:
            raise ValueError(
                f"All {n_true_invalid_dropped} candidate roots were dropped due to invalid "
                "true-world MIS/base evaluation (w_true_valid == 0)."
            )
        raise ValueError("No active opponent Riichi snapshots produced valid SafeBayes scores.")
    s_cat, l_cat, d_cat = np.concatenate(s_parts), np.concatenate(l_parts), np.concatenate(d_parts)
    base_offset_cat: np.ndarray | None = (
        np.concatenate(base_offset_parts, axis=0) if base_offset_parts else None
    )
    if not offset_modes_seen:
        base_offset_mode = "none"
    elif "zero_fallback_missing_w_true" in offset_modes_seen:
        base_offset_mode = "zero_fallback_missing_w_true"
    else:
        base_offset_mode = min(offset_modes_seen)
    pf_cat, pf6_cat, vp_cat = (
        np.concatenate(pf_parts),
        np.concatenate(pf6_parts),
        np.concatenate(vp_parts),
    )
    kept_bank_idx = np.concatenate(kept_bank_idx_parts)
    cv_group_ids, cv_grouped_by = _resolve_cv_group_ids(bank, kept_bank_idx)
    cal = fit_infonce_safebayes_calibration(
        s_cat, l_cat, d_cat, group_ids=cv_group_ids, base_offset=base_offset_cat
    )
    dep_cv = fit_deployment_pool_residual(
        s_cat,
        l_cat,
        pf_cat,
        vp_cat,
        k_folds=5,
        ridge_l2=0.1,
        group_ids=cv_group_ids,
        base_offset=base_offset_cat,
    )
    dep_6d = fit_dep_phys_frozen_scale(
        s_cat,
        l_cat,
        pf6_cat,
        vp_cat,
        alpha_star=cal["alpha_star"],
        beta_star=cal["beta_star"],
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
        group_ids=cv_group_ids,
        base_offset=base_offset_cat,
    )
    rt_ess_oof = evaluate_runtime_ess_tempered_oof(
        s_cat,
        l_cat,
        vp_cat,
        dup_mask=d_cat,
        group_ids=cv_group_ids,
        k_folds=5,
        ess_floor=0.05,
        target_k_worlds=64,
        base_offset=base_offset_cat,
    )
    p_pre_cat = np.concatenate(p_pre_parts)
    p_true_cat = np.concatenate(p_true_parts)
    db_cat = np.concatenate(db_parts)
    wv_cat = np.concatenate(wv_parts)
    tk_cat = np.concatenate(tk_parts)
    k_post = min(64, int(p_pre_cat.shape[1]))
    sc_opt = cal["alpha_star"] * s_cat[:, 1:] + cal["beta_star"] * l_cat[:, 1:]
    if seq_lw_parts:
        seq_lw_cat = np.concatenate(seq_lw_parts)
        sc_opt = np.where(wv_cat > 0, sc_opt + seq_lw_cat, -np.inf)
    pre_w_cat = _softmax_valid_weights_np(sc_opt, wv_cat)
    p_post_cat, wv_post_cat, _ = rt.infonce_systematic_resample_np(
        p_pre_cat, wv_cat, sc_opt, k_post, 1.0, seed ^ 0xA0761D6478BD642F, sort_keys=tk_cat
    )
    cap_st = shortlist_proposal_capacity_stages(
        p_pre_cat,
        p_post_cat,
        p_true_cat,
        db_cat,
        cs_parts,
        pre_weights=pre_w_cat,
        weights_post=wv_post_cat.astype(np.float64),
        sh_prefixes=(32, 16),
    )
    cal["cv_grouped_by"] = cv_grouped_by
    cal["runtime_ess_tempered_oof"] = rt_ess_oof
    cal["deployment_pool_cv"] = dep_cv
    cal["dep_phys_6d_frozen_scale"] = dep_6d
    cal["capacity_stages"] = cap_st
    cal["elapsed_s"], cal["constructive_tenpai"] = (
        time.monotonic() - t0,
        prop_mode == "constructive",
    )
    cal["proposal_mode"] = prop_mode
    cal["resampler"] = resamp_mode
    cal["lpl_calib_json"] = str(getattr(args, "lpl_calib_json", "") or "")
    cal["joint_dfa_mode"] = jdfa_mode
    cal["safebayes_disabled"] = bool(disable_sb)
    cal["base_offset_mode"] = base_offset_mode
    cal["n_true_invalid_dropped"] = int(n_true_invalid_dropped)
    print(
        f"[calibrate-sb] N={cal['n_roots']} cv_grouped_by={cv_grouped_by} "
        f"base_offset={base_offset_mode} dropped_true_invalid={n_true_invalid_dropped} "
        f"alpha*={cal['alpha_star']:.4f} beta*={cal['beta_star']:.4f} (t={cal['elapsed_s']:.1f}s)",
        flush=True,
    )
    print(
        f"  [runtime-ess-oof ef={rt_ess_oof['ess_floor']:.2f},K={rt_ess_oof['target_k_worlds']}] "
        f"L_dep={rt_ess_oof['oof_l_dep']:.4f} NLL={rt_ess_oof['oof_nll']:.4f} "
        f"top1={100 * rt_ess_oof['top1']:.1f}% top5={100 * rt_ess_oof['top5']:.1f}% "
        f"top16={100 * rt_ess_oof['top16']:.1f}% rank={rt_ess_oof['mean_rank']:.2f} "
        f"ess={rt_ess_oof['ess']:.1f} eta_eff={rt_ess_oof['mean_eta_eff']:.4f}",
        flush=True,
    )
    for k_name, st in cal["configs"].items():
        print(
            f"  {k_name:14s} (a={st['alpha']:.3f}, b={st['beta']:.3f}) NLL={st['nll']:.4f} "
            f"top1={100 * st['top1']:.1f}% top5={100 * st['top5']:.1f}% top16={100 * st['top16']:.1f}% "
            f"rank={st['mean_rank']:.2f} ess={st['ess']:.1f}",
            flush=True,
        )
    for arm_nm, ast in dep_cv["cv_arms"].items():
        print(
            f"  [dep-cv {arm_nm:15s}] L_dep={ast['l_dep']:.4f} NLL={ast['nll']:.4f} "
            f"top1={100 * ast['top1']:.1f}% top5={100 * ast['top5']:.1f}% "
            f"top16={100 * ast['top16']:.1f}% rank={ast['mean_rank']:.2f} ess={ast['ess']:.1f}",
            flush=True,
        )
    soof = dep_6d["selected_oof"]
    print(
        f"  [dep-6d frozen] accepted={dep_6d['accepted']} lam={dep_6d['selected_lam']} "
        f"L_dep={soof.get('l_dep', 0.0):.4f} NLL={soof.get('nll', 0.0):.4f} "
        f"ess={soof.get('ess', 0.0):.1f} gamma={[round(x, 4) for x in dep_6d['gamma']]}",
        flush=True,
    )
    if args.json_out:
        atomic_write_json(args.json_out, cal)
    return cal
