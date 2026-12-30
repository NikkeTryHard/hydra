"""Diagnose-bank chunk sampler."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.blind_fork.common import _HERO_BUCKETS
from hydra3_v8.blind_fork.diagnose_helpers import (
    _decode_defensive_mis_true_events,
    _recover_dep_phys_scale_np,
    _sample_defensive_mis_with_truth,
)
from hydra3_v8.joint_dfa_proposal import (
    load_lpl_calibration_cached,
    resolve_proposal_mode,
    resolve_resampler,
    sample_joint_dfa_lpl_worlds,
)


def _sample_diagnose_bank_chunk(
    *,
    cfg: sv8.V8SearchConfig,
    mext: Any,
    sp: Any,
    mod: Any,
    b2_bias: float,
    sb_c: list[bytes],
    tok_c: np.ndarray,
    b1_c: np.ndarray | None,
    b2_c: np.ndarray | None,
    enc_c: Any | None,
    sc_true_ic_c: np.ndarray | None,
    seed_c: int,
    ctm: np.ndarray,
    sl_faces: np.ndarray,
    sb_sn: np.ndarray | None,
    sb_mk: np.ndarray | None,
    w_true_c: np.ndarray,
    phys_true_c: np.ndarray,
    wtv_c: np.ndarray,
    u4: np.ndarray,
    b2d_c: np.ndarray | None = None,
    shortlist_has_non_discard: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate `K_prop` bank `B`, score `B` & `X*` symmetrically, and produce Stage-0 post worlds."""
    g_cnt, k_w = len(sb_c), int(cfg.k_worlds)
    prop_mode = resolve_proposal_mode(cfg.proposal_mode, cfg.constructive_tenpai)
    resamp_mode = resolve_resampler(cfg.resampler, cfg.cube_compress)
    if prop_mode in ("joint_dfa_lpl", "defensive_mis") and float(cfg.safebayes_eta) > 0.0:
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    use_ic = mod.infonce_jit is not None and mod.infonce_params is not None and enc_c is not None
    use_cube = resamp_mode in ("box_split_cube", "rank_cube")
    use_rank_cube = resamp_mode == "rank_cube"
    use_sqmc_s0 = (not use_ic) and bool(cfg.sqmc_stage0)
    k_sample = (
        max(int(cfg.k_prop), k_w)
        if use_cube
        else (int(cfg.k_prop) if (use_ic or use_sqmc_s0) else k_w)
    )
    eff_b2_nwm = rt.is_nwm_b2_meta(mod.hero_meta)
    b1_in = None if b1_c is None else np.ascontiguousarray(b1_c, dtype=np.float32)
    b2_in = None if b2_c is None else np.ascontiguousarray(b2_c, dtype=np.float32)
    genb_c = rt.extract_genbutsu_np(tok_c)
    ic_offset_mode = (
        rt.resolve_infonce_score_offset_mode(getattr(mod, "infonce_meta", None)) if use_ic else ""
    )

    seq_lw_bank: np.ndarray | None = None
    seq_lw_true: np.ndarray | None = None
    vt_score = np.asarray(wtv_c).reshape(g_cnt) > 0
    mis_meta: dict[str, np.ndarray] | None = None
    if prop_mode == "defensive_mis":
        lpl = load_lpl_calibration_cached(cfg.lpl_calib_json)
        sw = _sample_defensive_mis_with_truth(
            mext,
            sp,
            sb_c,
            b1_in,
            b2_in,
            sl_faces,
            k_sample=k_sample,
            seed=seed_c,
            genbutsu_3x34=genb_c,
            b2_logit_bias=b2_bias,
            b2_is_nwm=eff_b2_nwm,
            lpl=lpl,
            w_true_c=w_true_c,
        )
        wv_mis = np.asarray(sw["world_valid"], dtype=np.uint8)
        lw_mis = np.asarray(sw["log_w_mis_f64"], dtype=np.float64)
        lw_base = np.asarray(sw["log_w_base_f64"], dtype=np.float64)
        bid = np.asarray(sw["branch_id_u8"], dtype=np.uint8)
        p_e = np.asarray(sw["p_e_f64"], dtype=np.float64)
        p_v = np.asarray(sw["p_v_f64"], dtype=np.float64)
        t_seat = np.asarray(sw["target_seat_i32"], dtype=np.int32)
        eff_gm = (
            np.asarray(sw["eff_g_mask_u64"], dtype=np.uint64) if "eff_g_mask_u64" in sw else None
        )
        if "lam_f64" in sw:
            lam_a = np.asarray(sw["lam_f64"], dtype=np.float64)
        else:
            k_eff_m = np.stack(
                [np.sum(bid == 0, axis=1), np.sum(bid == 1, axis=1), np.sum(bid == 2, axis=1)],
                axis=-1,
            ).astype(np.float64)
            lam_a = k_eff_m / np.maximum(np.sum(k_eff_m, axis=-1, keepdims=True), 1.0)
        wt_lwm = (
            np.asarray(sw["w_true_log_w_mis_f64"], dtype=np.float64)
            if "w_true_log_w_mis_f64" in sw
            else None
        )
        wt_lwb = (
            np.asarray(sw["w_true_log_w_base_f64"], dtype=np.float64)
            if "w_true_log_w_base_f64" in sw
            else None
        )
        wt_val_cpp = (
            (np.asarray(sw["w_true_valid_u8"], dtype=np.uint8) > 0)
            if "w_true_valid_u8" in sw
            else None
        )
        in_e_t, in_v_t = _decode_defensive_mis_true_events(
            phys_true_c,
            genb_c,
            sl_faces,
            t_seat,
            eff_g_mask_u64=eff_gm,
            wt_lw_base=wt_lwb,
            wt_lw_mis=wt_lwm,
            wt_valid=wt_val_cpp,
            lam_f64=lam_a,
            p_e_f64=p_e,
            p_v_f64=p_v,
        )
        mis_meta = {
            "branch_id_u8": bid,
            "p_e_f64": p_e,
            "p_v_f64": p_v,
            "in_e_true": in_e_t,
            "in_v_true": in_v_t,
        }
        if use_ic and ic_offset_mode == "ratio_only":
            with np.errstate(invalid="ignore"):
                seq_lw_bank = np.where(wv_mis > 0, lw_mis - lw_base, 0.0)
            if wt_lwm is not None and wt_lwb is not None:
                seq_lw_true = wt_lwm - wt_lwb
                if wt_val_cpp is not None:
                    vt_score = vt_score & wt_val_cpp
            else:
                ratio_t = (
                    lam_a[:, 0]
                    + np.where(
                        in_e_t & (lam_a[:, 1] > 0.0) & (p_e > 0.0),
                        lam_a[:, 1] / np.maximum(p_e, 1.0e-300),
                        0.0,
                    )
                    + np.where(
                        in_v_t & (lam_a[:, 2] > 0.0) & (p_v > 0.0),
                        lam_a[:, 2] / np.maximum(p_v, 1.0e-300),
                        0.0,
                    )
                )
                seq_lw_true = -np.log(np.maximum(ratio_t, 1.0e-300))
        else:
            seq_lw_bank = lw_mis
            if wt_lwm is not None:
                seq_lw_true = wt_lwm
                if wt_val_cpp is not None:
                    vt_score = vt_score & wt_val_cpp
            else:
                seq_lw_true = np.full((g_cnt,), np.nan, dtype=np.float64)
                vt_score = np.zeros((g_cnt,), dtype=bool)
    elif prop_mode == "joint_dfa_lpl":
        jdfa_mode = str(cfg.joint_dfa_mode).strip().lower()
        lpl = load_lpl_calibration_cached(cfg.lpl_calib_json)
        if jdfa_mode == "scarcity_seq" and not (use_ic and ic_offset_mode == "ratio_only"):
            beta_bag = (
                None
                if lpl.beta_bag_34 is None
                else np.ascontiguousarray(lpl.beta_bag_34, dtype=np.float64)
            )
            beta_ten = (
                None
                if lpl.beta_tenpai_34 is None
                else np.ascontiguousarray(lpl.beta_tenpai_34, dtype=np.float64)
            )
            j_kw: dict[str, Any] = {
                "K": k_sample,
                "seed": int(seed_c),
                "genbutsu_3x34": np.ascontiguousarray(genb_c, dtype=np.uint8),
                "b2_logit_bias": 0.0 if eff_b2_nwm else float(b2_bias),
                "b2_is_nwm": bool(eff_b2_nwm),
                "alpha_bag": float(lpl.alpha_bag),
                "alpha_tenpai": float(lpl.alpha_tenpai),
                "beta_bag_34": beta_bag,
                "beta_tenpai_34": beta_ten,
                "mode": jdfa_mode,
                "burn_in": 8,
                "n_chains": 16,
                "delta": 0.25,
                "non_riichi_genbutsu": True,
                "w_true_u8": np.ascontiguousarray(w_true_c, dtype=np.uint8),
            }
            try:
                sw = dict(mext.sample_joint_dfa_worlds_batch(sp, sb_c, b1_in, b2_in, **j_kw))
            except TypeError:
                j_kw.pop("w_true_u8", None)
                sw = dict(mext.sample_joint_dfa_worlds_batch(sp, sb_c, b1_in, b2_in, **j_kw))
            seq_lw_bank = np.asarray(sw["log_weight_f64"], dtype=np.float64)
            if "w_true_log_w_base_f64" in sw:
                seq_lw_true = np.asarray(sw["w_true_log_w_base_f64"], dtype=np.float64)
                if "w_true_valid_u8" in sw:
                    vt_score = vt_score & (np.asarray(sw["w_true_valid_u8"], dtype=np.uint8) > 0)
            else:
                seq_lw_true = np.full((g_cnt,), np.nan, dtype=np.float64)
                vt_score = np.zeros((g_cnt,), dtype=bool)
        else:
            sw = sample_joint_dfa_lpl_worlds(
                mext,
                sp,
                sb_c,
                b1_in,
                b2_in,
                k_sample=k_sample,
                seed=seed_c,
                genbutsu_3x34=genb_c,
                b2_logit_bias=0.0 if eff_b2_nwm else b2_bias,
                b2_is_nwm=eff_b2_nwm,
                lpl=lpl,
                mode=jdfa_mode,
            )
    else:
        sw_kw: dict[str, Any] = {
            "K": k_sample,
            "seed": seed_c,
            "defensive_temp": 1.35,
            "defensive_count": 0,
            "genbutsu_3x34": genb_c,
            "b2_logit_bias": 0.0 if eff_b2_nwm else b2_bias,
        }
        if prop_mode == "constructive":
            sw_kw["constructive_tenpai"] = True
        if eff_b2_nwm:
            sw_kw["b2_is_nwm"] = True
        sw = mext.sample_conserved_worlds_b1_b2_batch(sp, sb_c, b1_in, b2_in, **sw_kw)

    w_raw = np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8)
    wv_raw = np.ascontiguousarray(sw["world_valid"], dtype=np.uint8)
    phys_raw = np.ascontiguousarray(
        mext.compute_world_physics_batch(sp, sb_c, w_raw, wv_raw, True), dtype=np.uint32
    )

    sb_eta = float(cfg.safebayes_eta)
    sb_res: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None
    sb_true_ll: np.ndarray | None = None
    sb_true_post: np.ndarray | None = None
    if sb_eta > 0.0 and sb_sn is not None and sb_mk is not None and bool(np.any(sb_mk)):
        w_comb = np.ascontiguousarray(np.concatenate([w_true_c[:, None], w_raw], axis=1), np.uint8)
        wv_comb = np.ascontiguousarray(
            np.concatenate([wtv_c[:, None].astype(np.uint8), wv_raw], axis=1), np.uint8
        )
        ll_all, hrm_all, post_all, inv_c = rt.score_safebayes_riichi_batched(
            mext=mext,
            sp=sp,
            sb_list=sb_c,
            snaps_bytes=sb_sn,
            worlds_4x37=w_comb,
            world_valid=wv_comb,
            seed=seed_c,
            root_actor_fn=rt.make_sb_actor_wrapper(mod),
            hero_buckets=_HERO_BUCKETS,
            sharding=mod.sharding,
            eps=float(cfg.safebayes_eps),
        )
        sb_true_ll = np.asarray(ll_all[:, 0], dtype=np.float64)
        sb_true_post = np.asarray(post_all[:, 0], dtype=np.float64)
        sb_res = (ll_all[:, 1:], hrm_all, post_all[:, 1:], inv_c)

    if use_ic:
        phys_ic = phys_raw if mod.infonce_use_physics else None
        sc_bank = rt.score_worlds_infonce_batched(
            mod.infonce_jit,
            mod.infonce_params,
            enc_c,
            w_raw,
            phys_ic,
            use_physics=mod.infonce_use_physics,
            sharding=mod.sharding,
        )
        if sc_true_ic_c is None:
            phys_t_ic = (
                np.ascontiguousarray(phys_true_c[:, None], dtype=np.uint32)
                if mod.infonce_use_physics
                else None
            )
            sc_true_ic_c = rt.score_worlds_infonce_batched(
                mod.infonce_jit,
                mod.infonce_params,
                enc_c,
                np.ascontiguousarray(w_true_c[:, None], dtype=np.uint8),
                phys_t_ic,
                use_physics=mod.infonce_use_physics,
                sharding=mod.sharding,
            )[:, 0]
        inv_t = 1.0 / max(float(cfg.infonce_temp), 1.0e-6)
        lw_bank = np.asarray(sc_bank, dtype=np.float64) * inv_t
        lw_true = np.asarray(sc_true_ic_c, dtype=np.float64) * inv_t
        if seq_lw_bank is not None and seq_lw_true is not None:
            lw_bank = np.where(wv_raw > 0, lw_bank + seq_lw_bank, -np.inf)
            lw_true = lw_true + seq_lw_true
        if sb_res is not None and bool(np.any(sb_res[1])):
            assert sb_true_ll is not None
            lw_bank, _, sb_eta_eff, _ = rt.safebayes_temper_weights_np(
                lw_bank,
                sb_res[0],
                wv_raw,
                sb_res[1],
                sb_eta,
                float(cfg.safebayes_ess_floor),
                target_k_worlds=k_w,
            )
            lw_true = np.where(sb_res[1] > 0, lw_true + sb_eta_eff * sb_true_ll, lw_true)
    elif prop_mode == "defensive_mis":
        assert seq_lw_bank is not None and seq_lw_true is not None
        lw_bank = seq_lw_bank
        lw_true = seq_lw_true
    elif prop_mode == "joint_dfa_lpl":
        lw_bank = (
            seq_lw_bank
            if seq_lw_bank is not None
            else np.zeros((g_cnt, k_sample), dtype=np.float64)
        )
        lw_true = seq_lw_true if seq_lw_true is not None else np.zeros((g_cnt,), dtype=np.float64)
    else:
        ll = np.clip(np.asarray(sw["log_lik_delta"], dtype=np.float64), -12.0, 12.0)
        lw_bank = ll
        lw_true = np.zeros((g_cnt,), dtype=np.float64)
        if sb_res is not None and bool(np.any(sb_res[1])):
            assert sb_true_ll is not None and sb_true_post is not None
            hrm = sb_res[1]
            hrm_b = hrm > 0
            post_f64 = np.asarray(sb_res[2], dtype=np.float64)
            base_ll = np.where(hrm_b[:, None], post_f64, ll)
            pre_tR_pen = np.minimum(0.0, np.where(hrm_b[:, None], ll - post_f64, 0.0))
            lw_bank, _, sb_eta_eff, _ = rt.safebayes_temper_weights_np(
                base_ll,
                sb_res[0],
                wv_raw,
                hrm,
                sb_eta,
                float(cfg.safebayes_ess_floor),
                target_k_worlds=k_w if (use_sqmc_s0 or use_cube) else 0,
                pre_tR_pen=pre_tR_pen,
            )
            lw_true = np.where(hrm_b, sb_true_post + sb_eta_eff * sb_true_ll, lw_true)

    dep_g = rt.parse_dep_phys_gamma(cfg.dep_phys_gamma)
    if len(dep_g) == 6 and any(x != 0.0 for x in dep_g):
        lw_before_dep = lw_bank
        lw_bank = rt.apply_dep_phys_residual_np(
            lw_before_dep, wv_raw, phys_raw, tok_c, dep_g, cand_tile_mask=ctm
        )
        g_arr = np.asarray(dep_g, dtype=np.float64)
        d_bank = np.clip(
            rt.extract_dep_phys_6d_np(phys_raw, tok_c, cand_tile_mask=ctm).astype(np.float64)
            @ g_arr,
            -1.5,
            1.5,
        )
        d_true = np.clip(
            rt.extract_dep_phys_6d_np(phys_true_c[:, None], tok_c, cand_tile_mask=ctm)[:, 0].astype(
                np.float64
            )
            @ g_arr,
            -1.5,
            1.5,
        )
        c_star = _recover_dep_phys_scale_np(lw_before_dep, lw_bank, wv_raw, d_bank)
        lw_true = lw_true + c_star * d_true

    bep_tau = float(getattr(cfg, "bernoulli_ep_tau", 0.0))
    if bep_tau > 0.0:
        bep_ten = bool(getattr(cfg, "bernoulli_ep_include_tenpai", False))
        lw_bank, true_tilt = rt.apply_bernoulli_ep_np(
            lw_bank,
            wv_raw,
            phys_raw,
            b2d_c,
            sl_faces,
            tau=bep_tau,
            eta_ess=float(getattr(cfg, "bernoulli_ep_eta", 0.70)),
            temp=1.0,
            phys_true_u32=phys_true_c,
            include_tenpai=bep_ten,
            b2_tenpai_h=b2_c if bep_ten else None,
            b2_logit_bias=0.0 if eff_b2_nwm else float(b2_bias),
            b2_is_nwm=eff_b2_nwm,
        )
        lw_true = lw_true + true_tilt

    # Derive Stage-0 post-resample/compressed worlds from the exact same K_prop bank B.
    if use_cube:
        w_post, wv_post, wt_post, _ = rt.cube_compress_two_stage_packed_np(
            w_raw,
            wv_raw,
            lw_bank,
            phys_raw,
            tok_c,
            k_w,
            seed_c,
            temp=1.0,
            shortlist_tile_faces=sl_faces,
            cand_tile_mask=ctm,
            shortlist_has_non_discard=shortlist_has_non_discard,
            rank_cap_mode=use_rank_cube,
            use_action_diff_features=use_rank_cube,
            payoff=u4,
        )
    elif use_ic or use_sqmc_s0:
        threat_keys = rt.compute_world_threat_keys_np(
            w_raw,
            tok_c,
            phys=phys_raw if (use_ic and mod.infonce_use_physics) else None,
            cand_tile_mask=ctm,
        )
        w_post, wv_post, _ = rt.infonce_systematic_resample_np(
            w_raw,
            wv_raw,
            lw_bank,
            k_w,
            1.0,
            seed_c ^ 0xA0761D6478BD642F,
            sort_keys=threat_keys,
        )
        wt_post = wv_post.astype(np.float64)
    else:
        w_post, wv_post = w_raw, wv_raw
        vb = (wv_raw > 0) & np.isfinite(lw_bank)
        mx = np.max(np.where(vb, lw_bank, -1.0e30), axis=-1, keepdims=True)
        wt_post = np.where(
            vb, np.exp(np.clip(np.where(vb, lw_bank - mx, -700.0), -700.0, 0.0)), 0.0
        )

    return {
        "worlds_post": w_post,
        "wv_post": wv_post,
        "weights_post": wt_post,
        "phys_bank": phys_raw,
        "wv_bank": wv_raw,
        "scores_bank": lw_bank,
        "score_true": lw_true,
        "valid_true_score": vt_score,
        "mis_meta": mis_meta,
    }
