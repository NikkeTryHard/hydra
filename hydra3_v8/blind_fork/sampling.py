"""Semi-oracle world sampling chunk and config-key validation helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.blind_fork.common import _HERO_BUCKETS
from hydra3_v8.blind_fork.settlement import _condition_worlds_on_truth_mask
from hydra3_v8.joint_dfa_proposal import (
    load_lpl_calibration_cached,
    resolve_proposal_mode,
    resolve_resampler,
    sample_defensive_mis_worlds,
    sample_joint_dfa_lpl_worlds,
)


def _validate_cfg_override_keys(cfg_dict: Mapping[str, Any]) -> None:
    valid_keys = set(sv8.V8SearchConfig.__dataclass_fields__) | {"seb_lam", "seb_ess_floor"}
    unknown = sorted(set(cfg_dict) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown Blind-Fork config key(s): {unknown}")


def _sample_worlds_semi_oracle_chunk(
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
    seed_c: int,
    ctm: np.ndarray,
    sl_mask: np.ndarray,
    sb_sn: np.ndarray | None,
    sb_mk: np.ndarray | None,
    w_true_c: np.ndarray,
    phys_true_c: np.ndarray,
    wtv_c: np.ndarray | None,
    mode: str,
    shortlist_tile_faces: np.ndarray | None = None,
    payoff: Sequence[float] | np.ndarray | None = None,
    residual_cv_ctx: dict[str, Any] | None = None,
    b2d_c: np.ndarray | None = None,
    shortlist_has_non_discard: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Sample proposal pool, score base log-weights, condition on truth mask, then resample."""
    k_w = int(cfg.k_worlds)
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
    ic_offset_mode = (
        rt.resolve_infonce_score_offset_mode(getattr(mod, "infonce_meta", None)) if use_ic else ""
    )
    seq_lw: np.ndarray | None = None
    if prop_mode == "defensive_mis":
        sl_for_mis = shortlist_tile_faces
        if sl_for_mis is None:
            sl_for_mis = rt._tile_mask_to_shortlist_faces_np(ctm, max_m=4)
        sw = sample_defensive_mis_worlds(
            mext,
            sp,
            sb_c,
            b1_in,
            b2_in,
            sl_for_mis,
            k_sample=k_sample,
            seed=seed_c,
            genbutsu_3x34=rt.extract_genbutsu_np(tok_c),
            b2_logit_bias=0.0 if eff_b2_nwm else b2_bias,
            b2_is_nwm=eff_b2_nwm,
            lpl=load_lpl_calibration_cached(cfg.lpl_calib_json),
            use_a2_mixture=True,
            scarcity_delta=0.25,
            non_riichi_genbutsu=True,
        )
        lw_mis = np.asarray(sw["log_w_mis_f64"], dtype=np.float64)
        if use_ic and ic_offset_mode == "ratio_only":
            # Lean Theorem #111 legacy guard: subtract `log_w_base_f64` so `ratio_only`
            # checkpoints cannot double-count `log_w_base`.
            lw_base = np.asarray(sw["log_w_base_f64"], dtype=np.float64)
            with np.errstate(invalid="ignore"):
                seq_lw = np.where(sw["world_valid"] > 0, lw_mis - lw_base, 0.0)
        else:
            seq_lw = lw_mis
    elif prop_mode == "joint_dfa_lpl":
        jdfa_mode = str(cfg.joint_dfa_mode).strip().lower()
        sw = sample_joint_dfa_lpl_worlds(
            mext,
            sp,
            sb_c,
            b1_in,
            b2_in,
            k_sample=k_sample,
            seed=seed_c,
            genbutsu_3x34=rt.extract_genbutsu_np(tok_c),
            b2_logit_bias=0.0 if eff_b2_nwm else b2_bias,
            b2_is_nwm=eff_b2_nwm,
            lpl=load_lpl_calibration_cached(cfg.lpl_calib_json),
            mode=jdfa_mode,
        )
        if jdfa_mode == "scarcity_seq" and not (use_ic and ic_offset_mode == "ratio_only"):
            seq_lw = np.asarray(sw["log_weight_f64"], dtype=np.float64)
    else:
        sw_kw: dict[str, Any] = {
            "K": k_sample,
            "seed": seed_c,
            "defensive_temp": 1.35,
            "defensive_count": 0,
            "genbutsu_3x34": rt.extract_genbutsu_np(tok_c),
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
    if sb_eta > 0.0 and sb_sn is not None and sb_mk is not None and bool(np.any(sb_mk)):
        sb_res = rt.score_safebayes_riichi_batched(
            mext=mext,
            sp=sp,
            sb_list=sb_c,
            snaps_bytes=sb_sn,
            worlds_4x37=w_raw,
            world_valid=wv_raw,
            seed=seed_c,
            root_actor_fn=rt.make_sb_actor_wrapper(mod),
            hero_buckets=_HERO_BUCKETS,
            sharding=mod.sharding,
            eps=float(cfg.safebayes_eps),
        )
    if use_ic:
        phys_ic = phys_raw if mod.infonce_use_physics else None
        sc_ic = rt.score_worlds_infonce_batched(
            mod.infonce_jit,
            mod.infonce_params,
            enc_c,
            w_raw,
            phys_ic,
            use_physics=mod.infonce_use_physics,
            sharding=mod.sharding,
        )
        base_lw = np.asarray(sc_ic, dtype=np.float64) / max(float(cfg.infonce_temp), 1.0e-6)
        if seq_lw is not None:
            base_lw = np.where(wv_raw > 0, base_lw + seq_lw, -np.inf)
        if sb_res is not None and bool(np.any(sb_res[1])):
            base_lw = rt.safebayes_temper_weights_np(
                base_lw,
                sb_res[0],
                wv_raw,
                sb_res[1],
                sb_eta,
                float(cfg.safebayes_ess_floor),
                target_k_worlds=k_w,
            )[0]
    elif prop_mode == "defensive_mis":
        assert seq_lw is not None
        base_lw = seq_lw
    elif prop_mode == "joint_dfa_lpl":
        base_lw = (
            seq_lw if seq_lw is not None else np.zeros((len(sb_c), k_sample), dtype=np.float64)
        )
    else:
        ll = np.clip(np.asarray(sw["log_lik_delta"], dtype=np.float64), -12.0, 12.0)
        base_lw = ll
        if sb_res is not None and bool(np.any(sb_res[1])):
            hrm = sb_res[1]
            hrm_b = hrm > 0
            post_f64 = np.asarray(sb_res[2], dtype=np.float64)
            base_ll = np.where(hrm_b[:, None], post_f64, ll)
            pre_tR_pen = np.minimum(0.0, np.where(hrm_b[:, None], ll - post_f64, 0.0))
            base_lw = rt.safebayes_temper_weights_np(
                base_ll,
                sb_res[0],
                wv_raw,
                hrm,
                sb_eta,
                float(cfg.safebayes_ess_floor),
                target_k_worlds=k_w if (use_sqmc_s0 or use_cube) else 0,
                pre_tR_pen=pre_tR_pen,
            )[0]
    dep_g = rt.parse_dep_phys_gamma(cfg.dep_phys_gamma)
    if len(dep_g) == 6 and any(x != 0.0 for x in dep_g):
        base_lw = rt.apply_dep_phys_residual_np(
            base_lw, wv_raw, phys_raw, tok_c, dep_g, cand_tile_mask=ctm
        )
    bep_tau = float(getattr(cfg, "bernoulli_ep_tau", 0.0))
    if bep_tau > 0.0:
        bep_ten = bool(getattr(cfg, "bernoulli_ep_include_tenpai", False))
        sl_faces_bep = rt._resolve_shortlist_faces_np(len(sb_c), shortlist_tile_faces, ctm)
        base_lw = rt.apply_bernoulli_ep_np(
            base_lw,
            wv_raw,
            phys_raw,
            b2d_c,
            sl_faces_bep,
            tau=bep_tau,
            eta_ess=float(getattr(cfg, "bernoulli_ep_eta", 0.70)),
            temp=1.0,
            include_tenpai=bep_ten,
            b2_tenpai_h=b2_c if bep_ten else None,
            b2_logit_bias=0.0 if eff_b2_nwm else float(b2_bias),
            b2_is_nwm=eff_b2_nwm,
        )

    w_cond, wv_cond, lw_cond, c_stats = _condition_worlds_on_truth_mask(
        w_raw,
        wv_raw,
        phys_raw,
        base_lw,
        w_true_c,
        phys_true_c,
        sl_mask,
        mode,
        w_true_valid=wtv_c,
    )
    if use_cube:
        w_o, wv_o, wt_o, _ = rt.cube_compress_two_stage_packed_np(
            w_cond,
            wv_cond,
            lw_cond,
            phys_raw,
            tok_c,
            k_w,
            seed_c,
            temp=1.0,
            shortlist_tile_faces=shortlist_tile_faces,
            cand_tile_mask=ctm,
            shortlist_has_non_discard=shortlist_has_non_discard,
            rank_cap_mode=use_rank_cube,
            use_action_diff_features=use_rank_cube,
            payoff=payoff,
            residual_cv_ctx_out=residual_cv_ctx,
        )
        return w_o, wv_o, wt_o, c_stats
    threat_keys = rt.compute_world_threat_keys_np(
        w_cond,
        tok_c,
        phys=phys_raw if (use_ic and mod.infonce_use_physics) else None,
        cand_tile_mask=ctm,
    )
    r_seed = seed_c ^ 0xA0761D6478BD642F
    rmeta_so: dict[str, np.ndarray] | None = {} if residual_cv_ctx is not None else None
    w_o, wv_o, _ = rt.infonce_systematic_resample_np(
        w_cond,
        wv_cond,
        lw_cond,
        k_w,
        1.0,
        r_seed,
        sort_keys=threat_keys,
        resample_meta_out=rmeta_so,
    )
    if residual_cv_ctx is not None and rmeta_so is not None:
        from hydra3_v8.balanced_compress import compute_per_action_settlement_control_np

        sl_f = rt._resolve_shortlist_faces_np(len(sb_c), shortlist_tile_faces, ctm)
        ctrl_a = compute_per_action_settlement_control_np(phys_raw, tok_c, sl_f, payoff=payoff)
        rt._populate_residual_cv_ctx_np(
            residual_cv_ctx,
            rmeta_so["p_norm"],
            rmeta_so["has_valid"],
            ctrl_a,
            rmeta_so["chosen_idx"],
            sl_f,
        )
    return w_o, wv_o, wv_o.astype(np.float64), c_stats
