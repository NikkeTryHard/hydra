"""world_proposal runtime helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as cf_wait
from typing import Any

import numpy as np

from hydra3_v8.joint_dfa_proposal import resolve_proposal_mode, resolve_resampler
from hydra3_v8.runtime.b1_sinkhorn import apply_dep_phys_residual_np, compute_world_threat_keys_np
from hydra3_v8.runtime.common import _twin_collapse_mask_and_logits_np, parse_dep_phys_gamma
from hydra3_v8.runtime.ep_hook import apply_bernoulli_ep_np, sample_raw_proposal_worlds
from hydra3_v8.runtime.infonce_score import (
    infonce_systematic_resample_np,
    score_worlds_infonce_batched,
)
from hydra3_v8.runtime.rank_cube_wire import cube_compress_two_stage_packed_np
from hydra3_v8.runtime.safe_bayes import safebayes_temper_weights_np, score_safebayes_riichi_batched
from hydra3_v8.runtime.shortlist_gate import (
    _populate_residual_cv_ctx_np,
    _resolve_shortlist_faces_np,
)


def same_tile_discard_twin_mask_np(
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
    logits: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return `[B, K]` bool mask of lower-logit same-tile `(DISCARD, TSUMOGIRI)` twins."""
    is_dup, _ = _twin_collapse_mask_and_logits_np(desc_bk, legal_counts, logits, valid_mask)
    return is_dup


def sample_hard_worlds(
    *,
    cfg: Any,
    mext: Any,
    sp: Any,
    telemetry: Any,
    b2_logit_bias: float,
    infonce_score_fn: Callable[..., Any] | None,
    infonce_params: Any,
    infonce_use_physics: bool,
    sharding: Any,
    sb_list: list[bytes],
    tok_h: np.ndarray,
    b1_h: np.ndarray | None,
    b2_h: np.ndarray | None,
    enc_h: Any | None,
    seed_u64: int,
    cand_tile_mask: np.ndarray | None = None,
    snaps_bytes: np.ndarray | None = None,
    snap_mask: np.ndarray | None = None,
    root_actor_fn: Callable[..., dict[str, Any]] | None = None,
    hero_buckets: Sequence[int] = (),
    b2_is_nwm: bool | None = None,
    sb_actor_fn: Callable[..., dict[str, Any]] | None = None,
    phys_exec: ThreadPoolExecutor | None = None,
    shortlist_tile_faces: np.ndarray | None = None,
    enc_indices: np.ndarray | None = None,
    infonce_indexed_fn: Callable[..., Any] | None = None,
    rank_cube_stage2_ctx: dict[str, Any] | None = None,
    payoff: Sequence[float] | np.ndarray | None = None,
    infonce_meta: Mapping[str, str] | None = None,
    residual_cv_ctx: dict[str, Any] | None = None,
    rank_cube_stage0_only: bool = False,
    precomputed_proposal: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]
    | None = None,
    precomputed_phys: np.ndarray | None = None,
    precomputed_sc_ic: np.ndarray | None = None,
    b2_danger_h: np.ndarray | None = None,
    shortlist_has_non_discard: np.ndarray | None = None,
    root_seeds_u64: np.ndarray | None = None,
    root_uids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `[G, K, 4, 37]` opponent worlds via oracle, SWAR b1+b2, SQMC, Cube, SafeBayes, or InfoNCE."""
    g_cnt, k_w = len(sb_list), int(cfg.k_worlds)
    want_residual_cv = residual_cv_ctx is not None
    prop_mode = resolve_proposal_mode(
        getattr(cfg, "proposal_mode", ""), bool(getattr(cfg, "constructive_tenpai", False))
    )
    resamp_mode = resolve_resampler(
        getattr(cfg, "resampler", ""), bool(getattr(cfg, "cube_compress", False))
    )
    if (
        prop_mode in ("joint_dfa_lpl", "defensive_mis")
        and float(getattr(cfg, "safebayes_eta", 0.0)) > 0.0
    ):
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    if cfg.oracle_belief:
        if residual_cv_ctx is not None:
            residual_cv_ctx.clear()
        tw = mext.extract_true_worlds_batch(sb_list)
        wt = np.asarray(tw["worlds_4x37"], dtype=np.uint8)
        wvt = np.asarray(tw["world_valid"], dtype=np.uint8)
        wt4 = wt[:, None] if wt.ndim == 3 else wt
        wvt2 = wvt[:, None] if wvt.ndim == 1 else wvt
        w_o = np.ascontiguousarray(np.broadcast_to(wt4, (g_cnt, k_w, 4, 37)).copy())
        wv_o = np.ascontiguousarray(np.broadcast_to(wvt2, (g_cnt, k_w)).copy())
        return w_o, wv_o, wv_o.astype(np.float64)

    use_ic = (
        (infonce_score_fn is not None or infonce_indexed_fn is not None)
        and infonce_params is not None
        and enc_h is not None
    )
    use_cube = resamp_mode in ("box_split_cube", "rank_cube")
    use_rank_cube = resamp_mode == "rank_cube"
    use_sqmc_s0 = (not use_ic) and bool(getattr(cfg, "sqmc_stage0", False))
    k_sample = (
        max(int(cfg.k_prop), k_w)
        if use_cube
        else (int(cfg.k_prop) if (use_ic or use_sqmc_s0) else k_w)
    )
    if precomputed_proposal is not None:
        sw, w_raw, wv_raw, seq_lw = precomputed_proposal
    else:
        sw, w_raw, wv_raw, seq_lw = sample_raw_proposal_worlds(
            cfg=cfg,
            mext=mext,
            sp=sp,
            telemetry=telemetry,
            b2_logit_bias=b2_logit_bias,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            seed_u64=seed_u64,
            use_ic=use_ic,
            k_sample=k_sample,
            cand_tile_mask=cand_tile_mask,
            shortlist_tile_faces=shortlist_tile_faces,
            root_actor_fn=root_actor_fn,
            b2_is_nwm=b2_is_nwm,
            infonce_meta=infonce_meta,
            root_seeds_u64=root_seeds_u64,
        )

    sb_eta = float(getattr(cfg, "safebayes_eta", 0.0))
    dep_gamma = parse_dep_phys_gamma(getattr(cfg, "dep_phys_gamma", ()))
    has_dep_gamma = len(dep_gamma) == 6 and any(x != 0.0 for x in dep_gamma)
    bep_tau = float(getattr(cfg, "bernoulli_ep_tau", 0.0))
    bep_eta = float(getattr(cfg, "bernoulli_ep_eta", 0.70))
    bep_ten = bool(getattr(cfg, "bernoulli_ep_include_tenpai", False))
    eff_b2_is_nwm = (
        bool(getattr(root_actor_fn, "b2_is_nwm", False)) if b2_is_nwm is None else bool(b2_is_nwm)
    )
    use_bep = bep_tau > 0.0
    eff_sb_actor = root_actor_fn if sb_actor_fn is None else sb_actor_fn
    sb_res: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None
    want_overlap_phys = bool(
        precomputed_phys is None
        and (
            (use_ic and infonce_use_physics)
            or has_dep_gamma
            or use_bep
            or use_cube
            or want_residual_cv
        )
    )
    phys_fut: Future[Any] | None = None
    local_phys_exec: ThreadPoolExecutor | None = None

    def _fill_cv_from_meta(
        phys_arr: np.ndarray,
        p_norm_arr: np.ndarray,
        has_mass_arr: np.ndarray,
        sel_idx_arr: np.ndarray,
    ) -> None:
        assert residual_cv_ctx is not None
        from hydra3_v8.balanced_compress import compute_per_action_settlement_control_np

        sl_f = _resolve_shortlist_faces_np(g_cnt, shortlist_tile_faces, cand_tile_mask)
        ctrl_a = compute_per_action_settlement_control_np(phys_arr, tok_h, sl_f, payoff=payoff)
        _populate_residual_cv_ctx_np(
            residual_cv_ctx, p_norm_arr, has_mass_arr, ctrl_a, sel_idx_arr, sl_f
        )

    def _fill_cv_identity(phys_arr: np.ndarray, weights_arr: np.ndarray) -> None:
        wt_f64 = np.asarray(weights_arr, dtype=np.float64)
        w_sum = np.sum(wt_f64, axis=1)
        hm = w_sum > 0.0
        p_n = np.where(hm[:, None], wt_f64 / np.maximum(w_sum[:, None], 1.0e-300), 0.0)
        id_idx = np.broadcast_to(np.arange(k_sample, dtype=np.int32)[None, :], (g_cnt, k_sample))
        _fill_cv_from_meta(phys_arr, p_n, hm, id_idx)

    def _launch_phys_after_sb_encode() -> None:
        nonlocal phys_fut, local_phys_exec
        if (not want_overlap_phys) or phys_fut is not None:
            return
        ex = phys_exec
        if ex is None:
            local_phys_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v8-phys")
            ex = local_phys_exec
        phys_fut = ex.submit(mext.compute_world_physics_batch, sp, sb_list, w_raw, wv_raw, True)

    def _apply_bep(lw_arr: np.ndarray, t_val: float = 1.0) -> np.ndarray:
        return apply_bernoulli_ep_np(
            lw_arr,
            wv_raw,
            phys,
            b2_danger_h,
            _resolve_shortlist_faces_np(g_cnt, shortlist_tile_faces, cand_tile_mask),
            tau=bep_tau,
            eta_ess=bep_eta,
            temp=t_val,
            telemetry=telemetry,
            include_tenpai=bep_ten,
            b2_tenpai_h=b2_h if bep_ten else None,
            b2_logit_bias=0.0 if eff_b2_is_nwm else float(b2_logit_bias),
            b2_is_nwm=eff_b2_is_nwm,
        )

    phys: np.ndarray | None = precomputed_phys
    try:
        if (
            sb_eta > 0.0
            and snaps_bytes is not None
            and snap_mask is not None
            and bool(np.any(snap_mask))
            and eff_sb_actor is not None
        ):
            sb_res = score_safebayes_riichi_batched(
                mext=mext,
                sp=sp,
                sb_list=sb_list,
                snaps_bytes=snaps_bytes,
                worlds_4x37=w_raw,
                world_valid=wv_raw,
                seed=seed_u64,
                root_actor_fn=eff_sb_actor,
                hero_buckets=hero_buckets,
                sharding=sharding,
                eps=float(getattr(cfg, "safebayes_eps", 1.0e-4)),
                on_after_encode=_launch_phys_after_sb_encode if want_overlap_phys else None,
            )
            telemetry.safebayes_invalid_cidx += int(sb_res[3])
        if phys_fut is not None:
            phys = np.ascontiguousarray(phys_fut.result(), dtype=np.uint32)
            phys_fut = None
    finally:
        if phys_fut is not None:
            cf_wait((phys_fut,))
        if local_phys_exec is not None:
            local_phys_exec.shutdown(wait=True)

    if use_ic:
        if (
            infonce_use_physics or has_dep_gamma or use_bep or use_cube or want_residual_cv
        ) and phys is None:
            raw_p = mext.compute_world_physics_batch(sp, sb_list, w_raw, wv_raw, True)
            phys = np.ascontiguousarray(raw_p, dtype=np.uint32)
        assert (infonce_score_fn is not None or infonce_indexed_fn is not None) and (
            infonce_params is not None
        )
        phys_ic = phys if infonce_use_physics else None
        if precomputed_sc_ic is not None:
            sc_ic = precomputed_sc_ic
        else:
            sc_ic = score_worlds_infonce_batched(
                infonce_score_fn,
                infonce_params,
                enc_h,
                w_raw,
                phys_ic,
                use_physics=infonce_use_physics,
                sharding=sharding,
                enc_indices=enc_indices,
                infonce_indexed_fn=infonce_indexed_fn,
            )
        if sb_res is not None and bool(np.any(sb_res[1])):
            log_l_sum, hrm, _, _ = sb_res
            base_lw = np.asarray(sc_ic, dtype=np.float64) / max(float(cfg.infonce_temp), 1.0e-6)
            log_w_out, _, sb_eta_eff, sb_ess = safebayes_temper_weights_np(
                base_lw,
                log_l_sum,
                wv_raw,
                hrm,
                sb_eta,
                float(getattr(cfg, "safebayes_ess_floor", 0.25)),
                target_k_worlds=k_w,
            )
            hrm_b = hrm > 0
            telemetry.safebayes_riichi_roots += int(np.sum(hrm_b))
            telemetry.safebayes_ess_ratio_sum += float(np.sum(sb_ess[hrm_b]))
            telemetry.safebayes_eta_eff_sum += float(np.sum(sb_eta_eff[hrm_b]))
            if has_dep_gamma:
                log_w_out = apply_dep_phys_residual_np(
                    log_w_out, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
                )
            lw_final: np.ndarray = log_w_out
            resamp_temp = 1.0
        elif has_dep_gamma or seq_lw is not None:
            base_lw_ic = np.asarray(sc_ic, dtype=np.float64) / max(float(cfg.infonce_temp), 1.0e-6)
            if seq_lw is not None:
                base_lw_ic = np.where(wv_raw > 0, base_lw_ic + seq_lw, -np.inf)
            lw_final = (
                apply_dep_phys_residual_np(
                    base_lw_ic, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
                )
                if has_dep_gamma
                else base_lw_ic
            )
            resamp_temp = 1.0
        else:
            lw_final = sc_ic
            resamp_temp = float(cfg.infonce_temp)
        if use_bep:
            lw_final = _apply_bep(lw_final, resamp_temp)
            resamp_temp = 1.0

        if use_cube:
            assert phys is not None
            w_o, wv_o, wt_o, ess = cube_compress_two_stage_packed_np(
                w_raw,
                wv_raw,
                lw_final,
                phys,
                tok_h,
                k_w,
                seed_u64,
                temp=resamp_temp,
                shortlist_tile_faces=shortlist_tile_faces,
                cand_tile_mask=cand_tile_mask,
                shortlist_has_non_discard=shortlist_has_non_discard,
                rank_cap_mode=use_rank_cube,
                use_action_diff_features=use_rank_cube,
                payoff=payoff,
                telemetry=telemetry,
                stage2_ctx_out=rank_cube_stage2_ctx if use_rank_cube else None,
                residual_cv_ctx_out=residual_cv_ctx,
                stage0_only=bool(rank_cube_stage0_only and use_rank_cube),
                root_uids=root_uids,
                mext=mext,
            )
            telemetry.infonce_ess_sum += float(np.sum(ess))
            telemetry.infonce_roots += g_cnt
            return w_o, wv_o, wt_o

        threat_keys = compute_world_threat_keys_np(
            w_raw, tok_h, phys=phys_ic, cand_tile_mask=cand_tile_mask
        )
        r_seed = seed_u64 ^ 0xA0761D6478BD642F
        rmeta_ic: dict[str, np.ndarray] | None = {} if want_residual_cv else None
        w_o, wv_o, ess = infonce_systematic_resample_np(
            w_raw,
            wv_raw,
            lw_final,
            k_w,
            resamp_temp,
            r_seed,
            sort_keys=threat_keys,
            resample_meta_out=rmeta_ic,
        )
        if want_residual_cv:
            assert phys is not None and rmeta_ic is not None
            _fill_cv_from_meta(
                phys, rmeta_ic["p_norm"], rmeta_ic["has_valid"], rmeta_ic["chosen_idx"]
            )
        telemetry.infonce_ess_sum += float(np.sum(ess))
        telemetry.infonce_roots += g_cnt
        return w_o, wv_o, wv_o.astype(np.float64)

    if (has_dep_gamma or use_bep or use_cube or want_residual_cv) and phys is None:
        raw_p = mext.compute_world_physics_batch(sp, sb_list, w_raw, wv_raw, True)
        phys = np.ascontiguousarray(raw_p, dtype=np.uint32)

    if prop_mode == "defensive_mis":
        assert seq_lw is not None
        ll = seq_lw
    elif prop_mode == "joint_dfa_lpl":
        ll = seq_lw if seq_lw is not None else np.zeros((g_cnt, k_sample), dtype=np.float64)
    else:
        ll = np.clip(np.asarray(sw["log_lik_delta"], dtype=np.float64), -12.0, 12.0)
    scores_s0 = ll
    if sb_res is not None and bool(np.any(sb_res[1])):
        log_l_sum, hrm, post_pen, _ = sb_res
        hrm_b = hrm > 0
        post_f64 = np.asarray(post_pen, dtype=np.float64)
        base_ll = np.where(hrm_b[:, None], post_f64, ll)
        pre_tR_pen = np.minimum(0.0, np.where(hrm_b[:, None], ll - post_f64, 0.0))
        log_w_out, weights_out, sb_eta_eff, sb_ess = safebayes_temper_weights_np(
            base_ll,
            log_l_sum,
            wv_raw,
            hrm,
            sb_eta,
            float(getattr(cfg, "safebayes_ess_floor", 0.25)),
            target_k_worlds=k_w if (use_sqmc_s0 or use_cube) else 0,
            pre_tR_pen=pre_tR_pen,
        )
        telemetry.safebayes_riichi_roots += int(np.sum(hrm_b))
        telemetry.safebayes_ess_ratio_sum += float(np.sum(sb_ess[hrm_b]))
        telemetry.safebayes_eta_eff_sum += float(np.sum(sb_eta_eff[hrm_b]))
        if (not use_sqmc_s0) and (not use_cube):
            if has_dep_gamma:
                log_w_out = apply_dep_phys_residual_np(
                    log_w_out, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
                )
            if use_bep:
                log_w_out = _apply_bep(log_w_out)
            if has_dep_gamma or use_bep:
                vb = (wv_raw > 0) & np.isfinite(log_w_out)
                mx = np.max(np.where(vb, log_w_out, -1.0e30), axis=-1, keepdims=True)
                ex = np.where(vb, np.exp(np.maximum(log_w_out - mx, -700.0)), 0.0)
                se = np.sum(ex, axis=-1, keepdims=True)
                weights_out = np.where(se > 1.0e-300, ex / np.maximum(se, 1.0e-300), 0.0)
            if want_residual_cv:
                assert phys is not None
                _fill_cv_identity(phys, weights_out)
            return w_raw, wv_raw, weights_out
        scores_s0 = log_w_out

    if use_cube:
        assert phys is not None
        if has_dep_gamma:
            scores_s0 = apply_dep_phys_residual_np(
                scores_s0, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
            )
        if use_bep:
            scores_s0 = _apply_bep(scores_s0)
        w_o, wv_o, wt_o, ess = cube_compress_two_stage_packed_np(
            w_raw,
            wv_raw,
            scores_s0,
            phys,
            tok_h,
            k_w,
            seed_u64,
            temp=1.0,
            shortlist_tile_faces=shortlist_tile_faces,
            cand_tile_mask=cand_tile_mask,
            shortlist_has_non_discard=shortlist_has_non_discard,
            rank_cap_mode=use_rank_cube,
            use_action_diff_features=use_rank_cube,
            payoff=payoff,
            telemetry=telemetry,
            stage2_ctx_out=rank_cube_stage2_ctx if use_rank_cube else None,
            residual_cv_ctx_out=residual_cv_ctx,
            stage0_only=bool(rank_cube_stage0_only and use_rank_cube),
            root_uids=root_uids,
            mext=mext,
        )
        telemetry.infonce_ess_sum += float(np.sum(ess))
        telemetry.infonce_roots += g_cnt
        return w_o, wv_o, wt_o

    if use_sqmc_s0:
        if has_dep_gamma:
            scores_s0 = apply_dep_phys_residual_np(
                scores_s0, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
            )
        if use_bep:
            scores_s0 = _apply_bep(scores_s0)
        threat_keys = compute_world_threat_keys_np(
            w_raw, tok_h, phys=None, cand_tile_mask=cand_tile_mask
        )
        r_seed = seed_u64 ^ 0xA0761D6478BD642F
        rmeta_s0: dict[str, np.ndarray] | None = {} if want_residual_cv else None
        w_o, wv_o, ess = infonce_systematic_resample_np(
            w_raw,
            wv_raw,
            scores_s0,
            k_w,
            1.0,
            r_seed,
            sort_keys=threat_keys,
            resample_meta_out=rmeta_s0,
        )
        if want_residual_cv:
            assert phys is not None and rmeta_s0 is not None
            _fill_cv_from_meta(
                phys, rmeta_s0["p_norm"], rmeta_s0["has_valid"], rmeta_s0["chosen_idx"]
            )
        telemetry.infonce_ess_sum += float(np.sum(ess))
        telemetry.infonce_roots += g_cnt
        return w_o, wv_o, wv_o.astype(np.float64)

    if has_dep_gamma:
        ll = apply_dep_phys_residual_np(
            ll, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
        )
    if use_bep:
        ll = _apply_bep(ll)
    vb = (wv_raw > 0) & np.isfinite(ll)
    mx = np.max(np.where(vb, ll, -1.0e30), axis=-1, keepdims=True)
    wt_plain = np.where(vb, np.exp(np.clip(np.where(vb, ll - mx, -700.0), -700.0, 0.0)), 0.0)
    if want_residual_cv:
        assert phys is not None
        _fill_cv_identity(phys, wt_plain)
    return w_raw, wv_raw, wt_plain
