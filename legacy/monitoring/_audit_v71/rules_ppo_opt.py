"""Stage-2 RL / BC optimization, KL, rollout mismatch, weight, FP8, and G1 audit rules (1-9)."""

from __future__ import annotations

import statistics
from typing import Any

from .io_metrics import (
    AuditContext,
    _as_float,
    _as_int,
    _compute_enc_r2_derived,
    _dynamic_score3_ref,
    _gen_of,
    _select_g1_metrics,
    agg,
    fmt,
    gval,
)


def check_opt_and_diag(ctx: AuditContext) -> None:
    """Evaluate audit rules 1-9 (nonfinite, policy surrogate, KL, mismatch, weights, FP8, G1)."""
    d = ctx.d
    all_gens = ctx.all_gens
    ppo = ctx.ppo
    lok = ctx.lok
    w10 = ctx.w10
    ago25 = ctx.ago25
    start = ctx.start
    precision = ctx.precision
    is_ppo = ctx.is_ppo
    is_exact_prec = ctx.is_exact_prec
    is_bf16_prec = ctx.is_bf16_prec
    stage1_baselines = ctx.stage1_baselines
    lat_gen = ctx.lat_gen
    in_phase_a = ctx.in_phase_a
    in_phase_b = ctx.in_phase_b
    red = ctx.red
    yellow = ctx.yellow
    metrics = ctx.metrics

    # 1. Nonfinite skips, archive overflow & general optimization stability
    nf_sum = sum(int(gval(r, "nonfinite_skips", "skips") or 0) for r in all_gens) + sum(
        int(gval(r, "nonfinite_skips", "skips") or 0) for r in d["bc_chunks"]
    )
    if d["bc_done"]:
        nf_sum = max(nf_sum, int(gval(d["bc_done"], "nonfinite_skips", "skips") or 0))
    metrics["nonfinite_skips_total"] = nf_sum
    if nf_sum > 0:
        red.append(f"nonfinite_skips={nf_sum}")

    arch_ovf_sum = sum(
        int(gval(r, "archive_overflow", "archive_overflows", "replay_archive_overflow") or 0)
        for r in all_gens
    )
    metrics["archive_overflow_total"] = arch_ovf_sum
    if arch_ovf_sum > 0:
        red.append(f"ARCHIVE_OVERFLOW: archive_overflow={arch_ovf_sum}(>0)")

    if lok:
        gclip = _as_float(gval(lok, "grad_clip_frac"))
        if gclip is not None:
            if gclip > 0.10:
                red.append(f"grad_clip_frac={gclip:.4f}(>0.10)")
            elif gclip > 0.05:
                yellow.append(f"grad_clip_frac={gclip:.4f}(>0.05)")

        cfrac = _as_float(gval(lok, "clip_fraction"))
        if cfrac is not None:
            if cfrac > 0.06:
                red.append(f"clip_fraction={cfrac:.4f}(>0.06)")
            elif cfrac > 0.05:
                yellow.append(f"clip_fraction={cfrac:.4f}(>0.05)")
        else:
            cfrac_v2 = _as_float(gval(lok, "clip_frac"))
            if cfrac_v2 is not None:
                if cfrac_v2 > 0.35:
                    red.append(f"CLIP_FRAC_HIGH: clip_frac={cfrac_v2:.4f}(>0.35)")
                elif cfrac_v2 > 0.20:
                    yellow.append(f"CLIP_FRAC_HIGH: clip_frac={cfrac_v2:.4f}(>0.20)")

        dual_cfrac = _as_float(gval(lok, "dual_clip_frac", "dual_clip_fraction"))
        if dual_cfrac is not None:
            if dual_cfrac > 0.15:
                red.append(f"DUAL_CLIP_FRAC_HIGH: dual_clip_frac={dual_cfrac:.4f}(>0.15)")
            elif dual_cfrac > 0.05:
                yellow.append(f"DUAL_CLIP_FRAC_HIGH: dual_clip_frac={dual_cfrac:.4f}(>0.05)")

        rmax = _as_float(gval(lok, "ratio_max"))
        if rmax is not None:
            if rmax > 25.0 or (rmax > 5.0 and (cfrac is None or cfrac > 0.005)):
                red.append(f"ratio_max={rmax:.3f}(>5.0)")
            elif rmax > 10.0:
                yellow.append(
                    f"ratio_max_outlier={rmax:.3f}(>10.0,clip_fraction={fmt(cfrac, '.5f')}<=0.005)"
                )
            elif rmax > 3.5 and (cfrac is None or cfrac > 0.002):
                yellow.append(f"ratio_max={rmax:.3f}(>3.5)")

        rmin = _as_float(gval(lok, "ratio_min"))
        if rmin is not None:
            if rmin < 0.001 or (rmin < 0.05 and (cfrac is None or cfrac > 0.005)):
                red.append(f"ratio_min={rmin:.3f}(<0.05)")
            elif rmin < 0.25 and (cfrac is None or cfrac > 0.002):
                yellow.append(f"ratio_min={rmin:.3f}(<0.25)")

    # 2. Policy surrogate w10(policy_loss) (excluding critic_only)
    w10_pi = agg(w10, "policy_loss") if len(w10) >= 3 else None
    pi_vals = [v for r in w10 if (v := _as_float(gval(r, "policy_loss"))) is not None]
    pi_pos_frac = (sum(1 for v in pi_vals if v >= 0.0) / len(pi_vals)) if pi_vals else None
    metrics["w10_policy_loss"] = w10_pi
    metrics["w10_policy_loss_pos_frac"] = pi_pos_frac
    ppo_epochs = _as_int(start.get("epochs")) or 1
    if w10_pi is not None:
        if ppo_epochs > 1:
            if w10_pi >= 0.0:
                red.append(
                    f"w10_policy_loss={w10_pi:+.6f}(>=0.0,pos_frac={fmt(pi_pos_frac, '.2f')})"
                )
            elif w10_pi > -0.0001:
                yellow.append(f"w10_policy_loss={w10_pi:+.6f}(>-0.0001,near_zero)")
        else:
            # 1-epoch PPO with CRN-centered / VRPO advantages at fine-tune LR (~4e-6) has tiny
            # expectation (~-5e-5) and sample std ~6e-4 (w10 SE ~1.9e-4), so +2.5e-4 is only 1.3σ.
            # Require >=5σ sustained positive surrogate (>1.0e-3 at >=80% pos, or >2.0e-3) for RED.
            if w10_pi > 0.0020 or (w10_pi >= 0.0010 and (pi_pos_frac or 0.0) >= 0.80):
                red.append(f"w10_policy_loss={w10_pi:+.6f}(pos_frac={fmt(pi_pos_frac, '.2f')},1ep)")
            elif w10_pi >= 0.0006 and (pi_pos_frac or 0.0) >= 0.70:
                yellow.append(
                    f"w10_policy_loss={w10_pi:+.6f}(pos_frac={fmt(pi_pos_frac, '.2f')},1ep)"
                )

    # 3. KL stagnation / retreat slope_25g(anchor_kl_rev) at ANY KL level
    latest_eval = d["evals"][-1] if d["evals"] else None
    eval_drk = _as_float(latest_eval.get("rank_delta")) if latest_eval else None
    w10_kl_rev = agg(w10, "anchor_kl_rev", "exact_anchor_kl")
    ago25_kl_rev = agg(ago25, "anchor_kl_rev", "exact_anchor_kl")
    delta_25g = (
        (w10_kl_rev - ago25_kl_rev)
        if (w10_kl_rev is not None and ago25_kl_rev is not None)
        else None
    )
    metrics["w10_anchor_kl_rev"] = w10_kl_rev
    metrics["ago25_anchor_kl_rev"] = ago25_kl_rev
    metrics["kl_delta_25g"] = delta_25g

    # Also track direct 25-gen point-to-point delta in case retreat occurs quickly at the tail.
    kl_point_delta_25g = None
    if len(ppo) >= 26:
        k_now = _as_float(gval(ppo[-1], "anchor_kl_rev", "exact_anchor_kl"))
        k_prev = _as_float(gval(ppo[-26], "anchor_kl_rev", "exact_anchor_kl"))
        if k_now is not None and k_prev is not None:
            kl_point_delta_25g = k_now - k_prev
    metrics["kl_point_delta_25g"] = kl_point_delta_25g

    lat_gen = _as_int(lok.get("generation")) if lok else None
    if lat_gen is not None and lat_gen >= 50 and delta_25g is not None:
        eff_retreat = (
            min(delta_25g, kl_point_delta_25g) if kl_point_delta_25g is not None else delta_25g
        )
        m_rks_early = [
            (_gen_of(e) or 0, rk)
            for e in d["mortal_evals"]
            if (rk := _as_float(e.get("mean_rank"))) is not None
        ]
        m_g0_early = next((rk for g, rk in m_rks_early if g == 0), None)
        m_lat_early = m_rks_early[-1][1] if m_rks_early else None
        strong_mortal_win = m_lat_early is not None and (
            (m_g0_early is not None and (m_g0_early - m_lat_early) >= 0.035)
            or (m_g0_early is not None and m_g0_early < 2.45 and m_lat_early <= 2.44)
        )
        not_strong_win = ((eval_drk is None) or (eval_drk > -0.04)) and (not strong_mortal_win)
        retreat_red_thr = -0.002 if (w10_kl_rev is not None and w10_kl_rev < 0.030) else -0.005
        if eff_retreat < retreat_red_thr and not_strong_win:
            red.append(
                f"kl_retreat(w10={w10_kl_rev:.5f},ago25={ago25_kl_rev:.5f},d25={delta_25g:+.5f},pt25={fmt(kl_point_delta_25g, '+.5f')},eval_dRk={fmt(eval_drk, '+.4f')})"
            )
        elif abs(delta_25g) < 0.001 and (w10_kl_rev is not None and w10_kl_rev < 0.025):
            yellow.append(
                f"kl_stagnant(w10={w10_kl_rev:.5f},ago25={ago25_kl_rev:.5f},d25={delta_25g:+.5f})"
            )
        elif delta_25g < -0.002 and not_strong_win:
            yellow.append(
                f"kl_retreat_mild(w10={w10_kl_rev:.5f},ago25={ago25_kl_rev:.5f},d25={delta_25g:+.5f},eval_dRk={fmt(eval_drk, '+.4f')})"
            )

    if (
        lat_gen is not None
        and lat_gen >= 150
        and w10_kl_rev is not None
        and w10_kl_rev < 0.012
        and latest_eval is not None
        and (_as_float(latest_eval.get("candidate_mean_rank")) or 0.0) >= 2.48
    ):
        yellow.append(
            f"over_tethered(g{lat_gen},kl={w10_kl_rev:.5f}<0.012,eval_rk={float(latest_eval['candidate_mean_rank']):.4f}>=2.48)"
        )

    # 4. Phase-aware KL bounds (rev, fwd, jsd, rev_gt05, ema)
    kl_rev = _as_float(gval(lok, "anchor_kl_rev", "exact_anchor_kl"))
    kl_fwd = _as_float(gval(lok, "anchor_kl_fwd"))
    kl_jsd = _as_float(gval(lok, "anchor_kl_jsd"))
    kl_gt05 = _as_float(gval(lok, "anchor_kl_rev_gt05", "exact_anchor_kl_gt05"))
    ema_kl = _as_float(gval(lok, "exact_ema_kl", "ema_kl"))
    pa_kl_gens = _as_int(start.get("phase_a_gens")) or 150
    pb_kl_gens = _as_int(start.get("phase_b_gens")) or 200
    in_phase_a = (lat_gen is None) or (lat_gen < pa_kl_gens)
    in_phase_b = (not in_phase_a) and (lat_gen < pa_kl_gens + pb_kl_gens)
    metrics["kl_latest"] = {
        "rev": kl_rev,
        "fwd": kl_fwd,
        "jsd": kl_jsd,
        "rev_gt05": kl_gt05,
        "ema": ema_kl,
        "phase": "A" if in_phase_a else ("B" if in_phase_b else "C"),
    }
    if kl_rev is not None:
        kl_rev_red = 0.080 if in_phase_a else (0.145 if in_phase_b else 0.165)
        kl_rev_yel = 0.055 if in_phase_a else (0.095 if in_phase_b else 0.115)
        if kl_rev > kl_rev_red:
            red.append(f"anchor_kl_rev={kl_rev:.5f}(>{kl_rev_red:.3f})")
        elif kl_rev > kl_rev_yel:
            yellow.append(f"anchor_kl_rev={kl_rev:.5f}(>{kl_rev_yel:.3f})")
    kl_jsd_red = 0.030 if in_phase_a else (0.042 if in_phase_b else 0.052)
    if kl_jsd is not None and kl_jsd > kl_jsd_red:
        red.append(f"anchor_kl_jsd={kl_jsd:.5f}(>{kl_jsd_red:.3f})")
    # In v7.1 (hydra3_cpp/cuda/v71/rl/rl_loss.cu:258), exact_anchor_kl_gt05 counts
    # states with kl_bc > 0.05 nats (~4.4x-4.8x anchor_kl_rev). Scale by 3-phase curriculum
    # and apply 3-gen median + corroboration guard in Phase B/C when anchor_kl_rev is calm.
    if kl_gt05 is not None:
        kl_gt05_red = 0.25 if in_phase_a else (0.48 if in_phase_b else 0.56)
        kl_gt05_yel = 0.18 if in_phase_a else (0.35 if in_phase_b else 0.42)
        gt05_recent = [
            v
            for r in ppo[-3:]
            if (v := _as_float(gval(r, "anchor_kl_rev_gt05", "exact_anchor_kl_gt05"))) is not None
        ]
        kl_gt05_eval = (
            statistics.median(gt05_recent) if (not in_phase_a and gt05_recent) else kl_gt05
        )
        # Corroborate Phase B/C yellow against latest val_top1_drop if available.
        val_drop_corrob: float | None = None
        if d["vals"]:
            _lv = d["vals"][-1]
            _v0 = d["vals"][0] if (_gen_of(d["vals"][0]) == 0) else None
            _bt1 = (
                (stage1_baselines or {}).get("val_top1")
                or (_as_float(_v0.get("val_top1")) if _v0 else None)
                or _as_float(start.get("stage1_val_top1"))
            )
            _vt1 = _as_float(_lv.get("val_top1"))
            if _vt1 is not None and _bt1 is not None and (_gen_of(_lv) or 0) > 0:
                val_drop_corrob = _bt1 - _vt1
        if kl_gt05 > kl_gt05_red:
            red.append(f"anchor_kl_rev_gt0p05={kl_gt05:.5f}(>{kl_gt05_red:.2f})")
        elif kl_gt05_eval > kl_gt05_yel:
            calm_bc = (
                (not in_phase_a)
                and (kl_rev is not None and kl_rev <= 0.075)
                and (val_drop_corrob is None or val_drop_corrob < 0.020)
            )
            if not calm_bc:
                yellow.append(f"anchor_kl_rev_gt0p05={kl_gt05_eval:.5f}(>{kl_gt05_yel:.2f})")
    if kl_fwd is not None and kl_rev is not None and kl_rev > 0.03 and (kl_fwd / kl_rev) > 3.5:
        yellow.append(f"anchor_kl_fwd_to_rev={kl_fwd / kl_rev:.2f}(>3.5)")
    if ema_kl is not None:
        if ema_kl > 0.018:
            red.append(f"EMA_KL_SPIKE: exact_ema_kl={ema_kl:.5f}(>0.018)")
        elif ema_kl > 0.008:
            yellow.append(f"EMA_KL_SPIKE: exact_ema_kl={ema_kl:.5f}(>0.008)")

    # 5. Rollout-trainer mismatch (precision-aware)
    ep0_kl = _as_float(gval(lok, "ep0_pre_opt_kl", "ep0_init_kl"))
    ep0_max_dlogp = _as_float(gval(lok, "ep0_pre_opt_max_abs_dlogp"))
    ep0_kl_w10_max = agg(w10, "ep0_pre_opt_kl", "ep0_init_kl", mode="max")
    metrics["ep0_pre_opt_kl"] = ep0_kl
    metrics["ep0_pre_opt_kl_w10_max"] = ep0_kl_w10_max
    metrics["ep0_pre_opt_max_abs_dlogp"] = ep0_max_dlogp
    ep0_check = ep0_kl_w10_max if ep0_kl_w10_max is not None else ep0_kl
    if ep0_check is not None:
        if is_exact_prec:
            if ep0_check >= 1e-5:
                red.append(f"ep0_pre_opt_kl={ep0_check:.2e}(>=1e-5 in {precision})")
            elif ep0_check > 1e-6:
                yellow.append(f"ep0_pre_opt_kl={ep0_check:.2e}(>1e-6 in {precision})")
        else:
            if ep0_check > 0.005:
                red.append(f"ep0_pre_opt_kl={ep0_check:.5f}(>0.005 in {precision or 'lowp'})")
            elif ep0_check > 0.002:
                yellow.append(f"ep0_pre_opt_kl={ep0_check:.5f}(>0.002 in {precision or 'lowp'})")
    if ep0_max_dlogp is not None:
        if is_exact_prec:
            if ep0_max_dlogp > 0.05:
                red.append(f"ep0_pre_opt_max_abs_dlogp={ep0_max_dlogp:.4f}(>0.05 in {precision})")
            elif ep0_max_dlogp > 0.01:
                yellow.append(
                    f"ep0_pre_opt_max_abs_dlogp={ep0_max_dlogp:.4f}(>0.01 in {precision})"
                )
        else:
            if ep0_max_dlogp > 0.75:
                red.append(f"ep0_pre_opt_max_abs_dlogp={ep0_max_dlogp:.4f}(>0.75)")
            elif ep0_max_dlogp > 0.25:
                yellow.append(f"ep0_pre_opt_max_abs_dlogp={ep0_max_dlogp:.4f}(>0.25)")

    # 6. Weight diagnostics: Encoder Brownian Walk, score_net Limit Cycle, Dynamic score3, LN gamma, BF16 flip
    wdiags = d["wdiags"]
    wd = wdiags[-1] if wdiags else None
    score3_ref = _dynamic_score3_ref(d)
    enc_r2_derived = _compute_enc_r2_derived(wdiags)
    metrics["score3_ref_dynamic"] = score3_ref
    metrics["enc_r2_derived"] = enc_r2_derived

    if wd is not None:
        has_prev_win = len(wdiags) >= 2
        enc_cos = _as_float(gval(wd, "enc_win_cos"))
        enc_r2_4 = _as_float(gval(wd, "enc_win_r2_4"))
        enc_l2_snr = _as_float(gval(wd, "enc_l2_snr")) or _as_float(gval(lok, "enc_l2_snr"))
        enc_drift = _as_float(gval(wd, "enc_rel_drift"))
        eff_r2 = enc_r2_4 if enc_r2_4 is not None else enc_r2_derived

        metrics["weight_diag_latest"] = {
            "gen": _as_int(wd.get("generation")),
            "enc_win_cos": enc_cos,
            "enc_win_r2_4": enc_r2_4,
            "enc_r2_derived": enc_r2_derived,
            "enc_l2_snr": enc_l2_snr,
            "enc_rel_drift": enc_drift,
            "score_net_win_cos": _as_float(gval(wd, "score_net_win_cos")),
            "score_net_win_r2_4": _as_float(gval(wd, "score_net_win_r2_4")),
            "score3_w_norm": _as_float(gval(wd, "score3_w_norm")),
        }

        if has_prev_win and ppo:
            # First PPO gen after warmup or resume initializes the sliding window with
            # cos=0.0 and l2_snr=1.0 (single step, no previous direction vector yet).
            is_reset_win = (
                enc_cos is not None
                and abs(enc_cos) < 1e-9
                and (enc_l2_snr is None or abs(enc_l2_snr - 1.0) < 1e-6)
            )
            if not is_reset_win:
                is_brownian_red = (
                    enc_cos is not None
                    and enc_cos < 0.05
                    and (
                        (enc_r2_4 is not None and enc_r2_4 < 1.3)
                        or (enc_l2_snr is not None and enc_l2_snr < 0.25)
                        or (
                            enc_r2_4 is None
                            and enc_l2_snr is None
                            and enc_r2_derived is not None
                            and enc_r2_derived < 1.3
                        )
                    )
                )
                if is_brownian_red:
                    red.append(
                        f"enc_brownian_walk(cos={enc_cos:+.4f},r2={fmt(eff_r2, '.3f')},l2_snr={fmt(enc_l2_snr, '.3f')})"
                    )
                elif (enc_cos is not None and enc_cos < 0.10) or (
                    enc_l2_snr is not None and enc_l2_snr < 0.28
                ):
                    yellow.append(
                        f"enc_low_coherence(cos={fmt(enc_cos, '+.4f')},r2={fmt(eff_r2, '.3f')},l2_snr={fmt(enc_l2_snr, '.3f')})"
                    )

            snet_cos = _as_float(gval(wd, "score_net_win_cos"))
            snet_r2_4 = _as_float(gval(wd, "score_net_win_r2_4"))
            prev_snet_cos = _as_float(gval(wdiags[-2], "score_net_win_cos"))
            if (snet_cos is not None and snet_cos < -0.50) or (
                snet_r2_4 is not None and snet_r2_4 < 0.50
            ):
                red.append(
                    f"score_net_limit_cycle(cos={fmt(snet_cos, '+.4f')},r2_4={fmt(snet_r2_4, '.3f')})"
                )
            elif (
                (snet_cos is not None and snet_cos < -0.35)
                or (
                    snet_cos is not None
                    and prev_snet_cos is not None
                    and snet_cos < -0.25
                    and prev_snet_cos < -0.25
                )
                or (snet_r2_4 is not None and snet_r2_4 < 0.70)
            ):
                yellow.append(
                    f"score_net_oscillation(cos={fmt(snet_cos, '+.4f')},r2_4={fmt(snet_r2_4, '.3f')})"
                )

        s3 = _as_float(gval(wd, "score3_w_norm"))
        if s3 is not None and score3_ref is not None and score3_ref > 1e-6:
            s3_rel = (s3 - score3_ref) / score3_ref
            if abs(s3_rel) > 0.10:
                red.append(
                    f"score3_w_norm={s3:.4f}(drift={s3_rel * 100:+.2f}% vs init {score3_ref:.4f})"
                )
            elif abs(s3_rel) > 0.05:
                yellow.append(
                    f"score3_w_norm={s3:.4f}(drift={s3_rel * 100:+.2f}% vs init {score3_ref:.4f})"
                )

        # BF16 weight-flip rate stall detector
        flip_enc = _as_float(gval(wd, "bf16_flip_frac_enc", "step_bf16_flip_frac_enc"))
        eff_lr = _as_float(gval(lok, "eff_lr"))
        if (
            flip_enc is not None
            and is_bf16_prec
            and (eff_lr is None or eff_lr > 0.0)
            and flip_enc < 0.001
        ):
            yellow.append(f"bf16_flip_frac_enc={flip_enc:.6f}(<0.001,ULP_stall)")

    # LayerNorm gamma bounds (scanned from wdiag, latest ppo_val_bc, or latest bc_val)
    ln_src: dict[str, Any] | None = None
    for cand_ln in (
        wd,
        d["vals"][-1] if d["vals"] else None,
        d["bc_vals"][-1] if d["bc_vals"] else None,
    ):
        if cand_ln is not None and (
            _as_float(gval(cand_ln, "ln_gamma_min")) is not None
            or _as_float(gval(cand_ln, "ln_gamma_max")) is not None
        ):
            ln_src = cand_ln
            break
    if ln_src is not None:
        ln_min = _as_float(gval(ln_src, "ln_gamma_min"))
        ln_max = _as_float(gval(ln_src, "ln_gamma_max"))
        ln_neg = _as_int(gval(ln_src, "ln_gamma_neg_count"))
        if ln_neg is not None and ln_neg > 0:
            red.append(f"ln_gamma_neg_count={ln_neg}(>0)")
        if ln_min is not None:
            # Decoupled norm weight decay can shrink an unused channel near 0 (-0.001);
            # only real sign-inversion collapse (< -0.25) is RED.
            if ln_min < -0.25:
                red.append(f"ln_gamma_min={ln_min:.4f}(<-0.25)")
            elif ln_min < -0.05:
                yellow.append(f"ln_gamma_min={ln_min:.4f}(<-0.05)")
        if ln_max is not None:
            if ln_max > 8.0:
                red.append(f"ln_gamma_max={ln_max:.4f}(>8.0)")
            elif ln_max > 5.0:
                yellow.append(f"ln_gamma_max={ln_max:.4f}(>5.0)")

    # AttnRes query max abs canary (from wdiag, ppo_val_bc, or bc_val)
    aq_val: float | None = None
    for aq_src in (
        wd,
        d["vals"][-1] if d["vals"] else None,
        d["bc_vals"][-1] if d["bc_vals"] else None,
        lok,
    ):
        aq_val = _as_float(gval(aq_src, "attnres_q_max_abs", "attnres_query_norm_max"))
        if aq_val is not None:
            break
    metrics["attnres_q_max_abs"] = aq_val
    if aq_val is not None:
        if aq_val > 18.0:
            red.append(f"ATTNRES_Q_HIGH: attnres_q_max_abs={aq_val:.2f}(>18.0)")
        elif aq_val > 10.0:
            yellow.append(f"ATTNRES_Q_HIGH: attnres_q_max_abs={aq_val:.2f}(>10.0)")

    # 7. Encoder-vs-Head split probe
    probe_rec = d["probes"][-1][1] if d["probes"] else (d["vals"][-1] if d["vals"] else None)
    p_cos = _as_float(gval(probe_rec, "probe_enc_head_logit_cos"))
    p_kl_share = _as_float(gval(probe_rec, "probe_enc_kl_share"))
    enc_drift_cur = _as_float(gval(wd, "enc_rel_drift")) if wd else None
    metrics["probe_latest"] = {"enc_head_logit_cos": p_cos, "enc_kl_share": p_kl_share}
    if p_cos is not None:
        if p_cos < -0.35:
            red.append(f"probe_enc_head_logit_cos={p_cos:+.4f}(<-0.35,head_undoing_enc)")
        elif p_cos < -0.15:
            yellow.append(f"probe_enc_head_logit_cos={p_cos:+.4f}(<-0.15)")
    if (
        enc_drift_cur is not None
        and enc_drift_cur > 0.01
        and p_kl_share is not None
        and p_kl_share < 0.05
    ):
        red.append(
            f"probe_enc_kl_share={p_kl_share:.4f}(<0.05 while enc_rel_drift={enc_drift_cur:.4f}>0.01)"
        )

    # 8. Pre-update FP8 overflow & nonfinite slots
    fp8_rec = d["fp8_list"][-1][1] if d["fp8_list"] else None
    if isinstance(fp8_rec, dict):
        fp8_nf = _as_int(fp8_rec.get("nonfinite_slots"))
        if fp8_nf is not None and fp8_nf > 0:
            red.append(f"fp8.nonfinite_slots={fp8_nf}")
        e5_under = _as_int(fp8_rec.get("e5m2_underflow_slots"))
        if e5_under is not None and e5_under > 0:
            red.append(f"fp8.e5m2_underflow_slots={e5_under}")
        pre_sat = _as_float(fp8_rec.get("e4m3_pre_sat_max"))
        ovf_steps = _as_int(fp8_rec.get("e4m3_overflow_steps"))
        scale_updates = _as_int(fp8_rec.get("scale_updates") or fp8_rec.get("opt_steps_in_gen"))
        if ovf_steps is not None and ovf_steps > 0:
            if scale_updates is not None and scale_updates > 0:
                if ovf_steps > 0.01 * scale_updates:
                    red.append(f"fp8.e4m3_overflow_steps={ovf_steps}/{scale_updates}(>1%)")
                else:
                    yellow.append(f"fp8.e4m3_overflow_steps={ovf_steps}/{scale_updates}")
            else:
                red.append(f"fp8.e4m3_overflow_steps={ovf_steps}(>0)")
        if pre_sat is not None and pre_sat > 1.0:
            yellow.append(f"fp8.e4m3_pre_sat_max={pre_sat:.4f}(>1.0)")
        elif pre_sat is None:
            # Legacy fallback: only alert on saturated slot count (NOT tautological 0.8000 ratio).
            sat_slots = _as_int(fp8_rec.get("e4m3_sat_slots"))
            if sat_slots is not None and sat_slots > 0:
                red.append(f"fp8.e4m3_sat_slots={sat_slots}")

    # 9. G1 gate saturation & dead heads
    if is_ppo:
        g1_candidates: list[dict[str, Any] | None] = [
            d["g1s"][-1][1] if d["g1s"] else None,
            lok if lok else None,
            d["vals"][-1] if d["vals"] else None,
            d["bc_vals"][-1] if d["bc_vals"] else None,
        ]
    else:
        g1_candidates = [
            d["g1s"][-1][1] if d["g1s"] else None,
            d["bc_vals"][-1] if d["bc_vals"] else None,
            d["vals"][-1] if d["vals"] else None,
            lok if lok else None,
        ]
    g1m = _select_g1_metrics(g1_candidates)
    metrics["g1_latest"] = g1m
    # A sparse specialist head with low mean (~0.04) but healthy std (~0.15) is active,
    # not dead; only fire g1_dead_heads RED when variance is also collapsed (or absent).
    if (
        g1m["dead_heads"] is not None
        and g1m["dead_heads"] > 0
        and (g1m["min_head_std"] is None or g1m["min_head_std"] < 0.03)
    ):
        red.append(f"g1_dead_heads={int(g1m['dead_heads'])}(>0)")
    sat_vals = [x for x in (g1m["sat_lt005_max"], g1m["sat_gt095_max"]) if x is not None]
    if sat_vals:
        g1_sat = max(sat_vals)
        if g1_sat > 0.50:
            red.append(f"g1_sat_max={g1_sat:.3f}(>0.50)")
        elif g1_sat > 0.25:
            yellow.append(f"g1_sat_max={g1_sat:.3f}(>0.25)")
    if g1m["min_head_std"] is not None:
        if g1m["min_head_std"] < 0.01:
            red.append(f"g1_min_head_std={g1m['min_head_std']:.4f}(<0.01)")
        elif g1m["min_head_std"] < 0.02:
            yellow.append(f"g1_min_head_std={g1m['min_head_std']:.4f}(<0.02)")
