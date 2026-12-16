"""Combat/eval strength, critic/regime health, data drops, overfit gap & val BC rules (10-14)."""

from __future__ import annotations

import math
import statistics

from .io_metrics import (
    Z_95_TWO_SIDED,
    AuditContext,
    _as_float,
    _as_int,
    _eval_rank_se,
    _extract_combat_deltas,
    _gen_of,
    _is_nonfinite_raw,
    _mean_float_list,
    gval,
)


def check_eval_and_critic(ctx: AuditContext) -> None:
    """Evaluate audit rules 10-14 (combat/eval, critic, data drops, seed overfit, val BC)."""
    d = ctx.d
    all_gens = ctx.all_gens
    ppo = ctx.ppo
    lok = ctx.lok
    start = ctx.start
    is_ppo = ctx.is_ppo
    stage1_baselines = ctx.stage1_baselines
    lat_gen = ctx.lat_gen
    nonzero_evals = ctx.nonzero_evals
    red = ctx.red
    yellow = ctx.yellow
    metrics = ctx.metrics

    # 10. Combat turtle collapse & eval strength on latest non-g0 anchor eval
    nonzero_evals = [e for e in d["evals"] if (_gen_of(e) or 0) > 0]
    ev_lat = (
        nonzero_evals[-1]
        if nonzero_evals
        else (d["eval_v71s"][-1] if (not is_ppo and d["eval_v71s"]) else None)
    )
    if ev_lat is not None:
        dwin, dhj, net_comb = _extract_combat_deltas(ev_lat)
        cand_rk = _as_float(gval(ev_lat, "candidate_mean_rank", "mean_rank"))
        cur_pt10 = _as_float(gval(ev_lat, "delta_pt_10d"))
        pt10_all = [
            v
            for e in d["evals"]
            if (_gen_of(e) or 0) > 0 and (v := _as_float(gval(e, "delta_pt_10d"))) is not None
        ]
        best_pt10 = max(pt10_all) if pt10_all else None
        ev_gen = _gen_of(ev_lat)
        metrics["anchor_eval_latest"] = {
            "gen": ev_gen,
            "rank_delta": _as_float(ev_lat.get("rank_delta")),
            "candidate_mean_rank": cand_rk,
            "delta_pt_10d": cur_pt10,
            "best_delta_pt_10d": best_pt10,
            "d_star_phoenix": _as_float(
                gval(ev_lat, "d_star_phoenix", "stable_rank_phoenix", "d_star")
            ),
            "dWin": dwin,
            "dHoujuu": dhj,
            "dWin_minus_dHoujuu": net_comb,
        }
        prev_ev = nonzero_evals[-2] if (is_ppo and len(nonzero_evals) >= 2) else None
        prev_dwin, _prev_dhj, prev_net = (
            _extract_combat_deltas(prev_ev) if prev_ev is not None else (None, None, None)
        )
        eval_ref_str = str(start.get("eval_ref") or "")
        is_mirror_ref = is_ppo and bool(eval_ref_str) and ("bc_anchor" not in eval_ref_str)
        if dwin is not None:
            # SOTA defensive Riichi play (e.g. Epsilon-Prism vs Mortal: dWin ~ -0.17,
            # dHoujuu ~ -0.26, net +0.09, rank 2.45) legitimately trades marginal wins
            # for much larger deal-in reductions. Against an equal-strength self-mirror
            # (Phase 5A/5B eval_ref != bc_anchor), E[dWin]=E[net]=0 and SE(dWin)~0.048,
            # so use >=3sigma RED / >=2.2sigma YELLOW bounds instead of BC-anchor offsets.
            if is_mirror_ref:
                uncomp_red = (
                    net_comb is None or net_comb < -0.10 or (cand_rk is not None and cand_rk > 2.58)
                )
                uncomp_yel = (
                    net_comb is None or net_comb < -0.05 or (cand_rk is not None and cand_rk > 2.55)
                )
                two_step_dip = prev_dwin is not None and dwin < -0.10 and prev_dwin < -0.10
                if dwin < -0.22 or ((dwin < -0.16 or two_step_dip) and uncomp_red):
                    red.append(f"combat_turtle_collapse(g{ev_gen},dWin={dwin:+.4f})")
                elif dwin < -0.16 or ((dwin < -0.12 or two_step_dip) and uncomp_yel):
                    yellow.append(f"combat_win_dip(g{ev_gen},dWin={dwin:+.4f})")
            else:
                uncomp_red = (
                    net_comb is None or net_comb < -0.02 or (cand_rk is not None and cand_rk > 2.52)
                )
                uncomp_yel = (
                    net_comb is None or net_comb < 0.06 or (cand_rk is not None and cand_rk > 2.48)
                )
                two_step_dip = prev_dwin is not None and dwin < -0.055 and prev_dwin < -0.055
                if dwin < -0.22 or ((dwin < -0.095 or two_step_dip) and uncomp_red):
                    red.append(f"combat_turtle_collapse(g{ev_gen},dWin={dwin:+.4f})")
                elif dwin < -0.14 or ((dwin < -0.085 or two_step_dip) and uncomp_yel):
                    yellow.append(f"combat_win_dip(g{ev_gen},dWin={dwin:+.4f})")
        if net_comb is not None:
            net_red = -0.22 if is_mirror_ref else -0.095
            net_pers_red = -0.11 if is_mirror_ref else -0.045
            net_yel = -0.15 if is_mirror_ref else -0.055
            if net_comb < net_red:
                red.append(
                    f"combat_net_deficit(g{ev_gen},dWin-dHoujuu={net_comb:+.4f}<{net_red:.3f})"
                )
            elif prev_net is not None and net_comb < net_pers_red and prev_net < net_pers_red:
                red.append(
                    f"COMBAT_PERSISTENT_DEFICIT: 2 straight anchor evals dWin-dHoujuu<{net_pers_red:.3f} "
                    f"(prev={prev_net:+.4f},cur={net_comb:+.4f})"
                )
            elif net_comb < net_yel:
                yellow.append(
                    f"combat_net_deficit(g{ev_gen},dWin-dHoujuu={net_comb:+.4f}<{net_yel:.3f})"
                )
        if is_ppo:
            cand_call = _as_float(gval(ev_lat, "cand_call_rate"))
            if cand_call is None:
                cand_call = _mean_float_list(gval(ev_lat, "cand_fuuro_by_round"))
            ref_call = _as_float(gval(ev_lat, "ref_call_rate"))
            if ref_call is None:
                ref_call = _mean_float_list(gval(ev_lat, "ref_fuuro_by_round"))
            if cand_call is not None and ref_call is not None:
                d_call = cand_call - ref_call
                metrics["anchor_eval_latest"]["dCall"] = d_call
                if d_call > 0.038:
                    red.append(
                        f"OVER_CALLING_DRIFT: g{ev_gen} call={cand_call:.4f} vs ref={ref_call:.4f} "
                        f"({d_call:+.4f}>+0.038)"
                    )
                elif d_call > 0.030:
                    yellow.append(
                        f"OVER_CALLING_DRIFT: g{ev_gen} call={cand_call:.4f} vs ref={ref_call:.4f} "
                        f"({d_call:+.4f}>+0.030)"
                    )
        if dhj is not None:
            dhj_red = 0.16 if is_mirror_ref else 0.15
            dhj_yel = 0.11 if is_mirror_ref else 0.08
            if dhj > dhj_red:
                red.append(f"COMBAT_HOUJUU_SPIKE: g{ev_gen} dHoujuu={dhj:+.4f}(>+{dhj_red:.2f})")
            elif dhj > dhj_yel:
                yellow.append(f"COMBAT_HOUJUU_SPIKE: g{ev_gen} dHoujuu={dhj:+.4f}(>+{dhj_yel:.2f})")
        if cand_rk is not None:
            rk_yel = 2.56 if is_mirror_ref else 2.52
            if cand_rk > 2.60:
                red.append(
                    f"EVAL_RANK_REGRESSION: g{ev_gen} candidate_mean_rank={cand_rk:.4f}(>2.60)"
                )
            elif cand_rk > rk_yel:
                yellow.append(
                    f"EVAL_RANK_REGRESSION: g{ev_gen} candidate_mean_rank={cand_rk:.4f}(>{rk_yel:.2f})"
                )
        if cur_pt10 is not None and best_pt10 is not None:
            # Statistically grounded multi-eval peak comparison against noisy 1,024-game
            # tier1_anchor draws (SE ~ 2.75 pt; SE(w3) ~ 1.59 pt) plus external Mortal-v4
            # and tier2_audit cross-check for YELLOW suppression only (never silences RED).
            def _pt10_yellow_ext_ok() -> bool:
                if cur_pt10 <= -11.25 or (net_comb is not None and net_comb < 0.0):
                    return False
                m_pts = [
                    (_gen_of(e) or 0, rk)
                    for e in d["mortal_evals"]
                    if (_gen_of(e) or 0) > 0 and (rk := _as_float(e.get("mean_rank"))) is not None
                ]
                if not m_pts or ev_gen is None:
                    return False
                m_near = min(m_pts, key=lambda x: abs(x[0] - ev_gen))
                if abs(m_near[0] - ev_gen) > 15:
                    return False
                if len(m_pts) >= 3:
                    best_m_ref = min(
                        0.5 * (m_pts[i - 1][1] + m_pts[i][1]) for i in range(1, len(m_pts))
                    )
                else:
                    best_m_ref = min(rk for _, rk in m_pts)
                if m_near[1] - best_m_ref > 0.025:
                    return False
                t2_pts = [
                    (_gen_of(e) or 0, pt)
                    for e in d["evals_audit"]
                    if (_gen_of(e) or 0) > 0
                    and (pt := _as_float(gval(e, "delta_pt_10d"))) is not None
                ]
                if t2_pts:
                    t2_best = max(pt for _, pt in t2_pts)
                    t2_near = min(t2_pts, key=lambda x: abs(x[0] - ev_gen))
                    if abs(t2_near[0] - ev_gen) <= 20 and (t2_best - t2_near[1]) > 3.5:
                        return False
                return True

            if len(pt10_all) >= 5:
                pt10_w3 = [
                    (pt10_all[i - 2] + pt10_all[i - 1] + pt10_all[i]) / 3.0
                    for i in range(2, len(pt10_all))
                ]
                ref_best_pt10 = max(pt10_w3)
                cur_w3_pt10 = pt10_w3[-1]
                pt10_drop = ref_best_pt10 - cur_pt10
                w3_pt10_drop = ref_best_pt10 - cur_w3_pt10
                if pt10_drop > 14.0 or w3_pt10_drop > 9.5:
                    red.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} (w3={cur_w3_pt10:+.2f}) "
                        f"vs best_w3={ref_best_pt10:+.2f}(drop={pt10_drop:.2f},w3_drop={w3_pt10_drop:.2f})"
                    )
                elif (pt10_drop > 10.5 or (w3_pt10_drop > 6.5 and pt10_drop > 5.0)) and (
                    not _pt10_yellow_ext_ok()
                ):
                    yellow.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} (w3={cur_w3_pt10:+.2f}) "
                        f"vs best_w3={ref_best_pt10:+.2f}(drop={pt10_drop:.2f},w3_drop={w3_pt10_drop:.2f})"
                    )
            elif len(pt10_all) >= 3:
                pt10_w2 = [0.5 * (pt10_all[i - 1] + pt10_all[i]) for i in range(1, len(pt10_all))]
                ref_best_pt10 = max(pt10_w2)
                cur_w2_pt10 = pt10_w2[-1]
                pt10_drop = ref_best_pt10 - cur_pt10
                w2_pt10_drop = ref_best_pt10 - cur_w2_pt10
                if pt10_drop > 14.0 or w2_pt10_drop > 10.5:
                    red.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} (w2={cur_w2_pt10:+.2f}) "
                        f"vs best_w2={ref_best_pt10:+.2f}(drop={pt10_drop:.2f},w2_drop={w2_pt10_drop:.2f})"
                    )
                elif (pt10_drop > 10.5 or (w2_pt10_drop > 7.5 and pt10_drop > 5.0)) and (
                    not _pt10_yellow_ext_ok()
                ):
                    yellow.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} (w2={cur_w2_pt10:+.2f}) "
                        f"vs best_w2={ref_best_pt10:+.2f}(drop={pt10_drop:.2f},w2_drop={w2_pt10_drop:.2f})"
                    )
            else:
                pt10_drop = best_pt10 - cur_pt10
                if pt10_drop > 11.0:
                    red.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} vs best={best_pt10:+.2f}"
                        f"(drop={pt10_drop:.2f})"
                    )
                elif pt10_drop > 8.0:
                    yellow.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} vs best={best_pt10:+.2f}"
                        f"(drop={pt10_drop:.2f})"
                    )

    # 11. Per-phase critic health, regime bias split, CRN beta & gameplay strategy rates
    if lok:
        cev = _as_float(gval(lok, "critic_ev"))
        cev_e = _as_float(gval(lok, "critic_ev_east"))
        cev_s4 = _as_float(gval(lok, "critic_ev_s4"))
        cbias = _as_float(gval(lok, "critic_bias"))
        cbias_s4 = _as_float(gval(lok, "critic_bias_s4"))
        sp_bias = _as_float(gval(lok, "sp_critic_bias"))
        lg_bias = _as_float(gval(lok, "lg_critic_bias"))

        if cev is not None:
            if cev < 0.28:
                red.append(f"critic_ev={cev:.4f}(<0.28)")
            elif cev < 0.40:
                yellow.append(f"CRITIC_EV_LOW: critic_ev={cev:.4f}(<0.40)")
        if cev_e is not None and cev_e < 0.12:
            yellow.append(f"critic_ev_east={cev_e:.4f}(<0.12)")
        if cev_s4 is not None:
            if cev_s4 < 0.35:
                red.append(f"critic_ev_s4={cev_s4:.4f}(<0.35)")
            elif cev_s4 < 0.45:
                yellow.append(f"critic_ev_s4={cev_s4:.4f}(<0.45)")
        if cbias is not None:
            if abs(cbias) > 0.03:
                red.append(f"critic_bias={cbias:+.4f}(|bias|>0.03)")
            elif abs(cbias) > 0.015:
                yellow.append(f"critic_bias={cbias:+.4f}(|bias|>0.015)")
        if cbias_s4 is not None:
            if abs(cbias_s4) > 0.08:
                red.append(f"critic_bias_s4={cbias_s4:+.4f}(|bias|>0.08)")
            elif abs(cbias_s4) > 0.04:
                yellow.append(f"critic_bias_s4={cbias_s4:+.4f}(|bias|>0.04)")
        if sp_bias is not None and lg_bias is not None:
            rb_split = abs(sp_bias - lg_bias)
            if rb_split > 0.04:
                red.append(f"regime_critic_bias_split={rb_split:.4f}(>0.04)")
            elif rb_split > 0.025:
                yellow.append(f"regime_critic_bias_split={rb_split:.4f}(>0.025)")

        # CRN shrinkage beta OOB / NaN / collapse (crn_group > 1 OR crn_round_wall_key)
        crn_specs = (
            ("crn_beta_sp", ("crn_beta_sp", "crn_beta_sp1")),
            ("crn_beta_lg", ("crn_beta_lg", "crn_beta_lg1")),
            ("crn_beta_1", ("crn_beta_1",)),
            ("crn_beta_3", ("crn_beta_3",)),
        )
        crn_group_val = _as_int(gval(start, "crn_group"))
        if crn_group_val is None:
            crn_group_val = _as_int(gval(lok, "crn_group"))
        crn_active = bool(
            gval(start, "crn_round_wall_key")
            or gval(lok, "crn_round_wall_key")
            or (crn_group_val is not None and crn_group_val > 1)
        )
        crn_latest: dict[str, float | None] = {}
        for ck_lbl, ck_aliases in crn_specs:
            raw_b = gval(lok, *ck_aliases)
            if raw_b is not None:
                if _is_nonfinite_raw(raw_b):
                    red.append(f"CRN_BETA_OOB: {ck_lbl}={raw_b}(nonfinite)")
                else:
                    fb = _as_float(raw_b)
                    crn_latest[ck_lbl] = fb
                    if fb is not None and (fb < 0.0 or fb > 1.0):
                        red.append(f"CRN_BETA_OOB: {ck_lbl}={fb:.4f}(outside [0,1])")
            if crn_active:
                b_series = [v for r in ppo if (v := _as_float(gval(r, *ck_aliases))) is not None]
                if len(b_series) >= 5 and all(abs(x) <= 1e-9 for x in b_series[-5:]):
                    yellow.append(
                        f"CRN_BETA_COLLAPSE: {ck_lbl}=0.0 for >=5 consecutive gens while CRN active"
                    )
        if crn_latest:
            metrics["crn_beta_latest"] = crn_latest

        # Gameplay defense & Mahjong strategy rates (single de-duplicated opp-riichi check)
        opp_r_call = _as_float(gval(lok, "opp_riichi_call_take_rate", "cand_opp_riichi_call_rate"))
        if opp_r_call is None and ev_lat is not None:
            opp_r_call = _as_float(
                gval(ev_lat, "opp_riichi_call_take_rate", "cand_opp_riichi_call_rate")
            )
        if opp_r_call is not None:
            metrics["opp_riichi_call_take_rate"] = opp_r_call
            ref_opp_r = (
                _as_float(gval(ev_lat, "ref_opp_riichi_call_rate")) if ev_lat is not None else None
            )
            d_opp_r = (opp_r_call - ref_opp_r) if ref_opp_r is not None else None
            if d_opp_r is not None:
                metrics["opp_riichi_call_delta"] = d_opp_r
            if opp_r_call > 0.138 or (
                d_opp_r is not None and d_opp_r > 0.045 and opp_r_call > 0.125
            ):
                d_str = f",delta={d_opp_r:+.4f}" if d_opp_r is not None else ""
                red.append(f"opp_riichi_call_take_rate={opp_r_call:.4f}(>0.138{d_str})")
            elif opp_r_call > 0.122 or (
                d_opp_r is not None and d_opp_r > 0.036 and opp_r_call > 0.115
            ):
                d_str = f",delta={d_opp_r:+.4f}" if d_opp_r is not None else ""
                yellow.append(
                    f"OPP_RIICHI_CALL_HIGH: opp_riichi_call_take_rate={opp_r_call:.4f}(>0.122{d_str})"
                )

        # Critic CE step-jump & relative drift (catches GRP/label corruption like Gen-11 online 1D table).
        ce_pairs = [
            (g, v)
            for r in ppo
            if (g := _gen_of(r)) is not None
            and g >= 4
            and (v := _as_float(gval(r, "critic_ce_loss"))) is not None
        ]
        if len(ce_pairs) >= 2:
            cur_ce_g, cur_ce = ce_pairs[-1]
            prev_ce_g, prev_ce = ce_pairs[-2]
            ce_vals_only = [v for _, v in ce_pairs]
            min_ce = (
                min(
                    statistics.median(ce_vals_only[i - 4 : i + 1])
                    for i in range(4, len(ce_vals_only))
                )
                if len(ce_vals_only) >= 5
                else min(ce_vals_only)
            )
            cur_ce_smooth = (
                statistics.median(ce_vals_only[-3:]) if len(ce_vals_only) >= 3 else cur_ce
            )
            ce_step = cur_ce - prev_ce
            ce_above_min = cur_ce_smooth - min_ce
            metrics["critic_ce_diag"] = {
                "gen": cur_ce_g,
                "cur": cur_ce,
                "cur_med3": cur_ce_smooth,
                "min_post_warmup": min_ce,
                "step_delta": ce_step,
                "above_min": ce_above_min,
            }
            if cur_ce_g - prev_ce_g <= 2:
                if ce_step > 0.022:
                    red.append(
                        f"CRITIC_CE_STEP_JUMP: g{prev_ce_g}->g{cur_ce_g} {prev_ce:.4f}->{cur_ce:.4f} "
                        f"({ce_step:+.4f}>+0.022)"
                    )
                elif ce_step > 0.015:
                    yellow.append(
                        f"CRITIC_CE_STEP_JUMP: g{prev_ce_g}->g{cur_ce_g} {prev_ce:.4f}->{cur_ce:.4f} "
                        f"({ce_step:+.4f}>+0.015)"
                    )
            if ce_above_min > 0.045:
                red.append(
                    f"CRITIC_CE_JUMP: g{cur_ce_g} cur3={cur_ce_smooth:.4f} vs post-warmup min5={min_ce:.4f} "
                    f"({ce_above_min:+.4f}>+0.045)"
                )
            elif ce_above_min > 0.028:
                yellow.append(
                    f"CRITIC_CE_JUMP: g{cur_ce_g} cur3={cur_ce_smooth:.4f} vs post-warmup min5={min_ce:.4f} "
                    f"({ce_above_min:+.4f}>+0.028)"
                )

        # Critic South-4 & East EV drift vs Gen 4..15 baseline (catches late-game/endgame value degradation).
        if lat_gen is not None and lat_gen >= 20:
            for field, code, red_drop, yel_drop in (
                ("critic_ev_s4", "CRITIC_EV_S4_DRIFT", 0.055, 0.038),
                ("critic_ev_east", "CRITIC_EV_EAST_DRIFT", 0.060, 0.040),
            ):
                base_vals = [
                    v
                    for r in ppo
                    if (g := _gen_of(r)) is not None
                    and 4 <= g <= 15
                    and (v := _as_float(gval(r, field))) is not None
                ]
                recent_vals = [v for r in ppo[-5:] if (v := _as_float(gval(r, field))) is not None]
                if len(base_vals) >= 3 and recent_vals:
                    base_med = statistics.median(base_vals)
                    cur_med = statistics.median(recent_vals[-3:])
                    drop = base_med - cur_med
                    metrics[f"{field}_drift"] = {
                        "base_g4_15": base_med,
                        "cur_med3": cur_med,
                        "drop": drop,
                    }
                    if drop > red_drop:
                        red.append(
                            f"{code}: cur3={cur_med:.4f} vs base(g4..15)={base_med:.4f} "
                            f"(-{drop:.4f}>-{red_drop:.3f})"
                        )
                    elif drop > yel_drop:
                        yellow.append(
                            f"{code}: cur3={cur_med:.4f} vs base(g4..15)={base_med:.4f} "
                            f"(-{drop:.4f}>-{yel_drop:.3f})"
                        )

        # Rolling 10-gen critic S4 EV trend vs best 10-gen window (catches slow critic over-training).
        s4_vals = [v for r in ppo if (v := _as_float(gval(r, "critic_ev_s4"))) is not None]
        if len(s4_vals) >= 15:
            w10_s4 = [sum(s4_vals[i - 9 : i + 1]) / 10.0 for i in range(9, len(s4_vals))]
            best_w10_s4 = max(w10_s4)
            cur_w10_s4 = w10_s4[-1]
            s4_w10_drop = best_w10_s4 - cur_w10_s4
            metrics["critic_ev_s4_w10_trend"] = {
                "cur_w10": cur_w10_s4,
                "best_w10": best_w10_s4,
                "drop": s4_w10_drop,
            }
            if s4_w10_drop > 0.048:
                red.append(
                    f"CRITIC_EV_S4_TREND: w10={cur_w10_s4:.4f} vs best_w10={best_w10_s4:.4f} "
                    f"(-{s4_w10_drop:.4f}>-0.048)"
                )
            elif s4_w10_drop > 0.030:
                yellow.append(
                    f"CRITIC_EV_S4_TREND: w10={cur_w10_s4:.4f} vs best_w10={best_w10_s4:.4f} "
                    f"(-{s4_w10_drop:.4f}>-0.030)"
                )

        # Auxiliary belief head drift (b1_loss / b2a_loss vs Gen 4..15 median baseline).
        if lat_gen is not None and lat_gen >= 20:
            for field, code, red_rise, yel_rise in (
                ("b1_loss", "BELIEF_B1_DRIFT", 0.060, 0.030),
                ("b2a_loss", "BELIEF_B2A_DRIFT", 0.035, 0.015),
            ):
                b_base = [
                    v
                    for r in ppo
                    if (g := _gen_of(r)) is not None
                    and 4 <= g <= 15
                    and (v := _as_float(gval(r, field))) is not None
                ]
                b_rec = [v for r in ppo[-5:] if (v := _as_float(gval(r, field))) is not None]
                if len(b_base) >= 3 and b_rec:
                    base_med = statistics.median(b_base)
                    cur_med = statistics.median(b_rec[-3:])
                    rise = cur_med - base_med
                    metrics[f"{field}_drift"] = {
                        "base_g4_15": base_med,
                        "cur_med3": cur_med,
                        "rise": rise,
                    }
                    if rise > red_rise:
                        red.append(
                            f"{code}: cur3={cur_med:.4f} vs base(g4..15)={base_med:.4f} "
                            f"(+{rise:.4f}>+{red_rise:.3f})"
                        )
                    elif rise > yel_rise:
                        yellow.append(
                            f"{code}: cur3={cur_med:.4f} vs base(g4..15)={base_med:.4f} "
                            f"(+{rise:.4f}>+{yel_rise:.3f})"
                        )

        # Silent generation throughput collapse (catches severe thermal throttle / NCCL stalls).
        if lat_gen is not None and lat_gen >= 15:
            ms_vals = [
                v for r in ppo if (v := _as_float(gval(r, "elapsed_ms"))) is not None and v > 0.0
            ]
            if len(ms_vals) >= 10:
                med5 = [statistics.median(ms_vals[i - 4 : i + 1]) for i in range(4, len(ms_vals))]
                best_ms = min(med5)
                cur3_ms = statistics.median(ms_vals[-3:])
                if best_ms > 0.0:
                    slowdown = cur3_ms / best_ms
                    metrics["throughput_slowdown"] = {
                        "cur3_ms": cur3_ms,
                        "best5_ms": best_ms,
                        "ratio": slowdown,
                    }
                    if slowdown > 2.0:
                        red.append(
                            f"THROUGHPUT_COLLAPSE: cur3={cur3_ms / 1000.0:.1f}s vs "
                            f"best5={best_ms / 1000.0:.1f}s ({slowdown:.2f}x>2.0x)"
                        )
                    elif slowdown > 1.5:
                        yellow.append(
                            f"THROUGHPUT_SLOWDOWN: cur3={cur3_ms / 1000.0:.1f}s vs "
                            f"best5={best_ms / 1000.0:.1f}s ({slowdown:.2f}x>1.5x)"
                        )

        fuuro = _as_float(
            gval(
                lok, "fuuro_rate", "sp_fuuro_rate", "cand_fuuro_rate", "cand_call_rate", "call_rate"
            )
        )
        if fuuro is None and ev_lat is not None:
            fuuro = _as_float(
                gval(ev_lat, "fuuro_rate", "cand_fuuro_rate", "cand_call_rate", "call_rate")
            )
        if fuuro is not None:
            if fuuro < 0.08 or fuuro > 0.65:
                red.append(f"FUURO_RATE_OOB: fuuro_rate={fuuro:.4f}(outside [0.08,0.65])")
            elif fuuro < 0.15 or fuuro > 0.55:
                yellow.append(f"FUURO_RATE_OOB: fuuro_rate={fuuro:.4f}(outside [0.15,0.55])")

        # Distinguish per-round riichi_rate (~0.18-0.22) from evaluator cand_riichi_rate
        # (rii_take / rii_opp per eligible riichi opportunity, ~0.35-0.65 on Tenhou Houou).
        riichi_round = _as_float(gval(lok, "riichi_rate", "sp_riichi_rate"))
        if riichi_round is None and ev_lat is not None:
            riichi_round = _as_float(gval(ev_lat, "riichi_rate"))
        riichi_opp = _as_float(gval(lok, "cand_riichi_rate"))
        if riichi_opp is None and ev_lat is not None:
            riichi_opp = _as_float(gval(ev_lat, "cand_riichi_rate"))
        if riichi_round is not None:
            if riichi_round < 0.06 or riichi_round > 0.45:
                red.append(f"RIICHI_RATE_OOB: riichi_rate={riichi_round:.4f}(outside [0.06,0.45])")
            elif riichi_round < 0.12 or riichi_round > 0.35:
                yellow.append(
                    f"RIICHI_RATE_OOB: riichi_rate={riichi_round:.4f}(outside [0.12,0.35])"
                )
        elif riichi_opp is not None:
            if riichi_opp < 0.15 or riichi_opp > 0.85:
                red.append(
                    f"RIICHI_OPP_RATE_OOB: cand_riichi_rate={riichi_opp:.4f}(outside [0.15,0.85])"
                )
            elif riichi_opp < 0.25 or riichi_opp > 0.72:
                yellow.append(
                    f"RIICHI_OPP_RATE_OOB: cand_riichi_rate={riichi_opp:.4f}(outside [0.25,0.72])"
                )

    # 12. Silent data / candidate drops
    cand_ovf_sum = sum(
        int(gval(r, "cand_cap_overflow_dec", "cand_cap_overflow", "overflows") or 0)
        for r in all_gens
    ) + sum(
        int(gval(r, "cand_cap_overflow_dec", "cand_cap_overflow", "overflows") or 0)
        for r in d["bc_chunks"]
    )
    metrics["cand_cap_overflow_dec_total"] = cand_ovf_sum
    if cand_ovf_sum > 0:
        red.append(f"cand_cap_overflow_dec={cand_ovf_sum}(>0)")

    cand_cap = _as_float(gval(start, "cand_cap"))
    if cand_cap is None:
        mb = _as_float(gval(start, "minibatch"))
        if mb is not None:
            cand_cap = max(mb * 12.0, 2048.0)
    max_cands = _as_float(gval(lok, "cand_cap_max_cands"))
    if (
        max_cands is not None
        and cand_cap is not None
        and cand_cap > 0.0
        and max_cands > 0.90 * cand_cap
    ):
        yellow.append(f"cand_cap_max_cands={int(max_cands)}/{int(cand_cap)}(>90%)")

    for prefix, recs in (
        ("chord", all_gens),
        ("val_bc", d["vals"]),
        ("bc", d["bc_chunks"] + ([d["bc_done"]] if d["bc_done"] else [])),
    ):
        sk_key = f"{prefix}_games_skipped"
        ok_key = f"{prefix}_games_completed"
        if prefix == "bc":
            skipped = sum(int(gval(r, sk_key, "games_skipped") or 0) for r in recs)
            completed = sum(int(gval(r, ok_key, "games_completed") or 0) for r in recs)
        else:
            skipped = sum(int(gval(r, sk_key) or 0) for r in recs)
            completed = sum(int(gval(r, ok_key) or 0) for r in recs)
        if completed > 0 and skipped > 0:
            total_g = skipped + completed
            rate = skipped / total_g
            metrics[f"{prefix}_games_skip_rate"] = rate
            if rate > 0.02:
                red.append(f"{sk_key}={skipped}/{total_g}({rate * 100:.2f}%>2%)")
            elif rate > 0.005:
                yellow.append(f"{sk_key}={skipped}/{total_g}({rate * 100:.2f}%>0.5%)")
        elif skipped > 50:
            yellow.append(f"{sk_key}={skipped}(>50,games_completed_missing)")

    # 13. Eval seed overfitting gap (dRk_val - dRk_audit)
    if d["evals"] and d["evals_audit"]:
        val_by_g = {g: e for e in d["evals"] if (g := _gen_of(e)) is not None}
        aud_by_g = {g: e for e in d["evals_audit"] if (g := _gen_of(e)) is not None}
        shared_gs = sorted(set(val_by_g) & set(aud_by_g))
        gaps: list[tuple[int, float, float]] = []
        for g in shared_gs:
            ev_v, ev_a = val_by_g[g], aud_by_g[g]
            rv = _as_float(ev_v.get("rank_delta"))
            ra = _as_float(ev_a.get("rank_delta"))
            sev = _eval_rank_se(ev_v)
            sea = _eval_rank_se(ev_a)
            if None not in (rv, ra, sev, sea):
                assert rv is not None and ra is not None and sev is not None and sea is not None
                se_gap = math.hypot(sev, sea)
                if se_gap > 1e-9:
                    gaps.append((g, rv - ra, se_gap))
        if gaps:
            g_last, gap_last, se_last = gaps[-1]
            metrics["eval_seed_gap_latest"] = {
                "gen": g_last,
                "gap": gap_last,
                "se_gap": se_last,
                "z": gap_last / se_last,
            }
            if gap_last < -Z_95_TWO_SIDED * se_last:
                yellow.append(
                    f"eval_seed_gap(g{g_last},dRk_val-dRk_audit={gap_last:+.4f}<-1.96*SE={se_last:.4f})"
                )
            if len(gaps) >= 3:
                last3 = gaps[-3:]
                mean_gap = sum(x[1] for x in last3) / len(last3)
                # tier1_anchor and tier2_audit reuse the SAME fixed wall blocks every gen,
                # so consecutive eval gaps are correlated on the same deals (cannot divide
                # SE by sqrt(3) as if independent). Use mean single-eval SE and require an
                # extreme genuine divergence (z < -3.0 and mean_gap < -0.10) for RED.
                se_pool = sum(x[2] for x in last3) / len(last3)
                z_pool = mean_gap / se_pool if se_pool > 1e-9 else 0.0
                metrics["eval_seed_gap_pool3_z"] = z_pool
                if z_pool < -3.0 and mean_gap < -0.10:
                    red.append(
                        f"eval_seed_overfit_pool3(mean_gap={mean_gap:+.4f},z={z_pool:+.2f}<-3.0)"
                    )
                elif z_pool < -2.0:
                    yellow.append(
                        f"eval_seed_overfit_pool3(mean_gap={mean_gap:+.4f},z={z_pool:+.2f}<-2.0)"
                    )

    # 14. Val BC health (ppo_val_bc)
    if d["vals"]:
        lv = d["vals"][-1]
        lv_gen = _gen_of(lv) or 0
        v0 = d["vals"][0] if (_gen_of(d["vals"][0]) == 0) else None
        base_vce = (
            (stage1_baselines or {}).get("val_ce")
            or (_as_float(v0.get("val_ce")) if v0 else None)
            or _as_float(start.get("stage1_val_ce"))
        )
        vce = _as_float(lv.get("val_ce"))
        if vce is not None:
            if base_vce is not None and lv_gen > 0:
                dce = vce - base_vce
                if lv_gen <= 25:
                    red_dce, yel_dce = 0.040, 0.025
                elif lv_gen <= 100:
                    red_dce, yel_dce = 0.100, 0.065
                elif lv_gen <= 260:
                    red_dce, yel_dce = 0.260, 0.180
                else:
                    # Deep Phase-C superhuman RL (9d+) legitimately sharpens away from
                    # ~7d human Houou moves in forward CE while val_top1 and anchor_kl
                    # guard directly against policy collapse.
                    red_dce, yel_dce = 0.450, 0.280
                if dce > red_dce:
                    red.append(
                        f"val_ce_drift={dce:+.4f}(val_ce={vce:.4f} vs base {base_vce:.4f},>+{red_dce:.3f})"
                    )
                elif dce > yel_dce:
                    yellow.append(
                        f"val_ce_drift={dce:+.4f}(val_ce={vce:.4f} vs base {base_vce:.4f},>+{yel_dce:.3f})"
                    )
            elif is_ppo and lv_gen > 260:
                # Resumed deep superhuman RL / Phase 5A / Phase 5B without Gen-0 val_bc:
                # guard both absolute collapse ceiling and intra-stage drift from first val_bc.
                stage_vce0 = _as_float(d["vals"][0].get("val_ce"))
                if vce > 0.90:
                    red.append(f"val_ce={vce:.4f}(>0.90)")
                elif stage_vce0 is not None and (vce - stage_vce0) > 0.12:
                    red.append(
                        f"val_ce_stage_drift={vce - stage_vce0:+.4f}(val_ce={vce:.4f} vs stage0 {stage_vce0:.4f},>+0.120)"
                    )
                elif vce > 0.78:
                    yellow.append(f"val_ce={vce:.4f}(>0.78)")
                elif stage_vce0 is not None and (vce - stage_vce0) > 0.06:
                    yellow.append(
                        f"val_ce_stage_drift={vce - stage_vce0:+.4f}(val_ce={vce:.4f} vs stage0 {stage_vce0:.4f},>+0.060)"
                    )
            else:
                if vce > 0.56:
                    red.append(f"val_ce={vce:.4f}(>0.56)")
                elif vce > 0.52:
                    yellow.append(f"val_ce={vce:.4f}(>0.52)")
        base_vtop1 = (
            (stage1_baselines or {}).get("val_top1")
            or (_as_float(v0.get("val_top1")) if v0 else None)
            or _as_float(start.get("stage1_val_top1"))
        )
        vtop1 = _as_float(lv.get("val_top1"))
        if vtop1 is not None and base_vtop1 is not None and lv_gen > 0:
            dtop1 = base_vtop1 - vtop1
            metrics["val_top1_drop"] = dtop1
            red_dt1 = 0.065 if (is_ppo and lv_gen > 500) else 0.045
            yel_dt1 = 0.035 if (is_ppo and lv_gen > 500) else 0.025
            if dtop1 > red_dt1:
                red.append(
                    f"VAL_TOP1_DROP: val_top1={vtop1:.4f} vs base={base_vtop1:.4f} "
                    f"(-{dtop1 * 100:.2f}%>-{red_dt1 * 100:.1f}%)"
                )
            elif dtop1 > yel_dt1:
                yellow.append(
                    f"VAL_TOP1_DROP: val_top1={vtop1:.4f} vs base={base_vtop1:.4f} "
                    f"(-{dtop1 * 100:.2f}%>-{yel_dt1 * 100:.1f}%)"
                )
        voc = _as_float(lv.get("val_overconf"))
        if voc is not None:
            voc_red = 0.140 if (is_ppo and lv_gen > 100) else 0.070
            voc_yel = 0.090 if (is_ppo and lv_gen > 100) else 0.045
            if abs(voc) > voc_red:
                red.append(f"val_overconf={voc:+.4f}(>{voc_red:.3f})")
            elif abs(voc) > voc_yel:
                yellow.append(f"val_overconf={voc:+.4f}(>{voc_yel:.3f})")
        vlstd = _as_float(lv.get("val_logit_std"))
        if vlstd is not None and vlstd > 4.6:
            red.append(f"val_logit_std={vlstd:.2f}(>4.6)")
        if lv_gen > 0:
            vvl = _as_float(lv.get("val_value_loss"))
            if vvl is not None and vvl > 1.13:
                red.append(f"val_value_loss={vvl:.4f}(>1.13)")
            pm = lv.get("val_p_mean")
            if (
                isinstance(pm, list)
                and len(pm) == 4
                and any(float(x) < 0.22 or float(x) > 0.28 for x in pm)
            ):
                red.append(f"val_p_mean={pm}(outside 0.22..0.28)")
