"""4-category entropy, Phase-5A VRPO, PFSP pool, slow-creep, Mortal gauntlet & storm rules (15-19)."""

from __future__ import annotations

import math
from typing import Any

from .io_metrics import (
    ENT_ALPHA_FLOOR,
    AuditContext,
    _as_float,
    _as_int,
    _count_tail_drops,
    _count_tail_rises,
    _ent_alpha_cap_for_gen,
    _extract_combat_deltas,
    _gen_of,
    fmt,
    gval,
)


def check_phase5_and_rl(ctx: AuditContext) -> None:
    """Evaluate audit rules 15-19 (entropy/alpha, Phase-5A VRPO, PFSP, creep, Mortal, storm)."""
    d = ctx.d
    all_gens = ctx.all_gens
    ppo = ctx.ppo
    lok = ctx.lok
    start = ctx.start
    is_ppo = ctx.is_ppo
    lat_gen = ctx.lat_gen
    in_phase_a = ctx.in_phase_a
    in_phase_b = ctx.in_phase_b
    in_phase_c = ctx.in_phase_c
    nonzero_evals = ctx.nonzero_evals
    red = ctx.red
    yellow = ctx.yellow
    metrics = ctx.metrics

    # 15. 4-Category win-masked entropy collapse & dual alpha rail-pinning (Stage-2 RL)
    if is_ppo and lok:
        win_prob = _as_float(gval(lok, "win_choice_prob", "ron_tsumo_prob"))
        metrics["win_choice_prob"] = win_prob
        if win_prob is not None:
            if win_prob < 0.988:
                red.append(f"WIN_CHOICE_PROB_COLLAPSE: win_choice_prob={win_prob:.5f}(<0.988)")
            elif win_prob < 0.992:
                yellow.append(f"WIN_CHOICE_PROB_LOW: win_choice_prob={win_prob:.5f}(<0.992)")

        # Empirically profiled late Phase-C / Phase-5 equilibrium: ent_call settles cleanly at
        # 0.0365..0.0390 with healthy val_call_f1=0.80..0.81 and call_rate=16.4..17.1%.
        ent_call_red = 0.018 if in_phase_c else 0.025
        ent_call_yel = 0.028 if in_phase_c else 0.045
        ent_specs = (
            (
                "ENT_DISC_COLLAPSE",
                ("ent_disc", "entropy_disc", "disc_entropy", "ent_cat_disc"),
                0.12,
                0.20,
            ),
            (
                "ENT_CALL_COLLAPSE",
                ("ent_call", "entropy_call", "call_entropy", "ent_cat_call"),
                ent_call_red,
                ent_call_yel,
            ),
            (
                "ENT_RIICHI_COLLAPSE",
                ("ent_riichi", "entropy_riichi", "riichi_entropy", "ent_cat_riichi"),
                0.08,
                0.15,
            ),
            (
                "ENT_KAN_COLLAPSE",
                ("ent_kan", "entropy_kan", "kan_entropy", "ent_cat_kan"),
                0.02,
                0.04,
            ),
        )
        ent_latest: dict[str, float | None] = {}
        for code, keys, red_thr, yel_thr in ent_specs:
            ev_val = _as_float(gval(lok, *keys))
            ent_latest[keys[0]] = ev_val
            if ev_val is not None:
                if ev_val < red_thr:
                    red.append(f"{code}: {keys[0]}={ev_val:.4f}(<{red_thr})")
                elif ev_val < yel_thr:
                    yellow.append(f"{code}: {keys[0]}={ev_val:.4f}(<{yel_thr})")
        metrics["entropy_4cat"] = ent_latest

        # 15b. Phase-5A VRPO Q-head stability & effectiveness guards (zero false negatives)
        vrpo_steps = _as_float(lok.get("vrpo_q_steps"))
        vrpo_blend = _as_float(lok.get("vrpo_blend"))
        vrpo_ql = _as_float(lok.get("vrpo_q_loss"))
        vrpo_gn = _as_float(lok.get("vrpo_q_grad_norm"))
        vrpo_adv_std = _as_float(lok.get("vrpo_adv_std"))
        if (vrpo_steps is not None and vrpo_steps > 0) or (
            vrpo_blend is not None and vrpo_blend > 0
        ):
            metrics["vrpo"] = {
                "q_loss": vrpo_ql,
                "q_grad_norm": vrpo_gn,
                "blend": vrpo_blend,
                "adv_std": vrpo_adv_std,
                "q_steps": vrpo_steps,
            }
            if (
                vrpo_ql is None
                or not math.isfinite(vrpo_ql)
                or vrpo_gn is None
                or not math.isfinite(vrpo_gn)
                or (vrpo_blend is not None and vrpo_blend > 0 and (vrpo_steps or 0.0) <= 0.0)
            ):
                red.append(
                    f"VRPO_Q_NONFINITE: q_loss={vrpo_ql} q_gn={vrpo_gn} q_steps={vrpo_steps}"
                )
            else:
                cce_cur = _as_float(lok.get("critic_ce_loss"))
                if vrpo_gn > 2.0 or (cce_cur is not None and vrpo_ql > cce_cur + 0.15):
                    red.append(
                        f"VRPO_Q_DIVERGENCE: q_loss={vrpo_ql:.4f} cCE={cce_cur} q_gn={vrpo_gn:.4f}"
                    )
                elif (
                    vrpo_blend is not None
                    and vrpo_blend > 0
                    and vrpo_adv_std is not None
                    and vrpo_adv_std < 0.01
                ):
                    yellow.append(f"VRPO_Q_DEAD_HEAD: vrpo_adv_std={vrpo_adv_std:.5f}(<0.01)")
                else:
                    vrpo_tail: list[tuple[float, float]] = []
                    for g in all_gens[-3:]:
                        vq = _as_float(g.get("vrpo_q_loss"))
                        cc = _as_float(g.get("critic_ce_loss"))
                        if vq is not None and cc is not None:
                            vrpo_tail.append((vq, cc))
                    if (
                        cce_cur is not None
                        and len(vrpo_tail) >= 3
                        and all(vq > cc + 0.015 for vq, cc in vrpo_tail)
                    ):
                        yellow.append(
                            f"VRPO_Q_WORSE_THAN_CRITIC: 3-gen q_loss={vrpo_ql:.4f} > cCE={cce_cur:.4f}+0.015"
                        )

        # High-entropy overshoot (post-warmup g>=15) & adaptive alpha windup / loss-term dominance.
        if lat_gen is not None and lat_gen >= 15:
            ec = ent_latest.get("ent_call")
            er = ent_latest.get("ent_riichi")
            if ec is not None:
                if ec > 0.140:
                    red.append(f"ENT_CALL_OVERSHOOT: ent_call={ec:.4f}(>0.140)")
                elif ec > 0.128:
                    yellow.append(f"ENT_CALL_OVERSHOOT: ent_call={ec:.4f}(>0.128)")
            if er is not None:
                if er > 0.480:
                    red.append(f"ENT_RIICHI_OVERSHOOT: ent_riichi={er:.4f}(>0.480)")
                elif er > 0.450:
                    yellow.append(f"ENT_RIICHI_OVERSHOOT: ent_riichi={er:.4f}(>0.450)")

        alpha_latest: dict[str, float | None] = {}
        for code, a_keys, red_thr, yel_thr in (
            ("ENT_WINDUP_DISC", ("ent_alpha_disc", "alpha_disc"), 0.0050, 0.0025),
            ("ENT_WINDUP_CALL", ("ent_alpha_call", "alpha_call"), 0.0045, 0.0025),
            ("ENT_WINDUP_RIICHI", ("ent_alpha_riichi", "alpha_riichi"), 0.0070, 0.0035),
            ("ENT_WINDUP_KAN", ("ent_alpha_kan", "alpha_kan"), 0.0045, 0.0025),
        ):
            av = _as_float(gval(lok, *a_keys))
            alpha_latest[a_keys[0]] = av
            if av is not None:
                if av > red_thr:
                    red.append(f"{code}: {a_keys[0]}={av:.5f}(>{red_thr:.4f})")
                elif av > yel_thr:
                    yellow.append(f"{code}: {a_keys[0]}={av:.5f}(>{yel_thr:.4f})")
        metrics["ent_alpha_latest"] = alpha_latest

        ac_v = alpha_latest.get("ent_alpha_call")
        hc_v = ent_latest.get("ent_call")
        if ac_v is not None and hc_v is not None:
            term_c = ac_v * hc_v
            metrics["ent_term_call"] = term_c
            if term_c > 0.00055:
                red.append(f"ENT_TERM_DOMINANCE_CALL: aC*hC={term_c:.5f}(>0.00055)")
            elif term_c > 0.00030:
                yellow.append(f"ENT_TERM_DOMINANCE_CALL: aC*hC={term_c:.5f}(>0.00030)")

        ar_v = alpha_latest.get("ent_alpha_riichi")
        hr_v = ent_latest.get("ent_riichi")
        if ar_v is not None and hr_v is not None:
            term_r = ar_v * hr_v
            metrics["ent_term_riichi"] = term_r
            if term_r > 0.0030:
                red.append(f"ENT_TERM_DOMINANCE_RIICHI: aR*hR={term_r:.5f}(>0.0030)")
            elif term_r > 0.0016:
                yellow.append(f"ENT_TERM_DOMINANCE_RIICHI: aR*hR={term_r:.5f}(>0.0016)")

        if start.get("adaptive_entropy") is not False:
            pa_gens = _as_int(start.get("phase_a_gens")) or 150
            pb_gens = _as_int(start.get("phase_b_gens")) or 200
            for cat_idx, (alpha_lbl, alpha_keys) in enumerate(
                (
                    ("alpha_disc", ("alpha_disc", "ent_alpha_disc")),
                    ("alpha_call", ("alpha_call", "ent_alpha_call")),
                    ("alpha_riichi", ("alpha_riichi", "ent_alpha_riichi")),
                    ("alpha_kan", ("alpha_kan", "ent_alpha_kan")),
                )
            ):
                a_pairs = [
                    (_gen_of(r) or 0, v)
                    for r in ppo
                    if (v := _as_float(gval(r, *alpha_keys))) is not None
                ]
                if len(a_pairs) >= 5:
                    tail5 = a_pairs[-5:]
                    if all(v <= ENT_ALPHA_FLOOR * 1.05 for _, v in tail5):
                        yellow.append(
                            f"ENT_ALPHA_PINNED: {alpha_lbl} pinned at lower rail "
                            f"({tail5[-1][1]:.2e}, floor={ENT_ALPHA_FLOOR:.1e}) for >=5 gens"
                        )
                    elif all(
                        v >= _ent_alpha_cap_for_gen(cat_idx, g, pa_gens, pb_gens) * 0.98
                        for g, v in tail5
                    ):
                        cap_now = _ent_alpha_cap_for_gen(cat_idx, tail5[-1][0], pa_gens, pb_gens)
                        yellow.append(
                            f"ENT_ALPHA_PINNED: {alpha_lbl} pinned at upper rail "
                            f"({tail5[-1][1]:.4f}, cap={cap_now:.4f}) for >=5 gens"
                        )

    # 16. PFSP league pool concentration (Stage-2 RL)
    if is_ppo and d["pfsps"]:
        pfsp_gen, pfsp_rec = d["pfsps"][-1]
        max_w: float | None = None
        top_opp = ""
        entries = pfsp_rec.get("opponents") or pfsp_rec.get("pool") or pfsp_rec.get("entries")
        if isinstance(entries, list) and len(entries) >= 2:
            w_pairs: list[tuple[float, str]] = []
            for ent in entries:
                if isinstance(ent, dict):
                    wv = _as_float(
                        ent.get("weight")
                        if ent.get("weight") is not None
                        else (
                            ent.get("sample_prob")
                            if ent.get("sample_prob") is not None
                            else ent.get("prob")
                        )
                    )
                    if wv is not None:
                        w_pairs.append((wv, str(ent.get("name") or ent.get("opponent") or "?")))
            if len(w_pairs) >= 2:
                max_w, top_opp = max(w_pairs, key=lambda x: x[0])
        elif isinstance(pfsp_rec.get("weights"), dict) and len(pfsp_rec["weights"]) >= 2:
            w_pairs = [
                (wv, str(k))
                for k, v in pfsp_rec["weights"].items()
                if (wv := _as_float(v)) is not None
            ]
            if len(w_pairs) >= 2:
                max_w, top_opp = max(w_pairs, key=lambda x: x[0])
        if max_w is None:
            max_w = _as_float(gval(pfsp_rec, "max_weight", "max_opponent_weight"))
            top_opp = str(pfsp_rec.get("top_opponent") or "")
        metrics["pfsp_max_weight"] = max_w
        if max_w is not None and max_w > 0.85:
            yellow.append(
                f"PFSP_POOL_COLLAPSE: g{pfsp_gen} max_weight={max_w:.3f}(>0.85"
                + (f", top={top_opp}" if top_opp else "")
                + ")"
            )

    # 17. Multi-gen RL slow-creep & strength plateau detectors (Stage-2 RL)
    if is_ppo and ppo:
        kl_series = [
            v
            for r in ppo
            if (v := _as_float(gval(r, "anchor_kl_rev", "exact_anchor_kl"))) is not None
        ]
        kl_rises = _count_tail_rises(kl_series)
        kl_creep_floor = 0.045 if in_phase_a else (0.070 if in_phase_b else 0.095)
        if kl_rises >= 6 and kl_series[-1] > kl_creep_floor:
            yellow.append(
                f"TREND_RL_ANCHOR_KL_CREEP: anchor_kl_rev rose {kl_rises} straight gens (cur={kl_series[-1]:.5f})"
            )

        cev_series = [v for r in ppo if (v := _as_float(gval(r, "critic_ev"))) is not None]
        cev_drops = _count_tail_drops(cev_series)
        if cev_drops >= 5:
            yellow.append(
                f"TREND_RL_CRITIC_EV_FALL: critic_ev fell {cev_drops} straight gens (cur={cev_series[-1]:.4f})"
            )

        dhj_eval_series = [
            dh for e in nonzero_evals if (dh := _extract_combat_deltas(e)[1]) is not None
        ]
        dhj_ppo_series = [
            v
            for r in ppo
            if (v := _as_float(gval(r, "dHoujuu", "delta_houjuu_per_game", "sp_houjuu_rate")))
            is not None
        ]
        dhj_series = dhj_eval_series if len(dhj_eval_series) >= 6 else dhj_ppo_series
        dhj_rises = _count_tail_rises(dhj_series)
        if dhj_rises >= 5:
            yellow.append(
                f"TREND_RL_HOUJUU_CREEP: houjuu rose {dhj_rises} straight points (cur={dhj_series[-1]:+.4f})"
            )

        w2d_series = [v for r in d["wdiags"] if (v := _as_float(gval(r, "w2d_rms"))) is not None]
        if len(w2d_series) < 6:
            w2d_series = [v for r in ppo if (v := _as_float(gval(r, "w2d_rms"))) is not None]
        w2d_rises = _count_tail_rises(w2d_series)
        if w2d_rises >= 5:
            yellow.append(
                f"TREND_RL_W2D_RMS_CREEP: w2d_rms rose {w2d_rises} straight gens (cur={w2d_series[-1]:.5f})"
            )

        # Plateau: >= 60 gens without a new best strength signal (anchor OR Mortal-v4 OR promotion)
        best_pt10_val: float | None = None
        last_progress_gen: int | None = None
        for e in nonzero_evals:
            eg = _gen_of(e)
            ptv = _as_float(gval(e, "delta_pt_10d"))
            if (
                eg is not None
                and ptv is not None
                and (best_pt10_val is None or ptv > best_pt10_val)
            ):
                best_pt10_val = ptv
                last_progress_gen = max(last_progress_gen or eg, eg)
            if eg is not None and bool(e.get("promoted") or e.get("is_best")):
                last_progress_gen = max(last_progress_gen or eg, eg)
        best_m_prog_rk: float | None = None
        best_m_prog_dstar: float | None = None
        for me in d["mortal_evals"]:
            mg = _gen_of(me)
            if mg is None or mg <= 0:
                continue
            mrk = _as_float(me.get("mean_rank"))
            mds = _as_float(me.get("stable_rank_phoenix"))
            if mrk is not None and (best_m_prog_rk is None or mrk < best_m_prog_rk):
                best_m_prog_rk = mrk
                last_progress_gen = max(last_progress_gen or mg, mg)
            if mds is not None and (best_m_prog_dstar is None or mds > best_m_prog_dstar):
                best_m_prog_dstar = mds
                last_progress_gen = max(last_progress_gen or mg, mg)
        for r in ppo:
            rg = _gen_of(r)
            if rg is not None and bool(r.get("promoted") or r.get("is_best")):
                last_progress_gen = max(last_progress_gen or rg, rg)
        if last_progress_gen is not None and lat_gen is not None:
            gens_since = lat_gen - last_progress_gen
            metrics["rl_gens_since_best_pt10d"] = gens_since
            if gens_since >= 60:
                yellow.append(
                    f"PLATEAU_RL_STRENGTH: {gens_since} gens since last best strength milestone "
                    f"(best_gen={last_progress_gen}, cur_gen={lat_gen})"
                )

    # 18. External held-out Mortal-v4 gauntlet strength & style alerts (Stage-2 RL)
    if is_ppo and d["mortal_evals"]:
        m_list = d["mortal_evals"]
        m_lat = m_list[-1]
        m_gen = _gen_of(m_lat) or 0
        m_rk = _as_float(m_lat.get("mean_rank"))
        m_dstar = _as_float(m_lat.get("stable_rank_phoenix"))
        m_p4 = _as_float(m_lat.get("p4"))
        m_agari = _as_float(m_lat.get("agari_rate"))
        m_riichi = _as_float(m_lat.get("riichi_rate"))
        m_fuuro = _as_float(m_lat.get("fuuro_rate"))
        m_hj = _as_float(m_lat.get("houjuu_rate"))
        m_cons = _as_int(m_lat.get("score_conservation_errors"))
        m_xchk = m_lat.get("stat_rank_cross_check_passed")
        m_rks = [
            (_gen_of(e) or 0, rk)
            for e in m_list
            if (rk := _as_float(e.get("mean_rank"))) is not None
        ]
        best_m_gen, best_m_rk = min(m_rks, key=lambda x: x[1]) if m_rks else (None, None)
        g0_m_rk = next((rk for g, rk in m_rks if g == 0), None)
        non_g0_m = [(g, rk) for g, rk in m_rks if g > 0]
        m2_means = [
            (non_g0_m[i][0], 0.5 * (non_g0_m[i - 1][1] + non_g0_m[i][1]))
            for i in range(1, len(non_g0_m))
        ]
        m3_means = [
            (non_g0_m[i][0], (non_g0_m[i - 2][1] + non_g0_m[i - 1][1] + non_g0_m[i][1]) / 3.0)
            for i in range(2, len(non_g0_m))
        ]
        ref_best_gen, ref_best_rk = (
            min(m2_means, key=lambda x: x[1]) if m2_means else (best_m_gen, best_m_rk)
        )
        metrics["mortal_eval_latest"] = {
            "gen": m_gen,
            "mean_rank": m_rk,
            "best_gen": best_m_gen,
            "best_mean_rank": best_m_rk,
            "best_w2_gen": ref_best_gen,
            "best_w2_mean_rank": ref_best_rk,
            "stable_rank_phoenix": m_dstar,
            "p4": m_p4,
            "agari_rate": m_agari,
            "riichi_rate": m_riichi,
            "fuuro_rate": m_fuuro,
            "houjuu_rate": m_hj,
        }
        if m_cons is not None and m_cons > 0:
            red.append(f"MORTAL_SCORE_CONSERVATION: g{m_gen} errors={m_cons}(>0)")
        if m_xchk is False:
            red.append(f"MORTAL_CROSS_CHECK_FAIL: g{m_gen} stat_rank_cross_check_passed=false")
        # Statistically sound regression checks (N=2048 -> SE~0.021; use 2-eval rolling peak
        # to eliminate single-point winner's curse while catching true strength collapse).
        if m_rk is not None and ref_best_rk is not None and m_gen >= 30:
            rk_drop = m_rk - ref_best_rk
            if rk_drop >= 0.060:
                red.append(
                    f"MORTAL_RANK_REGRESSION: g{m_gen} rk={m_rk:.4f} vs best_w2(g{ref_best_gen})={ref_best_rk:.4f} "
                    f"(+{rk_drop:.4f}>=+0.060)"
                )
            elif rk_drop >= 0.042:
                yellow.append(
                    f"MORTAL_RANK_DIP: g{m_gen} rk={m_rk:.4f} vs best_w2(g{ref_best_gen})={ref_best_rk:.4f} "
                    f"(+{rk_drop:.4f}>=+0.042)"
                )
        if len(m2_means) >= 3 and m_rk is not None and ref_best_rk is not None and m_gen >= 40:
            cur_m2 = m2_means[-1][1]
            m2_drop = cur_m2 - ref_best_rk
            if m2_drop >= 0.045:
                red.append(
                    f"MORTAL_RANK_REGRESSION_SUSTAINED: g{m_gen} w2={cur_m2:.4f} vs "
                    f"best_w2(g{ref_best_gen})={ref_best_rk:.4f} (+{m2_drop:.4f}>=+0.045)"
                )
            elif m2_drop >= 0.033 and (m_rk - ref_best_rk) >= 0.030:
                yellow.append(
                    f"MORTAL_RANK_REGRESSION_SUSTAINED: g{m_gen} w2={cur_m2:.4f} vs "
                    f"best_w2(g{ref_best_gen})={ref_best_rk:.4f} (+{m2_drop:.4f}>=+0.033)"
                )
        if len(m3_means) >= 3 and m_gen >= 50:
            cur_m3 = m3_means[-1][1]
            best_m3_g, best_m3 = min(m3_means, key=lambda x: x[1])
            m3_drop = cur_m3 - best_m3
            if m3_drop >= 0.035:
                red.append(
                    f"MORTAL_RANK_TREND_REGRESSION: g{m_gen} w3={cur_m3:.4f} vs "
                    f"best_w3(g{best_m3_g})={best_m3:.4f} (+{m3_drop:.4f}>=+0.035)"
                )
            elif m3_drop >= 0.025:
                yellow.append(
                    f"MORTAL_RANK_TREND_REGRESSION: g{m_gen} w3={cur_m3:.4f} vs "
                    f"best_w3(g{best_m3_g})={best_m3:.4f} (+{m3_drop:.4f}>=+0.025)"
                )
        if (
            m_gen >= 60
            and m_rk is not None
            and g0_m_rk is not None
            and ref_best_rk is not None
            and len(m2_means) >= 2
        ):
            best_gain = g0_m_rk - ref_best_rk
            cur_m2 = m2_means[-1][1]
            if best_gain >= 0.040 and cur_m2 >= g0_m_rk - 0.030 and m_rk >= g0_m_rk - 0.025:
                red.append(
                    f"MORTAL_GAIN_COLLAPSE: g{m_gen} rk={m_rk:.4f} (w2={cur_m2:.4f}) "
                    f"eroded back toward bc0={g0_m_rk:.4f} from best_w2={ref_best_rk:.4f}"
                )
        if m_rk is not None and g0_m_rk is not None and m_gen >= 50:
            # Phase-5 fresh runs starting from a strong Stage-2 checkpoint (g0 < 2.45)
            # tolerate Monte Carlo draw noise (+0.045) instead of the BC-anchor +0.005 bar.
            m_bc_margin = 0.045 if g0_m_rk < 2.45 else 0.005
            if m_rk > g0_m_rk + m_bc_margin:
                red.append(
                    f"MORTAL_WORSE_THAN_BC: g{m_gen} rk={m_rk:.4f} > bc0={g0_m_rk:.4f} (+{m_rk - g0_m_rk:.4f})"
                )
        # Over-folding / passive turtling detector on held-out Mortal-v4 gauntlet.
        # High-lambda Houou pro play naturally sits around riichi 18.3%-19.5%, agari 21.5%-22.2%;
        # flag genuine passive turtling below 21.0% agari or 17.5% riichi.
        if m_gen >= 30:

            def _is_mortal_passive(rec: dict[str, Any]) -> bool:
                # Calibrated against Miai C (agari=0.208, riichi=0.173) and Epsilon-Prism
                # (agari=0.201, riichi=0.169) so SOTA disciplined riichi rates never false-RED.
                ag = _as_float(rec.get("agari_rate"))
                ri = _as_float(rec.get("riichi_rate"))
                return (ag is not None and ag < 0.209) or (ri is not None and ri < 0.162)

            if (
                len(m_list) >= 2
                and _is_mortal_passive(m_list[-1])
                and _is_mortal_passive(m_list[-2])
                and m_rk is not None
                and ref_best_rk is not None
                and m_rk > ref_best_rk + 0.030
                and m_rk > 2.445
            ):
                red.append(
                    f"MORTAL_TURTLE_OVERFOLD: g{m_gen} 2 straight passive evals "
                    f"(agari={fmt(m_agari, '.4f')},riichi={fmt(m_riichi, '.4f')},rk={m_rk:.4f})"
                )
            elif (m_agari is not None and m_agari < 0.204) or (
                m_riichi is not None and m_riichi < 0.162
            ):
                yellow.append(
                    f"MORTAL_PASSIVE_DIP: g{m_gen} agari={fmt(m_agari, '.4f')},riichi={fmt(m_riichi, '.4f')}"
                )
        if m_gen >= 20 and m_fuuro is not None:
            # SOTA Miai C (35.2%) & Epsilon-Prism (35.5%) sit in 0.34-0.36; alert only on
            # genuine runaway open-hand call spam.
            if m_fuuro > 0.390:
                red.append(f"MORTAL_FUURO_HIGH: g{m_gen} fuuro_rate={m_fuuro:.4f}(>0.390)")
            elif m_fuuro > 0.370:
                yellow.append(f"MORTAL_FUURO_HIGH: g{m_gen} fuuro_rate={m_fuuro:.4f}(>0.370)")
        if m_gen >= 40 and m_p4 is not None:
            if m_p4 > 0.268:
                red.append(f"MORTAL_P4_HIGH: g{m_gen} p4={m_p4:.4f}(>0.268)")
            elif m_p4 > 0.258:
                yellow.append(f"MORTAL_P4_HIGH: g{m_gen} p4={m_p4:.4f}(>0.258)")
        if m_gen >= 40 and m_hj is not None:
            if m_hj > 0.140:
                red.append(f"MORTAL_HOUJUU_HIGH: g{m_gen} houjuu_rate={m_hj:.4f}(>0.140)")
            elif m_hj > 0.134:
                yellow.append(f"MORTAL_HOUJUU_HIGH: g{m_gen} houjuu_rate={m_hj:.4f}(>0.134)")

    # 19. Systemic yellow-storm escalation (Stage-2 RL; excludes non-training provenance warnings)
    train_yellow = [y for y in yellow if not y.startswith("provenance_")]
    if is_ppo and len(train_yellow) >= 6:
        red.append(f"YELLOW_STORM: {len(train_yellow)} concurrent training YELLOW alerts (>=6)")
