"""Calibrated inline TPU alert rules for v7.2 RL training."""

from __future__ import annotations

from typing import Any

import numpy as np


def _check_alerts(
    m: dict[str, float],
    hist: list[dict[str, float]] | None = None,
    *,
    kl_ref_frozen_bc: bool = False,
    ref_reset_every: int = 0,
) -> list[dict[str, Any]]:
    """Calibrated inline TPU alerts aligned 1:1 with `clearml_v72_tailer.py:AlertState`."""
    alerts: list[dict[str, Any]] = []
    g = int(m["gen"])
    from_scratch = bool(m.get("from_scratch", False))
    ent_v = m.get("actor/entropy", m.get("entropy"))
    actor_stepped = bool(m.get("actor_stepped", 0.0) > 0.5) or (
        ent_v is not None and float(ent_v) > 0.0 and ("actor_stepped" not in m)
    )
    recent = (hist[-9:] if hist else []) + [m]
    recent5 = recent[-5:]
    recent20 = (hist[-19:] if hist else []) + [m]
    stepped_recent = [
        x
        for x in recent
        if (x.get("actor_stepped", 0.0) > 0.5)
        or ("actor_stepped" not in x and float(x.get("actor/entropy", x.get("entropy", 0.0))) > 0.0)
    ]

    if m.get("nonfinite", 0.0) > 0.0:
        alerts.append({"level": "RED", "rule": "nonfinite_grad", "gen": g, "val": m["nonfinite"]})
    if float(m.get("kl_rollback_repeat_halt", 0.0)) > 0.5:
        alerts.append(
            {
                "level": "RED",
                "rule": "kl_rollback_repeat_halt",
                "gen": g,
                "val": float(m.get("kl_rollback_consecutive", 2.0)),
            }
        )
    ep0 = abs(float(m.get("ep0_init_kl", 0.0)))
    if ep0 > 2.0e-4:
        alerts.append({"level": "RED", "rule": "ep0_init_kl_spike", "gen": g, "val": ep0})
    elif ep0 > 5.0e-5:
        alerts.append({"level": "YELLOW", "rule": "ep0_init_kl_warn", "gen": g, "val": ep0})

    if "actor/loss_b1" in m:
        b1 = float(m["actor/loss_b1"])
        if b1 > 2.50:
            alerts.append(
                {"level": "RED", "rule": "b1_loss_unnormalized_or_explode", "gen": g, "val": b1}
            )
        elif g >= 50 and b1 > 1.25:
            alerts.append({"level": "YELLOW", "rule": "b1_loss_high", "gen": g, "val": b1})

    if actor_stepped and ent_v is not None and float(ent_v) > 0.0:
        ent = float(ent_v)
        ent_hi_red = 2.80 if (from_scratch and g < 64) else 2.40
        ent_low_yel = 0.18 if (not from_scratch or g >= 2000) else 0.32
        h_call = m.get("hero_call_rate")
        h_rii = m.get("hero_riichi_rate")
        wtr = m.get("win_take_ratio")
        ent_combat_bad = (
            (h_call is not None and (float(h_call) < 0.15 or float(h_call) > 0.55))
            or (h_rii is not None and (float(h_rii) < 0.08 or float(h_rii) > 0.35))
            or (wtr is not None and float(wtr) < 0.90)
        )
        if ent < 0.10 or (ent < 0.22 and ent_combat_bad):
            alerts.append({"level": "RED", "rule": "entropy_collapse", "gen": g, "val": ent})
        elif ent < ent_low_yel:
            alerts.append({"level": "YELLOW", "rule": "entropy_low", "gen": g, "val": ent})
        elif ent > ent_hi_red:
            alerts.append({"level": "RED", "rule": "entropy_explosion", "gen": g, "val": ent})
        elif g >= 2000 and ent > 1.35:
            alerts.append({"level": "YELLOW", "rule": "entropy_high", "gen": g, "val": ent})

    if actor_stepped and "actor/approx_kl" in m:
        akl = abs(float(m["actor/approx_kl"]))
        prev_akl_high = (
            len(stepped_recent) >= 2
            and abs(float(stepped_recent[-2].get("actor/approx_kl", 0.0))) > 0.20
        )
        if akl > 0.50 or (akl > 0.20 and prev_akl_high):
            alerts.append({"level": "RED", "rule": "approx_kl_explode", "gen": g, "val": akl})
        elif akl > 0.05:
            alerts.append({"level": "YELLOW", "rule": "approx_kl_high", "gen": g, "val": akl})

    kl_min_gen = 100 if from_scratch else 50
    if actor_stepped and g >= kl_min_gen and "kl_ema" in m:
        kle_vals = [float(x["kl_ema"]) for x in stepped_recent[-5:] if "kl_ema" in x]
        if len(kle_vals) >= 5:
            mean_kle = sum(kle_vals) / len(kle_vals)
            if kl_ref_frozen_bc:
                kl_ema_red = 1.50
                kl_ema_yel = 0.75
            elif from_scratch and (g < 384) and (int(ref_reset_every) > 0):
                kl_ema_red = 0.80
                kl_ema_yel = 0.40
            else:
                kl_ema_red = 0.35
                kl_ema_yel = 0.15
            if mean_kle > kl_ema_red:
                alerts.append(
                    {"level": "RED", "rule": "kl_ema_divergence", "gen": g, "val": mean_kle}
                )
            elif mean_kle > kl_ema_yel:
                alerts.append(
                    {"level": "YELLOW", "rule": "kl_ema_spike", "gen": g, "val": mean_kle}
                )

    agn = float(m.get("actor_grad_norm", 0.0))
    cgn = float(m.get("critic_grad_norm", 0.0))
    max_gn = max(agn, cgn)
    prev_gn_high = (
        len(recent) >= 2
        and max(
            float(recent[-2].get("actor_grad_norm", 0.0)),
            float(recent[-2].get("critic_grad_norm", 0.0)),
        )
        > 50.0
    )
    if max_gn > 200.0 or (max_gn > 50.0 and prev_gn_high):
        alerts.append(
            {
                "level": "RED",
                "rule": "grad_norm_explode",
                "gen": g,
                "actor_gn": agn,
                "critic_gn": cgn,
            }
        )
    elif max_gn > 10.0:
        alerts.append(
            {
                "level": "YELLOW",
                "rule": "grad_norm_spike",
                "gen": g,
                "actor_gn": agn,
                "critic_gn": cgn,
            }
        )

    if actor_stepped and g >= 30 and "adv_std" in m:
        astd = float(m["adv_std"])
        bad_astd = (astd < 1.0e-4) or (astd > 2.5)
        consec_bad_astd = (
            bad_astd
            and len(stepped_recent) >= 3
            and all(
                (float(x.get("adv_std", 0.1)) < 1.0e-4) or (float(x.get("adv_std", 0.1)) > 2.5)
                for x in stepped_recent[-3:]
                if "adv_std" in x
            )
            and sum(1 for x in stepped_recent[-3:] if "adv_std" in x) >= 3
        )
        if consec_bad_astd:
            alerts.append(
                {"level": "RED", "rule": "adv_std_collapse_or_explode", "gen": g, "val": astd}
            )
        elif astd < 0.02 or astd > 0.80:
            alerts.append({"level": "YELLOW", "rule": "adv_std_anomaly", "gen": g, "val": astd})

    # Calibrated HL-Gauss guard: never false-RED on scratch draws (H(y=0)=1.2431) or uniform init (ln(21)=3.0445)
    hlg_v = m.get("critic/v_hlg_ce", m.get("hlgauss"))
    hlg_min_gen = 100 if from_scratch else 50
    if g >= hlg_min_gen and hlg_v is not None and float(hlg_v) > 0.0:
        hlg = float(hlg_v)
        if hlg < 0.50 or hlg > 3.50:
            alerts.append(
                {"level": "RED", "rule": "hlgauss_collapse_or_explode", "gen": g, "val": hlg}
            )

    min_fork_gen = 250 if from_scratch else 60
    if (
        actor_stepped
        and g >= min_fork_gen
        and len(recent20) >= 16
        and float(m.get("fork_unif_valid", 0.0)) >= 16.0
        and float(m.get("fork_unif_nz", 0.0)) > 0.0
        and "fork_sign_acc" in m
    ):
        nz_recent20 = [
            x
            for x in recent20
            if ("fork_sign_acc" in x)
            and float(x.get("fork_unif_valid", 0.0)) >= 16.0
            and float(x.get("fork_unif_nz", 0.0)) > 0.0
        ]
        tot_unif_nz = sum(float(x.get("fork_unif_nz", 0.0)) for x in nz_recent20)
        if len(nz_recent20) >= 16 and tot_unif_nz >= 256.0:
            fsa_mean = sum(float(x.get("fork_sign_acc", 0.5)) for x in nz_recent20) / len(
                nz_recent20
            )
            fsl_med = float(np.median([float(x.get("fork_gap_slope", 0.0)) for x in nz_recent20]))
            strat_vals: list[float] = []
            for x in nz_recent20:
                sv = x.get("strat_fork_sign_acc", x.get("strat_fsign"))
                if sv is not None and float(x.get("fork_strat_valid", 1.0)) > 0.0:
                    strat_vals.append(float(sv))
            strat_confirmed = (
                True if not strat_vals else ((sum(strat_vals) / len(strat_vals)) < 0.50)
            )
            if fsa_mean < 0.40 and fsl_med < 0.0 and strat_confirmed:
                alerts.append(
                    {
                        "level": "RED",
                        "rule": "fork_sign_inverted",
                        "gen": g,
                        "val": fsa_mean,
                        "slope": fsl_med,
                    }
                )
            elif fsa_mean < 0.46:
                alerts.append(
                    {
                        "level": "YELLOW",
                        "rule": "fork_sign_low",
                        "gen": g,
                        "val": fsa_mean,
                        "slope": fsl_med,
                    }
                )

    ent5_vals = [
        float(x["actor/entropy"])
        for x in recent5
        if "actor/entropy" in x and float(x["actor/entropy"]) > 0.0
    ]
    mean_ent5 = (sum(ent5_vals) / len(ent5_vals)) if ent5_vals else 9.9
    style_guard_active = (
        (not from_scratch and g >= 100)
        or (from_scratch and g >= 400 and mean_ent5 < 0.95)
        or (g >= 2000)
    )
    kyoku_ok = (
        True
        if not any("kyokus_done" in x for x in recent5)
        else (sum(float(x.get("kyokus_done", 0.0)) for x in recent5) >= 64.0)
    )
    if (
        actor_stepped
        and style_guard_active
        and kyoku_ok
        and len(recent5) >= 5
        and ("hero_dealin_per_kyoku" in m or "table_ron_per_kyoku" in m or "dealin_per_kyoku" in m)
    ):
        has_hero_dl = "hero_dealin_per_kyoku" in m and all(
            "hero_dealin_per_kyoku" in x for x in recent5
        )
        hdl_mean = (
            sum(float(x.get("hero_dealin_per_kyoku", 0.13)) for x in recent5) / len(recent5)
            if has_hero_dl
            else None
        )
        tdl_mean = sum(
            float(x.get("table_ron_per_kyoku", x.get("dealin_per_kyoku", 0.4))) for x in recent5
        ) / len(recent5)
        hdl_hi_red = 0.26 if from_scratch else 0.22
        tdl_hi_red = 0.72 if from_scratch else 0.64
        if (hdl_mean is not None and hdl_mean > hdl_hi_red) or (tdl_mean > tdl_hi_red):
            alerts.append(
                {
                    "level": "RED",
                    "rule": "dealin_spike",
                    "gen": g,
                    "val": hdl_mean
                    if (hdl_mean is not None and hdl_mean > hdl_hi_red)
                    else tdl_mean,
                    **({"hero_dealin_per_kyoku": hdl_mean} if hdl_mean is not None else {}),
                    "table_ron_per_kyoku": tdl_mean,
                }
            )
        elif (hdl_mean is not None and hdl_mean > 0.18) or (tdl_mean > 0.58):
            alerts.append(
                {
                    "level": "YELLOW",
                    "rule": "dealin_drift_warn",
                    "gen": g,
                    "val": hdl_mean if (hdl_mean is not None and hdl_mean > 0.18) else tdl_mean,
                    **({"hero_dealin_per_kyoku": hdl_mean} if hdl_mean is not None else {}),
                    "table_ron_per_kyoku": tdl_mean,
                }
            )

    critic_div_min_gen = 100 if from_scratch else 50
    if g >= critic_div_min_gen and float(m.get("critic/q_act_rk4_ce", 0.0)) > 1.45:
        alerts.append(
            {"level": "RED", "rule": "critic_divergence", "gen": g, "val": m["critic/q_act_rk4_ce"]}
        )

    tv_unif_n = float(m.get("tv_unif_n", m.get("tv_heldout_fill", 0.0)))
    if g >= 100 and tv_unif_n >= 128.0 and "tv_unif/tv_q_rk4_ce" in m:
        tv_ce = float(m["tv_unif/tv_q_rk4_ce"])
        tv_mse = float(m.get("tv_unif/tv_q_mse", 0.0))
        if tv_ce > 1.48 or tv_mse > 0.65:
            alerts.append({"level": "RED", "rule": "tv_critic_divergence", "gen": g, "val": tv_ce})
        tv_tr_ce = float(m.get("tv/tv_q_rk4_ce", m.get("tv_rk4_ce", 0.0)))
        if tv_tr_ce > 0.0 and float(m.get("tv_active", 0.0)) > 0.0:
            gaps = [
                (
                    float(x.get("tv_unif/tv_q_rk4_ce", 0.0))
                    - float(x.get("tv/tv_q_rk4_ce", x.get("tv_rk4_ce", 0.0)))
                )
                for x in recent[-10:]
                if float(x.get("tv_unif_n", x.get("tv_heldout_fill", 0.0))) >= 128.0
                and float(x.get("tv/tv_q_rk4_ce", x.get("tv_rk4_ce", 0.0))) > 0.0
                and float(x.get("tv_unif/tv_q_rk4_ce", 0.0)) > 0.0
            ]
            if len(gaps) >= 10:
                gap_mean = sum(gaps) / len(gaps)
                if gap_mean > 0.28:
                    alerts.append(
                        {
                            "level": "RED",
                            "rule": "tv_overfit_gap",
                            "gen": g,
                            "val": gap_mean,
                            "train_ce": tv_tr_ce,
                            "unif_ce": tv_ce,
                        }
                    )
                elif gap_mean > 0.18:
                    alerts.append(
                        {
                            "level": "YELLOW",
                            "rule": "tv_overfit_gap",
                            "gen": g,
                            "val": gap_mean,
                            "train_ce": tv_tr_ce,
                            "unif_ce": tv_ce,
                        }
                    )
    return alerts
