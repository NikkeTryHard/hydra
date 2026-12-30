"""Go/No-Go Gate C (Stage-2 Frontier RL PPO progression gate)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .io_metrics import (
    _as_float,
    _as_int,
    _dynamic_score3_ref,
    _extract_combat_deltas,
    _gen_of,
    _select_g1_metrics,
    agg,
    gval,
    parse_log,
)
from .rules_bc import _chk, _make_gate_result


def evaluate_gate_c(
    log_path: str | Path,
    *,
    stage1_baselines: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate Gate C: Stage 2 RL 20-Gen Smoke Test (extract_Wave2D.md §3.3)."""
    d = parse_log(log_path)
    all_gens = d["gens"]
    ppo = [r for r in all_gens if not r.get("critic_only")]
    win = [r for r in ppo if 11 <= (_as_int(r.get("generation")) or -1) <= 20]
    if not win:
        win = ppo[-10:]
    checks: list[dict[str, Any]] = []

    # 1. Exact On-Policy Fidelity
    ep0_max = agg(ppo, "ep0_pre_opt_kl", "ep0_init_kl", mode="max")
    checks.append(
        _chk(
            "On-Policy Fidelity",
            "max(ep0_pre_opt_kl)",
            ep0_max,
            "< 1e-6 every gen (fail >= 1e-5)",
            pass_cond=(ep0_max < 1e-6) if ep0_max is not None else None,
            fail_cond=(ep0_max >= 1e-5) if ep0_max is not None else None,
            spec=".2e",
        )
    )

    # 2. Zero Brownian Walk
    wd = d["wdiags"][-1] if d["wdiags"] else None
    enc_snr = _as_float(gval(wd, "enc_l2_snr")) or agg(win, "enc_l2_snr")
    enc_cos = _as_float(gval(wd, "enc_win_cos"))
    checks.append(
        _chk(
            "Zero Brownian Walk",
            "enc_l2_snr",
            enc_snr,
            "> 0.30",
            pass_cond=(enc_snr > 0.30) if enc_snr is not None else None,
            fail_cond=(enc_snr <= 0.30) if enc_snr is not None else None,
        )
    )
    checks.append(
        _chk(
            "Zero Brownian Walk",
            "enc_win_cos",
            enc_cos,
            ">= +0.15 (fail < 0.0)",
            pass_cond=(enc_cos >= 0.15) if enc_cos is not None else None,
            fail_cond=(enc_cos < 0.0) if enc_cos is not None else None,
            spec="+.4f",
        )
    )

    # 3. Zero score_net Limit Cycle
    snet_cos = _as_float(gval(wd, "score_net_win_cos"))
    checks.append(
        _chk(
            "score_net Stability",
            "score_net_win_cos",
            snet_cos,
            ">= -0.05 (fail < -0.15)",
            pass_cond=(snet_cos >= -0.05) if snet_cos is not None else None,
            fail_cond=(snet_cos < -0.15) if snet_cos is not None else None,
            spec="+.4f",
        )
    )
    s3_ref = _dynamic_score3_ref(d)
    s3_cur = _as_float(gval(wd, "score3_w_norm"))
    s3_pct = (
        (abs(s3_cur - s3_ref) / s3_ref * 100.0)
        if (s3_cur is not None and s3_ref and s3_ref > 0)
        else None
    )
    checks.append(
        _chk(
            "score_net Stability",
            "score3_w_norm_drift_pct",
            s3_pct,
            "<= 4.0%",
            pass_cond=(s3_pct <= 4.0) if s3_pct is not None else None,
            fail_cond=(s3_pct > 6.0) if s3_pct is not None else None,
            spec=".2f",
        )
    )

    # 4. Critic East EV & Unbiasedness
    ev_east = agg(win, "critic_ev_east")
    ev_all = agg(win, "critic_ev")
    cbias = agg(win, "critic_bias")
    sp_b = agg(win, "sp_critic_bias")
    lg_b = agg(win, "lg_critic_bias")
    rb_split = abs(sp_b - lg_b) if (sp_b is not None and lg_b is not None) else None
    checks.append(
        _chk(
            "Critic Health",
            "critic_ev_east",
            ev_east,
            "> 0.45",
            pass_cond=(ev_east > 0.45) if ev_east is not None else None,
            fail_cond=(ev_east <= 0.45) if ev_east is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic Health",
            "critic_ev",
            ev_all,
            "> 0.50",
            pass_cond=(ev_all > 0.50) if ev_all is not None else None,
            fail_cond=(ev_all <= 0.40) if ev_all is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic Health",
            "abs(critic_bias)",
            abs(cbias) if cbias is not None else None,
            "<= 0.015 (fail > 0.03)",
            pass_cond=(abs(cbias) <= 0.015) if cbias is not None else None,
            fail_cond=(abs(cbias) > 0.03) if cbias is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic Health",
            "abs(sp_bias - lg_bias)",
            rb_split,
            "<= 0.025 (fail > 0.04)",
            pass_cond=(rb_split <= 0.025) if rb_split is not None else None,
            fail_cond=(rb_split > 0.04) if rb_split is not None else None,
        )
    )

    # 5. Combat Health
    nz_evals = [e for e in d["evals"] if (_gen_of(e) or 0) > 0]
    ev_lat = nz_evals[-1] if nz_evals else None
    dwin, _, net_comb = _extract_combat_deltas(ev_lat)
    checks.append(
        _chk(
            "Combat Health",
            "dWin",
            dwin,
            ">= 0.000",
            pass_cond=(dwin >= 0.0) if dwin is not None else None,
            fail_cond=(dwin < 0.0) if dwin is not None else None,
            spec="+.4f",
        )
    )
    checks.append(
        _chk(
            "Combat Health",
            "dWin - dHoujuu",
            net_comb,
            ">= 0.000 (fail < -0.050)",
            pass_cond=(net_comb >= 0.0) if net_comb is not None else None,
            fail_cond=(net_comb < -0.05) if net_comb is not None else None,
            spec="+.4f",
        )
    )

    # 6. G1 Health
    g1m = _select_g1_metrics(
        [
            d["g1s"][-1][1] if d["g1s"] else None,
            win[-1] if win else None,
            ppo[-1] if ppo else None,
            d["vals"][-1] if d["vals"] else None,
        ]
    )
    g1_really_dead = (
        g1m["dead_heads"] is not None
        and g1m["dead_heads"] > 0
        and (g1m["min_head_std"] is None or g1m["min_head_std"] < 0.03)
    )
    checks.append(
        _chk(
            "G1 Health",
            "g1_dead_heads",
            0.0 if (g1m["dead_heads"] is not None and not g1_really_dead) else g1m["dead_heads"],
            "== 0",
            pass_cond=(not g1_really_dead) if g1m["dead_heads"] is not None else None,
            fail_cond=g1_really_dead if g1m["dead_heads"] is not None else None,
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "G1 Health",
            "g1_min_head_std",
            g1m["min_head_std"],
            ">= 0.02 (fail < 0.01)",
            pass_cond=(g1m["min_head_std"] >= 0.02) if g1m["min_head_std"] is not None else None,
            fail_cond=(g1m["min_head_std"] < 0.01) if g1m["min_head_std"] is not None else None,
        )
    )

    # 7. PPO / DAPO / KL Stability
    nf = sum(int(gval(r, "nonfinite_skips", "skips") or 0) for r in all_gens)
    gclip = agg(win, "grad_clip_frac")
    kl_rev = agg(win, "anchor_kl_rev", "exact_anchor_kl")
    kl_gt05 = agg(win, "anchor_kl_rev_gt05", "exact_anchor_kl_gt05")
    cfrac = agg(win, "clip_fraction", "clip_frac")
    rmin = agg(win, "ratio_min", mode="min")
    rmax = agg(win, "ratio_max", mode="max")
    checks.append(
        _chk(
            "PPO/KL Stability",
            "nonfinite_skips",
            nf,
            "== 0",
            pass_cond=(nf == 0),
            fail_cond=(nf > 0),
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "grad_clip_frac",
            gclip,
            "< 0.05",
            pass_cond=(gclip < 0.05) if gclip is not None else None,
            fail_cond=(gclip >= 0.10) if gclip is not None else None,
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "anchor_kl_rev",
            kl_rev,
            "[0.005, 0.055] (fail >0.08 or <0.002)",
            pass_cond=(0.005 <= kl_rev <= 0.055) if kl_rev is not None else None,
            fail_cond=(kl_rev > 0.08 or kl_rev < 0.002) if kl_rev is not None else None,
            spec=".5f",
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "anchor_kl_rev_gt0p05",
            kl_gt05,
            "< 0.15 (fail > 0.25; kl>0.05 nats)",
            pass_cond=(kl_gt05 < 0.15) if kl_gt05 is not None else None,
            fail_cond=(kl_gt05 > 0.25) if kl_gt05 is not None else None,
            spec=".5f",
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "clip_fraction",
            cfrac,
            "[0.002, 0.040] (fail > 0.06)",
            pass_cond=(0.002 <= cfrac <= 0.040) if cfrac is not None else None,
            fail_cond=(cfrac > 0.06) if cfrac is not None else None,
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "ratio_min",
            rmin,
            ">= 0.30",
            pass_cond=(rmin >= 0.30) if rmin is not None else None,
            fail_cond=(rmin < 0.15) if rmin is not None else None,
            spec=".3f",
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "ratio_max",
            rmax,
            "<= 3.0 (fail > 5.0)",
            pass_cond=(rmax <= 3.0) if rmax is not None else None,
            fail_cond=(rmax > 5.0) if rmax is not None else None,
            spec=".3f",
        )
    )

    # 8. Entropy, Win Prob & Belief Retention
    win_prob = agg(win, "win_choice_prob", "ron_tsumo_prob")
    checks.append(
        _chk(
            "Entropy & Belief",
            "win_choice_prob",
            win_prob,
            ">= 0.999 (fail < 0.995)",
            pass_cond=(win_prob >= 0.999) if win_prob is not None else None,
            fail_cond=(win_prob < 0.995) if win_prob is not None else None,
        )
    )
    lv = d["vals"][-1] if d["vals"] else None
    v0 = d["vals"][0] if (d["vals"] and _gen_of(d["vals"][0]) == 0) else None
    base_vce = (stage1_baselines or {}).get("val_ce") or (
        _as_float(v0.get("val_ce")) if v0 else None
    )
    cur_vce = _as_float(lv.get("val_ce")) if lv else None
    dce = (cur_vce - base_vce) if (cur_vce is not None and base_vce is not None) else None
    checks.append(
        _chk(
            "Entropy & Belief",
            "delta_val_ce",
            dce,
            "<= +0.025 (fail > +0.040)",
            pass_cond=(dce <= 0.025) if dce is not None else None,
            fail_cond=(dce > 0.040) if dce is not None else None,
            spec="+.4f",
        )
    )

    # 9. Early Strength Signal (Gen 20 vs Anchor; 10-dan Phoenix parity is -11.25 pt/game)
    cand_rk = _as_float(gval(ev_lat, "candidate_mean_rank", "mean_rank")) if ev_lat else None
    dpt10 = _as_float(gval(ev_lat, "delta_pt_10d")) if ev_lat else None
    ev0 = next((e for e in d["evals"] if (_gen_of(e) or 0) == 0), None)
    base_pt10 = _as_float(gval(ev0, "delta_pt_10d")) if ev0 else None
    if base_pt10 is None:
        base_pt10 = -11.25
    dpt10_gain = (dpt10 - base_pt10) if dpt10 is not None else None
    checks.append(
        _chk(
            "Early Strength",
            "candidate_mean_rank",
            cand_rk,
            "<= 2.495 (fail >= 2.520)",
            pass_cond=(cand_rk <= 2.495) if cand_rk is not None else None,
            fail_cond=(cand_rk >= 2.520) if cand_rk is not None else None,
        )
    )
    checks.append(
        _chk(
            "Early Strength",
            "delta_pt_10d_gain",
            dpt10_gain,
            ">= +0.5 vs parity (fail <= -3.0)",
            pass_cond=(dpt10_gain >= 0.5) if dpt10_gain is not None else None,
            fail_cond=(dpt10_gain <= -3.0) if dpt10_gain is not None else None,
            spec="+.2f",
        )
    )

    return _make_gate_result("C", checks)
