"""ClearML emitters for Stage-2 PPO generation, perf benchmark, and BC DDP init events."""

from __future__ import annotations

import contextlib
import math
from typing import Any

from .charts_diag import _report_fp8_dict
from .charts_eval_bc import _event_dedup_check
from .lifecycle import _as_float, _as_int, _report_auto_extras, _sha256_json


def _report_ppo_gen_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None or gen < 0:
        return False
    if not _event_dedup_check(state, "ppo_gen", str(gen), monotonic_step=gen):
        return False

    logger = task.get_logger()
    diag = rec.get("diag") if isinstance(rec.get("diag"), dict) else {}
    telem = rec.get("telemetry") if isinstance(rec.get("telemetry"), dict) else {}
    consumed: set[str] = set()

    def rep(title: str, series: str, val: Any, mark: str | None = None) -> None:
        if mark:
            consumed.add(mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=gen)

    # 1. PPO/Losses, Entropy, Lambda, KL, Clipping, Integrity Counts (strictly separated by scale/unit)
    if "policy_loss" in rec:
        rep("PPO/Policy Loss", "policy_loss", rec.get("policy_loss"), "policy_loss")
    for key in ("value_loss", "critic_ce_loss", "critic_hl_loss"):
        if key in rec:
            rep("PPO/Value Loss", key, rec.get(key), key)
    if "entropy" in rec:
        rep("PPO/Entropy", "entropy", rec.get("entropy"), "entropy")
    if "win_choice_prob" in rec:
        rep("PPO/Win Choice Prob", "win_choice_prob", rec.get("win_choice_prob"), "win_choice_prob")
    for key in ("lambda", "lambda_sp", "lambda_lg"):
        if key in rec:
            rep("PPO/GRP Lambda", key, rec.get(key), key)

    for key in ("approx_kl", "ep0_approx_kl", "ep1_approx_kl", "ep0_post_opt_kl"):
        if key in rec:
            rep("PPO/Approx KL", key, rec.get(key), key)
    for key in ("ep0_init_kl", "ep0_pre_opt_kl"):
        if key in rec:
            rep("PPO/On-Policy Exactness KL", key, rec.get(key), key)
    if "ep0_pre_opt_max_abs_dlogp" in rec:
        rep(
            "PPO/On-Policy Max dLogP",
            "ep0_pre_opt_max_abs_dlogp",
            rec.get("ep0_pre_opt_max_abs_dlogp"),
            "ep0_pre_opt_max_abs_dlogp",
        )
    ep0_kl, ep1_kl = _as_float(rec.get("ep0_approx_kl")), _as_float(rec.get("ep1_approx_kl"))
    if ep0_kl is not None and ep1_kl is not None and ep0_kl > 0.0:
        rep("PPO/KL Ratio", "ep1_to_ep0_kl_ratio", ep1_kl / max(ep0_kl, 1e-6))

    for key in (
        "clip_fraction",
        "clip_frac",
        "dual_clip_frac",
        "dual_clip_fraction",
        "clip_hi_frac",
        "clip_lo_frac",
        "ep0_clip_frac",
        "ep1_clip_frac",
    ):
        if key in rec:
            rep("PPO/Clipping", key, rec.get(key), key)
    if "actor_kept_frac" in rec:
        rep("PPO/Actor Kept Frac", "actor_kept_frac", rec.get("actor_kept_frac"), "actor_kept_frac")
    for key in (
        "ep0_pre_opt_gt01_rows",
        "archive_overflow",
        "archive_overflows",
        "nonfinite_skips",
        "cand_cap_overflow_dec",
        "critic_skips",
    ):
        if key in rec:
            rep("PPO/Integrity Counts", key, rec.get(key), key)

    # 2. PPO/Ratio
    for key in ("ratio_min", "ratio_max"):
        if key in rec:
            rep("PPO/Ratio", key, rec.get(key), key)

    # 3. PPO/Per-Action Entropy, Alpha, CRN Beta, Weight & G1 Canaries
    for key in (
        "disc_entropy",
        "call_entropy",
        "riichi_entropy",
        "kan_entropy",
        "ent_disc",
        "ent_call",
        "ent_riichi",
        "ent_kan",
        "entropy_disc",
        "entropy_call",
        "entropy_riichi",
        "entropy_kan",
        "ent_cat_disc",
        "ent_cat_call",
        "ent_cat_riichi",
        "ent_cat_kan",
    ):
        if key in rec:
            rep("PPO/Per-Action Entropy", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Per-Action Entropy", key, diag.get(key), f"diag.{key}")
    for key in (
        "alpha_disc",
        "alpha_call",
        "alpha_riichi",
        "alpha_kan",
        "ent_alpha_disc",
        "ent_alpha_call",
        "ent_alpha_riichi",
        "ent_alpha_kan",
    ):
        if key in rec:
            rep("PPO/Adaptive Entropy Alpha", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Adaptive Entropy Alpha", key, diag.get(key), f"diag.{key}")
    for key in (
        "crn_beta_sp",
        "crn_beta_lg",
        "crn_beta_sp1",
        "crn_beta_lg1",
        "crn_beta_1",
        "crn_beta_3",
    ):
        if key in rec:
            rep("PPO/CRN Shrinkage Beta", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/CRN Shrinkage Beta", key, diag.get(key), f"diag.{key}")
    for key in ("w2d_rms", "w2d_max_rms"):
        if key in rec:
            rep("PPO/Weight RMS Health", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Weight RMS Health", key, diag.get(key), f"diag.{key}")
    for key in ("w2d_enc_l2", "w2d_scorer_l2", "w2d_critic_l2", "w2d_belief_l2"):
        if key in rec:
            rep("PPO/Weight L2 Norms", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Weight L2 Norms", key, diag.get(key), f"diag.{key}")
    if "attnres_q_max_abs" in rec:
        rep(
            "PPO/AttnRes Health",
            "attnres_q_max_abs",
            rec.get("attnres_q_max_abs"),
            "attnres_q_max_abs",
        )
    elif "attnres_q_max_abs" in diag:
        rep(
            "PPO/AttnRes Health",
            "attnres_q_max_abs",
            diag.get("attnres_q_max_abs"),
            "diag.attnres_q_max_abs",
        )
    for key in ("g1_min_head_std", "g1_min_head_mean", "g1_max_head_mean"):
        if key in rec:
            rep("PPO/G1 Health Stats", key, rec.get(key), key)
    if "g1_dead_heads" in rec:
        rep("PPO/G1 Dead Heads", "g1_dead_heads", rec.get("g1_dead_heads"), "g1_dead_heads")
    for key in ("enc_win_cos", "score_net_win_cos"):
        if key in rec:
            rep("PPO/Weight Window Cos", key, rec.get(key), key)
    for key in ("enc_l2_snr", "adamw_l2_snr"):
        if key in rec:
            rep("PPO/Weight L2 SNR", key, rec.get(key), key)
    if "score3_w_norm" in rec:
        rep("PPO/Score3 W Norm", "score3_w_norm", rec.get("score3_w_norm"), "score3_w_norm")
    for key in (
        "disc_anchor_kl",
        "call_anchor_kl",
        "riichi_anchor_kl",
        "disc_anchor_kl_abs",
        "call_anchor_kl_abs",
        "riichi_anchor_kl_abs",
    ):
        if key in diag:
            rep("PPO/Per-Action Anchor KL", key, diag.get(key), f"diag.{key}")

    # 4. PPO/Anchor KL & CHORD (strictly separated by unit/scale)
    for key in (
        "anchor_kl",
        "exact_anchor_kl",
        "anchor_kl_rev",
        "anchor_kl_fwd",
        "anchor_kl_jsd",
        "ema_anchor_kl_rev",
        "exact_ema_kl",
        "bc_anchor_kl_rev",
    ):
        if key in rec:
            rep("PPO/Anchor KL", key, rec.get(key), key)
    if "anchor_kl_abs_mean" in diag:
        rep(
            "PPO/Anchor KL",
            "anchor_kl_abs_mean",
            diag.get("anchor_kl_abs_mean"),
            "diag.anchor_kl_abs_mean",
        )
    for key in ("kl_coef", "kl_loss_coef", "beta_ema", "beta_bc"):
        if key in rec:
            rep("PPO/Anchor KL Coefs", key, rec.get(key), key)
    for key in ("anchor_kl_clip_frac", "anchor_kl_pos_frac"):
        if key in diag:
            rep("PPO/Anchor KL Fracs", key, diag.get(key), f"diag.{key}")
    for key in (
        "exact_anchor_kl_gt01",
        "exact_anchor_kl_gt05",
        "anchor_kl_rev_gt01",
        "anchor_kl_rev_gt05",
    ):
        if key in rec:
            rep("PPO/Anchor KL Tail Frac", key, rec.get(key), key)
    for key in ("exact_anchor_kl_max", "anchor_kl_rev_max", "anchor_kl_jsd_max"):
        if key in rec:
            rep("PPO/Anchor KL Max", key, rec.get(key), key)
    if "anchor_kl_max_abs" in diag:
        rep(
            "PPO/Anchor KL Max",
            "anchor_kl_max_abs",
            diag.get("anchor_kl_max_abs"),
            "diag.anchor_kl_max_abs",
        )

    for key in ("chord_ce", "chord_value_loss"):
        if key in rec:
            rep("PPO/CHORD Losses", key, rec.get(key), key)
    if "chord_coef" in rec:
        rep("PPO/CHORD Coef", "chord_coef", rec.get("chord_coef"), "chord_coef")
    if "chord_grad_norm" in rec:
        rep("PPO/CHORD Grad Norm", "chord_grad_norm", rec.get("chord_grad_norm"), "chord_grad_norm")
    for key in ("chord_skips", "chord_games_skipped"):
        if key in rec:
            rep("PPO/CHORD Skips", key, rec.get(key), key)
    if "chord_games_completed" in rec:
        rep(
            "PPO/CHORD Games",
            "chord_games_completed",
            rec.get("chord_games_completed"),
            "chord_games_completed",
        )

    # 4b. FP8
    fp8 = rec.get("fp8")
    if isinstance(fp8, dict):
        _report_fp8_dict(logger, fp8, gen, consumed, prefix="fp8.")

    # 4c. Live Belief & Privileged Critic (split losses vs quality [0,1] vs tiny bias)
    for key in ("b1_loss", "b2_loss", "b2a_loss", "b2b_loss", "b3_loss", "priv_critic_loss"):
        if key in rec:
            rep("PPO/Belief Losses", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Belief Losses", key, diag.get(key), f"diag.{key}")
    for key in ("b2_tenpai_auroc", "b3_hlgauss_ev", "priv_critic_ev"):
        if key in rec:
            rep("PPO/Belief & PrivCritic Quality", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Belief & PrivCritic Quality", key, diag.get(key), f"diag.{key}")
    if "priv_critic_bias" in rec:
        rep(
            "PPO/PrivCritic Bias",
            "priv_critic_bias",
            rec.get("priv_critic_bias"),
            "priv_critic_bias",
        )
    elif "priv_critic_bias" in diag:
        rep(
            "PPO/PrivCritic Bias",
            "priv_critic_bias",
            diag.get("priv_critic_bias"),
            "diag.priv_critic_bias",
        )

    # 5. Critic & Advantages (strictly separated: EV vs Bias vs MSE/Utility vs Weights vs Adv Mean/Std vs Extremes)
    # Check BOTH top-level `rec` (emitted by cli_ppo_v71.cpp) and nested `diag`!
    for key in ("critic_ev", "critic_ev_east", "critic_ev_south", "critic_ev_s4"):
        if key in rec:
            rep("Critic/Explained Variance", key, rec.get(key), key)
        elif key in diag:
            rep("Critic/Explained Variance", key, diag.get(key), f"diag.{key}")
    for key in (
        "critic_bias",
        "sp_critic_bias",
        "lg_critic_bias",
        "critic_bias_east",
        "critic_bias_south",
        "critic_bias_s4",
    ):
        if key in rec:
            rep("Critic/Bias", key, rec.get(key), key)
        elif key in diag:
            rep("Critic/Bias", key, diag.get(key), f"diag.{key}")
    for key in ("critic_mse", "pred_u_mean", "pred_u_std", "real_u_mean", "real_u_std"):
        if key in rec:
            rep("Critic/MSE & Utility Scale", key, rec.get(key), key)
        elif key in diag:
            rep("Critic/MSE & Utility Scale", key, diag.get(key), f"diag.{key}")
    pstd, rstd = _as_float(diag.get("pred_u_std")), _as_float(diag.get("real_u_std"))
    if pstd is not None and rstd is not None and rstd > 0.0:
        rep("Critic/MSE & Utility Scale", "pred_to_real_std_ratio", pstd / max(rstd, 1e-6))
    for key in ("critic_w_min", "critic_w_max"):
        if key in rec:
            rep("Critic/Weights", key, rec.get(key), key)

    for key in (
        "adv_mean",
        "adv_std",
        "raw_adv_mean",
        "raw_adv_std",
        "norm_adv_mean",
        "norm_adv_std",
        "sp_adv_mean",
        "sp_adv_std",
        "lg_adv_mean",
        "lg_adv_std",
        "adv_abs_mean",
        "adv_kept_mean",
        "adv_kept_std",
        "adv_frac_pos",
    ):
        if key in rec:
            rep("Advantages/Mean & Std", key, rec.get(key), key)
        elif key in diag:
            rep("Advantages/Mean & Std", key, diag.get(key), f"diag.{key}")
    for key in (
        "adv_min",
        "adv_max",
        "adv_max_abs",
        "adv_skew",
        "norm_adv_min",
        "norm_adv_max",
        "norm_adv_max_abs",
        "norm_adv_skew",
    ):
        if key in diag:
            rep("Advantages/Extremes & Skew", key, diag.get(key), f"diag.{key}")

    # 6. League Rollout (strictly separated: Mean Rank vs D* vs Delta Pt vs Rank Z)
    rk_null = float(state.get("league_rk_null") or 2.50)
    if "league_mean_rank" in rec:
        rep("League/Mean Rank", "league_mean_rank", rec.get("league_mean_rank"), "league_mean_rank")
    if "league_d_star" in rec:
        rep("League/D-Star", "league_d_star", rec.get("league_d_star"), "league_d_star")
    for key in ("league_delta_pt_10d", "league_delta_pt_7d"):
        if key in rec:
            rep("League/Delta Pt", key, rec.get(key), key)
    opp = rec.get("league_opponent")
    if opp == "bc_anchor.safetensors":
        mr = _as_float(rec.get("league_mean_rank"))
        pt10 = _as_float(rec.get("league_delta_pt_10d"))
        rep("League/vs bc_anchor Mean Rank", "mean_rank", mr)
        rep("League/vs bc_anchor D-Star", "d_star", rec.get("league_d_star"))
        rep("League/vs bc_anchor Delta Pt", "delta_pt_10d", pt10)
        ranks = state.setdefault("bc_anchor_ranks", [])
        pts = state.setdefault("bc_anchor_pt10s", [])
        if mr is not None:
            ranks.append(mr)
            del ranks[:-10]
            rep("League/vs bc_anchor Mean Rank", "mean_rank_ma10", sum(ranks) / len(ranks))
        if pt10 is not None:
            pts.append(pt10)
            del pts[:-10]
            rep("League/vs bc_anchor Delta Pt", "delta_pt_10d_ma10", sum(pts) / len(pts))
        pl = rec.get("league_placements")
        if isinstance(pl, list) and len(pl) == 4:
            consumed.add("league_placements")
            hist_pl = state.setdefault("bc_anchor_placements", [])
            hist_pl.append([int(pl[i]) for i in range(4)])
            del hist_pl[:-20]
            cum_pl = state.setdefault("bc_anchor_cum_pl", [0, 0, 0, 0])
            for i in range(4):
                cum_pl[i] = int(cum_pl[i]) + int(pl[i])
            p20 = [sum(row[i] for row in hist_pl) for i in range(4)]
            t20 = sum(p20)
            if t20 > 0:
                rk20 = sum((i + 1) * p20[i] for i in range(4)) / t20
                pt20 = (90.0 * p20[0] + 45.0 * p20[1] - 180.0 * p20[3]) / t20
                rep("League/vs bc_anchor Mean Rank", "mean_rank_pool20", rk20)
                rep("League/vs bc_anchor Delta Pt", "delta_pt_10d_pool20", pt20)
                rep(
                    "League/vs bc_anchor Rank Z",
                    "rank_z_pool20_vs_null",
                    (rk_null - rk20) / math.sqrt(1.25 / t20),
                )
                if p20[3] > 0:
                    rep(
                        "League/vs bc_anchor D-Star",
                        "d_star_pool20",
                        (90.0 * p20[0] + 45.0 * p20[1]) / (15.0 * p20[3]) - 2.0,
                    )
            tc = sum(cum_pl)
            if tc > 0:
                rkc = sum((i + 1) * cum_pl[i] for i in range(4)) / tc
                rep(
                    "League/vs bc_anchor Rank Z",
                    "rank_z_cum_vs_null",
                    (rk_null - rkc) / math.sqrt(1.25 / tc),
                )
                if cum_pl[3] > 0:
                    rep(
                        "League/vs bc_anchor D-Star",
                        "d_star_cum",
                        (90.0 * cum_pl[0] + 45.0 * cum_pl[1]) / (15.0 * cum_pl[3]) - 2.0,
                    )
    elif isinstance(opp, str) and opp:
        rep("League/vs snapshots Mean Rank", "mean_rank", rec.get("league_mean_rank"))
        rep("League/vs snapshots D-Star", "d_star", rec.get("league_d_star"))
        rep("League/vs snapshots Delta Pt", "delta_pt_10d", rec.get("league_delta_pt_10d"))

    # 7. Gameplay (strictly separated: rates [0,1] vs game length vs decisions/game vs scores vs KL)
    for key in (
        "riichi_take_rate",
        "call_take_rate",
        "kan_take_rate",
        "sp_bust_rate",
        "sp_draw_rate",
        "sp_fourth_rate",
        "fuuro_rate",
        "riichi_rate",
    ):
        if key in rec:
            rep("Gameplay/Rates", key, rec.get(key), key)
        elif key in diag:
            rep("Gameplay/Rates", key, diag.get(key), f"diag.{key}")
    for key in ("mean_rounds_per_game", "mean_legal_actions"):
        if key in diag:
            rep("Gameplay/Game Length & Branching", key, diag.get(key), f"diag.{key}")
    if "sp_dec_per_game" in diag:
        rep(
            "Gameplay/Decisions Per Game",
            "sp_dec_per_game",
            diag.get("sp_dec_per_game"),
            "diag.sp_dec_per_game",
        )
    for key in (
        "act_tedashi",
        "act_tsumogiri",
        "act_riichi",
        "act_riichi_declare",
        "act_riichi_discard",
        "act_chi",
        "act_pon",
        "act_kan",
        "act_ron",
        "act_tsumo",
        "act_pass",
    ):
        if key in diag:
            rep("Gameplay/Actions", key, diag.get(key), f"diag.{key}")
    for key in ("sp_first_score_mean", "sp_fourth_score_mean", "sp_score_std"):
        if key in diag:
            rep("Gameplay/Scores", key, diag.get(key), f"diag.{key}")
    for key in (
        "sp_win_rate",
        "sp_tsumo_rate",
        "sp_houjuu_rate",
        "sp_riichi_rate",
        "opp_riichi_call_take_rate",
        "opp_riichi_riichi_take_rate",
        "opp_riichi_tedashi_frac",
    ):
        if key in rec:
            rep("Gameplay/Combat & Defense", key, rec.get(key), key)
        elif key in diag:
            rep("Gameplay/Combat & Defense", key, diag.get(key), f"diag.{key}")
    if "opp_riichi_anchor_kl_abs" in diag:
        rep(
            "Gameplay/Opp Riichi Anchor KL",
            "opp_riichi_anchor_kl_abs",
            diag.get("opp_riichi_anchor_kl_abs"),
            "diag.opp_riichi_anchor_kl_abs",
        )

    # 8. Optimization & Counts (strictly separated: LR vs Grad Norm vs Clip Frac vs Decisions vs Games vs Steps/Pool)
    for key in ("eff_lr", "enc_lr", "scorer_lr", "critic_lr"):
        if key in rec:
            rep("PPO/Learning Rate", key, rec.get(key), key)
    for key in ("grad_norm", "grad_norm_mean", "grad_norm_max"):
        if key in rec:
            rep("PPO/Grad Norm", key, rec.get(key), key)
    if "grad_clip_frac" in rec:
        rep("PPO/Grad Clip Frac", "grad_clip_frac", rec.get("grad_clip_frac"), "grad_clip_frac")
    for key in (
        "grad_norm_mean",
        "grad_norm_enc_mean",
        "grad_norm_actor_mean",
        "grad_norm_critic_mean",
    ):
        if key in rec:
            rep("PPO/Head Grad Norms", key, rec.get(key), key)
    ge, ga, gc = (
        _as_float(rec.get("grad_norm_enc_mean")),
        _as_float(rec.get("grad_norm_actor_mean")),
        _as_float(rec.get("grad_norm_critic_mean")),
    )
    if ga is not None and gc is not None and ga > 0.0:
        rep("PPO/Head Grad Ratios", "critic_to_actor_grad_ratio", gc / ga)
    if ge is not None and ga is not None and ge > 0.0:
        rep("PPO/Head Grad Ratios", "actor_to_enc_grad_ratio", ga / ge)

    for key in (
        "decisions",
        "trainable_decisions",
        "actor_total",
        "actor_kept",
        "league_turns",
        "league_decisions",
        "cand_cap_max_cands",
    ):
        if key in rec:
            rep("PPO/Decision Counts", key, rec.get(key), key)
    for key in ("games", "sp_games", "lg_games"):
        if key in rec:
            rep("PPO/Game Counts", key, rec.get(key), key)
    if "grp_samples" in rec:
        rep("PPO/GRP Samples", "grp_samples", rec.get("grp_samples"), "grp_samples")
    if "critic_steps" in rec:
        rep("PPO/Critic Steps", "critic_steps", rec.get("critic_steps"), "critic_steps")
    if "pfsp_pool_size" in rec:
        rep("PPO/PFSP Pool Size", "pfsp_pool_size", rec.get("pfsp_pool_size"), "pfsp_pool_size")

    # 8b. Phase-5A VRPO / Q-Boosting & Phase-5B Style/Exploiter scalars (scale-separated).
    for key in ("vrpo_q_loss", "vrpo_q_grad_norm"):
        if key in rec:
            rep("PPO/VRPO Q Head", key, rec.get(key), key)
    for key in ("vrpo_blend", "vrpo_adv_std", "vrpo_q_adv_mean"):
        if key in rec:
            rep("PPO/VRPO Advantage", key, rec.get(key), key)
    for key in ("style_reward_mean", "style_dealt_in_rate"):
        if key in rec:
            rep("PPO/Style Shaping", key, rec.get(key), key)

    # 9. Throughput & Timing (from nested `telemetry` or top-level `rec`)
    for key in ("e2e_wall_dec_per_s", "e2e_dec_per_s", "learner_dec_per_s", "rollout_dec_per_s"):
        if key in telem:
            rep("PPO/Throughput (dec/s)", key, telem.get(key), f"telemetry.{key}")
        elif key in rec:
            rep("PPO/Throughput (dec/s)", key, rec.get(key), key)
    for key in (
        "total_ms",
        "rollout_ms",
        "learner_ms",
        "sp_rollout_ms",
        "league_rollout_ms",
        "anchor_kl_ms",
        "adv_ms",
        "diag_ms",
        "ppo_learn_ms",
        "chord_ms",
        "checkpoint_ms",
        "eval_ms",
        "elapsed_ms",
    ):
        if key in telem:
            rep("PPO/Timing (ms)", key, telem.get(key), f"telemetry.{key}")
        elif key in rec:
            rep("PPO/Timing (ms)", key, rec.get(key), key)

    # Auto-discover any unknown numeric scalars in rec / diag / telemetry / fp8
    _report_auto_extras(logger, "ppo_gen", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_perf_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    step = (
        _as_int(rec.get("iteration"))
        or _as_int(rec.get("step"))
        or int(state.get("current_iter") or 0)
    )
    key = f"{step}:{rec.get('name', rec.get('benchmark', ''))}"
    if not _event_dedup_check(state, "perf_result", key):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()
    perf_groups = (
        ("Perf/Throughput (dec/s)", ("e2e_dec_per_s", "rollout_dec_per_s", "learner_dec_per_s")),
        ("Perf/Latency (ms)", ("fwd_ms", "bwd_ms", "step_ms")),
        ("Perf/Compute (TFLOPS)", ("tflops",)),
        ("Perf/Memory BW (GB/s)", ("mem_bw_gbps",)),
        ("Perf/VRAM Peak (MiB)", ("vram_peak_mib",)),
        ("Perf/Spill (B)", ("spill_bytes_max",)),
    )
    for title, keys in perf_groups:
        for k in keys:
            if k in rec:
                consumed.add(k)
                fv = _as_float(rec.get(k))
                if fv is not None:
                    logger.report_scalar(title, k, fv, iteration=step)
    _report_auto_extras(logger, "perf_result", rec, consumed, step)
    state["current_iter"] = max(int(state.get("current_iter") or 0), step)
    return True


def _report_bc_ddp_init_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    logger = task.get_logger()
    step = int(state.get("current_iter") or 0)
    cfg = {k: v for k, v in rec.items() if k != "event"}
    sig = _sha256_json(cfg)
    if state.get("last_ddp_init_sig") == sig:
        return False
    state["last_ddp_init_sig"] = sig
    with contextlib.suppress(Exception):
        task.connect(cfg, name="DDP_Cluster_Config")
    props: dict[str, str] = {}
    for k in ("backend", "world_size", "nccl_version", "global_batch", "minibatch", "grad_accum"):
        if k in cfg and cfg[k] is not None:
            props[f"ddp_{k}"] = str(cfg[k])
    if props:
        with contextlib.suppress(Exception):
            task.set_user_properties(**props)
    logger.report_text(
        f"[bc_ddp_init iter={step}] backend={cfg.get('backend')} world={cfg.get('world_size')} "
        f"nccl={cfg.get('nccl_version')} devices={cfg.get('devices')} "
        f"mb={cfg.get('minibatch')} ga={cfg.get('grad_accum')} global_batch={cfg.get('global_batch')}",
        level=20,
        print_console=False,
    )
    return True
