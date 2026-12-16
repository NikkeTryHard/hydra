"""ClearML scalar/table chart emitters for eval, val-BC, BC chunks, and BC completion."""

from __future__ import annotations

import contextlib
from typing import Any

from .lifecycle import (
    _as_flag,
    _as_float,
    _as_int,
    _report_auto_extras,
)


def _eval_title_for(rec: dict[str, Any]) -> tuple[str, str]:
    """Return tier/opponent-scoped (main_title, combat_title) — ZERO hardcoded (1024g)!"""
    ev = str(rec.get("event") or "").lower()
    tier = str(rec.get("tier") or rec.get("eval_tier") or rec.get("eval_kind") or "").lower()
    opp = str(rec.get("opponent") or rec.get("opponent_role") or "").lower()
    if "mortal" in opp or "mortal" in tier or ev == "gauntlet_result":
        return "Eval/Mortal_v4", "Eval/Mortal_v4_Combat"
    if ev == "ppo_eval_audit" or "audit" in tier or "audit" in opp:
        return "Eval/TierA_Audit_1v3", "Eval/TierA_Audit_1v3_Combat"
    if (
        ev == "ppo_eval_prev_best"
        or "prev_best" in tier
        or "prev_best" in opp
        or opp == "previous_best"
    ):
        return "Eval/TierA_PrevBest_1v3", "Eval/TierA_PrevBest_1v3_Combat"
    if ev == "ppo_eval_holdout" or "holdout" in tier or "tier_b" in tier or "tierb" in tier:
        return "Eval/TierB_Holdout", "Eval/TierB_Holdout_Combat"
    if ev == "eval_v71" and not tier and not opp:
        return "Eval/Standalone_v71", "Eval/Standalone_v71_Combat"
    return "Eval/TierA_Anchor_1v3", "Eval/TierA_Anchor_1v3_Combat"


def _event_dedup_check(
    state: dict[str, Any],
    bucket: str,
    key: str,
    *,
    monotonic_step: int | None = None,
    monotonic_bucket: str | None = None,
    allow_equal_step: bool = False,
) -> bool:
    seen = state.setdefault("logged_events", {}).setdefault(bucket, [])
    if key in seen:
        return False
    if monotonic_step is not None:
        hw_key = monotonic_bucket or bucket
        hw_map = state.setdefault("bucket_high_water", {})
        hw = _as_int(hw_map.get(hw_key))
        if hw is None and hw_key == bucket:
            for prev in seen:
                pv = _as_int(prev)
                if pv is not None and (hw is None or pv > hw):
                    hw = pv
        if hw is not None:
            hw_map[hw_key] = hw
            if (monotonic_step < hw) if allow_equal_step else (monotonic_step <= hw):
                return False
        hw_map[hw_key] = monotonic_step if hw is None else max(hw, monotonic_step)
    seen.append(key)
    return True


def _report_eval_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    ev_name = str(rec.get("event") or "ppo_anchor_eval")
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    main_title, _combat_title = _eval_title_for(rec)
    dedup_key = f"{main_title}:{gen}:{rec.get('eval_seed', '')}"
    if not _event_dedup_check(
        state,
        "evals",
        dedup_key,
        monotonic_step=gen,
        monotonic_bucket=f"evals:{main_title}",
        allow_equal_step=True,
    ):
        return False

    logger = task.get_logger()
    consumed: set[str] = {"eval_seed"}

    def rep(title: str, series: str, val: Any, key_mark: str | None = None) -> None:
        if key_mark:
            consumed.add(key_mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=gen)

    # Scale-pure Eval charts: never mix Delta Pt / D* / Mean Rank / Rank Delta / Rates / Counts / Timing / Scores.
    for key in (
        "delta_pt_10d",
        "delta_pt_9d",
        "delta_pt_7d",
        "best_delta_pt_10d",
        "prev_best_delta_pt_10d",
    ):
        if key in rec:
            rep(f"{main_title}/Delta Pt", key, rec.get(key), key)

    for key in ("d_star_phoenix", "stable_rank_phoenix", "d_star"):
        if key in rec:
            rep(f"{main_title}/D-Star Phoenix", key, rec.get(key), key)

    for key in ("candidate_mean_rank", "mean_rank"):
        if key in rec:
            rep(f"{main_title}/Mean Rank", key, rec.get(key), key)

    for key in ("rank_delta", "se_rank_delta", "fixed_vs_rotated_gap"):
        if key in rec:
            rep(f"{main_title}/Rank Delta", key, rec.get(key), key)

    for key in ("promoted", "is_best"):
        if key in rec:
            consumed.add(key)
            flag_v = _as_flag(rec.get(key))
            if flag_v is not None:
                logger.report_scalar(f"{main_title}/Promotion", key, flag_v, iteration=gen)

    for key in ("wall_blocks", "completed_hanchan", "n_hanchans"):
        if key in rec:
            rep(f"{main_title}/Eval Counts", key, rec.get(key), key)

    if "elapsed_ms" in rec:
        rep(f"{main_title}/Eval Timing (ms)", "elapsed_ms", rec.get("elapsed_ms"), "elapsed_ms")
    if "wall_sec" in rec:
        rep(f"{main_title}/Eval Runtime (s)", "wall_sec", rec.get("wall_sec"), "wall_sec")
    if "hanchans_per_sec" in rec:
        rep(
            f"{main_title}/Eval Throughput (g/s)",
            "hanchans_per_sec",
            rec.get("hanchans_per_sec"),
            "hanchans_per_sec",
        )

    for key in ("score_conservation_errors", "illegal_reaction_count", "p4_zero_replicates"):
        if key in rec:
            rep(f"{main_title}/Eval Integrity Errors", key, rec.get(key), key)

    for ci_key, chart_sub, lo_lbl, hi_lbl in (
        ("ci_95", "Rank Delta", "rank_delta_ci_lo", "rank_delta_ci_hi"),
        ("d_star_ci_95", "D-Star Phoenix", "d_star_ci_lo", "d_star_ci_hi"),
        ("d_star_ci95", "D-Star Phoenix", "d_star_ci_lo", "d_star_ci_hi"),
        ("pt10_ci_95", "Delta Pt", "pt10_ci_lo", "pt10_ci_hi"),
        ("delta_pt_10d_ci95", "Delta Pt", "pt10_ci_lo", "pt10_ci_hi"),
    ):
        ci = rec.get(ci_key)
        if isinstance(ci, list) and len(ci) == 2:
            consumed.add(ci_key)
            rep(f"{main_title}/{chart_sub}", lo_lbl, ci[0])
            rep(f"{main_title}/{chart_sub}", hi_lbl, ci[1])
    if "ci_low" in rec or "ci_high" in rec:
        if "ci_low" in rec:
            rep(f"{main_title}/Rank Delta", "rank_delta_ci_lo", rec.get("ci_low"), "ci_low")
        if "ci_high" in rec:
            rep(f"{main_title}/Rank Delta", "rank_delta_ci_hi", rec.get("ci_high"), "ci_high")

    completed = _as_float(rec.get("completed_hanchan") or rec.get("n_hanchans")) or 0.0
    placements = rec.get("placements_first_to_fourth") or rec.get("rank_counts")
    if isinstance(placements, list) and len(placements) == 4:
        consumed.add("placements_first_to_fourth")
        consumed.add("rank_counts")
        tot = completed if completed > 0 else float(sum(int(x) for x in placements))
        if tot > 0:
            pl_rows = [["Place", "Count", "Rate (%)"]]
            for idx, lbl in enumerate(("p1_rate", "p2_rate", "p3_rate", "p4_rate")):
                rate = float(placements[idx]) / tot
                rep(f"{main_title}/Placement Rates", lbl, rate)
                pl_rows.append(
                    [
                        f"{idx + 1}st"
                        if idx == 0
                        else f"{idx + 1}th"
                        if idx == 3
                        else ("2nd" if idx == 1 else "3rd"),
                        str(placements[idx]),
                        f"{rate * 100:.2f}",
                    ]
                )
            with contextlib.suppress(Exception):
                logger.report_table(
                    title=f"{main_title}/Placements",
                    series=f"iter_{gen}",
                    iteration=gen,
                    table_plot=pl_rows,
                )

    seat_ranks = rec.get("rank_by_focal_seat")
    if isinstance(seat_ranks, list) and len(seat_ranks) == 4:
        consumed.add("rank_by_focal_seat")
        for idx in range(4):
            rep(f"{main_title}/Mean Rank", f"seat{idx}_rank", seat_ranks[idx])

    round_labels = ("E1_E2", "E3_E4", "S1_S2", "S3_S4")
    for arr_key, side_pfx in (("cand_fuuro_by_round", "cand"), ("ref_fuuro_by_round", "ref")):
        arr = rec.get(arr_key)
        if isinstance(arr, list) and len(arr) == 4:
            consumed.add(arr_key)
            for idx, rlbl in enumerate(round_labels):
                rep(f"{main_title}/Fuuro By Round", f"{side_pfx}_{rlbl}", arr[idx])

    for key in ("riichi_rate", "call_rate"):
        if key in rec:
            rep(f"{main_title}/Combat Strategy & Defense Rates", key, rec.get(key), key)

    # Direct top-level dWin/dHoujuu (and eval_v71 snake_case aliases)
    direct_dwin = _as_float(rec.get("dWin"))
    if "dWin" in rec:
        consumed.add("dWin")
    if direct_dwin is None and "d_win" in rec:
        direct_dwin = _as_float(rec.get("d_win"))
    if "d_win" in rec:
        consumed.add("d_win")

    direct_dhj = _as_float(rec.get("dHoujuu"))
    if "dHoujuu" in rec:
        consumed.add("dHoujuu")
    if direct_dhj is None and "d_houjuu" in rec:
        direct_dhj = _as_float(rec.get("d_houjuu"))
    if "d_houjuu" in rec:
        consumed.add("d_houjuu")

    combat = rec.get("combat")
    if isinstance(combat, dict):
        for key in ("cand_mean_score", "ref_mean_score"):
            if key in combat:
                rep(f"{main_title}/Combat Mean Score", key, combat.get(key), f"combat.{key}")
        c_sc, r_sc = (
            _as_float(combat.get("cand_mean_score")),
            _as_float(combat.get("ref_mean_score")),
        )
        if c_sc is not None and r_sc is not None:
            rep(f"{main_title}/Combat Score Diff", "score_diff", c_sc - r_sc)

        for key in (
            "cand_win_per_game",
            "ref_win_per_game",
            "cand_ron_per_game",
            "ref_ron_per_game",
            "cand_tsumo_per_game",
            "ref_tsumo_per_game",
            "cand_houjuu_per_game",
            "ref_houjuu_per_game",
        ):
            if key in combat:
                rep(
                    f"{main_title}/Combat Win & Houjuu Rates", key, combat.get(key), f"combat.{key}"
                )

        for key in (
            "cand_riichi_rate",
            "ref_riichi_rate",
            "cand_call_rate",
            "ref_call_rate",
            "cand_opp_riichi_call_rate",
            "ref_opp_riichi_call_rate",
            "cand_bust_rate",
            "ref_bust_rate",
            "cand_tedashi_frac",
            "ref_tedashi_frac",
        ):
            if key in combat:
                rep(
                    f"{main_title}/Combat Strategy & Defense Rates",
                    key,
                    combat.get(key),
                    f"combat.{key}",
                )

        c_win = _as_float(combat.get("cand_win_per_game"))
        r_win = _as_float(combat.get("ref_win_per_game"))
        c_ron, c_ts = (
            _as_float(combat.get("cand_ron_per_game")),
            _as_float(combat.get("cand_tsumo_per_game")),
        )
        r_ron, r_ts = (
            _as_float(combat.get("ref_ron_per_game")),
            _as_float(combat.get("ref_tsumo_per_game")),
        )
        c_hj, r_hj = (
            _as_float(combat.get("cand_houjuu_per_game")),
            _as_float(combat.get("ref_houjuu_per_game")),
        )
        if c_win is None and c_ron is not None and c_ts is not None:
            c_win = c_ron + c_ts
            rep(f"{main_title}/Combat Win & Houjuu Rates", "cand_win_per_game", c_win)
        if r_win is None and r_ron is not None and r_ts is not None:
            r_win = r_ron + r_ts
            rep(f"{main_title}/Combat Win & Houjuu Rates", "ref_win_per_game", r_win)
        if direct_dwin is None and c_win is not None and r_win is not None:
            direct_dwin = c_win - r_win
        if direct_dhj is None and c_hj is not None and r_hj is not None:
            direct_dhj = c_hj - r_hj

    if direct_dwin is not None:
        rep(f"{main_title}/Combat Deltas", "dWin", direct_dwin)
    if direct_dhj is not None:
        rep(f"{main_title}/Combat Deltas", "dHoujuu", direct_dhj)
    if direct_dwin is not None and direct_dhj is not None:
        rep(f"{main_title}/Combat Deltas", "dWin_minus_dHoujuu", direct_dwin - direct_dhj)

    _report_auto_extras(logger, ev_name, rec, consumed, gen)
    logger.report_text(
        f"[{main_title} iter={gen}] blocks={rec.get('wall_blocks')} games={rec.get('completed_hanchan') or rec.get('n_hanchans')} "
        f"rk={rec.get('candidate_mean_rank') or rec.get('mean_rank')} dRk={rec.get('rank_delta')} "
        f"D*={rec.get('d_star_phoenix') or rec.get('stable_rank_phoenix') or rec.get('d_star')} pt10={rec.get('delta_pt_10d')}",
        print_console=False,
    )
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_val_bc_event(
    task: Any, rec: dict[str, Any], state: dict[str, Any], *, is_bc: bool = False
) -> bool:
    ev_name = str(rec.get("event") or ("bc_val" if is_bc else "ppo_val_bc"))
    step = _as_int(rec.get("generation")) if not is_bc else None
    if step is None and not is_bc:
        step = _as_int(rec.get("done_generations"))
    if step is None:
        step = _as_int(rec.get("opt_step"))
    if step is None:
        step = _as_int(rec.get("step"))
    if step is None:
        step = _as_int(rec.get("chunk")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, f"val_{ev_name}", str(step), monotonic_step=step):
        return False

    logger = task.get_logger()
    consumed: set[str] = set()
    prefix = "BC Val" if is_bc else "Val BC"

    def rep(title: str, series: str, val: Any, mark: str | None = None) -> None:
        if mark:
            consumed.add(mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=step)

    for key in ("val_ce", "train_ce", "best_val_ce", "val_entropy", "train_entropy"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Loss", key, rec.get(key), key)
    if "ce_gap" in rec:
        rep(f"{prefix}/Houou 2026 CE Gap", "ce_gap", rec.get("ce_gap"), "ce_gap")
    for key in ("val_top1", "val_top3"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Accuracy", key, rec.get(key), key)
    for key in ("val_ms", "elapsed_ms"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Timing (ms)", key, rec.get(key), key)
    for key in ("val_decisions", "val_trainable"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Eval Counts", key, rec.get(key), key)
    if "val_bc_games_completed" in rec:
        rep(
            f"{prefix}/Houou 2026 Games",
            "val_bc_games_completed",
            rec.get("val_bc_games_completed"),
            "val_bc_games_completed",
        )
    if "decisions_seen" in rec:
        rep(
            f"{prefix}/Houou 2026 Total Decisions",
            "decisions_seen",
            rec.get("decisions_seen"),
            "decisions_seen",
        )
    for key in ("val_bc_games_skipped", "nonfinite_skips"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Skips", key, rec.get(key), key)
    if "eff_lr" in rec:
        rep(f"{prefix}/Learning Rate", "eff_lr", rec.get("eff_lr"), "eff_lr")
    if "grad_norm" in rec:
        rep(f"{prefix}/Grad Norm", "grad_norm", rec.get("grad_norm"), "grad_norm")
    if "train_dec_per_s" in rec:
        rep(
            f"{prefix}/Throughput (dec/s)",
            "train_dec_per_s",
            rec.get("train_dec_per_s"),
            "train_dec_per_s",
        )
    if "epoch_pct" in rec:
        rep(f"{prefix}/Epoch (%)", "epoch_pct", rec.get("epoch_pct"), "epoch_pct")

    for key in ("val_discard_ce", "val_call_ce", "val_riichi_ce"):
        if key in rec:
            rep(f"{prefix}/Per-Action CE", key, rec.get(key), key)
    for key in (
        "val_discard_top1",
        "val_discard_top3",
        "val_call_top1",
        "val_call_f1",
        "val_call_prec",
        "val_call_rec",
        "val_riichi_top1",
        "val_riichi_f1",
        "val_riichi_prec",
        "val_riichi_rec",
    ):
        if key in rec:
            rep(f"{prefix}/Per-Action Acc & F1", key, rec.get(key), key)
    for key in ("val_discard_n", "val_call_n", "val_riichi_n"):
        if key in rec:
            rep(f"{prefix}/Per-Action Counts", key, rec.get(key), key)

    for key in ("val_value_loss", "train_value_loss", "val_brier", "val_value_top1"):
        if key in rec:
            rep(f"{prefix}/Critic Loss", key, rec.get(key), key)
    p_mean = rec.get("val_p_mean")
    if isinstance(p_mean, list) and len(p_mean) == 4:
        consumed.add("val_p_mean")
        for idx, lbl in enumerate(("p_1st", "p_2nd", "p_3rd", "p_4th")):
            rep(f"{prefix}/Critic Rank Balance", lbl, p_mean[idx])

    for key in (
        "val_logit_std",
        "val_logit_max_abs",
        "val_logit_range",
        "val_max_abs_logit",
        "max_abs_logit",
    ):
        if key in rec:
            rep(f"{prefix}/Logit Magnitude", key, rec.get(key), key)
    if "val_mean_conf" in rec:
        rep(f"{prefix}/Mean Confidence", "val_mean_conf", rec.get("val_mean_conf"), "val_mean_conf")
    if "val_overconf" in rec:
        rep(f"{prefix}/Overconfidence", "val_overconf", rec.get("val_overconf"), "val_overconf")

    for key in (
        "val_b1_loss",
        "b1_ownership_nll",
        "val_b1_nll",
        "b1_brier",
        "val_b2a_loss",
        "val_b2b_loss",
        "b2_tenpai_auroc",
        "val_b2_tenpai_auroc",
        "b2_wait_auroc",
        "val_b3_hl_loss",
        "b3_hlgauss_ev",
        "val_b3_hlgauss_ev",
        "val_b3_cls_loss",
        "b3_outcome_ce",
    ):
        if key in rec:
            rep(f"{prefix}/Belief Heads", key, rec.get(key), key)

    for key in (
        "g1_min_head_std",
        "g1_min_head_mean",
        "g1_max_head_mean",
        "g1_sat_lt005_max",
        "g1_sat_gt095_max",
    ):
        if key in rec:
            rep(f"{prefix}/G1 Health Stats", key, rec.get(key), key)
    for key in ("g1_dead_heads", "g1_dead_heads_count"):
        if key in rec:
            rep(f"{prefix}/G1 Dead Heads", key, rec.get(key), key)
    for key in ("ln_gamma_min", "ln_gamma_max"):
        if key in rec:
            rep(f"{prefix}/Norm Gamma Health", key, rec.get(key), key)
    if "attnres_q_max_abs" in rec:
        rep(
            f"{prefix}/AttnRes Health",
            "attnres_q_max_abs",
            rec.get("attnres_q_max_abs"),
            "attnres_q_max_abs",
        )

    for key in ("w2d_rms", "w2d_max_rms"):
        if key in rec:
            rep(f"{prefix}/Weight RMS Health", key, rec.get(key), key)
    for key in ("w2d_enc_l2", "w2d_scorer_l2", "w2d_critic_l2", "w2d_belief_l2"):
        if key in rec:
            rep(f"{prefix}/Weight L2 Norms", key, rec.get(key), key)

    _report_auto_extras(logger, ev_name, rec, consumed, step)
    logger.report_text(
        f"[{ev_name} iter={step}] val_ce={rec.get('val_ce')} top1={rec.get('val_top1')} "
        f"disc1={rec.get('val_discard_top1')} call_f1={rec.get('val_call_f1')} "
        f"riichi_f1={rec.get('val_riichi_f1')} v_loss={rec.get('val_value_loss')}",
        print_console=False,
    )
    state["current_iter"] = max(int(state.get("current_iter") or 0), step)
    return True


def _report_bc_chunk_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    step = _as_int(rec.get("opt_step"))
    if step is None:
        step = _as_int(rec.get("step"))
    if step is None:
        step = _as_int(rec.get("chunk")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "bc_chunk", str(step), monotonic_step=step):
        return False

    logger = task.get_logger()
    consumed: set[str] = set()

    def rep(title: str, series: str, val: Any, mark: str) -> None:
        consumed.add(mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=step)

    for key in ("ce", "ce_loss", "train_ce", "policy_loss", "loss"):
        if key in rec:
            rep("BC/Train Loss", key, rec.get(key), key)
    for key in ("entropy", "train_entropy", "top1"):
        if key in rec:
            rep("BC/Train Entropy & Acc", key, rec.get(key), key)
    for key in ("val_loss", "value_loss", "train_value_loss", "brier", "hlgauss_loss"):
        if key in rec:
            rep("BC/Train Critic", key, rec.get(key), key)
    for key in (
        "b1_loss",
        "b2_loss",
        "b2a_loss",
        "b2b_loss",
        "b2_tenpai_loss",
        "b2_wait_loss",
        "b3_loss",
        "b3_hl_loss",
        "b3_hlgauss_loss",
        "b3_cls_loss",
    ):
        if key in rec:
            rep("BC/Train Belief", key, rec.get(key), key)
    for key in ("lr", "eff_lr", "enc_lr", "scorer_lr", "critic_lr"):
        if key in rec:
            rep("BC/Learning Rate", key, rec.get(key), key)
    for key in ("grad_norm", "grad_norm_mean", "grad_norm_max"):
        if key in rec:
            rep("BC/Grad Norm", key, rec.get(key), key)
    if "grad_clip_frac" in rec:
        rep("BC/Grad Clip Frac", "grad_clip_frac", rec.get("grad_clip_frac"), "grad_clip_frac")
    for key in (
        "skips",
        "nonfinite_skips",
        "overflows",
        "cand_cap_overflow_dec",
        "bc_games_skipped",
        "games_skipped",
    ):
        if key in rec:
            rep("BC/Stability", key, rec.get(key), key)
    for key in ("dec_per_s", "train_dec_per_s"):
        if key in rec:
            rep("BC/Throughput (dec/s)", key, rec.get(key), key)
    for key in ("chunk_ms", "elapsed_ms"):
        if key in rec:
            rep("BC/Chunk Latency (ms)", key, rec.get(key), key)
    if "decisions_seen" in rec:
        rep(
            "BC/Progress (Total Decisions)",
            "decisions_seen",
            rec.get("decisions_seen"),
            "decisions_seen",
        )
    for key in ("decisions", "trainable_decisions"):
        if key in rec:
            rep("BC/Chunk Size (Decisions)", key, rec.get(key), key)
    if "epoch_pct" in rec:
        rep("BC/Progress (Epoch %)", "epoch_pct", rec.get("epoch_pct"), "epoch_pct")
    if "epoch" in rec:
        rep("BC/Progress (Epoch)", "epoch", rec.get("epoch"), "epoch")
    if "steps" in rec:
        rep("BC/Progress (Steps Per Chunk)", "steps", rec.get("steps"), "steps")
    for key in ("bc_games_completed", "games_completed"):
        if key in rec:
            rep("BC/Progress (Games Completed)", key, rec.get(key), key)

    _report_auto_extras(logger, "bc_chunk", rec, consumed, step)
    state["current_iter"] = max(int(state.get("current_iter") or 0), step)
    return True


def _report_bc_done_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    step = (
        _as_int(rec.get("opt_step"))
        or _as_int(rec.get("updates"))
        or int(state.get("current_iter") or 0)
    )
    if not _event_dedup_check(state, "bc_done", str(step), monotonic_step=step):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()
    for key in (
        "ce_loss",
        "entropy",
        "value_loss",
        "nonfinite_skips",
        "skips",
        "overflows",
        "decisions",
        "decisions_seen",
        "trainable_decisions",
        "chunks",
        "steps_this_run",
        "elapsed_ms",
        "best_val_ce",
        "val_ce",
        "val_top1",
        "val_entropy",
        "val_value_loss",
        "val_brier",
    ):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar(f"BC/Done/{key}", key, fval, iteration=step)
    _report_auto_extras(logger, "bc_done", rec, consumed, step)
    with contextlib.suppress(Exception):
        task.upload_artifact(name="bc_done_summary", artifact_object=rec)
    logger.report_text(
        f"[bc_done iter={step}] ce={rec.get('ce_loss')} val_ce={rec.get('val_ce')} ckpt={rec.get('checkpoint')}",
        print_console=False,
    )
    state["current_iter"] = max(int(state.get("current_iter") or 0), step)
    return True
