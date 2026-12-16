"""ClearML emitters for weight, FP8, probe, G1, AttnRes, and PFSP diagnostic events."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any

_MONITORING_DIR = str(Path(__file__).resolve().parent.parent)
if _MONITORING_DIR not in sys.path:
    sys.path.insert(0, _MONITORING_DIR)

import audit_v71  # noqa: E402

from .charts_eval_bc import _event_dedup_check  # noqa: E402
from .lifecycle import _as_float, _as_int, _report_auto_extras  # noqa: E402


def _report_weight_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "wdiag", str(gen), monotonic_step=gen):
        return False

    logger = task.get_logger()
    consumed: set[str] = set()

    def rep(title: str, series: str, val: Any, mark: str | None = None) -> None:
        if mark:
            consumed.add(mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=gen)

    for key in (
        "enc_rel_drift",
        "enc_win_step",
        "attn_res_rel_drift",
        "scorer_rel_drift",
        "score_net_rel_drift",
        "critic_rel_drift",
        "weights_2d_rel_drift",
        "biases_rel_drift",
        "norms_rel_drift",
        "embeddings_rel_drift",
        "enc_block_max_rel_drift",
    ):
        if key in rec:
            rep("WeightDiag/Drift", key, rec.get(key), key)

    if "score3_w_norm" in rec:
        rep("WeightDiag/Score3 W Norm", "score3_w_norm", rec.get("score3_w_norm"), "score3_w_norm")
    if "enc_block_max_idx" in rec:
        rep(
            "WeightDiag/Max Drift Block Idx",
            "enc_block_max_idx",
            rec.get("enc_block_max_idx"),
            "enc_block_max_idx",
        )

    for key in (
        "enc_win_cos",
        "attn_res_win_cos",
        "scorer_win_cos",
        "score_net_win_cos",
        "critic_win_cos",
    ):
        if key in rec:
            rep("WeightDiag/Window Cos", key, rec.get(key), key)

    for key in (
        "enc_r2",
        "enc_win_r2_4",
        "attn_res_r2",
        "scorer_r2",
        "score_net_r2",
        "score_net_win_r2_4",
        "critic_r2",
    ):
        if key in rec:
            rep("WeightDiag/Diffusion R2", key, rec.get(key), key)

    for key in (
        "enc_l2_snr",
        "attn_res_l2_snr",
        "scorer_l2_snr",
        "score_net_l2_snr",
        "critic_l2_snr",
        "adamw_l2_snr",
    ):
        if key in rec:
            rep("WeightDiag/L2 SNR", key, rec.get(key), key)

    # Compute exact derived cumulative enc R^2 from rel_drift and win_step stream.
    estep = _as_float(rec.get("enc_win_step"))
    edrift = _as_float(rec.get("enc_rel_drift"))
    if estep is not None:
        state["enc_step_sq_sum"] = float(state.get("enc_step_sq_sum") or 0.0) + estep * estep
        state["enc_step_count"] = int(state.get("enc_step_count") or 0) + 1
        if edrift is not None and state["enc_step_count"] >= 2 and state["enc_step_sq_sum"] > 1e-18:
            rep(
                "WeightDiag/Diffusion R2",
                "enc_r2_derived",
                (edrift * edrift) / state["enc_step_sq_sum"],
            )

    for key in (
        "bf16_flip_frac_enc",
        "bf16_flip_frac_scorer",
        "bf16_flip_frac_score_net",
        "bf16_flip_frac_critic",
        "step_bf16_flip_frac_enc",
        "step_bf16_flip_frac_actor",
        "step_bf16_flip_frac_critic",
    ):
        if key in rec:
            rep("WeightDiag/BF16 Flip Rate", key, rec.get(key), key)
    if "bf16_median_ulp_delta_enc" in rec:
        rep(
            "WeightDiag/BF16 ULP Delta",
            "bf16_median_ulp_delta_enc",
            rec.get("bf16_median_ulp_delta_enc"),
            "bf16_median_ulp_delta_enc",
        )

    for key in ("ln_gamma_min", "ln_gamma_max"):
        if key in rec:
            rep("WeightDiag/LN Gamma", key, rec.get(key), key)
    if "ln_gamma_neg_count" in rec:
        rep(
            "WeightDiag/LN Gamma Neg Count",
            "ln_gamma_neg_count",
            rec.get("ln_gamma_neg_count"),
            "ln_gamma_neg_count",
        )
    if "attnres_q_max_abs" in rec:
        rep(
            "WeightDiag/AttnRes Health",
            "attnres_q_max_abs",
            rec.get("attnres_q_max_abs"),
            "attnres_q_max_abs",
        )

    for key in ("w2d_rms", "w2d_max_rms"):
        if key in rec:
            rep("WeightDiag/Weight RMS Health", key, rec.get(key), key)
    for key in ("w2d_enc_l2", "w2d_scorer_l2", "w2d_critic_l2", "w2d_belief_l2"):
        if key in rec:
            rep("WeightDiag/Weight L2 Norms", key, rec.get(key), key)

    top5 = rec.get("top5_policy_drift")
    if isinstance(top5, list) and top5:
        consumed.add("top5_policy_drift")
        parts = [
            f"{item.get('name')}={item.get('rel_drift')}(step={item.get('win_step')},cos={item.get('win_cos')})"
            for item in top5
            if isinstance(item, dict)
        ]
        if parts:
            logger.report_text(
                f"[wdiag gen {gen}] enc_max_blk={rec.get('enc_block_max_idx')}:{rec.get('enc_block_max_rel_drift')} "
                f"top5=[{', '.join(parts)}]",
                print_console=False,
            )

    _report_auto_extras(logger, "ppo_weight_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_fp8_dict(
    logger: Any, fp8: dict[str, Any], iteration: int, consumed: set[str], prefix: str = ""
) -> None:
    fp8_groups = (
        ("FP8/Scales", ("e4m3_scale_min", "e4m3_scale_max", "e5m2_scale_min", "e5m2_scale_max")),
        (
            "FP8/Saturation Ratios",
            (
                "e4m3_sat_ratio_max",
                "e4m3_pre_sat_max",
                "e5m2_sat_ratio_max",
                "e5m2_pre_sat_max",
                "rollout_scale_rel_diff_max",
            ),
        ),
        (
            "FP8/Slot & Overflow Counts",
            (
                "e4m3_sat_slots",
                "e4m3_active_slots",
                "e4m3_overflow_steps",
                "e4m3_overflow_slots",
                "e5m2_active_slots",
                "e5m2_overflow_steps",
                "e5m2_underflow_slots",
                "nonfinite_slots",
            ),
        ),
        ("FP8/Scale Updates", ("scale_updates",)),
    )
    for title, keys in fp8_groups:
        for key in keys:
            if key in fp8:
                consumed.add(f"{prefix}{key}")
                fval = _as_float(fp8.get(key))
                if fval is not None:
                    logger.report_scalar(title, key, fval, iteration=iteration)


def _report_fp8_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "fp8_diag", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()
    _report_fp8_dict(logger, rec, gen, consumed)
    _report_auto_extras(logger, "ppo_fp8_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_probe_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "probe_diag", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()
    for key in ("probe_enc_logit_var_share", "probe_enc_head_logit_cos", "probe_enc_kl_share"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("Probe/Enc_vs_Head Shares", key, fval, iteration=gen)
    for key in ("probe_kl_enc_only", "probe_kl_total"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("Probe/Enc_vs_Head KL", key, fval, iteration=gen)
    _report_auto_extras(logger, "ppo_probe_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_matrix_safe(
    logger: Any,
    title: str,
    series: str,
    mat_data: Any,
    iteration: int,
    *,
    xaxis: str = "Col",
    yaxis: str = "Row",
    xlabels: list[str] | None = None,
    ylabels: list[str] | None = None,
) -> None:
    if not isinstance(mat_data, list) or not mat_data or not isinstance(mat_data[0], list):
        return
    import numpy as np

    arr = np.asarray(mat_data, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return
    nrows, ncols = arr.shape
    xl = xlabels if (xlabels and len(xlabels) == ncols) else [str(i) for i in range(ncols)]
    yl = ylabels if (ylabels and len(ylabels) == nrows) else [str(i) for i in range(nrows)]
    with contextlib.suppress(Exception):
        logger.report_matrix(
            title=title,
            series=series,
            matrix=arr,
            iteration=iteration,
            xaxis=xaxis,
            yaxis=yaxis,
            xlabels=xl,
            ylabels=yl,
        )


def _report_g1_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "g1_diag", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()

    for key in (
        "g1_sat_lt005_max",
        "g1_sat_gt095_max",
        "g1_min_head_std",
        "g1_min_head_mean",
        "g1_max_head_mean",
        "g1_mean_min",
        "g1_mean_max",
    ):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("G1/Health Stats", key, fval, iteration=gen)
    for key in ("g1_dead_heads_count", "g1_dead_heads"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("G1/Dead Heads", key, fval, iteration=gen)

    for arr_key, chart in (
        ("g1_mean", "G1/Per-Layer Mean"),
        ("g1_frac_lt005", "G1/Per-Layer Sat <0.05"),
        ("g1_frac_gt095", "G1/Per-Layer Sat >0.95"),
    ):
        arr = rec.get(arr_key)
        if isinstance(arr, list) and arr and not isinstance(arr[0], list):
            consumed.add(arr_key)
            for idx, v in enumerate(arr):
                fv = _as_float(v)
                if fv is not None:
                    logger.report_scalar(chart, f"L{idx}", fv, iteration=gen)

    for mat_key, series_lbl in (
        ("g1_head_means", "head_mean_gate"),
        ("g1_layer_head_means", "head_mean_gate"),
        ("g1_head_stds", "head_std_gate"),
        ("g1_head_sat_lt005", "head_sat_lt005"),
        ("g1_head_sat_gt095", "head_sat_gt095"),
    ):
        if mat_key in rec:
            consumed.add(mat_key)
            mat = rec[mat_key]
            nrows = len(mat) if isinstance(mat, list) else 0
            ncols = len(mat[0]) if (nrows > 0 and isinstance(mat[0], list)) else 0
            _report_matrix_safe(
                logger,
                "G1/Layer_x_Head_Heatmap",
                series_lbl,
                mat,
                gen,
                xaxis="Head",
                yaxis="Layer",
                xlabels=[f"H{j}" for j in range(ncols)],
                ylabels=[f"L{i}" for i in range(nrows)],
            )

    _report_auto_extras(logger, "ppo_g1_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_attnres_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "attnres_diag", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()

    for key in ("attnres_entropy_mean", "attnres_max_weight"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("AttnRes/Mixing Stats", key, fval, iteration=gen)
    for key in ("attnres_query_norm_max", "attnres_q_max_abs"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("AttnRes/Query Norm", key, fval, iteration=gen)
    if "attnres_eff_depth" in rec:
        consumed.add("attnres_eff_depth")
        fval = _as_float(rec.get("attnres_eff_depth"))
        if fval is not None:
            logger.report_scalar(
                "AttnRes/Effective Depth", "attnres_eff_depth", fval, iteration=gen
            )

    for mat_key in ("weights", "depth_weights", "attnres_weights", "mixing_matrix"):
        if mat_key in rec:
            consumed.add(mat_key)
            mat = rec[mat_key]
            nrows = len(mat) if isinstance(mat, list) else 0
            ncols = len(mat[0]) if (nrows > 0 and isinstance(mat[0], list)) else 0
            _report_matrix_safe(
                logger,
                "AttnRes/Depth_Mixing_Weights",
                mat_key,
                mat,
                gen,
                xaxis="Source Sublayer",
                yaxis="Target Sublayer",
                xlabels=[f"S{j}" for j in range(ncols)],
                ylabels=[f"T{i}" for i in range(nrows)],
            )

    _report_auto_extras(logger, "ppo_attnres_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_pfsp_table_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "pfsp_table", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()

    entries = rec.get("opponents") or rec.get("pool") or rec.get("entries")
    if isinstance(entries, list) and entries:
        consumed.update({"opponents", "pool", "entries"})
        cols = [
            "Opponent",
            "Tier",
            "Weight",
            "Games",
            "Mean Rank",
            "D*",
            "Delta Pt10d",
            "Wilson LCB",
        ]
        rows = [cols]
        for ent in entries:
            if not isinstance(ent, dict):
                continue
            rows.append(
                [
                    str(ent.get("name") or ent.get("opponent") or ""),
                    str(ent.get("tier") or ""),
                    audit_v71.fmt(ent.get("weight") or ent.get("sample_prob"), ".4f"),
                    str(ent.get("games") or ent.get("completed_hanchan") or 0),
                    audit_v71.fmt(ent.get("mean_rank"), ".4f"),
                    audit_v71.fmt(ent.get("d_star"), ".2f"),
                    audit_v71.fmt(ent.get("delta_pt_10d"), "+.2f"),
                    audit_v71.fmt(ent.get("wilson_lcb"), ".4f"),
                ]
            )
        with contextlib.suppress(Exception):
            logger.report_table(
                title="League/PFSP_Pool", series=f"gen_{gen}", iteration=gen, table_plot=rows
            )

    _report_auto_extras(logger, "ppo_pfsp_table", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True
