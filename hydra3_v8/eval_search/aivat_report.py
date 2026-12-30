"""AIVAT/telemetry report assembly and human-readable summary printing."""

from __future__ import annotations

from typing import Any

from hydra3_v8.eval_search.args import SearchEvalConfig
from hydra3_v8.eval_search.telemetry import SearchTelemetryAccumulator


def attach_search_telemetry(
    summary: dict[str, Any],
    cfg: SearchEvalConfig,
    telemetry: SearchTelemetryAccumulator,
    *,
    infonce_use_physics: bool = False,
    cand_rec_loops: int | None = None,
    s2_rollout_rec_loops: int | None = None,
) -> dict[str, Any]:
    """Merge P1-25 search telemetry & run metadata into a ClearML-compatible eval JSON dict."""
    t_dict = telemetry.to_dict()
    keys = (
        "cand_rec_loops",
        "s2_rollout_rec_loops",
        "loop_kl_exit_thr",
        "k1_worlds",
        "k_worlds",
        "shortlist_m",
        "dynamic_shortlist_m",
        "shortlist_slot3_min_pi",
        "rollout_depth",
        "oorasu_rollout_depth",
        "c_q",
        "tau",
        "beta_mag",
        "b2_logit_bias",
        "margin_thr",
        "margin_delta",
        "dedup_margin_gate",
        "s1_disagree_z_min",
        "stage2_rollout_blend",
        "sigma_epi_s1",
        "sigma_epi_s2",
        "welch_z0",
        "guard_z_min",
        "guard_min_pi",
        "guard_kan_min_pi",
        "guard_kan_z_min",
        "guard_blueprint_veto_pi",
        "guard_blueprint_veto_z",
        "di_guard_delta",
        "di_guard_z_min",
        "guard_mode",
        "sparta_dq_min",
        "sparta_dq_min_tactical",
        "sparta_z_min",
        "sparta_risky_di_dq_min",
        "sparta_risky_di_z_min",
        "wire_version",
        "opp_wire_version",
        "tactical_only",
        "skip_stage1_privq",
        "open_leaf_mode",
        "rollout_style_mode",
        "rollout_style_all_seats",
        "oracle_belief",
        "rao_blackwell_ply0_dealin",
        "compact_active_lanes",
        "host_stage2_post",
        "lw_exact_max",
        "skip_safe_early_s2",
        "allow_stage1_override",
        "allow_self_eq",
        "enable_safety_guard",
        "use_split_half_guard",
        "enable_sashikomi_shortlist",
        "enable_live_wall_le3_solver",
        "opd_defensive_anchor_frac",
        "apply_cert_bottom_0ply",
        "obscuro_topk",
        "obscuro_min_prob",
        "privq_ckpt",
        "vpub_ckpt",
        "eq_ckpt",
        "rollout_style_ckpts",
        "bnet_ckpt",
        "vgrp_ckpt",
        "infonce_rescorer_ckpt",
        "k_prop",
        "infonce_temp",
        "infonce_unique_pps",
        "infonce_min_ess_frac",
        "dump_opd_shards_out",
        "opd_shard_size",
    )
    meta = {f"search_{k}": getattr(cfg, k) for k in keys}
    meta["search_oorasu_tau"] = cfg.resolved_oorasu_tau()
    meta["search_resolved_b2_logit_bias"] = cfg.resolved_b2_logit_bias()
    meta["search_infonce_use_physics"] = bool(infonce_use_physics)
    meta["infonce_use_physics"] = bool(infonce_use_physics)
    eff_cand_k = int(cand_rec_loops) if cand_rec_loops is not None else int(cfg.cand_rec_loops)
    eff_s2_k = (
        int(s2_rollout_rec_loops)
        if s2_rollout_rec_loops is not None
        else (int(cfg.s2_rollout_rec_loops) if int(cfg.s2_rollout_rec_loops) > 0 else eff_cand_k)
    )
    meta["cand_rec_loops"] = eff_cand_k
    meta["s2_rollout_rec_loops"] = eff_s2_k
    return {**summary, **t_dict, "search_mode": cfg.search_mode, **meta, "search_telemetry": t_dict}


def _print_search_summary(rec: dict[str, Any]) -> None:
    loop_extra = ""
    if (
        float(rec.get("loop_kl_mean", 0.0)) > 0.0
        or float(rec.get("loop_early_exit_rate", 0.0)) > 0.0
    ):
        loop_extra = (
            f" loop_kl={float(rec.get('loop_kl_mean', 0.0)):.4f}"
            f"(p90={float(rec.get('loop_kl_p90', 0.0)):.4f})"
            f" loop_ee={100.0 * float(rec.get('loop_early_exit_rate', 0.0)):.1f}%"
        )
    print(
        f"[eval-search-tpu] mode={rec.get('search_mode')} opp={rec.get('opp_type')} "
        f"games={rec.get('games_completed', 0)} PL120={float(rec.get('aivat_arena_pl120', 0.0)):+.2f}"
        f" +/- {float(rec.get('aivat_arena_pl120_se', 0.0)):.2f} | "
        f"hard={100.0 * float(rec.get('hard_turn_rate', 0.0)):.1f}% "
        f"tier1={100.0 * float(rec.get('tier1_resolve_rate', 1.0)):.1f}% "
        f"ov={100.0 * float(rec.get('search_override_rate', 0.0)):.1f}% "
        f"ess={float(rec.get('bayes_ess_ratio', 1.0)):.3f} "
        f"jensen={float(rec.get('jensen_gap', 0.0)):.4f} "
        f"riichi_inv={int(rec.get('riichi_invalid_worlds', 0))} "
        f"cert={int(rec.get('agari_cert_applied', 0))}{loop_extra}"
    )
