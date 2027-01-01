"""Post-parse validation and finalization for v7.2 RL CLI arguments."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from hydra3_tpu.cli.train_rl.ckpt_resume import _PRESET_CHOICES
from hydra3_tpu.cli.train_rl.io_utils import parse_league_opp_weights, parse_pin_resume_gens
from hydra3_tpu.cli.train_rl.resume_arch import (
    _cli_flag_explicit,
    _normalize_optional_ckpt_path,
)
from hydra3_tpu.cli.train_rl.resume_bundle import _find_resume_kl_ref
from hydra3_tpu.config import (
    READOUT_MODE_PER_TILE,
    WIRE_VERSION_V73,
    V72ModelConfig,
    parse_edm2_sigmas,
    parse_multi_utility_mix,
)


def finalize_parsed_args(args: argparse.Namespace, raw_argv: list[str]) -> argparse.Namespace:
    """Normalize checkpoint paths, record explicit flags, and validate parsed values."""

    for _ckpt_attr in (
        "init_actor",
        "init_privq",
        "init_actor_ema",
        "init_privq_ema",
        "init_eval_ema",
        "init_actor_opt",
        "init_privq_opt",
        "kl_ref_ckpt",
        "eval_ref_ckpt",
    ):
        if hasattr(args, _ckpt_attr):
            setattr(args, _ckpt_attr, _normalize_optional_ckpt_path(getattr(args, _ckpt_attr)))
    explicit_arch_flags: set[str] = set()
    for attr_name, cli_flags in (
        ("preset", ("--preset",)),
        ("privq_preset", ("--privq-preset",)),
        ("wire_version", ("--wire-version",)),
        ("no_event_gru", ("--no-event-gru",)),
        ("s3_equiv", ("--s3-equiv", "--no-s3-equiv")),
        ("directed_graph_bias", ("--directed-graph-bias", "--no-directed-graph-bias")),
        ("enable_boardmix", ("--enable-boardmix",)),
        ("cand_direct", ("--cand-direct", "--no-cand-direct")),
        ("critic_perm24", ("--critic-perm24",)),
        ("critic_assign4x4", ("--critic-assign4x4",)),
        ("retro_event_pool", ("--retro-event-pool",)),
        ("retro_event_residual", ("--retro-event-residual",)),
        ("privq_factorization_a", ("--privq-factorization-a",)),
        ("readout_mode", ("--readout-mode",)),
        ("readout_tile_slots", ("--readout-tile-slots",)),
        ("scorer_pre_rmsnorm", ("--scorer-pre-rmsnorm", "--no-scorer-pre-rmsnorm")),
        ("scorer_fp32_head", ("--scorer-fp32-head", "--no-scorer-fp32-head")),
    ):
        if _cli_flag_explicit(raw_argv, *cli_flags):
            explicit_arch_flags.add(attr_name)
    args._explicit_arch_flags = frozenset(explicit_arch_flags)
    if bool(args.critic_perm24) and bool(args.critic_assign4x4):
        raise ValueError("--critic-perm24 and --critic-assign4x4 are mutually exclusive.")
    explicit_league_min_gen = _cli_flag_explicit(raw_argv, "--league-min-gen")
    args._explicit_league_min_gen = explicit_league_min_gen
    if bool(args.from_scratch) and (not explicit_league_min_gen):
        args.league_min_gen = 1280
    explicit_skip_vh = _cli_flag_explicit(
        raw_argv, "--skip-actor-value-head", "--no-skip-actor-value-head"
    )
    if (float(args.actor_rank4_weight) > 0.0 or float(args.actor_hlgauss_weight) > 0.0) and bool(
        args.skip_actor_value_head
    ):
        if explicit_skip_vh:
            raise ValueError(
                "--skip-actor-value-head conflicts with positive --actor-rank4-weight / "
                "--actor-hlgauss-weight; pass --no-skip-actor-value-head or omit "
                "--skip-actor-value-head."
            )
        args.skip_actor_value_head = False
    eff_wire_v_parse = (
        int(args.wire_version)
        if args.wire_version is not None
        else int(V72ModelConfig.from_preset(args.preset).wire_version)
    )
    if bool(args.cand_direct) and eff_wire_v_parse != WIRE_VERSION_V73:
        raise ValueError(
            "--cand-direct requires --wire-version 7 (cand_feat is a wire_version=7 feature)."
        )
    if bool(args.cand_direct) and str(args.readout_mode).strip().lower() == READOUT_MODE_PER_TILE:
        raise ValueError("--cand-direct is incompatible with --readout-mode per_tile.")
    if (bool(args.scorer_pre_rmsnorm) or bool(args.scorer_fp32_head)) and str(
        args.readout_mode
    ).strip().lower() == READOUT_MODE_PER_TILE:
        raise ValueError(
            "--scorer-pre-rmsnorm and --scorer-fp32-head are incompatible with "
            "--readout-mode per_tile (both apply to EditScorer)."
        )
    if (
        float(args.cand_target_weight) > 0.0
        and str(args.readout_mode).strip().lower() == READOUT_MODE_PER_TILE
    ):
        raise ValueError("--cand-target-weight > 0 is incompatible with --readout-mode per_tile.")
    if (
        float(args.actor_qpub_rank4_weight) > 0.0
        and str(args.readout_mode).strip().lower() == READOUT_MODE_PER_TILE
    ):
        raise ValueError(
            "--actor-qpub-rank4-weight > 0 is incompatible with --readout-mode per_tile."
        )
    args.privq_preset = str(args.privq_preset).strip()
    if args.privq_preset and args.privq_preset not in _PRESET_CHOICES:
        raise ValueError(
            f"Unknown --privq-preset={args.privq_preset!r}; valid={sorted(_PRESET_CHOICES)}"
        )
    if args.opt_mode == "clean_adamw":
        args.opt_mode = "adamw"
    elif args.opt_mode == "cautious_adamw":
        args.opt_mode = "adamw"
        args.cautious_adamw = True
        if args.cautious_wd is None:
            args.cautious_wd = True
    args.cautious_wd = bool(args.cautious_wd) if args.cautious_wd is not None else False
    if int(args.ref_reset_every) < 0:
        raise ValueError(f"--ref-reset-every must be >= 0, got {args.ref_reset_every}")
    if int(args.ref_reset_early_every) < 0:
        raise ValueError(f"--ref-reset-early-every must be >= 0, got {args.ref_reset_early_every}")
    if int(args.ref_reset_early_until_gen) < 0:
        raise ValueError(
            f"--ref-reset-early-until-gen must be >= 0, got {args.ref_reset_early_until_gen}"
        )
    if int(args.soup_save_every) < 0:
        raise ValueError(f"--soup-save-every must be >= 0, got {args.soup_save_every}")
    if not (0.0 <= float(args.soup_start_frac) <= 1.0):
        raise ValueError(f"--soup-start-frac must be in [0, 1], got {args.soup_start_frac}")
    parse_edm2_sigmas(args.edm2_sigmas, expected_count=2)
    if args.no_muon:
        args.opt_mode = "adamw"
    if int(args.seed) in (81000, 91000):
        raise ValueError(
            f"Forbidden training seed {args.seed}: 81000 and 91000 are reserved strictly for "
            "held-out evaluation! Pass a non-eval training seed (e.g. --seed 301000)."
        )
    if int(args.fork_waves) < 1:
        raise ValueError(f"--fork-waves must be >= 1, got {args.fork_waves}")
    if int(args.fork_start_gen) < 0:
        raise ValueError(f"--fork-start-gen must be >= 0, got {args.fork_start_gen}")
    if int(args.fork_ramp_gens) < 0:
        raise ValueError(f"--fork-ramp-gens must be >= 0, got {args.fork_ramp_gens}")
    if not (0.0 <= float(args.league_mixed_table_frac) <= 1.0):
        raise ValueError(
            f"--league-mixed-table-frac must be in [0, 1], got {args.league_mixed_table_frac}"
        )
    if float(args.league_pfsp_prior_n) <= 0.0:
        raise ValueError(f"--league-pfsp-prior-n must be > 0, got {args.league_pfsp_prior_n}")
    if float(args.league_pfsp_eff_n_cap) < 0.0:
        raise ValueError(f"--league-pfsp-eff-n-cap must be >= 0, got {args.league_pfsp_eff_n_cap}")
    if float(args.league_pfsp_t_pl) <= 0.0:
        raise ValueError(f"--league-pfsp-t-pl must be > 0, got {args.league_pfsp_t_pl}")
    if float(args.league_pfsp_power) < 0.0:
        raise ValueError(f"--league-pfsp-power must be >= 0, got {args.league_pfsp_power}")
    if float(args.league_pfsp_c_ucb) < 0.0:
        raise ValueError(f"--league-pfsp-c-ucb must be >= 0, got {args.league_pfsp_c_ucb}")
    if not (0.0 <= float(args.league_pfsp_lam_shor_start) <= 1.0):
        raise ValueError(
            f"--league-pfsp-lam-shor-start must be in [0, 1], got {args.league_pfsp_lam_shor_start}"
        )
    if not (0.0 <= float(args.league_pfsp_lam_shor_end) <= 1.0):
        raise ValueError(
            f"--league-pfsp-lam-shor-end must be in [0, 1], got {args.league_pfsp_lam_shor_end}"
        )
    if float(args.league_min_anchor_weight) < 0.0 or float(args.league_min_dynamic_weight) < 0.0:
        raise ValueError("league min anchor/dynamic weights must be >= 0")
    if not np.isfinite(float(args.league_anchor_relax_pl)):
        raise ValueError(
            f"--league-anchor-relax-pl must be finite, got {args.league_anchor_relax_pl}"
        )
    if not (0.0 <= float(args.league_anchor_weight_floor) <= 1.0):
        raise ValueError(
            f"--league-anchor-weight-floor must be in [0, 1], got {args.league_anchor_weight_floor}"
        )
    if not (0.0 <= float(args.league_deficit_draw_prob) <= 1.0):
        raise ValueError(
            f"--league-deficit-draw-prob must be in [0, 1], got {args.league_deficit_draw_prob}"
        )
    parse_league_opp_weights(
        args.league_opp_weights,
        args.league_ckpts,
        league_ckpt=args.league_ckpt,
    )
    if (
        float(args.nap_w_out_cap) < 0.0
        or float(args.nap_gamma_decay) < 0.0
        or float(args.nap_gamma_drift_thr) < 0.0
    ):
        raise ValueError("--nap-* parameters must be >= 0")
    if int(args.nap_every) < 0:
        raise ValueError(f"--nap-every must be >= 0, got {args.nap_every}")
    nap_tgt_arg = str(args.nap_target).strip().lower()
    if nap_tgt_arg not in ("actor", "critic", "both"):
        raise ValueError(
            f"Unsupported --nap-target={args.nap_target!r}; expected actor|critic|both"
        )
    args.nap_target = nap_tgt_arg
    nap_beta_arg = float(args.nap_shrink_beta)
    if (not np.isfinite(nap_beta_arg)) or nap_beta_arg < 0.0 or nap_beta_arg >= 1.0:
        raise ValueError(
            f"--nap-shrink-beta must be finite and in [0, 1), got {args.nap_shrink_beta}"
        )
    if int(args.nap_start_gen) < 0:
        raise ValueError(f"--nap-start-gen must be >= 0, got {args.nap_start_gen}")
    if int(args.singular_clip_every) < 0:
        raise ValueError(f"--singular-clip-every must be >= 0, got {args.singular_clip_every}")
    sc_cmax_arg = float(args.singular_clip_cmax)
    if (not np.isfinite(sc_cmax_arg)) or sc_cmax_arg < 1.0:
        raise ValueError(
            f"--singular-clip-cmax must be finite and >= 1.0, got {args.singular_clip_cmax}"
        )
    if int(args.nap_every) > 0:
        if bool(args.enable_hyperball):
            raise ValueError("--nap-every > 0 is mutually exclusive with --enable-hyperball")
        if float(args.actor_gpa_mu_x) > 0.0 and float(args.actor_gpa_mu_y) > 0.0:
            raise ValueError("--nap-every > 0 is mutually exclusive with Smooth GPA in Stage-1")
    if int(args.singular_clip_every) > 0:
        if bool(args.enable_hyperball):
            raise ValueError(
                "--singular-clip-every > 0 is mutually exclusive with --enable-hyperball"
            )
        if float(args.actor_gpa_mu_x) > 0.0 and float(args.actor_gpa_mu_y) > 0.0:
            raise ValueError(
                "--singular-clip-every > 0 is mutually exclusive with Smooth GPA in Stage-1"
            )
    gae_lc_arg = float(args.gae_lambda_critic)
    if (not np.isfinite(gae_lc_arg)) or gae_lc_arg < 0.0 or gae_lc_arg > 1.0:
        raise ValueError(
            f"--gae-lambda-critic must be finite and in [0, 1], got {args.gae_lambda_critic}"
        )
    cispo_w_arg = float(args.cispo_weight)
    if (not np.isfinite(cispo_w_arg)) or cispo_w_arg < 0.0 or cispo_w_arg > 1.0:
        raise ValueError(f"--cispo-weight must be finite and in [0, 1], got {args.cispo_weight}")
    cispo_elo_arg = float(args.cispo_eps_lo)
    if not np.isfinite(cispo_elo_arg):
        raise ValueError(f"--cispo-eps-lo must be finite, got {args.cispo_eps_lo}")
    if cispo_elo_arg >= 0.0 and not (0.0 < cispo_elo_arg < 1.0):
        raise ValueError(
            f"--cispo-eps-lo must be < 0 (inherit --clip-lo) or in (0, 1), got {args.cispo_eps_lo}"
        )
    cispo_ehi_arg = float(args.cispo_eps_hi)
    if not np.isfinite(cispo_ehi_arg):
        raise ValueError(f"--cispo-eps-hi must be finite, got {args.cispo_eps_hi}")
    if cispo_w_arg > 0.0 and bool(args.use_hbspo):
        raise ValueError("--cispo-weight > 0 is mutually exclusive with --use-hbspo")
    if int(args.pion_start_gen) < 0:
        raise ValueError(f"--pion-start-gen must be >= 0, got {args.pion_start_gen}")
    if int(args.hyperball_start_gen) < 0:
        raise ValueError(f"--hyperball-start-gen must be >= 0, got {args.hyperball_start_gen}")
    if float(args.hyperball_muon_lr_ratio) <= 0.0:
        raise ValueError(
            f"--hyperball-muon-lr-ratio must be > 0, got {args.hyperball_muon_lr_ratio}"
        )
    if float(args.muon_wd) < 0.0:
        raise ValueError(f"--muon-wd must be >= 0, got {args.muon_wd}")
    for _l2_flag, _l2_val in (
        ("--critic-l2-init-wd", float(args.critic_l2_init_wd)),
        ("--actor-l2-init-wd", float(args.actor_l2_init_wd)),
        ("--q-huber-delta", float(args.q_huber_delta)),
        ("--q-rk4-weight", float(args.q_rk4_weight)),
        ("--q-mse-weight", float(args.q_mse_weight)),
    ):
        if (not np.isfinite(_l2_val)) or _l2_val < 0.0:
            raise ValueError(f"{_l2_flag} must be finite and >= 0, got {_l2_val}")
    if str(args.multi_utility_mix).strip():
        parse_multi_utility_mix(args.multi_utility_mix)
    if float(args.b2_pos_weight) <= 0.0:
        raise ValueError(f"--b2-pos-weight must be > 0, got {args.b2_pos_weight}")
    if float(args.kl_riichi_dama_beta) < 0.0:
        raise ValueError(f"--kl-riichi-dama-beta must be >= 0, got {args.kl_riichi_dama_beta}")
    if not (0.0 < float(args.p_dama_target) < 1.0):
        raise ValueError(f"--p-dama-target must be in (0, 1), got {args.p_dama_target}")
    if not (0.0 <= float(args.gae_lam_inter_start) <= 1.0):
        raise ValueError(f"--gae-lam-inter-start must be in [0, 1], got {args.gae_lam_inter_start}")
    if not (0.0 <= float(args.gae_lam_inter_end) <= 1.0):
        raise ValueError(f"--gae-lam-inter-end must be in [0, 1], got {args.gae_lam_inter_end}")
    if int(args.gae_lam_inter_anneal_gens) < 0:
        raise ValueError(
            f"--gae-lam-inter-anneal-gens must be >= 0, got {args.gae_lam_inter_anneal_gens}"
        )
    if float(args.event_gru_dw_lr_mult) <= 0.0:
        raise ValueError(f"--event-gru-dw-lr-mult must be > 0, got {args.event_gru_dw_lr_mult}")
    if not (0.0 <= float(args.wsd_stable_frac) <= 1.0):
        raise ValueError(f"--wsd-stable-frac must be in [0, 1], got {args.wsd_stable_frac}")
    if int(args.stage_target_gens) < 0:
        raise ValueError(f"--stage-target-gens must be >= 0, got {args.stage_target_gens}")
    args.pin_resume_gens = str(args.pin_resume_gens).strip()
    parse_pin_resume_gens(args.pin_resume_gens)
    if int(args.vgrp_min_round) < 0:
        raise ValueError(f"--vgrp-min-round must be >= 0, got {args.vgrp_min_round}")
    if args.fork_stop_at_kyoku and not (args.use_vgrp or args.vgrp_for_forks):
        raise ValueError(
            "--fork-stop-at-kyoku requires --use-vgrp or --vgrp-for-forks (P1-16): "
            "scrubbed kyoku-stop fork leaves must be valued by public V_GRP, not PrivQ."
        )
    if args.adv_spread_filter_q > 0.0:
        raise ValueError(
            "--adv-spread-filter-q > 0 violates Strategy Fusion (Theorem G6/CF1): "
            "hidden-world Q-spread filtering biases the public-state policy gradient and is disabled."
        )
    if str(args.opd_mode).strip().lower() == "1ply" and not args.allow_biased_1ply_opd:
        raise ValueError(
            "--opd-mode 1ply has provable Clairvoyance / Strategy-Fusion bias (P0-07); "
            "use --opd-mode hybrid_4ply or pass --allow-biased-1ply-opd strictly for unit "
            "tests/debugging."
        )
    if float(args.opd_loss_scale) < 0.0:
        raise ValueError(f"--opd-loss-scale must be >= 0, got {args.opd_loss_scale}")
    if float(args.dr_p_gate_p0) < 0.0 or float(args.dr_p_gate_p0) > 1.0:
        raise ValueError(f"--dr-p-gate-p0 must be in [0, 1], got {args.dr_p_gate_p0}")
    if float(args.q_beh_commit_floor) < 0.0 or float(args.q_beh_commit_floor) > 0.5:
        raise ValueError(f"--q-beh-commit-floor must be in [0, 0.5], got {args.q_beh_commit_floor}")
    si_eps_arg = float(args.single_interv_eps)
    if (not np.isfinite(si_eps_arg)) or si_eps_arg < 0.0 or si_eps_arg >= 0.99:
        raise ValueError(f"--single-interv-eps must be in [0, 0.99), got {args.single_interv_eps}")
    if si_eps_arg > 0.0 and float(args.q_beh_commit_floor) > 0.0:
        raise ValueError(
            "--single-interv-eps > 0 and --q-beh-commit-floor > 0 are mutually exclusive."
        )
    rb_k_arg = float(args.rb_gate_kappa)
    if (not np.isfinite(rb_k_arg)) or rb_k_arg < 0.0:
        raise ValueError(f"--rb-gate-kappa must be finite and >= 0, got {args.rb_gate_kappa}")
    if rb_k_arg > 0.0 and si_eps_arg <= 0.0:
        raise ValueError("--rb-gate-kappa > 0 requires --single-interv-eps > 0.")
    if rb_k_arg > 0.0 and bool(args.kl_ema_forward):
        raise ValueError(
            "--rb-gate-kappa > 0 requires --no-kl-ema-forward (Thm 87 K_gate is Reverse-KL only)."
        )
    if (not np.isfinite(float(args.rb_gate_c_scale))) or float(args.rb_gate_c_scale) <= 0.0:
        raise ValueError(f"--rb-gate-c-scale must be finite and > 0, got {args.rb_gate_c_scale}")
    if (not np.isfinite(float(args.rb_gate_delta_z_max))) or float(args.rb_gate_delta_z_max) <= 0.0:
        raise ValueError(
            f"--rb-gate-delta-z-max must be finite and > 0, got {args.rb_gate_delta_z_max}"
        )
    if float(args.privq_tql_attn_ent_beta) < 0.0:
        raise ValueError(
            f"--privq-tql-attn-ent-beta must be >= 0, got {args.privq_tql_attn_ent_beta}"
        )
    if not (0.0 < float(args.privq_tql_attn_ent_target) <= 1.0):
        raise ValueError(
            f"--privq-tql-attn-ent-target must be in (0, 1], got {args.privq_tql_attn_ent_target}"
        )
    if int(args.privq_tql_batch_size) < 1:
        raise ValueError(f"--privq-tql-batch-size must be >= 1, got {args.privq_tql_batch_size}")
    if float(args.reading_target_weight) < 0.0:
        raise ValueError(f"--reading-target-weight must be >= 0, got {args.reading_target_weight}")
    if (not np.isfinite(float(args.hlgauss_weight))) or float(args.hlgauss_weight) < 0.0:
        raise ValueError(f"--hlgauss-weight must be finite and >= 0, got {args.hlgauss_weight}")
    if (not np.isfinite(float(args.actor_rank4_weight))) or (
        not np.isfinite(float(args.actor_hlgauss_weight))
    ):
        raise ValueError(
            "--actor-rank4-weight and --actor-hlgauss-weight must be finite "
            f"(got {args.actor_rank4_weight}, {args.actor_hlgauss_weight})"
        )
    if (not np.isfinite(float(args.cand_target_weight))) or float(args.cand_target_weight) < 0.0:
        raise ValueError(
            f"--cand-target-weight must be finite and >= 0, got {args.cand_target_weight}"
        )
    if (not np.isfinite(float(args.clip_power))) or float(args.clip_power) < 0.0:
        raise ValueError(f"--clip-power must be finite and >= 0, got {args.clip_power}")
    if (not np.isfinite(float(args.clip_min))) or float(args.clip_min) < 0.0:
        raise ValueError(f"--clip-min must be finite and >= 0, got {args.clip_min}")
    if (not np.isfinite(float(args.dual_clip))) or float(args.dual_clip) < 0.0:
        raise ValueError(f"--dual-clip must be finite and >= 0, got {args.dual_clip}")
    if (not np.isfinite(float(args.max_cohort_kl_rollback))) or float(
        args.max_cohort_kl_rollback
    ) < 0.0:
        raise ValueError(
            f"--max-cohort-kl-rollback must be finite and >= 0, got {args.max_cohort_kl_rollback}"
        )
    args.r12_dashboard_panel = str(args.r12_dashboard_panel).strip()
    args.r12_dashboard_bc_logits = str(args.r12_dashboard_bc_logits).strip()
    args.r12_dashboard_bc_ckpt = str(args.r12_dashboard_bc_ckpt).strip()
    args.r12_dashboard_gens = str(args.r12_dashboard_gens).strip()
    if int(args.r12_dashboard_every) < 0:
        raise ValueError(f"--r12-dashboard-every must be >= 0, got {args.r12_dashboard_every}")
    if int(args.r12_dashboard_rank_rows) < 2:
        raise ValueError(
            f"--r12-dashboard-rank-rows must be >= 2, got {args.r12_dashboard_rank_rows}"
        )
    if args.r12_dashboard_gens:
        for _gtok in args.r12_dashboard_gens.split(","):
            _gs = _gtok.strip()
            if not _gs:
                continue
            try:
                _gi = int(_gs)
            except ValueError as exc:
                raise ValueError(
                    f"--r12-dashboard-gens must be comma-separated positive ints, got {args.r12_dashboard_gens!r}"
                ) from exc
            if _gi <= 0:
                raise ValueError(
                    f"--r12-dashboard-gens entries must be > 0, got {_gi} in {args.r12_dashboard_gens!r}"
                )
    if (not np.isfinite(float(args.kl_ema_power))) or float(args.kl_ema_power) < 0.0:
        raise ValueError(f"--kl-ema-power must be finite and >= 0, got {args.kl_ema_power}")
    if (not np.isfinite(float(args.kl_ema_g0))) or float(args.kl_ema_g0) < 0.0:
        raise ValueError(f"--kl-ema-g0 must be finite and >= 0, got {args.kl_ema_g0}")
    if bool(args.kl_ref_frozen_bc):
        if bool(args.kl_ema_forward):
            raise ValueError(
                "--kl-ref-frozen-bc requires --no-kl-ema-forward (Reverse-KL only; "
                "Forward-KL to BC was empirically falsified at -9.67 PL120 in F5)."
            )
        if int(args.ref_reset_every) > 0 or int(args.ref_reset_early_every) > 0:
            raise ValueError(
                "--kl-ref-frozen-bc is mutually exclusive with --ref-reset-every > 0 "
                f"(got --ref-reset-every={args.ref_reset_every}, "
                f"--ref-reset-early-every={args.ref_reset_early_every})."
            )
        kl_ref_explicit = str(args.kl_ref_ckpt).strip()
        init_actor_arg = str(args.init_actor).strip()
        resume_dir_arg = str(args.resume_dir).strip()
        if kl_ref_explicit:
            if not Path(kl_ref_explicit).is_file():
                raise ValueError(
                    f"--kl-ref-frozen-bc: --kl-ref-ckpt does not exist: {kl_ref_explicit!r}"
                )
        else:
            has_init_actor = bool(init_actor_arg and Path(init_actor_arg).is_file())
            has_resumed_kl_ref = bool(
                resume_dir_arg and _find_resume_kl_ref(resume_dir_arg) is not None
            )
            if not (has_init_actor or has_resumed_kl_ref):
                raise ValueError(
                    "--kl-ref-frozen-bc requires an existing --kl-ref-ckpt, --init-actor, or "
                    "persisted actor.kl_ref.safetensors inside --resume-dir."
                )
    kl_active = (float(args.kl_ema_beta) > 0.0) or (
        float(args.kl_ema_power) <= 0.0 and float(args.kl_ema_end) > 0.0
    )
    if int(args.ref_reset_every) > 0 and bool(args.kl_ema_forward) and kl_active:
        raise ValueError(
            "--ref-reset-every > 0 requires Reverse-KL (--no-kl-ema-forward); "
            "Forward-KL was empirically falsified (F5 -9.67 PL120)."
        )
    if (not np.isfinite(float(args.core_muon_lr_mult))) or float(args.core_muon_lr_mult) < 0.0:
        raise ValueError(
            f"--core-muon-lr-mult must be finite and >= 0, got {args.core_muon_lr_mult}"
        )
    if (not np.isfinite(float(args.loop_kd_weight))) or float(args.loop_kd_weight) < 0.0:
        raise ValueError(f"--loop-kd-weight must be finite and >= 0, got {args.loop_kd_weight}")
    if (not np.isfinite(float(args.kl_unif_fwd_scale_end))) or float(
        args.kl_unif_fwd_scale_end
    ) < 0.0:
        raise ValueError(
            f"--kl-unif-fwd-scale-end must be finite and >= 0, got {args.kl_unif_fwd_scale_end}"
        )
    if float(args.pion_s1_guard_beta) < 0.0:
        raise ValueError(f"--pion-s1-guard-beta must be >= 0, got {args.pion_s1_guard_beta}")
    if int(args.opd_buffer_batch_size) < 1:
        raise ValueError(f"--opd-buffer-batch-size must be >= 1, got {args.opd_buffer_batch_size}")
    if not (0.0 <= float(args.opd_buffer_override_frac) <= 1.0):
        raise ValueError(
            f"--opd-buffer-override-frac must be in [0, 1], got {args.opd_buffer_override_frac}"
        )
    if float(args.opd_buffer_max_passes) <= 0.0:
        raise ValueError(f"--opd-buffer-max-passes must be > 0, got {args.opd_buffer_max_passes}")
    if float(args.opd_buffer_anchor_weight) < 0.0:
        raise ValueError(
            f"--opd-buffer-anchor-weight must be >= 0, got {args.opd_buffer_anchor_weight}"
        )
    if float(args.opd_buffer_grad_ratio_target) <= 0.0:
        raise ValueError(
            f"--opd-buffer-grad-ratio-target must be > 0, got {args.opd_buffer_grad_ratio_target}"
        )
    if float(args.opd_buffer_lr_scale) < 0.0:
        raise ValueError(f"--opd-buffer-lr-scale must be >= 0, got {args.opd_buffer_lr_scale}")
    if (not np.isfinite(float(args.kickstart_beta_start))) or float(
        args.kickstart_beta_start
    ) < 0.0:
        raise ValueError(
            f"--kickstart-beta-start must be finite and >= 0, got {args.kickstart_beta_start}"
        )
    if (not np.isfinite(float(args.kickstart_temp))) or float(args.kickstart_temp) <= 0.0:
        raise ValueError(f"--kickstart-temp must be finite and > 0, got {args.kickstart_temp}")
    if int(args.kickstart_decay_gens) < 0:
        raise ValueError(f"--kickstart-decay-gens must be >= 0, got {args.kickstart_decay_gens}")
    if args.utility_mode != "tenhou" and abs(float(args.lambda_4th) - 8.5) > 1.0e-6:
        raise ValueError(
            f"--lambda-4th={args.lambda_4th} has no effect when "
            f"--utility-mode={args.utility_mode!r} (P1-01); pass --utility-mode tenhou to "
            "customize the 4th-place penalty or keep default --lambda-4th 8.5."
        )
    er_beta = float(args.entropic_risk_beta)
    if (not np.isfinite(er_beta)) or abs(er_beta) > 5.0:
        raise ValueError(
            f"--entropic-risk-beta must be finite and in [-5.0, 5.0], got {args.entropic_risk_beta}"
        )
    if abs(er_beta) > 0.0 and str(args.multi_utility_mix).strip():
        raise ValueError(
            f"--entropic-risk-beta={args.entropic_risk_beta} is mutually exclusive with "
            f"non-empty --multi-utility-mix={args.multi_utility_mix!r}"
        )
    kl_cov_f = float(args.kl_cov_frac)
    if (not np.isfinite(kl_cov_f)) or kl_cov_f < 0.0 or kl_cov_f > 1.0:
        raise ValueError(
            f"--kl-cov-frac must be finite and in [0.0, 1.0], got {args.kl_cov_frac!r}"
        )
    kl_cov_c = float(args.kl_cov_coef)
    if (not np.isfinite(kl_cov_c)) or kl_cov_c < 0.0:
        raise ValueError(f"--kl-cov-coef must be finite and >= 0.0, got {args.kl_cov_coef!r}")
    kl_cov_m = str(args.kl_cov_mode).strip().lower()
    if kl_cov_m not in ("clip_cov", "ema", "old"):
        raise ValueError(
            f"Unsupported --kl-cov-mode={args.kl_cov_mode!r}; expected clip_cov|ema|old"
        )
    args.kl_cov_mode = kl_cov_m
    if kl_cov_m == "clip_cov" and kl_cov_c > 1.0:
        raise ValueError(
            f"--kl-cov-coef must be in [0.0, 1.0] when --kl-cov-mode='clip_cov', "
            f"got {args.kl_cov_coef!r}"
        )
    if (
        kl_cov_m == "old"
        and kl_cov_f > 0.0
        and kl_cov_c > 0.0
        and int(args.ppo_epochs) == 1
        and int(args.num_minibatches) == 1
    ):
        raise ValueError(
            "--kl-cov-mode='old' with --kl-cov-frac > 0 and --kl-cov-coef > 0 is a no-op when "
            "--ppo-epochs == 1 and --num-minibatches == 1 (grad D_KL(pi_old || pi_new) == 0 at "
            "theta == theta_old); use --kl-cov-mode='clip_cov' or 'ema', or set "
            "--ppo-epochs > 1 / --num-minibatches > 1"
        )
    if args.wave9_vr_pack:
        args.aivat_in_rl = True
        if args.imag_deal_m <= 0:
            args.imag_deal_m = 4
        args.fork_per_seat_draw_queues = True
        if args.live_vpi is None:
            args.live_vpi = True
        if args.adaptive_dr_cstar is None:
            args.adaptive_dr_cstar = True
        if args.fix_qmse_jacobian is None:
            args.fix_qmse_jacobian = True
        if args.unify_trunc_head is None:
            args.unify_trunc_head = True
        args.fork_delta_p = True
    args.live_vpi = bool(args.live_vpi) if args.live_vpi is not None else False
    args.adaptive_dr_cstar = (
        bool(args.adaptive_dr_cstar) if args.adaptive_dr_cstar is not None else False
    )
    args.fix_qmse_jacobian = (
        bool(args.fix_qmse_jacobian) if args.fix_qmse_jacobian is not None else False
    )
    args.unify_trunc_head = (
        bool(args.unify_trunc_head) if args.unify_trunc_head is not None else False
    )
    return args
