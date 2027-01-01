"""Startup summary and per-generation logging for v7.2 RL training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hydra3_tpu.cli.train_rl.io_utils import _atomic_write_text
from hydra3_tpu.config import V72ModelConfig, V72RlConfig, payoff_vector, payoff_vector_f64


def log_startup_summary(
    args: Any,
    rl_cfg: V72RlConfig,
    *,
    resolved_opt: str,
    kcfg: Any,
    backend: str,
    git_sha: str,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    privq_preset: str,
) -> None:
    """Print the detected TPU/optimizer config and active feature flags."""
    resolved_u4 = payoff_vector(
        rl_cfg.utility_mode,
        rl_cfg.lambda_4th,
        entropic_risk_beta=rl_cfg.entropic_risk_beta,
    )
    u4_str = "[" + ", ".join(f"{float(x):+.4f}" for x in resolved_u4) + "]"
    extra_flags: list[str] = []
    if rl_cfg.open_win_bonus != 0.0:
        extra_flags.append(f"open_win_bonus={rl_cfg.open_win_bonus}")
    if rl_cfg.dama_win_bonus != 0.0:
        extra_flags.append(f"dama_win_bonus={rl_cfg.dama_win_bonus}")
    if rl_cfg.riichi_penalty != 0.0:
        extra_flags.append(f"riichi_penalty={rl_cfg.riichi_penalty}")
    if rl_cfg.fork_prism_regime_splits:
        extra_flags.append("fork_prism_splits=True")
    if rl_cfg.nap_w_out_cap > 0.0 or rl_cfg.nap_gamma_decay > 0.0:
        extra_flags.append(
            f"nap=({rl_cfg.nap_w_out_cap},{rl_cfg.nap_gamma_decay},{rl_cfg.nap_gamma_drift_thr})"
        )
    if rl_cfg.nap_every > 0:
        extra_flags.append(
            f"nap_proj=(every={rl_cfg.nap_every},tgt={rl_cfg.nap_target},"
            f"beta={rl_cfg.nap_shrink_beta:g},start={rl_cfg.nap_start_gen})"
        )
    if rl_cfg.singular_clip_every > 0:
        extra_flags.append(
            f"sclip=(every={rl_cfg.singular_clip_every},cmax={rl_cfg.singular_clip_cmax:g},"
            f"tgt={rl_cfg.nap_target},start={rl_cfg.nap_start_gen})"
        )
    if rl_cfg.cispo_weight > 0.0:
        c_lo_tag = f"{rl_cfg.cispo_eps_lo:g}" if rl_cfg.cispo_eps_lo >= 0.0 else "clip_lo"
        c_hi_tag = f"{rl_cfg.cispo_eps_hi:g}" if rl_cfg.cispo_eps_hi >= 0.0 else "clip_hi"
        extra_flags.append(f"cispo={rl_cfg.cispo_weight:g}({c_lo_tag},{c_hi_tag})")
    if abs(rl_cfg.gae_lambda_critic - 1.0) > 1.0e-9:
        extra_flags.append(f"gae_lam_c={rl_cfg.gae_lambda_critic:g}")
    if rl_cfg.critic_l2_init_wd > 0.0 or rl_cfg.actor_l2_init_wd > 0.0:
        extra_flags.append(f"l2_init=({rl_cfg.actor_l2_init_wd:g},{rl_cfg.critic_l2_init_wd:g})")
    if rl_cfg.q_huber_delta > 0.0:
        extra_flags.append(f"q_huber={rl_cfg.q_huber_delta:g}")
    if rl_cfg.multi_utility_mix:
        extra_flags.append(f"multi_u4=({rl_cfg.multi_utility_mix},ctde={int(rl_cfg.ctde_priv_u4)})")
    if abs(rl_cfg.entropic_risk_beta) >= 1.0e-7:
        extra_flags.append(f"er_beta={rl_cfg.entropic_risk_beta:+.4g}")
    if rl_cfg.enable_edm2_ema:
        sig_str = ",".join(f"{s:g}" for s in rl_cfg.edm2_sigmas)
        extra_flags.append(f"edm2_ema=({sig_str})")
    if rl_cfg.dr_p_gate_p0 > 0.0:
        extra_flags.append(f"dr_p0={rl_cfg.dr_p_gate_p0:g}")
    if rl_cfg.q_beh_commit_floor > 0.0:
        extra_flags.append(f"q_beh={rl_cfg.q_beh_commit_floor:g}")
    if rl_cfg.single_interv_eps > 0.0:
        si_tag = f"si_eps={rl_cfg.single_interv_eps:g}"
        if rl_cfg.rb_gate_kappa > 0.0:
            si_tag += f",rb_k={rl_cfg.rb_gate_kappa:g}"
        extra_flags.append(si_tag)
    if rl_cfg.kl_riichi_dama_one_sided:
        extra_flags.append("kl_rd_1s=True")
    if rl_cfg.privq_tql_attn_ent_beta > 0.0:
        extra_flags.append(
            f"tql=({rl_cfg.privq_tql_attn_ent_beta:g},{rl_cfg.privq_tql_attn_ent_target:g})"
        )
    if rl_cfg.reading_target_weight > 0.0 or rl_cfg.reading_target_end > 0.0:
        if rl_cfg.reading_target_end >= 0.0:
            extra_flags.append(
                f"reading_w={rl_cfg.reading_target_weight:g}->{rl_cfg.reading_target_end:g}"
            )
        else:
            extra_flags.append(f"reading_w={rl_cfg.reading_target_weight:g}")
    if rl_cfg.pion_s1_guard_beta > 0.0:
        extra_flags.append(f"s1_guard={rl_cfg.pion_s1_guard_beta:g}")
    if rl_cfg.clip_power > 0.0 or abs(rl_cfg.clip_min - 0.015) > 1.0e-12:
        extra_flags.append(f"clip_pow={rl_cfg.clip_power:g}(min={rl_cfg.clip_min:g})")
    if abs(float(rl_cfg.dual_clip) - 2.0) > 1.0e-9:
        extra_flags.append(f"dual_clip={float(rl_cfg.dual_clip):g}")
    if float(getattr(rl_cfg, "max_cohort_kl_rollback", 0.0)) > 0.0:
        extra_flags.append(f"kl_rb={float(rl_cfg.max_cohort_kl_rollback):g}")
    if str(getattr(args, "r12_dashboard_panel", "") or "").strip():
        extra_flags.append("r12_dash")
    if rl_cfg.kl_ema_power > 0.0:
        if rl_cfg.kl_ema_g0 > 0.0:
            extra_flags.append(f"kl_ema_pow={rl_cfg.kl_ema_power:g}(g0={rl_cfg.kl_ema_g0:g})")
        else:
            extra_flags.append(f"kl_ema_pow={rl_cfg.kl_ema_power:g}")
    if rl_cfg.kl_ref_frozen_bc:
        extra_flags.append("kl_ref_frozen_bc=1")
    pin_gens_str = str(getattr(args, "pin_resume_gens", "") or "").strip()
    if pin_gens_str:
        extra_flags.append(f"pin_gens={pin_gens_str}")
    if rl_cfg.kl_cov_frac > 0.0 and rl_cfg.kl_cov_coef > 0.0:
        extra_flags.append(
            f"kl_cov=({rl_cfg.kl_cov_mode},f={rl_cfg.kl_cov_frac:g},c={rl_cfg.kl_cov_coef:g})"
        )
    if rl_cfg.ref_reset_early_every > 0 and rl_cfg.ref_reset_early_until_gen > 0:
        extra_flags.append(
            f"ref_reset_early={rl_cfg.ref_reset_early_every}@{rl_cfg.ref_reset_early_until_gen}"
        )
    if float(args.core_muon_lr_mult) > 0.0:
        extra_flags.append(f"core_muon_lr_mult={float(args.core_muon_lr_mult):g}")
    if float(args.loop_kd_weight) > 0.0:
        extra_flags.append(f"loop_kd_w={float(args.loop_kd_weight):g}")
    if float(args.kickstart_beta_start) > 0.0 and int(args.kickstart_decay_gens) > 0:
        extra_flags.append(
            f"kickstart=(b={float(args.kickstart_beta_start):g},"
            f"T={float(args.kickstart_temp):g},"
            f"d={int(args.kickstart_decay_gens)}g,"
            f"{args.kickstart_schedule},"
            f"sup_kl_ema={int(bool(args.kickstart_suppress_kl_ema))})"
        )
    if abs(rl_cfg.kl_unif_fwd_scale_end - 1.0) > 1.0e-12:
        extra_flags.append(f"fwd_kl_scale=1->{rl_cfg.kl_unif_fwd_scale_end:g}")
    if rl_cfg.opd_buffer_dir:
        extra_flags.append(
            f"opd_buf=(B={rl_cfg.opd_buffer_batch_size},ov={rl_cfg.opd_buffer_override_frac:g},"
            f"p={rl_cfg.opd_buffer_max_passes:g})"
        )
    if actor_cfg.has_tok_ext:
        extra_flags.append(f"wire=v{actor_cfg.wire_version}(ev={actor_cfg.max_events})")
        if abs(float(rl_cfg.v73_new_layer_lr_mult) - 1.0) > 1.0e-7:
            extra_flags.append(
                f"v73_lr_mult=({rl_cfg.v73_new_layer_lr_mult:g},{rl_cfg.v73_new_layer_warmup_gens}g)"
            )
    if rl_cfg.packed_tok_pub:
        extra_flags.append("ptok=1")
    if privq_cfg.enable_qboost_4seat:
        extra_flags.append("qboost4=1")
    if privq_cfg.uses_critic_perm24:
        extra_flags.append("critic_perm24=1")
    if privq_cfg.uses_critic_assign4x4:
        extra_flags.append("critic_assign4x4=1")
    if rl_cfg.s3_privq_replay:
        extra_flags.append("s3_privq_replay=1")
    if privq_preset != args.preset:
        extra_flags.append(f"privq_preset={privq_preset}")
    if (not actor_cfg.enable_event_gru) or (not privq_cfg.enable_event_gru):
        if actor_cfg.enable_event_gru == privq_cfg.enable_event_gru:
            extra_flags.append(f"event_gru={int(actor_cfg.enable_event_gru)}")
        else:
            extra_flags.append(
                f"event_gru={int(actor_cfg.enable_event_gru)}/{int(privq_cfg.enable_event_gru)}"
            )
    if actor_cfg.enable_s3_equiv:
        extra_flags.append("s3_equiv=1")
    if actor_cfg.directed_graph_bias:
        extra_flags.append("dir_graph=1")
    if actor_cfg.enable_boardmix:
        extra_flags.append("boardmix=1")
    if actor_cfg.enable_cand_direct:
        extra_flags.append("cand_direct=1")
    if actor_cfg.retro_event_pool:
        extra_flags.append("retro_ev_pool=1")
    if actor_cfg.retro_event_residual:
        extra_flags.append("retro_ev_res=1")
    if actor_cfg.uses_per_tile_readout:
        extra_flags.append(f"readout=per_tile(K={actor_cfg.readout_tile_slots})")
    if actor_cfg.enable_scorer_pre_rmsnorm:
        extra_flags.append("pre_rms=1")
    if actor_cfg.scorer_fp32_head:
        extra_flags.append("fp32_head=1")
    if abs(rl_cfg.hlgauss_weight - 0.15) > 1.0e-12:
        extra_flags.append(f"hlg_w={rl_cfg.hlgauss_weight:g}")
    if rl_cfg.actor_rank4_weight >= 0.0:
        extra_flags.append(f"actor_rk4_w={rl_cfg.actor_rank4_weight:g}")
    if rl_cfg.actor_hlgauss_weight >= 0.0:
        extra_flags.append(f"actor_hlg_w={rl_cfg.actor_hlgauss_weight:g}")
    if rl_cfg.cand_target_weight > 0.0:
        extra_flags.append(f"cand_tgt_w={rl_cfg.cand_target_weight:g}")
    extra_str = (" " + " ".join(extra_flags)) if extra_flags else ""
    print(
        f"[TPU] Detected {kcfg} -> backend={backend} opt={resolved_opt} "
        f"utility={rl_cfg.utility_mode}(u4={u4_str}) "
        f"cautious={rl_cfg.cautious_adam_mask}/{rl_cfg.cautious_wd} beta2={rl_cfg.adam_beta2} "
        f"bf16_ns={rl_cfg.muon_bf16_ns} hyperball={rl_cfg.enable_hyperball} "
        f"fwd_kl={rl_cfg.kl_ema_forward} crn_group={rl_cfg.crn_group} "
        f"vgrp={rl_cfg.use_vgrp}/fk={rl_cfg.vgrp_for_forks}(r>={rl_cfg.vgrp_min_round}) "
        f"vr2={rl_cfg.aivat_in_rl}(m={rl_cfg.imag_deal_m}) psq={rl_cfg.fork_per_seat_draw_queues} "
        f"mb={rl_cfg.num_minibatches} accum={rl_cfg.actor_accum_gens}{extra_str} git={git_sha}",
        flush=True,
    )
    if abs(float(args.entropic_risk_beta)) >= 1.0e-7:
        resolved_u4_f64 = payoff_vector_f64(
            rl_cfg.utility_mode,
            rl_cfg.lambda_4th,
            entropic_risk_beta=rl_cfg.entropic_risk_beta,
        )
        u12_gap = float(resolved_u4_f64[0] - resolved_u4_f64[1])
        avoid4_ratio = (
            float((resolved_u4_f64[2] - resolved_u4_f64[3]) / u12_gap)
            if abs(u12_gap) > 0.0
            else float("nan")
        )
        print(
            f"[utility] entropic_risk_beta={float(args.entropic_risk_beta):+.4f} "
            f"u4={u4_str} avoid4_ratio={avoid4_ratio:.4f}",
            flush=True,
        )


def _prune_jsonl_from_gen(
    path: Path,
    start_gen: int,
    gen_keys: tuple[str, ...] = ("gen", "iter"),
) -> int:
    """Atomically prune JSONL rows with gen >= `start_gen` (plus torn lines) on same-dir resume."""
    if not path.is_file():
        return 0
    cutoff = int(start_gen)
    kept: list[str] = []
    removed = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
            if not isinstance(rec, dict):
                removed += 1
                continue
            g_val: int | None = None
            for key in gen_keys:
                raw_g = rec.get(key)
                if raw_g is not None:
                    if isinstance(raw_g, bool):
                        raise TypeError("boolean generation value")
                    g_val = int(raw_g)
                    break
        except (json.JSONDecodeError, OverflowError, TypeError, ValueError):
            removed += 1
            continue
        if g_val is not None and g_val >= cutoff:
            removed += 1
            continue
        kept.append(s)
    if removed > 0:
        _atomic_write_text(path, ("\n".join(kept) + "\n") if kept else "")
    return removed


def record_generation_metrics(
    metrics_path: Path,
    alerts_path: Path,
    m: dict[str, float],
    alerts: list[dict[str, Any]],
    alert_hist: list[dict[str, float]],
) -> None:
    """Append per-gen metrics/alerts JSONL and maintain the 20-gen alert history."""
    alert_hist.append(m)
    if len(alert_hist) > 20:
        alert_hist.pop(0)
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(m) + "\n")
    if alerts:
        with alerts_path.open("a", encoding="utf-8") as f:
            for a in alerts:
                f.write(json.dumps(a) + "\n")


def log_generation(
    args: Any,
    rl_cfg: V72RlConfig,
    gen: int,
    m: dict[str, float],
    alerts: list[dict[str, Any]],
) -> None:
    """Emit the one-line per-generation training status log."""
    vr2_log = (
        f" vr2(w={m.get('aivat_w_l2', 0.0):.2f} vr={m.get('aivat_vr_factor', 1.0):.2f}x "
        f"ch={int(m.get('aivat_active_ch', 0.0))} k={int(m.get('aivat_n_imag_kyoku', 0.0))} "
        f"{m.get('aivat_ms', 0.0):.1f}ms)"
        if rl_cfg.aivat_in_rl
        else ""
    )
    opd_buf_log = (
        f" opd_buf(l={m.get('opd_buf_loss', 0.0):.3f} r={m.get('opd_buf_grad_ratio', 0.0):.2f} "
        f"kl={m.get('opd_buf_kl_drift', 0.0):.3f} ov={m.get('opd_buf_ov_retention', 0.0):.2f} "
        f"n={int(m.get('opd_buf_active_roots', 0.0))})"
        if rl_cfg.opd_buffer_dir
        else ""
    )
    rltt_log = (
        f" rltt(kl={m.get('rltt_kl_k1_k2', 0.0):.4f} "
        f"ee={100.0 * m.get('rltt_early_exit_1e3', 0.0):.1f}%)"
        if "rltt_kl_k1_k2" in m
        else ""
    )
    ks_beta_val = float(m.get("kickstart_beta", m.get("ks_beta", 0.0)))
    ks_log = (
        f" ks(b={ks_beta_val:.2f} "
        f"kl={float(m.get('ks_kl_fwd', m.get('actor/ks_kl_fwd', m.get('kickstart_kl', 0.0)))):.2f} "
        f"ag={float(m.get('ks_top1_agree', m.get('actor/ks_top1_agree', m.get('kickstart_agree', 0.0)))):.2f} "
        f"gr={float(m.get('ks_grad_ratio', m.get('actor/ks_grad_ratio', m.get('kickstart_grad_ratio', 0.0)))):.2f} "
        f"{float(m.get('kickstart_ms', m.get('kickstart_teacher_ms', 0.0))):.0f}ms)"
        if ks_beta_val > 0.0
        else ""
    )
    kl_cov_log = (
        f" klcov(l={float(m.get('kl_cov_loss', m.get('actor/kl_cov_loss', 0.0))):.4f} "
        f"af={100.0 * float(m.get('kl_cov_active_frac', m.get('actor/kl_cov_active_frac', 0.0))):.2f}% "
        f"cov={float(m.get('kl_cov_pos_cov_mean', m.get('actor/kl_cov_pos_cov_mean', 0.0))):.3f})"
        if ("kl_cov_loss" in m or "actor/kl_cov_loss" in m)
        else ""
    )
    kl_rb_cnt = round(float(m.get("kl_rollback_count", 0.0)))
    kl_rb_log = (
        f" klrb={kl_rb_cnt}"
        + (
            f"(trig:{float(m.get('kl_rollback_kl', 0.0)):.4f})"
            if float(m.get("kl_rollback_triggered", 0.0)) > 0.5
            else ""
        )
        if kl_rb_cnt > 0
        else ""
    )
    print(
        f"[gen {gen:4d}/{args.gens}] {m['decisions_per_sec']:7,.0f} dec/s | "
        f"gen={m['gen_s']:.2f}s (r={m['rollout_s']:.2f} sw={m['sweep_gae_s']:.2f} "
        f"fk={m['fork_s']:.2f} a={m['actor_upd_s']:.2f} c={m['critic_upd_s']:.2f}) | "
        f"ent={m.get('actor/entropy', 0.0):.3f} b1={m.get('actor/loss_b1', 0.0):.3f} "
        f"q_ce={m.get('critic/q_act_rk4_ce', 0.0):.3f} ev={m.get('critic_ev', 0.0):.3f} "
        f"tv_ce={m.get('tv_unif/tv_q_rk4_ce', 0.0):.3f} "
        f"hdl={m.get('hero_dealin_per_kyoku', 0.0):.3f} "
        f"tron={m.get('table_ron_per_kyoku', m.get('dealin_per_kyoku', 0.0)):.3f} "
        f"gn={m['actor_grad_norm']:.2f}/{m['critic_grad_norm']:.2f} "
        f"nf={int(m['nonfinite'])} al={len(alerts)}"
        f"{vr2_log}{opd_buf_log}{rltt_log}{ks_log}{kl_cov_log}{kl_rb_log}",
        flush=True,
    )
