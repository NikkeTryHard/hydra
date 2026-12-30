"""Commit-E RL schedules, EMA updates, LR/KL anneals, and optimizer-mode resolution."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from ..config import V72RlConfig
from ..safetensors_io import ParamsDict


def v73_new_layer_lr_mult_for_gen(stage_gen: int | None, rl_cfg: V72RlConfig) -> float:
    """Linear warmup decay `v73_new_layer_lr_mult -> 1.0` over `stage_gen in [1..warmup_gens]`."""
    base_mult = float(getattr(rl_cfg, "v73_new_layer_lr_mult", 1.0))
    if abs(base_mult - 1.0) <= 1.0e-7:
        return 1.0
    warmup_g = int(getattr(rl_cfg, "v73_new_layer_warmup_gens", 320))
    if stage_gen is None or warmup_g <= 0:
        return base_mult
    if int(stage_gen) > warmup_g:
        return 1.0
    frac = min(1.0, float(max(0, int(stage_gen) - 1)) / float(max(1, warmup_g)))
    return base_mult + frac * (1.0 - base_mult)


def resolve_opt_mode(rl_cfg: V72RlConfig) -> str:
    """Resolve effective optimizer mode in {'adamw', 'muon', 'pion'} cleanly."""
    mode = str(getattr(rl_cfg, "opt_mode", "auto")).strip().lower()
    if mode == "auto":
        return "muon" if rl_cfg.use_muon else "adamw"
    if mode in ("adamw", "clean_adamw", "cautious_adamw"):
        return "adamw"
    if mode not in ("muon", "pion"):
        raise ValueError(
            f"Unknown opt_mode {mode!r}; expected 'auto', 'pion', 'muon', 'adamw', 'clean_adamw', or 'cautious_adamw'"
        )
    return mode


def edm2_sigma_rel_to_gamma(sigma_rel: float) -> float:
    """Solve EDM2 power-EMA exponent gamma > 0 from relative width sigma_rel (arXiv:2312.02696).

    Solves sigma_rel^2 = (gamma + 1) / ((gamma + 2)^2 * (gamma + 3)) via 64-iteration bisection
    on [0.0, 1e6]. The RHS decreases strictly from 1/12 at gamma = 0 toward 0.
    """
    s = float(sigma_rel)
    if s <= 0.0:
        raise ValueError(f"sigma_rel must be > 0.0, got {sigma_rel!r}")
    target = s * s
    if s >= math.sqrt(1.0 / 12.0) or target >= (1.0 / 12.0):
        return 0.0
    lo = 0.0
    hi = 1.0e6
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        val = (mid + 1.0) / (((mid + 2.0) ** 2) * (mid + 3.0))
        if val > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def edm2_power_ema_beta(step: int, gamma: float) -> float:
    """Return EDM2 power-function EMA decay beta_t = (1 - 1/t)^(gamma + 1) (arXiv:2312.02696)."""
    t = max(1, int(step))
    if t <= 1:
        return 0.0
    return float((1.0 - 1.0 / float(t)) ** (float(gamma) + 1.0))


def update_ema(
    ema_params: ParamsDict,
    master_params: ParamsDict,
    beta: float | jax.Array,
) -> ParamsDict:
    """Exact FP32 EMA update: theta_ema <- beta * theta_ema + (1 - beta) * theta_master."""
    b = jnp.asarray(beta, dtype=jnp.float32)
    one_m = jnp.float32(1.0) - b
    return jax.tree.map(lambda e, m: b * e + one_m * m, ema_params, master_params)


# Exact Commit-E Schedules (v72_rl_trainer.cu:933-965, 1450-1486)


def scheduled_lr(
    base_lr: float,
    min_ratio: float,
    step: int,
    warmup: int,
    total: int,
    *,
    schedule_mode: str = "cosine",
    power: float = 0.5,
    wsd_stable_frac: float = 0.82,
) -> float:
    if warmup > 0 and step <= warmup:
        return base_lr * (float(step) / float(warmup))
    mr = max(0.0, min(1.0, float(min_ratio)))
    if mr >= 0.9999:
        return base_lr
    if schedule_mode == "powerlaw":
        g0 = max(1, int(warmup))
        ratio = (float(g0) / float(max(int(step), g0))) ** float(power)
        return max(base_lr * mr, base_lr * ratio)
    if schedule_mode == "wsd":
        # Stage-relative Warmup-Stable-Decay (P2-08, arXiv:2602.06797): hold peak LR through wsd_stable_frac.
        eff_span = max(1, int(total) - int(warmup))
        sf = min(1.0, max(0.0, float(wsd_stable_frac)))
        decay_start = int(warmup) + round(sf * float(eff_span))
        if int(step) <= decay_start:
            return base_lr
        decay_len = max(1, int(total) - decay_start)
        tau_d = min(1.0, float(int(step) - decay_start) / float(decay_len))
        return base_lr * (mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * tau_d)))
    if schedule_mode != "cosine":
        raise ValueError(
            f"Unknown schedule_mode {schedule_mode!r}; expected 'cosine', 'powerlaw', or 'wsd'"
        )
    tau = min(1.0, float(max(0, step - warmup)) / float(max(1, total - warmup)))
    return base_lr * (mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * tau)))


def scheduled_kl_unif(
    kl_start: float,
    kl_end: float,
    step: int,
    warmup: int,
    total: int,
    *,
    schedule_mode: str = "cosine",
    power: float = 0.3,
) -> float:
    if kl_end < 0.0:
        return max(0.0, kl_start)
    if schedule_mode == "powerlaw":
        g0 = max(1, int(warmup))
        ks = max(0.0, float(kl_start))
        ke = max(0.0, float(kl_end))
        ratio = (float(g0) / float(max(int(step), g0))) ** float(power)
        return max(ke, ks * ratio)
    if schedule_mode == "wsd":
        tau_e = min(1.0, float(max(0, step - 1)) / float(max(1, total - 1)))
        cos_e = 0.5 * (1.0 + math.cos(math.pi * tau_e))
        return kl_end + (kl_start - kl_end) * cos_e
    if schedule_mode != "cosine":
        raise ValueError(
            f"Unknown schedule_mode {schedule_mode!r}; expected 'cosine', 'powerlaw', or 'wsd'"
        )
    tau_e = min(1.0, float(max(0, step - 1)) / float(max(1, total - 1)))
    cos_e = 0.5 * (1.0 + math.cos(math.pi * tau_e))
    return kl_end + (kl_start - kl_end) * cos_e


def scheduled_kl_ema_beta(
    rl_cfg: V72RlConfig,
    *,
    rl_gen: int,
    critic_only: bool,
    cos_e: float = 1.0,
    kickstart_beta: float = 0.0,
) -> float:
    """Single source of truth for scheduled KL-anchor weight alpha(gen).

    Supports v8 power-law ``kl_ema_g0 > 0`` decay ``alpha_0 / (1 + g_post / g_0)^p`` (with
    ``g_post = max(0, rl_gen - lr_warmup_gens)`` or ``max(0, rl_gen - 1)`` when
    ``lr_warmup_gens <= 0``, holding peak ``alpha_0`` while ``critic_only=True``), legacy
    ``kl_ema_power > 0``, cosine ``kl_ema_end >= 0``, constant fallback, and optional
    kickstarting suppression.
    """
    kl_ema_end = float(getattr(rl_cfg, "kl_ema_end", -1.0))
    kl_ema_power = float(getattr(rl_cfg, "kl_ema_power", 0.0))
    kl_ema_g0 = float(getattr(rl_cfg, "kl_ema_g0", 0.0))
    kl_ema_start = float(rl_cfg.kl_ema_beta)
    w_ref = max(1, int(rl_cfg.lr_warmup_gens))
    if kl_ema_g0 > 0.0 and kl_ema_power > 0.0:
        if kl_ema_start <= 0.0:
            kl_ema_cur = 0.0
        elif critic_only:
            kl_ema_cur = kl_ema_start
        else:
            lr_w = int(rl_cfg.lr_warmup_gens)
            g_post = max(0, int(rl_gen) - lr_w) if lr_w > 0 else max(0, int(rl_gen) - 1)
            kl_ema_cur = max(
                max(0.0, kl_ema_end),
                kl_ema_start / ((1.0 + float(g_post) / kl_ema_g0) ** kl_ema_power),
            )
    elif kl_ema_power > 0.0:
        if kl_ema_start <= 0.0:
            kl_ema_cur = 0.0
        else:
            r_ema = (
                (float(w_ref) / float(rl_gen)) ** kl_ema_power
                if (not critic_only) and (int(rl_gen) > w_ref)
                else 1.0
            )
            kl_ema_cur = max(max(0.0, kl_ema_end), kl_ema_start * r_ema)
    elif kl_ema_end >= 0.0:
        kl_ema_cur = max(0.0, kl_ema_end + (kl_ema_start - kl_ema_end) * float(cos_e))
    else:
        kl_ema_cur = max(0.0, kl_ema_start)

    ks_beta_start = float(getattr(rl_cfg, "kickstart_beta_start", 0.0))
    if (
        bool(getattr(rl_cfg, "kickstart_suppress_kl_ema", True))
        and (ks_beta_start > 0.0)
        and (float(kickstart_beta) > 0.0)
    ):
        ks_frac = min(1.0, max(0.0, float(kickstart_beta) / ks_beta_start))
        kl_ema_cur = kl_ema_cur * (1.0 - ks_frac)
    return float(kl_ema_cur)


def generation_schedule(
    gen: int,
    rl_cfg: V72RlConfig,
    *,
    gpa_flat_lr: bool = True,
) -> dict[str, float | bool | int]:
    """Exact 1-indexed stage-relative generation schedule (P2-08 WSD + Commit-E critic warmup + anneals).

    When Smooth GPA (`actor_gpa_mu_x > 0` and `actor_gpa_mu_y > 0`) is active on the actor and
    `gpa_flat_lr=True`, the actor holds flat peak LR after linear warmup (Schedule-Free GPA avoids
    compounding WSD/cosine/power-law cooldown on top of primal averaging), while the critic keeps
    its normal schedule. Pass `gpa_flat_lr=False` to explicitly opt into compounding actor LR decay.
    """
    stage_start = int(getattr(rl_cfg, "stage_start_gen", 0))
    stage_target = int(getattr(rl_cfg, "stage_target_gens", 0))
    eff_gen = max(1, int(gen) - stage_start) if stage_start > 0 else int(gen)
    eff_total = stage_target if stage_target > 0 else max(1, int(rl_cfg.gens) - stage_start)
    wsd_sf = float(getattr(rl_cfg, "wsd_stable_frac", 0.82))

    g_cw = rl_cfg.critic_warmup_gens
    critic_only = eff_gen <= g_cw
    rl_gen = max(1, eff_gen - g_cw)
    g_rl = max(1, eff_total - g_cw)
    sched_mode = rl_cfg.schedule_mode

    actor_gpa_active = bool(
        float(getattr(rl_cfg, "actor_gpa_mu_x", 0.0)) > 0.0
        and float(getattr(rl_cfg, "actor_gpa_mu_y", 0.0)) > 0.0
    )
    eff_actor_min_ratio = 1.0 if (actor_gpa_active and gpa_flat_lr) else rl_cfg.lr_min_ratio
    actor_lr = scheduled_lr(
        rl_cfg.actor_lr,
        eff_actor_min_ratio,
        rl_gen,
        rl_cfg.lr_warmup_gens,
        g_rl,
        schedule_mode=sched_mode,
        power=rl_cfg.lr_power,
        wsd_stable_frac=wsd_sf,
    )

    # Commit-E independent critic warmup clock + continuous VRPO v2 two-timescale critic LR
    # (1:1 parity with CUDA v72_rl_trainer.cu:3987-3999 — eliminates +262%..+394% jump at rl_gen == lr_warmup_gens + 1!)
    w_crit = min(g_cw, max(1, rl_cfg.lr_warmup_gens)) if g_cw > 0 else rl_cfg.lr_warmup_gens
    actor_lr_ratio = (
        min(1.0, max(0.0, actor_lr / max(rl_cfg.actor_lr, 1.0e-12)))
        if (not critic_only and rl_gen > rl_cfg.lr_warmup_gens)
        else 1.0
    )
    if critic_only and rl_cfg.critic_warmup_lr > 0.0:
        critic_lr = rl_cfg.critic_warmup_lr
    else:
        critic_base_sched = scheduled_lr(
            rl_cfg.critic_lr,
            rl_cfg.lr_min_ratio,
            eff_gen,
            w_crit,
            eff_total,
            schedule_mode=sched_mode,
            power=rl_cfg.lr_power,
            wsd_stable_frac=wsd_sf,
        )
        if (
            rl_cfg.critic_lr_exp > 0.0
            and abs(float(rl_cfg.critic_lr_exp) - 1.0) > 1.0e-4
            and eff_gen > w_crit
            and rl_cfg.critic_lr > 0.0
        ):
            critic_ratio = min(1.0, max(1.0e-6, critic_base_sched / rl_cfg.critic_lr))
            critic_lr = rl_cfg.critic_lr * (critic_ratio ** float(rl_cfg.critic_lr_exp))
        else:
            critic_lr = critic_base_sched

    w_ref = max(1, int(rl_cfg.lr_warmup_gens))
    clip_power = float(getattr(rl_cfg, "clip_power", 0.0))
    clip_min = float(getattr(rl_cfg, "clip_min", 0.015))
    if clip_power > 0.0:
        if (not critic_only) and (rl_gen > w_ref):
            clip_ratio = min(1.0, max(0.0, (float(w_ref) / float(rl_gen)) ** clip_power))
        else:
            clip_ratio = 1.0
        eff_clip_lo = max(clip_min, float(rl_cfg.clip_lo) * clip_ratio)
        eff_clip_hi = max(clip_min, float(rl_cfg.clip_hi) * clip_ratio)
    elif rl_cfg.decay_clip and (not critic_only) and (rl_gen > rl_cfg.lr_warmup_gens):
        eff_clip_lo = max(clip_min, float(rl_cfg.clip_lo) * actor_lr_ratio)
        eff_clip_hi = max(clip_min, float(rl_cfg.clip_hi) * actor_lr_ratio)
    else:
        eff_clip_lo = float(rl_cfg.clip_lo)
        eff_clip_hi = float(rl_cfg.clip_hi)

    # Entropy scale (cosine), kl_unif (cosine or power-law), and optional kl_ema / fwd-KL anneals
    tau_e = min(1.0, float(max(0, rl_gen - 1)) / float(max(1, g_rl - 1)))
    cos_e = 0.5 * (1.0 + math.cos(math.pi * tau_e))
    if rl_cfg.ent_scale_end < 0.0:
        ent_scale = max(0.0, rl_cfg.ent_scale_start)
    else:
        ent_scale = rl_cfg.ent_scale_end + (rl_cfg.ent_scale_start - rl_cfg.ent_scale_end) * cos_e

    kl_unif = scheduled_kl_unif(
        rl_cfg.kl_unif_beta,
        rl_cfg.kl_unif_end,
        rl_gen,
        rl_cfg.lr_warmup_gens,
        g_rl,
        schedule_mode=sched_mode,
        power=rl_cfg.kl_unif_power,
    )

    fwd_scale_end = float(getattr(rl_cfg, "kl_unif_fwd_scale_end", 1.0))
    if abs(fwd_scale_end - 1.0) <= 1.0e-12:
        kl_unif_fwd_scale = 1.0
    elif float(rl_cfg.kl_unif_power) > 0.0 and fwd_scale_end < 1.0:
        r_fwd = (
            (float(w_ref) / float(rl_gen)) ** float(rl_cfg.kl_unif_power)
            if (not critic_only) and (rl_gen > w_ref)
            else 1.0
        )
        kl_unif_fwd_scale = max(fwd_scale_end, r_fwd)
    else:
        kl_unif_fwd_scale = max(0.0, fwd_scale_end + (1.0 - fwd_scale_end) * cos_e)

    # Online Forward-KL Kickstarting beta schedule + single-source kl_ema schedule
    ks_ckpt = str(getattr(rl_cfg, "kickstart_teacher_ckpt", "") or "").strip()
    ks_beta_start = float(getattr(rl_cfg, "kickstart_beta_start", 0.0))
    ks_decay_gens = int(getattr(rl_cfg, "kickstart_decay_gens", 0))
    ks_sched = str(getattr(rl_cfg, "kickstart_schedule", "linear")).strip().lower()
    if (
        (not ks_ckpt)
        or (ks_beta_start <= 0.0)
        or (ks_decay_gens <= 0)
        or critic_only
        or (rl_gen > ks_decay_gens)
    ):
        kickstart_beta = 0.0
    else:
        ks_frac_t = float(rl_gen - 1) / float(ks_decay_gens)
        if ks_sched == "cosine":
            kickstart_beta = 0.5 * ks_beta_start * (1.0 + math.cos(math.pi * ks_frac_t))
        else:
            kickstart_beta = ks_beta_start * (1.0 - ks_frac_t)
        kickstart_beta = max(0.0, kickstart_beta)

    kl_ema_cur = scheduled_kl_ema_beta(
        rl_cfg,
        rl_gen=rl_gen,
        critic_only=critic_only,
        cos_e=cos_e,
        kickstart_beta=kickstart_beta,
    )

    reading_w_start = max(0.0, float(getattr(rl_cfg, "reading_target_weight", 0.0)))
    reading_w_end = float(getattr(rl_cfg, "reading_target_end", -1.0))
    if reading_w_end >= 0.0:
        reading_w_cur = max(0.0, reading_w_end + (reading_w_start - reading_w_end) * cos_e)
    else:
        reading_w_cur = reading_w_start

    # VC-PPO Decoupled-GAE inter-kyoku lambda linear anneal (clamped <= gae_lambda so c_inter <= 1)
    lam_intra = float(rl_cfg.gae_lambda)
    lam_inter_s = min(lam_intra, float(getattr(rl_cfg, "gae_lam_inter_start", lam_intra)))
    lam_inter_e = min(lam_intra, float(getattr(rl_cfg, "gae_lam_inter_end", lam_intra)))
    anneal_li = int(getattr(rl_cfg, "gae_lam_inter_anneal_gens", 320))
    if abs(lam_inter_s - lam_inter_e) <= 1.0e-7 or anneal_li <= 0:
        gae_lam_inter = lam_inter_e
    else:
        frac_li = min(1.0, float(max(0, eff_gen - 1)) / float(max(1, anneal_li - 1)))
        gae_lam_inter = lam_inter_s + frac_li * (lam_inter_e - lam_inter_s)

    # Pion warmup handoff & delayed Soft-Hyperball phase flags
    eff_mode = resolve_opt_mode(rl_cfg)
    pion_start = int(getattr(rl_cfg, "pion_start_gen", 0))
    hb_start = int(getattr(rl_cfg, "hyperball_start_gen", 0))
    pion_active = (eff_mode == "pion") and (eff_gen > pion_start)
    if eff_mode == "pion" and pion_start > 0 and eff_gen > pion_start:
        pion_ramp = min(1.0, float(eff_gen - pion_start) / 20.0)
    else:
        pion_ramp = 1.0
    hb_active = bool(rl_cfg.enable_hyperball) and (eff_gen > hb_start)

    # alpha_q linear ramp
    if critic_only:
        alpha_q = 0.0
    else:
        f_a = (
            min(1.0, float(rl_gen - 1) / float(rl_cfg.alpha_q_warmup_gens))
            if rl_cfg.alpha_q_warmup_gens > 0
            else 1.0
        )
        alpha_q = rl_cfg.alpha_q_start + f_a * (rl_cfg.alpha_q_end - rl_cfg.alpha_q_start)

    eff_privq_ema = min(rl_cfg.privq_ema_beta, 0.90) if critic_only else rl_cfg.privq_ema_beta
    v73_lr_mult_cur = v73_new_layer_lr_mult_for_gen(eff_gen, rl_cfg)
    ema_b_start = float(getattr(rl_cfg, "ema_beta_start", -1.0))
    ema_b_end = float(rl_cfg.ema_beta)
    ema_b_ramp = int(getattr(rl_cfg, "ema_beta_ramp_gens", 640))
    if ema_b_start >= 0.0:
        if ema_b_ramp <= 1:
            actor_ema_beta = ema_b_end
        else:
            frac_eb = min(1.0, float(max(0, rl_gen - 1)) / float(ema_b_ramp - 1))
            actor_ema_beta = ema_b_start + frac_eb * (ema_b_end - ema_b_start)
    else:
        actor_ema_beta = ema_b_end
    return {
        "critic_only": critic_only,
        "rl_gen": rl_gen,
        "stage_gen": eff_gen,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "ent_scale": ent_scale,
        "kl_unif": kl_unif,
        "kl_unif_fwd_scale": kl_unif_fwd_scale,
        "kl_ema_beta": kl_ema_cur,
        "reading_target_weight": reading_w_cur,
        "gae_lam_inter": gae_lam_inter,
        "pion_active": pion_active,
        "pion_ramp": pion_ramp,
        "hb_active": hb_active,
        "alpha_q": alpha_q,
        "eff_privq_ema": eff_privq_ema,
        "actor_ema_beta": actor_ema_beta,
        "clip_lo": eff_clip_lo,
        "clip_hi": eff_clip_hi,
        "v73_new_layer_lr_mult": v73_lr_mult_cur,
        "kickstart_beta": float(kickstart_beta),
    }
