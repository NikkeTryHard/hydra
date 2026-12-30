from __future__ import annotations

import math

from ..single_interv import SingleIntervConfig
from .constants import EDM2_MAX_SIGMA_REL, parse_multi_utility_mix
from .wire_layout import WIRE_VERSION_V8, WIRE_VERSION_V72, WIRE_VERSION_V73


class _RlValidationMixin:
    def __post_init__(self) -> None:
        if int(self.wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
            raise ValueError(
                f"Unsupported wire_version={self.wire_version!r}; "
                "expected 6 (v7.2), 7 (v7.3), or 8 (v6_ext16)"
            )
        if self.packed_tok_pub and int(self.wire_version) not in (
            WIRE_VERSION_V72,
            WIRE_VERSION_V8,
        ):
            raise ValueError(
                f"packed_tok_pub=True requires wire_version in (6, 8), got {self.wire_version!r}"
            )
        if self.packed_tok_pub and (
            float(self.frozen_league_frac) > 0.0
            or (
                self.league_table_mix is not None
                and sum(max(float(x), 0.0) for x in self.league_table_mix[1:4]) > 0.0
            )
        ):
            raise ValueError(
                "packed_tok_pub=True does not support frozen league "
                "(set frozen_league_frac=0.0 and league_table_mix=None)"
            )
        if self.enable_hyperball and int(self.wire_version) >= WIRE_VERSION_V73:
            raise ValueError(
                "enable_hyperball=True is incompatible with wire_version >= 7: Soft-Hyperball "
                "snapshots R = 1e-6 on zero-init scorer.w_hero_seat and freezes it permanently."
            )
        if float(self.v73_new_layer_lr_mult) <= 0.0:
            raise ValueError(
                f"v73_new_layer_lr_mult must be > 0.0, got {self.v73_new_layer_lr_mult!r}"
            )
        if int(self.v73_new_layer_warmup_gens) < 0:
            raise ValueError(
                f"v73_new_layer_warmup_gens must be >= 0, got {self.v73_new_layer_warmup_gens!r}"
            )
        for _fname in (
            "dual_clip",
            "max_cohort_kl_rollback",
            "clip_power",
            "clip_min",
            "kl_ema_power",
            "kl_ema_g0",
            "kl_unif_fwd_scale_end",
            "critic_l2_init_wd",
            "actor_l2_init_wd",
            "q_huber_delta",
            "core_muon_lr_mult",
            "loop_kd_weight",
            "kickstart_beta_start",
        ):
            _fval = float(getattr(self, _fname))
            if (not math.isfinite(_fval)) or _fval < 0.0:
                raise ValueError(
                    f"{_fname} must be finite and >= 0.0, got {getattr(self, _fname)!r}"
                )
        if int(self.ref_reset_every) < 0:
            raise ValueError(f"ref_reset_every must be >= 0, got {self.ref_reset_every!r}")
        if int(self.ref_reset_early_every) < 0:
            raise ValueError(
                f"ref_reset_early_every must be >= 0, got {self.ref_reset_early_every!r}"
            )
        if int(self.ref_reset_early_until_gen) < 0:
            raise ValueError(
                f"ref_reset_early_until_gen must be >= 0, got {self.ref_reset_early_until_gen!r}"
            )
        if self.kl_ref_frozen_bc:
            if self.kl_ema_forward:
                raise ValueError(
                    "kl_ref_frozen_bc=True requires kl_ema_forward=False (Reverse-KL only; "
                    "Forward-KL to BC was empirically falsified at -9.67 PL120 in F5)"
                )
            if int(self.ref_reset_every) > 0 or int(self.ref_reset_early_every) > 0:
                raise ValueError(
                    "kl_ref_frozen_bc=True is mutually exclusive with ref_reset_every > 0 "
                    f"(got ref_reset_every={self.ref_reset_every}, "
                    f"ref_reset_early_every={self.ref_reset_early_every})"
                )
        ks_temp = float(self.kickstart_temp)
        if (not math.isfinite(ks_temp)) or ks_temp <= 0.0:
            raise ValueError(
                f"kickstart_temp must be finite and > 0.0, got {self.kickstart_temp!r}"
            )
        if int(self.kickstart_decay_gens) < 0:
            raise ValueError(
                f"kickstart_decay_gens must be >= 0, got {self.kickstart_decay_gens!r}"
            )
        ks_sched = str(self.kickstart_schedule).strip().lower()
        if ks_sched not in ("linear", "cosine"):
            raise ValueError(
                f"Unsupported kickstart_schedule={self.kickstart_schedule!r}; expected linear|cosine"
            )
        object.__setattr__(self, "kickstart_schedule", ks_sched)
        if (
            float(self.kickstart_beta_start) > 0.0
            and int(self.kickstart_decay_gens) > 0
            and not str(self.kickstart_teacher_ckpt).strip()
        ):
            raise ValueError(
                "kickstart_teacher_ckpt must be non-empty when kickstart_beta_start > 0.0 "
                "and kickstart_decay_gens > 0"
            )
        kl_cov_f = float(self.kl_cov_frac)
        if (not math.isfinite(kl_cov_f)) or kl_cov_f < 0.0 or kl_cov_f > 1.0:
            raise ValueError(
                f"kl_cov_frac must be finite and in [0.0, 1.0], got {self.kl_cov_frac!r}"
            )
        kl_cov_c = float(self.kl_cov_coef)
        if (not math.isfinite(kl_cov_c)) or kl_cov_c < 0.0:
            raise ValueError(f"kl_cov_coef must be finite and >= 0.0, got {self.kl_cov_coef!r}")
        kl_cov_m = str(self.kl_cov_mode).strip().lower()
        if kl_cov_m not in ("clip_cov", "ema", "old"):
            raise ValueError(
                f"Unsupported kl_cov_mode={self.kl_cov_mode!r}; expected clip_cov|ema|old"
            )
        object.__setattr__(self, "kl_cov_mode", kl_cov_m)
        if kl_cov_m == "clip_cov" and kl_cov_c > 1.0:
            raise ValueError(
                f"kl_cov_coef must be in [0.0, 1.0] when kl_cov_mode='clip_cov', "
                f"got {self.kl_cov_coef!r}"
            )
        if (
            kl_cov_m == "old"
            and kl_cov_f > 0.0
            and kl_cov_c > 0.0
            and int(self.ppo_epochs) == 1
            and int(self.num_minibatches) == 1
        ):
            raise ValueError(
                "kl_cov_mode='old' with kl_cov_frac > 0 and kl_cov_coef > 0 is a no-op when "
                "ppo_epochs == 1 and num_minibatches == 1 (grad D_KL(pi_old || pi_new) == 0 at "
                "theta == theta_old); use kl_cov_mode='clip_cov' or 'ema', or set "
                "ppo_epochs > 1 / num_minibatches > 1"
            )
        er_beta = float(self.entropic_risk_beta)
        if (not math.isfinite(er_beta)) or abs(er_beta) > 5.0:
            raise ValueError(
                f"entropic_risk_beta must be finite and in [-5.0, 5.0], "
                f"got {self.entropic_risk_beta!r}"
            )
        if str(self.multi_utility_mix).strip():
            if abs(er_beta) > 0.0:
                raise ValueError(
                    "entropic_risk_beta != 0.0 is mutually exclusive with non-empty "
                    f"multi_utility_mix (got entropic_risk_beta={self.entropic_risk_beta!r}, "
                    f"multi_utility_mix={self.multi_utility_mix!r})"
                )
            parse_multi_utility_mix(self.multi_utility_mix)
        opd_m = str(self.opd_mode).strip().lower()
        if opd_m not in ("off", "1ply", "hybrid_4ply"):
            raise ValueError(
                f"Unsupported opd_mode={self.opd_mode!r}; expected off|1ply|hybrid_4ply"
            )
        object.__setattr__(self, "opd_mode", opd_m)
        mode = str(self.opt_mode).strip().lower()
        if mode == "clean_adamw":
            object.__setattr__(self, "opt_mode", "adamw")
            object.__setattr__(self, "use_muon", False)
        elif mode == "cautious_adamw":
            object.__setattr__(self, "opt_mode", "adamw")
            object.__setattr__(self, "use_muon", False)
            object.__setattr__(self, "cautious_adam_mask", True)
            if self.cautious_wd is None:
                object.__setattr__(self, "cautious_wd", True)
        elif mode == "adamw":
            object.__setattr__(self, "opt_mode", "adamw")
            object.__setattr__(self, "use_muon", False)
        elif mode in ("muon", "pion"):
            object.__setattr__(self, "opt_mode", mode)
            object.__setattr__(self, "use_muon", True)
        elif mode == "auto":
            object.__setattr__(self, "opt_mode", "auto")
        if self.cautious_wd is None:
            object.__setattr__(self, "cautious_wd", False)
        sigmas = tuple(float(s) for s in self.edm2_sigmas)
        for s in sigmas:
            if (not math.isfinite(s)) or not (0.0 < s < EDM2_MAX_SIGMA_REL):
                raise ValueError(
                    f"edm2_sigmas entries must be finite and in (0, sqrt(1/12)≈{EDM2_MAX_SIGMA_REL:.6f}), "
                    f"got {self.edm2_sigmas!r}"
                )
        if self.enable_edm2_ema and len(sigmas) != 2:
            raise ValueError(
                f"enable_edm2_ema requires exactly 2 live EDM2 slots in trainer.py, got {len(sigmas)} "
                f"({sigmas!r}); synthesize additional target sigmas post-hoc with scripts/make_edm2_v72.py"
            )
        object.__setattr__(self, "edm2_sigmas", sigmas)

        si_eps = float(self.single_interv_eps)
        if (not math.isfinite(si_eps)) or si_eps < 0.0 or si_eps >= 0.99:
            raise ValueError(
                f"single_interv_eps must be finite and in [0.0, 0.99), got {self.single_interv_eps!r}"
            )
        if si_eps > 0.0 and float(self.q_beh_commit_floor) > 0.0:
            raise ValueError(
                "single_interv_eps > 0.0 and q_beh_commit_floor > 0.0 are mutually exclusive "
                "(Single-Intervention Pure-V PPO replaces legacy commit-floor V-trace)"
            )
        rb_kappa = float(self.rb_gate_kappa)
        if (not math.isfinite(rb_kappa)) or rb_kappa < 0.0:
            raise ValueError(f"rb_gate_kappa must be finite and >= 0.0, got {self.rb_gate_kappa!r}")
        if rb_kappa > 0.0 and si_eps <= 0.0:
            raise ValueError(
                f"rb_gate_kappa={rb_kappa} requires single_interv_eps > 0.0 (got {si_eps})"
            )
        if rb_kappa > 0.0 and bool(self.kl_ema_forward):
            raise ValueError(
                "rb_gate_kappa > 0.0 requires Reverse-KL (kl_ema_forward=False): "
                "Theorem 87 K_gate is exact ONLY for Reverse-KL"
            )
        if rb_kappa > 0.0:
            aq_s = float(self.alpha_q_start)
            aq_e = float(self.alpha_q_end)
            if (
                bool(self.use_q_boost)
                or (not math.isfinite(aq_s))
                or aq_s > 0.0
                or (not math.isfinite(aq_e))
                or aq_e > 0.0
                or bool(self.adaptive_dr_cstar)
                or bool(self.kuba_baseline)
            ):
                raise ValueError(
                    "rb_gate_kappa > 0.0 requires Pure-V PPO "
                    "(use_q_boost=False, alpha_q_start=0.0, alpha_q_end=0.0, "
                    "adaptive_dr_cstar=False, kuba_baseline=False, dr_control_variate=False) "
                    "per Theorem 87: "
                    f"got use_q_boost={self.use_q_boost!r}, alpha_q_start={self.alpha_q_start!r}, "
                    f"alpha_q_end={self.alpha_q_end!r}, "
                    f"adaptive_dr_cstar={self.adaptive_dr_cstar!r}, "
                    f"kuba_baseline={self.kuba_baseline!r}"
                )
            if bool(self.dr_control_variate):
                # Theorem 87 requires Pure-V PPO (alpha_q == 0, no DR Q-critic term).
                # `dr_control_variate` defaults to True on V72RlConfig and is not exposed
                # as a CLI flag in train_tpu_v72.py; normalize it to False once Pure-V is verified.
                object.__setattr__(self, "dr_control_variate", False)
        if si_eps > 0.0:
            _ = self.to_single_interv_config()

        gae_lc = float(self.gae_lambda_critic)
        if (not math.isfinite(gae_lc)) or gae_lc < 0.0 or gae_lc > 1.0:
            raise ValueError(
                f"gae_lambda_critic must be finite and in [0.0, 1.0], got {self.gae_lambda_critic!r}"
            )
        cispo_w = float(self.cispo_weight)
        if (not math.isfinite(cispo_w)) or cispo_w < 0.0 or cispo_w > 1.0:
            raise ValueError(
                f"cispo_weight must be finite and in [0.0, 1.0], got {self.cispo_weight!r}"
            )
        cispo_elo = float(self.cispo_eps_lo)
        if not math.isfinite(cispo_elo):
            raise ValueError(f"cispo_eps_lo must be finite, got {self.cispo_eps_lo!r}")
        if cispo_elo >= 0.0 and not (0.0 < cispo_elo < 1.0):
            raise ValueError(
                f"cispo_eps_lo must be < 0.0 (inherit clip_lo) or in (0.0, 1.0), "
                f"got {self.cispo_eps_lo!r}"
            )
        cispo_ehi = float(self.cispo_eps_hi)
        if not math.isfinite(cispo_ehi):
            raise ValueError(f"cispo_eps_hi must be finite, got {self.cispo_eps_hi!r}")
        if cispo_w > 0.0 and bool(self.use_hbspo):
            raise ValueError("cispo_weight > 0.0 is mutually exclusive with use_hbspo=True")
        if int(self.nap_every) < 0:
            raise ValueError(f"nap_every must be >= 0, got {self.nap_every!r}")
        nap_tgt = str(self.nap_target).strip().lower()
        if nap_tgt not in ("actor", "critic", "both"):
            raise ValueError(
                f"Unsupported nap_target={self.nap_target!r}; expected actor|critic|both"
            )
        object.__setattr__(self, "nap_target", nap_tgt)
        nap_beta = float(self.nap_shrink_beta)
        if (not math.isfinite(nap_beta)) or nap_beta < 0.0 or nap_beta >= 1.0:
            raise ValueError(
                f"nap_shrink_beta must be finite and in [0.0, 1.0), got {self.nap_shrink_beta!r}"
            )
        if int(self.nap_start_gen) < 0:
            raise ValueError(f"nap_start_gen must be >= 0, got {self.nap_start_gen!r}")
        if int(self.singular_clip_every) < 0:
            raise ValueError(f"singular_clip_every must be >= 0, got {self.singular_clip_every!r}")
        sc_cmax = float(self.singular_clip_cmax)
        if (not math.isfinite(sc_cmax)) or sc_cmax < 1.0:
            raise ValueError(
                f"singular_clip_cmax must be finite and >= 1.0, got {self.singular_clip_cmax!r}"
            )
        if int(self.nap_every) > 0:
            if bool(self.enable_hyperball):
                raise ValueError(
                    "nap_every > 0 is mutually exclusive with enable_hyperball=True "
                    "(conflicting sphere constraints)"
                )
            if float(self.actor_gpa_mu_x) > 0.0 and float(self.actor_gpa_mu_y) > 0.0:
                raise ValueError(
                    "nap_every > 0 is mutually exclusive with Smooth GPA "
                    "(actor_gpa_mu_x > 0 and actor_gpa_mu_y > 0) in Stage-1"
                )
        if int(self.singular_clip_every) > 0:
            if bool(self.enable_hyperball):
                raise ValueError(
                    "singular_clip_every > 0 is mutually exclusive with enable_hyperball=True"
                )
            if float(self.actor_gpa_mu_x) > 0.0 and float(self.actor_gpa_mu_y) > 0.0:
                raise ValueError(
                    "singular_clip_every > 0 is mutually exclusive with Smooth GPA "
                    "(actor_gpa_mu_x > 0 and actor_gpa_mu_y > 0) in Stage-1"
                )

    def to_single_interv_config(self) -> SingleIntervConfig | None:
        """Build validated `SingleIntervConfig` when `single_interv_eps > 0.0`, else `None`."""
        si_eps = float(self.single_interv_eps)
        if si_eps <= 0.0:
            return None
        if self.single_interv_eps_cats is not None:
            ec = tuple(float(e) for e in self.single_interv_eps_cats)
            if len(ec) != 4:
                raise ValueError(
                    f"single_interv_eps_cats must have length 4, got {self.single_interv_eps_cats!r}"
                )
            eps_cats: tuple[float, float, float, float] = (ec[0], ec[1], ec[2], ec[3])
        else:
            scale = si_eps / 0.25
            eps_cats = (0.080 * scale, 0.080 * scale, 0.065 * scale, 0.025 * scale)
        hz = tuple(float(h) for h in self.single_interv_hazards)
        if len(hz) != 4:
            raise ValueError(
                f"single_interv_hazards must have length 4, got {self.single_interv_hazards!r}"
            )
        hazards: tuple[float, float, float, float] = (hz[0], hz[1], hz[2], hz[3])
        return SingleIntervConfig(
            eps_cats=eps_cats,
            hazards=hazards,
            min_gate_mass=float(self.single_interv_min_gate_mass),
            min_arm_prob=float(self.single_interv_min_arm_prob),
            require_dama_yaku=bool(self.single_interv_require_dama_yaku),
            push_require_south_or_oorasu=bool(self.single_interv_push_late_only),
            rb_kappa=float(self.rb_gate_kappa),
            rb_c_scale=float(self.rb_gate_c_scale),
            rb_delta_z_max=float(self.rb_gate_delta_z_max),
        )
