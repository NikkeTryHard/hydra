"""Soft-Hyperball / Smooth-GPA manifold updates, post-step projection, and optimizer step."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..config import WIRE_VERSION_V73, V72ModelConfig, V72RlConfig
from ..s3_symmetry import project_s3_equiv_grads, project_s3_equiv_params
from ..safetensors_io import RETRO_RESIDUAL_KEYS, V73_WIRE_KEYS, ParamsDict, muon_slice_map
from .adamw_cautious import _cautious_adamw_update, _run_adamw_phase
from .grad_utils import (
    _NAP_W_OUT_CAP_KEYS,
    _V73_REGION_B_KEYS,
    OptMetrics,
    OptState,
    _apply_nap_gamma_decay,
    _apply_nap_w_out_cap,
    _is_smooth_gpa_active,
    _is_tied_core_layer_key,
    _simbav2_row_l2_proj,
    apply_l2_init_decay,
    resolve_core_muon_lr_mult,
)
from .muon import _region_a_phase
from .schedule import resolve_opt_mode, v73_new_layer_lr_mult_for_gen


def recover_gpa_primal_x(
    params_y: ParamsDict,
    gpa_z: ParamsDict | None,
    mu_y: float,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
) -> ParamsDict:
    """Recover Smooth GPA primal iterate `x = (y - (1 - mu_y) * z) / mu_y` with manifold re-projection.

    Because `(1 - 1 / mu_y) < 0` extrapolates outside the convex hull of `(y, z)`, re-applies
    SimBaV2 unit-sphere row projection, `nap_w_out_cap`, and `project_s3_equiv_params` for safe
    checkpoint persistence and evaluation.
    """
    if gpa_z is None:
        return {k: jnp.array(v, copy=True) for k, v in params_y.items()}
    my = float(mu_y)
    if not (0.0 < my <= 1.0):
        raise ValueError(f"recover_gpa_primal_x requires mu_y in (0, 1], got {mu_y!r}")
    inv_my = jnp.float32(1.0 / my)
    z_coeff = jnp.float32(1.0 - 1.0 / my)
    x_out: ParamsDict = {}
    for k, y_v in params_y.items():
        if k.startswith("_") or (k not in gpa_z):
            x_out[k] = y_v
            continue
        yf = y_v.astype(jnp.float32)
        zf = gpa_z[k].astype(jnp.float32)
        x_out[k] = (inv_my * yf + z_coeff * zf).astype(y_v.dtype)

    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        if sb_key in x_out:
            x_out[sb_key] = _simbav2_row_l2_proj(
                x_out[sb_key].astype(jnp.float32), eps=cfg.rms_eps
            ).astype(x_out[sb_key].dtype)

    w_cap_base = float(getattr(rl_cfg, "nap_w_out_cap", 0.0))
    if (w_cap_base > 0.0) and (not cfg.is_priv_qcritic):
        for cap_key in _NAP_W_OUT_CAP_KEYS:
            if cap_key in x_out:
                x_out[cap_key] = _apply_nap_w_out_cap(x_out[cap_key], w_cap_base)

    if cfg.enable_s3_equiv:
        x_out = project_s3_equiv_params(x_out)
    return x_out


def _apply_smooth_gpa_update(
    params: ParamsDict,
    new_params: ParamsDict,
    gpa_z_in: ParamsDict,
    cfg: V72ModelConfig,
    gpa_mu_x: float,
    gpa_mu_y: float,
    has_nf: jax.Array,
) -> tuple[ParamsDict, ParamsDict]:
    mu_x_f = jnp.float32(gpa_mu_x)
    one_m_mux = jnp.float32(1.0 - gpa_mu_x)
    step_coeff = jnp.float32(1.0 - gpa_mu_x * gpa_mu_y)
    new_gpa_z = {}
    new_y: ParamsDict = {}
    for k in params:
        z_old_f = gpa_z_in[k].astype(jnp.float32)
        y_old_f = params[k].astype(jnp.float32)
        z_cand_f = new_params[k].astype(jnp.float32)
        delta_z = jnp.where(has_nf, jnp.float32(0.0), z_cand_f - z_old_f)
        z_next_f = jnp.where(has_nf, z_old_f, z_old_f + delta_z)
        y_next_f = jnp.where(
            has_nf,
            y_old_f,
            mu_x_f * y_old_f + one_m_mux * z_old_f + step_coeff * delta_z,
        )
        new_gpa_z[k] = z_next_f
        new_y[k] = y_next_f.astype(params[k].dtype)
    new_params = new_y
    # Re-project SimBaV2 unit-sphere rows on BOTH z_new and y_new after linear blending
    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        if sb_key in new_params:
            new_gpa_z[sb_key] = jnp.where(
                has_nf,
                gpa_z_in[sb_key],
                _simbav2_row_l2_proj(new_gpa_z[sb_key], eps=cfg.rms_eps),
            )
            new_params[sb_key] = jnp.where(
                has_nf,
                params[sb_key],
                _simbav2_row_l2_proj(
                    new_params[sb_key].astype(jnp.float32), eps=cfg.rms_eps
                ).astype(params[sb_key].dtype),
            )
    return new_params, new_gpa_z


def _apply_nap_and_s3_post(
    params: ParamsDict,
    new_params: ParamsDict,
    new_gpa_z: ParamsDict | None,
    gpa_z_in: ParamsDict | None,
    has_nf: jax.Array,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
) -> tuple[ParamsDict, ParamsDict | None]:
    # 5. SwiGLU-safe NaP (Normalize-and-Project): actor output-head L2 cap + soft RMSNorm gamma decay
    w_cap_base = float(getattr(rl_cfg, "nap_w_out_cap", 0.0))
    if (w_cap_base > 0.0) and (not cfg.is_priv_qcritic):
        for cap_key in _NAP_W_OUT_CAP_KEYS:
            if cap_key in new_params:
                new_params[cap_key] = jnp.where(
                    has_nf,
                    params[cap_key],
                    _apply_nap_w_out_cap(new_params[cap_key], w_cap_base),
                )
                if new_gpa_z is not None and gpa_z_in is not None and (cap_key in new_gpa_z):
                    new_gpa_z[cap_key] = jnp.where(
                        has_nf,
                        gpa_z_in[cap_key],
                        _apply_nap_w_out_cap(new_gpa_z[cap_key], w_cap_base),
                    )

    g_dec = float(getattr(rl_cfg, "nap_gamma_decay", 0.0))
    g_thr = float(getattr(rl_cfg, "nap_gamma_drift_thr", 0.03))
    if g_dec > 0.0:
        for k in list(new_params.keys()):
            leaf = k.rsplit(".", 1)[-1]
            if leaf == "gamma" or leaf.startswith("gamma_"):
                new_params[k] = jnp.where(
                    has_nf,
                    params[k],
                    _apply_nap_gamma_decay(new_params[k], g_dec, g_thr),
                )
                if new_gpa_z is not None and gpa_z_in is not None and (k in new_gpa_z):
                    new_gpa_z[k] = jnp.where(
                        has_nf,
                        gpa_z_in[k],
                        _apply_nap_gamma_decay(new_gpa_z[k], g_dec, g_thr),
                    )

    if cfg.enable_s3_equiv:
        proj_p = project_s3_equiv_params(new_params)
        new_params = {k: jnp.where(has_nf, params[k], proj_p[k]) for k in new_params}
        if new_gpa_z is not None and gpa_z_in is not None:
            proj_z = project_s3_equiv_params(new_gpa_z)
            new_gpa_z = {k: jnp.where(has_nf, gpa_z_in[k], proj_z[k]) for k in new_gpa_z}
    return new_params, new_gpa_z


def optimizer_step(
    params: ParamsDict,
    grads: ParamsDict,
    opt_state: OptState,
    cfg: V72ModelConfig,
    *,
    lr: jax.Array,
    region_b_wd: float,
    rl_cfg: V72RlConfig,
    muon_wd: float | None = None,
    gen: int | None = None,
    pion_active_override: bool | None = None,
    hb_active_override: bool | None = None,
    region_a_lr_mult: jax.Array | float | None = None,
    reset_muon_m: jax.Array | bool | None = None,
    v73_new_layer_lr_mult: jax.Array | float | None = None,
    l2_init_params: ParamsDict | None = None,
    l2_init_wd: float = 0.0,
    core_muon_lr_mult: float | None = None,
) -> tuple[ParamsDict, OptState, OptMetrics]:
    """Execute one complete Hydra3 v7.2.1/v7.3 optimizer step (Global Clip -> Pion/MuonV72/AdamW -> GPA -> SimBaV2 L2)."""
    use_gpa = _is_smooth_gpa_active(cfg, rl_cfg)
    if use_gpa and (rl_cfg.enable_hyperball or bool(hb_active_override)):
        raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
    gpa_mu_x = float(getattr(rl_cfg, "actor_gpa_mu_x", 0.0))
    gpa_mu_y = float(getattr(rl_cfg, "actor_gpa_mu_y", 0.0))
    if use_gpa and not (0.0 < gpa_mu_x < 1.0 and 0.0 < gpa_mu_y <= 1.0):
        raise ValueError(
            f"Smooth GPA requires mu_x in (0, 1) and mu_y in (0, 1], got mu_x={gpa_mu_x}, mu_y={gpa_mu_y}"
        )
    if (
        rl_cfg.enable_hyperball or bool(hb_active_override)
    ) and cfg.wire_version >= WIRE_VERSION_V73:
        raise ValueError(
            "enable_hyperball=True is incompatible with wire_version >= 7: Soft-Hyperball "
            "snapshots R = 1e-6 on zero-init scorer.w_hero_seat and freezes it permanently."
        )
    slices_map = muon_slice_map(cfg)

    # 1. Exact global L2 norm + nonfinite scan across Region A + B
    sum_sq_a = jnp.float32(0.0)
    sum_sq_b = jnp.float32(0.0)
    has_nf = jnp.bool_(False)
    for k, g in grads.items():
        gf = g.astype(jnp.float32)
        has_nf = has_nf | (~jnp.all(jnp.isfinite(gf)))
        sq = jnp.sum(gf * gf)
        if k in slices_map:
            sum_sq_a = sum_sq_a + sq
        else:
            sum_sq_b = sum_sq_b + sq
    sum_sq_total = sum_sq_a + sum_sq_b
    has_nf = has_nf | (~jnp.isfinite(sum_sq_total))
    gn_total = jnp.sqrt(jnp.maximum(sum_sq_total, 0.0))

    max_gn = float(rl_cfg.max_grad_norm)
    clip_scale = jnp.where(
        has_nf,
        jnp.float32(0.0),
        jnp.where(
            (max_gn > 0.0) & (gn_total > max_gn) & (gn_total > 1.0e-12),
            max_gn / jnp.maximum(gn_total, 1.0e-12),
            jnp.float32(1.0),
        ),
    )
    # CRITICAL P0 FIX: never form NaN * 0.0 = NaN! Gate nonfinite grads to exact 0.0 before scaling.
    clipped_grads = {
        k: jnp.where(has_nf, jnp.float32(0.0), g.astype(jnp.float32)) * clip_scale
        for k, g in grads.items()
    }
    if cfg.enable_s3_equiv:
        clipped_grads = project_s3_equiv_grads(clipped_grads)

    new_params: ParamsDict = {}
    new_muon_m: ParamsDict = {}
    new_adam_m: ParamsDict = {}
    new_adam_v: ParamsDict = {}
    new_hyperball_r: ParamsDict | None = opt_state.hyperball_r

    step_cand = opt_state.step + jnp.int32(1)
    step_new = jnp.where(has_nf, opt_state.step, step_cand)
    t_f = jnp.maximum(step_cand, jnp.int32(1)).astype(jnp.float32)
    bc1_inv = 1.0 / (1.0 - (rl_cfg.adam_beta1**t_f))
    bc2_inv = 1.0 / (1.0 - (rl_cfg.adam_beta2**t_f))

    eff_mode = resolve_opt_mode(rl_cfg)
    stage_start = int(getattr(rl_cfg, "stage_start_gen", 0))
    eff_gen = (
        (max(1, int(gen) - stage_start) if stage_start > 0 else int(gen))
        if gen is not None
        else None
    )
    pion_start = int(getattr(rl_cfg, "pion_start_gen", 0))
    hb_start = int(getattr(rl_cfg, "hyperball_start_gen", 0))

    if eff_mode == "adamw":
        use_adamw_phase = True
        in_pion_warmup = False
    elif pion_active_override is not None:
        use_adamw_phase = not bool(pion_active_override)
        in_pion_warmup = use_adamw_phase and (eff_mode == "pion")
    elif eff_mode == "pion" and pion_start > 0 and eff_gen is not None:
        use_adamw_phase = eff_gen <= pion_start
        in_pion_warmup = use_adamw_phase
    else:
        use_adamw_phase = False
        in_pion_warmup = False

    if use_adamw_phase:
        hb_active = False
    elif hb_active_override is not None:
        hb_active = bool(hb_active_override)
    elif bool(rl_cfg.enable_hyperball):
        hb_active = True if (hb_start <= 0 or eff_gen is None) else (eff_gen > hb_start)
    else:
        hb_active = False

    if reset_muon_m is not None:
        eff_reset_muon_m: jax.Array | None = jnp.asarray(reset_muon_m, dtype=jnp.bool_)
    elif (
        (not use_adamw_phase)
        and eff_mode == "pion"
        and pion_start > 0
        and eff_gen is not None
        and eff_gen == (pion_start + 1)
    ):
        eff_reset_muon_m = jnp.bool_(True)
    else:
        eff_reset_muon_m = None

    if region_a_lr_mult is not None:
        eff_ra_ramp: jax.Array = jnp.asarray(region_a_lr_mult, dtype=jnp.float32)
    elif (not use_adamw_phase) and eff_mode == "pion" and pion_start > 0 and eff_gen is not None:
        eff_ra_ramp = jnp.float32(min(1.0, float(eff_gen - pion_start) / 20.0))
    else:
        eff_ra_ramp = jnp.float32(1.0)

    dw_lr_mult = float(getattr(rl_cfg, "event_gru_dw_lr_mult", 1.0))
    eff_v73_mult: float | jax.Array
    if v73_new_layer_lr_mult is not None:
        eff_v73_mult = v73_new_layer_lr_mult
    elif (
        cfg.wire_version >= WIRE_VERSION_V73
        or bool(getattr(cfg, "retro_event_residual", False))
        or any(k in params for k in V73_WIRE_KEYS)
        or any(k in params for k in RETRO_RESIDUAL_KEYS)
    ):
        eff_v73_mult = v73_new_layer_lr_mult_for_gen(eff_gen, rl_cfg)
    else:
        eff_v73_mult = 1.0
    v73_mult_active = isinstance(eff_v73_mult, jax.Array) or (
        abs(float(eff_v73_mult) - 1.0) > 1.0e-7
    )

    raw_core_mult = (
        float(core_muon_lr_mult)
        if core_muon_lr_mult is not None
        else float(getattr(rl_cfg, "core_muon_lr_mult", 0.0))
    )
    eff_core_mult = resolve_core_muon_lr_mult(cfg, raw_core_mult)
    core_mult_active = abs(eff_core_mult - 1.0) > 1.0e-7

    rb_lr_mults: dict[str, float | jax.Array] = {}
    if abs(dw_lr_mult - 1.0) > 1.0e-7:
        rb_lr_mults["event_gru.dw1_w"] = dw_lr_mult
        rb_lr_mults["event_gru.dw2_w"] = dw_lr_mult
    draw_cv37_lr_mult = float(getattr(rl_cfg, "draw_cv37_lr_mult", 1.0))
    if abs(draw_cv37_lr_mult - 1.0) > 1.0e-7:
        for k_dcv in params:
            if k_dcv.startswith("draw_cv37."):
                rb_lr_mults[k_dcv] = draw_cv37_lr_mult
    if core_mult_active:
        for pl in range(cfg.rec_core_start, cfg.rec_core_start + cfg.rec_core_len):
            k_bg = f"layers.{pl}.b_graph"
            if k_bg in params:
                rb_lr_mults[k_bg] = eff_core_mult
    if v73_mult_active:
        for k_v73 in _V73_REGION_B_KEYS:
            if k_v73 in params:
                rb_lr_mults[k_v73] = eff_v73_mult
    all_adam_lr_mults: dict[str, float | jax.Array] | None = dict(rb_lr_mults)
    if core_mult_active:
        for k_ra in slices_map:
            if _is_tied_core_layer_key(k_ra, cfg) and (k_ra in params):
                all_adam_lr_mults[k_ra] = eff_core_mult
    if v73_mult_active and ("scorer.w_hero_seat" in params):
        all_adam_lr_mults["scorer.w_hero_seat"] = eff_v73_mult
    if not all_adam_lr_mults:
        all_adam_lr_mults = None
    dw_lr_mults: dict[str, float | jax.Array] | None = rb_lr_mults if rb_lr_mults else None

    # During pion_start_gen AdamW warmup, enforce Clean decoupled AdamW (cautious=False).
    use_cautious_mask = (
        False if in_pion_warmup else bool(getattr(rl_cfg, "cautious_adam_mask", False))
    )
    use_cautious_wd = False if in_pion_warmup else bool(getattr(rl_cfg, "cautious_wd", False))
    l2_wd_f = float(l2_init_wd)
    use_l2_init = (l2_init_params is not None) and (l2_wd_f > 0.0)
    l2_wd_j = jnp.float32(l2_wd_f) if use_l2_init else None

    # Smooth GPA (arXiv:2512.17131 Eq. 12): inner step + WD + L2-Init + s1_guard act strictly on z.
    gpa_z_in: ParamsDict | None = None
    if use_gpa:
        if opt_state.gpa_z is not None:
            gpa_z_in = {
                k: (
                    opt_state.gpa_z[k].astype(jnp.float32)
                    if k in opt_state.gpa_z
                    else params[k].astype(jnp.float32)
                )
                for k in params
            }
        else:
            gpa_z_in = {k: params[k].astype(jnp.float32) for k in params}
    base_params: ParamsDict = gpa_z_in if (use_gpa and gpa_z_in is not None) else params

    if use_adamw_phase:
        _run_adamw_phase(
            new_params,
            new_adam_m,
            new_adam_v,
            new_muon_m,
            base_params,
            clipped_grads,
            opt_state,
            cfg,
            rl_cfg,
            lr=lr,
            region_b_wd=region_b_wd,
            use_gpa=use_gpa,
            has_nf=has_nf,
            use_cautious_mask=use_cautious_mask,
            use_cautious_wd=use_cautious_wd,
            all_adam_lr_mults=all_adam_lr_mults,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            use_l2_init=use_l2_init,
            l2_init_params=l2_init_params,
            l2_wd_j=l2_wd_j,
        )
    else:
        hb_r_out = _region_a_phase(
            new_params,
            new_muon_m,
            base_params,
            clipped_grads,
            opt_state,
            cfg,
            rl_cfg,
            slices_map,
            lr=lr,
            eff_mode=eff_mode,
            hb_active=hb_active,
            eff_reset_muon_m=eff_reset_muon_m,
            eff_ra_ramp=eff_ra_ramp,
            muon_wd=muon_wd,
            use_cautious_wd=use_cautious_wd,
            has_nf=has_nf,
            use_gpa=use_gpa,
            v73_mult_active=v73_mult_active,
            eff_v73_mult=eff_v73_mult,
            core_mult_active=core_mult_active,
            eff_core_mult=eff_core_mult,
            use_l2_init=use_l2_init,
            l2_init_params=l2_init_params,
            l2_wd_j=l2_wd_j,
        )
        if hb_r_out is not None:
            new_hyperball_r = hb_r_out

        # 4. Region B — Hybrid native (>=4096) + 2D-packed (<4096) Clean AdamW (NaN-safe, zero norm/bias WD)
        region_b_keys = [k for k in base_params if k not in slices_map]
        rb_p, rb_m, rb_v = _cautious_adamw_update(
            base_params,
            clipped_grads,
            opt_state.adam_m,
            opt_state.adam_v,
            region_b_keys,
            lr=lr,
            wd=region_b_wd,
            beta1=rl_cfg.adam_beta1,
            beta2=rl_cfg.adam_beta2,
            eps=rl_cfg.adam_eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            skip_nf=has_nf,
            cautious_mask=use_cautious_mask,
            cautious_wd=use_cautious_wd,
            key_lr_mults=dw_lr_mults,
        )
        new_params.update(rb_p)
        if use_l2_init and (l2_init_params is not None) and (l2_wd_j is not None):
            apply_l2_init_decay(
                new_params,
                base_params,
                clipped_grads,
                l2_init_params,
                region_b_keys,
                lr=lr,
                key_lr_mults=dw_lr_mults,
                l2_wd_j=l2_wd_j,
                has_nf=has_nf,
                skip_draw_cv37=True,
            )

        new_adam_m.update(rb_m)
        new_adam_v.update(rb_v)
        # Preserve any Region-A adam_m/adam_v buffers (from pion_start_gen warmup) for PyTree invariance.
        for k in opt_state.adam_m:
            if k not in new_adam_m:
                new_adam_m[k] = opt_state.adam_m[k]
                new_adam_v[k] = opt_state.adam_v[k]

    # 4b. Smooth GPA Eq. 12 1-extra-buffer displacement update (strictly freezes both y, z on has_nf)
    new_gpa_z: ParamsDict | None = None
    if use_gpa and gpa_z_in is not None:
        new_params, new_gpa_z = _apply_smooth_gpa_update(
            params,
            new_params,
            gpa_z_in,
            cfg,
            gpa_mu_x,
            gpa_mu_y,
            has_nf,
        )

    # 5. SwiGLU-safe NaP (Normalize-and-Project): actor output-head L2 cap + soft RMSNorm gamma decay
    new_params, new_gpa_z = _apply_nap_and_s3_post(
        params,
        new_params,
        new_gpa_z,
        gpa_z_in,
        has_nf,
        cfg,
        rl_cfg,
    )

    new_opt = OptState(
        step=step_new,
        muon_m=new_muon_m,
        adam_m=new_adam_m,
        adam_v=new_adam_v,
        hyperball_r=new_hyperball_r,
        gpa_z=new_gpa_z,
    )
    metrics = OptMetrics(
        grad_norm_total=gn_total,
        grad_norm_region_a=jnp.sqrt(jnp.maximum(sum_sq_a, 0.0)),
        grad_norm_region_b=jnp.sqrt(jnp.maximum(sum_sq_b, 0.0)),
        nonfinite=has_nf,
    )
    return new_params, new_opt, metrics
