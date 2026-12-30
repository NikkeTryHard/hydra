"""Setup, flags, and forward pass for ``actor_minibatch_loss``."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..model import _fn_accepts_kwarg
from .actor_mb_common import ActorMbState
from .kl_cov import _extract_packed_col112_f32, _TapBackboneVertProxy


def actor_mb_setup(state: ActorMbState) -> ActorMbState:
    actor_params = state.actor_params
    adv_spread_thr = state.adv_spread_thr
    adv_td = state.adv_td
    alpha_q = state.alpha_q
    b1_target_u8 = state.b1_target_u8
    cand_feat_bf16 = state.cand_feat_bf16
    cand_game_id = state.cand_game_id
    cand_offsets = state.cand_offsets
    cfg = state.cfg
    clip_hi_override = state.clip_hi_override
    clip_lo_override = state.clip_lo_override
    cstar_cat = state.cstar_cat
    desc_bk = state.desc_bk
    desc_i8 = state.desc_i8
    ema_logp = state.ema_logp
    event_lens = state.event_lens
    forward_model = state.forward_model
    events_u32 = state.events_u32
    hero_mask = state.hero_mask
    is_on_policy_ep0 = state.is_on_policy_ep0
    kernel_ops = state.kernel_ops
    kl_ema_beta = state.kl_ema_beta
    ks_beta = state.ks_beta
    ks_teacher_logp = state.ks_teacher_logp
    legal_counts = state.legal_counts
    loop_kd_weight = state.loop_kd_weight
    opd_sigma_star = state.opd_sigma_star
    priv_q_rank4_probs = state.priv_q_rank4_probs
    q_beh_bk = state.q_beh_bk
    rl_cfg = state.rl_cfg
    skip_actor_value_head = state.skip_actor_value_head
    tokens_bf16 = state.tokens_bf16
    tokens_ext_bf16 = state.tokens_ext_bf16
    tokens_packed = state.tokens_packed
    if rl_cfg.adv_spread_filter_q > 0.0:
        raise ValueError(
            "adv_spread_filter_q > 0 violates Strategy Fusion (Theorem G6/CF1): "
            "filtering policy gradients on hidden-world privileged Q-spread biases "
            "the public-state actor objective and is disabled."
        )
    if tokens_packed is not None:
        B = tokens_packed[0].shape[0]
    else:
        assert tokens_bf16 is not None, "Either tokens_bf16 or tokens_packed must be provided"
        B = tokens_bf16.shape[0]
    hero_b = hero_mask.astype(jnp.bool_)
    hero_f = hero_b.astype(jnp.float32)
    skip_bh = (float(rl_cfg.b1_weight) <= 0.0) and (float(rl_cfg.b2_weight) <= 0.0)
    b1_tgt: jax.Array | None = None
    b1_row: jax.Array | None = None
    b1_col: jax.Array | None = None
    if not skip_bh:
        b1_tgt = jnp.where(hero_b[:, None, None], b1_target_u8.astype(jnp.float32), 0.0)
        b1_row = jnp.sum(b1_tgt, axis=-1)  # [B, 4]
        b1_col = jnp.sum(b1_tgt, axis=-2)  # [B, 37]

    act_rk4_w = (
        float(rl_cfg.actor_rank4_weight)
        if float(getattr(rl_cfg, "actor_rank4_weight", -1.0)) >= 0.0
        else float(rl_cfg.rank4_weight)
    )
    act_hlg_w = (
        float(rl_cfg.actor_hlgauss_weight)
        if float(getattr(rl_cfg, "actor_hlgauss_weight", -1.0)) >= 0.0
        else float(rl_cfg.hlgauss_weight)
    )
    skip_vh = bool(skip_actor_value_head or (act_rk4_w <= 0.0 and act_hlg_w <= 0.0))
    use_dense_bk = (desc_bk is not None) or (cand_offsets is not None)
    if (ks_teacher_logp is not None) and (ks_beta is not None) and (not use_dense_bk):
        raise ValueError("Online Kickstarting requires dense [B, 32] action_logits (desc_bk)")
    qpub_w_cfg = float(getattr(rl_cfg, "actor_qpub_rank4_weight", 0.0))
    want_qpub = bool((qpub_w_cfg > 0.0) and (priv_q_rank4_probs is not None))
    qpub_fwd_kw: dict[str, Any] = {}
    if _fn_accepts_kwarg(forward_model, "skip_q_pub_head"):
        qpub_fwd_kw["skip_q_pub_head"] = not want_qpub
    elif _fn_accepts_kwarg(forward_model, "emit_q_pub_rank4"):
        qpub_fwd_kw["emit_q_pub_rank4"] = want_qpub
    eff_loop_kd_w = (
        float(loop_kd_weight)
        if loop_kd_weight is not None
        else float(getattr(rl_cfg, "loop_kd_weight", 0.0))
    )
    _lb_fn = getattr(cfg, "loop_boundary_stage", None)
    tap_stage_rltt: int | None = _lb_fn(0) if (eff_loop_kd_w > 0.0 and callable(_lb_fn)) else None
    use_rltt = bool(eff_loop_kd_w > 0.0 and tap_stage_rltt is not None)
    eff_kernel_ops = kernel_ops
    tap_sink: list[jax.Array] = []
    if use_rltt:
        assert tap_stage_rltt is not None
        if _fn_accepts_kwarg(forward_model, "tap_stage"):
            qpub_fwd_kw["tap_stage"] = tap_stage_rltt
        elif kernel_ops is not None:
            bb_v = kernel_ops.get("backbone_vert_train") or kernel_ops.get("backbone_vert_fn")
            if (
                bb_v is not None
                and hasattr(bb_v, "prestacked_sb")
                and _fn_accepts_kwarg(bb_v.prestacked_sb, "tap_stage")
            ):
                eff_kernel_ops = dict(kernel_ops)
                proxy_bb = _TapBackboneVertProxy(bb_v, tap_stage_rltt, tap_sink)
                if "backbone_vert_train" in eff_kernel_ops:
                    eff_kernel_ops["backbone_vert_train"] = proxy_bb
                if "backbone_vert_fn" in eff_kernel_ops:
                    eff_kernel_ops["backbone_vert_fn"] = proxy_bb
    cand_tgt_w_setup = float(getattr(rl_cfg, "cand_target_weight", 0.0))
    if (
        cand_tgt_w_setup > 0.0
        and ("cand_target.w" in actor_params)
        and use_dense_bk
        and (
            (state.chosen_local is not None)
            or (state.chosen_flat is not None and cand_offsets is not None)
        )
        and _fn_accepts_kwarg(forward_model, "emit_chosen_idx")
    ):
        if state.chosen_local is not None:
            ch_loc_ct = state.chosen_local.astype(jnp.int32)
        else:
            assert state.chosen_flat is not None and cand_offsets is not None
            ch_loc_ct = state.chosen_flat.astype(jnp.int32) - cand_offsets.astype(jnp.int32)
        ct_row_ok = hero_b & (state.hlgauss_mask.astype(jnp.float32) > 0.0)
        qpub_fwd_kw["emit_chosen_idx"] = jnp.where(
            ct_row_ok,
            jnp.clip(ch_loc_ct, 0, 31),
            jnp.int32(-1),
        )
    out = forward_model(
        actor_params,
        cfg,
        tokens_bf16,
        tokens_packed=tokens_packed,
        tokens_ext_bf16=tokens_ext_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_i8=desc_i8,
        cand_game_id=cand_game_id,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat_bf16,
        cand_offsets=cand_offsets,
        legal_counts=legal_counts,
        return_dense_bk=use_dense_bk,
        cd1_row_sums=None,
        cd1_col_sums=None,
        skip_value_head=skip_vh,
        skip_belief_heads=skip_bh,
        kernel_ops=eff_kernel_ops,
        **qpub_fwd_kw,
    )
    assert out.action_logits is not None

    active_b = (legal_counts.astype(jnp.int32) >= 2) & hero_b
    c_lo = rl_cfg.clip_lo if clip_lo_override is None else clip_lo_override
    c_hi = rl_cfg.clip_hi if clip_hi_override is None else clip_hi_override
    r_lo = 1.0 - c_lo
    r_hi = 1.0 + c_hi
    use_hbspo = bool(getattr(rl_cfg, "use_hbspo", False))
    hbspo_eps_mult = float(getattr(rl_cfg, "hbspo_eps_mult", 1.4))
    hbspo_r_max = float(getattr(rl_cfg, "hbspo_r_max", 2.0))
    hbspo_eps_lo = jnp.asarray(c_lo, dtype=jnp.float32) * jnp.float32(hbspo_eps_mult)
    hbspo_eps_hi = jnp.asarray(c_hi, dtype=jnp.float32) * jnp.float32(hbspo_eps_mult)
    cispo_w = float(getattr(rl_cfg, "cispo_weight", 0.0))
    cispo_eps_lo_cfg = float(getattr(rl_cfg, "cispo_eps_lo", -1.0))
    cispo_eps_hi_cfg = float(getattr(rl_cfg, "cispo_eps_hi", -1.0))
    if cispo_w > 0.0 and use_hbspo:
        raise ValueError("cispo_weight > 0.0 is mutually exclusive with use_hbspo=True")
    cispo_r_lo = (
        (jnp.float32(1.0 - cispo_eps_lo_cfg) if cispo_eps_lo_cfg >= 0.0 else r_lo)
        if cispo_w > 0.0
        else r_lo
    )
    cispo_r_hi = (
        (jnp.float32(1.0 + cispo_eps_hi_cfg) if cispo_eps_hi_cfg >= 0.0 else r_hi)
        if cispo_w > 0.0
        else r_hi
    )
    ch_logp: jax.Array | None = None
    ch_old_lp: jax.Array | None = None
    inv_adv_scale = (1.0 / float(rl_cfg.adv_fixed_scale)) if rl_cfg.adv_fixed_scale > 0.0 else 1.0
    a_td = lax.stop_gradient(adv_td.astype(jnp.float32))
    cat_w_lut = jnp.asarray(rl_cfg.ent_cat_weights, dtype=jnp.float32)
    fwd_unif_w_lut = jnp.asarray(rl_cfg.kl_unif_fwd_cat_weights, dtype=jnp.float32)
    use_fwd_unif = any(float(w) > 0.0 for w in rl_cfg.kl_unif_fwd_cat_weights)
    use_kl_ema = bool(
        (float(rl_cfg.kl_ema_beta) > 0.0)
        or (
            float(getattr(rl_cfg, "kl_ema_end", -1.0)) > 0.0
            and float(getattr(rl_cfg, "kl_ema_power", 0.0)) <= 0.0
        )
        or (kl_ema_beta is not None)
    )
    ke_b: jax.Array | float = (
        kl_ema_beta.astype(jnp.float32) if kl_ema_beta is not None else float(rl_cfg.kl_ema_beta)
    )
    rd_beta = float(getattr(rl_cfg, "kl_riichi_dama_beta", 0.0))
    use_rd_fkl = rd_beta > 0.0
    kl_cov_frac_cfg = float(getattr(rl_cfg, "kl_cov_frac", 0.0))
    kl_cov_coef_cfg = float(getattr(rl_cfg, "kl_cov_coef", 0.0))
    kl_cov_mode_cfg = str(getattr(rl_cfg, "kl_cov_mode", "clip_cov")).strip().lower()
    use_kl_cov = bool((kl_cov_frac_cfg > 0.0) and (kl_cov_coef_cfg > 0.0))
    if use_kl_cov and kl_cov_mode_cfg not in ("clip_cov", "ema", "old"):
        raise ValueError(f"Unsupported kl_cov_mode={kl_cov_mode_cfg!r}; expected clip_cov|ema|old")
    if use_kl_cov and kl_cov_mode_cfg == "ema" and ema_logp is None:
        raise ValueError("kl_cov_mode='ema' requires ema_logp to be provided (got ema_logp=None)")
    if use_kl_ema and ema_logp is None:
        raise ValueError("kl_ema requires ema_logp to be provided (got ema_logp=None)")
    p_dama_tgt = float(getattr(rl_cfg, "p_dama_target", 0.25))
    rd_one_sided = bool(getattr(rl_cfg, "kl_riichi_dama_one_sided", False))
    dama_yaku_live_34: jax.Array | None = None
    if use_rd_fkl and rd_one_sided:
        if tokens_packed is not None:
            dama_yaku_live_34 = _extract_packed_col112_f32(tokens_packed[0])
        elif tokens_bf16 is not None and (tokens_bf16.shape[-1] >= 113):
            dama_yaku_live_34 = (
                lax.bitcast_convert_type(tokens_bf16[:, 0:34, 112], jnp.bfloat16).astype(
                    jnp.float32
                )
                if tokens_bf16.dtype == jnp.uint16
                else tokens_bf16[:, 0:34, 112].astype(jnp.float32)
            )
    dr_p_gate_p0 = float(getattr(rl_cfg, "dr_p_gate_p0", 0.0))
    # R-02 P0 FIX: disable kuba_baseline unconditionally under DR (gate to ep==0 ONLY when DR is off!)
    kuba_possible = bool(rl_cfg.kuba_baseline and (not rl_cfg.dr_control_variate))
    kuba_is_static = isinstance(is_on_policy_ep0, bool)
    use_kuba = bool(kuba_possible and (is_on_policy_ep0 if kuba_is_static else True))
    pure_vhead_mode = (
        (not rl_cfg.use_q_boost)
        and (float(rl_cfg.alpha_q_start) <= 0.0)
        and (float(rl_cfg.alpha_q_end) <= 0.0)
    )
    use_vr_baseline = bool(
        ((rl_cfg.dr_control_variate and rl_cfg.live_vpi) or use_kuba) and (not pure_vhead_mode)
    )
    use_cstar_w = bool(
        rl_cfg.dr_control_variate and rl_cfg.adaptive_dr_cstar and (cstar_cat is not None)
    )
    want_spread_mask = bool((rl_cfg.adv_spread_filter_q > 0.0) and (adv_spread_thr is not None))
    use_opd = (opd_sigma_star is not None) and (float(rl_cfg.opd_lambda) > 0.0)
    use_ks = (ks_teacher_logp is not None) and (ks_beta is not None)
    static_zero_alpha_q = bool(
        use_dense_bk
        and pure_vhead_mode
        and isinstance(alpha_q, (int, float))
        and float(alpha_q) <= 0.0
        and (not rl_cfg.dr_control_variate)
        and (not use_vr_baseline)
        and (not want_spread_mask)
        and (not use_cstar_w)
        and (not use_kl_cov)
        and (q_beh_bk is None)
        and (not use_opd)
        and (not use_ks)
        and (not want_qpub)
        and (not rl_cfg.adaptive_dr_cstar)
    )
    s_spread: jax.Array | None = None
    _cstar_dense: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
    _cstar_ragged: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None = None
    logits_bk: jax.Array | None = None
    logp_bk: jax.Array | None = None
    pi_bk: jax.Array | None = None
    valid_bk: jax.Array | None = None
    old_lp_bk: jax.Array | None = None
    ema_lp_bk: jax.Array | None = None
    p_old_bk: jax.Array | None = None
    z_old: jax.Array | None = None
    v_exp_old: jax.Array | None = None
    phi_bk: jax.Array | None = None
    q_sg_bk: jax.Array | None = None
    a_q_bk: jax.Array | None = None
    w_q_bk: jax.Array | None = None
    ch_mask: jax.Array | None = None
    ch_local: jax.Array | None = None
    flat_src: jax.Array | None = None
    valid_c: jax.Array | None = None
    p_old_c_rag: jax.Array | None = None
    g_rag: jax.Array | None = None
    g_safe_rag: jax.Array | None = None
    logp_rag: jax.Array | None = None
    pi_rag: jax.Array | None = None
    kl_rd_b: jax.Array = jnp.zeros((B,), dtype=jnp.float32)
    rd_active_b: jax.Array = jnp.zeros((B,), dtype=jnp.bool_)
    ch_old_lp_cov: jax.Array | None = None
    kl_cov_target_b: jax.Array | None = None

    state.B = B
    state.hero_b = hero_b
    state.hero_f = hero_f
    state.skip_bh = skip_bh
    state.b1_tgt = b1_tgt
    state.b1_row = b1_row
    state.b1_col = b1_col
    state.act_rk4_w = act_rk4_w
    state.act_hlg_w = act_hlg_w
    state.skip_vh = skip_vh
    state.use_dense_bk = use_dense_bk
    state.qpub_w_cfg = qpub_w_cfg
    state.want_qpub = want_qpub
    state.qpub_fwd_kw = qpub_fwd_kw
    state.eff_loop_kd_w = eff_loop_kd_w
    state.tap_stage_rltt = tap_stage_rltt
    state.use_rltt = use_rltt
    state.eff_kernel_ops = eff_kernel_ops
    state.tap_sink = tap_sink
    state.out = out
    state.active_b = active_b
    state.c_lo = c_lo
    state.c_hi = c_hi
    state.r_lo = r_lo
    state.r_hi = r_hi
    state.use_hbspo = use_hbspo
    state.hbspo_eps_mult = hbspo_eps_mult
    state.hbspo_r_max = hbspo_r_max
    state.hbspo_eps_lo = hbspo_eps_lo
    state.hbspo_eps_hi = hbspo_eps_hi
    state.cispo_w = cispo_w
    state.cispo_eps_lo_cfg = cispo_eps_lo_cfg
    state.cispo_eps_hi_cfg = cispo_eps_hi_cfg
    state.cispo_r_lo = cispo_r_lo
    state.cispo_r_hi = cispo_r_hi
    state.ch_logp = ch_logp
    state.ch_old_lp = ch_old_lp
    state.inv_adv_scale = inv_adv_scale
    state.a_td = a_td
    state.cat_w_lut = cat_w_lut
    state.fwd_unif_w_lut = fwd_unif_w_lut
    state.use_fwd_unif = use_fwd_unif
    state.use_kl_ema = use_kl_ema
    state.ke_b = ke_b
    state.rd_beta = rd_beta
    state.use_rd_fkl = use_rd_fkl
    state.kl_cov_frac_cfg = kl_cov_frac_cfg
    state.kl_cov_coef_cfg = kl_cov_coef_cfg
    state.kl_cov_mode_cfg = kl_cov_mode_cfg
    state.use_kl_cov = use_kl_cov
    state.p_dama_tgt = p_dama_tgt
    state.rd_one_sided = rd_one_sided
    state.dama_yaku_live_34 = dama_yaku_live_34
    state.dr_p_gate_p0 = dr_p_gate_p0
    state.kuba_is_static = kuba_is_static
    state.use_kuba = use_kuba
    state.use_vr_baseline = use_vr_baseline
    state.use_cstar_w = use_cstar_w
    state.want_spread_mask = want_spread_mask
    state.use_opd = use_opd
    state.use_ks = use_ks
    state.static_zero_alpha_q = static_zero_alpha_q
    state.s_spread = s_spread
    state._cstar_dense = _cstar_dense
    state._cstar_ragged = _cstar_ragged
    state.logits_bk = logits_bk
    state.logp_bk = logp_bk
    state.pi_bk = pi_bk
    state.valid_bk = valid_bk
    state.old_lp_bk = old_lp_bk
    state.ema_lp_bk = ema_lp_bk
    state.p_old_bk = p_old_bk
    state.z_old = z_old
    state.v_exp_old = v_exp_old
    state.phi_bk = phi_bk
    state.q_sg_bk = q_sg_bk
    state.a_q_bk = a_q_bk
    state.w_q_bk = w_q_bk
    state.ch_mask = ch_mask
    state.ch_local = ch_local
    state.flat_src = flat_src
    state.valid_c = valid_c
    state.p_old_c_rag = p_old_c_rag
    state.g_rag = g_rag
    state.g_safe_rag = g_safe_rag
    state.logp_rag = logp_rag
    state.pi_rag = pi_rag
    state.kl_rd_b = kl_rd_b
    state.rd_active_b = rd_active_b
    state.ch_old_lp_cov = ch_old_lp_cov
    state.kl_cov_target_b = kl_cov_target_b
    return state
