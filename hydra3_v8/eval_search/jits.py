"""Lazily compiled static-shape search JIT factories."""

from __future__ import annotations

import functools
from typing import Any

from hydra3_v8.eval_search.search_inputs import (
    STAGE2_POST_JIT_DATA_FIELDS,
    STAGE2_POST_JIT_META_FIELDS,
    Stage2PostJitInputs,
)

_STAGE2_POST_JIT_REGISTERED = False


def _register_stage2_post_jit_inputs(jax: Any) -> None:
    global _STAGE2_POST_JIT_REGISTERED
    if _STAGE2_POST_JIT_REGISTERED:
        return
    jax.tree_util.register_dataclass(
        Stage2PostJitInputs,
        data_fields=STAGE2_POST_JIT_DATA_FIELDS,
        meta_fields=STAGE2_POST_JIT_META_FIELDS,
    )
    _STAGE2_POST_JIT_REGISTERED = True


@functools.lru_cache(maxsize=1)
def _get_search_jits() -> tuple[Any, Any, Any, Any]:
    """Lazily compile & cache static-shape TPU JITs for gather, Stage-1 post, and Stage-2 post."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.search_opd_tpu import (
        compute_ess_bayes_weights,
        compute_purified_search_target,
        purify_hard_topk_support,
        select_stage2_escalation,
    )

    _register_stage2_post_jit_inputs(jax)

    @jax.jit
    def _gather_enc_jit(enc_all: jax.Array, w_ids: jax.Array) -> jax.Array:
        return enc_all[w_ids]

    @jax.jit
    def _gather_enc_and_b2w_jit(
        enc_all: jax.Array, b2w_all: jax.Array, w_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return enc_all[w_ids], b2w_all[w_ids]

    @functools.partial(
        jax.jit,
        static_argnames=(
            "target_ess_ratio",
            "bypass_ess_temper",
            "tau",
            "oorasu_tau",
            "margin_delta",
            "dedup_margin_gate",
            "s1_disagree_z_min",
            "beta_mag",
            "c_q",
            "sigma_epi",
            "welch_z0",
            "do_stage2_esc",
            "obscuro_k",
            "obscuro_min_p",
            "allow_self_eq",
            "enable_safety_guard",
            "use_split_half_guard",
            "guard_z_min",
            "guard_min_pi",
            "guard_kan_min_pi",
            "guard_kan_z_min",
            "guard_blueprint_veto_pi",
            "guard_blueprint_veto_z",
            "sparta_ev_mode",
            "sparta_dq_min",
            "sparta_dq_min_tactical",
            "sparta_z_min",
            "sparta_risky_di_dq_min",
            "sparta_risky_di_z_min",
        ),
    )
    def _stage1_post_jit(
        q_priv: jax.Array,
        log_lik_delta: jax.Array,
        world_valid: jax.Array,
        lg_w: jax.Array,
        eq_lg_w: jax.Array | None,
        lc_w: jax.Array,
        desc_w: jax.Array,
        cb_w: jax.Array,
        ct_w: jax.Array,
        rii_w: jax.Array,
        oo_w: jax.Array,
        is_tactical_high_w: jax.Array | None = None,
        *,
        target_ess_ratio: float,
        bypass_ess_temper: bool = False,
        tau: float,
        oorasu_tau: float,
        margin_delta: float,
        dedup_margin_gate: float | None,
        s1_disagree_z_min: float = 0.0,
        beta_mag: float,
        c_q: float,
        sigma_epi: float,
        welch_z0: float,
        do_stage2_esc: bool,
        obscuro_k: int,
        obscuro_min_p: float,
        allow_self_eq: bool,
        enable_safety_guard: bool,
        use_split_half_guard: bool = True,
        guard_z_min: float = 1.50,
        guard_min_pi: float = 0.08,
        guard_kan_min_pi: float = 0.30,
        guard_kan_z_min: float = 2.00,
        guard_blueprint_veto_pi: float = 0.85,
        guard_blueprint_veto_z: float = 2.20,
        sparta_ev_mode: bool = False,
        sparta_dq_min: float = 0.015,
        sparta_dq_min_tactical: float = 0.010,
        sparta_z_min: float = 0.0,
        sparta_risky_di_dq_min: float = 0.0,
        sparta_risky_di_z_min: float = 0.0,
    ) -> tuple[
        tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ],
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        q_priv_f = q_priv.astype(jnp.float32)
        w_norm, ess_j, vfrac_j = compute_ess_bayes_weights(
            log_lik_delta.astype(jnp.float32),
            world_valid,
            target_ess_ratio,
            bypass_ess_temper=bypass_ess_temper,
        )
        q_bar_0 = jnp.einsum("gk,gka->ga", w_norm, q_priv_f)
        tau_w = jnp.where(oo_w, jnp.float32(oorasu_tau), jnp.float32(tau))
        if do_stage2_esc:
            esc_w = select_stage2_escalation(
                lg_w,
                q_bar_0,
                lc_w,
                rii_w,
                oo_w,
                tau,
                margin_delta,
                desc_bk=desc_w,
                dedup_margin_gate=dedup_margin_gate,
                s1_disagree_z_min=s1_disagree_z_min,
                q_priv_0=q_priv_f,
                w_norm=w_norm,
                sigma_epi=sigma_epi,
            )
        else:
            esc_w = jnp.zeros((lg_w.shape[0],), dtype=jnp.bool_)
        s1 = compute_purified_search_target(
            lg_w,
            lc_w,
            q_priv_f,
            w_norm,
            ess_j,
            vfrac_j,
            eq_logits=eq_lg_w,
            cert_bottom_mask=cb_w,
            cert_top_mask=ct_w,
            desc_bk=desc_w,
            tau_opd=tau_w,
            beta_eq=beta_mag,
            c_q=c_q,
            sigma_epi=sigma_epi,
            welch_z0=welch_z0,
            allow_self_eq=allow_self_eq,
            enable_safety_guard=enable_safety_guard,
            use_split_half_guard=use_split_half_guard,
            guard_z_min=guard_z_min,
            guard_min_pi=guard_min_pi,
            guard_kan_min_pi=guard_kan_min_pi,
            guard_kan_z_min=guard_kan_z_min,
            guard_blueprint_veto_pi=guard_blueprint_veto_pi,
            guard_blueprint_veto_z=guard_blueprint_veto_z,
            sparta_ev_mode=sparta_ev_mode,
            sparta_dq_min=sparta_dq_min,
            sparta_dq_min_tactical=sparta_dq_min_tactical,
            sparta_z_min=sparta_z_min,
            sparta_risky_di_dq_min=sparta_risky_di_dq_min,
            sparta_risky_di_z_min=sparta_risky_di_z_min,
            is_tactical_high=is_tactical_high_w,
        )
        if obscuro_k > 0:
            sig_s1 = purify_hard_topk_support(
                s1.sigma_star, s1.q_completed, lc_w, top_k=obscuro_k, min_prob=obscuro_min_p
            )
            v_w = jnp.arange(sig_s1.shape[-1], dtype=jnp.int32)[None, :] < lc_w[:, None]
            best_obs = jnp.argmax(jnp.where(v_w, sig_s1, jnp.float32(-1.0)), axis=-1).astype(
                jnp.int32
            )
            ov_w = s1.override_mask.astype(jnp.bool_)
            best_w = jnp.where(ov_w, best_obs, s1.best_idx.astype(jnp.int32))
        else:
            best_w = s1.best_idx.astype(jnp.int32)
            ov_w = s1.override_mask.astype(jnp.bool_)
        host_bundle = (
            best_w,
            ov_w,
            esc_w.astype(jnp.bool_),
            s1.delta_jensen.astype(jnp.float32),
            s1.gamma_purif.astype(jnp.float32),
            ess_j.astype(jnp.float32),
            q_bar_0.astype(jnp.float32),
            s1.z_crn.astype(jnp.float32),
        )
        dev_state = (w_norm, ess_j, vfrac_j, tau_w)
        return host_bundle, dev_state

    @jax.jit
    def _stage2_post_jit_core(inputs: Stage2PostJitInputs) -> tuple[jax.Array, ...]:
        esc_pad = inputs.esc_pad
        lg_w = inputs.lg_w
        eq_lg_w = inputs.eq_lg_w
        lc_w = inputs.lc_w
        desc_w = inputs.desc_w
        q_priv = inputs.q_priv
        w_norm = inputs.w_norm
        ess_j = inputs.ess_j
        vfrac_j = inputs.vfrac_j
        cb_w = inputs.cb_w
        ct_w = inputs.ct_w
        tau_w = inputs.tau_w
        sl_m_pad = inputs.sl_m_pad
        u_leaf_pad = inputs.u_leaf_pad
        leaf_latched_pad = inputs.leaf_latched_pad
        ct_raw_pad = inputs.ct_raw_pad
        q1_raw_pad = inputs.q1_raw_pad
        dealin_bk_pad = inputs.dealin_bk_pad
        hero_top2_south_pad = inputs.hero_top2_south_pad
        sashikomi_mask_pad = inputs.sashikomi_mask_pad
        is_tactical_high_pad = inputs.is_tactical_high_pad
        beta_mag = inputs.beta_mag
        c_q = inputs.c_q
        sigma_epi = inputs.sigma_epi
        welch_z0 = inputs.welch_z0
        obscuro_k = inputs.obscuro_k
        obscuro_min_p = inputs.obscuro_min_p
        stage2_rollout_blend = inputs.stage2_rollout_blend
        mfmc_gamma_max = inputs.mfmc_gamma_max
        allow_self_eq = inputs.allow_self_eq
        enable_safety_guard = inputs.enable_safety_guard
        use_split_half_guard = inputs.use_split_half_guard
        guard_z_min = inputs.guard_z_min
        guard_min_pi = inputs.guard_min_pi
        guard_kan_min_pi = inputs.guard_kan_min_pi
        guard_kan_z_min = inputs.guard_kan_z_min
        guard_blueprint_veto_pi = inputs.guard_blueprint_veto_pi
        guard_blueprint_veto_z = inputs.guard_blueprint_veto_z
        di_guard_delta = inputs.di_guard_delta
        di_guard_z_min = inputs.di_guard_z_min
        sparta_ev_mode = inputs.sparta_ev_mode
        sparta_dq_min = inputs.sparta_dq_min
        sparta_dq_min_tactical = inputs.sparta_dq_min_tactical
        sparta_z_min = inputs.sparta_z_min
        sparta_risky_di_dq_min = inputs.sparta_risky_di_dq_min
        sparta_risky_di_z_min = inputs.sparta_risky_di_z_min
        skip_stage1_privq = inputs.skip_stage1_privq
        return_extra = inputs.return_extra
        lg_s2 = lg_w[esc_pad]
        eq_s2 = None if eq_lg_w is None else eq_lg_w[esc_pad]
        lc_s2 = lc_w[esc_pad]
        desc_s2 = desc_w[esc_pad]
        q_priv_s2 = q_priv.astype(jnp.float32)[esc_pad]
        w_norm_s2 = w_norm[esc_pad]
        ess_s2 = ess_j[esc_pad]
        vfrac_s2 = vfrac_j[esc_pad]
        cb_s2 = cb_w[esc_pad]
        ct_s2 = ct_w[esc_pad] if ct_raw_pad is None else (ct_w[esc_pad] | ct_raw_pad)
        tau_s2 = tau_w[esc_pad]
        k2_w = int(u_leaf_pad.shape[1])
        q1_s2 = (
            q_priv_s2[:, :k2_w, :]
            if (
                q1_raw_pad is None
                and (int(q_priv_s2.shape[1]) > k2_w or float(mfmc_gamma_max) <= 0.0)
            )
            else q1_raw_pad
        )
        s2 = compute_purified_search_target(
            lg_s2,
            lc_s2,
            q_priv_s2,
            w_norm_s2,
            ess_s2,
            vfrac_s2,
            shortlist_mask=sl_m_pad,
            u_leaf=u_leaf_pad,
            q_1ply=q1_s2,
            eq_logits=eq_s2,
            cert_bottom_mask=cb_s2,
            cert_top_mask=ct_s2,
            desc_bk=desc_s2,
            leaf_latched=leaf_latched_pad,
            dealin_probs_bk=dealin_bk_pad,
            hero_top2_south=hero_top2_south_pad,
            is_sashikomi=sashikomi_mask_pad,
            is_tactical_high=is_tactical_high_pad,
            tau_opd=tau_s2,
            beta_eq=beta_mag,
            c_q=c_q,
            sigma_epi=sigma_epi,
            welch_z0=welch_z0,
            stage2_rollout_blend=stage2_rollout_blend,
            mfmc_gamma_min=min(0.60, float(mfmc_gamma_max)),
            mfmc_gamma_max=float(mfmc_gamma_max),
            allow_self_eq=allow_self_eq,
            enable_safety_guard=enable_safety_guard,
            use_split_half_guard=use_split_half_guard,
            guard_z_min=guard_z_min,
            guard_min_pi=guard_min_pi,
            guard_kan_min_pi=guard_kan_min_pi,
            guard_kan_z_min=guard_kan_z_min,
            guard_blueprint_veto_pi=guard_blueprint_veto_pi,
            guard_blueprint_veto_z=guard_blueprint_veto_z,
            di_guard_delta=di_guard_delta,
            di_guard_z_min=di_guard_z_min,
            sparta_ev_mode=sparta_ev_mode,
            sparta_dq_min=sparta_dq_min,
            sparta_dq_min_tactical=sparta_dq_min_tactical,
            sparta_z_min=sparta_z_min,
            sparta_risky_di_dq_min=sparta_risky_di_dq_min,
            sparta_risky_di_z_min=sparta_risky_di_z_min,
            skip_stage1_privq=skip_stage1_privq,
        )
        if obscuro_k > 0:
            sig_s2 = purify_hard_topk_support(
                s2.sigma_star, s2.q_completed, lc_s2, top_k=obscuro_k, min_prob=obscuro_min_p
            )
            v_s2 = jnp.arange(sig_s2.shape[-1], dtype=jnp.int32)[None, :] < lc_s2[:, None]
            best_obs = jnp.argmax(jnp.where(v_s2, sig_s2, jnp.float32(-1.0)), axis=-1).astype(
                jnp.int32
            )
            ov_s2 = s2.override_mask.astype(jnp.bool_)
            best_s2 = jnp.where(ov_s2, best_obs, s2.best_idx.astype(jnp.int32))
        else:
            best_s2 = s2.best_idx.astype(jnp.int32)
            ov_s2 = s2.override_mask.astype(jnp.bool_)
        base_out = (
            best_s2,
            ov_s2,
            s2.delta_jensen.astype(jnp.float32),
            s2.gamma_purif.astype(jnp.float32),
            s2.z_crn.astype(jnp.float32),
            s2.q_completed.astype(jnp.float32),
        )
        if return_extra:
            return (
                *base_out,
                s2.sigma_star.astype(jnp.float32),
                s2.dq_gain.astype(jnp.float32),
            )
        return base_out

    def _stage2_post_jit(
        esc_pad: jax.Array,
        lg_w: jax.Array,
        eq_lg_w: jax.Array | None,
        lc_w: jax.Array,
        desc_w: jax.Array,
        q_priv: jax.Array,
        w_norm: jax.Array,
        ess_j: jax.Array,
        vfrac_j: jax.Array,
        cb_w: jax.Array,
        ct_w: jax.Array,
        tau_w: jax.Array,
        sl_m_pad: jax.Array,
        u_leaf_pad: jax.Array,
        leaf_latched_pad: jax.Array | None,
        ct_raw_pad: jax.Array | None,
        q1_raw_pad: jax.Array | None,
        dealin_bk_pad: jax.Array | None = None,
        hero_top2_south_pad: jax.Array | None = None,
        sashikomi_mask_pad: jax.Array | None = None,
        is_tactical_high_pad: jax.Array | None = None,
        *,
        beta_mag: float,
        c_q: float,
        sigma_epi: float,
        welch_z0: float,
        obscuro_k: int,
        obscuro_min_p: float,
        stage2_rollout_blend: float = 1.00,
        mfmc_gamma_max: float = 0.90,
        allow_self_eq: bool = False,
        enable_safety_guard: bool = True,
        use_split_half_guard: bool = True,
        guard_z_min: float = 1.50,
        guard_min_pi: float = 0.08,
        guard_kan_min_pi: float = 0.30,
        guard_kan_z_min: float = 2.00,
        guard_blueprint_veto_pi: float = 0.85,
        guard_blueprint_veto_z: float = 2.20,
        di_guard_delta: float = 0.015,
        di_guard_z_min: float = 2.00,
        sparta_ev_mode: bool = False,
        sparta_dq_min: float = 0.015,
        sparta_dq_min_tactical: float = 0.010,
        sparta_z_min: float = 0.0,
        sparta_risky_di_dq_min: float = 0.0,
        sparta_risky_di_z_min: float = 0.0,
        skip_stage1_privq: bool = False,
        return_extra: bool = False,
    ) -> tuple[jax.Array, ...]:
        return _stage2_post_jit_core(
            Stage2PostJitInputs(
                esc_pad=esc_pad,
                lg_w=lg_w,
                eq_lg_w=eq_lg_w,
                lc_w=lc_w,
                desc_w=desc_w,
                q_priv=q_priv,
                w_norm=w_norm,
                ess_j=ess_j,
                vfrac_j=vfrac_j,
                cb_w=cb_w,
                ct_w=ct_w,
                tau_w=tau_w,
                sl_m_pad=sl_m_pad,
                u_leaf_pad=u_leaf_pad,
                leaf_latched_pad=leaf_latched_pad,
                ct_raw_pad=ct_raw_pad,
                q1_raw_pad=q1_raw_pad,
                dealin_bk_pad=dealin_bk_pad,
                hero_top2_south_pad=hero_top2_south_pad,
                sashikomi_mask_pad=sashikomi_mask_pad,
                is_tactical_high_pad=is_tactical_high_pad,
                beta_mag=beta_mag,
                c_q=c_q,
                sigma_epi=sigma_epi,
                welch_z0=welch_z0,
                obscuro_k=obscuro_k,
                obscuro_min_p=obscuro_min_p,
                stage2_rollout_blend=stage2_rollout_blend,
                mfmc_gamma_max=mfmc_gamma_max,
                allow_self_eq=allow_self_eq,
                enable_safety_guard=enable_safety_guard,
                use_split_half_guard=use_split_half_guard,
                guard_z_min=guard_z_min,
                guard_min_pi=guard_min_pi,
                guard_kan_min_pi=guard_kan_min_pi,
                guard_kan_z_min=guard_kan_z_min,
                guard_blueprint_veto_pi=guard_blueprint_veto_pi,
                guard_blueprint_veto_z=guard_blueprint_veto_z,
                di_guard_delta=di_guard_delta,
                di_guard_z_min=di_guard_z_min,
                sparta_ev_mode=sparta_ev_mode,
                sparta_dq_min=sparta_dq_min,
                sparta_dq_min_tactical=sparta_dq_min_tactical,
                sparta_z_min=sparta_z_min,
                sparta_risky_di_dq_min=sparta_risky_di_dq_min,
                sparta_risky_di_z_min=sparta_risky_di_z_min,
                skip_stage1_privq=skip_stage1_privq,
                return_extra=return_extra,
            )
        )

    return _gather_enc_jit, _gather_enc_and_b2w_jit, _stage1_post_jit, _stage2_post_jit
