from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax

from .sweep_ema_bucket import build_sweep_ema_bucket
from .sweep_impl import build_sweep_impl
from .sweep_one import build_sweep_one_group
from .sweep_pipelined import build_sweep_pipelined
from .sweep_post import build_sweep_post_gae
from .sweep_scans import build_sweep_scans


@dataclass
class SweepFamilyFns:
    _make_sweep_and_gae_fn: Any


def build_sweep_family(
    *,
    B_micro: Any,
    Bc: Any,
    actor_cfg: Any,
    can_compact_crit_78: Any,
    can_run_draw_cv37: Any,
    draw_cv37_fwd_fn: Any,
    extract_sc_mid_fn: Any,
    max_ev: Any,
    mu_u4_tbl: Any,
    n_crit_grp_total: Any,
    n_grp_total: Any,
    n_steps: Any,
    need_v_state_out: Any,
    privq_cfg: Any,
    pure_v_sweep: Any,
    q_beh_floor: Any,
    rkops: Any,
    rl_cfg: Any,
    run_crn_in_sweep: Any,
    skip_q_pub_kw: Any,
    sweep_out_s: Any,
    u4: Any,
    use_actor_qpub: Any,
    use_actor_vh_priv: Any,
    use_mu: Any,
    use_q_beh: Any,
    use_qb4: Any,
    use_single_interv: Any,
    use_vr3_opp_cv4: Any,
    use_vr3_otb: Any,
) -> SweepFamilyFns:
    scans_out = build_sweep_scans(
        B_micro=B_micro,
        actor_cfg=actor_cfg,
        max_ev=max_ev,
        n_grp_total=n_grp_total,
        rkops=rkops,
        skip_q_pub_kw=skip_q_pub_kw,
    )
    _run_ema_compact_scan = scans_out._run_ema_compact_scan
    _run_ema_full_scan = scans_out._run_ema_full_scan

    def _make_sweep_and_gae_fn(
        *,
        run_actor_ema: bool,
        ema_compact_groups: int = 0,
        skip_crit_slab: bool = False,
        pipelined_inputs: bool = False,
        post_actor_ema_groups: int = 0,
    ):
        use_ema_bucket = run_actor_ema and (ema_compact_groups > 0)
        eff_sweep_out_s = (
            tuple(None if i == 6 else s for i, s in enumerate(sweep_out_s))
            if skip_crit_slab
            else sweep_out_s
        )
        one_out = build_sweep_one_group(
            B_micro=B_micro,
            actor_cfg=actor_cfg,
            can_run_draw_cv37=can_run_draw_cv37,
            draw_cv37_fwd_fn=draw_cv37_fwd_fn,
            extract_sc_mid_fn=extract_sc_mid_fn,
            mu_u4_tbl=mu_u4_tbl,
            need_v_state_out=need_v_state_out,
            privq_cfg=privq_cfg,
            pure_v_sweep=pure_v_sweep,
            q_beh_floor=q_beh_floor,
            rkops=rkops,
            rl_cfg=rl_cfg,
            run_actor_ema=run_actor_ema,
            skip_q_pub_kw=skip_q_pub_kw,
            u4=u4,
            use_actor_qpub=use_actor_qpub,
            use_actor_vh_priv=use_actor_vh_priv,
            use_ema_bucket=use_ema_bucket,
            use_mu=use_mu,
            use_q_beh=use_q_beh,
            use_qb4=use_qb4,
            use_single_interv=use_single_interv,
            use_vr3_otb=use_vr3_otb,
        )
        _sweep_one_group = one_out._sweep_one_group
        _sweep_post_gae = build_sweep_post_gae(
            B_micro=B_micro,
            Bc=Bc,
            can_compact_crit_78=can_compact_crit_78,
            can_run_draw_cv37=can_run_draw_cv37,
            max_ev=max_ev,
            mu_u4_tbl=mu_u4_tbl,
            n_crit_grp_total=n_crit_grp_total,
            n_grp_total=n_grp_total,
            n_steps=n_steps,
            need_v_state_out=need_v_state_out,
            privq_cfg=privq_cfg,
            rkops=rkops,
            rl_cfg=rl_cfg,
            run_crn_in_sweep=run_crn_in_sweep,
            skip_crit_slab=skip_crit_slab,
            u4=u4,
            use_actor_qpub=use_actor_qpub,
            use_actor_vh_priv=use_actor_vh_priv,
            use_mu=use_mu,
            use_qb4=use_qb4,
            use_single_interv=use_single_interv,
            use_vr3_opp_cv4=use_vr3_opp_cv4,
        )

        if pipelined_inputs:
            return build_sweep_pipelined(
                B_micro=B_micro,
                _run_ema_compact_scan=_run_ema_compact_scan,
                _run_ema_full_scan=_run_ema_full_scan,
                _sweep_post_gae=_sweep_post_gae,
                eff_sweep_out_s=eff_sweep_out_s,
                n_grp_total=n_grp_total,
                pipelined_inputs=pipelined_inputs,
                post_actor_ema_groups=post_actor_ema_groups,
                run_actor_ema=run_actor_ema,
                use_actor_vh_priv=use_actor_vh_priv,
            )

        if use_ema_bucket:
            return build_sweep_ema_bucket(
                B_micro=B_micro,
                _run_ema_compact_scan=_run_ema_compact_scan,
                _sweep_one_group=_sweep_one_group,
                _sweep_post_gae=_sweep_post_gae,
                can_run_draw_cv37=can_run_draw_cv37,
                eff_sweep_out_s=eff_sweep_out_s,
                ema_compact_groups=ema_compact_groups,
                n_grp_total=n_grp_total,
                need_v_state_out=need_v_state_out,
                pure_v_sweep=pure_v_sweep,
                rl_cfg=rl_cfg,
                use_actor_qpub=use_actor_qpub,
                use_actor_vh_priv=use_actor_vh_priv,
                use_ema_bucket=use_ema_bucket,
                use_mu=use_mu,
                use_q_beh=use_q_beh,
                use_qb4=use_qb4,
            )

        sweep_impl = build_sweep_impl(
            B_micro=B_micro,
            _sweep_one_group=_sweep_one_group,
            _sweep_post_gae=_sweep_post_gae,
            can_run_draw_cv37=can_run_draw_cv37,
            n_grp_total=n_grp_total,
            need_v_state_out=need_v_state_out,
            pure_v_sweep=pure_v_sweep,
            rl_cfg=rl_cfg,
            use_actor_qpub=use_actor_qpub,
            use_actor_vh_priv=use_actor_vh_priv,
            use_mu=use_mu,
            use_q_beh=use_q_beh,
            use_qb4=use_qb4,
        )
        return jax.jit(sweep_impl._sweep_and_gae_impl, out_shardings=eff_sweep_out_s)

    return SweepFamilyFns(_make_sweep_and_gae_fn=_make_sweep_and_gae_fn)
