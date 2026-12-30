from __future__ import annotations

from typing import Any

import jax

from ...model import ParamsDict
from ..constants_sampling import SingleIntervRawAll
from ..packets import BootRawPacket, PackedRolloutGroup, StepOutcome
from .sweep_post_adv import build_sweep_post_adv
from .sweep_post_assemble import build_sweep_post_assemble
from .sweep_post_prep import build_sweep_post_prep


def build_sweep_post_gae(
    *,
    B_micro: Any,
    Bc: Any,
    can_compact_crit_78: Any,
    can_run_draw_cv37: Any,
    max_ev: Any,
    mu_u4_tbl: Any,
    n_crit_grp_total: Any,
    n_grp_total: Any,
    n_steps: Any,
    need_v_state_out: Any,
    privq_cfg: Any,
    rkops: Any,
    rl_cfg: Any,
    run_crn_in_sweep: Any,
    skip_crit_slab: Any,
    u4: Any,
    use_actor_qpub: Any,
    use_actor_vh_priv: Any,
    use_mu: Any,
    use_qb4: Any,
    use_single_interv: Any,
    use_vr3_opp_cv4: Any,
) -> Any:
    _prep = build_sweep_post_prep(
        B_micro=B_micro,
        Bc=Bc,
        max_ev=max_ev,
        mu_u4_tbl=mu_u4_tbl,
        privq_cfg=privq_cfg,
        rkops=rkops,
        rl_cfg=rl_cfg,
        u4=u4,
        use_mu=use_mu,
    )
    _adv = build_sweep_post_adv(
        Bc=Bc,
        mu_u4_tbl=mu_u4_tbl,
        n_steps=n_steps,
        rl_cfg=rl_cfg,
        run_crn_in_sweep=run_crn_in_sweep,
        u4=u4,
        use_mu=use_mu,
        use_qb4=use_qb4,
    )
    _assemble = build_sweep_post_assemble(
        B_micro=B_micro,
        Bc=Bc,
        can_compact_crit_78=can_compact_crit_78,
        can_run_draw_cv37=can_run_draw_cv37,
        mu_u4_tbl=mu_u4_tbl,
        n_crit_grp_total=n_crit_grp_total,
        n_grp_total=n_grp_total,
        n_steps=n_steps,
        need_v_state_out=need_v_state_out,
        rl_cfg=rl_cfg,
        skip_crit_slab=skip_crit_slab,
        u4=u4,
        use_actor_qpub=use_actor_qpub,
        use_actor_vh_priv=use_actor_vh_priv,
        use_mu=use_mu,
        use_qb4=use_qb4,
        use_single_interv=use_single_interv,
        use_vr3_opp_cv4=use_vr3_opp_cv4,
    )

    def _sweep_post_gae(
        privq_ema: ParamsDict,
        pkts_all: PackedRolloutGroup,
        hero_all: jax.Array,
        outcomes_tb: StepOutcome,
        boot_pkts: tuple[BootRawPacket, ...],
        ema_all: jax.Array,
        q_all: jax.Array,
        v_exp_g: jax.Array,
        q_ch_g: jax.Array,
        chosen_desc_all: jax.Array,
        s_spread_g: jax.Array | None,
        v_state_g: jax.Array | None,
        q_beh_is_g: jax.Array | None = None,
        chosen_cf_all: jax.Array | None = None,
        v_exp4_rel_g: jax.Array | None = None,
        q_ch4_rel_g: jax.Array | None = None,
        priv_q_rk4_probs_g: jax.Array | None = None,
        priv_v_rk4_probs_g: jax.Array | None = None,
        priv_v_hlg_probs_g: jax.Array | None = None,
        delta_draw_abs_g: jax.Array | None = None,
        v_priv4_abs_g: jax.Array | None = None,
        si_raw: SingleIntervRawAll | None = None,
    ):
        p_out = _prep(
            boot_pkts=boot_pkts,
            outcomes_tb=outcomes_tb,
            privq_ema=privq_ema,
        )
        a_out = _adv(
            B_tot=p_out.B_tot,
            T=p_out.T,
            boot_rp_tot=p_out.boot_rp_tot,
            boot_u4_seat_tot=p_out.boot_u4_seat_tot,
            boot_v_exp_abs=p_out.boot_v_exp_abs,
            hero_all=hero_all,
            num_cohorts=p_out.num_cohorts,
            outcomes_tb=outcomes_tb,
            pkts_all=pkts_all,
            q_beh_is_g=q_beh_is_g,
            q_ch4_rel_g=q_ch4_rel_g,
            q_ch_g=q_ch_g,
            v_exp4_rel_g=v_exp4_rel_g,
            v_exp_g=v_exp_g,
            v_state_g=v_state_g,
        )
        return _assemble(
            B_tot=p_out.B_tot,
            T=p_out.T,
            _merge_c=a_out._merge_c,
            actor_seat_tb=a_out.actor_seat_tb,
            adv_tb_final=a_out.adv_tb_final,
            boot_rp_tot=p_out.boot_rp_tot,
            boot_u4_seat_tot=p_out.boot_u4_seat_tot,
            chosen_cf_all=chosen_cf_all,
            chosen_desc_all=chosen_desc_all,
            crn_beta_d=a_out.crn_beta_d,
            crn_den_d=a_out.crn_den_d,
            crn_match_d=a_out.crn_match_d,
            crn_num_d=a_out.crn_num_d,
            delta_draw_abs_g=delta_draw_abs_g,
            ema_all=ema_all,
            gae_out=a_out.gae_out,
            hero_all=hero_all,
            num_cohorts=p_out.num_cohorts,
            opp_cv_cov_d=a_out.opp_cv_cov_d,
            opp_cv_var_d=a_out.opp_cv_var_d,
            outcomes_tb=outcomes_tb,
            pkts_all=pkts_all,
            priv_q_rk4_probs_g=priv_q_rk4_probs_g,
            priv_v_hlg_probs_g=priv_v_hlg_probs_g,
            priv_v_rk4_probs_g=priv_v_rk4_probs_g,
            q_all=q_all,
            q_ch4_rel_tb=a_out.q_ch4_rel_tb,
            s_spread_g=s_spread_g,
            si_raw=si_raw,
            term_done_tb=a_out.term_done_tb,
            v_exp4_rel_tb=a_out.v_exp4_rel_tb,
            v_exp_g=v_exp_g,
            v_priv4_abs_g=v_priv4_abs_g,
            v_state_g=v_state_g,
        )

    return _sweep_post_gae
