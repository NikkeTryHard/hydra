from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ... import model as _model_mod
from ... import rl_loss as _rl_loss_mod
from .compiled_fns import CompileInputs


@dataclass
class SweepConfig:
    can_run_draw_cv37: bool
    draw_cv37_fwd_fn: Any
    draw_cv37_loss_fn: Any
    extract_sc_mid_fn: Any
    mu_u4_tbl: Any
    need_v_state_out: bool
    pure_v_sweep: bool
    run_crn_in_sweep: bool
    sweep_out_s: tuple[Any, ...]
    use_actor_qpub: bool
    use_actor_vh_priv: bool
    use_mu: bool
    use_qb4: bool
    use_vr3_opp_cv4: bool
    use_vr3_otb: bool


def build_sweep_config(
    inputs: CompileInputs, *, crit_slab_out_s: Any, rl_cfg: Any, use_single_interv: Any
) -> SweepConfig:
    sweep_out_list: list[Any] = [
        None,
        None,
        None,
        None,
        None,
        None,
        crit_slab_out_s,
        None,
        None,
    ]
    run_crn_in_sweep = (rl_cfg.crn_group == 4) and (not inputs._use_vr2)
    use_qb4 = inputs._use_qboost_4seat
    use_mu = inputs._use_multi_utility
    mu_u4_tbl = inputs._mu_u4_table_d
    use_actor_qpub = inputs._use_actor_qpub
    use_actor_vh_priv = inputs._use_actor_vh_priv
    use_draw_cv37 = inputs._use_draw_cv37
    use_vr3_opp_cv4 = inputs._use_vr3_opp_cv4
    use_vr3_otb = inputs._use_vr3_otb
    need_v_state_out = bool(
        rl_cfg.adaptive_dr_cstar or use_vr3_otb or (not rl_cfg.use_q_boost) or use_single_interv
    )
    draw_cv37_fwd_fn = getattr(_model_mod, "draw_cv37_forward", None)
    extract_sc_mid_fn = getattr(_model_mod, "extract_chosen_sc_mid_act", None)
    draw_cv37_loss_fn = getattr(_rl_loss_mod, "draw_cv37_centered_mse_loss", None)
    can_run_draw_cv37 = bool(
        use_draw_cv37 and callable(draw_cv37_fwd_fn) and callable(extract_sc_mid_fn)
    )
    if rl_cfg.adv_spread_filter_q > 0.0:
        sweep_out_list.append(None)
    if need_v_state_out:
        sweep_out_list.append(None)
    if run_crn_in_sweep:
        sweep_out_list.extend([None, None, None, None])
    if use_qb4:
        sweep_out_list.extend([None, None])
    if use_actor_qpub:
        sweep_out_list.append(None)
    if use_actor_vh_priv:
        sweep_out_list.extend([None, None])
    if use_vr3_opp_cv4:
        sweep_out_list.append(None)
    if can_run_draw_cv37:
        sweep_out_list.extend([None, (None, None, None, None, None)])
    if use_single_interv:
        sweep_out_list.extend([None, (None, None, None, None)])
    pure_v_sweep = bool(
        (not rl_cfg.use_q_boost)
        and (float(rl_cfg.alpha_q_start) <= 0.0)
        and (float(rl_cfg.alpha_q_end) <= 0.0)
        and (not use_actor_qpub)
        and (not use_qb4)
        and (not rl_cfg.adaptive_dr_cstar)
        and (not use_vr3_otb)
        and (not use_vr3_opp_cv4)
        and (not use_draw_cv37)
        and (float(rl_cfg.adv_spread_filter_q) <= 0.0)
        and (not inputs._has_opd)
        and (not (inputs._has_fork_feature and rl_cfg.fork_asi_ppi))
    )
    sweep_out_s = tuple(sweep_out_list)
    return SweepConfig(
        can_run_draw_cv37=can_run_draw_cv37,
        draw_cv37_fwd_fn=draw_cv37_fwd_fn,
        draw_cv37_loss_fn=draw_cv37_loss_fn,
        extract_sc_mid_fn=extract_sc_mid_fn,
        mu_u4_tbl=mu_u4_tbl,
        need_v_state_out=need_v_state_out,
        pure_v_sweep=pure_v_sweep,
        run_crn_in_sweep=run_crn_in_sweep,
        sweep_out_s=sweep_out_s,
        use_actor_qpub=use_actor_qpub,
        use_actor_vh_priv=use_actor_vh_priv,
        use_mu=use_mu,
        use_qb4=use_qb4,
        use_vr3_opp_cv4=use_vr3_opp_cv4,
        use_vr3_otb=use_vr3_otb,
    )
