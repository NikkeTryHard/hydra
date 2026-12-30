from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...model import ParamsDict
from ..constants_sampling import SingleIntervRawAll
from ..packets import BootRawPacket, PackedRolloutGroup, StepOutcome


def build_sweep_ema_bucket(
    *,
    B_micro: Any,
    _run_ema_compact_scan: Any,
    _sweep_one_group: Any,
    _sweep_post_gae: Any,
    can_run_draw_cv37: Any,
    eff_sweep_out_s: Any,
    ema_compact_groups: Any,
    n_grp_total: Any,
    need_v_state_out: Any,
    pure_v_sweep: Any,
    rl_cfg: Any,
    use_actor_qpub: Any,
    use_actor_vh_priv: Any,
    use_ema_bucket: Any,
    use_mu: Any,
    use_q_beh: Any,
    use_qb4: Any,
) -> Any:
    if use_ema_bucket:

        @jax.jit(out_shardings=eff_sweep_out_s)
        def _sweep_and_gae_ema_compact_impl(
            actor_ema: ParamsDict,
            privq_ema: ParamsDict,
            pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
            ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
            old_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
            hero_all: jax.Array,  # [n_grp_total, B_micro] bool
            outcomes_tb: StepOutcome,  # [n_steps, Bc, ...]
            boot_pkts: tuple[BootRawPacket, ...],
            ema_gather_idx: jax.Array,  # [ema_compact_groups, B_micro] i32
            ema_inv_idx: jax.Array,  # [n_grp_total, B_micro] i32 (K_cap = zero row)
            si_raw: SingleIntervRawAll | None = None,
        ):
            has_draw_in = bool(can_run_draw_cv37 and (outcomes_tb.draw_obs_tile37 is not None))
            if has_draw_in:
                assert (
                    outcomes_tb.draw_obs_tile37 is not None
                    and outcomes_tb.draw_u37_u8 is not None
                    and outcomes_tb.draw_is_new is not None
                    and outcomes_tb.draw_seat is not None
                )
                draw_g_all = (
                    outcomes_tb.draw_obs_tile37.reshape(n_grp_total, B_micro),
                    outcomes_tb.draw_u37_u8.reshape(n_grp_total, B_micro, 37),
                    outcomes_tb.draw_is_new.reshape(n_grp_total, B_micro),
                    outcomes_tb.draw_seat.reshape(n_grp_total, B_micro),
                    outcomes_tb.term_done.reshape(n_grp_total, B_micro),
                    outcomes_tb.kyoku_done.reshape(n_grp_total, B_micro),
                )
            else:
                draw_g_all = None

            if use_mu and (outcomes_tb.u4_seat_prof_id is not None):
                prof_g_all = outcomes_tb.u4_seat_prof_id.reshape(n_grp_total, B_micro, 4)
                if draw_g_all is not None:

                    def _privq_scan_body(_, xs):
                        pkt_m, ch_m, old_m, hero_m, prof_m, d_m = xs
                        return None, _sweep_one_group(
                            actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, prof_m, d_m
                        )

                    _, q_scan_out = lax.scan(
                        _privq_scan_body,
                        None,
                        (pkts_all, ch_local_all, old_all, hero_all, prof_g_all, draw_g_all),
                    )
                else:

                    def _privq_scan_body(_, xs):
                        pkt_m, ch_m, old_m, hero_m, prof_m = xs
                        return None, _sweep_one_group(
                            actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, prof_m
                        )

                    _, q_scan_out = lax.scan(
                        _privq_scan_body,
                        None,
                        (pkts_all, ch_local_all, old_all, hero_all, prof_g_all),
                    )
            elif draw_g_all is not None:

                def _privq_scan_body(_, xs):
                    pkt_m, ch_m, old_m, hero_m, d_m = xs
                    return None, _sweep_one_group(
                        actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, None, d_m
                    )

                _, q_scan_out = lax.scan(
                    _privq_scan_body,
                    None,
                    (pkts_all, ch_local_all, old_all, hero_all, draw_g_all),
                )
            else:

                def _privq_scan_body(_, xs):
                    pkt_m, ch_m, old_m, hero_m = xs
                    return None, _sweep_one_group(actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m)

                _, q_scan_out = lax.scan(
                    _privq_scan_body, None, (pkts_all, ch_local_all, old_all, hero_all)
                )
            if pure_v_sweep:
                chosen_desc_all = q_scan_out[0]
                q_pos = 1
                q_all = jnp.zeros((n_grp_total, B_micro, 32), dtype=jnp.float32)
                v_exp_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
                q_ch_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
            else:
                q_all, v_exp_g, q_ch_g, chosen_desc_all = q_scan_out[:4]
                q_pos = 4
            chosen_cf_all: jax.Array | None = None
            if pkts_all.cand_feat_bf16 is not None:
                chosen_cf_all = q_scan_out[q_pos]
                q_pos += 1
            s_spread_g: jax.Array | None = None
            if rl_cfg.adv_spread_filter_q > 0.0:
                s_spread_g = q_scan_out[q_pos]
                q_pos += 1
            v_state_g: jax.Array | None = None
            if need_v_state_out:
                v_state_g = q_scan_out[q_pos]
                q_pos += 1
            q_beh_is_g: jax.Array | None = None
            if use_q_beh:
                q_beh_is_g = q_scan_out[q_pos]
                q_pos += 1
            v_exp4_rel_g: jax.Array | None = None
            q_ch4_rel_g: jax.Array | None = None
            if use_qb4:
                v_exp4_rel_g = q_scan_out[q_pos]
                q_ch4_rel_g = q_scan_out[q_pos + 1]
                q_pos += 2
            priv_q_rk4_probs_g: jax.Array | None = None
            if use_actor_qpub:
                priv_q_rk4_probs_g = q_scan_out[q_pos]
                q_pos += 1
            priv_v_rk4_probs_g: jax.Array | None = None
            priv_v_hlg_probs_g: jax.Array | None = None
            if use_actor_vh_priv:
                priv_v_rk4_probs_g = q_scan_out[q_pos]
                priv_v_hlg_probs_g = q_scan_out[q_pos + 1]
                q_pos += 2
            delta_draw_abs_g: jax.Array | None = None
            v_priv4_abs_g: jax.Array | None = None
            if can_run_draw_cv37:
                delta_draw_abs_g = q_scan_out[q_pos]
                v_priv4_abs_g = q_scan_out[q_pos + 1]
                q_pos += 2

            ema_all = _run_ema_compact_scan(
                actor_ema, pkts_all, ema_gather_idx, ema_inv_idx, ema_compact_groups
            )
            return _sweep_post_gae(
                privq_ema,
                pkts_all,
                hero_all,
                outcomes_tb,
                boot_pkts,
                ema_all,
                q_all,
                v_exp_g,
                q_ch_g,
                chosen_desc_all,
                s_spread_g,
                v_state_g,
                q_beh_is_g,
                chosen_cf_all=chosen_cf_all,
                v_exp4_rel_g=v_exp4_rel_g,
                q_ch4_rel_g=q_ch4_rel_g,
                priv_q_rk4_probs_g=priv_q_rk4_probs_g,
                priv_v_rk4_probs_g=priv_v_rk4_probs_g,
                priv_v_hlg_probs_g=priv_v_hlg_probs_g,
                delta_draw_abs_g=delta_draw_abs_g,
                v_priv4_abs_g=v_priv4_abs_g,
                si_raw=si_raw,
            )

        return _sweep_and_gae_ema_compact_impl
