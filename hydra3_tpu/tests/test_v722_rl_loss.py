"""Fast pure-CPU unit tests for Hydra3 v7.2.2 Core RL Losses & Stage-S3 Buffer-OPD.

Covers all 5 S2/S3 Track B components:
1. Per-action p-gated symmetric DR exact zero-bias identity (< 1e-6), dense/ragged parity,
   cstar phi_bk scaling, and compute_vr2_trace_and_gram dr_phi_ch match.
2. Wave-3 decoupled off-policy PPO IS 20,000-sample MC test (zero sign-flip for negative-EV
   rare actions A*=-0.15/-0.30, positive E[sign] & E[Adam] for A*=+0.08) + V-trace
   compute_semimdp_gae trace-cutting.
3. Algo-BUG-2 one-sided yaku-gated kl_riichi_dama (0.0 grad on zero-yaku & p_d >= 0.15,
   positive pull toward Dama when yaku-live & p_d < 0.15, uint16 col-112 bitcast, dense/ragged).
4. Actor ReadingTarget aux loss (8 sub-targets, hero masking, 4x danger/pos weighting,
   end-to-end actor_minibatch_loss wiring) & PrivQ TQL attention-entropy loss (end-to-end
   privq_minibatch_loss wiring).
5. Stage-S3 opd_buffer_minibatch_loss (EV-weighted ST-FKL overrides vs anchor SRKL/SKL,
   opd_buf_kl_drift, opd_buf_ov_retention, opd_buf_g_sq) + OPD-P0-6 / P1-6 / P1-7 / P1-9 fixes.
"""

from __future__ import annotations

try:
    from _v722_rl_loss_ataraxos_damping_and_fwd_kl import (
        test_ataraxos_coupled_dynamic_damping_schedule_and_fwd_kl_scaling,
    )
    from _v722_rl_loss_opd_buffer_riichi_dama_and_prior import (
        test_one_sided_kl_riichi_dama_mixed_face_symmetry,
        test_opd_buffer_loss_and_opd_p0_p1_fixes,
        test_reading_target_balanced_prior_init_and_cosine_anneal,
    )
    from _v722_rl_loss_symmetric_dr_and_decoupled_gae import (
        test_decoupled_off_policy_ppo_is_mc_and_vtrace_gae,
        test_p_gated_symmetric_dr_zero_bias_and_vr2_cstar_parity,
    )
    from _v722_rl_loss_yaku_gated_kl_and_reading_target import (
        test_one_sided_yaku_gated_kl_riichi_dama,
        test_reading_target_and_privq_tql_losses,
    )
except ModuleNotFoundError:
    from tests._v722_rl_loss_ataraxos_damping_and_fwd_kl import (
        test_ataraxos_coupled_dynamic_damping_schedule_and_fwd_kl_scaling,
    )
    from tests._v722_rl_loss_opd_buffer_riichi_dama_and_prior import (
        test_one_sided_kl_riichi_dama_mixed_face_symmetry,
        test_opd_buffer_loss_and_opd_p0_p1_fixes,
        test_reading_target_balanced_prior_init_and_cosine_anneal,
    )
    from tests._v722_rl_loss_symmetric_dr_and_decoupled_gae import (
        test_decoupled_off_policy_ppo_is_mc_and_vtrace_gae,
        test_p_gated_symmetric_dr_zero_bias_and_vr2_cstar_parity,
    )
    from tests._v722_rl_loss_yaku_gated_kl_and_reading_target import (
        test_one_sided_yaku_gated_kl_riichi_dama,
        test_reading_target_and_privq_tql_losses,
    )


def main() -> None:
    tests = [
        test_p_gated_symmetric_dr_zero_bias_and_vr2_cstar_parity,
        test_decoupled_off_policy_ppo_is_mc_and_vtrace_gae,
        test_one_sided_yaku_gated_kl_riichi_dama,
        test_reading_target_and_privq_tql_losses,
        test_opd_buffer_loss_and_opd_p0_p1_fixes,
        test_one_sided_kl_riichi_dama_mixed_face_symmetry,
        test_reading_target_balanced_prior_init_and_cosine_anneal,
        test_ataraxos_coupled_dynamic_damping_schedule_and_fwd_kl_scaling,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} v7.2.2 RL loss tests PASSED.")


if __name__ == "__main__":
    main()
