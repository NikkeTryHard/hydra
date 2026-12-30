from __future__ import annotations

try:
    from _vr3_zero_bias_abc_beh_tv_hbspo_and_grad_snr import (
        test_abc1b_beh_p0_and_abc2_heldout_tv_masking,
        test_bench_grad_snr_tpu_statistics_and_smoke,
        test_hbspo_v2_logit_gradient_bound_and_zero_bias_dr_cancellation,
    )
    from _vr3_zero_bias_draw_cv37_expectation_gauge_and_otb import (
        test_draw_cv37_centered_mse_gauge_invariance_and_masking,
        test_draw_cv37_exact_zero_expectation_all_37_outcomes,
        test_draw_cv37_zero_pg_bias_under_gae_lambda_098,
        test_otb_split_gamma_no_collapse_post_scan_and_zero_bias,
        test_vr3_opp_cv_clamp_dynamic_aivat28_and_zero_overhead_buffers,
    )
    from _vr3_zero_bias_draw_cv37_single_pass_trainer_and_replay import (
        test_draw_cv37_replay_slot_guard_zero_loss_and_grad,
        test_draw_cv37_single_pass_privq_loss_parity_and_zero_leak,
        test_draw_cv37_trainer_2col_sign_parity_and_fact_a_guard,
    )
    from _vr3_zero_bias_standalone_abc2_qpub_gate import (
        test_standalone_abc2_activates_actor_qpub_active_gate,
    )
except ModuleNotFoundError:
    from tests._vr3_zero_bias_abc_beh_tv_hbspo_and_grad_snr import (
        test_abc1b_beh_p0_and_abc2_heldout_tv_masking,
        test_bench_grad_snr_tpu_statistics_and_smoke,
        test_hbspo_v2_logit_gradient_bound_and_zero_bias_dr_cancellation,
    )
    from tests._vr3_zero_bias_draw_cv37_expectation_gauge_and_otb import (
        test_draw_cv37_centered_mse_gauge_invariance_and_masking,
        test_draw_cv37_exact_zero_expectation_all_37_outcomes,
        test_draw_cv37_zero_pg_bias_under_gae_lambda_098,
        test_otb_split_gamma_no_collapse_post_scan_and_zero_bias,
        test_vr3_opp_cv_clamp_dynamic_aivat28_and_zero_overhead_buffers,
    )
    from tests._vr3_zero_bias_draw_cv37_single_pass_trainer_and_replay import (
        test_draw_cv37_replay_slot_guard_zero_loss_and_grad,
        test_draw_cv37_single_pass_privq_loss_parity_and_zero_leak,
        test_draw_cv37_trainer_2col_sign_parity_and_fact_a_guard,
    )
    from tests._vr3_zero_bias_standalone_abc2_qpub_gate import (
        test_standalone_abc2_activates_actor_qpub_active_gate,
    )


__all__ = [
    "test_abc1b_beh_p0_and_abc2_heldout_tv_masking",
    "test_bench_grad_snr_tpu_statistics_and_smoke",
    "test_draw_cv37_centered_mse_gauge_invariance_and_masking",
    "test_draw_cv37_exact_zero_expectation_all_37_outcomes",
    "test_draw_cv37_replay_slot_guard_zero_loss_and_grad",
    "test_draw_cv37_single_pass_privq_loss_parity_and_zero_leak",
    "test_draw_cv37_trainer_2col_sign_parity_and_fact_a_guard",
    "test_draw_cv37_zero_pg_bias_under_gae_lambda_098",
    "test_hbspo_v2_logit_gradient_bound_and_zero_bias_dr_cancellation",
    "test_otb_split_gamma_no_collapse_post_scan_and_zero_bias",
    "test_standalone_abc2_activates_actor_qpub_active_gate",
    "test_vr3_opp_cv_clamp_dynamic_aivat28_and_zero_overhead_buffers",
]


if __name__ == "__main__":
    import time

    _t0 = time.perf_counter()
    for _fn in (
        test_draw_cv37_exact_zero_expectation_all_37_outcomes,
        test_draw_cv37_zero_pg_bias_under_gae_lambda_098,
        test_draw_cv37_centered_mse_gauge_invariance_and_masking,
        test_otb_split_gamma_no_collapse_post_scan_and_zero_bias,
        test_vr3_opp_cv_clamp_dynamic_aivat28_and_zero_overhead_buffers,
        test_abc1b_beh_p0_and_abc2_heldout_tv_masking,
        test_hbspo_v2_logit_gradient_bound_and_zero_bias_dr_cancellation,
        test_bench_grad_snr_tpu_statistics_and_smoke,
        test_draw_cv37_single_pass_privq_loss_parity_and_zero_leak,
        test_draw_cv37_trainer_2col_sign_parity_and_fact_a_guard,
        test_draw_cv37_replay_slot_guard_zero_loss_and_grad,
        test_standalone_abc2_activates_actor_qpub_active_gate,
    ):
        _ts = time.perf_counter()
        _fn()
        print(f"[PASS] {_fn.__name__} ({time.perf_counter() - _ts:.2f}s)", flush=True)
    print(f"ALL 12 VR-3 ZERO-BIAS TESTS PASSED in {time.perf_counter() - _t0:.2f}s!", flush=True)
