from __future__ import annotations

try:
    from _fix4_stage2c_tpu_fork_routing_and_vgrp import (
        test_p1_15_fork_routed_to_replay_pass_0,
        test_p1_16_fail_fast_fork_stop_without_vgrp,
        test_p1_19_fork_unif_nz_and_alert_gate,
        test_vgrp_for_forks_and_min_round_ch20_preservation,
    )
    from _fix4_stage2c_tpu_riichi_penalty_and_prism import (
        test_fork_prism_regime_splits_forces_call_riichi_kan,
        test_riichi_penalty_zero_sum_actor_only,
    )
    from _fix4_stage2c_tpu_strag_rotation_and_pfsp import (
        test_adaptive_pfsp_shrinkage_floor_relaxation_and_eviction,
        test_drain_gated_rotation_p2_new_05_and_pl120_telemetry,
        test_open_win_bonus_gating,
        test_strag_scatter_zero_clobber_math,
    )
except ModuleNotFoundError:
    from tests._fix4_stage2c_tpu_fork_routing_and_vgrp import (
        test_p1_15_fork_routed_to_replay_pass_0,
        test_p1_16_fail_fast_fork_stop_without_vgrp,
        test_p1_19_fork_unif_nz_and_alert_gate,
        test_vgrp_for_forks_and_min_round_ch20_preservation,
    )
    from tests._fix4_stage2c_tpu_riichi_penalty_and_prism import (
        test_fork_prism_regime_splits_forces_call_riichi_kan,
        test_riichi_penalty_zero_sum_actor_only,
    )
    from tests._fix4_stage2c_tpu_strag_rotation_and_pfsp import (
        test_adaptive_pfsp_shrinkage_floor_relaxation_and_eviction,
        test_drain_gated_rotation_p2_new_05_and_pl120_telemetry,
        test_open_win_bonus_gating,
        test_strag_scatter_zero_clobber_math,
    )


__all__ = [
    "test_adaptive_pfsp_shrinkage_floor_relaxation_and_eviction",
    "test_drain_gated_rotation_p2_new_05_and_pl120_telemetry",
    "test_fork_prism_regime_splits_forces_call_riichi_kan",
    "test_open_win_bonus_gating",
    "test_p1_15_fork_routed_to_replay_pass_0",
    "test_p1_16_fail_fast_fork_stop_without_vgrp",
    "test_p1_19_fork_unif_nz_and_alert_gate",
    "test_riichi_penalty_zero_sum_actor_only",
    "test_strag_scatter_zero_clobber_math",
    "test_vgrp_for_forks_and_min_round_ch20_preservation",
]


def main() -> None:
    tests = [
        test_strag_scatter_zero_clobber_math,
        test_drain_gated_rotation_p2_new_05_and_pl120_telemetry,
        test_adaptive_pfsp_shrinkage_floor_relaxation_and_eviction,
        test_open_win_bonus_gating,
        test_vgrp_for_forks_and_min_round_ch20_preservation,
        test_p1_16_fail_fast_fork_stop_without_vgrp,
        test_p1_15_fork_routed_to_replay_pass_0,
        test_p1_19_fork_unif_nz_and_alert_gate,
        test_riichi_penalty_zero_sum_actor_only,
        test_fork_prism_regime_splits_forces_call_riichi_kan,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} FIX4 + STAGE2C TPU UNIT TESTS PASSED.", flush=True)


if __name__ == "__main__":
    main()
