from __future__ import annotations

try:
    from _wave145_trainer_packed_common import time
    from _wave145_trainer_packed_config_pool_and_raw1_slices import (
        test_config_and_pool_validation,
        test_helper_readers_0ulp_parity,
        test_raw1_split_bounds_and_lean_slices_packed,
    )
    from _wave145_trainer_packed_cpp_tv_host_ring_bridge import (
        test_packed_cpp_tv_host_ring_bridge_parity,
    )
    from _wave145_trainer_packed_dense_forward_and_mb_step import (
        test_forward_and_actor_critic_mb_step_parity,
    )
    from _wave145_trainer_packed_live_mahcu_pool_cross_track import (
        test_live_mahcu_tpu_pool_cross_track_parity,
    )
except ModuleNotFoundError:
    from tests._wave145_trainer_packed_common import time
    from tests._wave145_trainer_packed_config_pool_and_raw1_slices import (
        test_config_and_pool_validation,
        test_helper_readers_0ulp_parity,
        test_raw1_split_bounds_and_lean_slices_packed,
    )
    from tests._wave145_trainer_packed_cpp_tv_host_ring_bridge import (
        test_packed_cpp_tv_host_ring_bridge_parity,
    )
    from tests._wave145_trainer_packed_dense_forward_and_mb_step import (
        test_forward_and_actor_critic_mb_step_parity,
    )
    from tests._wave145_trainer_packed_live_mahcu_pool_cross_track import (
        test_live_mahcu_tpu_pool_cross_track_parity,
    )


__all__ = [
    "test_config_and_pool_validation",
    "test_forward_and_actor_critic_mb_step_parity",
    "test_helper_readers_0ulp_parity",
    "test_live_mahcu_tpu_pool_cross_track_parity",
    "test_packed_cpp_tv_host_ring_bridge_parity",
    "test_raw1_split_bounds_and_lean_slices_packed",
]


def main() -> None:
    t0 = time.perf_counter()
    test_config_and_pool_validation()
    print("[PASS] test_config_and_pool_validation")
    test_raw1_split_bounds_and_lean_slices_packed()
    print("[PASS] test_raw1_split_bounds_and_lean_slices_packed (v6 & v8)")
    test_helper_readers_0ulp_parity()
    print(
        "[PASS] test_helper_readers_0ulp_parity (stamp_delta_u4, OTB, CertTop, q_beh, single_interv)"
    )
    test_forward_and_actor_critic_mb_step_parity()
    print(
        "[PASS] test_forward_and_actor_critic_mb_step_parity (forward, raw1, actor/critic mb_step, S3, TV)"
    )
    test_live_mahcu_tpu_pool_cross_track_parity()
    print(
        "[PASS] test_live_mahcu_tpu_pool_cross_track_parity (live _mahcu_tpu_ext, pipe+lean+TV 0.000e+00)"
    )
    test_packed_cpp_tv_host_ring_bridge_parity()
    print(
        "[PASS] test_packed_cpp_tv_host_ring_bridge_parity (C++ packed TvHostRingBridge wv=6/8 + E2E + guards)"
    )
    print(f"[ALL PASS] test_wave145_trainer_packed completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
