from __future__ import annotations

try:
    from _online_kickstarting_h711_common import time
    from _online_kickstarting_h711_trainer_trap_d_cutoff import (
        test_4_trainer_trap_d_cutoff_zero_calls_and_compaction_parity,
    )
    from _online_kickstarting_h711_wire_parity_loss_and_schedule import (
        test_1_trap_b_wire_v4_v7_bit_exact_parity,
        test_2_kickstart_loss_exact_grad_and_nan_edge_cases,
        test_3_schedule_kl_ema_suppression_and_trap_d,
    )
except ModuleNotFoundError:
    from tests._online_kickstarting_h711_common import time
    from tests._online_kickstarting_h711_trainer_trap_d_cutoff import (
        test_4_trainer_trap_d_cutoff_zero_calls_and_compaction_parity,
    )
    from tests._online_kickstarting_h711_wire_parity_loss_and_schedule import (
        test_1_trap_b_wire_v4_v7_bit_exact_parity,
        test_2_kickstart_loss_exact_grad_and_nan_edge_cases,
        test_3_schedule_kl_ema_suppression_and_trap_d,
    )


__all__ = [
    "test_1_trap_b_wire_v4_v7_bit_exact_parity",
    "test_2_kickstart_loss_exact_grad_and_nan_edge_cases",
    "test_3_schedule_kl_ema_suppression_and_trap_d",
    "test_4_trainer_trap_d_cutoff_zero_calls_and_compaction_parity",
]


def main() -> None:
    t_all = time.perf_counter()
    test_1_trap_b_wire_v4_v7_bit_exact_parity()
    test_2_kickstart_loss_exact_grad_and_nan_edge_cases()
    test_3_schedule_kl_ema_suppression_and_trap_d()
    test_4_trainer_trap_d_cutoff_zero_calls_and_compaction_parity()
    print(f"ALL ONLINE KICKSTARTING H711 TESTS PASSED in {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
