"""Verification and multi-threaded throughput suite for v8_joint_dfa nanobind bindings.

Covers all three `_mahcu_tpu_ext` Report #5 scarcity-tilted 3-seat exact joint DFA entrypoints:
1. `scarcity_sample_3seat_batch`: exact tile conservation, exact `rc_o`, `0%` furiten across
   all four modes (`scarcity_seq`, `scarcity_imh`, `scarcity_imh_gibbs`, `scarcity_rej`), plus
   bit-exact deterministic parity between `num_threads=1` and `num_threads=4`.
2. `eval_3seat_pseudolikelihood_batch`: exact central finite-difference gradient parity
   (`max_abs_err < 1e-8`) across tenpai, bag, and genbutsu-constrained seats, plus multi-thread
   determinism and invalid-table handling.
3. `fast_exact_non_furiten_tenpai_batch`: exact 29.30 KiB 4+5 half-suit witness parity on
   Ryanmen `{3m, 6m}`, 4-copy dead wait (`1111234m 111p 111s`), Kokushi 13-wait, seam-crossing,
   Chiitoitsu-only, and open tenpai hands.
4. Multi-threaded throughput benchmark: `G=64` roots x `K=192` worlds = `12,288` conserved 3-seat
   worlds on `16` (and `18` when available) CPU threads, printing exact `ms/root` and `worlds/s`.
"""

from __future__ import annotations

try:
    from _joint_dfa_nb_besag_clifford_imh import test_besag_clifford_imh_batch
    from _joint_dfa_nb_defensive_mis_and_4cell import test_sample_defensive_mis_and_4cell_batch
    from _joint_dfa_nb_sample_worlds_batch import test_sample_joint_dfa_worlds_batch
    from _joint_dfa_nb_scarcity_pseudolikelihood_and_bench import (
        test_1_scarcity_sample_all_modes_and_mt_determinism,
        test_2_pseudolikelihood_exact_finite_diff_grad_parity,
        test_3_fast_exact_non_furiten_tenpai_batch_parity,
        test_4_multithreaded_throughput_benchmark,
    )
    from _joint_dfa_nb_self_consistency_and_drift_regression import (
        test_drift_w74_2_scarcity_seq_unified_a2_regression,
        test_w_true_self_consistency_and_mis_contract,
    )
except ModuleNotFoundError:
    from tests._joint_dfa_nb_besag_clifford_imh import test_besag_clifford_imh_batch
    from tests._joint_dfa_nb_defensive_mis_and_4cell import (
        test_sample_defensive_mis_and_4cell_batch,
    )
    from tests._joint_dfa_nb_sample_worlds_batch import test_sample_joint_dfa_worlds_batch
    from tests._joint_dfa_nb_scarcity_pseudolikelihood_and_bench import (
        test_1_scarcity_sample_all_modes_and_mt_determinism,
        test_2_pseudolikelihood_exact_finite_diff_grad_parity,
        test_3_fast_exact_non_furiten_tenpai_batch_parity,
        test_4_multithreaded_throughput_benchmark,
    )
    from tests._joint_dfa_nb_self_consistency_and_drift_regression import (
        test_drift_w74_2_scarcity_seq_unified_a2_regression,
        test_w_true_self_consistency_and_mis_contract,
    )


def main() -> int:
    test_1_scarcity_sample_all_modes_and_mt_determinism()
    test_2_pseudolikelihood_exact_finite_diff_grad_parity()
    test_3_fast_exact_non_furiten_tenpai_batch_parity()
    test_4_multithreaded_throughput_benchmark()
    test_sample_joint_dfa_worlds_batch()
    test_sample_defensive_mis_and_4cell_batch()
    test_w_true_self_consistency_and_mis_contract()
    test_drift_w74_2_scarcity_seq_unified_a2_regression()
    test_besag_clifford_imh_batch()
    print("ALL JOINT DFA NANOBIND TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
