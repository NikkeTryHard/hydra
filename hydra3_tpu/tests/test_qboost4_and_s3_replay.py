"""Standalone CPU unit tests for Frontier Wave 2 TPU unlocks:
1. `enable_qboost_4seat` Part 2: 4-seat Turn-by-Turn Expected-SARSA(lambda) GAE parity,
   Monte Carlo zero-bias + strict variance reduction, `RolloutInferParams` preservation,
   and `Hydra3TpuTrainer` rollout sweep + CLI unlock.
2. `Option S3-B` (`--s3-privq-replay`): Multi-view online S_3 suit symmetry on PrivQ
   training & replay passes across `wire_version=7` (`tok_ext_u16`, `chosen_cand_feat_bf16`).
"""

from __future__ import annotations

try:
    from _qboost4_s3_replay_gae_cuda_and_mc_variance import (
        test_compute_semimdp_gae_cuda_parity,
        test_monte_carlo_zero_bias_and_variance_reduction,
    )
    from _qboost4_s3_replay_trainer_wire_v7 import test_trainer_qboost4_and_s3_replay_wire_v7
except ModuleNotFoundError:
    from tests._qboost4_s3_replay_gae_cuda_and_mc_variance import (
        test_compute_semimdp_gae_cuda_parity,
        test_monte_carlo_zero_bias_and_variance_reduction,
    )
    from tests._qboost4_s3_replay_trainer_wire_v7 import test_trainer_qboost4_and_s3_replay_wire_v7


def main() -> int:
    test_compute_semimdp_gae_cuda_parity()
    test_monte_carlo_zero_bias_and_variance_reduction()
    test_trainer_qboost4_and_s3_replay_wire_v7()
    print("ALL 3/3 qboost4 + s3_privq_replay tests PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
