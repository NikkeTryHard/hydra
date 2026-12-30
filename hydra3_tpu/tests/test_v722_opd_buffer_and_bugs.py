"""Fast CPU unit & tiny end-to-end tests for Hydra3 v7.2.2 Track C.

Covers:
1. Stage S3 `OpdShardBuffer`: 12-key `OpdShardWriter` compatibility, 50/50 override stratification,
   graceful `valid_row_mask` padding, `max_passes` retirement, `.tmp` skipping, hot-reload, and
   state export/restore.
2. `Algo-BUG-1`: unified 1-player per-kyoku Hero `style4` extraction, legacy metadata/resume
   sanitization, and `style4` stamping on all saved `actor.*.safetensors`.
3. `Algo-BUG-3`: PRISM `unif_mask` bypass, Regime-2 `dama_yaku_live_frac` (`col 112 >= 0.5`) gate,
   and Triangle K=3 `dama_is_k2` consistency.
4. `Algo-BUG-4`: exact physical deal-in seat tracking separating `hero_dealin_per_kyoku`
   (`~0.11-0.14`) from `table_ron_per_kyoku` (`~0.47-0.53`) and calibrated `_check_alerts`.
5. Stage S2 `q_beh_commit_floor` distribution builder (`sum == 1.0`, exact floors on Claim,
   Yaku-valid Dama, and CertBottom gates, exact no-op when `0.0`, opponent bypass).
6. CLI flag parsing for all S2/S3 knobs + tiny CPU end-to-end `Hydra3TpuTrainer.run_generation`
   verifying `ReadingTarget`, `PrivQ` TQL, `q_beh`, `dr_p_gate_p0`, and Buffer-OPD consumer
   (including `[0.25, 0.50]` RMS scaling and `opd_buf_kl_drift > 0.25` staleness skip).
"""

from __future__ import annotations

try:
    from _v722_opd_buffer_cli_and_tiny_trainer import (
        test_cli_flags_and_tiny_trainer_s2_s3_end_to_end,
    )
    from _v722_opd_buffer_lifecycle_and_algo_bugs import (
        test_algo_bug1_style4_unification_and_metadata,
        test_algo_bug3_prism_unif_bypass_yaku_gate_and_k3,
        test_algo_bug4_hero_dealin_and_alerts,
        test_opd_shard_buffer_lifecycle,
        test_opd_shard_buffer_max_ov_passes_and_state_compat,
        test_q_beh_commit_floor_builder,
    )
except ModuleNotFoundError:
    from tests._v722_opd_buffer_cli_and_tiny_trainer import (
        test_cli_flags_and_tiny_trainer_s2_s3_end_to_end,
    )
    from tests._v722_opd_buffer_lifecycle_and_algo_bugs import (
        test_algo_bug1_style4_unification_and_metadata,
        test_algo_bug3_prism_unif_bypass_yaku_gate_and_k3,
        test_algo_bug4_hero_dealin_and_alerts,
        test_opd_shard_buffer_lifecycle,
        test_opd_shard_buffer_max_ov_passes_and_state_compat,
        test_q_beh_commit_floor_builder,
    )


def main() -> None:
    tests = [
        test_opd_shard_buffer_lifecycle,
        test_opd_shard_buffer_max_ov_passes_and_state_compat,
        test_algo_bug1_style4_unification_and_metadata,
        test_algo_bug3_prism_unif_bypass_yaku_gate_and_k3,
        test_algo_bug4_hero_dealin_and_alerts,
        test_q_beh_commit_floor_builder,
        test_cli_flags_and_tiny_trainer_s2_s3_end_to_end,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} S2/S3 TRACK C TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
