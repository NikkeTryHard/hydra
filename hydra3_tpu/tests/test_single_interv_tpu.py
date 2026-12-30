"""Fast CPU unit tests for `hydra3_tpu/hydra3_tpu/single_interv.py` (Report #5 §§2-5).

Verifies Lean 4 Theorems 82-88, exact numerical parity with
`hydra3_v8/rl_report5_single_interv.py`, FP32 (`x64=False`) stress stability at
`k = 100` and `log pi_0 = -100`, all 4 semantic gates, Trust-Region clamping,
Reverse-KL Theorem 87 FD derivatives, and zero dot/MXU ops in lowered XLA HLO.
"""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._h3_si_boot import _REPO_ROOT, _TPU_PKG_ROOT
from tests._h3_si_common import (
    _SINGLE_INTERV_DIR,
    CAT_CALL_PASS,
    CAT_KAN_DECLINE,
    CAT_NONE,
    CAT_PUSH_RETREAT,
    CAT_RIICHI_DAMA,
    GATE_G0,
    GATE_G1,
    GATE_OUT,
    Any,
    RBGateSurrogateOut,
    SingleIntervConfig,
    TableExplorationState,
    _masked_lse_diff,
    ast,
    begin_rollout_segment,
    compute_balanced_gate_delta_hat,
    compute_rb_gate_surrogate,
    compute_segment_weights_and_rb_psi,
    detect_semantic_gates_dense_bk,
    init_table_exploration_state,
    jax,
    jnp,
    json,
    math,
    np,
    os,
    re,
    reset_completed_tables,
    sample_single_intervention_dense_bk,
    tempfile,
    v8_si,
)
from tests._single_interv_tpu_chunk_update_reset_and_warmup import (
    test_phase2b_chunk_update_and_concat_hlo_and_parity,
    test_reset_single_interv_state_and_seg_prefix_consistency,
    test_warmup_compile_single_interv_and_boot_kernels,
)
from tests._single_interv_tpu_guards_state_and_gate_detector import (
    _make_empty_batch,
    _probs_to_logp,
    _set_cand,
    test_no_hydra3_v8_import_and_config_guards,
    test_semantic_gate_detector_all_4_categories_and_edge_cases,
    test_state_lifecycle_and_cross_gen_segment_scan,
)
from tests._single_interv_tpu_league_anchor_cfg_compat import (
    test_validate_league_anchor_cfg_compat_retro_residual,
)
from tests._single_interv_tpu_nan_inf_and_zero_dot_hlo import (
    test_p0_nan_inf_sentinel_and_ftz_safety,
    test_zero_dot_mxu_ops_in_lowered_hlo,
)
from tests._single_interv_tpu_parity_mc_and_fp32_stress import (
    test_exact_parity_vs_hydra3_v8_multi_step,
    test_fp32_stress_k100_and_logp_minus100,
    test_monte_carlo_unbiasedness_ess_and_rb_thm82_85,
)
from tests._single_interv_tpu_rb_gate_surrogate_fd import (
    test_rb_gate_surrogate_thm87_fd_and_tr_clamp,
)
from tests._single_interv_tpu_rl_loss_external_weights_gate import (
    test_rl_loss_single_interv_external_weights_and_rb_gate,
)
from tests._single_interv_tpu_trainer_e2e_pipelined import (
    test_trainer_e2e_single_interv_pipelined_parity_and_bounds,
)

__all__ = [
    "CAT_CALL_PASS",
    "CAT_KAN_DECLINE",
    "CAT_NONE",
    "CAT_PUSH_RETREAT",
    "CAT_RIICHI_DAMA",
    "GATE_G0",
    "GATE_G1",
    "GATE_OUT",
    "_REPO_ROOT",
    "_SINGLE_INTERV_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "RBGateSurrogateOut",
    "SingleIntervConfig",
    "TableExplorationState",
    "_make_empty_batch",
    "_masked_lse_diff",
    "_probs_to_logp",
    "_set_cand",
    "ast",
    "begin_rollout_segment",
    "compute_balanced_gate_delta_hat",
    "compute_rb_gate_surrogate",
    "compute_segment_weights_and_rb_psi",
    "detect_semantic_gates_dense_bk",
    "init_table_exploration_state",
    "jax",
    "jnp",
    "json",
    "main",
    "math",
    "np",
    "os",
    "re",
    "reset_completed_tables",
    "sample_single_intervention_dense_bk",
    "sys",
    "tempfile",
    "test_exact_parity_vs_hydra3_v8_multi_step",
    "test_fp32_stress_k100_and_logp_minus100",
    "test_monte_carlo_unbiasedness_ess_and_rb_thm82_85",
    "test_no_hydra3_v8_import_and_config_guards",
    "test_p0_nan_inf_sentinel_and_ftz_safety",
    "test_phase2b_chunk_update_and_concat_hlo_and_parity",
    "test_rb_gate_surrogate_thm87_fd_and_tr_clamp",
    "test_reset_single_interv_state_and_seg_prefix_consistency",
    "test_rl_loss_single_interv_external_weights_and_rb_gate",
    "test_semantic_gate_detector_all_4_categories_and_edge_cases",
    "test_state_lifecycle_and_cross_gen_segment_scan",
    "test_trainer_e2e_single_interv_pipelined_parity_and_bounds",
    "test_validate_league_anchor_cfg_compat_retro_residual",
    "test_warmup_compile_single_interv_and_boot_kernels",
    "test_zero_dot_mxu_ops_in_lowered_hlo",
    "v8_si",
]


def main() -> int:
    tests = [
        test_no_hydra3_v8_import_and_config_guards,
        test_state_lifecycle_and_cross_gen_segment_scan,
        test_semantic_gate_detector_all_4_categories_and_edge_cases,
        test_exact_parity_vs_hydra3_v8_multi_step,
        test_monte_carlo_unbiasedness_ess_and_rb_thm82_85,
        test_fp32_stress_k100_and_logp_minus100,
        test_rb_gate_surrogate_thm87_fd_and_tr_clamp,
        test_p0_nan_inf_sentinel_and_ftz_safety,
        test_zero_dot_mxu_ops_in_lowered_hlo,
        test_rl_loss_single_interv_external_weights_and_rb_gate,
        test_trainer_e2e_single_interv_pipelined_parity_and_bounds,
        test_phase2b_chunk_update_and_concat_hlo_and_parity,
        test_reset_single_interv_state_and_seg_prefix_consistency,
        test_warmup_compile_single_interv_and_boot_kernels,
        test_validate_league_anchor_cfg_compat_retro_residual,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} SINGLE-INTERVENTION TPU UNIT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
