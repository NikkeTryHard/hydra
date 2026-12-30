"""Fast CPU unit tests for Opt-In 4x4 Permanent Assignment-Family Critic (`--critic-assign4x4`)."""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._critic_assign4x4_birkhoff_gauge_and_config import (
    _central_fd_grad,
    _jit_assign_vmap_loss,
    _load_privq_calib_module,
    _load_train_tpu_v72_module,
    _make_tiny_cfg,
    test_a_doubly_stochastic_and_constant_sum,
    test_b_exact_parity_against_pl120_decomp,
    test_c_exact_9dof_gauge_invariance,
    test_d_gradient_fd_autodiff_soft_fallback_and_zero_rows,
    test_e_config_mutual_exclusion_and_safetensors_roundtrip,
)
from tests._critic_assign4x4_resume_lifecycle_and_search_calib import (
    test_i_p1_2_resume_new_stage_assign4x4_lifecycle,
    test_j_p2_a_privq_search_calib_assign4x4_loss,
)
from tests._critic_assign4x4_warmstart_guards_and_ds_tol import (
    test_f_warmstart_065_rescale_helper,
    test_g_zero_delta_regression_when_disabled,
    test_h_p1_1_double_where_nan_inf_guard_and_p2_c_ds_tol,
)
from tests._h3_ca4_boot import _REPO_ROOT, _TPU_PKG_ROOT
from tests._h3_ca4_common import (
    _CALIB_MOD_CACHE,
    _TRAIN_MOD_CACHE,
    HYDRA_ARENA_CONSTANT_SUM,
    HYDRA_ARENA_UTILITY,
    PRIV_EXTRA_COLS,
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    S4_PERM_MATRICES,
    SEQ_LEN,
    Any,
    V72ModelConfig,
    V72RlConfig,
    assignment4x4_perm24_and_marginals,
    assignment_cross_entropy_and_grad,
    assignment_perm24_probs,
    assignment_rank_marginals,
    count_params,
    critic_assign4x4_ce_loss,
    expected_param_specs,
    forward_model,
    importlib,
    infer_model_cfg_from_ckpt,
    init_model_params,
    jax,
    jnp,
    load_safetensors_metadata,
    load_safetensors_params,
    math,
    np,
    os,
    payoff_vector,
    privq_minibatch_loss,
    privq_tv_loss,
    project_assignment_gauge,
    rank4_soft_ce_loss,
    save_safetensors_params,
    st_safe_open,
    tempfile,
    value_head_forward,
    value_head_forward_sb,
)

__all__ = [
    "HYDRA_ARENA_CONSTANT_SUM",
    "HYDRA_ARENA_UTILITY",
    "PRIV_EXTRA_COLS",
    "PRIV_WIRE_WIDTH",
    "PUBLIC_WIRE_WIDTH",
    "S4_PERM_MATRICES",
    "SEQ_LEN",
    "_CALIB_MOD_CACHE",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "_TRAIN_MOD_CACHE",
    "Any",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_central_fd_grad",
    "_jit_assign_vmap_loss",
    "_load_privq_calib_module",
    "_load_train_tpu_v72_module",
    "_make_tiny_cfg",
    "assignment4x4_perm24_and_marginals",
    "assignment_cross_entropy_and_grad",
    "assignment_perm24_probs",
    "assignment_rank_marginals",
    "count_params",
    "critic_assign4x4_ce_loss",
    "expected_param_specs",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "jax",
    "jnp",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "main",
    "math",
    "np",
    "os",
    "payoff_vector",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "project_assignment_gauge",
    "rank4_soft_ce_loss",
    "save_safetensors_params",
    "st_safe_open",
    "sys",
    "tempfile",
    "test_a_doubly_stochastic_and_constant_sum",
    "test_b_exact_parity_against_pl120_decomp",
    "test_c_exact_9dof_gauge_invariance",
    "test_d_gradient_fd_autodiff_soft_fallback_and_zero_rows",
    "test_e_config_mutual_exclusion_and_safetensors_roundtrip",
    "test_f_warmstart_065_rescale_helper",
    "test_g_zero_delta_regression_when_disabled",
    "test_h_p1_1_double_where_nan_inf_guard_and_p2_c_ds_tol",
    "test_i_p1_2_resume_new_stage_assign4x4_lifecycle",
    "test_j_p2_a_privq_search_calib_assign4x4_loss",
    "value_head_forward",
    "value_head_forward_sb",
]


def main() -> None:
    test_a_doubly_stochastic_and_constant_sum()
    test_b_exact_parity_against_pl120_decomp()
    test_c_exact_9dof_gauge_invariance()
    test_d_gradient_fd_autodiff_soft_fallback_and_zero_rows()
    test_e_config_mutual_exclusion_and_safetensors_roundtrip()
    test_f_warmstart_065_rescale_helper()
    test_g_zero_delta_regression_when_disabled()
    test_h_p1_1_double_where_nan_inf_guard_and_p2_c_ds_tol()
    test_i_p1_2_resume_new_stage_assign4x4_lifecycle()
    test_j_p2_a_privq_search_calib_assign4x4_loss()
    print("ALL 10 test_critic_assign4x4 tests PASSED!")


if __name__ == "__main__":
    main()
