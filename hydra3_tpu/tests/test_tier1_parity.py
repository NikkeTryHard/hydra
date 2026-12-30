"""Local CPU parity & mathematical verification suite for hydra3_tpu Tier-1.

Run strictly with JAX_PLATFORMS=cpu so local RTX 5070 GPU is never touched.
Verifies:
1. Exact 1:1 loading of real CUDA zero_rl_s1_14m checkpoints (13,689,218 Actor / 13,448,684 PrivQ at 128/144 wire).
2. Exact 39x39 graph edge histogram & Block-AttnRes source schedule.
3. Exact B1_CD1 log-Sinkhorn marginal conservation (<1e-5) + finite-diff check of 4x4 Schur VJP.
4. Exact analytical vs autodiff gradient parity for Coupled-Clipping DR/VRPO + DAPO + Reg.
5. Exact MuonV72 (Moonshot RMS scale, Polar Express 5, SimBaV2 L2 unit-sphere proj) & Cautious-AdamW.
6. Exact Semi-MDP 4-seat GAE & Q-Boosting + Commit-E critic warmup schedule.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from tests._h3_t1_common import (
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
    _b1_sinkhorn_fwd_impl,
    _cautious_adamw_tensor,
    actor_minibatch_loss,
    attnres_source_slots,
    b1_cd1_fused_kl_loss,
    build_edge_type_39x39,
    compute_semimdp_gae,
    count_params,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
    forward_model,
    generation_schedule,
    init_model_params,
    init_opt_state,
    jax,
    jnp,
    load_safetensors_params,
    muon_slice_map,
    np,
    optimizer_step,
    param_allows_wd,
    payoff_vector,
    sample_gumbel_actions_dense_bk,
    segment_log_softmax,
)
from tests._tier1_parity_edit_scorer_dense_chosen import test_edit_scorer_dense_and_chosen_parity
from tests._tier1_parity_graph_ckpt_vjp_and_schedules import (
    test_b1_schur_vjp_finite_diff,
    test_coupled_dr_vrpo_gradient_exactness,
    test_graph_and_attnres,
    test_muon_simbav2_and_schedules,
    test_real_cuda_checkpoint_load_and_forward,
    test_semimdp_gae_and_qboost,
)

__all__ = [
    "PRIV_WIRE_WIDTH",
    "PUBLIC_WIRE_WIDTH",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_b1_sinkhorn_fwd_impl",
    "_cautious_adamw_tensor",
    "actor_minibatch_loss",
    "attnres_source_slots",
    "b1_cd1_fused_kl_loss",
    "build_edge_type_39x39",
    "compute_semimdp_gae",
    "count_params",
    "edit_scorer_chosen_forward",
    "edit_scorer_forward",
    "forward_model",
    "generation_schedule",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "load_safetensors_params",
    "muon_slice_map",
    "np",
    "optimizer_step",
    "os",
    "param_allows_wd",
    "payoff_vector",
    "sample_gumbel_actions_dense_bk",
    "segment_log_softmax",
    "test_b1_schur_vjp_finite_diff",
    "test_coupled_dr_vrpo_gradient_exactness",
    "test_edit_scorer_dense_and_chosen_parity",
    "test_graph_and_attnres",
    "test_muon_simbav2_and_schedules",
    "test_real_cuda_checkpoint_load_and_forward",
    "test_semimdp_gae_and_qboost",
]


if __name__ == "__main__":
    test_graph_and_attnres()
    test_real_cuda_checkpoint_load_and_forward()
    test_b1_schur_vjp_finite_diff()
    test_coupled_dr_vrpo_gradient_exactness()
    test_muon_simbav2_and_schedules()
    test_semimdp_gae_and_qboost()
    test_edit_scorer_dense_and_chosen_parity()
    print("ALL HYDRA3_TPU TIER-1 PARITY TESTS PASSED!")
