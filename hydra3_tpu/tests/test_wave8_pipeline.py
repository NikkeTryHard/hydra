"""Wave-8 Slice C Integration, Parity, Race-Detection, Parallel-Warmup & Offline TPU v6e Audit.

Verifies every Slice C integration deliverable strictly on CPU (`JAX_PLATFORMS=cpu`, zero GPU):
1. `dispatch.py`: Wave-8 Option-A VMEM EditScorer default in `tier2` + `HYDRA3_TPU_LEGACY_EDIT_SC=1` fallback.
2. `model.py`: Raw `u16` bitcast + `[B, 39, 128]` wire + `desc_bk [B, 32, 16]` parity.
3. `trainer.py` hoisted `stack_backbone_weights_stage01`/`unstack_backbone_dweights_stage01` + unified
   `lax.fori_loop` Replay+G1-TV + co-accumulated `_fork_grad_fn` gradient & optimizer update parity on
   `14m` `tier2` (`interpret=True`, `detect_races=True`).
4. `eval_tpu.py` Wave-8 host AVX-512 `pack_partitioned_step` + 2-cohort ping-pong + `edit_scorer_vmem`:
   100% action & `arena_pl120` parity vs unpartitioned reference on real C++ `MahCuTpuPool`.
5. 2-Cohort Ping-Pong CRN Forks (`aux cohorts 2 & 3`) + vectorized root selection exact parity vs 1-cohort.
6. End-to-end `Hydra3TpuTrainer.run_generation` (real C++ `MahCuTpuPool`, League + Replay + 1x/gen G1-TV
   + 2-cohort CRN Forks + `tier2` `interpret=True` `detect_races=True` + `warmup_compile` 0-recompile proof).
7. Offline TPU `v6e` (`TPU v6 lite`) StableHLO audit of production `14m` (`B_micro=2048, B_hero=432,
   B_opp=180, B_act=1536, P=256`): 0 `searchsorted` while loops, 0 `edit_scorer_sc` gathers/scatters,
   EXACTLY 1 `backbone_vert_train` call site in `critic_mb_step_fn` (not 2 or 3!), 0 dead `_full_eval`
   `lax.cond` in league rollout / eval, and compact StableHLO IR size table.

Run strictly with:
    PYTHONPATH=/home/cachybtw/tmp/build_mahcu_tpu_w8a:/home/cachybtw/dev/hydra3/hydra3_tpu \
        JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 -u hydra3_tpu/tests/test_wave8_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._h3_w8p_boot import _REPO_ROOT, _TPU_PKG_ROOT
from tests._h3_w8p_common import (
    _TABLES_DIR,
    PUBLIC_WIRE_WIDTH,
    Any,
    BootRawPacket,
    CriticReplayGroup,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    PartitionedLeagueStep,
    StepOutcome,
    V72ModelConfig,
    V72RlConfig,
    _f32,
    _get_dual_greedy_step_full_fn,
    _get_dual_greedy_step_part_fn,
    actor_minibatch_loss,
    compact_partition_sizes,
    evaluate_h2h_tpu,
    export,
    forward_model,
    init_model_params,
    init_opt_state,
    jax,
    jax_mesh,
    jnp,
    lax,
    make_initial_train_state,
    make_kernel_ops,
    mext,
    np,
    optimizer_step,
    os,
    payoff_vector,
    privq_fork_pair_loss,
    privq_minibatch_loss,
    privq_tv_loss,
)
from tests._wave8_pipeline_dispatch_vmem_and_pad128 import (
    _max_abs,
    _rel,
    test_dispatch_vmem_default_and_legacy_fallback,
    test_model_pad128_u16_and_desc_bk_parity,
)
from tests._wave8_pipeline_eval_h2h_and_trainer_tier2 import (
    test_2cohort_vs_1cohort_crn_fork_parity,
    test_end_to_end_trainer_tier2_and_warmup_zero_recompile,
    test_eval_h2h_host_partition_and_2cohort_parity,
)
from tests._wave8_pipeline_hoisted_actor_critic_tv import (
    test_hoisted_actor_critic_and_unified_tv_parity,
)
from tests._wave8_pipeline_stablehlo_audit import test_offline_tpu_v6e_stablehlo_audit

__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_REPO_ROOT",
    "_TABLES_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "BootRawPacket",
    "CriticReplayGroup",
    "Hydra3TpuTrainer",
    "PackedRolloutGroup",
    "PartitionedLeagueStep",
    "Path",
    "StepOutcome",
    "V72ModelConfig",
    "V72RlConfig",
    "_f32",
    "_get_dual_greedy_step_full_fn",
    "_get_dual_greedy_step_part_fn",
    "_max_abs",
    "_rel",
    "actor_minibatch_loss",
    "compact_partition_sizes",
    "evaluate_h2h_tpu",
    "export",
    "forward_model",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "make_initial_train_state",
    "make_kernel_ops",
    "mext",
    "np",
    "optimizer_step",
    "os",
    "payoff_vector",
    "privq_fork_pair_loss",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "sys",
    "test_2cohort_vs_1cohort_crn_fork_parity",
    "test_dispatch_vmem_default_and_legacy_fallback",
    "test_end_to_end_trainer_tier2_and_warmup_zero_recompile",
    "test_eval_h2h_host_partition_and_2cohort_parity",
    "test_hoisted_actor_critic_and_unified_tv_parity",
    "test_model_pad128_u16_and_desc_bk_parity",
    "test_offline_tpu_v6e_stablehlo_audit",
]


if __name__ == "__main__":
    test_dispatch_vmem_default_and_legacy_fallback()
    test_model_pad128_u16_and_desc_bk_parity()
    test_hoisted_actor_critic_and_unified_tv_parity()
    test_eval_h2h_host_partition_and_2cohort_parity()
    test_2cohort_vs_1cohort_crn_fork_parity()
    test_end_to_end_trainer_tier2_and_warmup_zero_recompile()
    test_offline_tpu_v6e_stablehlo_audit()
    print("\nALL WAVE-8 SLICE C PIPELINE & TPU V6E STABLEHLO TESTS PASSED!")
