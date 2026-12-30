"""Unit tests for Breakthrough #4: Opt-In Retrospective Event Pooling (`retro_event_pool`).

Covers:
1. Exact `compute_next_info` edge cases vs ground-truth scalar oracle (single/multi-occurrence,
   `DiscTsumo`, `DoraReveal` excluded from Hero seat 0, `Riichi` skipping `t+1` paired discard,
   fallback to `lens[b] - 1` never `T - 1`, stale tail ignored, `lens == 0`).
2. Fwd + Bwd (all 10 Event-GRU parameter gradients) parity between fused Pallas
   `event_gru_fused_vmem(..., interpret=True, retro_event_pool=True)` and pure-JAX
   `model.event_gru_forward(..., retro_event_pool=True)`, plus bit-exact invariance on
   Seat tokens `34..37` & Match token `38` while single-occurrence Tile tokens differ.
3. Exact 6-permutation `S_3` suit-permutation equivariance (`permute_events_u32` + tied weights).
4. Offline `TPU v6 lite` Mosaic MLIR export & zero-extra-VMEM / zero-extra-HBM audit
   (`35.445 / 41.445 / 77.250 MiB` on `W=512, B=2048, T=96`).
5. Safetensors metadata round-trip, `infer_model_cfg_from_ckpt`, `0` extra params,
   CLI & resume arch-flag wiring in `train_bc_tpu_v72.py` & `train_tpu_v72.py`, and
   `retro_event_pool=False` bit-exact zero regression.
"""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._h3_ret_boot import _REPO_ROOT, _TPU_PKG_ROOT
from tests._h3_ret_common import (
    _EVENT_GRU_KEYS,
    _EVENT_GRU_RES_KEYS,
    _INFORMATIVE_KINDS,
    S3_NUM_PERMS,
    S3_TOKEN39_GATHER,
    SEQ_LEN,
    Any,
    V72ModelConfig,
    _rollout_to_eval_infer,
    _select_event_gru_fused_40_op,
    boot_val_infer_params_to_dict,
    compute_next_info,
    contextlib,
    count_params,
    egv,
    eval_infer_params_to_dict,
    event_gru_forward,
    event_gru_fused_vmem,
    expected_param_specs,
    forward_model,
    importlib,
    infer_model_cfg_from_ckpt,
    init_model_params,
    init_opt_state,
    io,
    jax,
    jax_export,
    jax_mesh,
    jnp,
    load_opt_state_safetensors,
    load_safetensors_metadata,
    load_safetensors_params,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
    make_stage1_privq_broadcast_fn,
    math,
    np,
    os,
    pack_boot_val_infer_params,
    pack_eval_infer_params,
    pack_rollout_infer_params,
    param_allows_wd,
    permute_events_u32,
    pl,
    project_s3_equiv_params,
    re,
    rollout_infer_params_to_dict,
    save_opt_state_safetensors,
    save_safetensors_params,
    st_safe_open,
    tempfile,
    time,
)
from tests._retro_event_pool_mosaic_vmem_and_safetensors import (
    _assert_clean_mosaic_mlir,
    _compute_vmem_mib,
    _export_and_audit_mosaic,
    _next_info_and_censor_oracle_np,
    test_offline_tpu_v6e_mosaic_export_and_vmem_budget,
    test_safetensors_metadata_cli_and_zero_regression,
)
from tests._retro_event_pool_next_info_and_parity import (
    _load_script_module,
    _make_eg_params,
    _make_random_events,
    _next_info_oracle_np,
    _pack_ev,
    _run_vmem_fwd_bwd_parity_for_t,
    _walk_pallas_calls,
    test_next_info_edge_cases,
    test_s3_equivariance_6_perms,
    test_vmem_fwd_bwd_parity_and_seat_match_invariance,
)
from tests._retro_event_pool_residual_step0_and_equivariance import (
    _make_eg_res_params,
    _run_vmem_res_parity_for_t,
    test_retro_residual_right_censor_edge_cases,
    test_retro_residual_s3_equivariance_6_perms,
    test_retro_residual_step0_exact_zero_delta,
)
from tests._retro_event_pool_residual_vmem_and_warmstart import (
    _audit_retro_res_mlir_and_vmem,
    test_retro_residual_safetensors_warmstart_wd_and_seams,
    test_retro_residual_vmem_fwd_bwd_parity_and_mlir,
)

__all__ = [
    "S3_NUM_PERMS",
    "S3_TOKEN39_GATHER",
    "SEQ_LEN",
    "_EVENT_GRU_KEYS",
    "_EVENT_GRU_RES_KEYS",
    "_INFORMATIVE_KINDS",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "V72ModelConfig",
    "_assert_clean_mosaic_mlir",
    "_audit_retro_res_mlir_and_vmem",
    "_compute_vmem_mib",
    "_export_and_audit_mosaic",
    "_load_script_module",
    "_make_eg_params",
    "_make_eg_res_params",
    "_make_random_events",
    "_next_info_and_censor_oracle_np",
    "_next_info_oracle_np",
    "_pack_ev",
    "_rollout_to_eval_infer",
    "_run_vmem_fwd_bwd_parity_for_t",
    "_run_vmem_res_parity_for_t",
    "_select_event_gru_fused_40_op",
    "_walk_pallas_calls",
    "boot_val_infer_params_to_dict",
    "compute_next_info",
    "contextlib",
    "count_params",
    "egv",
    "eval_infer_params_to_dict",
    "event_gru_forward",
    "event_gru_fused_vmem",
    "expected_param_specs",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "init_opt_state",
    "io",
    "jax",
    "jax_export",
    "jax_mesh",
    "jnp",
    "load_opt_state_safetensors",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "make_event_gru_fused_vmem_op",
    "make_event_gru_vmem_tb_op",
    "make_stage1_privq_broadcast_fn",
    "math",
    "np",
    "os",
    "pack_boot_val_infer_params",
    "pack_eval_infer_params",
    "pack_rollout_infer_params",
    "param_allows_wd",
    "permute_events_u32",
    "pl",
    "project_s3_equiv_params",
    "re",
    "rollout_infer_params_to_dict",
    "save_opt_state_safetensors",
    "save_safetensors_params",
    "st_safe_open",
    "sys",
    "tempfile",
    "test_next_info_edge_cases",
    "test_offline_tpu_v6e_mosaic_export_and_vmem_budget",
    "test_retro_residual_right_censor_edge_cases",
    "test_retro_residual_s3_equivariance_6_perms",
    "test_retro_residual_safetensors_warmstart_wd_and_seams",
    "test_retro_residual_step0_exact_zero_delta",
    "test_retro_residual_vmem_fwd_bwd_parity_and_mlir",
    "test_s3_equivariance_6_perms",
    "test_safetensors_metadata_cli_and_zero_regression",
    "test_vmem_fwd_bwd_parity_and_seat_match_invariance",
    "time",
]


if __name__ == "__main__":
    t_all = time.perf_counter()
    for _fn in (
        test_next_info_edge_cases,
        test_offline_tpu_v6e_mosaic_export_and_vmem_budget,
        test_safetensors_metadata_cli_and_zero_regression,
        test_s3_equivariance_6_perms,
        test_vmem_fwd_bwd_parity_and_seat_match_invariance,
        test_retro_residual_step0_exact_zero_delta,
        test_retro_residual_right_censor_edge_cases,
        test_retro_residual_s3_equivariance_6_perms,
        test_retro_residual_vmem_fwd_bwd_parity_and_mlir,
        test_retro_residual_safetensors_warmstart_wd_and_seams,
    ):
        t0 = time.perf_counter()
        _fn()
        print(f"[PASS] {_fn.__name__} ({time.perf_counter() - t0:.2f}s)", flush=True)
    print(f"ALL RETROSPECTIVE EVENT POOLING TESTS PASSED in {time.perf_counter() - t_all:.2f}s!")
