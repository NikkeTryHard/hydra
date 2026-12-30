"""End-to-end CPU unit tests & offline TPU v6e MLIR audit for wire_version=8 (v6_ext16).

Verifies the Python TPU stack integration against Wave-40A/42A's compiled `_mahcu_tpu_ext` ABI:
1. `V72ModelConfig.from_preset("5m_clean", wire_version=8)` properties, vertical VMEM support,
   exact `+4,096` (`256*16` `stem.w_ext`) parameter delta vs v6 (zero v7.3 scorer keys), and
   `TerminalVerifiedRing` / `opd_shard_specs` `wire_version=8` invariants (`max_events=72`).
2. Zero-init warm-start from a saved `wire_version=6` `5m_clean` checkpoint into `wire_version=8`
   (`strict=True`) with exact `0.0` step-0 logit, value, and belief deltas on live
   `_mahcu_tpu_ext.MahCuTpuPool(..., wire_version=8)` tensors containing non-zero `tok_ext_u16`,
   plus flat-slice unpacker checks (`max_events=72`, `has_ext=True`, `has_cf=False`).
3. Save & `infer_model_cfg_from_ckpt` round-trip proving `wire_version=8, max_events=72` is
   distinguished cleanly from `wire_version=7, max_events=96` (with and without metadata).
4. Non-zero `stem.w_ext` changes logits cleanly and preserves `S_3` 6-permutation suit
   equivariance (exact `0.0` on split-stem `_compute_stem_r0` and tight BF16 end-to-end parity
   across all 6 permutations on live `wire_version=8` tensors).
5. Offline TPU v6e (`TPU v6 lite`) `jax.export` MLIR lowering of `5m_clean` `wire_version=8`
   (`B=2048` train fwd+bwd and `B=512` rollout) succeeds cleanly with vertical VMEM kernels.
"""

from __future__ import annotations

try:
    from _wire_v8_ext16_config_warmstart_ckpt_and_equivariance import (
        test_1_config_params_and_buffers_v8,
        test_2_warmstart_v6_to_v8_exact_zero_delta_live_pool,
        test_3_save_and_infer_wire_v8_ckpt,
        test_4_nonzero_w_ext_and_s3_equivariance_v8,
    )
    from _wire_v8_ext16_offline_mlir_export import test_5_offline_tpu_v6e_mlir_export_v8
except ModuleNotFoundError:
    from tests._wire_v8_ext16_config_warmstart_ckpt_and_equivariance import (
        test_1_config_params_and_buffers_v8,
        test_2_warmstart_v6_to_v8_exact_zero_delta_live_pool,
        test_3_save_and_infer_wire_v8_ckpt,
        test_4_nonzero_w_ext_and_s3_equivariance_v8,
    )
    from tests._wire_v8_ext16_offline_mlir_export import test_5_offline_tpu_v6e_mlir_export_v8


def main() -> None:
    test_1_config_params_and_buffers_v8()
    test_2_warmstart_v6_to_v8_exact_zero_delta_live_pool()
    test_3_save_and_infer_wire_v8_ckpt()
    test_4_nonzero_w_ext_and_s3_equivariance_v8()
    test_5_offline_tpu_v6e_mlir_export_v8()
    print("ALL WIRE_VERSION=8 (v6_ext16) TESTS PASSED!")


if __name__ == "__main__":
    main()
