"""Frontier Looped Transformer (v7.4) Vertical VMEM Parity, Gradcheck, RLTT & TPU MLIR Suite.

Verifies the locked Wave-2/Wave-3 Frontier Looped Transformer contract across:
  1. Pinned-Prelude LoopRes (`attnres_max_sources=4`, `pin_prelude_attnres=True`) slot tables,
     exact preset parameter counts (`5m_loop222`: 5,538,002; `w384_loop220`: 8,837,202;
     `5m_d8`: 6,979,730), `supports_vertical_vmem_backbone`, and `infer_model_cfg_from_ckpt`.
  2. Full Pallas Vertical VMEM (`interpret=True`, `detect_races=True`) forward + backward parity
     on `5m_loop222` (`4x2L`, `eff=8`, `untie_loop_norms=True`, `rec.loop_emb.1 != 0`) and
     `w384_loop220` (`3x2L`, `eff=6`) across `B in (16, 20)` including bit-exact rollout vs BVT,
     bit-exact flat vs hoisted `stack/unstack`, exact `_backbone_s01_keys(cfg)` coverage, and
     reference XLA grad parity on tied `layers.*`, `rec.exec.1.*`, `attnres.q.*`, `rec.loop_emb.1`,
     `final_norm.gamma`, and `d_res0`.
  3. True `with_rec_loops(K-1)` `enc_tap` readout across `backbone_vert_train`,
     `rollout_mega_6l`, and `backbone_forward` for BOTH `5m_loop222` (`C=2`) and
     `w384_loop220` (`C=0`) (plus `K_test=3` `tap_stage=2` matching `with_rec_loops(2)`),
     bit-exact flat==hoisted `enc_tap` parity, joint F+B gradient parity with
     `stop_grad_tap_tail=True`, and RLTT self-distillation gradient isolation (`0.0` grad to
     Coda, Coda/fin `attnres.q.*`, `final_norm.gamma`, `rec.loop_emb.1`, `rec.exec.1.*`,
     `scorer.*`; non-zero matching grad to Prelude & Loop0).
  4. `K_test=3` rollout extrapolation parity with zero missing keys, `core_muon_lr_mult=1/sqrt(2)`
     optimizer scaling (keeping `muon_wd` / `l2_init_wd` at `1.0x`), exact 6-permutation `S3`
     suit equivariance on `5m_loop222`, and `init_privq_from_actor` asymmetric safety guard.
  5. TPU Mosaic MLIR lowering (`jax.export`, `platforms=("tpu",)`, `interpret=False`) and
     explicit VMEM budget verification at production `B=2048` / `B=512` for `5m_loop222`,
     `w384_loop220`, and `5m_d8`.

Run with:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 hydra3_tpu/tests/test_v74_looped_vmem_parity.py
"""

from __future__ import annotations

try:
    from _v74_looped_vmem_ktest_muon_s3_and_mlir import (
        test_ktest_extrapolation_and_core_muon_lr_mult_and_s3,
        test_tpu_mlir_lowering_5m_loop222_w384_loop220_5m_d8,
    )
    from _v74_looped_vmem_parity_common import time
    from _v74_looped_vmem_presets_and_fwd_bwd_parity import (
        test_looped_vmem_fwd_bwd_parity_5m_loop222_and_w384_loop220,
        test_pinned_prelude_loopres_slots_and_presets,
    )
    from _v74_looped_vmem_zero_copy_tap_and_rltt import (
        test_looped_vmem_zero_copy_tap_stage_and_rltt_stop_grad,
    )
except ModuleNotFoundError:
    from tests._v74_looped_vmem_ktest_muon_s3_and_mlir import (
        test_ktest_extrapolation_and_core_muon_lr_mult_and_s3,
        test_tpu_mlir_lowering_5m_loop222_w384_loop220_5m_d8,
    )
    from tests._v74_looped_vmem_parity_common import time
    from tests._v74_looped_vmem_presets_and_fwd_bwd_parity import (
        test_looped_vmem_fwd_bwd_parity_5m_loop222_and_w384_loop220,
        test_pinned_prelude_loopres_slots_and_presets,
    )
    from tests._v74_looped_vmem_zero_copy_tap_and_rltt import (
        test_looped_vmem_zero_copy_tap_stage_and_rltt_stop_grad,
    )


def main() -> int:
    tests = (
        test_pinned_prelude_loopres_slots_and_presets,
        test_looped_vmem_fwd_bwd_parity_5m_loop222_and_w384_loop220,
        test_looped_vmem_zero_copy_tap_stage_and_rltt_stop_grad,
        test_ktest_extrapolation_and_core_muon_lr_mult_and_s3,
        test_tpu_mlir_lowering_5m_loop222_w384_loop220_5m_d8,
    )
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"OK: {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(
        f"\nALL {len(tests)}/{len(tests)} v7.4 Looped VMEM parity tests PASSED in {time.perf_counter() - t0:.2f}s!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
