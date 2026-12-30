from __future__ import annotations

try:
    from _v80b_per_tile_readout_action_bijection_and_vjp import (
        test_exhaustive_125_action_bijection,
        test_per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask,
    )
    from _v80b_per_tile_readout_cli_bootstrap import test_cli_parsing_and_bootstrap_with_bc
    from _v80b_per_tile_readout_common import time
    from _v80b_per_tile_readout_safetensors_s3_and_compat import (
        test_backward_compat_edit_scorer_and_privq,
        test_s3_equivariance_6_perms_per_tile,
        test_safetensors_metadata_infer_and_eval_infer_roundtrip,
    )
except ModuleNotFoundError:
    from tests._v80b_per_tile_readout_action_bijection_and_vjp import (
        test_exhaustive_125_action_bijection,
        test_per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask,
    )
    from tests._v80b_per_tile_readout_cli_bootstrap import test_cli_parsing_and_bootstrap_with_bc
    from tests._v80b_per_tile_readout_common import time
    from tests._v80b_per_tile_readout_safetensors_s3_and_compat import (
        test_backward_compat_edit_scorer_and_privq,
        test_s3_equivariance_6_perms_per_tile,
        test_safetensors_metadata_infer_and_eval_infer_roundtrip,
    )


__all__ = [
    "test_backward_compat_edit_scorer_and_privq",
    "test_cli_parsing_and_bootstrap_with_bc",
    "test_exhaustive_125_action_bijection",
    "test_per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask",
    "test_s3_equivariance_6_perms_per_tile",
    "test_safetensors_metadata_infer_and_eval_infer_roundtrip",
]


def main() -> int:
    tests = [
        ("exhaustive_125_action_bijection", test_exhaustive_125_action_bijection),
        (
            "per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask",
            test_per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask,
        ),
        (
            "safetensors_metadata_infer_and_eval_infer_roundtrip",
            test_safetensors_metadata_infer_and_eval_infer_roundtrip,
        ),
        ("s3_equivariance_6_perms_per_tile", test_s3_equivariance_6_perms_per_tile),
        ("backward_compat_edit_scorer_and_privq", test_backward_compat_edit_scorer_and_privq),
        ("cli_parsing_and_bootstrap_with_bc", test_cli_parsing_and_bootstrap_with_bc),
    ]
    t0 = time.perf_counter()
    for name, fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {name} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(
        f"ALL {len(tests)} v8.0b per-tile readout tests PASSED in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
