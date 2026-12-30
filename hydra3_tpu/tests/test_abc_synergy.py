"""Fast CPU-only unit tests for Wave-4 ABC-1b (Q_pub_rank4) and VR-3 DrawCV-37 on TPU.

Covers:
1. ABC-1b parameter specs, zero-init, Region-B AdamW placement, and PrivQ isolation.
2. ABC-1b exact 0.0 action_logits diff at zero-init, skip_q_pub_head=True no-op, and
   multi-utility per-sample u4 safety (never overwrites Actor logits).
3. ABC-1b exact forward + jax.grad parity between pure-JAX `edit_scorer_forward`,
   `_pack_w_head_8`, and `edit_scorer_all_k_vmem` (with zero-double-softcap CandDirect proof!).
4. Safetensors save/load (roundtrip, zero-init/fan-in upgrade, eval drop) and `eval_tpu`
   train-only auxiliary drop compatibility for both ABC-1b and DrawCV-37.
5. DrawCV-37 exact 0.0 zero-init output, non-zero step-0 w_out gradient, exact 0.0
   stop_gradient w.r.t. enc_priv and chosen_sc_mid_act, unpacked vs packed enc_sb parity,
   and exact S3-C 6-suit permutation equivariance across all 34 faces + 3 red-5s (34..36).
"""

from __future__ import annotations

try:
    from _abc_synergy_actor_pack_and_safetensors import (
        test_abc1b_and_draw_cv37_safetensors_io_and_eval_tpu_drop,
        test_abc1b_pack_w_head_8_and_cand_direct_zero_double_softcap,
    )
    from _abc_synergy_common import time
    from _abc_synergy_draw_cv37_init_equivariance import (
        test_draw_cv37_s3c_equivariance_all_6_perms,
        test_draw_cv37_zero_init_stop_gradient_and_extract_mid_act,
    )
    from _abc_synergy_qpub_init_region_beta import (
        test_abc1b_param_specs_init_and_region_b,
        test_abc1b_zero_init_identity_and_skip_q_pub_head,
    )
except ModuleNotFoundError:
    from tests._abc_synergy_actor_pack_and_safetensors import (
        test_abc1b_and_draw_cv37_safetensors_io_and_eval_tpu_drop,
        test_abc1b_pack_w_head_8_and_cand_direct_zero_double_softcap,
    )
    from tests._abc_synergy_common import time
    from tests._abc_synergy_draw_cv37_init_equivariance import (
        test_draw_cv37_s3c_equivariance_all_6_perms,
        test_draw_cv37_zero_init_stop_gradient_and_extract_mid_act,
    )
    from tests._abc_synergy_qpub_init_region_beta import (
        test_abc1b_param_specs_init_and_region_b,
        test_abc1b_zero_init_identity_and_skip_q_pub_head,
    )


def main() -> None:
    tests = [
        test_abc1b_param_specs_init_and_region_b,
        test_abc1b_zero_init_identity_and_skip_q_pub_head,
        test_abc1b_pack_w_head_8_and_cand_direct_zero_double_softcap,
        test_abc1b_and_draw_cv37_safetensors_io_and_eval_tpu_drop,
        test_draw_cv37_zero_init_stop_gradient_and_extract_mid_act,
        test_draw_cv37_s3c_equivariance_all_6_perms,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
    print(
        f"ALL {len(tests)}/{len(tests)} ABC-1b + DrawCV-37 CPU tests PASSED "
        f"in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
