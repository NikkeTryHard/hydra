"""Native TPU External Eval Parity & E2E Test Suite (ADR-V72-054).

Verifies all 4 canonical external evaluation stacks natively on CPU (`JAX_PLATFORMS=cpu`)
and optionally against live RTX 5070 CUDA silicon (`--cuda-parity`):
1. Exact weight loading & forward sanity of `mortal_net` (+ `mortal_b54_pallas` with
   `interpret=True` race detection), `epsilon_net`, and `hydra711_net` on real weights
   with clean synthetic fallback when weights are absent.
2. Exact 128-quad bidirectional AIVAT ridge statistics & ClearML JSON schema acceptance.
3. End-to-end 2-cohort ping/pong `evaluate_ext_tpu(...)` via `_mahcu_tpu_ext.ExtEvalPool`
   (`games=16`, `batch_per_cohort=4`, `num_cohorts=2`, `bidirectional=True`,
   `use_aivat=True`, `seed=91000`) against all 4 opponent types (`mortal0308`,
   `epsilon760`, `v71`, `v72`), proving completion, simplex conservation, finite AIVAT and
   combat telemetry, ClearML dry-run acceptance, and bit-exact repeatability.
4. `--cuda-parity` mode: direct `hydra3_ext_parity_tool` net parity (`mortal-net` FP32,
   `epsilon-net` FP32) and full E2E `hydra3 eval-v72` vs `evaluate_ext_tpu` parity across
   all 4 opponents on identical `seed=91000`, `games=16`, `bidirectional=True`, `use_aivat=True`.
"""

from __future__ import annotations

try:
    from _ext_tpu_parity_common import (
        Sequence,
        time,
    )
    from _ext_tpu_parity_cpu_and_stats_tests import (
        test_aivat_and_clearml_stats_unit,
        test_e2e_ext_eval_all_opponents_cpu,
        test_epsilon_net_cpu,
        test_hydra711_net_cpu,
        test_mortal_net_and_pallas_cpu,
    )
    from _ext_tpu_parity_cuda_suite_cli import (
        _parse_args,
        run_cuda_parity_suite,
    )
    from _ext_tpu_parity_e2e_eval_and_invariants import _run_e2e_ext_eval_all_opponents_cpu
    from _ext_tpu_parity_net_cpu_runners import (
        _run_epsilon_net_cpu,
        _run_hydra711_net_cpu,
        _run_mortal_net_and_pallas_cpu,
    )
except ModuleNotFoundError:
    from tests._ext_tpu_parity_common import (
        Sequence,
        time,
    )
    from tests._ext_tpu_parity_cpu_and_stats_tests import (
        test_aivat_and_clearml_stats_unit,
        test_e2e_ext_eval_all_opponents_cpu,
        test_epsilon_net_cpu,
        test_hydra711_net_cpu,
        test_mortal_net_and_pallas_cpu,
    )
    from tests._ext_tpu_parity_cuda_suite_cli import (
        _parse_args,
        run_cuda_parity_suite,
    )
    from tests._ext_tpu_parity_e2e_eval_and_invariants import _run_e2e_ext_eval_all_opponents_cpu
    from tests._ext_tpu_parity_net_cpu_runners import (
        _run_epsilon_net_cpu,
        _run_hydra711_net_cpu,
        _run_mortal_net_and_pallas_cpu,
    )


__all__ = [
    "test_aivat_and_clearml_stats_unit",
    "test_e2e_ext_eval_all_opponents_cpu",
    "test_epsilon_net_cpu",
    "test_hydra711_net_cpu",
    "test_mortal_net_and_pallas_cpu",
]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    t_all = time.perf_counter()

    if not args.cuda_only:
        _run_mortal_net_and_pallas_cpu(args.mortal_ckpt, full_pallas=args.full_mortal_pallas)
        _run_epsilon_net_cpu(args.epsilon_ckpt)
        _run_hydra711_net_cpu(args.v71_ckpt)
        test_aivat_and_clearml_stats_unit()
        repeat_opps = (
            ("mortal0308", "epsilon760", "v71", "v72") if args.repeat_all else ("epsilon760", "v72")
        )
        _run_e2e_ext_eval_all_opponents_cpu(
            games=args.games,
            batch_per_cohort=args.batch_per_cohort,
            seed=args.seed,
            cand_ckpt=args.cand_ckpt,
            mortal_ckpt=args.mortal_ckpt,
            epsilon_ckpt=args.epsilon_ckpt,
            v71_ckpt=args.v71_ckpt,
            v72_opp_ckpt=args.v72_opp_ckpt,
            repeat_opps=repeat_opps,
        )

    if args.cuda_parity or args.cuda_only:
        run_cuda_parity_suite(
            cuda_bin=args.cuda_bin,
            parity_tool=args.parity_tool,
            gpu=args.gpu,
            games=args.games,
            batch_per_cohort=args.batch_per_cohort,
            seed=args.seed,
            cand_ckpt=args.cand_ckpt,
            mortal_ckpt=args.mortal_ckpt,
            epsilon_ckpt=args.epsilon_ckpt,
            v71_ckpt=args.v71_ckpt,
            v72_opp_ckpt=args.v72_opp_ckpt,
            strict_exact=args.strict_exact,
        )

    print(f"ALL EXT TPU PARITY TESTS PASSED! ({time.perf_counter() - t_all:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
