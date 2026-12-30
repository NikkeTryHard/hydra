"""Design-C 2-Stage Mega-Batched TPU Search Evaluator CLI (Phase 4C / P1-25).

Thin compatibility entrypoint forwarding to `hydra3_v8.eval_search`, preserving
the loop KL floor term `pi_k * (lp_k - lp_km1)` and all historical symbols.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
_TPU_PKG_ROOT = str(Path(__file__).resolve().parents[1])
for _path in (_REPO_ROOT, _TPU_PKG_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

_pkg = importlib.import_module("hydra3_v8.eval_search")
for _name in _pkg.__all__:
    globals()[_name] = getattr(_pkg, _name)
__all__ = list(_pkg.__all__)

_EVAL_SEARCH_CLI_SURFACE = True


def main(argv: list[str] | None = None) -> int:
    args = _pkg.build_arg_parser().parse_args(argv)
    if args.clearml_log and not args.json_out:
        raise ValueError("--clearml-log requires --json-out <path>")

    from hydra3_tpu.runtime_env import configure_tpu_runtime_env, configure_xla_cache_env

    configure_tpu_runtime_env(argv, default_scoped_vmem_kib=int(args.scoped_vmem_kib))
    configure_xla_cache_env()

    from hydra3_v8.eval_search.runner_offline import run_offline

    return run_offline(
        args,
        script_file=__file__,
        evaluate_search_tpu=_pkg.evaluate_search_tpu,
        print_search_summary=_pkg._print_search_summary,
    )


if __name__ == "__main__":
    raise SystemExit(main())
