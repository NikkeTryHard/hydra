"""CLI entrypoint for the Multi-Eval Continuous Refill Queue."""

from __future__ import annotations

import argparse
import sys

from hydra3_v8.eval_queue.refill_loop import run_eval_queue
from hydra3_v8.eval_queue.spec import load_jobs_json
from hydra3_v8.search_v8_tpu import (
    V8SearchConfig,
    _normalize_negative_csv_argv,
    build_arg_parser,
)


def build_queue_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser extending `search_v8_tpu.build_arg_parser` with queue options."""
    ap = build_arg_parser()
    ap.description = "Hydra3 v8 Multi-Eval Continuous Refill Queue (Option A2) on TPU v6e-1."
    for act in ap._actions:
        if act.dest == "opp_ckpt":
            act.required = False
            act.default = "__queue__"
    ap.add_argument("--jobs-json", required=True, help="JSON file defining queued EvalJobSpecs.")
    ap.add_argument(
        "--watermark", type=int, default=1536, help="Admit next cohort when n_alive <= watermark."
    )
    ap.add_argument("--max-ticks", type=int, default=0, help="Hard tick cap (0=auto-scale).")
    ap.add_argument("--summary-out", default="", help="Optional combined queue summary JSON path.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ns = build_queue_arg_parser().parse_args(
        _normalize_negative_csv_argv(sys.argv[1:] if argv is None else argv)
    )
    d = vars(ns)
    jobs_json, watermark, max_ticks, summary_out = (
        str(d.pop("jobs_json")),
        int(d.pop("watermark")),
        int(d.pop("max_ticks")),
        str(d.pop("summary_out")),
    )
    base_cfg = V8SearchConfig(**d)
    results = run_eval_queue(
        base_cfg, load_jobs_json(jobs_json, base_cfg), watermark=watermark, max_ticks=max_ticks
    )
    if summary_out:
        from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

        atomic_write_json(summary_out, {"jobs": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
