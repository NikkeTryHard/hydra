"""CLI evaluation driver and optional ClearML result logging."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from hydra3_v8.eval_search.args import SearchEvalConfig


def run_offline(
    args: Any,
    *,
    script_file: str | Path,
    evaluate_search_tpu: Any,
    print_search_summary: Any,
) -> int:
    """Run search evaluation, print summary, and optionally post to ClearML."""
    cfg = SearchEvalConfig.from_namespace(args)
    summary = evaluate_search_tpu(cfg)
    print_search_summary(summary)
    if args.clearml_log:
        log_script = Path(script_file).resolve().parents[2] / "scripts" / "v72_clearml_eval_log.py"
        resolved_cand_arch = str(summary.get("cand_arch") or args.cand_arch)
        name = (
            args.clearml_name
            or f"tpu_search_{args.search_mode}_{resolved_cand_arch}_vs_{args.opp_type}_s{args.seed}"
        )
        cmd = [
            sys.executable,
            str(log_script),
            "--project",
            str(args.clearml_project),
            "--name",
            name,
            "--iter",
            str(int(args.clearml_iter)),
            "--tags",
            str(args.clearml_tags),
            str(args.json_out),
        ]
        subprocess.run(cmd, check=True)
    return 0
