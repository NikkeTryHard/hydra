"""Command-line argument parser and main entrypoint for v8 search."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from typing import Any

from hydra3_v8._runtime import print_v8_summary
from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    VALID_PROPOSAL_MODES,
    VALID_RESAMPLERS,
)
from hydra3_v8.search.common import _VALID_OPP_TYPES, V8SearchConfig
from hydra3_v8.search.evaluate import evaluate_search_v8_tpu

_NEG_CSV_FLAGS: frozenset[str] = frozenset({"--dep-gamma", "--dep-phys-gamma"})
_NEG_NUM_PREFIX_RE = re.compile(r"^-[0-9.]")


def _normalize_negative_csv_argv(argv: Sequence[str] | None) -> list[str] | None:
    """Rewrite space-separated negative CSV values for `--dep-gamma`/`--dep-phys-gamma`."""
    if argv is None:
        return None
    raw = list(argv)
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        tok = raw[i]
        if tok == "--":
            out.extend(raw[i:])
            break
        if tok in _NEG_CSV_FLAGS and (i + 1) < n:
            nxt = raw[i + 1]
            if (
                nxt.startswith("-")
                and (not nxt.startswith("--"))
                and ("," in nxt or _NEG_NUM_PREFIX_RE.match(nxt) is not None)
            ):
                out.append(f"--dep-gamma={nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


class _V8ArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass normalizing space-separated negative `--dep-gamma` CSV args."""

    def parse_known_args(
        self,
        args: Sequence[str] | None = None,
        namespace: Any = None,
    ) -> tuple[Any, list[str]]:
        eff = sys.argv[1:] if args is None else args
        return super().parse_known_args(_normalize_negative_csv_argv(eff), namespace)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build strict zero-bloat CLI parser for Hydra3 v8 God-Equation search."""
    ap = _V8ArgumentParser(
        description="Hydra3 v8 Clean Minimal God-Equation Full-Kyoku CRN Search Evaluator."
    )
    ap.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--cand-ckpt", required=True)
    ap.add_argument("--rollout-ckpts", default="")
    ap.add_argument("--vgrp-ckpt", default="")
    ap.add_argument("--opp-type", default="mortal0308", choices=_VALID_OPP_TYPES)
    ap.add_argument("--opp-ckpt", required=True)
    ap.add_argument("--opp-fp32", action="store_true")
    ap.add_argument("--wire-version", type=int, default=6, choices=(6, 7, 8))
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--cohort-batch", type=int, default=None)
    ap.add_argument("--seed", type=int, default=91000)
    ap.add_argument("--k-worlds", type=int, default=64)
    ap.add_argument("--shortlist-m", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.025)
    ap.add_argument("--margin-thr", type=float, default=2.0)
    ap.add_argument("--threat-margin-thr", type=float, default=-1.0)
    ap.add_argument("--hard-gate-threat-only", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--hard-gate-b2-danger-thr", type=float, default=0.0)
    ap.add_argument(
        "--hard-gate-exclude-calm-hero-rc",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument("--inject-safe-shortlist", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--stratify-defensive", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument(
        "--collapse-red5-dominated", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument("--prior-kl-floor", type=float, default=0.0)
    ap.add_argument("--oorasu-4th-kl-guard", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--min-prior", type=float, default=0.01)
    ap.add_argument("--max-rollout-ply", type=int, default=256)
    ap.add_argument("--seq-halving", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--agari-certified", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sqmc-stage0", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--cube-compress", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--constructive-tenpai", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--proposal-mode", default="", choices=VALID_PROPOSAL_MODES)
    ap.add_argument("--resampler", default="", choices=VALID_RESAMPLERS)
    ap.add_argument("--use-residual-cv", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--lpl-calib-json", default="")
    ap.add_argument("--joint-dfa-mode", default="scarcity_imh", choices=VALID_JOINT_DFA_MODES)
    ap.add_argument("--adaptive-k", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--adaptive-alpha", type=float, default=0.05)
    ap.add_argument("--adaptive-k-min", type=int, default=32)
    ap.add_argument("--safebayes-eta", type=float, default=0.0)
    ap.add_argument("--safebayes-eps", type=float, default=1.0e-4)
    ap.add_argument("--safebayes-ess-floor", type=float, default=0.25)
    ap.add_argument("--infonce-ckpt", default="")
    ap.add_argument("--k-prop", type=int, default=192)
    ap.add_argument("--infonce-temp", type=float, default=1.0)
    ap.add_argument("--dep-gamma", "--dep-phys-gamma", dest="dep_phys_gamma", default="")
    ap.add_argument("--bernoulli-ep-tau", type=float, default=0.0)
    ap.add_argument("--bernoulli-ep-eta", type=float, default=0.70)
    ap.add_argument(
        "--bernoulli-ep-include-tenpai",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument("--mp-pikl-tau", type=float, default=0.0)
    ap.add_argument("--mp-pikl-leak-weight", type=float, default=0.0)
    ap.add_argument(
        "--mp-pikl-deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument("--margin-gate-tau-m", type=float, default=-1.0)
    ap.add_argument("--ggse-eps", type=float, default=0.0)
    ap.add_argument("--hard-root-accum-min", type=int, default=0)
    ap.add_argument("--hard-root-accum-max-ticks", type=int, default=8)
    ap.add_argument("--packed-tok-pub", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--oracle-belief", action="store_true")
    ap.add_argument("--num-threads", type=int, default=18)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--profile-xprof-dir", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    norm_argv = _normalize_negative_csv_argv(sys.argv[1:] if argv is None else argv)
    cfg = V8SearchConfig(**vars(build_arg_parser().parse_args(norm_argv)))
    print_v8_summary(evaluate_search_v8_tpu(cfg))
    return 0
