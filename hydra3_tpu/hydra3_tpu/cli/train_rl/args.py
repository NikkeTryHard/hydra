"""Argparse front-end for `train_tpu_v72.py` (flags/defaults/help preserved)."""

from __future__ import annotations

import argparse
import sys

from hydra3_tpu.cli.train_rl.args_schema_model import add_model_and_league_args
from hydra3_tpu.cli.train_rl.args_schema_optim import add_optim_and_loss_args
from hydra3_tpu.cli.train_rl.args_schema_vr import add_vr_and_runtime_args
from hydra3_tpu.cli.train_rl.args_schema_wave import add_wave9_and_opd_args
from hydra3_tpu.cli.train_rl.args_validation import finalize_parsed_args


def make_parser() -> argparse.ArgumentParser:
    """Build the v7.2 RL training parser in canonical flag/help order."""
    p = argparse.ArgumentParser(description="Hydra3 v7.2-Clean Pure Zero-RL TPU Trainer")
    add_model_and_league_args(p)
    add_optim_and_loss_args(p)
    add_vr_and_runtime_args(p)
    add_wave9_and_opd_args(p)
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    p = make_parser()
    args = p.parse_args(raw_argv)
    return finalize_parsed_args(args, raw_argv)
