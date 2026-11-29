#!/usr/bin/env python3
"""Smoke and cross-check for the CUDA Python surface.

The CUDA token packet must equal the host encoder bit for bit at every
decision, not only at the initial state. Actions and injected walls are shared
with the host reference, so any rule or wire drift shows up immediately.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

SIM = pathlib.Path(__file__).resolve().parents[1]
BUILD = pathlib.Path.home() / "tmp" / "hydra3-sim-build"
CUDA_BUILD = pathlib.Path.home() / "tmp" / "hydra3-sim-cuda-build"
sys.path.insert(0, str(BUILD))
sys.path.insert(0, str(CUDA_BUILD / "cuda"))

import h3sim_core as core  # noqa: E402
import h3sim_cuda as cuda  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--assets", type=pathlib.Path, default=SIM / "assets")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    context = core.Context(str(args.assets))
    game = core.Game(context, 7, False)
    batch = cuda.Batch(cuda.Context(str(args.assets)), 1, args.seed, 7, False)
    wall = rng.permutation(136).astype(np.uint8)
    dealer = int(rng.integers(0, 4))
    game.reset(wall, dealer)
    batch.reset_with_ids(wall.reshape(1, 136), np.asarray([dealer], dtype=np.int32))

    checked = 0
    for decision in range(args.decisions):
        state = game.state()
        if state["terminated"] or state["truncated"]:
            break
        mask = np.asarray(game.legal_mask())
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            raise AssertionError(f"empty legal mask at decision {decision}")
        action = int(legal[0])
        next_wall = rng.permutation(136).astype(np.uint8)
        game.step(action, next_wall)
        batch.step_with_ids(np.asarray([action], dtype=np.int32), next_wall.reshape(1, 136))

        packet = batch.packet()
        expected_tokens = np.asarray(game.encode_tokens_bf16())
        expected_descriptors = np.asarray(game.encode_action_descriptors())
        actual_tokens = packet["tokens"][0]
        actual_descriptors = packet["descriptors"][0]
        if actual_tokens.shape != (39, 48):
            raise AssertionError(f"token shape {actual_tokens.shape}")
        if actual_descriptors.shape != (87, 16):
            raise AssertionError(f"descriptor shape {actual_descriptors.shape}")
        if not np.array_equal(actual_tokens, expected_tokens):
            bad = np.argwhere(actual_tokens != expected_tokens)
            raise AssertionError(
                f"token mismatch at decision {decision}: {len(bad)} entries, "
                f"first {bad[0].tolist()}"
            )
        if not np.array_equal(actual_descriptors, expected_descriptors):
            bad = np.argwhere(actual_descriptors != expected_descriptors)
            raise AssertionError(
                f"descriptor mismatch at decision {decision}: {len(bad)} entries, "
                f"first {bad[0].tolist()}"
            )
        checked += 1

    batch.lookahead()
    observations = batch.observe()
    if observations["hand"].shape != (1, 34):
        raise AssertionError(f"observation hand shape {observations['hand'].shape}")
    if np.asarray(batch.terminated()).shape != (1,):
        raise AssertionError("terminated shape")
    if np.asarray(batch.legal_masks()).shape != (1, 87):
        raise AssertionError("legal mask shape")

    # Warp layout is a self-play-only mapping; a short run proves it launches
    # and keeps the batch API usable.
    warp_batch = cuda.Batch(cuda.Context(str(args.assets)), 8, args.seed, 7, False, True)
    warp_batch.reset_seeded()
    warp_batch.self_play(4)
    if np.asarray(warp_batch.current_players()).shape != (8,):
        raise AssertionError("warp current_players shape")

    print(f"OK: {checked} decisions of CUDA packet match the host encoder; warp smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
