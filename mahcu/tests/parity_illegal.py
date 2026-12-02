#!/usr/bin/env python3
"""Illegal-action and terminal-entry parity.

The regular parity harness always selects a legal action and stops at the
terminal state. MahJax's env.step has two extra branches that must match:

* an illegal live action is penalized on the *stepped* state (after any round
  transition), not rolled back to the entry state;
* stepping an already terminated/truncated state returns that entry state with
  zeroed rewards.

This test drives both branches and compares every state field and observation.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(pathlib.Path(__file__).resolve().parents[2] / ".jax-cache"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")

SIM = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM / "tests"))

from build_paths import ensure_importable  # noqa: E402
import parity_mahjax as pm  # noqa: E402

jax = pm.jax
mahjax = pm.mahjax


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--legal-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--tables", default=str(SIM / "assets"))
    parser.add_argument("--module", default=str(pathlib.Path.home() / "tmp/mahcu-py315-build"))
    args = parser.parse_args()

    ensure_importable(args.module)
    import mahcu_core as core  # noqa: E402

    env = mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])
    step_key = jax.random.key(0)
    step_fn = jax.jit(
        lambda state, action, prepared: env.step_with_prepared(
            state, action, step_key, prepared
        )
    )
    context = core.Context(args.tables)
    wall_rng = np.random.default_rng(args.seed)
    action_rng = np.random.default_rng(args.seed + 1)

    for game in range(args.games):
        ids = wall_rng.permutation(136).astype(np.uint8)
        dealer = int(wall_rng.integers(0, 4))
        mj = pm.initial_state(ids, dealer)
        cpp = core.Game(context, 7, False)
        cpp.reset(ids, dealer)

        for step in range(args.legal_steps):
            if bool(mj.terminated) or bool(mj.truncated):
                break
            pm.compare_state(step, mj, cpp.state())
            pm.compare_observation(step, mj, cpp.observe())
            mask = np.asarray(mj.legal_action_mask)
            action = pm.choose_action(mask, action_rng)
            next_ids = wall_rng.permutation(136).astype(np.uint8)
            mj = step_fn(mj, action, pm.prepared_from_ids(next_ids))
            cpp.step(int(action), next_ids)

        mask = np.asarray(mj.legal_action_mask)
        illegal = np.flatnonzero(mask == 0)
        if illegal.size == 0:
            raise AssertionError(f"game {game}: no illegal action at a live state")
        action = int(illegal[-1])
        next_ids = wall_rng.permutation(136).astype(np.uint8)
        step = args.legal_steps
        mj = step_fn(mj, action, pm.prepared_from_ids(next_ids))
        cpp.step(action, next_ids)
        pm.compare_state(step, mj, cpp.state())
        pm.compare_observation(step, mj, cpp.observe())

        # A legal action on the now-terminal entry must not advance the state.
        next_ids = wall_rng.permutation(136).astype(np.uint8)
        mj = step_fn(mj, 0, pm.prepared_from_ids(next_ids))
        cpp.step(0, next_ids)
        pm.compare_state(step + 1, mj, cpp.state())
        pm.compare_observation(step + 1, mj, cpp.observe())
        print(f"game {game}: illegal action and terminal entry match")

    print("OK: illegal-action and terminal-entry states match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
