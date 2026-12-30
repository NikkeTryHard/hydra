#!/usr/bin/env python3
"""Simulator-only throughput benchmark for the MahJax red_4p engine.

Defaults to the local checkout, or pass ``--mahjax-root`` to benchmark a clean
upstream clone (for example ``nissymori/mahjax`` at release tag ``v0.3.3``).

One lane is one independent game.  Every lane takes exactly ``--decisions``
actions; a lane that finishes its hanchan is restarted from a bank of pre-dealt
initial states (the deal is a startup cost, not part of a decision, so it is not
inside the timed region).  Games therefore never idle on a terminal state.

The measured quantity is a full lockstep batched ``env.step``: the action is
chosen from ``legal_action_mask`` inside the jitted step (TSUMO, then RON, then
the lowest legal action), the wall key is split per step, and MahJax's default
``step()`` path prepares the next round's assets on every step, exactly as an
upstream rollout does.

Three variants per lane count:

``step``     ``env.step`` only.
``observe``  ``env.step`` + ``observe()`` for the player to act next.  The
             observation is consumed by a scalar sum so XLA cannot prune it.
             ``env.observe`` is not called directly because its Python-level
             ``isinstance`` assertion rejects vmap tracers; its bound
             ``observe_func`` (the same computation) is called instead.
``packet``   ``env.step`` + the hydra3 MahJax wire, ``actor_tokens(state)``
             ``[39, 48]`` plus ``action_descriptors(state)`` ``[87, 16]``,
             also consumed by a scalar sum.

Timing: one jitted ``vmap(lax.scan(...))`` call per run, ``perf_counter_ns``
around dispatch, a single ``block_until_ready`` after it, then one
``device_get``.  Compilation is excluded by a full warm-up run of the identical
shape.  The reported elapsed is the median of the timed repeats.
"""

from __future__ import annotations

from _mahjax_simbench_core import (
    DEFAULT_DECISIONS,
    DEFAULT_LANES,
    DEFAULT_MAHJAX_ROOT,
    DEFAULT_POOL,
    DEFAULT_REPEATS,
    DEFAULT_VARIANTS,
    DEFAULT_WARMUP,
    ENV,
    MAHJAX_ROOT,
    OUT_PATH,
    PYTHON_ROOT,
    REPO,
    RON,
    SEED,
    SIM,
    TSUMO,
    Hand,
    build_pool,
    device_info,
    engine_info,
    gpu_compute_processes,
    init_runtime,
    initial_carry,
    jax,
    jnp,
    mahjax,
    main,
    make_consumer,
    make_lane_fn,
    measure_config,
    policy_action,
    wait_for_idle_gpu,
)
from _mahjax_simbench_util import (
    failure_result,
    format_table,
    run_quiet,
    sha256_file,
)

__all__ = [
    "DEFAULT_DECISIONS",
    "DEFAULT_LANES",
    "DEFAULT_MAHJAX_ROOT",
    "DEFAULT_POOL",
    "DEFAULT_REPEATS",
    "DEFAULT_VARIANTS",
    "DEFAULT_WARMUP",
    "ENV",
    "MAHJAX_ROOT",
    "OUT_PATH",
    "PYTHON_ROOT",
    "REPO",
    "RON",
    "SEED",
    "SIM",
    "TSUMO",
    "Hand",
    "build_pool",
    "device_info",
    "engine_info",
    "failure_result",
    "format_table",
    "gpu_compute_processes",
    "init_runtime",
    "initial_carry",
    "jax",
    "jnp",
    "mahjax",
    "main",
    "make_consumer",
    "make_lane_fn",
    "measure_config",
    "policy_action",
    "run_quiet",
    "sha256_file",
    "wait_for_idle_gpu",
]

if __name__ == "__main__":
    raise SystemExit(main())
