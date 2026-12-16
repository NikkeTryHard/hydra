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

import argparse
import datetime
import gc
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
import traceback

SIM = pathlib.Path(__file__).resolve().parents[1]
REPO = SIM.parent
DEFAULT_MAHJAX_ROOT = REPO / "vendor" / "mahjax"
PYTHON_ROOT = REPO / "python"
OUT_PATH = SIM / "bench" / "rtx-5070-mahjax-sim.json"

# Must be set before JAX is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(REPO / ".jax-cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"

# The JAX runtime is imported only after the exclusive-GPU check in main(), so
# waiting for a quiet GPU never creates a CUDA context of its own.
jax = None
jnp = None
mahjax = None
Hand = None
ENV = None
MAHJAX_ROOT = DEFAULT_MAHJAX_ROOT

TSUMO = 73
RON = 74

DEFAULT_LANES = (256, 1024, 2048, 4096, 8192)
DEFAULT_VARIANTS = ("step", "observe", "packet")
DEFAULT_DECISIONS = 2048
DEFAULT_WARMUP = 1
DEFAULT_REPEATS = 3
DEFAULT_POOL = 4
SEED = 20261129


def init_runtime(mahjax_root: pathlib.Path) -> None:
    """Import JAX/MahJax and bind the module globals used by the benchmark."""
    global jax, jnp, mahjax, Hand, MAHJAX_ROOT
    MAHJAX_ROOT = mahjax_root.resolve()
    sys.path.insert(0, str(PYTHON_ROOT))
    sys.path.insert(0, str(MAHJAX_ROOT))
    import jax as jax_module
    import jax.numpy as jnp_module
    import mahjax as mahjax_module
    from mahjax.common.hand import Hand as HandClass

    jax = jax_module
    jnp = jnp_module
    mahjax = mahjax_module
    Hand = HandClass


def sha256_file(path: pathlib.Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def run_quiet(argv: list[str], cwd: pathlib.Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def device_info() -> dict:
    name = driver = None
    memory_mib = None
    line = run_quiet(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if line:
        first = line.splitlines()[0]
        parts = [part.strip() for part in first.split(",")]
        if len(parts) >= 3:
            name, driver = parts[0], parts[1]
            try:
                memory_mib = int(parts[2])
            except ValueError:
                memory_mib = None
    return {
        "name": name or jax.devices()[0].device_kind,
        "driver": driver,
        "memory_mib": memory_mib,
        "backend": jax.default_backend(),
        "jax_device_kind": jax.devices()[0].device_kind,
    }


def gpu_compute_processes() -> list[dict]:
    """Other processes with a GPU compute context (desktop/remote display ignored)."""
    out = run_quiet(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    processes = []
    for line in (out or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            memory_mib = int(parts[2])
        except ValueError:
            continue
        name = parts[1]
        lower = name.lower()
        if pid == os.getpid() or "zed" in lower or "rustdesk" in lower:
            continue
        processes.append({"pid": pid, "process_name": name, "memory_mib": memory_mib})
    return processes


def wait_for_idle_gpu(timeout_s: float) -> tuple[bool, list[dict]]:
    """Wait for exclusive GPU use; one JAX process at a time is required."""
    started = time.monotonic()
    while True:
        processes = gpu_compute_processes()
        if not processes:
            return True, []
        if time.monotonic() - started >= timeout_s:
            return False, processes
        print(f"waiting for GPU: {processes}", flush=True)
        time.sleep(2.0)


def engine_info() -> dict:
    repo_root = run_quiet(["git", "rev-parse", "--show-toplevel"], cwd=MAHJAX_ROOT)
    if repo_root:
        rel = os.path.relpath(MAHJAX_ROOT, repo_root)
        dirty = run_quiet(["git", "status", "--porcelain", "--", rel], cwd=pathlib.Path(repo_root))
        remote = run_quiet(["git", "remote", "get-url", "origin"], cwd=pathlib.Path(repo_root))
        tag = run_quiet(["git", "describe", "--tags", "--exact-match"], cwd=pathlib.Path(repo_root))
    else:
        rel = None
        dirty = None
        remote = None
        tag = None
    return {
        "path": str(MAHJAX_ROOT),
        "module_file": str(pathlib.Path(mahjax.__file__).resolve()),
        "version": getattr(mahjax, "__version__", None),
        "env_id": "red_4p",
        "round_mode": "half",
        "order_points": [0, 0, 0, 0],
        "can_win_all_present": hasattr(Hand, "can_win_all"),
        "git_remote": remote,
        "git_tag": tag,
        "git_root": repo_root,
        "git_path_in_root": rel,
        "git_head": run_quiet(["git", "rev-parse", "HEAD"], cwd=pathlib.Path(repo_root))
        if repo_root
        else None,
        "git_dirty": bool(dirty),
        "git_modified_files": dirty.splitlines() if dirty else [],
        "hand_sha256": sha256_file(MAHJAX_ROOT / "mahjax" / "common" / "hand.py"),
        "logic_sha256": sha256_file(MAHJAX_ROOT / "mahjax" / "common" / "logic.py"),
        "env_sha256": sha256_file(MAHJAX_ROOT / "mahjax" / "common" / "env.py"),
    }


def policy_action(state) -> jnp.ndarray:
    """Deterministic legal policy, identical for every lane count.

    TSUMO if legal, else RON if legal, else the lowest-numbered legal action.
    The mask is 87 wide for 4p; a terminal state is never fed to this because
    the scan restarts a lane in the same iteration it terminates.
    """
    mask = state.legal_action_mask
    first_legal = jnp.argmax(mask.astype(jnp.int32)).astype(jnp.int32)
    return jnp.where(
        mask[TSUMO],
        jnp.int32(TSUMO),
        jnp.where(mask[RON], jnp.int32(RON), first_legal),
    )


def make_consumer(variant: str):
    if variant == "step":
        return lambda _state: jnp.float32(0.0)

    if variant == "observe":

        def consume(state):
            obs = ENV.observe_func(state)
            total = jnp.float32(0.0)
            for leaf in jax.tree_util.tree_leaves(obs):
                total = total + jnp.sum(leaf.astype(jnp.float32))
            return total

        return consume

    if variant == "packet":
        tests_dir = str(pathlib.Path(__file__).resolve().parents[1] / "tests")
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from mahjax_actions import action_descriptors
        from mahjax_tokens import actor_tokens

        def consume(state):
            tokens = actor_tokens(state)
            descriptors = action_descriptors(state)
            return jnp.sum(tokens) + jnp.sum(descriptors.astype(jnp.float32))

        return consume

    raise ValueError(f"unknown variant: {variant}")


def make_lane_fn(variant: str, decisions: int, pool_size: int):
    consume = make_consumer(variant)

    def lane_run(pool, carry):
        """Run one lane for ``decisions`` actions, restarting on termination.

        ``pool`` holds ``pool_size`` pre-dealt states for this lane, shaped
        ``[pool_size, ...]`` after vmap.  ``pool_index`` selects one; after a
        terminal step the lane advances to the next pre-dealt state.
        """

        def body(carry, _):
            state, key, since, completed, resets, sink, pool_index = carry
            key, step_key = jax.random.split(key)
            action = policy_action(state)
            stepped = ENV.step(state, action, step_key)
            sink = sink + consume(stepped)
            done = stepped.terminated | stepped.truncated
            completed = completed + jnp.where(done, since + 1, 0).astype(jnp.int32)
            resets = resets + done.astype(jnp.int32)
            since = jnp.where(done, jnp.int32(0), since + 1).astype(jnp.int32)
            pool_index = jnp.where(done, (pool_index + 1) % pool_size, pool_index).astype(jnp.int32)
            fresh = jax.tree_util.tree_map(lambda leaf: jnp.take(leaf, pool_index, axis=0), pool)
            state = jax.tree_util.tree_map(
                lambda stepped_leaf, fresh_leaf: jnp.where(done, fresh_leaf, stepped_leaf),
                stepped,
                fresh,
            )
            return (state, key, since, completed, resets, sink, pool_index), None

        final, _ = jax.lax.scan(body, carry, xs=None, length=decisions)
        _, _, _, completed, resets, sink, _ = final
        return completed, resets, sink

    return lane_run


def build_pool(lanes: int, pool_size: int, seed: int):
    keys = jax.random.split(jax.random.key(seed), pool_size * lanes)
    keys = keys.reshape(pool_size, lanes)
    init_batch = jax.jit(jax.vmap(ENV.init))
    slices = [init_batch(keys[i]) for i in range(pool_size)]
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=1), *slices)


def initial_carry(lanes: int, pool, seed: int):
    state = jax.tree_util.tree_map(lambda leaf: leaf[:, 0], pool)
    keys = jax.random.split(jax.random.key(seed + 1), lanes)
    since = jnp.zeros((lanes,), dtype=jnp.int32)
    completed = jnp.zeros((lanes,), dtype=jnp.int32)
    resets = jnp.zeros((lanes,), dtype=jnp.int32)
    sink = jnp.zeros((lanes,), dtype=jnp.float32)
    pool_index = jnp.zeros((lanes,), dtype=jnp.int32)
    return (state, keys, since, completed, resets, sink, pool_index)


def measure_config(
    lanes: int,
    variant: str,
    decisions: int,
    warmup_runs: int,
    repeats: int,
    pool_size: int,
    seed: int,
) -> dict:
    started = time.perf_counter()
    pool = build_pool(lanes, pool_size, seed)
    carry = initial_carry(lanes, pool, seed)
    lane_fn = make_lane_fn(variant, decisions, pool_size)
    batched = jax.jit(jax.vmap(lane_fn, in_axes=(0, 0)))

    warmup_ns = []
    for _ in range(warmup_runs):
        t0 = time.perf_counter_ns()
        out = batched(pool, carry)
        jax.block_until_ready(out)
        warmup_ns.append(time.perf_counter_ns() - t0)

    elapsed_ns = []
    last_out = None
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        out = batched(pool, carry)
        jax.block_until_ready(out)
        elapsed_ns.append(time.perf_counter_ns() - t0)
        last_out = out

    counters = jax.device_get(last_out)
    completed = int(sum(int(x) for x in counters[0]))
    resets = int(sum(int(x) for x in counters[1]))
    sink_total = float(sum(float(x) for x in counters[2]))
    concurrent = gpu_compute_processes()

    total_decisions = lanes * decisions
    median_ns = int(statistics.median(elapsed_ns))
    elapsed_s = median_ns / 1e9
    decisions_per_s = total_decisions / elapsed_s
    steps_per_s = decisions / elapsed_s
    decisions_per_hanchan = completed / resets if resets else None
    hanchan_per_s = (
        decisions_per_s / decisions_per_hanchan
        if decisions_per_hanchan is not None and decisions_per_hanchan > 0
        else None
    )
    result = {
        "lanes": lanes,
        "variant": variant,
        "status": "ok",
        "decisions_per_lane": decisions,
        "total_decisions": total_decisions,
        "warmup_runs": warmup_runs,
        "warmup_ns": warmup_ns,
        "timed_repeats": repeats,
        "elapsed_ns": elapsed_ns,
        "elapsed_ns_median": median_ns,
        "elapsed_s_median": elapsed_s,
        "decisions_per_s": decisions_per_s,
        "steps_per_s": steps_per_s,
        "completed_hanchan": resets,
        "completed_decisions": completed,
        "decisions_per_hanchan": decisions_per_hanchan,
        "hanchan_per_s": hanchan_per_s,
        "sink_total": sink_total,
        "concurrent_gpu_processes": concurrent,
        "contended": bool(concurrent),
        "setup_s": time.perf_counter() - started,
    }
    return result


def failure_result(lanes: int, variant: str, decisions: int, error: BaseException) -> dict:
    message = f"{type(error).__name__}: {error}"
    if len(message) > 4000:
        message = message[:4000] + "..."
    return {
        "lanes": lanes,
        "variant": variant,
        "status": "failed",
        "decisions_per_lane": decisions,
        "total_decisions": lanes * decisions,
        "error": message,
        "traceback_tail": traceback.format_exc().splitlines()[-12:],
    }


def format_table(results: list[dict]) -> str:
    header = (
        f"{'lanes':>6}  {'variant':<8}  {'decisions/s':>13}  "
        f"{'steps/s':>10}  {'hanchan/s':>11}  {'s (median)':>11}  {'dec/hanchan':>11}"
    )
    lines = [header, "-" * len(header)]
    for row in results:
        if row["status"] != "ok":
            lines.append(
                f"{row['lanes']:>6}  {row['variant']:<8}  FAILED: "
                f"{row['error'].splitlines()[0][:100]}"
            )
            continue
        dps = row["decisions_per_s"]
        sps = row["steps_per_s"]
        hps = row["hanchan_per_s"]
        dph = row["decisions_per_hanchan"]
        marker = "*" if row.get("contended") else ""
        lines.append(
            f"{row['lanes']:>6}  {row['variant']:<8}  {dps:>13,.0f}  "
            f"{sps:>10,.1f}  "
            f"{(hps if hps is not None else float('nan')):>11,.2f}  "
            f"{row['elapsed_s_median']:>11,.4f}  "
            f"{(dph if dph is not None else float('nan')):>11,.1f}{marker}"
        )
    if any(row.get("contended") for row in results):
        lines.append("* another GPU compute process appeared during this config; rerun it")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, nargs="+", default=list(DEFAULT_LANES))
    parser.add_argument(
        "--variants", nargs="+", choices=DEFAULT_VARIANTS, default=list(DEFAULT_VARIANTS)
    )
    parser.add_argument("--decisions", type=int, default=DEFAULT_DECISIONS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--pool", type=int, default=DEFAULT_POOL)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--idle-wait",
        type=float,
        default=600.0,
        help="seconds to wait for exclusive GPU use before refusing to measure",
    )
    parser.add_argument(
        "--mahjax-root",
        type=pathlib.Path,
        default=DEFAULT_MAHJAX_ROOT,
        help="path to the MahJax checkout to benchmark",
    )
    parser.add_argument("--out", type=pathlib.Path, default=OUT_PATH)
    args = parser.parse_args()
    if (
        args.decisions < 1
        or args.repeats < 1
        or args.warmup < 0
        or args.pool < 1
        or any(lanes < 1 for lanes in args.lanes)
    ):
        parser.error("decisions/repeats/pool/lanes must be positive and warmup non-negative")

    # Wait for exclusive GPU use before touching the JAX runtime, so this
    # process never even creates a CUDA context while another JAX process runs.
    idle, holders = wait_for_idle_gpu(args.idle_wait)
    if not idle:
        print(
            f"error: refusing to measure, other GPU compute processes are running: {holders}",
            file=sys.stderr,
        )
        return 3
    start_processes = gpu_compute_processes()

    init_runtime(args.mahjax_root)
    global ENV
    ENV = mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])

    backend = jax.default_backend()
    if backend != "gpu":
        print(f"error: JAX backend is {backend!r}, not 'gpu'", file=sys.stderr)
        return 2

    device = device_info()
    engine = engine_info()
    jax_info = {
        "jax_version": jax.__version__,
        "jaxlib_version": getattr(jax.lib, "__version__", None),
        "python_version": sys.version.split()[0],
        "xla_python_client_preallocate": os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"],
        "compilation_cache_dir": os.environ["JAX_COMPILATION_CACHE_DIR"],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
    }
    print(f"device: {device['name']}  driver: {device['driver']}  jax: {jax.__version__}")
    print(
        f"engine: {engine['env_id']} round_mode=half order_points=[0,0,0,0] "
        f"can_win_all={engine['can_win_all_present']} head={engine['git_head']} "
        f"dirty={engine['git_dirty']}"
    )
    print(
        f"protocol: decisions/lane={args.decisions} warmup={args.warmup} "
        f"repeats={args.repeats} pool={args.pool} seed={args.seed}"
    )

    results: list[dict] = []
    for lanes in args.lanes:
        for variant in args.variants:
            print(f"running lanes={lanes} variant={variant} ...", flush=True)
            try:
                result = measure_config(
                    lanes,
                    variant,
                    args.decisions,
                    args.warmup,
                    args.repeats,
                    args.pool,
                    args.seed,
                )
                print(
                    f"  ok: {result['decisions_per_s']:,.0f} decisions/s, "
                    f"{result['elapsed_s_median']:.4f} s median",
                    flush=True,
                )
            except BaseException as error:  # noqa: BLE001 - report and keep going
                print(f"  FAILED: {type(error).__name__}: {error}", flush=True)
                result = failure_result(lanes, variant, args.decisions, error)
            results.append(result)
            gc.collect()
            jax.clear_caches()

    table = format_table(results)
    print()
    print(table)

    payload = {
        "format": "hydra3.mahjax-simulator-benchmark.v1",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "device": device,
        "driver": device["driver"],
        "gpu_exclusive": {
            "processes_at_start": start_processes,
            "processes_at_end": gpu_compute_processes(),
            "contended_configs": sum(1 for row in results if row.get("contended")),
        },
        "engine": engine,
        "software": jax_info,
        "protocol": {
            "lanes": args.lanes,
            "variants": args.variants,
            "decisions_per_lane": args.decisions,
            "warmup_runs": args.warmup,
            "timed_repeats": args.repeats,
            "predealt_pool_per_lane": args.pool,
            "seed": args.seed,
            "policy": (
                "Deterministic. Prefer TSUMO (73), else RON (74), else the "
                "lowest-numbered legal action. Computed inside the jitted scan "
                "from state.legal_action_mask; identical for every lane count."
            ),
            "step": (
                "env.step(state, action, key) with a fresh per-step wall key. "
                "The default step() path calls _prepare_next_round_assets on "
                "every step, so wall preparation is included."
            ),
            "resets": (
                f"A lane is restarted from one of {args.pool} pre-dealt initial "
                "states in the same iteration it terminates. env.init/deal cost "
                "is excluded from the timed region because it is a startup cost "
                "(~1 deal per 1,000 decisions in self-play); the per-step gather "
                "from the pre-dealt bank is included in every variant."
            ),
            "observe_variant": (
                "env.observe_func(state) for the next actor, after step and "
                "before a reset; every observation leaf is summed so the "
                "computation is not dead-code eliminated."
            ),
            "packet_variant": (
                "hydra3.mahjax_tokens.actor_tokens(state) [39,48] plus "
                "hydra3.mahjax_actions.action_descriptors(state) [87,16], after "
                "step; both outputs are summed so they are not eliminated."
            ),
            "timing": (
                "perf_counter_ns around one jitted vmap(lax.scan) dispatch; one "
                "block_until_ready after dispatch and one device_get at the end. "
                "Compilation excluded by a full warm-up run of the same shape. "
                "Elapsed is the median of the timed repeats."
            ),
            "steps_per_s_semantics": (
                "Synchronous batched env.step iterations per second: one "
                "iteration advances every live lane by one decision. "
                "decisions_per_s = lanes * steps_per_s."
            ),
            "no_donation": (
                "state buffers are not donated; the scan carries them, so a "
                "self-play loop needs no per-step allocation."
            ),
            "exact_command": " ".join([sys.executable, *sys.argv]),
        },
        "notes": [
            (
                "One decision is one action in every lane, i.e. one lockstep batched "
                "env.step. steps/s is that lockstep iteration rate; decisions/s = "
                "lanes * steps/s."
            ),
            (
                "The observe and packet variants add a scalar reduction of their "
                "outputs. The reduction keeps the work live; it is an artifact of "
                "the harness, not part of env.step, and is included in those rows."
            ),
            (
                "The deterministic policy never declares riichi (action 72 loses to "
                "every hand-discard index) but claims and wins whenever offered, so "
                "the measured decisions/hanchan belongs to this policy, not to a "
                "trained actor."
            ),
            (
                "The pre-dealt restart bank avoids paying env.init inside the timed "
                "loop; the resulting per-step gather/select is included in every "
                "variant and is the same across lane counts."
            ),
            (
                "State buffers are carried by lax.scan and not donated; no host "
                "synchronisation or transfer happens inside a timed run."
            ),
        ],
        "results": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0 if all(row["status"] == "ok" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
