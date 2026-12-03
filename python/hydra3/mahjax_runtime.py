"""Device-resident MahJax matches with DLPack exchange at the actor boundary."""

import atexit
import concurrent.futures
import hashlib
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import threading
from functools import cache
from pathlib import Path
from typing import Any

from .cache import configure_runtime_caches, jax_aot_cache_dir

configure_runtime_caches()

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.experimental.serialize_executable import deserialize_and_load, serialize

from .runtime import ArenaBatch

# Sparse next-round wall refill width: average round-ends per turn at 1024 games is ~7;
# refilling up to 32 lanes inside a single CUDA conditional node avoids running 1024-wide
# DeviceSegmentedRadixSort on every step. If >32 lanes ever redeal simultaneously, the
# host piggybacks on `metadata` to trigger an exact `refill_all` before the next step.
_REFILL_WIDTH = 32
_COMPACT_THRESHOLDS = (512, 256, 64)

_CACHE_LOCK = threading.Lock()
_COMPILED_CACHE: dict[tuple[str, int, bool, str, int], Any] = {}
_BG_LOAD_FUTURES: dict[tuple[str, int, bool, int], concurrent.futures.Future[None]] = {}
_PRECOMPILE_PROCS: dict[tuple[int, bool, int], subprocess.Popen[bytes]] = {}
_BG_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=6, thread_name_prefix="hydra3-jax-aot"
)


def _cleanup_precompile_procs() -> None:
    with _CACHE_LOCK:
        procs = list(_PRECOMPILE_PROCS.values())
        _PRECOMPILE_PROCS.clear()
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass


atexit.register(_cleanup_precompile_procs)


@cache
def _program(tokens_bf16: bool = False):
    from . import engine

    engine.select()
    import mahjax
    from mahjax.common.logic import _prepare_next_round_assets

    from .mahjax_actions import action_descriptors
    from .mahjax_tokens import actor_tokens

    env: Any = mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])
    init = jax.vmap(env.init)
    step_prepared = jax.vmap(env.step_with_prepared)
    fold = jax.vmap(jax.random.fold_in)
    template_state = env.State()
    prepare_batch = jax.vmap(
        lambda key: _prepare_next_round_assets(template_state, key, env.game_config)
    )

    @jax.jit
    def start(words):
        roots = fold(jax.vmap(jax.random.key)(words[:, 0]), words[:, 1])
        deals = jnp.zeros(words.shape[0], dtype=jnp.uint32)
        state = init(fold(roots, deals))
        prepared = prepare_batch(fold(roots, deals + jnp.uint32(1)))
        pending_refill = jnp.zeros(words.shape[0], dtype=jnp.bool_)
        return roots, deals, state, prepared, pending_refill

    @jax.jit(donate_argnums=(2, 3))
    def refill_all(roots, deals, prepared, pending_refill):
        fresh = prepare_batch(fold(roots, deals + jnp.uint32(1)))
        updated = jax.tree.map(
            lambda f, old: jnp.where(pending_refill.reshape((-1,) + (1,) * (old.ndim - 1)), f, old),
            fresh,
            prepared,
        )
        return updated, jnp.zeros_like(pending_refill)

    @jax.jit
    def packet(state, pending_refill):
        def encode(row, pending):
            descriptors = action_descriptors(row)
            active = ~(row.terminated | row.truncated)
            legal = (descriptors[:, 0] >= 0) & active
            positions = jnp.where(legal, jnp.cumsum(legal) - 1, descriptors.shape[0])
            packed = jnp.full_like(descriptors, -1).at[positions].set(descriptors, mode="drop")
            metadata = jnp.stack(
                (
                    row.current_player.astype(jnp.int32),
                    legal.sum().astype(jnp.int32),
                    active.astype(jnp.int32),
                    pending.astype(jnp.int32),
                )
            )
            tok = actor_tokens(row)
            if tokens_bf16:
                tok = tok.astype(jnp.bfloat16)
            return metadata, tok, packed

        return jax.vmap(encode)(state, pending_refill)

    # Donate `deals`, `state`, `prepared`, and `pending_refill`: combined with fixed
    # 1:1 input-output aliasing in `env.step_with_prepared` and a persistent static
    # DLPack `actions` buffer, XLA reuses every device address across turns with zero
    # command-buffer parameter updates (`cuGraphExecKernelNodeSetParams_v2`).
    @jax.jit(donate_argnums=(1, 2, 3, 4))
    def advance(roots, deals, state, prepared, pending_refill, actions):
        lane_count = actions.shape[0]
        k_refill = min(_REFILL_WIDTH, lane_count)
        mask = state.legal_action_mask
        in_range = (actions >= 0) & (actions < mask.shape[1])
        allowed = jnp.take_along_axis(
            mask, jnp.clip(actions, 0, mask.shape[1] - 1)[:, None], axis=1
        )[:, 0]
        invalid = ~(state.terminated | state.truncated) & ~(in_range & allowed)
        safe_actions = jnp.where(invalid, 0, actions)
        updated = step_prepared(state, safe_actions, roots, prepared)
        updated = updated.replace(truncated=updated.truncated | invalid)
        before, after = state.round_state, updated.round_state
        # Dealer repeats increment honba; all other new deals advance the round.
        # Key walls by deal ordinal so policies taking different numbers of turns still share walls.
        redealt = (before.round != after.round) | (before.honba != after.honba)
        consumed = redealt & ~updated.terminated
        new_deals = deals + consumed.astype(jnp.uint32)
        need_refill = pending_refill | consumed

        def _do_refill(args):
            prep, need = args
            idx = jnp.nonzero(need, size=k_refill, fill_value=0)[0]
            n_need = need.sum()
            valid_k = jnp.arange(k_refill, dtype=jnp.int32) < n_need
            safe_idx = jnp.where(valid_k, idx, lane_count)
            refilled = prepare_batch(fold(roots[idx], new_deals[idx] + jnp.uint32(1)))
            new_prep = jax.tree.map(
                lambda old, new: old.at[safe_idx].set(new, mode="drop"),
                prep,
                refilled,
            )
            new_pending = need.at[safe_idx].set(False, mode="drop")
            return new_prep, new_pending

        new_prepared, new_pending = jax.lax.cond(
            jnp.any(need_refill),
            _do_refill,
            lambda args: args,
            (prepared, need_refill),
        )
        return new_deals, updated, new_prepared, new_pending

    return start, packet, advance, refill_all


def _normalized_xla_flags() -> str:
    """Drop host compile-thread parallelism from the AOT cache key so worker binaries hit."""
    tokens = [
        tok
        for tok in os.environ.get("XLA_FLAGS", "").split()
        if not tok.startswith("--xla_gpu_force_compilation_parallelism=")
    ]
    return " ".join(sorted(tokens))


@cache
def _aot_fingerprint(device_platform: str, device_kind: str, tokens_bf16: bool) -> str:
    from . import engine

    engine.select()
    import jaxlib
    import mahjax

    digest = hashlib.sha256()
    meta = (
        f"v1|{jax.__version__}|{jaxlib.__version__}|{platform.machine()}|"
        f"{device_platform}|{device_kind}|{tokens_bf16}|"
        f"{os.environ.get('HYDRA3_ENGINE', '')}|{_normalized_xla_flags()}"
    )
    digest.update(meta.encode("utf-8"))

    here = Path(__file__).resolve().parent
    sources: list[Path] = [
        here / "engine.py",
        here / "mahjax_actions.py",
        here / "mahjax_runtime.py",
        here / "mahjax_tokens.py",
    ]
    mahjax_root = Path(mahjax.__file__).resolve().parent
    if mahjax_root.is_dir():
        sources.extend(sorted(mahjax_root.rglob("*.py")))
    for path in sources:
        if path.is_file():
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:24]


def _aot_path(fingerprint: str, fn_name: str, lane_size: int) -> Path | None:
    cache_dir = jax_aot_cache_dir()
    if cache_dir is None:
        return None
    return cache_dir / f"{fingerprint}-{fn_name}-n{lane_size}.jexec"


def _load_aot(path: Path | None) -> Any | None:
    if path is None or not path.is_file():
        return None
    try:
        data, in_tree, out_tree = pickle.loads(path.read_bytes())
        return deserialize_and_load(data, in_tree, out_tree)
    except OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, TypeError:
        return None


def _save_aot(path: Path | None, compiled: Any) -> None:
    if path is None:
        return
    tmp_path: Path | None = None
    try:
        data, in_tree, out_tree = serialize(compiled)
        payload = pickle.dumps((data, in_tree, out_tree), protocol=pickle.HIGHEST_PROTOCOL)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        os.replace(tmp_path, path)
    except OSError, pickle.PicklingError, RuntimeError, ValueError, TypeError:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


@cache
def _abstract_specs(tokens_bf16: bool, lane_size: int):
    start, _, _, _ = _program(tokens_bf16=tokens_bf16)
    words_spec = jax.ShapeDtypeStruct((lane_size, 2), jnp.uint32)
    roots_s, deals_s, state_s, prepared_s, pending_s = jax.eval_shape(start, words_spec)
    actions_spec = jax.ShapeDtypeStruct((lane_size,), jnp.int32)
    return words_spec, roots_s, deals_s, state_s, prepared_s, pending_s, actions_spec


def _compile_and_store(
    cache_key: tuple[str, int, bool, str, int], lowered: Any, path: Path | None
) -> Any:
    compiled = lowered.compile()
    _save_aot(path, compiled)
    with _CACHE_LOCK:
        _COMPILED_CACHE[cache_key] = compiled
    return compiled


def _deserialize_and_store(cache_key: tuple[str, int, bool, str, int], path: Path) -> Any | None:
    loaded = _load_aot(path)
    if loaded is not None:
        with _CACHE_LOCK:
            _COMPILED_CACHE[cache_key] = loaded
    return loaded


def _spawn_precompile_worker(lane_size: int, tokens_bf16: bool, device_index: int) -> None:
    proc_key = (device_index, tokens_bf16, lane_size)
    with _CACHE_LOCK:
        existing = _PRECOMPILE_PROCS.get(proc_key)
        if existing is not None and existing.poll() is None:
            return
        env = os.environ.copy()
        cpus = os.cpu_count() or 1
        worker_threads = max(1, cpus // 4)
        tokens = [
            tok
            for tok in env.get("XLA_FLAGS", "").split()
            if not tok.startswith("--xla_gpu_force_compilation_parallelism=")
        ]
        tokens.append(f"--xla_gpu_force_compilation_parallelism={worker_threads}")
        env["XLA_FLAGS"] = " ".join(tokens)
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "hydra3.mahjax_runtime",
                    "--precompile",
                    str(lane_size),
                    "1" if tokens_bf16 else "0",
                    str(device_index),
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            _PRECOMPILE_PROCS[proc_key] = proc
        except OSError:
            pass


def _precompile_bucket_cli(lane_size: int, tokens_bf16: bool, device_index: int) -> int:
    """Compile and persist serialized packet/advance executables for one compaction bucket."""
    devices = jax.devices("gpu")
    device = devices[device_index]
    device_kind = str(getattr(device, "device_kind", ""))
    fp = _aot_fingerprint(device.platform, device_kind, tokens_bf16)
    pkt_path = _aot_path(fp, "packet", lane_size)
    adv_path = _aot_path(fp, "advance", lane_size)
    if pkt_path is not None and adv_path is not None and pkt_path.is_file() and adv_path.is_file():
        return 0
    _, packet, advance, _ = _program(tokens_bf16=tokens_bf16)
    _, roots_s, deals_s, state_s, prepared_s, pending_s, actions_s = _abstract_specs(
        tokens_bf16, lane_size
    )
    work: list[tuple[Any, Path | None]] = []
    if pkt_path is None or not pkt_path.is_file():
        work.append((packet.lower(state_s, pending_s), pkt_path))
    if adv_path is None or not adv_path.is_file():
        work.append(
            (advance.lower(roots_s, deals_s, state_s, prepared_s, pending_s, actions_s), adv_path)
        )
    if not work:
        return 0

    def _run(item: tuple[Any, Path | None]) -> None:
        lowered, out_path = item
        compiled = lowered.compile()
        _save_aot(out_path, compiled)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(work)) as pool:
        list(pool.map(_run, work))
    return 0


def _compact_target(current_lanes: int, active_count: int) -> int | None:
    if current_lanes <= _COMPACT_THRESHOLDS[-1]:
        return None
    target: int | None = None
    for bucket in _COMPACT_THRESHOLDS:
        if bucket < current_lanes and active_count <= bucket:
            target = bucket
    return target


class MahJaxArena:
    """Keep lane shapes in a small set of fixed cohort buckets as matches finish."""

    _supports_tokens_bf16 = True

    def __init__(self, seeds: list[int], device: torch.device, *, tokens_bf16: bool = False):
        # JAX and Torch share VRAM; prevent JAX from reserving it before Torch runs.
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        platform_name = "gpu" if device.type == "cuda" else "cpu"
        self._torch_device = device
        self._device_index = device.index or 0
        self._device = jax.devices(platform_name)[self._device_index]
        self._tokens_bf16 = tokens_bf16 and device.type == "cuda"
        self._total_size = len(seeds)
        self._lane_size = self._total_size
        self._lane_to_slot = torch.arange(self._total_size, dtype=torch.int64)
        self._slot_to_lane = torch.arange(self._total_size, dtype=torch.int64)
        self._final_scores = np.zeros((self._total_size, 4), dtype=np.int32)
        self._final_winds = np.zeros((self._total_size, 4), dtype=np.int8)
        self._final_done = np.zeros((self._total_size,), dtype=np.bool_)
        self._last_active_lanes: torch.Tensor | None = None
        self._step_count = 0
        self._action_buf = torch.zeros((self._lane_size,), dtype=torch.int32, device=device)

        words = np.asarray([(seed & 0xFFFFFFFF, seed >> 32) for seed in seeds], dtype=np.uint32)
        start, self._packet, self._advance, self._refill_all = _program(
            tokens_bf16=self._tokens_bf16
        )
        self._pending_packet: concurrent.futures.Future[Any] | None = None
        self._pending_advance: concurrent.futures.Future[Any] | None = None
        self._active_packet: Any = self._packet
        self._active_advance: Any = self._advance

        if device.type == "cuda":
            self._fingerprint = _aot_fingerprint(
                self._device.platform,
                str(getattr(self._device, "device_kind", "")),
                self._tokens_bf16,
            )
            self._schedule_tail_buckets()
            start_fn = self._prepare_primary_executables(start)
        else:
            self._fingerprint = ""
            start_fn = start

        (
            self._roots,
            self._deals,
            self._state,
            self._prepared,
            self._pending_refill,
        ) = start_fn(jax.device_put(words, self._device))

    def _cache_key(self, fn_name: str, lane_size: int) -> tuple[str, int, bool, str, int]:
        return (
            self._device.platform,
            int(self._device.id),
            self._tokens_bf16,
            fn_name,
            lane_size,
        )

    def _schedule_tail_buckets(self) -> None:
        if self._total_size < 256:
            return
        cache_dir = jax_aot_cache_dir()
        for bucket in _COMPACT_THRESHOLDS:
            if bucket >= self._total_size:
                continue
            pkt_key = self._cache_key("packet", bucket)
            adv_key = self._cache_key("advance", bucket)
            with _CACHE_LOCK:
                have_mem = pkt_key in _COMPILED_CACHE and adv_key in _COMPILED_CACHE
            if have_mem:
                continue
            pkt_path = _aot_path(self._fingerprint, "packet", bucket)
            adv_path = _aot_path(self._fingerprint, "advance", bucket)
            if (
                pkt_path is not None
                and adv_path is not None
                and pkt_path.is_file()
                and adv_path.is_file()
            ):
                bg_key = (self._device.platform, int(self._device.id), self._tokens_bf16, bucket)
                with _CACHE_LOCK:
                    if bg_key not in _BG_LOAD_FUTURES:
                        _BG_LOAD_FUTURES[bg_key] = _BG_EXECUTOR.submit(
                            self._bg_load_bucket, pkt_key, pkt_path, adv_key, adv_path
                        )
            elif cache_dir is not None:
                _spawn_precompile_worker(bucket, self._tokens_bf16, self._device_index)

    @staticmethod
    def _bg_load_bucket(
        pkt_key: tuple[str, int, bool, str, int],
        pkt_path: Path,
        adv_key: tuple[str, int, bool, str, int],
        adv_path: Path,
    ) -> None:
        _deserialize_and_store(pkt_key, pkt_path)
        _deserialize_and_store(adv_key, adv_path)

    def _prepare_primary_executables(self, start_jit: Any) -> Any:
        n = self._lane_size
        keys = {name: self._cache_key(name, n) for name in ("start", "packet", "advance")}
        with _CACHE_LOCK:
            found = {name: _COMPILED_CACHE.get(key) for name, key in keys.items()}

        # Check disk AOT cache in parallel for anything not yet in memory.
        paths = {
            name: _aot_path(self._fingerprint, name, n) for name in ("start", "packet", "advance")
        }
        disk_futs: dict[str, concurrent.futures.Future[Any]] = {}
        for name in ("start", "packet", "advance"):
            if found[name] is None:
                path = paths[name]
                if path is not None and path.is_file():
                    disk_futs[name] = _BG_EXECUTOR.submit(_deserialize_and_store, keys[name], path)
        for name, fut in disk_futs.items():
            found[name] = fut.result()

        # Lower any remaining cold executables on main thread, then compile in parallel C++ threads.
        missing = [name for name in ("start", "packet", "advance") if found[name] is None]
        compile_futs: dict[str, concurrent.futures.Future[Any]] = {}
        if missing:
            words_s, roots_s, deals_s, state_s, prepared_s, pending_s, actions_s = _abstract_specs(
                self._tokens_bf16, n
            )
            fn_specs = {
                "start": (start_jit, (words_s,)),
                "packet": (self._packet, (state_s, pending_s)),
                "advance": (
                    self._advance,
                    (roots_s, deals_s, state_s, prepared_s, pending_s, actions_s),
                ),
            }
            for name in missing:
                fn, specs = fn_specs[name]
                lowered = fn.lower(*specs)
                compile_futs[name] = _BG_EXECUTOR.submit(
                    _compile_and_store, keys[name], lowered, paths[name]
                )

        if "packet" in compile_futs:
            self._pending_packet = compile_futs["packet"]
        else:
            self._active_packet = found["packet"]
        if "advance" in compile_futs:
            self._pending_advance = compile_futs["advance"]
        else:
            self._active_advance = found["advance"]
        if "start" in compile_futs:
            return compile_futs["start"].result()
        return found["start"]

    def _activate_bucket(self, target: int) -> None:
        if self._torch_device.type != "cuda":
            self._active_packet = self._packet
            self._active_advance = self._advance
            return
        pkt_key = self._cache_key("packet", target)
        adv_key = self._cache_key("advance", target)

        bg_key = (self._device.platform, int(self._device.id), self._tokens_bf16, target)
        with _CACHE_LOCK:
            bg_fut = _BG_LOAD_FUTURES.get(bg_key)
        if bg_fut is not None:
            bg_fut.result()

        proc_key = (self._device_index, self._tokens_bf16, target)
        with _CACHE_LOCK:
            proc = _PRECOMPILE_PROCS.pop(proc_key, None)
        if proc is not None:
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.terminate()

        with _CACHE_LOCK:
            pkt_fn = _COMPILED_CACHE.get(pkt_key)
            adv_fn = _COMPILED_CACHE.get(adv_key)

        pkt_path = _aot_path(self._fingerprint, "packet", target)
        adv_path = _aot_path(self._fingerprint, "advance", target)
        futs: dict[str, concurrent.futures.Future[Any]] = {}
        if pkt_fn is None and pkt_path is not None and pkt_path.is_file():
            futs["packet"] = _BG_EXECUTOR.submit(_deserialize_and_store, pkt_key, pkt_path)
        if adv_fn is None and adv_path is not None and adv_path.is_file():
            futs["advance"] = _BG_EXECUTOR.submit(_deserialize_and_store, adv_key, adv_path)
        if "packet" in futs:
            pkt_fn = futs["packet"].result()
        if "advance" in futs:
            adv_fn = futs["advance"].result()

        if pkt_fn is None or adv_fn is None:
            _, roots_s, deals_s, state_s, prepared_s, pending_s, actions_s = _abstract_specs(
                self._tokens_bf16, target
            )
            cfuts: dict[str, concurrent.futures.Future[Any]] = {}
            if pkt_fn is None:
                cfuts["packet"] = _BG_EXECUTOR.submit(
                    _compile_and_store,
                    pkt_key,
                    self._packet.lower(state_s, pending_s),
                    pkt_path,
                )
            if adv_fn is None:
                cfuts["advance"] = _BG_EXECUTOR.submit(
                    _compile_and_store,
                    adv_key,
                    self._advance.lower(
                        roots_s, deals_s, state_s, prepared_s, pending_s, actions_s
                    ),
                    adv_path,
                )
            if "packet" in cfuts:
                pkt_fn = cfuts["packet"].result()
            if "advance" in cfuts:
                adv_fn = cfuts["advance"].result()

        self._active_packet = pkt_fn
        self._active_advance = adv_fn
        self._pending_packet = None
        self._pending_advance = None

    def _compact(self, active_lanes: torch.Tensor, target: int) -> None:
        n_active = active_lanes.numel()
        live_mask = np.zeros((self._lane_size,), dtype=np.bool_)
        live_mask[active_lanes.numpy()] = True
        lane_slots = self._lane_to_slot.numpy()
        retired_lanes = np.flatnonzero((~live_mask) & (lane_slots >= 0))
        if retired_lanes.size > 0:
            scores, winds, done, truncated = jax.device_get(
                (
                    self._state.round_state.score,
                    self._state.round_state.init_wind,
                    self._state.terminated,
                    self._state.truncated,
                )
            )
            r_done = done[retired_lanes]
            r_trunc = truncated[retired_lanes]
            if not r_done.all() or r_trunc.any():
                raise RuntimeError("MahJax returned an incomplete or truncated match")
            orig_slots = lane_slots[retired_lanes]
            self._final_scores[orig_slots] = scores[retired_lanes]
            self._final_winds[orig_slots] = winds[retired_lanes]
            self._final_done[orig_slots] = True
            pad_lane = int(retired_lanes[0])
        else:
            pad_candidates = np.flatnonzero(~live_mask)
            pad_lane = int(pad_candidates[0])

        gather_np = np.full((target,), pad_lane, dtype=np.int32)
        gather_np[:n_active] = active_lanes.numpy().astype(np.int32)
        gather_jax = jax.device_put(jnp.asarray(gather_np), self._device)

        self._roots = self._roots[gather_jax]
        self._deals = self._deals[gather_jax]
        self._state = jax.tree.map(lambda a: a[gather_jax], self._state)
        self._prepared = jax.tree.map(lambda a: a[gather_jax], self._prepared)
        self._pending_refill = self._pending_refill[gather_jax]

        new_lane_to_slot = torch.full((target,), -1, dtype=torch.int64)
        new_lane_to_slot[:n_active] = self._lane_to_slot[active_lanes]
        self._lane_to_slot = new_lane_to_slot
        self._slot_to_lane.fill_(-1)
        self._slot_to_lane[new_lane_to_slot[:n_active]] = torch.arange(n_active, dtype=torch.int64)
        self._lane_size = target
        self._action_buf = torch.zeros((target,), dtype=torch.int32, device=self._torch_device)
        self._activate_bucket(target)

    def batch(self) -> ArenaBatch | None:
        if self._pending_packet is not None:
            self._active_packet = self._pending_packet.result()
            self._pending_packet = None
        metadata, tokens, actions = self._active_packet(self._state, self._pending_refill)
        seats, counts, playing, pending = torch.from_dlpack(metadata).cpu().unbind(dim=1)
        if bool(pending.any()):
            self._prepared, self._pending_refill = self._refill_all(
                self._roots, self._deals, self._prepared, self._pending_refill
            )
        active = playing.nonzero(as_tuple=True)[0]
        if active.numel() == 0:
            self._last_active_lanes = None
            return None
        if self._step_count >= 4096:
            raise RuntimeError("MahJax match did not finish within 4096 decisions")
        if bool((counts[active] == 0).any()):
            raise RuntimeError("MahJax returned an active seat with no legal action")
        self._last_active_lanes = active
        width = int(counts.max())
        tokens_t = torch.from_dlpack(tokens)
        actions_t = torch.from_dlpack(actions)[:, :width]
        if active.numel() == self._lane_size:
            return ArenaBatch(self._lane_to_slot, seats, tokens_t, actions_t, legal_counts=counts)
        index = active.to(tokens_t.device)
        return ArenaBatch(
            self._lane_to_slot[active],
            seats[active],
            tokens_t[index],
            actions_t[index],
            legal_counts=counts[active],
            device_slot=index,
        )

    def step(
        self, slots: torch.Tensor, ids: torch.Tensor, device_slot: torch.Tensor | None = None
    ) -> None:
        if slots.numel() == self._lane_size:
            self._action_buf.copy_(ids)
        else:
            self._action_buf.zero_()
            if device_slot is not None:
                slot_index = device_slot
            else:
                slot_index = self._slot_to_lane[slots].to(ids.device)
            self._action_buf.index_copy_(0, slot_index, ids)
        if self._pending_advance is not None:
            self._active_advance = self._pending_advance.result()
            self._pending_advance = None
        actions = jax.dlpack.from_dlpack(self._action_buf, copy=False)
        self._deals, self._state, self._prepared, self._pending_refill = self._active_advance(
            self._roots,
            self._deals,
            self._state,
            self._prepared,
            self._pending_refill,
            actions,
        )
        self._step_count += 1
        active = self._last_active_lanes
        if active is not None:
            target = _compact_target(self._lane_size, active.numel())
            if target is not None:
                self._compact(active, target)

    def outcomes(self) -> tuple[torch.Tensor, torch.Tensor]:
        # MahJax settles leftover riichi sticks before marking the round terminal.
        # Use the settled score so reported points include those sticks.
        lane_slots = self._lane_to_slot.numpy()
        live_lanes = np.flatnonzero(lane_slots >= 0)
        if live_lanes.size > 0:
            scores, winds, done, truncated = jax.device_get(
                (
                    self._state.round_state.score,
                    self._state.round_state.init_wind,
                    self._state.terminated,
                    self._state.truncated,
                )
            )
            l_done = done[live_lanes]
            l_trunc = truncated[live_lanes]
            if not l_done.all() or l_trunc.any():
                raise RuntimeError("MahJax returned an incomplete or truncated match")
            orig_slots = lane_slots[live_lanes]
            self._final_scores[orig_slots] = scores[live_lanes]
            self._final_winds[orig_slots] = winds[live_lanes]
            self._final_done[orig_slots] = True
        if not self._final_done.all():
            raise RuntimeError("MahJax returned an incomplete or truncated match")
        order = np.lexsort((self._final_winds, -self._final_scores), axis=1)
        ranks = np.empty_like(self._final_scores)
        np.put_along_axis(ranks, order, np.arange(1, 5, dtype=np.int32)[None, :], axis=1)
        return torch.from_numpy(self._final_scores * 100), torch.from_numpy(ranks)


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--precompile":
    raise SystemExit(_precompile_bucket_cli(int(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4])))
