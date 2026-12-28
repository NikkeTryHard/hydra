"""Production Clean Pure Zero-RL v7.2-Clean TPU Training Entrypoint.

Supports:
- 1:1 CUDA-compatible F32 safetensors checkpoints with atomic fsync + __metadata__ + canary logit hash.
- Full Tier-2 Pallas Mosaic TPU SOL kernels (exact sigmoid + FP32 b_graph).
- Exact B1 / max(N_unseen, 1) normalization, Event-GRU kPubEvChi=3, safe_clamped_st, dual_clip-DR.
- Per-Head Pion(2,3) + Whole-Matrix Pion(3,2), True Full-Network Cautious-AdamW (--no-muon), Hyperball.
- Forward-KL EMAgnet, VRPO v2 two-timescale LR, Decaying Clip, ADR-026 4-cat entropy floor.
- crn_group=4 exact wall-luck LOO, persistent hanchan-scoped PFSP league (>=25% 1v3), optional V_GRP.
- Flat-Pool Horizon-Independent Stratified Bernoulli G1-TV (0% held-out leakage, 0 length bias).
- Preemption-proof resume_bundle/ (actor/privq latest+ema+eval_ema, opt_state, tv_ring, rng_key,
  TETHER EB cstar EMAs, league pool, start_gen-salted pool seed, SIGTERM/SIGINT graceful flush).
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import dataclasses
import hashlib
import inspect
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

_DEFAULT_SCOPED_VMEM_KIB = 98304
_scoped_vmem_kib = str(_DEFAULT_SCOPED_VMEM_KIB)
for _arg_idx, _arg in enumerate(sys.argv[1:], start=1):
    if _arg.startswith("--scoped-vmem-kib="):
        _scoped_vmem_kib = _arg.split("=", 1)[1]
    elif _arg == "--scoped-vmem-kib" and _arg_idx + 1 < len(sys.argv):
        _scoped_vmem_kib = sys.argv[_arg_idx + 1]
_cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
if "xla_tpu_scoped_vmem_limit_kib" not in _cur_libtpu:
    os.environ["LIBTPU_INIT_ARGS"] = (
        _cur_libtpu + f" --xla_tpu_scoped_vmem_limit_kib={_scoped_vmem_kib}"
    ).strip()
if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
    os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    GRAPH_EDGE_TYPES_DIRECTED,
    READOUT_MODE_EDIT,
    READOUT_MODE_PER_TILE,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    KernelBackend,
    V72ModelConfig,
    V72RlConfig,
    default_max_events_for_wire,
    detect_tpu_kernel_config,
    edm2_key_for_sigma,
    infer_model_cfg_from_ckpt,
    parse_edm2_sigmas,
    parse_multi_utility_mix,
    payoff_vector,
    payoff_vector_f64,
    resolve_default_vgrp_ckpt,
)
from hydra3_tpu.eval_tpu import evaluate_h2h_tpu
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.optim import resolve_opt_mode
from hydra3_tpu.s3_symmetry import project_s3_equiv_params
from hydra3_tpu.safetensors_io import (
    CAND_TARGET_KEYS,
    READING_HEAD_KEYS,
    compute_canary_logit_hash,
    count_params,
    ensure_cand_target_params,
    ensure_reading_head_params,
    get_git_sha,
    init_model_params,
    load_opt_state_safetensors,
    load_safetensors_metadata,
    load_safetensors_params,
    opt_state_to_numpy,
    params_to_numpy_f32,
    save_opt_state_numpy,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    ensure_actor_qpub_params,
    ensure_draw_cv37_params,
    make_initial_train_state,
    prune_edm2_step_snapshots,
)
from safetensors import safe_open as st_safe_open


def _resolve_git_sha() -> str:
    """Resolve short git SHA via HYDRA3_GIT_SHA, safetensors_io.get_git_sha, or git rev-parse."""
    env_sha = os.environ.get("HYDRA3_GIT_SHA", "").strip()
    if env_sha and env_sha.lower() != "unknown":
        return env_sha
    sha = get_git_sha()
    if sha and sha.lower() != "unknown":
        return sha
    for cwd_cand in (Path(__file__).resolve().parents[2], Path.cwd()):
        try:
            out = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(cwd_cand),
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            got = out.decode("utf-8", errors="ignore").strip()
            if got:
                return got
        except (OSError, subprocess.SubprocessError):
            continue
    return "unknown"


def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def derive_pool_seed(base_seed: int, start_gen: int) -> int:
    """Salt pool RNG seed with start_gen so resumed runs NEVER replay gen-1 walls."""
    if start_gen <= 1:
        return int(base_seed)
    mixed = _splitmix64(
        int(base_seed) ^ ((int(start_gen) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    )
    return int(mixed & 0x7FFFFFFF)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(dir_path: Path) -> None:
    try:
        dir_fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def _link_or_copy_atomic(src: Path, dst: Path) -> None:
    """Atomically publish `src` to `dst` via hardlink (0 extra space) or fsynced copy fallback."""
    src_real = src.resolve(strict=True)
    if not dst.is_symlink() and dst.exists():
        with contextlib.suppress(OSError):
            if os.path.samefile(src_real, dst):
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    if tmp.exists() or tmp.is_symlink():
        with contextlib.suppress(OSError):
            tmp.unlink()
    try:
        try:
            os.link(src_real, tmp)
        except OSError:
            shutil.copy2(src_real, tmp)
            with tmp.open("rb") as f:
                os.fsync(f.fileno())
        os.replace(tmp, dst)
        _fsync_dir(dst.parent)
    except BaseException:
        if tmp.exists() or tmp.is_symlink():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def _should_run_inline_eval(
    gen: int, *, eval_every: int, target_gens: int, preempt_requested: bool
) -> bool:
    """Return True when inline TPU H2H eval should run (skipped on preemption to flush immediately)."""
    return (
        (not preempt_requested) and eval_every > 0 and (gen % eval_every == 0 or gen == target_gens)
    )


def _should_flush_periodic_bundle(
    gen: int, *, save_every: int, target_gens: int, best_improved: bool
) -> bool:
    """Return True when periodic or milestone checkpoint bundle flush should run at `gen`."""
    return (save_every > 0 and gen % save_every == 0) or gen == target_gens or best_improved


def _should_save_soup_snapshot(
    gen: int,
    *,
    soup_save_every: int,
    soup_start_frac: float,
    target_gens: int,
    ran_inline_eval: bool = False,
    preempt_requested: bool = False,
) -> bool:
    """Return True when a raw actor.latest endgame snapshot should be saved for model soup.

    Independent of ``ran_inline_eval`` because soup snapshots save raw ``actor.latest``
    rather than ``actor.ema``, ensuring eval-grid gens are never skipped in endgame series.
    """
    del ran_inline_eval
    if preempt_requested or soup_save_every <= 0 or target_gens <= 0:
        return False
    start_gen = max(1, round(float(target_gens) * float(soup_start_frac)))
    return gen >= start_gen and (gen % soup_save_every == 0 or gen == target_gens)


def _needs_preempt_flush(gen: int, *, preempt_requested: bool, last_saved_gen: int) -> bool:
    """Return True when preemption requires flushing a bundle not already flushed at `gen`."""
    return preempt_requested and last_saved_gen != gen


def _parse_float4(
    spec: str, *, allow_empty: bool = False
) -> tuple[float, float, float, float] | None:
    s = spec.strip()
    if not s:
        if allow_empty:
            return None
        raise ValueError("Expected 4 comma-separated floats, got empty string")
    parts = [float(tok.strip()) for tok in s.split(",") if tok.strip()]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 comma-separated floats, got {spec!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def parse_league_opp_weights(
    spec: str,
    league_ckpts: str,
    *,
    league_ckpt: str = "",
) -> list[float] | None:
    """Parse and normalize static `--league-opp-weights` (or return `None` when unset)."""
    s = str(spec).strip()
    if not s:
        return None
    ckpts = [tok.strip() for tok in str(league_ckpts).split(",") if tok.strip()]
    if not ckpts:
        raise ValueError("--league-opp-weights requires non-empty --league-ckpts")
    if str(league_ckpt).strip():
        raise ValueError(
            "--league-opp-weights cannot be combined with --league-ckpt; "
            "pass all weighted checkpoints via --league-ckpts"
        )
    if len(dict.fromkeys(ckpts)) != len(ckpts):
        raise ValueError("--league-opp-weights requires unique checkpoints in --league-ckpts")
    raw_tokens = [tok.strip() for tok in s.split(",")]
    if any(not tok for tok in raw_tokens):
        raise ValueError(f"--league-opp-weights contains empty entry: {spec!r}")
    raw: list[float] = []
    for tok in raw_tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise ValueError(
                f"--league-opp-weights contains non-numeric value {tok!r} in {spec!r}"
            ) from exc
        if (not math.isfinite(val)) or val < 0.0:
            raise ValueError(
                f"--league-opp-weights values must be finite and >= 0, got {tok!r} in {spec!r}"
            )
        raw.append(val)
    if len(raw) != len(ckpts):
        raise ValueError(
            f"--league-opp-weights count ({len(raw)}) must match "
            f"--league-ckpts count ({len(ckpts)})"
        )
    sum_w = float(sum(raw))
    if (not math.isfinite(sum_w)) or sum_w <= 0.0:
        raise ValueError(
            f"--league-opp-weights must have finite sum > 0, got sum={sum_w!r} from {spec!r}"
        )
    return [w / sum_w for w in raw]


def _pool_cls_supports_kwarg(pool_cls: Any, attr_name: str, kwarg_name: str) -> bool:
    """Detect nanobind / Python MahCuTpuPool constructor kwarg support safely."""
    if hasattr(pool_cls, attr_name):
        return True
    init_fn = getattr(pool_cls, "__init__", None)
    if init_fn is not None:
        if kwarg_name in (getattr(init_fn, "__doc__", "") or ""):
            return True
        try:
            params = inspect.signature(init_fn).parameters
            if kwarg_name in params:
                return True
        except (TypeError, ValueError):
            pass
    return False


def create_mahcu_tpu_pool(
    pool_cls: Any,
    tables_dir: str,
    batch_per_cohort: int,
    num_cohorts: int,
    cpu_threads: int,
    seed: int,
    rank: int,
    tc_mult: int,
    *,
    privq_factorization_a: bool = False,
    crn_group: int = 1,
    fork_per_seat_draw_queues: bool = True,
    enable_aivat_vr2: bool = False,
    wire_version: int = 6,
    packed_tok_pub: bool = False,
) -> Any:
    """Construct `MahCuTpuPool` with graceful backward compat for older `.so` when VR-2/v7.3/packed is off."""
    supports_aivat = _pool_cls_supports_kwarg(pool_cls, "enable_aivat_vr2", "enable_aivat_vr2")
    supports_psq = _pool_cls_supports_kwarg(
        pool_cls, "fork_per_seat_draw_queues", "fork_per_seat_draw_queues"
    )
    supports_wv = _pool_cls_supports_kwarg(pool_cls, "wire_version", "wire_version")
    supports_ptok = _pool_cls_supports_kwarg(pool_cls, "packed_tok_pub", "packed_tok_pub")
    wv_i = int(wire_version)
    if enable_aivat_vr2 and (not supports_aivat):
        raise RuntimeError(
            "aivat_in_rl=True requires a _mahcu_tpu_ext build supporting enable_aivat_vr2; "
            "rebuild hydra3_tpu/cpp before running with --aivat-in-rl."
        )
    if wv_i >= 7 and (not supports_wv):
        raise RuntimeError(
            f"wire_version={wv_i} requires a _mahcu_tpu_ext build supporting wire_version; "
            "rebuild hydra3_tpu/cpp before running with --wire-version 7."
        )
    if packed_tok_pub and (not supports_ptok):
        raise RuntimeError(
            "packed_tok_pub=True requires a _mahcu_tpu_ext build supporting packed_tok_pub; "
            "rebuild hydra3_tpu/cpp before running with --packed-tok-pub."
        )
    kwargs: dict[str, Any] = {
        "privq_factorization_a": bool(privq_factorization_a),
        "crn_group": int(crn_group),
    }
    if supports_psq:
        kwargs["fork_per_seat_draw_queues"] = bool(fork_per_seat_draw_queues)
    if supports_aivat:
        kwargs["enable_aivat_vr2"] = bool(enable_aivat_vr2)
    if supports_wv:
        kwargs["wire_version"] = wv_i
    if packed_tok_pub:
        kwargs["packed_tok_pub"] = True
    return pool_cls(
        tables_dir,
        batch_per_cohort,
        num_cohorts,
        cpu_threads,
        seed,
        rank,
        tc_mult,
        **kwargs,
    )


def _normalize_pfsp_tier(scores: np.ndarray, mass: float, min_slot_weight: float) -> np.ndarray:
    """Normalize positive tier scores to exact `mass` while enforcing a per-slot floor.

    If all slots in the tier are zeroed (`sum(scores) <= 1e-12`), returns all-zero weights
    so callers route that mass back to Live Self-Play instead of reverting to 1/m uniform.
    """
    m = int(scores.size)
    if m <= 0 or mass <= 0.0:
        return np.zeros((max(0, m),), dtype=np.float64)
    s_pos = np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
    s_sum = float(np.sum(s_pos))
    if s_sum <= 1.0e-12:
        return np.zeros((m,), dtype=np.float64)
    active = s_pos > 0.0
    n_act = int(np.count_nonzero(active))
    floor_each = min(max(0.0, float(min_slot_weight)), float(mass) / float(n_act))
    rem_mass = max(0.0, float(mass) - float(n_act) * floor_each)
    probs = s_pos / s_sum
    return np.where(active, floor_each + rem_mass * probs, 0.0)


_DEFAULT_STYLE4: tuple[float, float, float, float] = (0.25, 0.20, 0.02, 0.13)
_STYLE4_SCALES: tuple[float, float, float, float] = (0.10, 0.08, 0.05, 0.04)
_STYLE4_VERSION: str = "hero_1p_v2"


def _sanitize_style4(
    vals: list[float] | tuple[float, ...],
    *,
    style4_version: str = "",
) -> list[float]:
    """Sanitize a 4D style vector into canonical 1-player per-kyoku Hero rates (Algo-BUG-1).

    Canonical units: `[hero_call_rate, hero_riichi_rate, hero_dama_win_share, hero_dealin_per_kyoku]`.
    Legacy `v1` metadata/resume vectors that mixed per-opp `riichi_rate` (`> 0.55`) or 4-player
    table `dealin_per_kyoku` (`> 0.30`) are converted/sanitized so anchors and dynamic snapshots
    always occupy the same unit space.
    """
    if len(vals) != 4:
        return list(_DEFAULT_STYLE4)
    out = [
        float(v) if (isinstance(v, (int, float)) and np.isfinite(float(v))) else _DEFAULT_STYLE4[i]
        for i, v in enumerate(vals)
    ]
    if style4_version != _STYLE4_VERSION:
        # Detect legacy per-opp call/riichi (e.g. [0.125, 0.900, 0.02, 0.511]) vs 1-player rates.
        if out[1] > 0.55:
            out[0] = _DEFAULT_STYLE4[0]
            out[1] = _DEFAULT_STYLE4[1]
        if out[3] > 0.30:
            out[3] = out[3] * 0.25
    return [min(1.0, max(0.0, float(v))) for v in out]


def _extract_style4_from_metrics(m: dict[str, Any]) -> list[float]:
    """Extract unified 1-player per-kyoku Hero 4D style vector from generation metrics (Algo-BUG-1).

    Order: `[hero_call_rate, hero_riichi_rate, hero_dama_win_share, hero_dealin_per_kyoku]`.
    Never mixes per-opp call/riichi rates or unscaled 4-player table Ron rates.
    """
    if "hero_call_rate" in m and np.isfinite(float(m["hero_call_rate"])):
        h_call = float(m["hero_call_rate"])
    else:
        raw_r = float(m.get("riichi_rate", 0.0))
        h_call = (
            float(m["call_rate"])
            if ("call_rate" in m and np.isfinite(float(m["call_rate"])) and raw_r <= 0.55)
            else _DEFAULT_STYLE4[0]
        )

    if "hero_riichi_rate" in m and np.isfinite(float(m["hero_riichi_rate"])):
        h_rii = float(m["hero_riichi_rate"])
    else:
        raw_r = float(m.get("riichi_rate", -1.0))
        h_rii = raw_r if (0.0 <= raw_r <= 0.55 and np.isfinite(raw_r)) else _DEFAULT_STYLE4[1]

    h_dama = _DEFAULT_STYLE4[2]
    for k_dama in ("hero_dama_win_share", "dama_win_share", "dama_rate", "dama_win_rate"):
        if k_dama in m and np.isfinite(float(m[k_dama])):
            h_dama = float(m[k_dama])
            break

    if "hero_dealin_per_kyoku" in m and np.isfinite(float(m["hero_dealin_per_kyoku"])):
        h_dealin = float(m["hero_dealin_per_kyoku"])
    elif "table_ron_per_kyoku" in m and np.isfinite(float(m["table_ron_per_kyoku"])):
        h_dealin = float(m["table_ron_per_kyoku"]) * 0.25
    elif "dealin_per_kyoku" in m and np.isfinite(float(m["dealin_per_kyoku"])):
        raw_dl = float(m["dealin_per_kyoku"])
        h_dealin = (raw_dl * 0.25) if raw_dl > 0.30 else raw_dl
    elif "dealin_rate" in m and np.isfinite(float(m["dealin_rate"])):
        raw_dl = float(m["dealin_rate"])
        h_dealin = (raw_dl * 0.25) if raw_dl > 0.30 else raw_dl
    else:
        h_dealin = _DEFAULT_STYLE4[3]

    return _sanitize_style4([h_call, h_rii, h_dama, h_dealin], style4_version=_STYLE4_VERSION)


def _extract_style4_from_metadata(path: str | Path | None) -> list[float]:
    """Extract & sanitize 1-player Hero 4D style vector from checkpoint metadata (Algo-BUG-1)."""
    if not path:
        return list(_DEFAULT_STYLE4)
    p = Path(path)
    if not p.is_file():
        return list(_DEFAULT_STYLE4)
    try:
        meta = load_safetensors_metadata(p)
    except (OSError, ValueError, RuntimeError):
        return list(_DEFAULT_STYLE4)
    s4_ver = str(meta.get("style4_version", "") or "").strip()
    raw_s4 = str(meta.get("style4", "") or "").strip()
    if raw_s4:
        try:
            parsed = json.loads(raw_s4) if raw_s4.startswith("[") else raw_s4.split(",")
            vals = [float(x) for x in parsed]
            if len(vals) == 4 and all(np.isfinite(vals)):
                return _sanitize_style4(vals, style4_version=s4_ver)
        except (ValueError, TypeError):
            pass
    keys = (
        ("hero_call_rate", "style_call", "call_rate"),
        ("hero_riichi_rate", "style_riichi", "riichi_rate"),
        ("hero_dama_win_share", "dama_win_share", "dama_rate", "dama_per_kyoku", "style_dama"),
        ("hero_dealin_per_kyoku", "style_dealin", "dealin_per_kyoku", "dealin_rate"),
    )
    out = list(_DEFAULT_STYLE4)
    for idx, cands in enumerate(keys):
        for k in cands:
            if k in meta:
                with contextlib.suppress(ValueError, TypeError):
                    v = float(meta[k])
                    if np.isfinite(v):
                        out[idx] = v
                        break
    return _sanitize_style4(out, style4_version=s4_ver)


def _select_4d_style_evict_idx(slot_style4: list[list[float]], n_pinned_anchors: int) -> int:
    """Pick dynamic slot in `range(n_pinned_anchors, n - 1)` with smallest NN standardized 4D dist.

    Computes standardized Euclidean distance with scales `(0.10, 0.08, 0.05, 0.04)` across ALL
    slots `0..n-1` (`j != i`), tie-breaking to the oldest slot and falling back cleanly to FIFO
    `n_pinned_anchors` when styles are missing or uninitialized.
    """
    n = len(slot_style4)
    start_i = max(0, int(n_pinned_anchors))
    if n <= start_i + 1:
        return min(start_i, max(0, n - 1))
    try:
        arr = np.asarray(slot_style4, dtype=np.float64)
    except (TypeError, ValueError):
        return start_i
    if arr.ndim != 2 or arr.shape != (n, 4) or (not bool(np.all(np.isfinite(arr)))):
        return start_i
    scales = np.asarray(_STYLE4_SCALES, dtype=np.float64)
    z = arr / scales[None, :]
    best_idx = start_i
    best_dist = float("inf")
    for i in range(start_i, n - 1):
        diff = z - z[i : i + 1]
        dists = np.sqrt(np.sum(diff * diff, axis=-1))
        dists[i] = float("inf")
        nn_d = float(np.min(dists))
        if nn_d < best_dist - 1.0e-12:
            best_dist = nn_d
            best_idx = i
    return best_idx


def _is_league_mature(
    *,
    from_scratch: bool,
    has_external_anchor: bool,
    gen: int,
    league_min_gen: int,
    metrics: Mapping[str, Any],
) -> bool:
    """Gate self-play league snapshot admission on maturity & non-degenerate play style (P0-5 L1)."""
    if (not from_scratch) or has_external_anchor:
        return True
    if int(gen) < int(league_min_gen):
        return False
    win_take = float(metrics.get("win_take_ratio", 0.0))
    hero_call_cur = float(metrics.get("hero_call_rate", 1.0))
    hero_riichi_cur = float(metrics.get("hero_riichi_rate", 0.0))
    return (win_take >= 0.85) and (hero_call_cur <= 0.55) and (hero_riichi_cur >= 0.15)


def _select_league_evict_idx(
    slot_pl_sum: Sequence[float],
    slot_eff_n: Sequence[float],
    slot_style4: list[list[float]],
    n_pinned_anchors: int,
    *,
    eb_prior_n: float = 50.0,
    dom_min_eff_n: float = 40.0,
    dom_pl_thr: float = 15.0,
) -> int:
    """Dominance-first league eviction (P0-5 L2): evict highest `pl_hat > +15` (`eff_n >= 40`) before 4D style."""
    n = min(len(slot_pl_sum), len(slot_eff_n), len(slot_style4))
    start_i = max(0, int(n_pinned_anchors))
    if n <= start_i + 1:
        return min(start_i, max(0, n - 1))
    prior_n = max(float(eb_prior_n), 1.0e-6)
    best_dom_idx = -1
    best_dom_pl = float("-inf")
    for i in range(start_i, n - 1):
        en = float(slot_eff_n[i])
        pl_hat = float(slot_pl_sum[i]) / (en + prior_n)
        if (
            en >= float(dom_min_eff_n)
            and pl_hat > float(dom_pl_thr)
            and pl_hat > best_dom_pl + 1.0e-12
        ):
            best_dom_pl = pl_hat
            best_dom_idx = i
    if best_dom_idx >= 0:
        return best_dom_idx
    return _select_4d_style_evict_idx(slot_style4, start_i)


def _find_proactive_purge_idx(
    slot_pl_sum: Sequence[float],
    slot_eff_n: Sequence[float],
    n_pinned_anchors: int,
    *,
    eb_prior_n: float = 50.0,
    purge_min_eff_n: float = 80.0,
    purge_pl_thr: float = 25.0,
) -> int | None:
    """Return highest-`pl_hat` dominated dynamic slot (`eff_n >= 80 & pl_hat > +25`) to purge (P0-5 L2)."""
    n = min(len(slot_pl_sum), len(slot_eff_n))
    start_i = max(0, int(n_pinned_anchors))
    if n <= max(1, start_i):
        return None
    prior_n = max(float(eb_prior_n), 1.0e-6)
    best_idx: int | None = None
    best_pl = float("-inf")
    for i in range(start_i, n):
        en = float(slot_eff_n[i])
        pl_hat = float(slot_pl_sum[i]) / (en + prior_n)
        if (
            en >= float(purge_min_eff_n)
            and pl_hat > float(purge_pl_thr)
            and pl_hat > best_pl + 1.0e-12
        ):
            best_pl = pl_hat
            best_idx = i
    return best_idx


def _update_league_slot_stats(
    slot_pl_sum: list[float],
    slot_eff_n: list[float],
    slot_games: list[float] | list[int],
    last_stats: dict[int, tuple[float, float]] | dict[int, tuple[float, int]],
    *,
    max_eff_n: float = 600.0,
) -> None:
    """Accumulate per-gen online 1v3-equiv PL120 stats with float per-seat `w_seat` weights & cap."""
    n_slots = len(slot_pl_sum)
    cap_n = float(max_eff_n)
    for s_id, (pl_sum_g, cnt_g) in last_stats.items():
        cnt_f = float(cnt_g)
        if 0 <= s_id < n_slots and cnt_f > 0.0:
            new_sum = float(slot_pl_sum[s_id]) + float(pl_sum_g)
            new_eff = float(slot_eff_n[s_id]) + cnt_f
            if cap_n > 0.0 and new_eff > cap_n:
                scale = cap_n / new_eff
                new_sum *= scale
                new_eff = cap_n
            slot_pl_sum[s_id] = new_sum
            slot_eff_n[s_id] = new_eff
            slot_games[s_id] = float(slot_games[s_id]) + cnt_f  # type: ignore[assignment]


def _evict_league_slot_stats(
    slot_pl_sum: list[float],
    slot_eff_n: list[float],
    slot_games: list[float] | list[int],
    evict_idx: int,
    slot_target_g: list[float] | None = None,
    slot_style4: list[list[float]] | None = None,
) -> None:
    """Keep per-slot PFSP, target-game deficit, and 4D style arrays aligned with `league_pool.pop`."""
    ei = int(evict_idx)
    if 0 <= ei < len(slot_pl_sum):
        slot_pl_sum.pop(ei)
    if 0 <= ei < len(slot_eff_n):
        slot_eff_n.pop(ei)
    if 0 <= ei < len(slot_games):
        slot_games.pop(ei)
    if slot_target_g is not None and 0 <= ei < len(slot_target_g):
        slot_target_g.pop(ei)
    if slot_style4 is not None and 0 <= ei < len(slot_style4):
        slot_style4.pop(ei)


def _compute_pfsp_weights(
    n_pool: int,
    anchor_weight: float = 0.35,
    *,
    has_anchor: bool = True,
    n_anchors: int = 1,
    slot_pl_sum: list[float] | np.ndarray | None = None,
    slot_games: list[int] | list[float] | np.ndarray | None = None,
    mode: str = "static",
    eb_prior_n: float = 50.0,
    pl_scale: float = 5.5,
    pfsp_power: float = 3.0,
    c_ucb: float = 0.25,
    lam_shor: float = 0.75,
    min_slot_weight: float | None = None,
    min_anchor_weight: float = 0.04,
    min_dynamic_weight: float = 0.0,
    anchor_relax_pl: float = 25.0,
    anchor_relax_span: float = 25.0,
    anchor_weight_floor: float = 0.40,
) -> np.ndarray:
    """Calibrated SHOR-PSRO / AlphaStar PFSP weights (adaptive hard-first + dom_gate + UCB or static)."""
    if n_pool <= 0:
        return np.zeros((0,), dtype=np.float64)
    k_anc = min(n_pool, max(0, int(n_anchors))) if has_anchor else 0

    if str(mode).strip().lower() == "adaptive":
        sums = np.zeros((n_pool,), dtype=np.float64)
        eff_n = np.zeros((n_pool,), dtype=np.float64)
        if slot_pl_sum is not None:
            s_arr = np.asarray(slot_pl_sum, dtype=np.float64).reshape(-1)
            take = min(n_pool, int(s_arr.size))
            if take > 0:
                sums[:take] = s_arr[:take]
        if slot_games is not None:
            g_arr = np.maximum(np.asarray(slot_games, dtype=np.float64).reshape(-1), 0.0)
            take = min(n_pool, int(g_arr.size))
            if take > 0:
                eff_n[:take] = g_arr[:take]

        prior_n = max(float(eb_prior_n), 1.0e-6)
        pl_hat = sums / (eff_n + prior_n)
        z = np.clip(pl_hat / max(float(pl_scale), 1.0e-6), -30.0, 30.0)
        p_win = 1.0 / (1.0 + np.exp(-z))
        f_hard = (1.0 - p_win) ** float(pfsp_power)
        dom_gate = np.where(
            eff_n >= 40.0,
            np.exp(-np.maximum(0.0, pl_hat - 15.0) / 5.0),
            1.0,
        )
        dom_gate = np.where((eff_n >= 60.0) & (pl_hat > 25.0), 0.0, dom_gate)
        if k_anc > 0:
            dom_gate[:k_anc] = np.maximum(dom_gate[:k_anc], 0.05)
        f_hard_gated = f_hard * dom_gate
        f_mean = max(float(np.mean(f_hard_gated)), 1.0e-9)
        total_eff_n = float(np.sum(eff_n))
        ucb = float(c_ucb) * np.sqrt(np.log(total_eff_n + 2.0) / (eff_n + 10.0))
        lam = min(1.0, max(0.0, float(lam_shor)))
        scores = lam * (f_hard_gated / f_mean) + (1.0 - lam) * dom_gate * (1.0 + ucb)

        if min_slot_weight is not None:
            floor_anc = max(0.0, float(min_slot_weight))
            floor_dyn = max(0.0, float(min_slot_weight))
        else:
            floor_anc = max(0.0, float(min_anchor_weight))
            floor_dyn = max(0.0, float(min_dynamic_weight))

        if k_anc <= 0:
            w = _normalize_pfsp_tier(scores, 1.0, min(floor_dyn, 1.0 / float(n_pool)))
        elif k_anc >= n_pool:
            w = _normalize_pfsp_tier(scores, 1.0, min(floor_anc, 1.0 / float(n_pool)))
        else:
            aw_base = max(0.0, min(1.0, float(anchor_weight)))
            min_anc_pl = float(np.min(pl_hat[:k_anc]))
            aw = aw_base
            if (min_anc_pl > float(anchor_relax_pl)) and (aw_base > float(anchor_weight_floor)):
                frac = min(
                    1.0,
                    (min_anc_pl - float(anchor_relax_pl)) / max(float(anchor_relax_span), 1.0e-6),
                )
                aw = aw_base - frac * (aw_base - float(anchor_weight_floor))
            w = np.zeros((n_pool,), dtype=np.float64)
            w[:k_anc] = _normalize_pfsp_tier(scores[:k_anc], aw, floor_anc)
            w[k_anc:] = _normalize_pfsp_tier(scores[k_anc:], 1.0 - aw, floor_dyn)
        return w

    if n_pool <= 1:
        return np.ones((1,), dtype=np.float64)

    if k_anc <= 0:
        # From-scratch dynamic self-play pool: NEVER pin index 0 forever at 35%!
        idx = np.arange(n_pool, dtype=np.float64)
        sub = 0.5 + 0.5 * (idx / float(max(1, n_pool - 1)))
        return sub / float(np.sum(sub))
    if k_anc >= n_pool:
        return np.full((n_pool,), 1.0 / float(n_pool), dtype=np.float64)
    w = np.zeros((n_pool,), dtype=np.float64)
    aw = max(0.0, min(1.0, float(anchor_weight)))
    w[:k_anc] = aw / float(k_anc)
    rem = 1.0 - aw
    n_snaps = n_pool - k_anc
    idx = np.arange(1, n_snaps + 1, dtype=np.float64)
    sub = 0.5 + 0.5 * (idx / float(max(1, n_snaps)))
    w[k_anc:] = rem * (sub / float(np.sum(sub)))
    return w


def _verify_resume_file_sha256(path: Path, expected_hashes: dict[str, str]) -> None:
    """Verify recorded SHA-256 before loading a resume_bundle file (prevents torn mid-SIGKILL resume)."""
    exp = expected_hashes.get(path.name)
    if not exp:
        return
    got = _sha256_file(path)
    if got != exp:
        raise RuntimeError(
            f"[RESUME] SHA-256 mismatch for {path}: got={got[:16]} expected={exp[:16]} "
            "(bundle was interrupted or corrupted; refusing torn resume!)"
        )


def save_resume_bundle_atomic(
    *,
    out_dir: Path,
    bundle_dir: Path,
    model_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]],
    opt_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]],
    ts_dict: dict[str, Any],
    meta_dict: dict[str, Any],
    stage_dir: Path | None = None,
    tv_ring_staged_path: Path | None = None,
    eval_ref_src: Path | None = None,
    league_dir: Path | None = None,
    active_league_paths: list[str] | None = None,
    bundle_only_model_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]] | None = None,
) -> dict[str, str]:
    """Atomically stage and swap a complete `resume_bundle/` with `resume_bundle.prev/` backup.

    All files (weights, optimizer states, TV ring, immutable `eval_ref.safetensors`, optional
    `league/` snapshots, `trainer_state.json`, and `checkpoint_meta.json` WRITTEN LAST) are
    fsynced inside `resume_bundle.tmp/` before swapping into `resume_bundle/`. Zero in-place
    tearing on SIGKILL or Colab preemption!
    """
    own_stage = stage_dir is None
    st_dir = bundle_dir.parent / f"{bundle_dir.name}.tmp" if stage_dir is None else Path(stage_dir)
    if own_stage and st_dir.exists():
        shutil.rmtree(st_dir)
    st_dir.mkdir(parents=True, exist_ok=True)

    file_hashes: dict[str, str] = {}
    for fname, np_blob, meta in model_blobs:
        p_st = st_dir / fname
        save_safetensors_numpy(p_st, np_blob, metadata=meta)
        file_hashes[fname] = _sha256_file(p_st)
    if bundle_only_model_blobs:
        for fname, np_blob, meta in bundle_only_model_blobs:
            p_st = st_dir / fname
            save_safetensors_numpy(p_st, np_blob, metadata=meta)
            file_hashes[fname] = _sha256_file(p_st)
    for fname, opt_blob, meta in opt_blobs:
        p_st = st_dir / fname
        save_opt_state_numpy(p_st, opt_blob, metadata=meta)
        file_hashes[fname] = _sha256_file(p_st)
    if tv_ring_staged_path is not None and tv_ring_staged_path.exists():
        p_tv_dst = st_dir / "tv_ring_state.npz"
        if tv_ring_staged_path.resolve() != p_tv_dst.resolve():
            _link_or_copy_atomic(tv_ring_staged_path, p_tv_dst)
        file_hashes["tv_ring_state.npz"] = _sha256_file(p_tv_dst)

    ref_cand = eval_ref_src if eval_ref_src is not None else (bundle_dir / "eval_ref.safetensors")
    if ref_cand.exists():
        p_ref_dst = st_dir / "eval_ref.safetensors"
        if ref_cand.resolve() != p_ref_dst.resolve():
            _link_or_copy_atomic(ref_cand, p_ref_dst)
        file_hashes["eval_ref.safetensors"] = _sha256_file(p_ref_dst)

    if league_dir is not None and league_dir.is_dir():
        st_league = st_dir / "league"
        raw_active = (
            active_league_paths
            if active_league_paths is not None
            else ts_dict.get("league_ckpt_paths")
        )
        if isinstance(raw_active, list):
            active_names: set[str] = set()
            for lp_str in raw_active:
                if not lp_str:
                    continue
                lp_p = Path(str(lp_str))
                if not lp_p.is_absolute():
                    if lp_p.parent in (Path("league"), Path(".")):
                        cand = league_dir / lp_p.name
                        if cand.exists():
                            active_names.add(cand.name)
                    elif (out_dir / lp_p).exists():
                        try:
                            if (out_dir / lp_p).resolve().parent == league_dir.resolve():
                                active_names.add((out_dir / lp_p).name)
                        except OSError:
                            pass
                else:
                    try:
                        if lp_p.resolve().parent == league_dir.resolve() and lp_p.exists():
                            active_names.add(lp_p.name)
                    except OSError:
                        pass
            league_files = [
                league_dir / nm for nm in sorted(active_names) if (league_dir / nm).exists()
            ]
        else:
            league_files = sorted(league_dir.glob("*.safetensors"))
        for lp in league_files:
            dst_lp = st_league / lp.name
            _link_or_copy_atomic(lp, dst_lp)
            file_hashes[f"league/{lp.name}"] = _sha256_file(dst_lp)

    cur_gen = int(meta_dict.get("gen", ts_dict.get("gen", 0)))
    ts_full = {**ts_dict, "gen": cur_gen, "file_sha256": file_hashes}
    _atomic_write_text(st_dir / "trainer_state.json", json.dumps(ts_full, indent=2))

    # Write checkpoint_meta.json LAST inside stage_dir before atomic swap!
    m_full = {**meta_dict, "gen": cur_gen, "file_sha256": file_hashes}
    m_txt = json.dumps(m_full, indent=2)
    _atomic_write_text(st_dir / "checkpoint_meta.json", m_txt)
    _atomic_write_text(st_dir / "CURRENT", f"{cur_gen}\n")
    _fsync_dir(st_dir)

    prev_dir = bundle_dir.parent / f"{bundle_dir.name}.prev"
    if prev_dir.exists():
        shutil.rmtree(prev_dir)
    if bundle_dir.exists():
        os.rename(bundle_dir, prev_dir)
    os.rename(st_dir, bundle_dir)
    _fsync_dir(bundle_dir.parent)

    # Publish root convenience model safetensors (zero-copy hardlink) and root checkpoint_meta.json LAST.
    for fname, _, _ in model_blobs:
        _link_or_copy_atomic(bundle_dir / fname, out_dir / fname)
    _atomic_write_text(out_dir / "checkpoint_meta.json", m_txt)
    return file_hashes


def load_and_verify_resume_bundle(resume_dir: str | Path) -> dict[str, Any]:
    """Fail-closed resume bundle verifier: checks manifest completeness, gen consistency, and SHA-256."""
    r_root = Path(resume_dir)
    if (r_root / "resume_bundle" / "checkpoint_meta.json").exists():
        r_bundle = r_root / "resume_bundle"
    elif (r_root / "resume_bundle.prev" / "checkpoint_meta.json").exists():
        r_bundle = r_root / "resume_bundle.prev"
    elif (r_root / "checkpoint_meta.json").exists() or (r_root / "trainer_state.json").exists():
        r_bundle = r_root
    else:
        raise FileNotFoundError(
            f"[RESUME] No resume_bundle or checkpoint_meta.json found under {r_root}"
        )

    meta_file = r_bundle / "checkpoint_meta.json"
    if not meta_file.exists():
        meta_file = r_root / "checkpoint_meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"[RESUME] Missing checkpoint_meta.json under {r_root}")
    meta_d = json.loads(meta_file.read_text(encoding="utf-8"))
    if "gen" not in meta_d:
        raise RuntimeError(f"[RESUME] checkpoint_meta.json missing 'gen': {meta_file}")
    meta_gen = int(meta_d["gen"])

    ts_d: dict[str, Any] = {}
    tstate_file = r_bundle / "trainer_state.json"
    if tstate_file.exists():
        ts_d = json.loads(tstate_file.read_text(encoding="utf-8"))
        if "gen" not in ts_d or int(ts_d["gen"]) != meta_gen:
            raise RuntimeError(
                f"[RESUME] Generation mismatch between trainer_state.json (gen={ts_d.get('gen')}) "
                f"and checkpoint_meta.json (gen={meta_gen}) in {r_bundle}; refusing torn resume!"
            )

    raw_hashes = meta_d.get("file_sha256")
    if not isinstance(raw_hashes, dict) or not raw_hashes:
        raise RuntimeError(
            f"[RESUME] checkpoint_meta.json missing non-empty 'file_sha256' manifest: {meta_file}"
        )
    expected_hashes = {str(k): str(v) for k, v in raw_hashes.items()}
    if ts_d and isinstance(ts_d.get("file_sha256"), dict):
        ts_hashes = {str(k): str(v) for k, v in ts_d["file_sha256"].items()}
        if ts_hashes != expected_hashes:
            raise RuntimeError(
                f"[RESUME] file_sha256 manifest mismatch between trainer_state.json and "
                f"checkpoint_meta.json in {r_bundle}; refusing torn resume!"
            )

    # Fail-closed verification of EVERY manifest file recorded in checkpoint_meta.json["file_sha256"].
    verified_paths: dict[str, Path] = {}
    for rel_name, exp_sha in expected_hashes.items():
        p_b = r_bundle / rel_name
        p_r = r_root / rel_name
        if p_b.exists():
            p_found = p_b
        elif p_r.exists():
            p_found = p_r
        else:
            raise FileNotFoundError(
                f"[RESUME] Missing required manifest file {rel_name!r} listed in "
                f"checkpoint_meta.json['file_sha256'] under {r_root}"
            )
        got_sha = _sha256_file(p_found)
        if got_sha != exp_sha:
            raise RuntimeError(
                f"[RESUME] SHA-256 mismatch for {p_found}: got={got_sha[:16]} expected={exp_sha[:16]} "
                "(bundle was interrupted or corrupted; refusing torn resume!)"
            )
        verified_paths[rel_name] = p_found

    from_scratch_meta = bool(meta_d.get("from_scratch", ts_d.get("from_scratch", False)))
    return {
        "root": r_root,
        "bundle_dir": r_bundle,
        "meta": meta_d,
        "trainer_state": ts_d,
        "gen": meta_gen,
        "from_scratch": from_scratch_meta,
        "file_sha256": expected_hashes,
        "verified_paths": verified_paths,
    }


_KL_REF_BUNDLE_CANDIDATES: tuple[str, ...] = (
    "actor.kl_ref.safetensors",
    "actor_kl_ref.safetensors",
    "kl_ref.safetensors",
)


def _find_resume_kl_ref(resume_dir: str | Path) -> Path | None:
    """Locate a persisted KL-reference checkpoint inside `resume_dir` (bundle, prev, or root)."""
    r_root = Path(resume_dir)
    for sub in (r_root / "resume_bundle", r_root / "resume_bundle.prev", r_root):
        for fname in _KL_REF_BUNDLE_CANDIDATES:
            cand = sub / fname
            if cand.is_file():
                return cand
    return None


def _resolve_new_stage_kl_ref_path(
    *,
    init_kl_ref_path: str,
    explicit_kl_ref_ckpt: str,
    kl_ref_frozen_bc: bool,
    init_actor_path: str,
) -> tuple[str, str]:
    """Resolve `init_kl_ref_path` on a cross-dir `--new-stage` reset.

    Returns ``(resolved_path, reason)``. When ``kl_ref_frozen_bc=True`` and
    ``--kl-ref-ckpt`` is empty, only reuses a carried-over ``actor.kl_ref.safetensors``
    whose metadata declares ``ema_kind == "kl_ref_frozen_bc"``; otherwise falls back
    cleanly to ``init_actor_path`` so an old NashPG/R-NaD RL reference cannot leak into
    a new Frozen-BC stage.
    """
    if not kl_ref_frozen_bc:
        return "", "cleared_non_frozen"
    explicit = str(explicit_kl_ref_ckpt).strip()
    if explicit:
        return explicit, "explicit_kl_ref_ckpt"
    cand = str(init_kl_ref_path).strip()
    if cand and Path(cand).is_file():
        try:
            meta = load_safetensors_metadata(cand)
        except (OSError, ValueError, RuntimeError):
            meta = {}
        ema_kind = str(meta.get("ema_kind", "") or "").strip()
        if ema_kind == "kl_ref_frozen_bc":
            return cand, "reused_frozen_bc_kl_ref"
        return str(init_actor_path).strip(), f"rejected_stale_ema_kind:{ema_kind or 'missing'}"
    return str(init_actor_path).strip(), "fallback_init_actor"


_PRESET_CHOICES: tuple[str, ...] = (
    "14m",
    "14m_rec",
    "18m",
    "21m",
    "27m",
    "54m",
    "fast12m",
    "5m",
    "5m_clean",
    "5m_rec",
    "5m_loop222",
    "w384_loop220",
    "5m_d8",
    "6m",
    "4m",
    "4m_nogru",
)


def _parse_meta_bool(raw: Any) -> bool:
    """Parse a boolean flag stored in safetensors metadata or JSON (`'1'`/`'true'`/`'yes'`)."""
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes")
    return bool(raw)


def _infer_ckpt_model_cfg(
    ckpt_path: str | Path,
    *,
    preset: str = "auto",
    is_priv_qcritic: bool = False,
) -> V72ModelConfig:
    """Infer full `V72ModelConfig` (preset, wire, S3, directed_graph_bias, readout, etc.) from safetensors."""
    with st_safe_open(str(ckpt_path), framework="numpy") as fh:
        keys = list(fh.keys())
        shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
        raw_meta = fh.metadata()
        metadata = dict(raw_meta) if raw_meta else {}
    if "enable_s3_equiv" not in metadata and "s3_equiv" in metadata:
        metadata["enable_s3_equiv"] = metadata["s3_equiv"]
    return infer_model_cfg_from_ckpt(
        keys,
        shapes,
        preset=preset,
        is_priv_qcritic=is_priv_qcritic,
        metadata=metadata,
    )


def _validate_league_anchor_cfg_compat(
    anc_path: str | Path,
    actor_cfg: V72ModelConfig,
) -> None:
    """Fail closed if a `--league-ckpt` / `--league-ckpts` anchor mismatches `actor_cfg`.

    League rollouts execute frozen anchors under the live actor's `actor_cfg`, so any
    architecture, readout, wire, or Event-GRU pooling mismatch would either crash or silently
    run wrong math; cross-architecture opponents must use `--eval-ref-ckpt` instead.
    """
    anc_str = str(anc_path)
    try:
        anc_cfg = _infer_ckpt_model_cfg(anc_str, preset="auto", is_priv_qcritic=False)
    except ValueError as exc:
        raise ValueError(
            f"[LEAGUE] Failed to infer compatible model config for --league-ckpt={anc_str!r} "
            f"(actor preset={actor_cfg.preset!r}): {exc}. League rollouts execute anchors under "
            "actor_cfg, so cross-arch anchors cannot be loaded into --league-ckpt / "
            "--league-ckpts; use --eval-ref-ckpt for cross-arch H2H evaluation."
        ) from exc

    raw_meta = load_safetensors_metadata(anc_str)
    meta_max_ev_raw = str(raw_meta.get("max_events", "") or "").strip()
    anc_max_events = int(meta_max_ev_raw) if meta_max_ev_raw.isdigit() else int(anc_cfg.max_events)

    checks: list[tuple[str, Any, Any]] = [
        ("width", int(anc_cfg.width), int(actor_cfg.width)),
        ("depth", int(anc_cfg.depth), int(actor_cfg.depth)),
        ("heads", int(anc_cfg.heads), int(actor_cfg.heads)),
        ("ff_dim", int(anc_cfg.ff_dim), int(actor_cfg.ff_dim)),
        ("enable_event_gru", bool(anc_cfg.enable_event_gru), bool(actor_cfg.enable_event_gru)),
        ("enable_attn_res", bool(anc_cfg.enable_attn_res), bool(actor_cfg.enable_attn_res)),
        ("enable_graph_bias", bool(anc_cfg.enable_graph_bias), bool(actor_cfg.enable_graph_bias)),
        ("rec_core_start", int(anc_cfg.rec_core_start), int(actor_cfg.rec_core_start)),
        ("rec_core_len", int(anc_cfg.rec_core_len), int(actor_cfg.rec_core_len)),
        ("rec_loops", int(anc_cfg.rec_loops), int(actor_cfg.rec_loops)),
        ("untie_loop_norms", bool(anc_cfg.untie_loop_norms), bool(actor_cfg.untie_loop_norms)),
        (
            "attnres_max_sources",
            int(anc_cfg.attnres_max_sources),
            int(actor_cfg.attnres_max_sources),
        ),
        (
            "pin_prelude_attnres",
            bool(anc_cfg.pin_prelude_attnres),
            bool(actor_cfg.pin_prelude_attnres),
        ),
        ("wire_version", int(anc_cfg.wire_version), int(actor_cfg.wire_version)),
        ("max_events", int(anc_max_events), int(actor_cfg.max_events)),
        ("enable_s3_equiv", bool(anc_cfg.enable_s3_equiv), bool(actor_cfg.enable_s3_equiv)),
        (
            "directed_graph_bias",
            bool(anc_cfg.directed_graph_bias),
            bool(actor_cfg.directed_graph_bias),
        ),
        ("enable_boardmix", bool(anc_cfg.enable_boardmix), bool(actor_cfg.enable_boardmix)),
        (
            "enable_cand_direct",
            bool(anc_cfg.enable_cand_direct),
            bool(actor_cfg.enable_cand_direct),
        ),
        (
            "retro_event_pool",
            bool(anc_cfg.retro_event_pool) and (not bool(anc_cfg.retro_event_residual)),
            bool(actor_cfg.retro_event_pool) and (not bool(actor_cfg.retro_event_residual)),
        ),
        ("readout_mode", str(anc_cfg.readout_mode), str(actor_cfg.readout_mode)),
    ]
    if (bool(anc_cfg.retro_event_residual) != bool(actor_cfg.retro_event_residual)) and (
        bool(anc_cfg.retro_event_residual) or bool(anc_cfg.retro_event_pool)
    ):
        checks.append(
            (
                "retro_event_residual",
                bool(anc_cfg.retro_event_residual),
                bool(actor_cfg.retro_event_residual),
            )
        )
    if READOUT_MODE_PER_TILE in (anc_cfg.readout_mode, actor_cfg.readout_mode):
        checks.append(
            (
                "readout_tile_slots",
                int(anc_cfg.readout_tile_slots),
                int(actor_cfg.readout_tile_slots),
            )
        )

    mismatches = [
        f"{name}: anchor={anc_val!r} != actor={act_val!r}"
        for name, anc_val, act_val in checks
        if anc_val != act_val
    ]
    if abs(float(anc_cfg.logit_softcap) - float(actor_cfg.logit_softcap)) > 1.0e-6:
        mismatches.append(
            f"logit_softcap: anchor={anc_cfg.logit_softcap!r} != actor={actor_cfg.logit_softcap!r}"
        )
    if mismatches:
        raise ValueError(
            f"[LEAGUE] Incompatible --league-ckpt anchor {anc_str!r} "
            f"(anchor preset={anc_cfg.preset!r} vs actor preset={actor_cfg.preset!r}); "
            f"mismatched fields: {', '.join(mismatches)}. "
            "League rollouts execute anchors under actor_cfg, so cross-arch anchors cannot be "
            "loaded into --league-ckpt / --league-ckpts; use --eval-ref-ckpt for cross-arch H2H."
        )


def resolve_privq_critic_perm24(
    args: argparse.Namespace,
    *,
    init_privq_path: str = "",
) -> bool:
    """Resolve effective PrivQ `critic_perm24` from CLI `--critic-perm24` and `--init-privq`."""
    want_perm24 = bool(getattr(args, "critic_perm24", False))
    ckpt_str = str(init_privq_path or "").strip()
    if not ckpt_str or not Path(ckpt_str).is_file():
        return want_perm24
    try:
        ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto", is_priv_qcritic=True)
    except ValueError:
        preset_fb = str(getattr(args, "privq_preset", "") or getattr(args, "preset", "")).strip()
        if preset_fb:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb, is_priv_qcritic=True)
        else:
            raise
    if ckpt_cfg.critic_perm24 and (not want_perm24):
        args.critic_perm24 = True
        print(
            f"[INIT-PRIVQ] Auto-enabled --critic-perm24=True from checkpoint "
            f"keys/metadata ({ckpt_str})",
            flush=True,
        )
        return True
    return want_perm24


CRITIC_ASSIGN4X4_WARMSTART_SCALE: float = 0.65


def resolve_privq_critic_assign4x4(
    args: argparse.Namespace,
    *,
    init_privq_path: str = "",
) -> bool:
    """Resolve effective PrivQ `critic_assign4x4` from CLI `--critic-assign4x4` and `--init-privq`."""
    want_assign4x4 = bool(getattr(args, "critic_assign4x4", False))
    ckpt_str = str(init_privq_path or "").strip()
    if not ckpt_str or not Path(ckpt_str).is_file():
        return want_assign4x4
    try:
        ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto", is_priv_qcritic=True)
    except ValueError:
        preset_fb = str(getattr(args, "privq_preset", "") or getattr(args, "preset", "")).strip()
        if preset_fb:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb, is_priv_qcritic=True)
        else:
            raise
    if ckpt_cfg.critic_assign4x4 and (not want_assign4x4):
        args.critic_assign4x4 = True
        print(
            f"[INIT-PRIVQ] Auto-enabled --critic-assign4x4=True from checkpoint "
            f"metadata ({ckpt_str})",
            flush=True,
        )
        return True
    return want_assign4x4


def maybe_rescale_privq_assign4x4_warmstart(
    privq_params: dict[str, jax.Array],
    privq_cfg: V72ModelConfig,
    *,
    source_ckpt_path: str = "",
    source_metadata: Mapping[str, Any] | None = None,
    is_resume: bool = False,
    scale: float = CRITIC_ASSIGN4X4_WARMSTART_SCALE,
    label: str = "INIT-PRIVQ",
) -> tuple[dict[str, jax.Array], bool]:
    """Apply one-time 0.65x warm-start rescale to `critic.{w,b}_rank4` on non-assign4x4 ckpt load.

    Reduces initial permanent-family logit overshoot when warm-starting `--critic-assign4x4` from a
    standard independent-rank4 PrivQ checkpoint. Strictly a no-op on resume, from-scratch init,
    when `critic_assign4x4` is disabled, or when the source checkpoint already has
    `critic_assign4x4="true"` metadata.
    """
    if (not privq_cfg.uses_critic_assign4x4) or is_resume:
        return privq_params, False
    ckpt_str = str(source_ckpt_path or "").strip()
    if source_metadata is None:
        if not ckpt_str or not Path(ckpt_str).is_file():
            return privq_params, False
        meta: Mapping[str, Any] = load_safetensors_metadata(ckpt_str)
    else:
        meta = source_metadata
    if _parse_meta_bool(meta.get("critic_assign4x4", False)):
        return privq_params, False
    if ("critic.w_rank4" not in privq_params) or ("critic.b_rank4" not in privq_params):
        return privq_params, False
    out = dict(privq_params)
    s_f = jnp.float32(scale)
    out["critic.w_rank4"] = (out["critic.w_rank4"].astype(jnp.float32) * s_f).astype(
        out["critic.w_rank4"].dtype
    )
    out["critic.b_rank4"] = (out["critic.b_rank4"].astype(jnp.float32) * s_f).astype(
        out["critic.b_rank4"].dtype
    )
    print(
        f"[{label}] Applied one-time {float(scale):.2f}x critic_assign4x4 warm-start rescale "
        f"to critic.w_rank4 & critic.b_rank4 (source={ckpt_str or '<metadata>'})",
        flush=True,
    )
    return out, True


def resolve_retro_event_pool(
    args: argparse.Namespace,
    *,
    init_actor_path: str = "",
    init_privq_path: str = "",
) -> bool:
    """Resolve effective `retro_event_pool` from CLI `--retro-event-pool` and init checkpoints."""
    want_retro = bool(getattr(args, "retro_event_pool", False))
    if want_retro:
        return True
    for label, ckpt_raw, is_pq in (
        ("INIT-ACTOR", init_actor_path, False),
        ("INIT-PRIVQ", init_privq_path, True),
    ):
        ckpt_str = str(ckpt_raw or "").strip()
        if not ckpt_str or not Path(ckpt_str).is_file():
            continue
        try:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto", is_priv_qcritic=is_pq)
        except ValueError:
            preset_fb = (
                str(getattr(args, "privq_preset", "") or getattr(args, "preset", "")).strip()
                if is_pq
                else str(getattr(args, "preset", "") or "").strip()
            )
            if preset_fb:
                ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb, is_priv_qcritic=is_pq)
            else:
                raise
        if ckpt_cfg.retro_event_pool:
            args.retro_event_pool = True
            print(
                f"[{label}] Auto-enabled --retro-event-pool=True from checkpoint "
                f"metadata ({ckpt_str})",
                flush=True,
            )
            return True
    return False


def resolve_retro_event_residual(
    args: argparse.Namespace,
    *,
    init_actor_path: str = "",
    init_privq_path: str = "",
) -> bool:
    """Resolve effective `retro_event_residual` from CLI `--retro-event-residual` and init ckpts."""
    want_retro_res = bool(getattr(args, "retro_event_residual", False))
    if want_retro_res:
        return True
    for label, ckpt_raw, is_pq in (
        ("INIT-ACTOR", init_actor_path, False),
        ("INIT-PRIVQ", init_privq_path, True),
    ):
        ckpt_str = str(ckpt_raw or "").strip()
        if not ckpt_str or not Path(ckpt_str).is_file():
            continue
        try:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto", is_priv_qcritic=is_pq)
        except ValueError:
            preset_fb = (
                str(getattr(args, "privq_preset", "") or getattr(args, "preset", "")).strip()
                if is_pq
                else str(getattr(args, "preset", "") or "").strip()
            )
            if preset_fb:
                ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb, is_priv_qcritic=is_pq)
            else:
                raise
        if ckpt_cfg.retro_event_residual:
            args.retro_event_residual = True
            print(
                f"[{label}] Auto-enabled --retro-event-residual=True from checkpoint "
                f"keys/metadata ({ckpt_str})",
                flush=True,
            )
            return True
    return False


def resolve_actor_readout_cfg(
    args: argparse.Namespace,
    *,
    init_actor_path: str = "",
) -> tuple[str, int]:
    """Resolve effective Actor `(readout_mode, readout_tile_slots)` from CLI and `--init-actor`."""
    explicit: frozenset[str] = frozenset(getattr(args, "_explicit_arch_flags", ()))
    req_mode = str(getattr(args, "readout_mode", "auto") or "auto").strip().lower()
    req_slots = int(getattr(args, "readout_tile_slots", 20))
    if req_mode not in ("auto", READOUT_MODE_EDIT, READOUT_MODE_PER_TILE):
        raise ValueError(
            f"Unsupported --readout-mode={req_mode!r}; expected 'auto', "
            f"{READOUT_MODE_EDIT!r}, or {READOUT_MODE_PER_TILE!r}"
        )
    if req_slots not in (16, 20):
        raise ValueError(f"Unsupported --readout-tile-slots={req_slots!r}; expected 16 or 20")

    ckpt_str = str(init_actor_path or "").strip()
    ckpt_cfg: V72ModelConfig | None = None
    if ckpt_str and Path(ckpt_str).is_file():
        try:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto")
        except ValueError:
            preset_fb = str(getattr(args, "preset", "") or "").strip()
            if preset_fb:
                ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb)
            else:
                raise

    if req_mode == "auto":
        if ckpt_cfg is not None and ckpt_cfg.uses_per_tile_readout:
            ckpt_slots = int(ckpt_cfg.readout_tile_slots)
            if "readout_tile_slots" in explicit and req_slots != ckpt_slots:
                raise ValueError(
                    f"Explicit --readout-tile-slots={req_slots} conflicts with checkpoint "
                    f"readout_tile_slots={ckpt_slots} in {ckpt_str}"
                )
            eff_mode, eff_slots = READOUT_MODE_PER_TILE, ckpt_slots
        else:
            eff_mode, eff_slots = READOUT_MODE_EDIT, req_slots
    elif req_mode == READOUT_MODE_PER_TILE:
        if ckpt_cfg is not None and ckpt_cfg.uses_per_tile_readout:
            ckpt_slots = int(ckpt_cfg.readout_tile_slots)
            if "readout_tile_slots" in explicit and req_slots != ckpt_slots:
                raise ValueError(
                    f"Explicit --readout-tile-slots={req_slots} conflicts with checkpoint "
                    f"readout_tile_slots={ckpt_slots} in {ckpt_str}"
                )
            eff_mode, eff_slots = READOUT_MODE_PER_TILE, ckpt_slots
        else:
            eff_mode, eff_slots = READOUT_MODE_PER_TILE, req_slots
    else:
        eff_mode, eff_slots = READOUT_MODE_EDIT, req_slots

    if eff_mode == READOUT_MODE_PER_TILE:
        if float(getattr(args, "cand_target_weight", 0.0)) > 0.0:
            raise ValueError(
                "--cand-target-weight > 0 is incompatible with per_tile actor readout."
            )
        if float(getattr(args, "actor_qpub_rank4_weight", 0.0)) > 0.0:
            raise ValueError(
                "--actor-qpub-rank4-weight > 0 is incompatible with per_tile actor readout."
            )
    return eff_mode, eff_slots


def _cli_flag_explicit(argv: Sequence[str], *flags: str) -> bool:
    """Return True if any CLI option in `flags` was explicitly passed (exact or `--flag=val`)."""
    for tok in argv:
        if tok == "--":
            break
        for fl in flags:
            if tok == fl or tok.startswith(f"{fl}="):
                return True
    return False


def _reconcile_resume_arch_flags(
    args: argparse.Namespace,
    ts_d: dict[str, Any],
    meta_d: dict[str, Any],
    *,
    resume_dir: str | Path,
    allow_critic_assign4x4_transition: bool = False,
    privq_ckpt_path: str | Path | None = None,
) -> None:
    """Restore saved arch flags on `--resume-dir` or fail closed on explicit CLI conflict (P1-4)."""
    explicit: frozenset[str] = frozenset(getattr(args, "_explicit_arch_flags", ()))

    def _saved(key: str) -> tuple[bool, Any]:
        if key in ts_d and ts_d[key] is not None:
            return True, ts_d[key]
        if key in meta_d and meta_d[key] is not None:
            return True, meta_d[key]
        return False, None

    restored: list[str] = []

    has_arch, saved_arch_raw = _saved("arch")
    if has_arch:
        saved_arch = str(saved_arch_raw).strip()
        if saved_arch:
            if "preset" in explicit and str(args.preset) != saved_arch:
                raise ValueError(
                    f"[RESUME] Explicit --preset={args.preset!r} conflicts with checkpoint "
                    f"arch={saved_arch!r} in {resume_dir}"
                )
            if "preset" not in explicit and str(args.preset) != saved_arch:
                args.preset = saved_arch
                restored.append(f"preset={saved_arch}")

    has_privq, saved_privq_raw = _saved("privq_arch")
    if has_privq:
        saved_privq = str(saved_privq_raw).strip()
        if saved_privq:
            eff_privq = str(args.privq_preset).strip() or str(args.preset)
            if "privq_preset" in explicit and eff_privq != saved_privq:
                raise ValueError(
                    f"[RESUME] Explicit --privq-preset={args.privq_preset!r} conflicts with "
                    f"checkpoint privq_arch={saved_privq!r} in {resume_dir}"
                )
            if "privq_preset" not in explicit:
                target_privq_arg = "" if saved_privq == str(args.preset) else saved_privq
                if str(args.privq_preset) != target_privq_arg:
                    args.privq_preset = target_privq_arg
                    restored.append(f"privq_preset={saved_privq}")

    has_wv, saved_wv_raw = _saved("wire_version")
    if has_wv:
        saved_wv = int(saved_wv_raw)
        cur_wv = None if args.wire_version is None else int(args.wire_version)
        if "wire_version" in explicit and cur_wv != saved_wv:
            raise ValueError(
                f"[RESUME] Explicit --wire-version={args.wire_version} conflicts with checkpoint "
                f"wire_version={saved_wv} in {resume_dir}"
            )
        if "wire_version" not in explicit and cur_wv != saved_wv:
            args.wire_version = saved_wv
            restored.append(f"wire_version={saved_wv}")

    bool_specs: tuple[tuple[str, str, str], ...] = (
        ("no_event_gru", "no_event_gru", "--no-event-gru"),
        ("s3_equiv", "s3_equiv", "--s3-equiv"),
        ("directed_graph_bias", "directed_graph_bias", "--directed-graph-bias"),
        ("enable_boardmix", "enable_boardmix", "--enable-boardmix"),
        ("cand_direct", "cand_direct", "--cand-direct"),
        ("critic_perm24", "critic_perm24", "--critic-perm24"),
        ("retro_event_pool", "retro_event_pool", "--retro-event-pool"),
        ("retro_event_residual", "retro_event_residual", "--retro-event-residual"),
        ("privq_factorization_a", "privq_factorization_a", "--privq-factorization-a"),
    )
    for saved_key, attr_name, cli_flag in bool_specs:
        has_flag, saved_raw = _saved(saved_key)
        if not has_flag:
            continue
        saved_val = _parse_meta_bool(saved_raw)
        cur_raw = getattr(args, attr_name, None)
        cur_val = None if cur_raw is None else bool(cur_raw)
        if attr_name in explicit and cur_val != saved_val:
            raise ValueError(
                f"[RESUME] Explicit {cli_flag}={cur_val} conflicts with checkpoint "
                f"{saved_key}={saved_val} in {resume_dir}"
            )
        if attr_name not in explicit and cur_val != saved_val:
            setattr(args, attr_name, saved_val)
            restored.append(f"{attr_name}={saved_val}")

    has_assign4x4, saved_assign4x4_raw = _saved("critic_assign4x4")
    if has_assign4x4:
        saved_assign4x4 = _parse_meta_bool(saved_assign4x4_raw)
    else:
        ckpt_cand: Path | None = None
        if privq_ckpt_path is not None and str(privq_ckpt_path).strip():
            cand = Path(privq_ckpt_path)
            if cand.is_file():
                ckpt_cand = cand
        else:
            r_dir_p = Path(resume_dir)
            for rel in (
                Path("resume_bundle") / "privq.latest.safetensors",
                Path("resume_bundle.prev") / "privq.latest.safetensors",
                Path("privq.latest.safetensors"),
            ):
                cand = r_dir_p / rel
                if cand.is_file():
                    ckpt_cand = cand
                    break
        if ckpt_cand is not None:
            saved_assign4x4 = _parse_meta_bool(
                load_safetensors_metadata(ckpt_cand).get("critic_assign4x4", False)
            )
        else:
            saved_assign4x4 = False

    cur_assign4x4 = bool(getattr(args, "critic_assign4x4", False))
    explicit_assign4x4 = "critic_assign4x4" in explicit
    has_init_privq_override = bool(str(getattr(args, "init_privq", "") or "").strip())
    if allow_critic_assign4x4_transition:
        if explicit_assign4x4:
            if cur_assign4x4 != saved_assign4x4:
                print(
                    f"[RESUME] Allowing --new-stage transition critic_assign4x4: "
                    f"{saved_assign4x4} -> {cur_assign4x4} from {resume_dir}",
                    flush=True,
                )
        elif has_init_privq_override:
            # Explicit --init-privq overrides the bundle's PrivQ weights on --new-stage;
            # let resolve_privq_critic_assign4x4() inspect the effective init_privq_path.
            pass
        elif cur_assign4x4 != saved_assign4x4:
            args.critic_assign4x4 = saved_assign4x4
            restored.append(f"critic_assign4x4={saved_assign4x4}")
    else:
        if explicit_assign4x4 and cur_assign4x4 != saved_assign4x4:
            raise ValueError(
                f"[RESUME] Explicit --critic-assign4x4={cur_assign4x4} conflicts with checkpoint "
                f"critic_assign4x4={saved_assign4x4} in {resume_dir}"
            )
        if (not explicit_assign4x4) and cur_assign4x4 != saved_assign4x4:
            args.critic_assign4x4 = saved_assign4x4
            restored.append(f"critic_assign4x4={saved_assign4x4}")

    if bool(getattr(args, "critic_perm24", False)) and bool(
        getattr(args, "critic_assign4x4", False)
    ):
        raise ValueError(
            f"[RESUME] --critic-perm24 and --critic-assign4x4 are mutually exclusive in {resume_dir}"
        )

    has_rm, saved_rm_raw = _saved("readout_mode")
    if has_rm:
        saved_rm = str(saved_rm_raw).strip().lower()
        if saved_rm in (READOUT_MODE_EDIT, READOUT_MODE_PER_TILE):
            cur_rm = str(getattr(args, "readout_mode", "auto")).strip().lower()
            if "readout_mode" in explicit and cur_rm != "auto" and cur_rm != saved_rm:
                raise ValueError(
                    f"[RESUME] Explicit --readout-mode={args.readout_mode!r} conflicts with "
                    f"checkpoint readout_mode={saved_rm!r} in {resume_dir}"
                )
            if cur_rm != saved_rm:
                args.readout_mode = saved_rm
                restored.append(f"readout_mode={saved_rm}")

    has_rts, saved_rts_raw = _saved("readout_tile_slots")
    if has_rts:
        saved_rts = int(saved_rts_raw)
        if saved_rts in (16, 20):
            cur_rts = int(getattr(args, "readout_tile_slots", 20))
            if "readout_tile_slots" in explicit and cur_rts != saved_rts:
                raise ValueError(
                    f"[RESUME] Explicit --readout-tile-slots={cur_rts} conflicts with checkpoint "
                    f"readout_tile_slots={saved_rts} in {resume_dir}"
                )
            if "readout_tile_slots" not in explicit and cur_rts != saved_rts:
                args.readout_tile_slots = saved_rts
                restored.append(f"readout_tile_slots={saved_rts}")

    if restored:
        print(f"[RESUME] Restored arch flags from checkpoint: {', '.join(restored)}", flush=True)


def _normalize_optional_ckpt_path(raw: Any) -> str:
    """Normalize empty / 'none' / 'null' (case-insensitive) optional checkpoint CLI values to ''."""
    s = str(raw or "").strip()
    return "" if s.lower() in ("", "none", "null") else s


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description="Hydra3 v7.2-Clean Pure Zero-RL TPU Trainer")
    p.add_argument("--preset", default="14m", choices=_PRESET_CHOICES)
    p.add_argument(
        "--privq-preset",
        type=str,
        default="",
        help=(
            "Optional independent V72ModelConfig preset for PrivQCritic "
            "(empty => match --preset; enables asymmetric Actor/PrivQ configs)."
        ),
    )
    p.add_argument(
        "--no-event-gru",
        action="store_true",
        default=False,
        help="Disable Event-GRU on Actor and PrivQCritic for 1-var ablations on any preset.",
    )
    p.add_argument(
        "--s3-equiv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override preset Option S3-C exact 6x suit-equivariance on Actor and PrivQCritic (default: inherit preset).",
    )
    p.add_argument(
        "--directed-graph-bias",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override preset 24-edge directed S_3-equivariant attention graph bias (default: inherit preset).",
    )
    p.add_argument(
        "--enable-boardmix",
        action="store_true",
        default=False,
        help="Enable suit-equivariant 4-stage BoardMix(C=64) stem enhancer.",
    )
    p.add_argument(
        "--cand-direct",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override preset 208-param FP32 direct cand_feat linear bypass in Actor EditScorer (default: inherit preset).",
    )
    p.add_argument(
        "--critic-perm24",
        action="store_true",
        default=False,
        help="Replace PrivQ ValueHead rank4 [16, W] with standalone 24-perm Birkhoff head [24, W] (doubly-stochastic marginals + 24-way joint terminal CE).",
    )
    p.add_argument(
        "--critic-assign4x4",
        action="store_true",
        default=False,
        help=(
            "Enable opt-in 4x4 permanent assignment-family terminal critic on existing PrivQ "
            "critic.{w,b}_rank4 head (Lean 4 Thm 90; zero new params; mutually exclusive with "
            "--critic-perm24)."
        ),
    )
    p.add_argument(
        "--retro-event-pool",
        action="store_true",
        default=False,
        help="Enable Breakthrough #4 Retrospective Event Pooling on Event-GRU tile tokens 0..33.",
    )
    p.add_argument(
        "--retro-event-residual",
        action="store_true",
        default=False,
        help=(
            "Enable Report #5 §§7.1-7.2 residual retro_alpha + right-censoring C_f * w_censor "
            "Retrospective Event Pooling on Event-GRU tile tokens 0..33 (exact 0.0 step-0 warm-start)."
        ),
    )
    p.add_argument(
        "--readout-mode",
        default="auto",
        choices=("auto", READOUT_MODE_EDIT, READOUT_MODE_PER_TILE),
        help=(
            "Actor action readout head: 'auto' infers from --init-actor/resume checkpoint "
            "(defaulting to 'edit_scorer' from scratch), or explicit 'edit_scorer'/'per_tile'."
        ),
    )
    p.add_argument(
        "--readout-tile-slots",
        type=int,
        default=20,
        choices=(16, 20),
        help="Per-tile readout slot count K_tile when readout_mode='per_tile' (16 or 20).",
    )
    p.add_argument(
        "--wire-version",
        type=int,
        default=None,
        choices=(6, 7, 8),
        help=(
            "Override preset observation/event wire version: 6=v7.2 (72 events), "
            "7=v7.3 (96 events + tok_ext/cand_feat), or 8=v6_ext16 (72 events + 16-col S3-equiv tok_ext)."
        ),
    )
    p.add_argument(
        "--packed-tok-pub",
        action="store_true",
        default=False,
        help=(
            "Opt-in Wave-145 bit-packed public token wire (tok_tile_u32 + tok_meta_u16, "
            "3.38x smaller H2D & -2.48 GB TPU HBM; requires --wire-version in (6, 8))."
        ),
    )
    p.add_argument(
        "--v73-new-layer-lr-mult",
        type=float,
        default=1.0,
        help="Initial LR multiplier for the 4 v7.3 zero-init tensors (linearly decays to 1.0 over warmup gens)",
    )
    p.add_argument(
        "--v73-new-layer-warmup-gens",
        type=int,
        default=320,
        help="Stage generations over which --v73-new-layer-lr-mult linearly decays to 1.0",
    )
    p.add_argument(
        "--v73-scratch-init",
        action="store_true",
        default=False,
        help="Use native non-zero scratch init (instead of warm-start zero-init) for the 4 v7.3 layers on --from-scratch runs",
    )
    p.add_argument("--backend", default="tier2", choices=("xla", "tier15", "tier2"))
    p.add_argument("--tables-dir", required=True, help="Path to mahcu/assets")
    p.add_argument(
        "--out-dir", required=True, help="Output directory for metrics, alerts, evals, checkpoints"
    )
    p.add_argument("--init-actor", default="", help="Initial actor F32 safetensors")
    p.add_argument("--init-privq", default="", help="Initial privq F32 safetensors")
    p.add_argument("--init-actor-ema", default="", help="Optional separate actor EMA safetensors")
    p.add_argument("--init-privq-ema", default="", help="Optional separate privq EMA safetensors")
    p.add_argument(
        "--init-eval-ema", default="", help="Optional separate decoupled eval EMA safetensors"
    )
    p.add_argument(
        "--init-actor-opt", default="", help="Optional actor optimizer state safetensors"
    )
    p.add_argument(
        "--init-privq-opt", default="", help="Optional privq optimizer state safetensors"
    )
    p.add_argument(
        "--resume-dir",
        default="",
        help="Preemption-proof resume directory (overrides init-* / start-gen)",
    )
    p.add_argument(
        "--from-scratch",
        action="store_true",
        help="Pure Zero-RL from random init (start with empty league_pool; never pin Gen-0 weights)",
    )
    p.add_argument(
        "--league-ckpt", default="", help="Frozen anchor opponent safetensors (e.g. zero_rl_s1_14m)"
    )
    p.add_argument(
        "--league-ckpts",
        default="",
        help="Optional comma-separated multi-anchor style opponent safetensors list",
    )
    p.add_argument(
        "--league-opp-weights",
        type=str,
        default="",
        help=(
            "Optional comma-separated non-negative finite floats (one per --league-ckpts entry); "
            "when non-empty, normalizes to sum 1.0 and overrides PFSP weights"
        ),
    )
    p.add_argument(
        "--league-anchor-weight",
        type=float,
        default=-1.0,
        help="Total PFSP probability mass for pinned anchors (<0 => 0.65 if >=2 anchors else 0.35)",
    )
    p.add_argument(
        "--eval-ref-ckpt",
        default="",
        help="Explicit pinned evaluation reference safetensors (excluded from league_pool)",
    )
    p.add_argument(
        "--eval-ref-label",
        default="",
        help="Optional ClearML opp_type label for inline H2H eval (empty => auto: champ_h2h / gen0_ref_h2h / s1_h2h)",
    )
    p.add_argument("--frozen-league-frac", type=float, default=0.375)
    p.add_argument(
        "--league-table-mix",
        default="",
        help="4self,3v1,2v2,1v3 mix (empty => respect --frozen-league-frac; never silently override 0.0)",
    )
    p.add_argument("--league-rotate-gens", type=int, default=24)
    p.add_argument(
        "--league-pfsp-mode",
        default="adaptive",
        choices=("adaptive", "static"),
        help="PFSP opponent weighting mode: adaptive SHOR-PSRO/AlphaStar PFSP or static recency",
    )
    p.add_argument("--league-mixed-table-frac", type=float, default=0.50)
    p.add_argument("--league-pfsp-prior-n", type=float, default=50.0)
    p.add_argument("--league-pfsp-eff-n-cap", type=float, default=600.0)
    p.add_argument("--league-pfsp-t-pl", type=float, default=5.5)
    p.add_argument("--league-pfsp-power", type=float, default=3.0)
    p.add_argument("--league-pfsp-c-ucb", type=float, default=0.25)
    p.add_argument("--league-pfsp-lam-shor-start", type=float, default=0.75)
    p.add_argument("--league-pfsp-lam-shor-end", type=float, default=0.95)
    p.add_argument("--league-min-anchor-weight", type=float, default=0.04)
    p.add_argument("--league-min-dynamic-weight", type=float, default=0.0)
    p.add_argument(
        "--league-anchor-relax-pl",
        type=float,
        default=25.0,
        help="Anchor PL120 threshold above which adaptive PFSP relaxes pinned anchor mass (default 25.0)",
    )
    p.add_argument(
        "--league-anchor-weight-floor",
        type=float,
        default=0.40,
        help="Minimum pinned anchor probability mass after adaptive PFSP relaxation (default 0.40)",
    )
    p.add_argument("--league-deficit-draw-prob", type=float, default=0.50)
    p.add_argument("--league-snapshot-every", type=int, default=160)
    p.add_argument("--league-max-pool", type=int, default=8)
    p.add_argument(
        "--league-min-gen",
        type=int,
        default=320,
        help=(
            "Minimum gen before admitting self-play snapshots on --from-scratch "
            "(defaults to 1280 when --from-scratch is set without explicit --league-min-gen; "
            "requires win_take_ratio >= 0.85, hero_call_rate <= 0.55, hero_riichi_rate >= 0.15)"
        ),
    )
    p.add_argument("--gens", type=int, default=2560)
    p.add_argument("--start-gen", type=int, default=1)
    p.add_argument("--batch-per-cohort", type=int, default=512)
    p.add_argument("--num-cohorts", type=int, default=2)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--pack-steps", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument(
        "--critic-epochs",
        type=int,
        default=0,
        help="0 => match ppo_epochs; >0 => independent critic epochs",
    )
    p.add_argument(
        "--num-minibatches", type=int, default=1, help="1 => TRUE 100%% on-policy 65,536 dec/step"
    )
    p.add_argument(
        "--actor-accum-gens",
        type=int,
        default=1,
        help="Accumulate exact on-policy actor grads over K gens",
    )
    p.add_argument("--critic-warmup-gens", type=int, default=15)
    p.add_argument("--lr-warmup-gens", type=int, default=40)
    p.add_argument("--actor-lr", type=float, default=8.0e-5)
    p.add_argument("--critic-lr", type=float, default=1.0e-4)
    p.add_argument(
        "--critic-lr-exp",
        type=float,
        default=1.0,
        help="Critic LR decay exponent (1.0 => matched v7.2.1; 0.5 => legacy two-timescale)",
    )
    p.add_argument("--lr-min-ratio", type=float, default=0.20)
    p.add_argument("--muon-lr-ratio", type=float, default=3.0)
    p.add_argument(
        "--core-muon-lr-mult",
        type=float,
        default=0.0,
        help="Tied-core Region-A/b_graph LR mult (0.0 => auto 1/sqrt(rec_loops) when looped, else 1.0)",
    )
    p.add_argument(
        "--loop-kd-weight",
        type=float,
        default=0.0,
        help="RLTT intermediate loop self-distillation KL(sg(pi^K)||pi^k) weight (0.0 => off)",
    )
    p.add_argument(
        "--muon-wd",
        type=float,
        default=0.01,
        help="Region-A Pion/Muon weight decay (automatically 0.0 when Soft-Hyperball is active)",
    )
    p.add_argument("--privq-ema-beta", type=float, default=0.95)
    p.add_argument("--clip-lo", type=float, default=0.04)
    p.add_argument("--clip-hi", type=float, default=0.06)
    p.add_argument(
        "--cispo-weight",
        type=float,
        default=0.0,
        help="CISPO detached clipped-IS surrogate blend in [0.0, 1.0] (0.0 => pure PPO/DAPO, 1.0 => pure CISPO)",
    )
    p.add_argument(
        "--cispo-eps-lo",
        type=float,
        default=-1.0,
        help="CISPO lower clip epsilon in (0.0, 1.0) (<0.0 => inherit --clip-lo)",
    )
    p.add_argument(
        "--cispo-eps-hi",
        type=float,
        default=-1.0,
        help="CISPO upper clip epsilon >= 0.0 (<0.0 => inherit --clip-hi)",
    )
    p.add_argument("--decay-clip", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--clip-power",
        type=float,
        default=0.0,
        help="> 0.0 => Ataraxos post-warmup power-law clip decay (0.0 => legacy constant/decay-clip)",
    )
    p.add_argument(
        "--clip-min",
        type=float,
        default=0.015,
        help="Minimum clip floor for --decay-clip / --clip-power (default 0.015)",
    )
    p.add_argument("--kl-ema-beta", type=float, default=0.005)
    p.add_argument(
        "--kl-ema-end",
        type=float,
        default=-1.0,
        help=">= 0.0 => cosine-anneal kl_ema_beta -> kl_ema_end over stage gens (-1.0 => constant)",
    )
    p.add_argument(
        "--kl-ema-power",
        type=float,
        default=0.0,
        help="> 0.0 => Ataraxos post-warmup power-law kl_ema decay floored at kl_ema_end (0.0 => legacy)",
    )
    p.add_argument(
        "--kl-ema-g0",
        type=float,
        default=0.0,
        help="> 0.0 => characteristic scale g_0 in gens for v8 power-law annealed KL schedule (0.0 => legacy)",
    )
    p.add_argument(
        "--kl-ema-forward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Forward-KL EMAgnet (default True)",
    )
    p.add_argument(
        "--kl-ref-frozen-bc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Lock Reverse-KL anchor permanently to frozen BC checkpoint (zero extra forward pass vs --kl-ema-beta)",
    )
    p.add_argument(
        "--kl-ref-ckpt",
        type=str,
        default="",
        help="Optional explicit frozen BC anchor safetensors path (empty => default to --init-actor when --kl-ref-frozen-bc is set)",
    )
    p.add_argument("--kl-old-beta", type=float, default=0.0)
    p.add_argument(
        "--kl-cov-frac",
        type=float,
        default=0.0,
        help=(
            "Fraction of valid tokens with highest positive Cov(log pi, A) to guard "
            "(arXiv:2505.22617; 0.0 => disabled with 0%% overhead)"
        ),
    )
    p.add_argument(
        "--kl-cov-coef",
        type=float,
        default=0.0,
        help=(
            "KL-Cov / Clip-Cov strength: clip_cov damping in [0, 1] or KL weight >= 0 "
            "for ema/old (0.0 => disabled with 0%% overhead)"
        ),
    )
    p.add_argument(
        "--kl-cov-mode",
        type=str,
        default="clip_cov",
        choices=("clip_cov", "ema", "old"),
        help=(
            "KL-Cov guard mode: clip_cov (1-step PG damping), "
            "ema (D_KL(pi_ema || pi)), or old (multi-mb/epoch D_KL(pi_old || pi))"
        ),
    )
    p.add_argument(
        "--kl-unif-beta", "--kl-unif-start", dest="kl_unif_beta", type=float, default=0.0
    )
    p.add_argument("--kl-unif-end", type=float, default=0.0)
    p.add_argument(
        "--ent-scale-start", type=float, default=1.0, help="ADR-026 4-cat fixed entropy floor"
    )
    p.add_argument("--ent-scale-end", type=float, default=1.0)
    p.add_argument(
        "--ent-cat-weights",
        default="0.0004,0.0004,0.0006,0.0002",
        help="disc,riichi,meld,other entropy weights (1:1 CUDA v72_rl.hpp:55-58 default)",
    )
    p.add_argument(
        "--kl-unif-fwd-cat-weights",
        default="0.0,0.0,0.0,0.0",
        help="disc,riichi,meld,other win-masked Forward-KL KL(U||pi) weights (default off)",
    )
    p.add_argument(
        "--kl-unif-fwd-scale-end",
        type=float,
        default=1.0,
        help="!= 1.0 => anneal Forward-KL category weight multiplier from 1.0 to this end value",
    )
    p.add_argument(
        "--kl-riichi-dama-beta",
        type=float,
        default=0.0,
        help="Conditional log-space binary Tenpai-Dama-vs-Riichi FKL weight (v7.2.1: 2e-4)",
    )
    p.add_argument(
        "--p-dama-target",
        type=float,
        default=0.25,
        help="Target conditional Dama probability in Tenpai-Dama-vs-Riichi FKL (default 0.25)",
    )
    p.add_argument(
        "--kl-riichi-dama-one-sided",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Algo-BUG-2: gate kl_riichi_dama on dama_yaku_live_frac >= 0.5 and use one-sided floor",
    )
    p.add_argument(
        "--dr-p-gate-p0",
        type=float,
        default=0.0,
        help="Stage S2 symmetric per-action DR p-gate threshold p0 (e.g. 0.05; 0.0 => off)",
    )
    p.add_argument(
        "--q-beh-commit-floor",
        type=float,
        default=0.0,
        help="Stage S2 decoupled off-policy commitment-gate exploration floor (e.g. 0.025; 0.0 => off)",
    )
    p.add_argument(
        "--single-interv-eps",
        type=float,
        default=0.0,
        help=(
            "Report #5 §§2-5 Single-Intervention Pure-V PPO total hanchan budget eps in [0, 0.99) "
            "(e.g. 0.25; 0.0 => off, mutually exclusive with --q-beh-commit-floor)"
        ),
    )
    p.add_argument(
        "--single-interv-push-late-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Restrict Cat-2 Push-vs-Retreat single-intervention gate to South/West/Oorasu rounds",
    )
    p.add_argument(
        "--single-interv-require-dama-yaku",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require dama_yaku_live (tok col 112 >= 0.5) on Cat-0 Riichi-vs-Dama gate (default True)",
    )
    p.add_argument(
        "--rb-gate-kappa",
        type=float,
        default=0.0,
        help=(
            "Report #5 §5.4 natural-gradient RB gate replacement weight kappa >= 0 "
            "(requires --single-interv-eps > 0 and --no-kl-ema-forward; 0.0 => off)"
        ),
    )
    p.add_argument(
        "--rb-gate-c-scale",
        type=float,
        default=0.25,
        help="Report #5 §5.4 RB gate Fisher-cancelled scale c_scale > 0 (default 0.25)",
    )
    p.add_argument(
        "--rb-gate-delta-z-max",
        type=float,
        default=0.25,
        help="Report #5 §5.4 RB gate Trust-Region clamp |delta_z| <= delta_z_max > 0 (default 0.25)",
    )
    p.add_argument(
        "--privq-tql-attn-ent-beta",
        type=float,
        default=0.0,
        help="Stage S2 TQL PrivQ L2..L5 attention-entropy regularization weight (0.0 => off)",
    )
    p.add_argument(
        "--privq-tql-attn-ent-target",
        type=float,
        default=0.45,
        help="Stage S2 TQL target normalized PrivQ attention entropy H^l / ln(39) (default 0.45)",
    )
    p.add_argument(
        "--privq-tql-batch-size",
        type=int,
        default=64,
        help="Stage S2 TQL sub-batch size sliced from PrivQ minibatch (default 64)",
    )
    p.add_argument(
        "--b1-weight",
        type=float,
        default=0.10,
        help="Actor B1_CD1 belief auxiliary head loss weight (default 0.10)",
    )
    p.add_argument(
        "--b2-weight",
        type=float,
        default=0.05,
        help="Actor B2 wait/danger belief auxiliary head loss weight (default 0.05)",
    )
    p.add_argument(
        "--adv-clip",
        type=float,
        default=5.0,
        help="Symmetric clamp on scaled A_q advantages (default 5.0; raise to 8.0 at adv_fixed_scale=0.33)",
    )
    p.add_argument(
        "--reading-target-weight",
        type=float,
        default=0.0,
        help="Stage S2 zero-inference-cost Actor ReadingTarget aux head loss weight (0.0 => off)",
    )
    p.add_argument(
        "--reading-target-end",
        type=float,
        default=-1.0,
        help=">= 0.0 => cosine-anneal reading_target_weight -> reading_target_end over stage gens (-1.0 => constant)",
    )
    p.add_argument(
        "--hlgauss-weight",
        type=float,
        default=0.15,
        help="PrivQ/Pure-V HL-Gauss auxiliary loss weight (0.0 for pure 4-rank CE)",
    )
    p.add_argument(
        "--actor-rank4-weight",
        type=float,
        default=-1.0,
        help="Optional decoupled Actor ValueHead Rank4 weight (< 0 inherits --rank4-weight)",
    )
    p.add_argument(
        "--actor-hlgauss-weight",
        type=float,
        default=-1.0,
        help="Optional decoupled Actor ValueHead HL-Gauss weight (< 0 inherits --hlgauss-weight)",
    )
    p.add_argument(
        "--cand-target-weight",
        type=float,
        default=0.0,
        help="Optional train-only chosen-action kyoku outcome aux head weight (0 => off)",
    )
    p.add_argument(
        "--pion-s1-guard-beta",
        type=float,
        default=0.0,
        help="Stage S2 mild spectral-norm s_1 guard beta on w_o / w_down under Pion (0.0 => off)",
    )
    p.add_argument(
        "--b2-pos-weight",
        type=float,
        default=4.0,
        help="Positive-class BCE weight for sparse b2_wait/b2_danger belief heads (default 4.0)",
    )
    p.add_argument(
        "--ema-beta",
        type=float,
        default=0.9606,
        help="4-fleet decision-matched training EMA on 65k dec/gen",
    )
    p.add_argument(
        "--eval-ema-beta",
        type=float,
        default=0.996,
        help="Decoupled slow eval EMA (0 => share actor_ema)",
    )
    p.add_argument(
        "--ref-reset-every",
        type=int,
        default=0,
        help="NashPG periodic hard KL-reference snapshot cadence in gens (0 => track actor_ema)",
    )
    p.add_argument(
        "--ref-reset-early-every",
        type=int,
        default=0,
        help=(
            "Optional shorter early NashPG KL-reference reset cadence in gens while "
            "gen <= --ref-reset-early-until-gen (0 => disabled, always use --ref-reset-every)"
        ),
    )
    p.add_argument(
        "--ref-reset-early-until-gen",
        type=int,
        default=0,
        help=(
            "Inclusive generation threshold through which --ref-reset-early-every overrides "
            "--ref-reset-every (0 => disabled)"
        ),
    )
    p.add_argument(
        "--enable-edm2-ema",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable EDM2 power-function actor EMAs with checkpoint persistence",
    )
    p.add_argument(
        "--edm2-sigmas",
        default="0.05,0.10",
        help=(
            "Comma-separated EDM2 relative widths sigma_rel for live power-EMA tracking "
            "(default '0.05,0.10'; trainer.py currently supports 2 live slots; use "
            "scripts/make_edm2_v72.py for post-hoc synthesis of arbitrary target sigmas)"
        ),
    )
    p.add_argument(
        "--edm2-snap-every",
        type=int,
        default=0,
        help="MRG-0: >0 => persist step-tagged actor.edm2_<sig>.genXXXXX.safetensors snapshots",
    )
    p.add_argument(
        "--edm2-max-snaps",
        type=int,
        default=16,
        help="MRG-0: ring cap on retained step-tagged EDM2 snapshot timestamps (default 16)",
    )
    p.add_argument(
        "--actor-qpub-rank4-weight",
        type=float,
        default=0.0,
        help="ABC-1b: >0 (e.g. 0.05) => Actor [4, W] on-policy Q_pub rank4 aux head weight",
    )
    p.add_argument(
        "--actor-qpub-p0",
        type=float,
        default=0.05,
        help="ABC-1b: soft behavior tail gate threshold min(1, pi_old / p0) (default 0.05)",
    )
    p.add_argument(
        "--actor-qpub-mode",
        default="beh_p0",
        choices=("beh_p0", "taken_only"),
        help="ABC-1b: action weighting mode ('beh_p0' Rao-Blackwellized or 'taken_only')",
    )
    p.add_argument(
        "--actor-vh-priv-blend",
        type=float,
        default=0.0,
        help="ABC-2: >0 (e.g. 0.50) => soft PrivV_ema Rank4+HLGauss blend into ActorVH",
    )
    p.add_argument(
        "--imag-deal-anti",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3: 68-swap antithetic paired opening-deal reshuffle (M=8 -> M_eff~11)",
    )
    p.add_argument(
        "--aivat-v28",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6a: pruned collinear 7d/Mr + 9 O(37) Red-5/shanten-neutral/genbutsu channels",
    )
    p.add_argument(
        "--aivat-use-vgrp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6a: strictly G^-_k-measurable H3GRP2 dV_grp/d_pts Oorasu Jacobian scaling",
    )
    p.add_argument(
        "--aivat-vgrp-ckpt",
        default="",
        help="VR-3 A6a: optional path to H3GRP2 binary for --aivat-use-vgrp",
    )
    p.add_argument(
        "--aivat-oos-shrink",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6a: split lagged OOS shrinkage gate (gamma_chance vs gamma_state)",
    )
    p.add_argument(
        "--vr3-opp-cv-4cat",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6b: 4-category joint score-weighted opp_cv inside VR-2 Ridge",
    )
    p.add_argument(
        "--vr3-otb-baseline",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6a: opt-in OTB (2602.07078) post-scan state/Kuba baseline",
    )
    p.add_argument(
        "--draw-cv37-weight",
        type=float,
        default=0.0,
        help="VR-3 A6c: >0 (e.g. 0.25) => DrawCV-37 detached 37-tile next-draw CV head weight",
    )
    p.add_argument(
        "--draw-cv37-lr-mult",
        type=float,
        default=2.0,
        help="VR-3 A6c: Region-B AdamW LR multiplier on detached draw_cv37.* head (default 2.0)",
    )
    p.add_argument(
        "--s34-reset-prob",
        type=float,
        default=0.0,
        help="D3: >0 (e.g. 0.50) => seed completed non-heldout lanes from S3/4 archive (crn_group==1)",
    )
    p.add_argument(
        "--s34-archive-cap",
        type=int,
        default=8192,
        help="D3: bounded ring capacity of archived South-3/4 kyoku start specs (default 8192)",
    )
    p.add_argument(
        "--actor-gpa-mu-x",
        type=float,
        default=0.0,
        help="MRG-2: Smooth GPA outer mu_x in (0, 1) (e.g. 0.9866; <=0 disables GPA)",
    )
    p.add_argument(
        "--actor-gpa-mu-y",
        type=float,
        default=0.0,
        help="MRG-2: Smooth GPA outer mu_y in (0, 1] (e.g. 0.65; <=0 disables GPA)",
    )
    p.add_argument(
        "--use-hbspo",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="D2: coupled asymmetric Huber-bounded SPO surrogate (active on mb >= 2)",
    )
    p.add_argument(
        "--hbspo-eps-mult",
        type=float,
        default=1.4,
        help="D2: h_BSPO_v2 trust-region epsilon widening multiplier (default 1.4)",
    )
    p.add_argument(
        "--hbspo-r-max",
        type=float,
        default=2.0,
        help="D2: h_BSPO_v2 upper ratio cap r_max (default 2.0)",
    )
    p.add_argument(
        "--ema-beta-start",
        type=float,
        default=-1.0,
        help="D2: >=0 (e.g. 0.9606) => linearly ramp actor ema_beta_start -> ema_beta",
    )
    p.add_argument(
        "--ema-beta-ramp-gens",
        type=int,
        default=640,
        help="D2: linear ramp horizon in RL gens for --ema-beta-start -> --ema-beta (default 640)",
    )
    p.add_argument(
        "--adv-fixed-scale",
        type=float,
        default=0.0,
        help="Fixed physical advantage divisor (e.g. 0.24; 0 => off)",
    )
    p.add_argument("--alpha-q-start", type=float, default=0.0)
    p.add_argument("--alpha-q-end", type=float, default=1.0)
    p.add_argument("--alpha-q-warmup-gens", type=int, default=40)
    p.add_argument("--gae-lambda", type=float, default=0.98)
    p.add_argument(
        "--gae-lambda-critic",
        type=float,
        default=1.0,
        help="Decoupled-GAE critic lambda_V in [0.0, 1.0] (default 1.0 => unbiased MC)",
    )
    p.add_argument(
        "--gae-lam-inter-start",
        type=float,
        default=0.98,
        help="VC-PPO Decoupled-GAE inter-kyoku actor lambda start (default 0.98)",
    )
    p.add_argument(
        "--gae-lam-inter-end",
        type=float,
        default=0.98,
        help="VC-PPO Decoupled-GAE inter-kyoku actor lambda end (v7.2.1: 0.50)",
    )
    p.add_argument(
        "--gae-lam-inter-anneal-gens",
        type=int,
        default=320,
        help="Linear anneal horizon in gens for gae-lam-inter-start -> gae-lam-inter-end",
    )
    p.add_argument(
        "--utility-mode",
        default="arena",
        choices=("arena", "tenhou", "mean_rank", "chase1", "avoid4"),
    )
    p.add_argument("--lambda-4th", type=float, default=8.5)
    p.add_argument(
        "--entropic-risk-beta",
        type=float,
        default=0.0,
        help=(
            "Optional entropic risk-aversion payoff tilt beta in [-5.0, 5.0] "
            "(0.0 => bit-exact base utility; <0 => stronger 4th-avoidance, >0 => 1st-chasing; "
            "mutually exclusive with --multi-utility-mix)"
        ),
    )
    p.add_argument(
        "--multi-utility-mix",
        type=str,
        default="",
        help=(
            "Optional multi-utility profile mix (e.g. 'arena:0.5,miai_a:0.2,miai_b:0.15,avoid4:0.15'; "
            "empty => single --utility-mode)"
        ),
    )
    p.add_argument(
        "--ctde-priv-u4",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expose per-seat utility context to CTDE PrivQCritic when --multi-utility-mix is active (default True)",
    )
    p.add_argument("--score-shaping-weight", type=float, default=0.0)
    p.add_argument(
        "--open-win-bonus",
        type=float,
        default=0.0,
        help="Per-kyoku bonus for open (fuuro) agari (0.0 => disabled; Speed-Fuuro exploiter)",
    )
    p.add_argument(
        "--dama-win-bonus",
        type=float,
        default=0.0,
        help="Per-kyoku bonus for closed non-riichi (dama) agari (0.0 => disabled)",
    )
    p.add_argument(
        "--riichi-penalty",
        type=float,
        default=0.0,
        help="Zero-sum actor-only penalty per Riichi declaration (0.0 => disabled; Dama-Sniper exploiter)",
    )
    p.add_argument("--critic-muon-wd", type=float, default=0.03)
    # Optimizer & Regularization (Clean Pure Zero-RL v7.2.1)
    p.add_argument(
        "--opt-mode",
        default="pion",
        choices=("pion", "adamw", "clean_adamw", "cautious_adamw", "muon"),
    )
    p.add_argument(
        "--pion-start-gen",
        type=int,
        default=0,
        help="Gens 1..pion_start_gen use Clean AdamW before handing off to Split Pion (v7.2.1 S1: 256)",
    )
    p.add_argument(
        "--no-muon",
        action="store_true",
        help="Run full-network Clean AdamW across BOTH Region A & B",
    )
    p.add_argument("--adam-beta2", type=float, default=0.95)
    p.add_argument(
        "--event-gru-dw-lr-mult",
        type=float,
        default=5.0,
        help="Fan-in-matched Region-B AdamW LR multiplier on event_gru.dw1_w/dw2_w (default 5.0)",
    )
    p.add_argument(
        "--cautious-adamw",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Cautious-AdamW gradient sign masking (default False => Clean AdamW)",
    )
    p.add_argument(
        "--cautious-wd",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Cautious weight decay masking (default False => standard decoupled WD)",
    )
    p.add_argument(
        "--skip-actor-value-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip dead unread Actor ValueHead when PrivQCritic is active (default True)",
    )
    p.add_argument(
        "--bf16-ns",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use BF16 NS (default False => FP32)",
    )
    p.add_argument(
        "--enable-hyperball",
        action="store_true",
        help="Radius-preserving Soft-Hyperball constraint on 2D matrices (default False on scratch)",
    )
    p.add_argument(
        "--hyperball-start-gen",
        type=int,
        default=0,
        help="Snapshot target Soft-Hyperball R_l once after hyperball_start_gen (S0-B: 256)",
    )
    p.add_argument(
        "--hyperball-muon-lr-ratio",
        type=float,
        default=4.2,
        help="Region-A Pion LR ratio when Soft-Hyperball is active (default 4.2)",
    )
    p.add_argument("--hyperball-lr-scale", type=float, default=1.0)
    p.add_argument(
        "--adam-wd", type=float, default=0.01, help="Decoupled Region-B Cautious-AdamW weight decay"
    )
    p.add_argument("--critic-wd", type=float, default=0.03)
    p.add_argument(
        "--critic-l2-init-wd",
        type=float,
        default=0.0,
        help=">0 => decoupled L2-Init decay on PrivQCritic toward privq_init.safetensors (exempts w_sb1/2)",
    )
    p.add_argument(
        "--actor-l2-init-wd",
        type=float,
        default=0.0,
        help=">0 => decoupled L2-Init decay on Actor toward actor_init.safetensors",
    )
    p.add_argument(
        "--q-huber-delta",
        type=float,
        default=0.0,
        help=">0 => smooth Huber(delta) on PrivQ Q-MSE & TV Q-MSE (0.0 => exact 0.5*err^2)",
    )
    p.add_argument(
        "--q-rk4-weight",
        type=float,
        default=0.25,
        help="PrivQ distributional rank-4 CE loss weight (default: 0.25)",
    )
    p.add_argument(
        "--q-mse-weight",
        type=float,
        default=1.50,
        help="PrivQ scalar Q-MSE/Huber loss weight (default: 1.50)",
    )
    p.add_argument(
        "--actor-anchor-wd",
        type=float,
        default=0.0,
        help="Explicit actor anchor WD (decoupled from --adam-wd)",
    )
    p.add_argument(
        "--nap-w-out-cap",
        type=float,
        default=0.0,
        help=">0 => SwiGLU-safe NaP 1-sided L2 ball cap on actor scorer.w_out (0.0 => off)",
    )
    p.add_argument(
        "--nap-gamma-decay",
        type=float,
        default=0.0,
        help=">0 => soft RMSNorm gamma_* decay toward 1.0 past --nap-gamma-drift-thr (0.0 => off)",
    )
    p.add_argument(
        "--nap-gamma-drift-thr",
        type=float,
        default=0.03,
        help="RMS drift threshold before NaP RMSNorm gamma decay triggers (default 0.03)",
    )
    p.add_argument(
        "--nap-every",
        type=int,
        default=0,
        help=">0 => periodic NaP 2D trunk Frobenius projection every K gens right before EOG finalize (0 => off)",
    )
    p.add_argument(
        "--nap-target",
        type=str,
        default="actor",
        choices=("actor", "critic", "both"),
        help="Target network(s) for periodic NaP 2D trunk projection (actor | critic | both, default actor)",
    )
    p.add_argument(
        "--nap-shrink-beta",
        type=float,
        default=0.0,
        help="Optional NaP Soft Shrink-and-Perturb beta in [0.0, 1.0) (default 0.0 => deterministic projection)",
    )
    p.add_argument(
        "--nap-start-gen",
        type=int,
        default=0,
        help="Delay periodic NaP norm snapshot & projection until stage_gen > nap_start_gen (default 0)",
    )
    p.add_argument(
        "--singular-clip-every",
        type=int,
        default=0,
        help=">0 => periodic SVD SingularClip every K gens pre-EOG (arXiv:2608.18319, 0 => off)",
    )
    p.add_argument(
        "--singular-clip-cmax",
        type=float,
        default=2.0,
        help="SingularClip upper bound c_max >= 1.0 clamping singular values into [1/c_max, c_max] (default 2.0)",
    )
    p.add_argument(
        "--qboost-4seat", action="store_true", help="Enable 4-seat QBoost head on PrivQCritic"
    )
    # Variance Reduction Pillars (v7.1.1 crn_group=4 & stationary V_GRP)
    p.add_argument(
        "--crn-group", type=int, default=1, choices=(1, 4), help="4 => exact quad wall-luck LOO"
    )
    p.add_argument("--no-crn-loo-shrink", action="store_true")
    p.add_argument(
        "--use-vgrp", action="store_true", help="Enable stationary kyoku-end V_GRP Markov valuation"
    )
    p.add_argument(
        "--vgrp-for-forks",
        action="store_true",
        help="Enable leak-free V_GRP valuation on kyoku-stop fork leaves without changing online GAE/VR-2",
    )
    p.add_argument(
        "--vgrp-min-round",
        type=int,
        default=0,
        help="Minimum grand_kyoku round (0..15) for online GAE V_GRP truncation (e.g. 7 => South-4 only)",
    )
    p.add_argument(
        "--vgrp-ckpt",
        default="",
        help=(
            "Path to H3GRP2 binary (empty => auto-detect vgrp_h3grp2_v2_21m_s1.bin for 21m "
            "in /content/assets and v7/v7.2/assets before vgrp_h3grp2.bin)"
        ),
    )
    p.add_argument("--vgrp-blend", type=float, default=1.0)
    # Production Critic Signal, Replay, & Flat-Pool Stratified Bernoulli G1-TV
    p.add_argument("--critic-replay-gens", type=int, default=4)
    p.add_argument("--critic-replay-passes", type=int, default=1)
    p.add_argument(
        "--s3-privq-replay",
        action="store_true",
        help="Option S3-B: multi-view online S_3 suit symmetry on PrivQ training/replay passes",
    )
    p.add_argument("--fork-max-count", type=int, default=256)
    p.add_argument("--fork-horizon", type=int, default=16)
    p.add_argument(
        "--fork-waves",
        type=int,
        default=8,
        help="Number of rollout waves across horizon to sample CRN fork roots (e.g. 9 for P=72)",
    )
    p.add_argument("--fork-pair-weight", type=float, default=0.25)
    p.add_argument(
        "--fork-start-gen",
        type=int,
        default=0,
        help="Delay CRN forks until gen >= fork_start_gen (0 => immediate)",
    )
    p.add_argument(
        "--fork-ramp-gens",
        type=int,
        default=0,
        help="Linearly ramp fork loss weight over fork_ramp_gens after fork_start_gen (0 => instant)",
    )
    p.add_argument(
        "--fork-min-critic-ev",
        type=float,
        default=0.0,
        help="Gate CRN forks on rolling critic explained variance >= threshold (0.0 => off)",
    )
    p.add_argument(
        "--fork-ban-rii-dama",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ban Riichi on continuation plies of tenpai-preserving Dama CRN fork branches (default False; True biases Dama down by -902 pts/ky)",
    )
    p.add_argument(
        "--use-q-boost",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Q_priv Q-boosting in Semi-MDP GAE (default True; --no-use-q-boost uses pure state-value V_head GAE)",
    )
    p.add_argument(
        "--critic-rollout-weight",
        type=float,
        default=1.0,
        help="Weight on rollout critic slab once TV ring is active (default 1.0; 0.0 skips self-bootstrapped rollout critic and trains 100%% on TV terminals)",
    )
    p.add_argument(
        "--tv-every-mb",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run TV terminal critic update on every critic (epoch, minibatch), not only the final minibatch (default False)",
    )
    p.add_argument(
        "--tv-uniform-train",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture training TV ring uniformly at p=tv_c_train with zero stratification skew (default False)",
    )
    p.add_argument(
        "--cand-target-stop-grad",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stop-gradient CandidateTarget head before policy EditScorer trunk (default False)",
    )
    p.add_argument("--tv-critic-slots", type=int, default=4)
    p.add_argument("--tv-critic-cap", type=int, default=16384)
    p.add_argument("--tv-batch-size", type=int, default=2048)
    p.add_argument("--tv-min-fill", type=int, default=2048)
    p.add_argument("--tv-critic-weight", type=float, default=0.25)
    p.add_argument("--tv-critic-passes", type=int, default=1)
    p.add_argument(
        "--tv-p-calib",
        type=float,
        default=0.0075,
        help="Constant Bernoulli p on 1/8 held-out lanes",
    )
    p.add_argument(
        "--tv-c-train",
        type=float,
        default=0.0012,
        help="Stratified Bernoulli base c_tv on training lanes (CUDA parity w in [1,8])",
    )
    # Inline fast TPU H2H eval & checkpointing
    p.add_argument("--eval-every", type=int, default=320)
    p.add_argument("--eval-quads-per-dir", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=81000)
    p.add_argument("--indep-dir-seeds", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every", type=int, default=160)
    p.add_argument(
        "--soup-save-every",
        type=int,
        default=0,
        help=(
            "Optional endgame raw actor.latest.genXXXX.safetensors snapshot cadence in gens "
            "for model soup (0 disables)"
        ),
    )
    p.add_argument(
        "--soup-start-frac",
        type=float,
        default=0.75,
        help="Fraction of --gens at which --soup-save-every begins saving endgame actor snapshots",
    )
    # Empirical Zen-4 / Colab TPU v6e-1 WorkPool optimum (16 threads = ~1.25 ms/step while
    # leaving 6 physical Zen-4 cores dedicated to 8.18 MB/tick PJRT H2D DMA + _tv_worker,
    # avoiding 22-thread SMT thrashing; override via --cpu-threads).
    p.add_argument(
        "--cpu-threads",
        type=int,
        default=16,
        help="MahCuTpuPool C++ WorkPool threads (default 16 = Zen-4/Colab v6e-1 rollout optimum)",
    )
    p.add_argument("--seed", type=int, default=301000)
    p.add_argument("--scoped-vmem-kib", type=int, default=_DEFAULT_SCOPED_VMEM_KIB)
    # Wave-9 / VR-2 Algorithmic Flags (unablated regressions OFF by default!)
    p.add_argument(
        "--aivat-in-rl",
        action="store_true",
        help="VR-2: enable 21x21 Correlation-Cholesky AIVAT-in-RL actor CV",
    )
    p.add_argument(
        "--imag-deal-m",
        type=int,
        default=4,
        help="VR-2 Ch20 i.i.d. imaginary opening deals per kyoku (0 disables Ch20; active iff --aivat-in-rl)",
    )
    p.add_argument(
        "--aivat-ridge",
        type=float,
        default=0.002,
        help="VR-2 correlation-matrix Cholesky ridge (exact CUDA default 0.002)",
    )
    p.add_argument(
        "--aivat-ema-beta",
        type=float,
        default=0.85,
        help="VR-2 running Gram EMA decay (exact CUDA default 0.85)",
    )
    p.add_argument(
        "--fork-per-seat-draw-queues",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable call-resilient per-seat draw queues on CRN forks (default True)",
    )
    p.add_argument(
        "--wave9-vr-pack",
        action="store_true",
        help="Enable proven unbiased VR-2 + VR-1/Bet#1 bundle (excludes broken Kuba/K=3/ASI-PPI)",
    )
    p.add_argument(
        "--privq-factorization-a",
        action="store_true",
        help="Enable PrivQ Factorization-A opp-hand encoding",
    )
    p.add_argument(
        "--live-vpi",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="VR-1A: live pi_theta expectation baseline for DR CV",
    )
    p.add_argument(
        "--kuba-baseline",
        action="store_true",
        help="VR-1B: Kuba baseline (auto-disabled under DR!)",
    )
    p.add_argument(
        "--adaptive-dr-cstar",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="VR-1D: TETHER Empirical-Bayes c*_kappa",
    )
    p.add_argument(
        "--fix-qmse-jacobian",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="2C: safe_clamped_st non-vanishing rank4 Jacobian",
    )
    p.add_argument(
        "--unify-trunc-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="VR-1C: unify horizon truncation bootstrap with Q_priv",
    )
    p.add_argument(
        "--fork-delta-p",
        action="store_true",
        help="Bet #1: 4D zero-sum delta-p CRN fork supervision",
    )
    p.add_argument(
        "--fork-prism-regime-splits",
        action="store_true",
        help="Stage 2C PRISM 4-regime forced bifurcation splits (Call/Pass, Riichi/Dama, Kan/NoKan)",
    )
    p.add_argument("--fork-delta-p-weight", type=float, default=1.0)
    p.add_argument("--fork-delta-u-weight", type=float, default=0.5)
    p.add_argument(
        "--fork-triangle-k3", action="store_true", help="Bet #1: 3-action triangle (K=3) CRN forks"
    )
    p.add_argument(
        "--fork-stop-at-kyoku",
        action="store_true",
        help="Bet #1: freeze fork lanes at kyoku boundary",
    )
    p.add_argument(
        "--fork-asi-ppi",
        action="store_true",
        help="Bet #2: two-stage cost-aware ASI/PPI Madow PPS forks",
    )
    p.add_argument("--fork-asi-cand-cap", type=int, default=1024)
    p.add_argument("--fork-asi-unif-frac", type=float, default=0.25)
    p.add_argument("--schedule-mode", default="wsd", choices=("cosine", "powerlaw", "wsd"))
    p.add_argument(
        "--wsd-stable-frac",
        type=float,
        default=0.82,
        help="Fraction of post-warmup stage gens held at peak LR under WSD (default 0.82)",
    )
    p.add_argument(
        "--stage-target-gens",
        type=int,
        default=0,
        help="Stage-relative schedule duration in gens (0 => auto max(1, gens - stage_start_gen))",
    )
    p.add_argument(
        "--new-stage",
        action="store_true",
        help="Start a new stage (resets stage-relative WSD clock + ProRL opt/EMA reset; preemption resumes remain bit-exact)",
    )
    p.add_argument("--lr-power", type=float, default=0.5)
    p.add_argument("--kl-unif-power", type=float, default=0.3)
    p.add_argument("--adv-spread-filter-q", type=float, default=0.0)
    p.add_argument("--adv-spread-filter-floor", type=float, default=0.0)
    p.add_argument("--adv-spread-min", type=float, default=0.0)
    # Phase 4C Online K=1 On-Policy Distillation (OPD) — 0 overhead when --opd-mode off
    p.add_argument(
        "--opd-mode",
        default="off",
        choices=("off", "1ply", "hybrid_4ply"),
        help="Phase-4C online K=1 OPD mode (off | 1ply | hybrid_4ply)",
    )
    p.add_argument(
        "--allow-biased-1ply-opd",
        action="store_true",
        default=False,
        help="P0-07: opt-in override allowing biased --opd-mode 1ply strictly for unit tests/debugging",
    )
    p.add_argument("--opd-lambda", type=float, default=0.70)
    p.add_argument(
        "--opd-loss-scale",
        type=float,
        default=0.04,
        help="P0-02: advantage-matched global OPD loss scale (default 0.04)",
    )
    p.add_argument(
        "--opd-ts-override-fkl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="P2-01: enable TS-OPD override Forward-KL weighting on search overrides (default True)",
    )
    p.add_argument("--opd-tau", type=float, default=0.10)
    p.add_argument("--opd-beta-eq", type=float, default=0.02)
    p.add_argument("--opd-c-q", type=float, default=0.45)
    p.add_argument("--opd-hard-margin-thr", type=float, default=1.40)
    p.add_argument("--opd-k-worlds", type=int, default=32)
    p.add_argument("--opd-shortlist-m", type=int, default=4)
    p.add_argument("--opd-rollout-depth", type=int, default=4)
    p.add_argument("--opd-purif-z0", type=float, default=1.25)
    p.add_argument("--opd-max-roots", type=int, default=256)
    p.add_argument("--opd-defensive-anchor-frac", type=float, default=0.15)
    p.add_argument("--bnet-ckpt", default="", help="Optional B-Net v7.3 checkpoint for hybrid_4ply")
    # Stage S3 Periodic-Refresh Semi-Online Buffer-OPD consumer (0 overhead when --opd-buffer-dir "")
    p.add_argument(
        "--opd-buffer-dir",
        default="",
        help="Stage S3 directory containing atomic OpdShardWriter shard_*.npz files (empty => off)",
    )
    p.add_argument(
        "--opd-buffer-batch-size",
        type=int,
        default=512,
        help="Stage S3 Buffer-OPD dense microbatch size per generation (default 512)",
    )
    p.add_argument(
        "--opd-buffer-override-frac",
        type=float,
        default=0.50,
        help="Stage S3 Buffer-OPD override stratification fraction (default 0.50)",
    )
    p.add_argument(
        "--opd-buffer-max-passes",
        type=float,
        default=5.5,
        help="Stage S3 Buffer-OPD per-shard pass retirement cap (default 5.5)",
    )
    p.add_argument(
        "--opd-buffer-anchor-weight",
        type=float,
        default=0.35,
        help="Stage S3 Buffer-OPD non-override anchor SRKL/SKL weight (default 0.35)",
    )
    p.add_argument(
        "--opd-buffer-grad-ratio-target",
        type=float,
        default=0.35,
        help="Stage S3 Buffer-OPD target global RMS ||g_opd|| / ||g_pg|| inside [0.25, 0.50]",
    )
    p.add_argument(
        "--opd-buffer-lr-scale",
        type=float,
        default=1.0,
        help="Stage S3 Buffer-OPD actor LR scale multiplier (default 1.0)",
    )
    # Online Forward-KL Kickstarting (teacher -> fresh random actor; 0 overhead when beta_start == 0)
    p.add_argument(
        "--kickstart-teacher-ckpt",
        type=str,
        default="",
        help="Teacher checkpoint path for online Forward-KL kickstarting (empty => disabled)",
    )
    p.add_argument(
        "--kickstart-beta-start",
        type=float,
        default=0.0,
        help="Initial Forward-KL kickstarting weight beta_0 (0.0 => disabled)",
    )
    p.add_argument(
        "--kickstart-temp",
        type=float,
        default=1.75,
        help="Teacher/student softmax temperature T for online Forward-KL kickstarting (default 1.75)",
    )
    p.add_argument(
        "--kickstart-decay-gens",
        type=int,
        default=1280,
        help="Number of RL gens over which kickstart beta decays to 0.0 (default 1280)",
    )
    p.add_argument(
        "--kickstart-schedule",
        type=str,
        default="linear",
        choices=("linear", "cosine"),
        help="Annealing schedule for online Forward-KL kickstarting beta (linear | cosine)",
    )
    p.add_argument(
        "--kickstart-suppress-kl-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Suppress kl_ema anchor while kickstart_beta > 0 (default True)",
    )
    p.add_argument("--xprof-dir", default="", help="Optional JAX XProf trace output directory")
    p.add_argument("--xprof-start-gen", type=int, default=22)
    p.add_argument("--xprof-end-gen", type=int, default=24)
    args = p.parse_args(raw_argv)
    for _ckpt_attr in (
        "init_actor",
        "init_privq",
        "init_actor_ema",
        "init_privq_ema",
        "init_eval_ema",
        "init_actor_opt",
        "init_privq_opt",
        "kl_ref_ckpt",
        "eval_ref_ckpt",
    ):
        if hasattr(args, _ckpt_attr):
            setattr(args, _ckpt_attr, _normalize_optional_ckpt_path(getattr(args, _ckpt_attr)))
    explicit_arch_flags: set[str] = set()
    for attr_name, cli_flags in (
        ("preset", ("--preset",)),
        ("privq_preset", ("--privq-preset",)),
        ("wire_version", ("--wire-version",)),
        ("no_event_gru", ("--no-event-gru",)),
        ("s3_equiv", ("--s3-equiv", "--no-s3-equiv")),
        ("directed_graph_bias", ("--directed-graph-bias", "--no-directed-graph-bias")),
        ("enable_boardmix", ("--enable-boardmix",)),
        ("cand_direct", ("--cand-direct", "--no-cand-direct")),
        ("critic_perm24", ("--critic-perm24",)),
        ("critic_assign4x4", ("--critic-assign4x4",)),
        ("retro_event_pool", ("--retro-event-pool",)),
        ("retro_event_residual", ("--retro-event-residual",)),
        ("privq_factorization_a", ("--privq-factorization-a",)),
        ("readout_mode", ("--readout-mode",)),
        ("readout_tile_slots", ("--readout-tile-slots",)),
    ):
        if _cli_flag_explicit(raw_argv, *cli_flags):
            explicit_arch_flags.add(attr_name)
    args._explicit_arch_flags = frozenset(explicit_arch_flags)
    if bool(args.critic_perm24) and bool(args.critic_assign4x4):
        raise ValueError("--critic-perm24 and --critic-assign4x4 are mutually exclusive.")
    explicit_league_min_gen = _cli_flag_explicit(raw_argv, "--league-min-gen")
    args._explicit_league_min_gen = explicit_league_min_gen
    if bool(args.from_scratch) and (not explicit_league_min_gen):
        args.league_min_gen = 1280
    explicit_skip_vh = _cli_flag_explicit(
        raw_argv, "--skip-actor-value-head", "--no-skip-actor-value-head"
    )
    if (float(args.actor_rank4_weight) > 0.0 or float(args.actor_hlgauss_weight) > 0.0) and bool(
        args.skip_actor_value_head
    ):
        if explicit_skip_vh:
            raise ValueError(
                "--skip-actor-value-head conflicts with positive --actor-rank4-weight / "
                "--actor-hlgauss-weight; pass --no-skip-actor-value-head or omit "
                "--skip-actor-value-head."
            )
        args.skip_actor_value_head = False
    eff_wire_v_parse = (
        int(args.wire_version)
        if args.wire_version is not None
        else int(V72ModelConfig.from_preset(args.preset).wire_version)
    )
    if bool(args.cand_direct) and eff_wire_v_parse != WIRE_VERSION_V73:
        raise ValueError(
            "--cand-direct requires --wire-version 7 (cand_feat is a wire_version=7 feature)."
        )
    if bool(args.cand_direct) and str(args.readout_mode).strip().lower() == READOUT_MODE_PER_TILE:
        raise ValueError("--cand-direct is incompatible with --readout-mode per_tile.")
    if (
        float(args.cand_target_weight) > 0.0
        and str(args.readout_mode).strip().lower() == READOUT_MODE_PER_TILE
    ):
        raise ValueError("--cand-target-weight > 0 is incompatible with --readout-mode per_tile.")
    if (
        float(args.actor_qpub_rank4_weight) > 0.0
        and str(args.readout_mode).strip().lower() == READOUT_MODE_PER_TILE
    ):
        raise ValueError(
            "--actor-qpub-rank4-weight > 0 is incompatible with --readout-mode per_tile."
        )
    args.privq_preset = str(args.privq_preset).strip()
    if args.privq_preset and args.privq_preset not in _PRESET_CHOICES:
        raise ValueError(
            f"Unknown --privq-preset={args.privq_preset!r}; valid={sorted(_PRESET_CHOICES)}"
        )
    if args.opt_mode == "clean_adamw":
        args.opt_mode = "adamw"
    elif args.opt_mode == "cautious_adamw":
        args.opt_mode = "adamw"
        args.cautious_adamw = True
        if args.cautious_wd is None:
            args.cautious_wd = True
    args.cautious_wd = bool(args.cautious_wd) if args.cautious_wd is not None else False
    if int(args.ref_reset_every) < 0:
        raise ValueError(f"--ref-reset-every must be >= 0, got {args.ref_reset_every}")
    if int(args.ref_reset_early_every) < 0:
        raise ValueError(f"--ref-reset-early-every must be >= 0, got {args.ref_reset_early_every}")
    if int(args.ref_reset_early_until_gen) < 0:
        raise ValueError(
            f"--ref-reset-early-until-gen must be >= 0, got {args.ref_reset_early_until_gen}"
        )
    if int(args.soup_save_every) < 0:
        raise ValueError(f"--soup-save-every must be >= 0, got {args.soup_save_every}")
    if not (0.0 <= float(args.soup_start_frac) <= 1.0):
        raise ValueError(f"--soup-start-frac must be in [0, 1], got {args.soup_start_frac}")
    parse_edm2_sigmas(args.edm2_sigmas, expected_count=2)
    if args.no_muon:
        args.opt_mode = "adamw"
    if int(args.seed) in (81000, 91000):
        raise ValueError(
            f"Forbidden training seed {args.seed}: 81000 and 91000 are reserved strictly for "
            "held-out evaluation! Pass a non-eval training seed (e.g. --seed 301000)."
        )
    if int(args.fork_waves) < 1:
        raise ValueError(f"--fork-waves must be >= 1, got {args.fork_waves}")
    if int(args.fork_start_gen) < 0:
        raise ValueError(f"--fork-start-gen must be >= 0, got {args.fork_start_gen}")
    if int(args.fork_ramp_gens) < 0:
        raise ValueError(f"--fork-ramp-gens must be >= 0, got {args.fork_ramp_gens}")
    if not (0.0 <= float(args.league_mixed_table_frac) <= 1.0):
        raise ValueError(
            f"--league-mixed-table-frac must be in [0, 1], got {args.league_mixed_table_frac}"
        )
    if float(args.league_pfsp_prior_n) <= 0.0:
        raise ValueError(f"--league-pfsp-prior-n must be > 0, got {args.league_pfsp_prior_n}")
    if float(args.league_pfsp_eff_n_cap) < 0.0:
        raise ValueError(f"--league-pfsp-eff-n-cap must be >= 0, got {args.league_pfsp_eff_n_cap}")
    if float(args.league_pfsp_t_pl) <= 0.0:
        raise ValueError(f"--league-pfsp-t-pl must be > 0, got {args.league_pfsp_t_pl}")
    if float(args.league_pfsp_power) < 0.0:
        raise ValueError(f"--league-pfsp-power must be >= 0, got {args.league_pfsp_power}")
    if float(args.league_pfsp_c_ucb) < 0.0:
        raise ValueError(f"--league-pfsp-c-ucb must be >= 0, got {args.league_pfsp_c_ucb}")
    if not (0.0 <= float(args.league_pfsp_lam_shor_start) <= 1.0):
        raise ValueError(
            f"--league-pfsp-lam-shor-start must be in [0, 1], got {args.league_pfsp_lam_shor_start}"
        )
    if not (0.0 <= float(args.league_pfsp_lam_shor_end) <= 1.0):
        raise ValueError(
            f"--league-pfsp-lam-shor-end must be in [0, 1], got {args.league_pfsp_lam_shor_end}"
        )
    if float(args.league_min_anchor_weight) < 0.0 or float(args.league_min_dynamic_weight) < 0.0:
        raise ValueError("league min anchor/dynamic weights must be >= 0")
    if not np.isfinite(float(args.league_anchor_relax_pl)):
        raise ValueError(
            f"--league-anchor-relax-pl must be finite, got {args.league_anchor_relax_pl}"
        )
    if not (0.0 <= float(args.league_anchor_weight_floor) <= 1.0):
        raise ValueError(
            f"--league-anchor-weight-floor must be in [0, 1], got {args.league_anchor_weight_floor}"
        )
    if not (0.0 <= float(args.league_deficit_draw_prob) <= 1.0):
        raise ValueError(
            f"--league-deficit-draw-prob must be in [0, 1], got {args.league_deficit_draw_prob}"
        )
    parse_league_opp_weights(
        args.league_opp_weights,
        args.league_ckpts,
        league_ckpt=args.league_ckpt,
    )
    if (
        float(args.nap_w_out_cap) < 0.0
        or float(args.nap_gamma_decay) < 0.0
        or float(args.nap_gamma_drift_thr) < 0.0
    ):
        raise ValueError("--nap-* parameters must be >= 0")
    if int(args.nap_every) < 0:
        raise ValueError(f"--nap-every must be >= 0, got {args.nap_every}")
    nap_tgt_arg = str(args.nap_target).strip().lower()
    if nap_tgt_arg not in ("actor", "critic", "both"):
        raise ValueError(
            f"Unsupported --nap-target={args.nap_target!r}; expected actor|critic|both"
        )
    args.nap_target = nap_tgt_arg
    nap_beta_arg = float(args.nap_shrink_beta)
    if (not np.isfinite(nap_beta_arg)) or nap_beta_arg < 0.0 or nap_beta_arg >= 1.0:
        raise ValueError(
            f"--nap-shrink-beta must be finite and in [0, 1), got {args.nap_shrink_beta}"
        )
    if int(args.nap_start_gen) < 0:
        raise ValueError(f"--nap-start-gen must be >= 0, got {args.nap_start_gen}")
    if int(args.singular_clip_every) < 0:
        raise ValueError(f"--singular-clip-every must be >= 0, got {args.singular_clip_every}")
    sc_cmax_arg = float(args.singular_clip_cmax)
    if (not np.isfinite(sc_cmax_arg)) or sc_cmax_arg < 1.0:
        raise ValueError(
            f"--singular-clip-cmax must be finite and >= 1.0, got {args.singular_clip_cmax}"
        )
    if int(args.nap_every) > 0:
        if bool(args.enable_hyperball):
            raise ValueError("--nap-every > 0 is mutually exclusive with --enable-hyperball")
        if float(args.actor_gpa_mu_x) > 0.0 and float(args.actor_gpa_mu_y) > 0.0:
            raise ValueError("--nap-every > 0 is mutually exclusive with Smooth GPA in Stage-1")
    if int(args.singular_clip_every) > 0:
        if bool(args.enable_hyperball):
            raise ValueError(
                "--singular-clip-every > 0 is mutually exclusive with --enable-hyperball"
            )
        if float(args.actor_gpa_mu_x) > 0.0 and float(args.actor_gpa_mu_y) > 0.0:
            raise ValueError(
                "--singular-clip-every > 0 is mutually exclusive with Smooth GPA in Stage-1"
            )
    gae_lc_arg = float(args.gae_lambda_critic)
    if (not np.isfinite(gae_lc_arg)) or gae_lc_arg < 0.0 or gae_lc_arg > 1.0:
        raise ValueError(
            f"--gae-lambda-critic must be finite and in [0, 1], got {args.gae_lambda_critic}"
        )
    cispo_w_arg = float(args.cispo_weight)
    if (not np.isfinite(cispo_w_arg)) or cispo_w_arg < 0.0 or cispo_w_arg > 1.0:
        raise ValueError(f"--cispo-weight must be finite and in [0, 1], got {args.cispo_weight}")
    cispo_elo_arg = float(args.cispo_eps_lo)
    if not np.isfinite(cispo_elo_arg):
        raise ValueError(f"--cispo-eps-lo must be finite, got {args.cispo_eps_lo}")
    if cispo_elo_arg >= 0.0 and not (0.0 < cispo_elo_arg < 1.0):
        raise ValueError(
            f"--cispo-eps-lo must be < 0 (inherit --clip-lo) or in (0, 1), got {args.cispo_eps_lo}"
        )
    cispo_ehi_arg = float(args.cispo_eps_hi)
    if not np.isfinite(cispo_ehi_arg):
        raise ValueError(f"--cispo-eps-hi must be finite, got {args.cispo_eps_hi}")
    if cispo_w_arg > 0.0 and bool(args.use_hbspo):
        raise ValueError("--cispo-weight > 0 is mutually exclusive with --use-hbspo")
    if int(args.pion_start_gen) < 0:
        raise ValueError(f"--pion-start-gen must be >= 0, got {args.pion_start_gen}")
    if int(args.hyperball_start_gen) < 0:
        raise ValueError(f"--hyperball-start-gen must be >= 0, got {args.hyperball_start_gen}")
    if float(args.hyperball_muon_lr_ratio) <= 0.0:
        raise ValueError(
            f"--hyperball-muon-lr-ratio must be > 0, got {args.hyperball_muon_lr_ratio}"
        )
    if float(args.muon_wd) < 0.0:
        raise ValueError(f"--muon-wd must be >= 0, got {args.muon_wd}")
    for _l2_flag, _l2_val in (
        ("--critic-l2-init-wd", float(args.critic_l2_init_wd)),
        ("--actor-l2-init-wd", float(args.actor_l2_init_wd)),
        ("--q-huber-delta", float(args.q_huber_delta)),
        ("--q-rk4-weight", float(args.q_rk4_weight)),
        ("--q-mse-weight", float(args.q_mse_weight)),
    ):
        if (not np.isfinite(_l2_val)) or _l2_val < 0.0:
            raise ValueError(f"{_l2_flag} must be finite and >= 0, got {_l2_val}")
    if str(args.multi_utility_mix).strip():
        parse_multi_utility_mix(args.multi_utility_mix)
    if float(args.b2_pos_weight) <= 0.0:
        raise ValueError(f"--b2-pos-weight must be > 0, got {args.b2_pos_weight}")
    if float(args.kl_riichi_dama_beta) < 0.0:
        raise ValueError(f"--kl-riichi-dama-beta must be >= 0, got {args.kl_riichi_dama_beta}")
    if not (0.0 < float(args.p_dama_target) < 1.0):
        raise ValueError(f"--p-dama-target must be in (0, 1), got {args.p_dama_target}")
    if not (0.0 <= float(args.gae_lam_inter_start) <= 1.0):
        raise ValueError(f"--gae-lam-inter-start must be in [0, 1], got {args.gae_lam_inter_start}")
    if not (0.0 <= float(args.gae_lam_inter_end) <= 1.0):
        raise ValueError(f"--gae-lam-inter-end must be in [0, 1], got {args.gae_lam_inter_end}")
    if int(args.gae_lam_inter_anneal_gens) < 0:
        raise ValueError(
            f"--gae-lam-inter-anneal-gens must be >= 0, got {args.gae_lam_inter_anneal_gens}"
        )
    if float(args.event_gru_dw_lr_mult) <= 0.0:
        raise ValueError(f"--event-gru-dw-lr-mult must be > 0, got {args.event_gru_dw_lr_mult}")
    if not (0.0 <= float(args.wsd_stable_frac) <= 1.0):
        raise ValueError(f"--wsd-stable-frac must be in [0, 1], got {args.wsd_stable_frac}")
    if int(args.stage_target_gens) < 0:
        raise ValueError(f"--stage-target-gens must be >= 0, got {args.stage_target_gens}")
    if int(args.vgrp_min_round) < 0:
        raise ValueError(f"--vgrp-min-round must be >= 0, got {args.vgrp_min_round}")
    if args.fork_stop_at_kyoku and not (args.use_vgrp or args.vgrp_for_forks):
        raise ValueError(
            "--fork-stop-at-kyoku requires --use-vgrp or --vgrp-for-forks (P1-16): "
            "scrubbed kyoku-stop fork leaves must be valued by public V_GRP, not PrivQ."
        )
    if args.adv_spread_filter_q > 0.0:
        raise ValueError(
            "--adv-spread-filter-q > 0 violates Strategy Fusion (Theorem G6/CF1): "
            "hidden-world Q-spread filtering biases the public-state policy gradient and is disabled."
        )
    if str(args.opd_mode).strip().lower() == "1ply" and not args.allow_biased_1ply_opd:
        raise ValueError(
            "--opd-mode 1ply has provable Clairvoyance / Strategy-Fusion bias (P0-07); "
            "use --opd-mode hybrid_4ply or pass --allow-biased-1ply-opd strictly for unit "
            "tests/debugging."
        )
    if float(args.opd_loss_scale) < 0.0:
        raise ValueError(f"--opd-loss-scale must be >= 0, got {args.opd_loss_scale}")
    if float(args.dr_p_gate_p0) < 0.0 or float(args.dr_p_gate_p0) > 1.0:
        raise ValueError(f"--dr-p-gate-p0 must be in [0, 1], got {args.dr_p_gate_p0}")
    if float(args.q_beh_commit_floor) < 0.0 or float(args.q_beh_commit_floor) > 0.5:
        raise ValueError(f"--q-beh-commit-floor must be in [0, 0.5], got {args.q_beh_commit_floor}")
    si_eps_arg = float(args.single_interv_eps)
    if (not np.isfinite(si_eps_arg)) or si_eps_arg < 0.0 or si_eps_arg >= 0.99:
        raise ValueError(f"--single-interv-eps must be in [0, 0.99), got {args.single_interv_eps}")
    if si_eps_arg > 0.0 and float(args.q_beh_commit_floor) > 0.0:
        raise ValueError(
            "--single-interv-eps > 0 and --q-beh-commit-floor > 0 are mutually exclusive."
        )
    rb_k_arg = float(args.rb_gate_kappa)
    if (not np.isfinite(rb_k_arg)) or rb_k_arg < 0.0:
        raise ValueError(f"--rb-gate-kappa must be finite and >= 0, got {args.rb_gate_kappa}")
    if rb_k_arg > 0.0 and si_eps_arg <= 0.0:
        raise ValueError("--rb-gate-kappa > 0 requires --single-interv-eps > 0.")
    if rb_k_arg > 0.0 and bool(args.kl_ema_forward):
        raise ValueError(
            "--rb-gate-kappa > 0 requires --no-kl-ema-forward (Thm 87 K_gate is Reverse-KL only)."
        )
    if (not np.isfinite(float(args.rb_gate_c_scale))) or float(args.rb_gate_c_scale) <= 0.0:
        raise ValueError(f"--rb-gate-c-scale must be finite and > 0, got {args.rb_gate_c_scale}")
    if (not np.isfinite(float(args.rb_gate_delta_z_max))) or float(args.rb_gate_delta_z_max) <= 0.0:
        raise ValueError(
            f"--rb-gate-delta-z-max must be finite and > 0, got {args.rb_gate_delta_z_max}"
        )
    if float(args.privq_tql_attn_ent_beta) < 0.0:
        raise ValueError(
            f"--privq-tql-attn-ent-beta must be >= 0, got {args.privq_tql_attn_ent_beta}"
        )
    if not (0.0 < float(args.privq_tql_attn_ent_target) <= 1.0):
        raise ValueError(
            f"--privq-tql-attn-ent-target must be in (0, 1], got {args.privq_tql_attn_ent_target}"
        )
    if int(args.privq_tql_batch_size) < 1:
        raise ValueError(f"--privq-tql-batch-size must be >= 1, got {args.privq_tql_batch_size}")
    if float(args.reading_target_weight) < 0.0:
        raise ValueError(f"--reading-target-weight must be >= 0, got {args.reading_target_weight}")
    if (not np.isfinite(float(args.hlgauss_weight))) or float(args.hlgauss_weight) < 0.0:
        raise ValueError(f"--hlgauss-weight must be finite and >= 0, got {args.hlgauss_weight}")
    if (not np.isfinite(float(args.actor_rank4_weight))) or (
        not np.isfinite(float(args.actor_hlgauss_weight))
    ):
        raise ValueError(
            "--actor-rank4-weight and --actor-hlgauss-weight must be finite "
            f"(got {args.actor_rank4_weight}, {args.actor_hlgauss_weight})"
        )
    if (not np.isfinite(float(args.cand_target_weight))) or float(args.cand_target_weight) < 0.0:
        raise ValueError(
            f"--cand-target-weight must be finite and >= 0, got {args.cand_target_weight}"
        )
    if (not np.isfinite(float(args.clip_power))) or float(args.clip_power) < 0.0:
        raise ValueError(f"--clip-power must be finite and >= 0, got {args.clip_power}")
    if (not np.isfinite(float(args.clip_min))) or float(args.clip_min) < 0.0:
        raise ValueError(f"--clip-min must be finite and >= 0, got {args.clip_min}")
    if (not np.isfinite(float(args.kl_ema_power))) or float(args.kl_ema_power) < 0.0:
        raise ValueError(f"--kl-ema-power must be finite and >= 0, got {args.kl_ema_power}")
    if (not np.isfinite(float(args.kl_ema_g0))) or float(args.kl_ema_g0) < 0.0:
        raise ValueError(f"--kl-ema-g0 must be finite and >= 0, got {args.kl_ema_g0}")
    if bool(args.kl_ref_frozen_bc):
        if bool(args.kl_ema_forward):
            raise ValueError(
                "--kl-ref-frozen-bc requires --no-kl-ema-forward (Reverse-KL only; "
                "Forward-KL to BC was empirically falsified at -9.67 PL120 in F5)."
            )
        if int(args.ref_reset_every) > 0 or int(args.ref_reset_early_every) > 0:
            raise ValueError(
                "--kl-ref-frozen-bc is mutually exclusive with --ref-reset-every > 0 "
                f"(got --ref-reset-every={args.ref_reset_every}, "
                f"--ref-reset-early-every={args.ref_reset_early_every})."
            )
        kl_ref_explicit = str(args.kl_ref_ckpt).strip()
        init_actor_arg = str(args.init_actor).strip()
        resume_dir_arg = str(args.resume_dir).strip()
        if kl_ref_explicit:
            if not Path(kl_ref_explicit).is_file():
                raise ValueError(
                    f"--kl-ref-frozen-bc: --kl-ref-ckpt does not exist: {kl_ref_explicit!r}"
                )
        else:
            has_init_actor = bool(init_actor_arg and Path(init_actor_arg).is_file())
            has_resumed_kl_ref = bool(
                resume_dir_arg and _find_resume_kl_ref(resume_dir_arg) is not None
            )
            if not (has_init_actor or has_resumed_kl_ref):
                raise ValueError(
                    "--kl-ref-frozen-bc requires an existing --kl-ref-ckpt, --init-actor, or "
                    "persisted actor.kl_ref.safetensors inside --resume-dir."
                )
    kl_active = (float(args.kl_ema_beta) > 0.0) or (
        float(args.kl_ema_power) <= 0.0 and float(args.kl_ema_end) > 0.0
    )
    if int(args.ref_reset_every) > 0 and bool(args.kl_ema_forward) and kl_active:
        raise ValueError(
            "--ref-reset-every > 0 requires Reverse-KL (--no-kl-ema-forward); "
            "Forward-KL was empirically falsified (F5 -9.67 PL120)."
        )
    if (not np.isfinite(float(args.core_muon_lr_mult))) or float(args.core_muon_lr_mult) < 0.0:
        raise ValueError(
            f"--core-muon-lr-mult must be finite and >= 0, got {args.core_muon_lr_mult}"
        )
    if (not np.isfinite(float(args.loop_kd_weight))) or float(args.loop_kd_weight) < 0.0:
        raise ValueError(f"--loop-kd-weight must be finite and >= 0, got {args.loop_kd_weight}")
    if (not np.isfinite(float(args.kl_unif_fwd_scale_end))) or float(
        args.kl_unif_fwd_scale_end
    ) < 0.0:
        raise ValueError(
            f"--kl-unif-fwd-scale-end must be finite and >= 0, got {args.kl_unif_fwd_scale_end}"
        )
    if float(args.pion_s1_guard_beta) < 0.0:
        raise ValueError(f"--pion-s1-guard-beta must be >= 0, got {args.pion_s1_guard_beta}")
    if int(args.opd_buffer_batch_size) < 1:
        raise ValueError(f"--opd-buffer-batch-size must be >= 1, got {args.opd_buffer_batch_size}")
    if not (0.0 <= float(args.opd_buffer_override_frac) <= 1.0):
        raise ValueError(
            f"--opd-buffer-override-frac must be in [0, 1], got {args.opd_buffer_override_frac}"
        )
    if float(args.opd_buffer_max_passes) <= 0.0:
        raise ValueError(f"--opd-buffer-max-passes must be > 0, got {args.opd_buffer_max_passes}")
    if float(args.opd_buffer_anchor_weight) < 0.0:
        raise ValueError(
            f"--opd-buffer-anchor-weight must be >= 0, got {args.opd_buffer_anchor_weight}"
        )
    if float(args.opd_buffer_grad_ratio_target) <= 0.0:
        raise ValueError(
            f"--opd-buffer-grad-ratio-target must be > 0, got {args.opd_buffer_grad_ratio_target}"
        )
    if float(args.opd_buffer_lr_scale) < 0.0:
        raise ValueError(f"--opd-buffer-lr-scale must be >= 0, got {args.opd_buffer_lr_scale}")
    if (not np.isfinite(float(args.kickstart_beta_start))) or float(
        args.kickstart_beta_start
    ) < 0.0:
        raise ValueError(
            f"--kickstart-beta-start must be finite and >= 0, got {args.kickstart_beta_start}"
        )
    if (not np.isfinite(float(args.kickstart_temp))) or float(args.kickstart_temp) <= 0.0:
        raise ValueError(f"--kickstart-temp must be finite and > 0, got {args.kickstart_temp}")
    if int(args.kickstart_decay_gens) < 0:
        raise ValueError(f"--kickstart-decay-gens must be >= 0, got {args.kickstart_decay_gens}")
    if args.utility_mode != "tenhou" and abs(float(args.lambda_4th) - 8.5) > 1.0e-6:
        raise ValueError(
            f"--lambda-4th={args.lambda_4th} has no effect when "
            f"--utility-mode={args.utility_mode!r} (P1-01); pass --utility-mode tenhou to "
            "customize the 4th-place penalty or keep default --lambda-4th 8.5."
        )
    er_beta = float(args.entropic_risk_beta)
    if (not np.isfinite(er_beta)) or abs(er_beta) > 5.0:
        raise ValueError(
            f"--entropic-risk-beta must be finite and in [-5.0, 5.0], got {args.entropic_risk_beta}"
        )
    if abs(er_beta) > 0.0 and str(args.multi_utility_mix).strip():
        raise ValueError(
            f"--entropic-risk-beta={args.entropic_risk_beta} is mutually exclusive with "
            f"non-empty --multi-utility-mix={args.multi_utility_mix!r}"
        )
    kl_cov_f = float(args.kl_cov_frac)
    if (not np.isfinite(kl_cov_f)) or kl_cov_f < 0.0 or kl_cov_f > 1.0:
        raise ValueError(
            f"--kl-cov-frac must be finite and in [0.0, 1.0], got {args.kl_cov_frac!r}"
        )
    kl_cov_c = float(args.kl_cov_coef)
    if (not np.isfinite(kl_cov_c)) or kl_cov_c < 0.0:
        raise ValueError(f"--kl-cov-coef must be finite and >= 0.0, got {args.kl_cov_coef!r}")
    kl_cov_m = str(args.kl_cov_mode).strip().lower()
    if kl_cov_m not in ("clip_cov", "ema", "old"):
        raise ValueError(
            f"Unsupported --kl-cov-mode={args.kl_cov_mode!r}; expected clip_cov|ema|old"
        )
    args.kl_cov_mode = kl_cov_m
    if kl_cov_m == "clip_cov" and kl_cov_c > 1.0:
        raise ValueError(
            f"--kl-cov-coef must be in [0.0, 1.0] when --kl-cov-mode='clip_cov', "
            f"got {args.kl_cov_coef!r}"
        )
    if (
        kl_cov_m == "old"
        and kl_cov_f > 0.0
        and kl_cov_c > 0.0
        and int(args.ppo_epochs) == 1
        and int(args.num_minibatches) == 1
    ):
        raise ValueError(
            "--kl-cov-mode='old' with --kl-cov-frac > 0 and --kl-cov-coef > 0 is a no-op when "
            "--ppo-epochs == 1 and --num-minibatches == 1 (grad D_KL(pi_old || pi_new) == 0 at "
            "theta == theta_old); use --kl-cov-mode='clip_cov' or 'ema', or set "
            "--ppo-epochs > 1 / --num-minibatches > 1"
        )
    if args.wave9_vr_pack:
        args.aivat_in_rl = True
        if args.imag_deal_m <= 0:
            args.imag_deal_m = 4
        args.fork_per_seat_draw_queues = True
        if args.live_vpi is None:
            args.live_vpi = True
        if args.adaptive_dr_cstar is None:
            args.adaptive_dr_cstar = True
        if args.fix_qmse_jacobian is None:
            args.fix_qmse_jacobian = True
        if args.unify_trunc_head is None:
            args.unify_trunc_head = True
        args.fork_delta_p = True
    args.live_vpi = bool(args.live_vpi) if args.live_vpi is not None else False
    args.adaptive_dr_cstar = (
        bool(args.adaptive_dr_cstar) if args.adaptive_dr_cstar is not None else False
    )
    args.fix_qmse_jacobian = (
        bool(args.fix_qmse_jacobian) if args.fix_qmse_jacobian is not None else False
    )
    args.unify_trunc_head = (
        bool(args.unify_trunc_head) if args.unify_trunc_head is not None else False
    )
    return args


def _check_alerts(
    m: dict[str, float],
    hist: list[dict[str, float]] | None = None,
    *,
    kl_ref_frozen_bc: bool = False,
    ref_reset_every: int = 0,
) -> list[dict[str, Any]]:
    """Calibrated inline TPU alerts aligned 1:1 with `clearml_v72_tailer.py:AlertState`."""
    alerts: list[dict[str, Any]] = []
    g = int(m["gen"])
    from_scratch = bool(m.get("from_scratch", False))
    ent_v = m.get("actor/entropy", m.get("entropy"))
    actor_stepped = bool(m.get("actor_stepped", 0.0) > 0.5) or (
        ent_v is not None and float(ent_v) > 0.0 and ("actor_stepped" not in m)
    )
    recent = (hist[-9:] if hist else []) + [m]
    recent5 = recent[-5:]
    recent20 = (hist[-19:] if hist else []) + [m]
    stepped_recent = [
        x
        for x in recent
        if (x.get("actor_stepped", 0.0) > 0.5)
        or ("actor_stepped" not in x and float(x.get("actor/entropy", x.get("entropy", 0.0))) > 0.0)
    ]

    if m.get("nonfinite", 0.0) > 0.0:
        alerts.append({"level": "RED", "rule": "nonfinite_grad", "gen": g, "val": m["nonfinite"]})
    ep0 = abs(float(m.get("ep0_init_kl", 0.0)))
    if ep0 > 2.0e-4:
        alerts.append({"level": "RED", "rule": "ep0_init_kl_spike", "gen": g, "val": ep0})
    elif ep0 > 5.0e-5:
        alerts.append({"level": "YELLOW", "rule": "ep0_init_kl_warn", "gen": g, "val": ep0})

    if "actor/loss_b1" in m:
        b1 = float(m["actor/loss_b1"])
        if b1 > 2.50:
            alerts.append(
                {"level": "RED", "rule": "b1_loss_unnormalized_or_explode", "gen": g, "val": b1}
            )
        elif g >= 50 and b1 > 1.25:
            alerts.append({"level": "YELLOW", "rule": "b1_loss_high", "gen": g, "val": b1})

    if actor_stepped and ent_v is not None and float(ent_v) > 0.0:
        ent = float(ent_v)
        ent_hi_red = 2.80 if (from_scratch and g < 64) else 2.40
        if ent < 0.18:
            alerts.append({"level": "RED", "rule": "entropy_collapse", "gen": g, "val": ent})
        elif ent < 0.32:
            alerts.append({"level": "YELLOW", "rule": "entropy_low", "gen": g, "val": ent})
        elif ent > ent_hi_red:
            alerts.append({"level": "RED", "rule": "entropy_explosion", "gen": g, "val": ent})
        elif g >= 2000 and ent > 1.35:
            alerts.append({"level": "YELLOW", "rule": "entropy_high", "gen": g, "val": ent})

    if actor_stepped and "actor/approx_kl" in m:
        akl = abs(float(m["actor/approx_kl"]))
        prev_akl_high = (
            len(stepped_recent) >= 2
            and abs(float(stepped_recent[-2].get("actor/approx_kl", 0.0))) > 0.20
        )
        if akl > 0.50 or (akl > 0.20 and prev_akl_high):
            alerts.append({"level": "RED", "rule": "approx_kl_explode", "gen": g, "val": akl})
        elif akl > 0.05:
            alerts.append({"level": "YELLOW", "rule": "approx_kl_high", "gen": g, "val": akl})

    kl_min_gen = 100 if from_scratch else 50
    if actor_stepped and g >= kl_min_gen and "kl_ema" in m:
        kle_vals = [float(x["kl_ema"]) for x in stepped_recent[-5:] if "kl_ema" in x]
        if len(kle_vals) >= 5:
            mean_kle = sum(kle_vals) / len(kle_vals)
            if kl_ref_frozen_bc:
                kl_ema_red = 1.50
                kl_ema_yel = 0.75
            elif from_scratch and (g < 384) and (int(ref_reset_every) > 0):
                kl_ema_red = 0.80
                kl_ema_yel = 0.40
            else:
                kl_ema_red = 0.35
                kl_ema_yel = 0.15
            if mean_kle > kl_ema_red:
                alerts.append(
                    {"level": "RED", "rule": "kl_ema_divergence", "gen": g, "val": mean_kle}
                )
            elif mean_kle > kl_ema_yel:
                alerts.append(
                    {"level": "YELLOW", "rule": "kl_ema_spike", "gen": g, "val": mean_kle}
                )

    agn = float(m.get("actor_grad_norm", 0.0))
    cgn = float(m.get("critic_grad_norm", 0.0))
    max_gn = max(agn, cgn)
    prev_gn_high = (
        len(recent) >= 2
        and max(
            float(recent[-2].get("actor_grad_norm", 0.0)),
            float(recent[-2].get("critic_grad_norm", 0.0)),
        )
        > 50.0
    )
    if max_gn > 200.0 or (max_gn > 50.0 and prev_gn_high):
        alerts.append(
            {
                "level": "RED",
                "rule": "grad_norm_explode",
                "gen": g,
                "actor_gn": agn,
                "critic_gn": cgn,
            }
        )
    elif max_gn > 10.0:
        alerts.append(
            {
                "level": "YELLOW",
                "rule": "grad_norm_spike",
                "gen": g,
                "actor_gn": agn,
                "critic_gn": cgn,
            }
        )

    if actor_stepped and g >= 30 and "adv_std" in m:
        astd = float(m["adv_std"])
        bad_astd = (astd < 1.0e-4) or (astd > 2.5)
        consec_bad_astd = (
            bad_astd
            and len(stepped_recent) >= 3
            and all(
                (float(x.get("adv_std", 0.1)) < 1.0e-4) or (float(x.get("adv_std", 0.1)) > 2.5)
                for x in stepped_recent[-3:]
                if "adv_std" in x
            )
            and sum(1 for x in stepped_recent[-3:] if "adv_std" in x) >= 3
        )
        if consec_bad_astd:
            alerts.append(
                {"level": "RED", "rule": "adv_std_collapse_or_explode", "gen": g, "val": astd}
            )
        elif astd < 0.02 or astd > 0.80:
            alerts.append({"level": "YELLOW", "rule": "adv_std_anomaly", "gen": g, "val": astd})

    # Calibrated HL-Gauss guard: never false-RED on scratch draws (H(y=0)=1.2431) or uniform init (ln(21)=3.0445)
    hlg_v = m.get("critic/v_hlg_ce", m.get("hlgauss"))
    hlg_min_gen = 100 if from_scratch else 50
    if g >= hlg_min_gen and hlg_v is not None and float(hlg_v) > 0.0:
        hlg = float(hlg_v)
        if hlg < 0.50 or hlg > 3.50:
            alerts.append(
                {"level": "RED", "rule": "hlgauss_collapse_or_explode", "gen": g, "val": hlg}
            )

    min_fork_gen = 250 if from_scratch else 60
    if (
        actor_stepped
        and g >= min_fork_gen
        and len(recent20) >= 16
        and float(m.get("fork_unif_valid", 0.0)) >= 16.0
        and float(m.get("fork_unif_nz", 0.0)) > 0.0
        and "fork_sign_acc" in m
    ):
        nz_recent20 = [
            x
            for x in recent20
            if ("fork_sign_acc" in x)
            and float(x.get("fork_unif_valid", 0.0)) >= 16.0
            and float(x.get("fork_unif_nz", 0.0)) > 0.0
        ]
        tot_unif_nz = sum(float(x.get("fork_unif_nz", 0.0)) for x in nz_recent20)
        if len(nz_recent20) >= 16 and tot_unif_nz >= 256.0:
            fsa_mean = sum(float(x.get("fork_sign_acc", 0.5)) for x in nz_recent20) / len(
                nz_recent20
            )
            fsl_med = float(np.median([float(x.get("fork_gap_slope", 0.0)) for x in nz_recent20]))
            strat_vals: list[float] = []
            for x in nz_recent20:
                sv = x.get("strat_fork_sign_acc", x.get("strat_fsign"))
                if sv is not None and float(x.get("fork_strat_valid", 1.0)) > 0.0:
                    strat_vals.append(float(sv))
            strat_confirmed = (
                True if not strat_vals else ((sum(strat_vals) / len(strat_vals)) < 0.50)
            )
            if fsa_mean < 0.40 and fsl_med < 0.0 and strat_confirmed:
                alerts.append(
                    {
                        "level": "RED",
                        "rule": "fork_sign_inverted",
                        "gen": g,
                        "val": fsa_mean,
                        "slope": fsl_med,
                    }
                )
            elif fsa_mean < 0.46:
                alerts.append(
                    {
                        "level": "YELLOW",
                        "rule": "fork_sign_low",
                        "gen": g,
                        "val": fsa_mean,
                        "slope": fsl_med,
                    }
                )

    ent5_vals = [
        float(x["actor/entropy"])
        for x in recent5
        if "actor/entropy" in x and float(x["actor/entropy"]) > 0.0
    ]
    mean_ent5 = (sum(ent5_vals) / len(ent5_vals)) if ent5_vals else 9.9
    style_guard_active = (
        (not from_scratch and g >= 100)
        or (from_scratch and g >= 400 and mean_ent5 < 0.95)
        or (g >= 2000)
    )
    kyoku_ok = (
        True
        if not any("kyokus_done" in x for x in recent5)
        else (sum(float(x.get("kyokus_done", 0.0)) for x in recent5) >= 64.0)
    )
    if (
        actor_stepped
        and style_guard_active
        and kyoku_ok
        and len(recent5) >= 5
        and ("hero_dealin_per_kyoku" in m or "table_ron_per_kyoku" in m or "dealin_per_kyoku" in m)
    ):
        has_hero_dl = "hero_dealin_per_kyoku" in m and all(
            "hero_dealin_per_kyoku" in x for x in recent5
        )
        hdl_mean = (
            sum(float(x.get("hero_dealin_per_kyoku", 0.13)) for x in recent5) / len(recent5)
            if has_hero_dl
            else None
        )
        tdl_mean = sum(
            float(x.get("table_ron_per_kyoku", x.get("dealin_per_kyoku", 0.4))) for x in recent5
        ) / len(recent5)
        hdl_hi_red = 0.26 if from_scratch else 0.22
        tdl_hi_red = 0.72 if from_scratch else 0.64
        if (hdl_mean is not None and hdl_mean > hdl_hi_red) or (tdl_mean > tdl_hi_red):
            alerts.append(
                {
                    "level": "RED",
                    "rule": "dealin_spike",
                    "gen": g,
                    "val": hdl_mean
                    if (hdl_mean is not None and hdl_mean > hdl_hi_red)
                    else tdl_mean,
                    **({"hero_dealin_per_kyoku": hdl_mean} if hdl_mean is not None else {}),
                    "table_ron_per_kyoku": tdl_mean,
                }
            )
        elif (hdl_mean is not None and hdl_mean > 0.18) or (tdl_mean > 0.58):
            alerts.append(
                {
                    "level": "YELLOW",
                    "rule": "dealin_drift_warn",
                    "gen": g,
                    "val": hdl_mean if (hdl_mean is not None and hdl_mean > 0.18) else tdl_mean,
                    **({"hero_dealin_per_kyoku": hdl_mean} if hdl_mean is not None else {}),
                    "table_ron_per_kyoku": tdl_mean,
                }
            )

    critic_div_min_gen = 100 if from_scratch else 50
    if g >= critic_div_min_gen and float(m.get("critic/q_act_rk4_ce", 0.0)) > 1.45:
        alerts.append(
            {"level": "RED", "rule": "critic_divergence", "gen": g, "val": m["critic/q_act_rk4_ce"]}
        )

    tv_unif_n = float(m.get("tv_unif_n", m.get("tv_heldout_fill", 0.0)))
    if g >= 100 and tv_unif_n >= 128.0 and "tv_unif/tv_q_rk4_ce" in m:
        tv_ce = float(m["tv_unif/tv_q_rk4_ce"])
        tv_mse = float(m.get("tv_unif/tv_q_mse", 0.0))
        if tv_ce > 1.48 or tv_mse > 0.65:
            alerts.append({"level": "RED", "rule": "tv_critic_divergence", "gen": g, "val": tv_ce})
        tv_tr_ce = float(m.get("tv/tv_q_rk4_ce", m.get("tv_rk4_ce", 0.0)))
        if tv_tr_ce > 0.0 and float(m.get("tv_active", 0.0)) > 0.0:
            gaps = [
                (
                    float(x.get("tv_unif/tv_q_rk4_ce", 0.0))
                    - float(x.get("tv/tv_q_rk4_ce", x.get("tv_rk4_ce", 0.0)))
                )
                for x in recent[-10:]
                if float(x.get("tv_unif_n", x.get("tv_heldout_fill", 0.0))) >= 128.0
                and float(x.get("tv/tv_q_rk4_ce", x.get("tv_rk4_ce", 0.0))) > 0.0
                and float(x.get("tv_unif/tv_q_rk4_ce", 0.0)) > 0.0
            ]
            if len(gaps) >= 10:
                gap_mean = sum(gaps) / len(gaps)
                if gap_mean > 0.28:
                    alerts.append(
                        {
                            "level": "RED",
                            "rule": "tv_overfit_gap",
                            "gen": g,
                            "val": gap_mean,
                            "train_ce": tv_tr_ce,
                            "unif_ce": tv_ce,
                        }
                    )
                elif gap_mean > 0.18:
                    alerts.append(
                        {
                            "level": "YELLOW",
                            "rule": "tv_overfit_gap",
                            "gen": g,
                            "val": gap_mean,
                            "train_ce": tv_tr_ce,
                            "unif_ce": tv_ce,
                        }
                    )
    return alerts


def _cfg_meta_flags(cfg: V72ModelConfig) -> dict[str, Any]:
    """Extract canonical P1-1 safetensors architecture flags from a `V72ModelConfig`."""
    flags: dict[str, Any] = {
        "enable_event_gru": bool(cfg.enable_event_gru),
        "enable_s3_equiv": bool(cfg.enable_s3_equiv),
        "directed_graph_bias": bool(cfg.directed_graph_bias),
        "enable_boardmix": bool(cfg.enable_boardmix),
        "enable_cand_direct": bool(cfg.enable_cand_direct),
    }
    if cfg.uses_per_tile_readout:
        flags["readout_mode"] = str(cfg.readout_mode)
        flags["readout_tile_slots"] = int(cfg.readout_tile_slots)
    if cfg.uses_critic_perm24:
        flags["critic_perm24"] = True
    if cfg.uses_critic_assign4x4:
        flags["critic_assign4x4"] = True
    if cfg.retro_event_pool:
        flags["retro_event_pool"] = True
    if cfg.retro_event_residual:
        flags["retro_event_residual"] = True
    return flags


def _guard_init_privq_factorization_a(args: argparse.Namespace, *, init_privq_path: str) -> None:
    """Reconcile `--privq-factorization-a` against `--init-privq` safetensors metadata."""
    ckpt_path = str(init_privq_path or "").strip()
    if not ckpt_path or not Path(ckpt_path).is_file():
        return
    try:
        pq_meta = load_safetensors_metadata(ckpt_path)
    except (OSError, ValueError, RuntimeError):
        return
    if "privq_factorization_a" not in pq_meta:
        return
    meta_fact_a = str(pq_meta["privq_factorization_a"]).strip().lower() in ("1", "true", "yes")
    if meta_fact_a and (not bool(args.privq_factorization_a)):
        args.privq_factorization_a = True
        print(
            f"[INIT-PRIVQ] Auto-enabled --privq-factorization-a=True from checkpoint "
            f"metadata ({ckpt_path}, privq_factorization_a={pq_meta['privq_factorization_a']!r})",
            flush=True,
        )
    elif (not meta_fact_a) and bool(args.privq_factorization_a):
        raise ValueError(
            f"[INIT-PRIVQ] --privq-factorization-a=True conflicts with checkpoint metadata "
            f"privq_factorization_a={pq_meta['privq_factorization_a']!r} in {ckpt_path}; "
            f"refusing to feed Factorization-A features into a Factorization-B checkpoint."
        )


def _validate_wave4_startup_args(args: argparse.Namespace) -> None:
    """Enforce fail-fast Wave-4 startup invariants (after parse_args auto-clear of skip_actor_value_head)."""
    use_actor_gpa = bool(float(args.actor_gpa_mu_x) > 0.0 and float(args.actor_gpa_mu_y) > 0.0)
    if use_actor_gpa and args.enable_hyperball:
        raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
    if float(args.s34_reset_prob) > 0.0 and int(args.crn_group) != 1:
        raise ValueError(
            f"--s34-reset-prob={args.s34_reset_prob} requires --crn-group 1 "
            f"(got --crn-group {args.crn_group})"
        )
    if float(args.draw_cv37_weight) > 0.0 and (not bool(args.privq_factorization_a)):
        raise ValueError(
            "--draw-cv37-weight > 0 requires --privq-factorization-a "
            "to prevent future-wall leakage in PrivQ features."
        )
    if float(args.actor_vh_priv_blend) > 0.0 and bool(args.skip_actor_value_head):
        raise ValueError(
            "--actor-vh-priv-blend > 0 conflicts with --skip-actor-value-head; "
            "pass --no-skip-actor-value-head or positive --actor-rank4-weight / "
            "--actor-hlgauss-weight."
        )
    ks_beta = float(getattr(args, "kickstart_beta_start", 0.0))
    ks_decay = int(getattr(args, "kickstart_decay_gens", 0))
    ks_ckpt = str(getattr(args, "kickstart_teacher_ckpt", "") or "").strip()
    if ks_beta > 0.0 and ks_decay > 0 and not ks_ckpt:
        raise ValueError(
            "--kickstart-beta-start > 0 and --kickstart-decay-gens > 0 require "
            "--kickstart-teacher-ckpt to be non-empty."
        )


def _build_ckpt_metadata(
    *,
    git_sha: str,
    preset: str,
    backend: str,
    is_ema: bool,
    ema_kind: str,
    gen: int,
    total_decisions: int,
    opt_mode: str,
    use_muon: bool,
    privq_factorization_a: bool = False,
    canary_hash: str = "",
    style4: list[float] | tuple[float, ...] | None = None,
    wire_version: int = 6,
    enable_event_gru: bool = True,
    enable_s3_equiv: bool = False,
    directed_graph_bias: bool = False,
    enable_boardmix: bool = False,
    enable_cand_direct: bool = False,
    readout_mode: str | None = None,
    readout_tile_slots: int | None = None,
    critic_perm24: bool = False,
    critic_assign4x4: bool = False,
    retro_event_pool: bool = False,
    retro_event_residual: bool = False,
    b2_mode: str | None = None,
    b2_pos_weight: float | None = None,
    b2_danger_pos_weight: float | None = None,
) -> dict[str, str]:
    wv_i = int(wire_version)
    max_ev_i = default_max_events_for_wire(wv_i)
    meta = {
        "git_sha": git_sha,
        "arch": preset,
        "backend": backend,
        "is_ema": "true" if is_ema else "false",
        "ema_kind": ema_kind,
        "gen": str(int(gen)),
        "total_decisions": str(int(total_decisions)),
        "opt_mode": opt_mode,
        "use_muon": "true" if use_muon else "false",
        "privq_factorization_a": "true" if privq_factorization_a else "false",
        "wire_version": str(wv_i),
        "max_events": str(max_ev_i),
        "enable_event_gru": "1" if enable_event_gru else "0",
        "enable_s3_equiv": "1" if enable_s3_equiv else "0",
        "directed_graph_bias": "1" if directed_graph_bias else "0",
        "enable_boardmix": "1" if enable_boardmix else "0",
        "enable_cand_direct": "1" if enable_cand_direct else "0",
        "wire_features_v2": "true",
        "b1_norm_unseen": "true",
        "b1_norm_90": "exact_n_unseen",
    }
    if readout_mode == READOUT_MODE_PER_TILE:
        meta["readout_mode"] = str(readout_mode)
        if readout_tile_slots is not None:
            meta["readout_tile_slots"] = str(int(readout_tile_slots))
    if critic_perm24:
        meta["critic_perm24"] = "1"
    if critic_assign4x4:
        meta["critic_assign4x4"] = "true"
    if retro_event_pool:
        meta["retro_event_pool"] = "true"
    if retro_event_residual:
        meta["retro_event_residual"] = "true"
    if b2_mode is not None and str(b2_mode).strip():
        meta["b2_mode"] = str(b2_mode).strip()
    if b2_pos_weight is not None:
        meta["b2_pos_weight"] = str(float(b2_pos_weight))
    if b2_danger_pos_weight is not None:
        meta["b2_danger_pos_weight"] = str(float(b2_danger_pos_weight))
    if canary_hash:
        meta["canary_logit_hash"] = canary_hash
    if style4 is not None and len(style4) == 4:
        clean_s4 = _sanitize_style4(style4, style4_version=_STYLE4_VERSION)
        meta["style4"] = json.dumps([round(float(v), 6) for v in clean_s4])
        meta["style4_version"] = _STYLE4_VERSION
    return meta


def _resolve_actor_b2_meta(rl_cfg: V72RlConfig, *, init_actor_path: str) -> dict[str, Any]:
    """Resolve Actor B2 metadata; preserve base ckpt B2 fields whenever `rl_cfg.b2_weight == 0`."""
    if float(rl_cfg.b2_weight) > 0.0:
        return {"b2_pos_weight": float(rl_cfg.b2_pos_weight)}
    ckpt_path = str(init_actor_path or "").strip()
    if not ckpt_path or not Path(ckpt_path).is_file():
        return {}
    try:
        base_meta = load_safetensors_metadata(ckpt_path)
    except (OSError, ValueError, RuntimeError):
        return {}
    out: dict[str, Any] = {}
    raw_mode = str(base_meta.get("b2_mode", "")).strip()
    if raw_mode:
        out["b2_mode"] = raw_mode
    for k in ("b2_pos_weight", "b2_danger_pos_weight"):
        raw_v = str(base_meta.get(k, "")).strip()
        if raw_v:
            try:
                v_f = float(raw_v)
            except ValueError:
                v_f = None
            if v_f is not None and math.isfinite(v_f) and v_f > 0.0:
                out[k] = v_f
    return out


def _resolve_initial_eval_ema_steps(
    ap_eval_ema: Mapping[str, Any] | None,
    *,
    start_gen: int = 1,
) -> int:
    """Return initial `_eval_ema_steps` prior to optional `restore_trainer_state`.

    Standalone `--init-eval-ema` checkpoints lack a resumed `trainer_state` to
    restore `eval_ema_steps`; starting at `steps=0` would apply `beta=0.10` on
    Gen 1 and overwrite 90% of the pre-warmed EMA weights. Floor at
    `max(1000, int(start_gen))` when `ap_eval_ema` is loaded, and keep `0` when
    initializing fresh from `state.actor_ema` so stale Gen-0 weights decay smoothly.
    """
    if ap_eval_ema is not None:
        return max(1000, int(start_gen))
    return 0


def resolve_rl_model_configs(
    args: argparse.Namespace,
    *,
    init_actor_path: str = "",
    init_privq_path: str = "",
) -> tuple[V72ModelConfig, V72ModelConfig]:
    """Build Actor & PrivQCritic configs while honoring preset defaults for unset CLI flags."""
    privq_preset = str(args.privq_preset or args.preset)
    want_actor_qpub = float(args.actor_qpub_rank4_weight) > 0.0
    want_draw_cv37 = float(args.draw_cv37_weight) > 0.0
    eff_readout_mode, eff_readout_tile_slots = resolve_actor_readout_cfg(
        args, init_actor_path=init_actor_path
    )
    eff_critic_perm24 = resolve_privq_critic_perm24(args, init_privq_path=init_privq_path)
    eff_critic_assign4x4 = resolve_privq_critic_assign4x4(args, init_privq_path=init_privq_path)
    if eff_critic_perm24 and eff_critic_assign4x4:
        raise ValueError(
            "--critic-perm24 and --critic-assign4x4 are mutually exclusive "
            f"(resolved from CLI and --init-privq={init_privq_path!r})."
        )
    eff_retro_event_pool = resolve_retro_event_pool(
        args, init_actor_path=init_actor_path, init_privq_path=init_privq_path
    )
    eff_retro_event_residual = resolve_retro_event_residual(
        args, init_actor_path=init_actor_path, init_privq_path=init_privq_path
    )
    if eff_readout_mode == READOUT_MODE_PER_TILE and bool(args.cand_direct):
        raise ValueError("--cand-direct is incompatible with per_tile actor readout.")
    if eff_readout_mode == READOUT_MODE_PER_TILE and float(args.cand_target_weight) > 0.0:
        raise ValueError("--cand-target-weight > 0 is incompatible with per_tile actor readout.")
    if eff_readout_mode == READOUT_MODE_PER_TILE and want_actor_qpub:
        raise ValueError(
            "--actor-qpub-rank4-weight > 0 is incompatible with per_tile actor readout."
        )
    wv_arg = None if args.wire_version is None else int(args.wire_version)
    s3_arg = None if args.s3_equiv is None else bool(args.s3_equiv)
    dgb_arg = None if args.directed_graph_bias is None else bool(args.directed_graph_bias)
    bm_arg = bool(args.enable_boardmix)
    cd_arg = (
        False
        if eff_readout_mode == READOUT_MODE_PER_TILE
        else (None if args.cand_direct is None else bool(args.cand_direct))
    )

    explicit: frozenset[str] = frozenset(getattr(args, "_explicit_arch_flags", ()))
    ckpt_str = str(init_actor_path or "").strip()
    if ckpt_str and Path(ckpt_str).is_file():
        actor_meta: dict[str, str] = {}
        key_set: set[str] = set()
        shapes: dict[str, tuple[int, ...]] = {}
        try:
            with st_safe_open(ckpt_str, framework="numpy") as fh:
                key_set = set(fh.keys())
                shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in key_set}
                raw_meta = fh.metadata()
                if raw_meta:
                    actor_meta = dict(raw_meta)
        except (OSError, ValueError, RuntimeError):
            actor_meta = {}
            key_set = set()
            shapes = {}

        preset_defaults = V72ModelConfig.from_preset(args.preset)
        has_real_weights = "stem.w" in key_set
        synced: list[str] = []

        if wv_arg is None and "wire_version" not in explicit:
            raw_wv = str(actor_meta.get("wire_version", "") or "").strip()
            meta_wv: int | None = None
            has_v73_scorer_keys = (
                ("scorer.w_cand_feat" in key_set)
                or ("scorer.w_hero_seat" in key_set)
                or ("scorer.chi_geom_emb" in key_set)
            )
            if has_real_weights and has_v73_scorer_keys:
                meta_wv = WIRE_VERSION_V73
            elif has_real_weights and ("stem.w_ext" in key_set):
                meta_wv = WIRE_VERSION_V73 if raw_wv == str(WIRE_VERSION_V73) else WIRE_VERSION_V8
            elif raw_wv.isdigit() and int(raw_wv) in (
                WIRE_VERSION_V72,
                WIRE_VERSION_V73,
                WIRE_VERSION_V8,
            ):
                meta_wv = int(raw_wv)
            if meta_wv is not None:
                wv_arg = meta_wv
                if meta_wv != int(preset_defaults.wire_version):
                    synced.append(f"wire_version={meta_wv}")

        if s3_arg is None and "s3_equiv" not in explicit:
            s3_key = (
                "enable_s3_equiv"
                if "enable_s3_equiv" in actor_meta
                else ("s3_equiv" if "s3_equiv" in actor_meta else "")
            )
            if s3_key:
                meta_s3 = _parse_meta_bool(actor_meta[s3_key])
                s3_arg = meta_s3
                if meta_s3 != bool(preset_defaults.enable_s3_equiv):
                    synced.append(f"enable_s3_equiv={meta_s3}")

        if dgb_arg is None and "directed_graph_bias" not in explicit:
            meta_dgb: bool | None = None
            if "directed_graph_bias" in actor_meta:
                meta_dgb = _parse_meta_bool(actor_meta["directed_graph_bias"])
            elif has_real_weights:
                bg_sh = shapes.get("layers.0.b_graph")
                if bg_sh is not None and len(bg_sh) >= 2:
                    meta_dgb = int(bg_sh[-1]) == GRAPH_EDGE_TYPES_DIRECTED
            if meta_dgb is not None:
                dgb_arg = meta_dgb
                if meta_dgb != bool(preset_defaults.directed_graph_bias):
                    synced.append(f"directed_graph_bias={meta_dgb}")

        if (not bm_arg) and "enable_boardmix" not in explicit:
            meta_bm: bool | None = None
            if "enable_boardmix" in actor_meta:
                meta_bm = _parse_meta_bool(actor_meta["enable_boardmix"])
            elif has_real_weights:
                meta_bm = "stem.bm_in" in key_set
            if meta_bm is True:
                bm_arg = True
                if not bool(preset_defaults.enable_boardmix):
                    synced.append("enable_boardmix=True")

        eff_wv_sync = wv_arg if wv_arg is not None else int(preset_defaults.wire_version)
        if (
            eff_readout_mode != READOUT_MODE_PER_TILE
            and eff_wv_sync == WIRE_VERSION_V73
            and cd_arg is None
            and "cand_direct" not in explicit
        ):
            cd_key = (
                "enable_cand_direct"
                if "enable_cand_direct" in actor_meta
                else ("cand_direct" if "cand_direct" in actor_meta else "")
            )
            meta_cd: bool | None = None
            if cd_key:
                meta_cd = _parse_meta_bool(actor_meta[cd_key])
            elif has_real_weights:
                meta_cd = "scorer.w_cand_direct" in key_set
            if meta_cd is not None:
                cd_arg = meta_cd
                if meta_cd != bool(preset_defaults.enable_cand_direct):
                    synced.append(f"enable_cand_direct={meta_cd}")

        if synced:
            print(
                f"[INIT-ACTOR] Auto-synced {', '.join(synced)} from checkpoint "
                f"metadata ({ckpt_str})",
                flush=True,
            )

    actor_base = V72ModelConfig.from_preset(
        args.preset,
        is_priv_qcritic=False,
        wire_version=wv_arg,
        enable_s3_equiv=s3_arg,
        directed_graph_bias=dgb_arg,
        enable_boardmix=bm_arg,
        enable_cand_direct=cd_arg,
        enable_actor_q_pub_rank4=want_actor_qpub,
        retro_event_pool=eff_retro_event_pool,
        retro_event_residual=eff_retro_event_residual,
        readout_mode=eff_readout_mode,
        readout_tile_slots=eff_readout_tile_slots,
    )
    eff_cd = bool(
        actor_base.enable_cand_direct
        and actor_base.has_cand_feat
        and (eff_readout_mode != READOUT_MODE_PER_TILE)
    )
    actor_cfg = (
        dataclasses.replace(actor_base, enable_cand_direct=eff_cd)
        if actor_base.enable_cand_direct != eff_cd
        else actor_base
    )
    privq_cfg = V72ModelConfig.from_preset(
        privq_preset,
        is_priv_qcritic=True,
        enable_qboost_4seat=bool(args.qboost_4seat),
        wire_version=actor_cfg.wire_version,
        enable_s3_equiv=actor_cfg.enable_s3_equiv,
        directed_graph_bias=actor_cfg.directed_graph_bias,
        enable_boardmix=actor_cfg.enable_boardmix,
        enable_cand_direct=False,
        enable_draw_cv37_head=want_draw_cv37,
        critic_perm24=eff_critic_perm24,
        critic_assign4x4=eff_critic_assign4x4,
        retro_event_pool=eff_retro_event_pool,
        retro_event_residual=eff_retro_event_residual,
    )
    if args.no_event_gru:
        actor_cfg = dataclasses.replace(actor_cfg, enable_event_gru=False)
        privq_cfg = dataclasses.replace(privq_cfg, enable_event_gru=False)
    return actor_cfg, privq_cfg


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    eval_dir = out_dir / "evals"
    bundle_dir = out_dir / "resume_bundle"
    league_dir = out_dir / "league"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    league_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    alerts_path = out_dir / "tpu_alerts.jsonl"

    import _mahcu_tpu_ext as mext  # built by hydra3_tpu/cpp

    backend: KernelBackend = args.backend  # type: ignore[assignment]
    kcfg = detect_tpu_kernel_config(backend)
    if kcfg.platform != "tpu":
        backend = "xla"
    git_sha = _resolve_git_sha()

    ent_cat_w = _parse_float4(args.ent_cat_weights, allow_empty=False)
    kl_unif_fwd_cat_w = _parse_float4(args.kl_unif_fwd_cat_weights, allow_empty=False)
    assert ent_cat_w is not None
    league_mix = _parse_float4(args.league_table_mix, allow_empty=True)
    use_muon = args.opt_mode != "adamw"
    dev = jax.devices()[0]
    start_gen = int(args.start_gen)
    best_s1_pl120 = -1.0e9
    resumed_rng_key: jax.Array | None = None
    resumed_trainer_state: dict[str, Any] | None = None
    resumed_tv_npz: Path | None = None
    resumed_eval_ref_path: Path | None = None
    resumed_eval_ref_label: str = ""
    resumed_league_paths: list[str] = []
    resumed_league_slot_pl_sum: list[float] = []
    resumed_league_slot_eff_n: list[float] = []
    resumed_league_slot_games: list[float] = []
    resumed_league_slot_target_g: list[float] = []
    resumed_league_slot_style4: list[list[float]] = []

    init_actor_path = args.init_actor
    init_privq_path = args.init_privq
    init_actor_ema_path = args.init_actor_ema
    init_privq_ema_path = args.init_privq_ema
    init_eval_ema_path = args.init_eval_ema
    init_kl_ref_path = str(args.kl_ref_ckpt).strip()
    init_privq_init_path = ""
    init_actor_init_path = ""
    init_actor_gpa_z_path = ""
    edm2_sigmas = parse_edm2_sigmas(args.edm2_sigmas, expected_count=2)
    edm2_sigma_by_key: dict[str, float] = {edm2_key_for_sigma(s): s for s in edm2_sigmas}
    init_edm2_paths: dict[str, str] = {}
    init_actor_opt_path = args.init_actor_opt
    init_privq_opt_path = args.init_privq_opt

    from_scratch = bool(args.from_scratch or (not args.init_actor and not args.resume_dir))
    resumed_from_root: Path | None = None
    resumed_bundle_dir: Path | None = None
    resumed_verified_paths: dict[str, Path] = {}
    stage_start_gen: int = 0
    stage_target_gens: int = 0
    resumed_total_decs: int = 0
    same_out_dir_resume: bool = False
    do_new_stage_reset: bool = bool(args.new_stage)
    if args.resume_dir:
        bundle_info = load_and_verify_resume_bundle(args.resume_dir)
        r_root = Path(bundle_info["root"])
        resumed_from_root = r_root
        resumed_bundle_dir = Path(bundle_info["bundle_dir"])
        start_gen = max(start_gen, int(bundle_info["gen"]) + 1)
        from_scratch = bool(from_scratch or bundle_info["from_scratch"])
        ts_d = bundle_info["trainer_state"]
        meta_d = bundle_info["meta"]
        verified_paths: dict[str, Path] = bundle_info["verified_paths"]
        resumed_verified_paths = verified_paths
        # P2-08 Stage-Relative WSD & ProRL New-Stage Reset:
        # Only reset when --new-stage is passed AND NOT resuming an already-started run in the same out_dir!
        same_out_dir_resume = bool(r_root.resolve() == out_dir.resolve())
        do_new_stage_reset = bool(args.new_stage and (not same_out_dir_resume))
        _reconcile_resume_arch_flags(
            args,
            ts_d,
            meta_d,
            resume_dir=args.resume_dir,
            allow_critic_assign4x4_transition=do_new_stage_reset,
            privq_ckpt_path=verified_paths.get("privq.latest.safetensors"),
        )
        if ts_d:
            best_s1_pl120 = float(ts_d.get("best_s1_pl120", best_s1_pl120))
            resumed_eval_ref_label = str(ts_d.get("eval_ref_label", "") or "").strip()
            resumed_trainer_state = ts_d.get("trainer_state")
            resumed_total_decs = int(ts_d.get("total_decisions", 0) or 0)
            stage_start_gen = int(ts_d.get("stage_start_gen", 0) or 0)
            stage_target_gens = int(ts_d.get("stage_target_gens", 0) or 0)
            resumed_league_paths = list(ts_d.get("league_ckpt_paths", []))
            resumed_league_slot_pl_sum = [float(x) for x in ts_d.get("league_slot_pl_sum", [])]
            resumed_league_slot_eff_n = [float(x) for x in ts_d.get("league_slot_eff_n", [])]
            resumed_league_slot_games = [float(x) for x in ts_d.get("league_slot_games", [])]
            resumed_league_slot_target_g = [float(x) for x in ts_d.get("league_slot_target_g", [])]
            raw_s4_list = ts_d.get("league_slot_style4", [])
            resumed_s4_ver = str(ts_d.get("league_slot_style4_version", "") or "").strip()
            if isinstance(raw_s4_list, list):
                resumed_league_slot_style4 = [
                    _sanitize_style4([float(v) for v in row], style4_version=resumed_s4_ver)
                    for row in raw_s4_list
                    if isinstance(row, (list, tuple)) and len(row) == 4
                ]
            if "jax_rng_key_u32" in ts_d and len(ts_d["jax_rng_key_u32"]) == 2:
                raw_k = jnp.asarray(ts_d["jax_rng_key_u32"], dtype=jnp.uint32)
                if hasattr(jax.random, "wrap_key_data"):
                    raw_k = jax.random.wrap_key_data(raw_k)
                resumed_rng_key = jax.device_put(raw_k, dev)
        if "actor.latest.safetensors" in verified_paths:
            init_actor_path = str(verified_paths["actor.latest.safetensors"])
        if "privq.latest.safetensors" in verified_paths:
            init_privq_path = str(verified_paths["privq.latest.safetensors"])
        if "actor.ema.safetensors" in verified_paths:
            init_actor_ema_path = str(verified_paths["actor.ema.safetensors"])
        if "privq.ema.safetensors" in verified_paths:
            init_privq_ema_path = str(verified_paths["privq.ema.safetensors"])
        if "actor.eval_ema.safetensors" in verified_paths:
            init_eval_ema_path = str(verified_paths["actor.eval_ema.safetensors"])
        for _kl_ref_fn in _KL_REF_BUNDLE_CANDIDATES:
            if _kl_ref_fn in verified_paths:
                if not init_kl_ref_path:
                    init_kl_ref_path = str(verified_paths[_kl_ref_fn])
                break
        if "privq_init.safetensors" in verified_paths:
            init_privq_init_path = str(verified_paths["privq_init.safetensors"])
        if "actor_init.safetensors" in verified_paths:
            init_actor_init_path = str(verified_paths["actor_init.safetensors"])
        if "actor.gpa_z.safetensors" in verified_paths:
            init_actor_gpa_z_path = str(verified_paths["actor.gpa_z.safetensors"])
        for edm2_k in edm2_sigma_by_key:
            edm2_fn = f"actor.{edm2_k}.safetensors"
            if edm2_fn in verified_paths:
                init_edm2_paths[edm2_k] = str(verified_paths[edm2_fn])
        if "actor_opt.safetensors" in verified_paths:
            init_actor_opt_path = str(verified_paths["actor_opt.safetensors"])
        if "privq_opt.safetensors" in verified_paths:
            init_privq_opt_path = str(verified_paths["privq_opt.safetensors"])
        if "tv_ring_state.npz" in verified_paths:
            resumed_tv_npz = verified_paths["tv_ring_state.npz"]
        if "eval_ref.safetensors" in verified_paths:
            resumed_eval_ref_path = verified_paths["eval_ref.safetensors"]
        print(
            f"[RESUME] Verified bundle ({len(verified_paths)} sha256) from {r_root} -> "
            f"start_gen={start_gen} opt_resume={bool(init_actor_opt_path and init_privq_opt_path)} "
            f"tv_resume={resumed_tv_npz is not None} eval_ref={resumed_eval_ref_path is not None} "
            f"stage=({stage_start_gen},{stage_target_gens}) best_s1={best_s1_pl120:+.2f}",
            flush=True,
        )

    if from_scratch and (not getattr(args, "_explicit_league_min_gen", False)):
        args.league_min_gen = 1280

    if do_new_stage_reset:
        cur_stage_base = max(0, int(start_gen) - 1)
        stage_start_gen = cur_stage_base
        stage_target_gens = (
            int(args.stage_target_gens)
            if int(args.stage_target_gens) > 0
            else max(1, int(args.gens) - int(stage_start_gen))
        )
        if args.init_actor:
            init_actor_path = args.init_actor
        if args.init_privq:
            init_privq_path = args.init_privq
        init_actor_opt_path = ""
        init_privq_opt_path = ""
        init_actor_ema_path = ""
        init_privq_ema_path = ""
        init_eval_ema_path = str(args.init_eval_ema or "").strip()
        prev_kl_ref = init_kl_ref_path
        init_kl_ref_path, kl_ref_reason = _resolve_new_stage_kl_ref_path(
            init_kl_ref_path=init_kl_ref_path,
            explicit_kl_ref_ckpt=str(args.kl_ref_ckpt),
            kl_ref_frozen_bc=bool(args.kl_ref_frozen_bc),
            init_actor_path=str(args.init_actor),
        )
        if kl_ref_reason.startswith("rejected_stale_ema_kind:"):
            print(
                f"[STAGE] Ignored non-frozen KL-ref from --resume-dir ({prev_kl_ref}, "
                f"{kl_ref_reason}); falling back to --init-actor={init_kl_ref_path!r}",
                flush=True,
            )
        init_privq_init_path = ""
        init_actor_init_path = ""
        init_actor_gpa_z_path = ""
        init_edm2_paths.clear()
        resumed_trainer_state = None
        print(
            f"[STAGE] --new-stage ProRL reset: stage_start_gen={stage_start_gen} "
            f"stage_target_gens={stage_target_gens} (opt & EMA refs reset cleanly)",
            flush=True,
        )
    elif same_out_dir_resume:
        prev_stage_target_gens = int(stage_target_gens)
        stage_target_gens = max(
            prev_stage_target_gens,
            int(args.stage_target_gens),
            max(1, int(args.gens) - int(stage_start_gen)),
        )
        if stage_target_gens != prev_stage_target_gens:
            print(
                f"[STAGE] Extended same-dir resume stage_target_gens: "
                f"{prev_stage_target_gens} -> {stage_target_gens} "
                f"(stage_start_gen={stage_start_gen}, gens={args.gens})",
                flush=True,
            )
    else:
        stage_target_gens = (
            int(args.stage_target_gens)
            if int(args.stage_target_gens) > 0
            else max(1, int(args.gens) - int(stage_start_gen))
        )

    if bool(args.kl_ref_frozen_bc):
        if not init_kl_ref_path:
            init_kl_ref_path = str(args.init_actor).strip()
        if not init_kl_ref_path or not Path(init_kl_ref_path).is_file():
            raise ValueError(
                "--kl-ref-frozen-bc requires a valid --kl-ref-ckpt, --init-actor, or "
                f"persisted actor.kl_ref.safetensors inside --resume-dir (got {init_kl_ref_path!r})."
            )
    eff_actor_anchor_wd = 0.0 if from_scratch else float(args.actor_anchor_wd)
    if eff_actor_anchor_wd > 0.0:
        raise ValueError(
            f"--actor-anchor-wd={eff_actor_anchor_wd} is unsupported on TPU "
            "(no proximal BC anchor subtraction yet, and ignored under Muon/Pion); "
            "pass --actor-anchor-wd 0.0 and use --adam-wd instead."
        )
    is_hybrid_opd = str(args.opd_mode).strip().lower() == "hybrid_4ply"
    if (args.use_vgrp or args.vgrp_for_forks or is_hybrid_opd) and not args.vgrp_ckpt:
        repo_root = Path(__file__).resolve().parents[2]
        args.vgrp_ckpt = resolve_default_vgrp_ckpt(
            preset=args.preset,
            opd_mode=args.opd_mode,
            repo_root=repo_root,
        )
    if args.aivat_use_vgrp and (not args.aivat_vgrp_ckpt) and (not args.vgrp_ckpt):
        repo_root = Path(__file__).resolve().parents[2]
        args.aivat_vgrp_ckpt = resolve_default_vgrp_ckpt(
            preset=args.preset,
            opd_mode="hybrid_4ply",
            repo_root=repo_root,
        )
    use_actor_gpa = bool(float(args.actor_gpa_mu_x) > 0.0 and float(args.actor_gpa_mu_y) > 0.0)
    if init_privq_path:
        _guard_init_privq_factorization_a(args, init_privq_path=init_privq_path)
    _validate_wave4_startup_args(args)
    if is_hybrid_opd and args.vgrp_ckpt and Path(args.vgrp_ckpt).name == "grp_v71.bin":
        raise ValueError(
            "--opd-mode hybrid_4ply requires an H3GRP2 binary and never loads legacy "
            f"H3GRP1 {args.vgrp_ckpt!r}"
        )
    privq_preset = args.privq_preset or args.preset
    want_actor_qpub = float(args.actor_qpub_rank4_weight) > 0.0
    want_draw_cv37 = float(args.draw_cv37_weight) > 0.0
    actor_cfg, privq_cfg = resolve_rl_model_configs(
        args, init_actor_path=init_actor_path, init_privq_path=init_privq_path
    )
    wire_version = int(actor_cfg.wire_version)
    if args.packed_tok_pub and wire_version not in (WIRE_VERSION_V72, WIRE_VERSION_V8):
        raise ValueError(
            f"--packed-tok-pub requires --wire-version in (6, 8), got {wire_version!r}"
        )
    if args.packed_tok_pub and (
        float(args.frozen_league_frac) > 0.0
        or (league_mix is not None and sum(max(float(x), 0.0) for x in league_mix[1:4]) > 0.0)
    ):
        raise ValueError(
            "--packed-tok-pub does not support frozen league "
            "(--frozen-league-frac > 0 or non-self-play --league-table-mix)"
        )
    if args.enable_hyperball and wire_version >= 7:
        raise ValueError(
            "--enable-hyperball is forbidden with --wire-version >= 7 (v7.3 zero-init "
            "new layers have ||W_0|| = 0 and cannot be normalized onto a non-zero hypersphere)."
        )
    if from_scratch and args.enable_hyperball and int(args.hyperball_start_gen) <= 0:
        print(
            "[TPU WARN] --enable-hyperball with --from-scratch and --hyperball-start-gen 0 "
            "locks Gen-0 scratch radii (prefer --hyperball-start-gen 256 or disable on scratch).",
            flush=True,
        )
    if (
        float(args.cispo_weight) > 0.0
        and int(args.ppo_epochs) == 1
        and int(args.num_minibatches) == 1
    ):
        print(
            "[TPU WARN] --cispo-weight > 0 with --ppo-epochs 1 and --num-minibatches 1 is "
            "strictly on-policy (ratio == 1.0) and degenerate with standard PPO.",
            flush=True,
        )
    if int(args.nap_every) > 0 and (
        (str(args.nap_target) in ("actor", "both") and float(args.actor_l2_init_wd) > 0.0)
        or (str(args.nap_target) in ("critic", "both") and float(args.critic_l2_init_wd) > 0.0)
    ):
        print(
            "[TPU WARN] --nap-every > 0 combined with positive L2-Init WD on the same target "
            "applies conflicting norm constraints.",
            flush=True,
        )
    if (
        from_scratch
        and float(args.critic_rollout_weight) <= 0.0
        and int(args.critic_warmup_gens) == 0
    ):
        print(
            "[TPU WARN] --from-scratch with --critic-rollout-weight <= 0 and --critic-warmup-gens 0 "
            "risks early Pure-TV critic deadlock while tv_ring fills (prefer --critic-warmup-gens >= 24 "
            "or --critic-rollout-weight > 0).",
            flush=True,
        )
    _rl_field_names = {f.name for f in dataclasses.fields(V72RlConfig)}
    _rl_loop_kw: dict[str, Any] = {}
    if "core_muon_lr_mult" in _rl_field_names:
        _rl_loop_kw["core_muon_lr_mult"] = float(args.core_muon_lr_mult)
    if "loop_kd_weight" in _rl_field_names:
        _rl_loop_kw["loop_kd_weight"] = float(args.loop_kd_weight)
    for _ks_field, _ks_val in (
        ("kickstart_teacher_ckpt", str(args.kickstart_teacher_ckpt).strip()),
        ("kickstart_beta_start", float(args.kickstart_beta_start)),
        ("kickstart_temp", float(args.kickstart_temp)),
        ("kickstart_decay_gens", int(args.kickstart_decay_gens)),
        ("kickstart_schedule", str(args.kickstart_schedule)),
        ("kickstart_suppress_kl_ema", bool(args.kickstart_suppress_kl_ema)),
    ):
        if _ks_field in _rl_field_names:
            _rl_loop_kw[_ks_field] = _ks_val
    rl_cfg = V72RlConfig(
        gens=args.gens,
        **_rl_loop_kw,
        batch_per_cohort=args.batch_per_cohort,
        num_cohorts=args.num_cohorts,
        horizon=args.horizon,
        tc_mult=16,
        utility_mode=args.utility_mode,
        lambda_4th=float(args.lambda_4th),
        entropic_risk_beta=float(args.entropic_risk_beta),
        multi_utility_mix=str(args.multi_utility_mix).strip(),
        ctde_priv_u4=bool(args.ctde_priv_u4),
        score_shaping_weight=float(args.score_shaping_weight),
        open_win_bonus=float(args.open_win_bonus),
        dama_win_bonus=float(args.dama_win_bonus),
        riichi_penalty=float(args.riichi_penalty),
        ppo_epochs=args.ppo_epochs,
        critic_epochs=args.critic_epochs,
        num_minibatches=args.num_minibatches,
        actor_accum_gens=args.actor_accum_gens,
        critic_warmup_gens=args.critic_warmup_gens,
        lr_warmup_gens=args.lr_warmup_gens,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        critic_lr_exp=args.critic_lr_exp,
        lr_min_ratio=args.lr_min_ratio,
        muon_lr_ratio=args.muon_lr_ratio,
        muon_wd=float(args.muon_wd),
        privq_ema_beta=args.privq_ema_beta,
        clip_lo=args.clip_lo,
        clip_hi=args.clip_hi,
        cispo_weight=float(args.cispo_weight),
        cispo_eps_lo=float(args.cispo_eps_lo),
        cispo_eps_hi=float(args.cispo_eps_hi),
        decay_clip=args.decay_clip,
        clip_power=float(args.clip_power),
        clip_min=float(args.clip_min),
        kl_ema_beta=args.kl_ema_beta,
        kl_ema_end=float(args.kl_ema_end),
        kl_ema_power=float(args.kl_ema_power),
        kl_ema_g0=float(args.kl_ema_g0),
        kl_ema_forward=args.kl_ema_forward,
        kl_ref_frozen_bc=bool(args.kl_ref_frozen_bc),
        kl_old_beta=args.kl_old_beta,
        kl_cov_frac=float(args.kl_cov_frac),
        kl_cov_coef=float(args.kl_cov_coef),
        kl_cov_mode=str(args.kl_cov_mode),
        kl_unif_beta=args.kl_unif_beta,
        kl_unif_end=args.kl_unif_end,
        ent_scale_start=args.ent_scale_start,
        ent_scale_end=args.ent_scale_end,
        ent_cat_weights=ent_cat_w,
        kl_unif_fwd_cat_weights=kl_unif_fwd_cat_w,
        kl_unif_fwd_scale_end=float(args.kl_unif_fwd_scale_end),
        kl_riichi_dama_beta=float(args.kl_riichi_dama_beta),
        p_dama_target=float(args.p_dama_target),
        kl_riichi_dama_one_sided=bool(args.kl_riichi_dama_one_sided),
        dr_p_gate_p0=float(args.dr_p_gate_p0),
        q_beh_commit_floor=float(args.q_beh_commit_floor),
        single_interv_eps=float(args.single_interv_eps),
        single_interv_require_dama_yaku=bool(args.single_interv_require_dama_yaku),
        single_interv_push_late_only=bool(args.single_interv_push_late_only),
        rb_gate_kappa=float(args.rb_gate_kappa),
        rb_gate_c_scale=float(args.rb_gate_c_scale),
        rb_gate_delta_z_max=float(args.rb_gate_delta_z_max),
        privq_tql_attn_ent_beta=float(args.privq_tql_attn_ent_beta),
        privq_tql_attn_ent_target=float(args.privq_tql_attn_ent_target),
        privq_tql_batch_size=int(args.privq_tql_batch_size),
        reading_target_weight=float(args.reading_target_weight),
        reading_target_end=float(args.reading_target_end),
        hlgauss_weight=float(args.hlgauss_weight),
        actor_rank4_weight=float(args.actor_rank4_weight),
        actor_hlgauss_weight=float(args.actor_hlgauss_weight),
        cand_target_weight=float(args.cand_target_weight),
        pion_s1_guard_beta=float(args.pion_s1_guard_beta),
        b1_weight=float(args.b1_weight),
        b2_weight=float(args.b2_weight),
        b2_pos_weight=float(args.b2_pos_weight),
        ema_beta=args.ema_beta,
        eval_ema_beta=args.eval_ema_beta,
        ref_reset_every=int(args.ref_reset_every),
        ref_reset_early_every=int(args.ref_reset_early_every),
        ref_reset_early_until_gen=int(args.ref_reset_early_until_gen),
        enable_edm2_ema=bool(args.enable_edm2_ema),
        edm2_sigmas=edm2_sigmas,
        edm2_snap_every=int(args.edm2_snap_every),
        edm2_max_snaps=int(args.edm2_max_snaps),
        actor_qpub_rank4_weight=float(args.actor_qpub_rank4_weight),
        actor_qpub_p0=float(args.actor_qpub_p0),
        actor_qpub_mode=str(args.actor_qpub_mode),
        actor_vh_priv_blend=float(args.actor_vh_priv_blend),
        imag_deal_anti=bool(args.imag_deal_anti),
        aivat_v28=bool(args.aivat_v28),
        aivat_use_vgrp=bool(args.aivat_use_vgrp),
        aivat_vgrp_ckpt=str(args.aivat_vgrp_ckpt),
        aivat_oos_shrink=bool(args.aivat_oos_shrink),
        vr3_opp_cv_4cat=bool(args.vr3_opp_cv_4cat),
        vr3_otb_baseline=bool(args.vr3_otb_baseline),
        draw_cv37_weight=float(args.draw_cv37_weight),
        draw_cv37_lr_mult=float(args.draw_cv37_lr_mult),
        s34_reset_prob=float(args.s34_reset_prob),
        s34_archive_cap=int(args.s34_archive_cap),
        actor_gpa_mu_x=float(args.actor_gpa_mu_x),
        actor_gpa_mu_y=float(args.actor_gpa_mu_y),
        use_hbspo=bool(args.use_hbspo),
        hbspo_eps_mult=float(args.hbspo_eps_mult),
        hbspo_r_max=float(args.hbspo_r_max),
        ema_beta_start=float(args.ema_beta_start),
        ema_beta_ramp_gens=int(args.ema_beta_ramp_gens),
        adv_clip=float(args.adv_clip),
        adv_fixed_scale=args.adv_fixed_scale,
        alpha_q_start=args.alpha_q_start,
        alpha_q_end=args.alpha_q_end,
        alpha_q_warmup_gens=args.alpha_q_warmup_gens,
        gae_lambda=args.gae_lambda,
        gae_lambda_critic=float(args.gae_lambda_critic),
        gae_lam_inter_start=float(args.gae_lam_inter_start),
        gae_lam_inter_end=float(args.gae_lam_inter_end),
        gae_lam_inter_anneal_gens=int(args.gae_lam_inter_anneal_gens),
        use_muon=use_muon,
        opt_mode=args.opt_mode,
        pion_start_gen=int(args.pion_start_gen),
        cautious_adam_mask=bool(args.cautious_adamw),
        cautious_wd=bool(args.cautious_wd),
        skip_actor_value_head=bool(args.skip_actor_value_head),
        adam_beta2=float(args.adam_beta2),
        event_gru_dw_lr_mult=float(args.event_gru_dw_lr_mult),
        muon_bf16_ns=args.bf16_ns,
        enable_hyperball=args.enable_hyperball,
        hyperball_start_gen=int(args.hyperball_start_gen),
        hyperball_muon_lr_ratio=float(args.hyperball_muon_lr_ratio),
        hyperball_lr_scale=args.hyperball_lr_scale,
        actor_anchor_wd=eff_actor_anchor_wd,
        region_b_wd=args.adam_wd,
        critic_wd=args.critic_wd,
        critic_l2_init_wd=float(args.critic_l2_init_wd),
        actor_l2_init_wd=float(args.actor_l2_init_wd),
        q_huber_delta=float(args.q_huber_delta),
        q_rk4_weight=float(args.q_rk4_weight),
        q_mse_weight=float(args.q_mse_weight),
        critic_muon_wd=float(args.critic_muon_wd),
        nap_w_out_cap=float(args.nap_w_out_cap),
        nap_gamma_decay=float(args.nap_gamma_decay),
        nap_gamma_drift_thr=float(args.nap_gamma_drift_thr),
        nap_every=int(args.nap_every),
        nap_target=str(args.nap_target),
        nap_shrink_beta=float(args.nap_shrink_beta),
        nap_start_gen=int(args.nap_start_gen),
        singular_clip_every=int(args.singular_clip_every),
        singular_clip_cmax=float(args.singular_clip_cmax),
        critic_replay_gens=args.critic_replay_gens,
        critic_replay_passes=args.critic_replay_passes,
        s3_privq_replay=bool(args.s3_privq_replay),
        frozen_league_frac=args.frozen_league_frac,
        league_table_mix=league_mix,
        league_rotate_gens=int(args.league_rotate_gens),
        league_pfsp_mode=args.league_pfsp_mode,
        league_mixed_table_frac=float(args.league_mixed_table_frac),
        league_pfsp_prior_n=float(args.league_pfsp_prior_n),
        league_pfsp_eff_n_cap=float(args.league_pfsp_eff_n_cap),
        league_pfsp_t_pl=float(args.league_pfsp_t_pl),
        league_pfsp_power=float(args.league_pfsp_power),
        league_pfsp_c_ucb=float(args.league_pfsp_c_ucb),
        league_pfsp_lam_shor_start=float(args.league_pfsp_lam_shor_start),
        league_pfsp_lam_shor_end=float(args.league_pfsp_lam_shor_end),
        league_min_anchor_weight=float(args.league_min_anchor_weight),
        league_min_dynamic_weight=float(args.league_min_dynamic_weight),
        league_deficit_draw_prob=float(args.league_deficit_draw_prob),
        crn_group=args.crn_group,
        crn_loo_shrink=not args.no_crn_loo_shrink,
        use_vgrp=args.use_vgrp,
        vgrp_for_forks=args.vgrp_for_forks,
        vgrp_min_round=int(args.vgrp_min_round),
        vgrp_ckpt=args.vgrp_ckpt,
        vgrp_blend=args.vgrp_blend,
        fork_max_count=args.fork_max_count,
        fork_horizon=args.fork_horizon,
        fork_waves=int(args.fork_waves),
        fork_start_gen=int(args.fork_start_gen),
        fork_ramp_gens=int(args.fork_ramp_gens),
        fork_min_critic_ev=float(args.fork_min_critic_ev),
        fork_ban_rii_dama=bool(args.fork_ban_rii_dama),
        use_q_boost=bool(args.use_q_boost),
        critic_rollout_weight=float(args.critic_rollout_weight),
        tv_every_mb=bool(args.tv_every_mb),
        tv_uniform_train=bool(args.tv_uniform_train),
        cand_target_stop_grad=bool(args.cand_target_stop_grad),
        fork_pair_weight=args.fork_pair_weight,
        tv_critic_slots=args.tv_critic_slots,
        tv_critic_cap=args.tv_critic_cap,
        tv_batch_size=args.tv_batch_size,
        tv_min_fill=args.tv_min_fill,
        tv_critic_weight=args.tv_critic_weight,
        tv_critic_passes=args.tv_critic_passes,
        tv_p_calib=args.tv_p_calib,
        tv_c_train=args.tv_c_train,
        privq_factorization_a=args.privq_factorization_a,
        live_vpi=args.live_vpi,
        kuba_baseline=args.kuba_baseline,
        adaptive_dr_cstar=args.adaptive_dr_cstar,
        fix_qmse_jacobian=args.fix_qmse_jacobian,
        unify_trunc_head=args.unify_trunc_head,
        fork_delta_p=args.fork_delta_p,
        fork_prism_regime_splits=bool(args.fork_prism_regime_splits),
        fork_delta_p_weight=args.fork_delta_p_weight,
        fork_delta_u_weight=args.fork_delta_u_weight,
        fork_triangle_k3=args.fork_triangle_k3,
        fork_stop_at_kyoku=args.fork_stop_at_kyoku,
        fork_asi_ppi=args.fork_asi_ppi,
        fork_asi_cand_cap=args.fork_asi_cand_cap,
        fork_asi_unif_frac=args.fork_asi_unif_frac,
        schedule_mode=args.schedule_mode,
        stage_start_gen=int(stage_start_gen),
        stage_target_gens=int(stage_target_gens),
        wsd_stable_frac=float(args.wsd_stable_frac),
        lr_power=args.lr_power,
        kl_unif_power=args.kl_unif_power,
        adv_spread_filter_q=args.adv_spread_filter_q,
        adv_spread_filter_floor=args.adv_spread_filter_floor,
        adv_spread_min=args.adv_spread_min,
        aivat_in_rl=args.aivat_in_rl,
        imag_deal_m=args.imag_deal_m,
        aivat_ridge=args.aivat_ridge,
        aivat_ema_beta=args.aivat_ema_beta,
        fork_per_seat_draw_queues=args.fork_per_seat_draw_queues,
        opd_mode=str(args.opd_mode),
        allow_biased_1ply_opd=bool(args.allow_biased_1ply_opd),
        opd_ts_override_fkl=bool(args.opd_ts_override_fkl),
        opd_lambda=float(args.opd_lambda),
        opd_loss_scale=float(args.opd_loss_scale),
        opd_tau=float(args.opd_tau),
        opd_beta_eq=float(args.opd_beta_eq),
        opd_c_q=float(args.opd_c_q),
        opd_hard_margin_thr=float(args.opd_hard_margin_thr),
        opd_k_worlds=int(args.opd_k_worlds),
        opd_shortlist_m=int(args.opd_shortlist_m),
        opd_rollout_depth=int(args.opd_rollout_depth),
        opd_purif_z0=float(args.opd_purif_z0),
        opd_max_roots=int(args.opd_max_roots),
        opd_defensive_anchor_frac=float(args.opd_defensive_anchor_frac),
        bnet_ckpt=str(args.bnet_ckpt),
        opd_buffer_dir=str(args.opd_buffer_dir),
        opd_buffer_batch_size=int(args.opd_buffer_batch_size),
        opd_buffer_override_frac=float(args.opd_buffer_override_frac),
        opd_buffer_max_passes=float(args.opd_buffer_max_passes),
        opd_buffer_anchor_weight=float(args.opd_buffer_anchor_weight),
        opd_buffer_grad_ratio_target=float(args.opd_buffer_grad_ratio_target),
        opd_buffer_lr_scale=float(args.opd_buffer_lr_scale),
        wire_version=wire_version,
        packed_tok_pub=bool(args.packed_tok_pub),
        v73_new_layer_lr_mult=float(args.v73_new_layer_lr_mult),
        v73_new_layer_warmup_gens=int(args.v73_new_layer_warmup_gens),
    )
    _actor_b2_meta = _resolve_actor_b2_meta(rl_cfg, init_actor_path=init_actor_path)
    resolved_opt = resolve_opt_mode(rl_cfg)
    resolved_u4 = payoff_vector(
        rl_cfg.utility_mode,
        rl_cfg.lambda_4th,
        entropic_risk_beta=rl_cfg.entropic_risk_beta,
    )
    u4_str = "[" + ", ".join(f"{float(x):+.4f}" for x in resolved_u4) + "]"
    extra_flags: list[str] = []
    if rl_cfg.open_win_bonus != 0.0:
        extra_flags.append(f"open_win_bonus={rl_cfg.open_win_bonus}")
    if rl_cfg.dama_win_bonus != 0.0:
        extra_flags.append(f"dama_win_bonus={rl_cfg.dama_win_bonus}")
    if rl_cfg.riichi_penalty != 0.0:
        extra_flags.append(f"riichi_penalty={rl_cfg.riichi_penalty}")
    if rl_cfg.fork_prism_regime_splits:
        extra_flags.append("fork_prism_splits=True")
    if rl_cfg.nap_w_out_cap > 0.0 or rl_cfg.nap_gamma_decay > 0.0:
        extra_flags.append(
            f"nap=({rl_cfg.nap_w_out_cap},{rl_cfg.nap_gamma_decay},{rl_cfg.nap_gamma_drift_thr})"
        )
    if rl_cfg.nap_every > 0:
        extra_flags.append(
            f"nap_proj=(every={rl_cfg.nap_every},tgt={rl_cfg.nap_target},"
            f"beta={rl_cfg.nap_shrink_beta:g},start={rl_cfg.nap_start_gen})"
        )
    if rl_cfg.singular_clip_every > 0:
        extra_flags.append(
            f"sclip=(every={rl_cfg.singular_clip_every},cmax={rl_cfg.singular_clip_cmax:g},"
            f"tgt={rl_cfg.nap_target},start={rl_cfg.nap_start_gen})"
        )
    if rl_cfg.cispo_weight > 0.0:
        c_lo_tag = f"{rl_cfg.cispo_eps_lo:g}" if rl_cfg.cispo_eps_lo >= 0.0 else "clip_lo"
        c_hi_tag = f"{rl_cfg.cispo_eps_hi:g}" if rl_cfg.cispo_eps_hi >= 0.0 else "clip_hi"
        extra_flags.append(f"cispo={rl_cfg.cispo_weight:g}({c_lo_tag},{c_hi_tag})")
    if abs(rl_cfg.gae_lambda_critic - 1.0) > 1.0e-9:
        extra_flags.append(f"gae_lam_c={rl_cfg.gae_lambda_critic:g}")
    if rl_cfg.critic_l2_init_wd > 0.0 or rl_cfg.actor_l2_init_wd > 0.0:
        extra_flags.append(f"l2_init=({rl_cfg.actor_l2_init_wd:g},{rl_cfg.critic_l2_init_wd:g})")
    if rl_cfg.q_huber_delta > 0.0:
        extra_flags.append(f"q_huber={rl_cfg.q_huber_delta:g}")
    if rl_cfg.multi_utility_mix:
        extra_flags.append(f"multi_u4=({rl_cfg.multi_utility_mix},ctde={int(rl_cfg.ctde_priv_u4)})")
    if abs(rl_cfg.entropic_risk_beta) >= 1.0e-7:
        extra_flags.append(f"er_beta={rl_cfg.entropic_risk_beta:+.4g}")
    if rl_cfg.enable_edm2_ema:
        sig_str = ",".join(f"{s:g}" for s in rl_cfg.edm2_sigmas)
        extra_flags.append(f"edm2_ema=({sig_str})")
    if rl_cfg.dr_p_gate_p0 > 0.0:
        extra_flags.append(f"dr_p0={rl_cfg.dr_p_gate_p0:g}")
    if rl_cfg.q_beh_commit_floor > 0.0:
        extra_flags.append(f"q_beh={rl_cfg.q_beh_commit_floor:g}")
    if rl_cfg.single_interv_eps > 0.0:
        si_tag = f"si_eps={rl_cfg.single_interv_eps:g}"
        if rl_cfg.rb_gate_kappa > 0.0:
            si_tag += f",rb_k={rl_cfg.rb_gate_kappa:g}"
        extra_flags.append(si_tag)
    if rl_cfg.kl_riichi_dama_one_sided:
        extra_flags.append("kl_rd_1s=True")
    if rl_cfg.privq_tql_attn_ent_beta > 0.0:
        extra_flags.append(
            f"tql=({rl_cfg.privq_tql_attn_ent_beta:g},{rl_cfg.privq_tql_attn_ent_target:g})"
        )
    if rl_cfg.reading_target_weight > 0.0 or rl_cfg.reading_target_end > 0.0:
        if rl_cfg.reading_target_end >= 0.0:
            extra_flags.append(
                f"reading_w={rl_cfg.reading_target_weight:g}->{rl_cfg.reading_target_end:g}"
            )
        else:
            extra_flags.append(f"reading_w={rl_cfg.reading_target_weight:g}")
    if rl_cfg.pion_s1_guard_beta > 0.0:
        extra_flags.append(f"s1_guard={rl_cfg.pion_s1_guard_beta:g}")
    if rl_cfg.clip_power > 0.0 or abs(rl_cfg.clip_min - 0.015) > 1.0e-12:
        extra_flags.append(f"clip_pow={rl_cfg.clip_power:g}(min={rl_cfg.clip_min:g})")
    if rl_cfg.kl_ema_power > 0.0:
        if rl_cfg.kl_ema_g0 > 0.0:
            extra_flags.append(f"kl_ema_pow={rl_cfg.kl_ema_power:g}(g0={rl_cfg.kl_ema_g0:g})")
        else:
            extra_flags.append(f"kl_ema_pow={rl_cfg.kl_ema_power:g}")
    if rl_cfg.kl_ref_frozen_bc:
        extra_flags.append("kl_ref_frozen_bc=1")
    if rl_cfg.kl_cov_frac > 0.0 and rl_cfg.kl_cov_coef > 0.0:
        extra_flags.append(
            f"kl_cov=({rl_cfg.kl_cov_mode},f={rl_cfg.kl_cov_frac:g},c={rl_cfg.kl_cov_coef:g})"
        )
    if rl_cfg.ref_reset_early_every > 0 and rl_cfg.ref_reset_early_until_gen > 0:
        extra_flags.append(
            f"ref_reset_early={rl_cfg.ref_reset_early_every}@{rl_cfg.ref_reset_early_until_gen}"
        )
    if float(args.core_muon_lr_mult) > 0.0:
        extra_flags.append(f"core_muon_lr_mult={float(args.core_muon_lr_mult):g}")
    if float(args.loop_kd_weight) > 0.0:
        extra_flags.append(f"loop_kd_w={float(args.loop_kd_weight):g}")
    if float(args.kickstart_beta_start) > 0.0 and int(args.kickstart_decay_gens) > 0:
        extra_flags.append(
            f"kickstart=(b={float(args.kickstart_beta_start):g},"
            f"T={float(args.kickstart_temp):g},"
            f"d={int(args.kickstart_decay_gens)}g,"
            f"{args.kickstart_schedule},"
            f"sup_kl_ema={int(bool(args.kickstart_suppress_kl_ema))})"
        )
    if abs(rl_cfg.kl_unif_fwd_scale_end - 1.0) > 1.0e-12:
        extra_flags.append(f"fwd_kl_scale=1->{rl_cfg.kl_unif_fwd_scale_end:g}")
    if rl_cfg.opd_buffer_dir:
        extra_flags.append(
            f"opd_buf=(B={rl_cfg.opd_buffer_batch_size},ov={rl_cfg.opd_buffer_override_frac:g},"
            f"p={rl_cfg.opd_buffer_max_passes:g})"
        )
    if actor_cfg.has_tok_ext:
        extra_flags.append(f"wire=v{actor_cfg.wire_version}(ev={actor_cfg.max_events})")
        if abs(float(rl_cfg.v73_new_layer_lr_mult) - 1.0) > 1.0e-7:
            extra_flags.append(
                f"v73_lr_mult=({rl_cfg.v73_new_layer_lr_mult:g},{rl_cfg.v73_new_layer_warmup_gens}g)"
            )
    if rl_cfg.packed_tok_pub:
        extra_flags.append("ptok=1")
    if privq_cfg.enable_qboost_4seat:
        extra_flags.append("qboost4=1")
    if privq_cfg.uses_critic_perm24:
        extra_flags.append("critic_perm24=1")
    if privq_cfg.uses_critic_assign4x4:
        extra_flags.append("critic_assign4x4=1")
    if rl_cfg.s3_privq_replay:
        extra_flags.append("s3_privq_replay=1")
    if privq_preset != args.preset:
        extra_flags.append(f"privq_preset={privq_preset}")
    if (not actor_cfg.enable_event_gru) or (not privq_cfg.enable_event_gru):
        if actor_cfg.enable_event_gru == privq_cfg.enable_event_gru:
            extra_flags.append(f"event_gru={int(actor_cfg.enable_event_gru)}")
        else:
            extra_flags.append(
                f"event_gru={int(actor_cfg.enable_event_gru)}/{int(privq_cfg.enable_event_gru)}"
            )
    if actor_cfg.enable_s3_equiv:
        extra_flags.append("s3_equiv=1")
    if actor_cfg.directed_graph_bias:
        extra_flags.append("dir_graph=1")
    if actor_cfg.enable_boardmix:
        extra_flags.append("boardmix=1")
    if actor_cfg.enable_cand_direct:
        extra_flags.append("cand_direct=1")
    if actor_cfg.retro_event_pool:
        extra_flags.append("retro_ev_pool=1")
    if actor_cfg.retro_event_residual:
        extra_flags.append("retro_ev_res=1")
    if actor_cfg.uses_per_tile_readout:
        extra_flags.append(f"readout=per_tile(K={actor_cfg.readout_tile_slots})")
    if abs(rl_cfg.hlgauss_weight - 0.15) > 1.0e-12:
        extra_flags.append(f"hlg_w={rl_cfg.hlgauss_weight:g}")
    if rl_cfg.actor_rank4_weight >= 0.0:
        extra_flags.append(f"actor_rk4_w={rl_cfg.actor_rank4_weight:g}")
    if rl_cfg.actor_hlgauss_weight >= 0.0:
        extra_flags.append(f"actor_hlg_w={rl_cfg.actor_hlgauss_weight:g}")
    if rl_cfg.cand_target_weight > 0.0:
        extra_flags.append(f"cand_tgt_w={rl_cfg.cand_target_weight:g}")
    extra_str = (" " + " ".join(extra_flags)) if extra_flags else ""
    print(
        f"[TPU] Detected {kcfg} -> backend={backend} opt={resolved_opt} "
        f"utility={rl_cfg.utility_mode}(u4={u4_str}) "
        f"cautious={rl_cfg.cautious_adam_mask}/{rl_cfg.cautious_wd} beta2={rl_cfg.adam_beta2} "
        f"bf16_ns={rl_cfg.muon_bf16_ns} hyperball={rl_cfg.enable_hyperball} "
        f"fwd_kl={rl_cfg.kl_ema_forward} crn_group={rl_cfg.crn_group} "
        f"vgrp={rl_cfg.use_vgrp}/fk={rl_cfg.vgrp_for_forks}(r>={rl_cfg.vgrp_min_round}) "
        f"vr2={rl_cfg.aivat_in_rl}(m={rl_cfg.imag_deal_m}) psq={rl_cfg.fork_per_seat_draw_queues} "
        f"mb={rl_cfg.num_minibatches} accum={rl_cfg.actor_accum_gens}{extra_str} git={git_sha}",
        flush=True,
    )
    if abs(float(args.entropic_risk_beta)) >= 1.0e-7:
        resolved_u4_f64 = payoff_vector_f64(
            rl_cfg.utility_mode,
            rl_cfg.lambda_4th,
            entropic_risk_beta=rl_cfg.entropic_risk_beta,
        )
        u12_gap = float(resolved_u4_f64[0] - resolved_u4_f64[1])
        avoid4_ratio = (
            float((resolved_u4_f64[2] - resolved_u4_f64[3]) / u12_gap)
            if abs(u12_gap) > 0.0
            else float("nan")
        )
        print(
            f"[utility] entropic_risk_beta={float(args.entropic_risk_beta):+.4f} "
            f"u4={u4_str} avoid4_ratio={avoid4_ratio:.4f}",
            flush=True,
        )

    want_reading_heads = bool(rl_cfg.reading_target_weight > 0.0 or rl_cfg.reading_target_end > 0.0)
    want_cand_target = bool(rl_cfg.cand_target_weight > 0.0)
    ap = (
        load_safetensors_params(
            init_actor_path,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        if init_actor_path
        else init_model_params(
            actor_cfg,
            seed=args.seed,
            include_reading_heads=want_reading_heads,
            include_cand_target_head=want_cand_target,
            zero_init_v73=not bool(args.v73_scratch_init),
        )
    )
    qp = (
        load_safetensors_params(init_privq_path, privq_cfg, strict=True)
        if init_privq_path
        else init_model_params(
            privq_cfg,
            seed=args.seed + 1,
            zero_init_v73=not bool(args.v73_scratch_init),
        )
    )
    is_privq_resume = bool(args.resume_dir and (not do_new_stage_reset))
    if init_privq_path and privq_cfg.uses_critic_assign4x4:
        qp, _ = maybe_rescale_privq_assign4x4_warmstart(
            qp,
            privq_cfg,
            source_ckpt_path=init_privq_path,
            is_resume=is_privq_resume,
            label="INIT-PRIVQ",
        )
    ap_ema = (
        load_safetensors_params(
            init_actor_ema_path,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        if init_actor_ema_path
        else None
    )
    qp_ema = (
        load_safetensors_params(init_privq_ema_path, privq_cfg, strict=True)
        if init_privq_ema_path
        else None
    )
    if (qp_ema is not None) and init_privq_ema_path and privq_cfg.uses_critic_assign4x4:
        qp_ema, _ = maybe_rescale_privq_assign4x4_warmstart(
            qp_ema,
            privq_cfg,
            source_ckpt_path=init_privq_ema_path,
            is_resume=is_privq_resume,
            label="INIT-PRIVQ-EMA",
        )
    ap_eval_ema = (
        load_safetensors_params(
            init_eval_ema_path,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        if init_eval_ema_path
        else None
    )
    ap_kl_ref = (
        load_safetensors_params(
            init_kl_ref_path,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        if init_kl_ref_path
        else None
    )
    ap_edm2: dict[str, dict[str, jax.Array]] = {
        edm2_k: load_safetensors_params(
            edm2_p,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        for edm2_k, edm2_p in init_edm2_paths.items()
    }
    if want_reading_heads:
        ap = ensure_reading_head_params(ap, actor_cfg)
        if ap_ema is not None:
            ap_ema = ensure_reading_head_params(ap_ema, actor_cfg)
        if ap_eval_ema is not None:
            ap_eval_ema = ensure_reading_head_params(ap_eval_ema, actor_cfg)
        if ap_kl_ref is not None:
            ap_kl_ref = ensure_reading_head_params(ap_kl_ref, actor_cfg)
        ap_edm2 = {k: ensure_reading_head_params(v, actor_cfg) for k, v in ap_edm2.items()}
    if want_cand_target:
        ap = ensure_cand_target_params(ap, actor_cfg)
        if ap_ema is not None:
            ap_ema = ensure_cand_target_params(ap_ema, actor_cfg)
        if ap_eval_ema is not None:
            ap_eval_ema = ensure_cand_target_params(ap_eval_ema, actor_cfg)
        if ap_kl_ref is not None:
            ap_kl_ref = ensure_cand_target_params(ap_kl_ref, actor_cfg)
        ap_edm2 = {k: ensure_cand_target_params(v, actor_cfg) for k, v in ap_edm2.items()}
    if want_actor_qpub:
        ap = ensure_actor_qpub_params(ap, actor_cfg)
        if ap_ema is not None:
            ap_ema = ensure_actor_qpub_params(ap_ema, actor_cfg)
        if ap_eval_ema is not None:
            ap_eval_ema = ensure_actor_qpub_params(ap_eval_ema, actor_cfg)
        if ap_kl_ref is not None:
            ap_kl_ref = ensure_actor_qpub_params(ap_kl_ref, actor_cfg)
        ap_edm2 = {k: ensure_actor_qpub_params(v, actor_cfg) for k, v in ap_edm2.items()}
    if want_draw_cv37:
        qp = ensure_draw_cv37_params(qp, privq_cfg, seed=args.seed + 37)
        if qp_ema is not None:
            qp_ema = ensure_draw_cv37_params(qp_ema, privq_cfg, seed=args.seed + 37)
    if actor_cfg.enable_s3_equiv:
        ap = project_s3_equiv_params(ap)
        if ap_ema is not None:
            ap_ema = project_s3_equiv_params(ap_ema)
        if ap_eval_ema is not None:
            ap_eval_ema = project_s3_equiv_params(ap_eval_ema)
        if ap_kl_ref is not None:
            ap_kl_ref = project_s3_equiv_params(ap_kl_ref)
        ap_edm2 = {k: project_s3_equiv_params(v) for k, v in ap_edm2.items()}
    if privq_cfg.enable_s3_equiv:
        qp = project_s3_equiv_params(qp)
        if qp_ema is not None:
            qp_ema = project_s3_equiv_params(qp_ema)
    # Persist Gen-0 fresh random W_0 before Step 1 matching CUDA v72_ddp.cu filenames so
    # downstream GH200 handoffs can pass --init-{actor,privq}-init-ckpt and keep true L2-Init.
    if from_scratch and start_gen == 1:
        actor_init_root_path = out_dir / "actor.init.safetensors"
        if not actor_init_root_path.exists():
            actor_init_meta = _build_ckpt_metadata(
                git_sha=git_sha,
                preset=args.preset,
                backend=backend,
                is_ema=False,
                ema_kind="actor_init",
                gen=0,
                total_decisions=0,
                opt_mode=resolved_opt,
                use_muon=use_muon,
                privq_factorization_a=bool(args.privq_factorization_a),
                canary_hash=compute_canary_logit_hash(ap, actor_cfg),
                wire_version=wire_version,
                **_actor_b2_meta,
                **_cfg_meta_flags(actor_cfg),
            )
            save_safetensors_numpy(
                actor_init_root_path, params_to_numpy_f32(ap), metadata=actor_init_meta
            )
        privq_init_root_path = out_dir / "privq.init.safetensors"
        if not privq_init_root_path.exists():
            privq_init_meta = _build_ckpt_metadata(
                git_sha=git_sha,
                preset=privq_preset,
                backend=backend,
                is_ema=False,
                ema_kind="privq_init",
                gen=0,
                total_decisions=0,
                opt_mode=resolved_opt,
                use_muon=use_muon,
                privq_factorization_a=bool(args.privq_factorization_a),
                wire_version=wire_version,
                **_cfg_meta_flags(privq_cfg),
            )
            save_safetensors_numpy(
                privq_init_root_path, params_to_numpy_f32(qp), metadata=privq_init_meta
            )
    privq_init_params: dict[str, jax.Array] | None = None
    if rl_cfg.critic_l2_init_wd > 0.0:
        if init_privq_init_path:
            privq_init_params = load_safetensors_params(
                init_privq_init_path, privq_cfg, strict=True
            )
            if privq_cfg.enable_s3_equiv:
                privq_init_params = project_s3_equiv_params(privq_init_params)
        else:
            privq_init_params = jax.tree.map(jnp.copy, qp)
    actor_init_params: dict[str, jax.Array] | None = None
    if rl_cfg.actor_l2_init_wd > 0.0:
        if init_actor_init_path:
            actor_init_params = load_safetensors_params(
                init_actor_init_path,
                actor_cfg,
                strict=True,
                include_reading_heads=True if want_reading_heads else None,
                include_cand_target_head=True if want_cand_target else None,
            )
            if want_reading_heads:
                actor_init_params = ensure_reading_head_params(actor_init_params, actor_cfg)
            if want_cand_target:
                actor_init_params = ensure_cand_target_params(actor_init_params, actor_cfg)
            if want_actor_qpub:
                actor_init_params = ensure_actor_qpub_params(actor_init_params, actor_cfg)
            if actor_cfg.enable_s3_equiv:
                actor_init_params = project_s3_equiv_params(actor_init_params)
        else:
            actor_init_params = jax.tree.map(jnp.copy, ap)
    privq_init_np: dict[str, np.ndarray] | None = (
        params_to_numpy_f32(privq_init_params) if privq_init_params is not None else None
    )
    actor_init_np: dict[str, np.ndarray] | None = (
        params_to_numpy_f32(actor_init_params) if actor_init_params is not None else None
    )
    pion_warmup_adam = bool(resolved_opt == "pion" and int(rl_cfg.pion_start_gen) > 0)
    a_opt_loaded = (
        load_opt_state_safetensors(
            init_actor_opt_path,
            ap,
            actor_cfg,
            use_muon=use_muon,
            device=dev,
            enable_hyperball=bool(rl_cfg.enable_hyperball and use_muon),
            opt_mode=resolved_opt,
            pion_warmup_adam=pion_warmup_adam,
            enable_smooth_gpa=use_actor_gpa,
        )
        if init_actor_opt_path
        else None
    )
    q_opt_loaded = (
        load_opt_state_safetensors(
            init_privq_opt_path,
            qp,
            privq_cfg,
            use_muon=use_muon,
            device=dev,
            enable_hyperball=bool(rl_cfg.enable_hyperball and use_muon),
            opt_mode=resolved_opt,
            pion_warmup_adam=pion_warmup_adam,
        )
        if init_privq_opt_path
        else None
    )
    if a_opt_loaded is not None and use_actor_gpa:
        if init_actor_gpa_z_path:
            ap_gpa_z = load_safetensors_params(
                init_actor_gpa_z_path,
                actor_cfg,
                strict=True,
                include_reading_heads=True if want_reading_heads else None,
                include_cand_target_head=True if want_cand_target else None,
            )
            if want_reading_heads:
                ap_gpa_z = ensure_reading_head_params(ap_gpa_z, actor_cfg)
            if want_cand_target:
                ap_gpa_z = ensure_cand_target_params(ap_gpa_z, actor_cfg)
            if want_actor_qpub:
                ap_gpa_z = ensure_actor_qpub_params(ap_gpa_z, actor_cfg)
            if actor_cfg.enable_s3_equiv:
                ap_gpa_z = project_s3_equiv_params(ap_gpa_z)
            a_opt_loaded = a_opt_loaded._replace(
                gpa_z=jax.device_put(
                    {k: jnp.asarray(v, dtype=jnp.float32) for k, v in ap_gpa_z.items()},
                    dev,
                )
            )
        elif a_opt_loaded.gpa_z is None:
            a_opt_loaded = a_opt_loaded._replace(
                gpa_z=jax.device_put(
                    {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in ap.items()},
                    dev,
                )
            )
    print(f"[MODEL] Actor={count_params(ap):,} | PrivQ={count_params(qp):,}", flush=True)

    # Dynamic Multi-Tier PFSP Frozen League Pool & Immutable Gen-0 Eval Reference (P0-11)
    # On --from-scratch without external --league-ckpt, persist immutable Gen-0 initial weights at
    # `out_dir/eval_ref.safetensors` (copied into `resume_bundle/` on atomic save; avoids pre-creating
    # empty `resume_bundle/` before Save #1!) and reload it on resume — NEVER overwrite s1_ref with trained ap!
    extra_anchor_paths = [tok.strip() for tok in str(args.league_ckpts).split(",") if tok.strip()]
    static_league_opp_weights_list = parse_league_opp_weights(
        args.league_opp_weights,
        args.league_ckpts,
        league_ckpt=args.league_ckpt,
    )
    static_league_opp_weights: np.ndarray | None = (
        np.asarray(static_league_opp_weights_list, dtype=np.float64)
        if static_league_opp_weights_list is not None
        else None
    )
    all_external_anchors: list[str] = []
    if args.league_ckpt:
        all_external_anchors.append(str(args.league_ckpt).strip())
    for p_anc in extra_anchor_paths:
        if p_anc not in all_external_anchors:
            all_external_anchors.append(p_anc)
    has_external_anchor = bool(all_external_anchors)
    eval_ref_root_path = out_dir / "eval_ref.safetensors"
    eval_ref_is_gen0_random = False
    eval_ref_cfg: V72ModelConfig = actor_cfg
    if args.eval_ref_ckpt:
        # Explicit --eval-ref-ckpt is strictly for evaluation and excluded from league_pool.
        eval_ref_src_p = Path(args.eval_ref_ckpt)
        if args.resume_dir:
            same_ref = (
                resumed_eval_ref_path is not None
                and resumed_eval_ref_path.is_file()
                and _sha256_file(eval_ref_src_p) == _sha256_file(resumed_eval_ref_path)
            )
            if not same_ref:
                best_s1_pl120 = -1.0e9
        eval_ref_cfg = _infer_ckpt_model_cfg(args.eval_ref_ckpt)
        s1_ref_raw = load_safetensors_params(args.eval_ref_ckpt, eval_ref_cfg, strict=True)
        if eval_ref_src_p.resolve() != eval_ref_root_path.resolve():
            _link_or_copy_atomic(eval_ref_src_p, eval_ref_root_path)
    elif resumed_eval_ref_path is not None:
        eval_ref_cfg = _infer_ckpt_model_cfg(resumed_eval_ref_path)
        s1_ref_raw = load_safetensors_params(resumed_eval_ref_path, eval_ref_cfg, strict=True)
        eval_ref_is_gen0_random = from_scratch and (
            str(load_safetensors_metadata(resumed_eval_ref_path).get("gen", "")) == "0"
        )
        if resumed_eval_ref_path.resolve() != eval_ref_root_path.resolve():
            _link_or_copy_atomic(resumed_eval_ref_path, eval_ref_root_path)
    elif all_external_anchors:
        eval_ref_cfg = _infer_ckpt_model_cfg(all_external_anchors[0])
        s1_ref_raw = load_safetensors_params(all_external_anchors[0], eval_ref_cfg, strict=True)
    elif args.resume_dir:
        raise FileNotFoundError(
            "[RESUME] Refusing to overwrite s1_ref with resumed trained actor.latest weights: "
            "resume_bundle/eval_ref.safetensors is missing and neither --eval-ref-ckpt nor "
            "--league-ckpt was provided."
        )
    else:
        eval_ref_is_gen0_random = from_scratch
        s1_ref_raw = jax.tree.map(jnp.copy, ap)
        eval_ref_meta = _build_ckpt_metadata(
            git_sha=git_sha,
            preset=args.preset,
            backend=backend,
            is_ema=False,
            ema_kind="eval_ref",
            gen=0,
            total_decisions=0,
            opt_mode=resolved_opt,
            use_muon=use_muon,
            privq_factorization_a=bool(args.privq_factorization_a),
            canary_hash=compute_canary_logit_hash(ap, actor_cfg),
            wire_version=wire_version,
            **_actor_b2_meta,
            **_cfg_meta_flags(actor_cfg),
        )
        save_safetensors_numpy(eval_ref_root_path, params_to_numpy_f32(ap), metadata=eval_ref_meta)
    eval_ref_label = args.eval_ref_label.strip()
    if not eval_ref_label:
        if (not args.eval_ref_ckpt) and resumed_eval_ref_label:
            eval_ref_label = resumed_eval_ref_label
        elif eval_ref_is_gen0_random:
            eval_ref_label = "gen0_ref_h2h"
        elif args.eval_ref_ckpt or (from_scratch and resumed_eval_ref_path is not None):
            eval_ref_label = "champ_h2h"
        else:
            eval_ref_label = "s1_h2h"
    s1_ref = jax.device_put(s1_ref_raw, dev)
    league_enabled = (args.frozen_league_frac > 0.0) or (
        league_mix is not None and (league_mix[1] + league_mix[2] + league_mix[3]) > 0.0
    )
    pin_init_anchor = league_enabled and (has_external_anchor or (not from_scratch))
    league_pool: list[dict[str, jax.Array]] = []
    league_ckpt_paths: list[str] = []
    league_init_style4: list[list[float]] = []
    league_inc_reading = all(k in ap for k in READING_HEAD_KEYS)
    league_inc_cand_target = all(k in ap for k in CAND_TARGET_KEYS)
    if pin_init_anchor:
        if all_external_anchors:
            for anc_p in all_external_anchors:
                _validate_league_anchor_cfg_compat(anc_p, actor_cfg)
                league_pool.append(
                    jax.device_put(
                        load_safetensors_params(
                            anc_p,
                            actor_cfg,
                            strict=True,
                            include_reading_heads=league_inc_reading,
                            include_cand_target_head=league_inc_cand_target,
                        ),
                        dev,
                    )
                )
                league_ckpt_paths.append(anc_p)
                league_init_style4.append(_extract_style4_from_metadata(anc_p))
        else:
            if eval_ref_cfg == actor_cfg:
                s1_league = s1_ref
                if league_inc_reading and not all(k in s1_league for k in READING_HEAD_KEYS):
                    s1_league = ensure_reading_head_params(s1_league, actor_cfg)
                elif (not league_inc_reading) and any(k in s1_league for k in READING_HEAD_KEYS):
                    s1_league = {k: v for k, v in s1_league.items() if k not in READING_HEAD_KEYS}
                if league_inc_cand_target and not all(k in s1_league for k in CAND_TARGET_KEYS):
                    s1_league = ensure_cand_target_params(s1_league, actor_cfg)
                elif (not league_inc_cand_target) and any(k in s1_league for k in CAND_TARGET_KEYS):
                    s1_league = {k: v for k, v in s1_league.items() if k not in CAND_TARGET_KEYS}
                if s1_league is not s1_ref:
                    s1_league = jax.device_put(s1_league, dev)
                league_pool.append(s1_league)
                league_ckpt_paths.append("")
                league_init_style4.append(_extract_style4_from_metadata(eval_ref_root_path))
            else:
                league_pool.append(jax.device_put(ap, dev))
                league_ckpt_paths.append("")
                league_init_style4.append([0.0, 0.0, 0.0, 0.0])
    n_pinned_anchors = len(league_pool)
    eff_anchor_weight = (
        float(args.league_anchor_weight)
        if float(args.league_anchor_weight) >= 0.0
        else (0.65 if n_pinned_anchors >= 2 else 0.35)
    )
    eff_league_max_pool = max(int(args.league_max_pool), n_pinned_anchors + 1)
    if league_enabled and resumed_league_paths and static_league_opp_weights is None:
        resume_iter = (
            resumed_league_paths[n_pinned_anchors:] if pin_init_anchor else resumed_league_paths
        )
        for lp_str in resume_iter:
            if not lp_str or len(league_pool) >= eff_league_max_pool:
                continue
            lp_raw = Path(lp_str)
            lp_key = f"league/{lp_raw.name}"
            lp_cand: Path | None = None
            if lp_str in resumed_verified_paths:
                lp_cand = resumed_verified_paths[lp_str]
            elif lp_key in resumed_verified_paths:
                lp_cand = resumed_verified_paths[lp_key]
            elif not lp_raw.is_absolute():
                for base in (resumed_bundle_dir, resumed_from_root, out_dir):
                    if base is not None and (base / lp_raw).exists():
                        lp_cand = base / lp_raw
                        break
            elif lp_raw.exists():
                lp_cand = lp_raw
            if lp_cand is None or not lp_cand.exists():
                continue
            dst_lp = league_dir / lp_cand.name
            if lp_cand.resolve() != dst_lp.resolve():
                _link_or_copy_atomic(lp_cand, dst_lp)
            league_pool.append(
                jax.device_put(
                    load_safetensors_params(
                        dst_lp,
                        actor_cfg,
                        strict=True,
                        include_reading_heads=league_inc_reading,
                        include_cand_target_head=league_inc_cand_target,
                    ),
                    dev,
                )
            )
            try:
                rel_lp = str(dst_lp.resolve().relative_to(out_dir.resolve()))
            except ValueError:
                rel_lp = f"league/{dst_lp.name}"
            league_ckpt_paths.append(rel_lp)
            league_init_style4.append(_extract_style4_from_metadata(dst_lp))

    if static_league_opp_weights is not None:
        w_fmt = ", ".join(f"{float(w):.6f}" for w in static_league_opp_weights)
        print(
            f"[league] static --league-opp-weights active: [{w_fmt}] "
            f"(n={len(static_league_opp_weights)}, league_enabled={league_enabled})",
            flush=True,
        )

    n_lp_init = len(league_pool)
    if len(resumed_league_slot_pl_sum) == n_lp_init and len(resumed_league_slot_games) == n_lp_init:
        league_slot_pl_sum: list[float] = [float(x) for x in resumed_league_slot_pl_sum]
        league_slot_games: list[float] = [float(x) for x in resumed_league_slot_games]
        league_slot_eff_n: list[float] = (
            [float(x) for x in resumed_league_slot_eff_n]
            if len(resumed_league_slot_eff_n) == n_lp_init
            else [float(g) for g in league_slot_games]
        )
    else:
        league_slot_pl_sum = [0.0] * n_lp_init
        league_slot_eff_n = [0.0] * n_lp_init
        league_slot_games = [0.0] * n_lp_init
    if len(resumed_league_slot_target_g) == n_lp_init:
        league_slot_target_g: list[float] = [float(x) for x in resumed_league_slot_target_g]
    else:
        league_slot_target_g = [float(g) for g in league_slot_games]
    if len(resumed_league_slot_style4) == n_lp_init:
        league_slot_style4: list[list[float]] = [
            [float(v) for v in row] for row in resumed_league_slot_style4
        ]
    else:
        league_slot_style4 = [list(row) for row in league_init_style4]

    # Salt pool seed on resume so resumed runs NEVER replay gen-1 walls!
    pool_seed = derive_pool_seed(args.seed, start_gen)
    aux_cohorts = 2 if (args.eval_every > 0 or args.fork_max_count > 0) else 0
    pool = create_mahcu_tpu_pool(
        mext.MahCuTpuPool,
        args.tables_dir,
        args.batch_per_cohort,
        args.num_cohorts + aux_cohorts,
        args.cpu_threads,
        pool_seed,
        0,
        16,
        privq_factorization_a=args.privq_factorization_a,
        crn_group=args.crn_group,
        fork_per_seat_draw_queues=rl_cfg.fork_per_seat_draw_queues,
        enable_aivat_vr2=rl_cfg.aivat_in_rl,
        wire_version=wire_version,
        packed_tok_pub=bool(rl_cfg.packed_tok_pub),
    )
    for c in range(args.num_cohorts):
        pool.reset_cohort(c, True)
    if rl_cfg.imag_deal_anti and hasattr(pool, "set_imag_deal_anti"):
        pool.set_imag_deal_anti(True)
    if rl_cfg.aivat_v28 and hasattr(pool, "set_aivat_v28"):
        pool.set_aivat_v28(True, str(rl_cfg.aivat_vgrp_ckpt or rl_cfg.vgrp_ckpt or ""))
        if hasattr(pool, "set_aivat_u4"):
            pool.set_aivat_u4(
                payoff_vector(
                    rl_cfg.utility_mode,
                    rl_cfg.lambda_4th,
                    entropic_risk_beta=rl_cfg.entropic_risk_beta,
                )
            )
    if want_draw_cv37 and hasattr(pool, "set_emit_draw_cv37"):
        pool.set_emit_draw_cv37(True)

    tr_ops, ro_ops = make_kernel_ops(backend, directed_graph_bias=actor_cfg.directed_graph_bias)
    state = make_initial_train_state(
        ap,
        qp,
        actor_cfg,
        privq_cfg,
        seed=args.seed + 7 + start_gen,
        device=dev,
        use_muon=use_muon,
        enable_hyperball=bool(rl_cfg.enable_hyperball and use_muon),
        opt_mode=resolved_opt,
        pion_warmup_adam=pion_warmup_adam,
        actor_ema=ap_ema,
        privq_ema=qp_ema,
        actor_opt=a_opt_loaded,
        privq_opt=q_opt_loaded,
        ensure_reading_heads=want_reading_heads,
        ensure_cand_target_head=want_cand_target,
        ensure_actor_qpub_head=want_actor_qpub,
        ensure_draw_cv37_head=want_draw_cv37,
        enable_smooth_gpa=use_actor_gpa,
        core_muon_lr_mult=float(args.core_muon_lr_mult),
    )
    if resumed_rng_key is not None:
        state = state._replace(rng_key=resumed_rng_key)

    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=args.pack_steps,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        device=dev,
        seed=pool_seed,
        tables_dir=args.tables_dir,
        core_muon_lr_mult=float(args.core_muon_lr_mult),
        loop_kd_weight=float(args.loop_kd_weight),
        init_actor_kl_ref=(
            ap_kl_ref if (rl_cfg.kl_ref_frozen_bc or rl_cfg.ref_reset_every > 0) else None
        ),
        league_opp_weights=static_league_opp_weights,
    )
    atexit.register(trainer.close)
    if rl_cfg.kl_ref_frozen_bc:
        print(
            f"[KL-BC-ANCHOR] Frozen Reverse-KL anchor locked to {init_kl_ref_path} "
            f"(alpha_0={rl_cfg.kl_ema_beta:g}, alpha_min={max(0.0, rl_cfg.kl_ema_end):g}, "
            f"power={rl_cfg.kl_ema_power:g}, g0={rl_cfg.kl_ema_g0:g})",
            flush=True,
        )
    init_eval_ema_steps = _resolve_initial_eval_ema_steps(ap_eval_ema, start_gen=start_gen)
    if ap_eval_ema is not None:
        trainer.set_eval_actor(ap_eval_ema, steps=init_eval_ema_steps)
    elif rl_cfg.eval_ema_beta > 0.0:
        trainer.set_eval_actor(state.actor_ema, steps=init_eval_ema_steps)
    if privq_init_params is not None or actor_init_params is not None:
        privq_init_d = (
            jax.device_put(privq_init_params, dev) if privq_init_params is not None else None
        )
        actor_init_d = (
            jax.device_put(actor_init_params, dev) if actor_init_params is not None else None
        )
        set_l2_fn = getattr(trainer, "set_l2_init_params", None)
        if callable(set_l2_fn):
            set_l2_fn(privq_init=privq_init_d, actor_init=actor_init_d)
        else:
            if privq_init_d is not None:
                trainer._privq_l2_init = privq_init_d  # type: ignore[attr-defined]
            if actor_init_d is not None:
                trainer._actor_l2_init = actor_init_d  # type: ignore[attr-defined]
    if resumed_trainer_state is not None:
        trainer.restore_trainer_state(resumed_trainer_state)
        # Fresh MahCuTpuPool above was reset to East-1; clear stale mid-hanchan SI table state.
        trainer.reset_single_interv_state()
    if rl_cfg.enable_edm2_ema:
        if do_new_stage_reset:
            trainer.reset_edm2_emas()
        elif ap_edm2:
            trainer.set_edm2_actors(ap_edm2)
    if trainer._init_dw1_d is None:
        trainer.set_init_event_gru_dw(
            s1_ref_raw if (eval_ref_is_gen0_random and not do_new_stage_reset) else ap
        )
    if resumed_tv_npz is not None and trainer._tv_ring is not None:
        trainer._tv_ring.load_state_npz(resumed_tv_npz)

    total_decs = (
        int(trainer.total_decisions)
        if (resumed_trainer_state is not None and trainer.total_decisions > 0)
        else (
            resumed_total_decs
            if resumed_total_decs > 0
            else (start_gen - 1) * args.num_cohorts * args.horizon * args.batch_per_cohort
        )
    )
    t_run0 = time.perf_counter()

    preempt_requested = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal preempt_requested
        preempt_requested = True
        print(
            f"[SIGNAL] Received signal {signum}; will flush preemption-proof resume_bundle after current gen.",
            flush=True,
        )

    for _sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError, OSError):
            signal.signal(_sig, _on_signal)

    save_executor = ThreadPoolExecutor(max_workers=1)
    pending_save: Future[Any] | None = None

    def _submit_async_save(
        model_blobs: list[tuple[Path, dict[str, np.ndarray], dict[str, str]]],
        *,
        synchronous: bool = False,
    ) -> None:
        nonlocal pending_save
        if pending_save is not None:
            pending_save.result()
            pending_save = None

        def _write_standalone() -> None:
            for p_dst, np_blob, meta in model_blobs:
                save_safetensors_numpy(p_dst, np_blob, metadata=meta)

        if synchronous:
            _write_standalone()
        else:
            pending_save = save_executor.submit(_write_standalone)

    latest_style4: list[float] = (
        _extract_style4_from_metadata(init_actor_path) if init_actor_path else list(_DEFAULT_STYLE4)
    )

    def _flush_checkpoint_bundle(cur_gen: int, *, synchronous: bool = False) -> None:
        nonlocal pending_save
        if pending_save is not None:
            pending_save.result()
            pending_save = None
        eval_actor_p = trainer.get_eval_actor(state)
        a_ema_np = params_to_numpy_f32(state.actor_ema)
        q_ema_np = params_to_numpy_f32(state.privq_ema)
        a_lat_np = params_to_numpy_f32(state.actor)
        q_lat_np = params_to_numpy_f32(state.privq)
        a_eval_np = params_to_numpy_f32(eval_actor_p) if rl_cfg.eval_ema_beta > 0.0 else None
        a_kl_ref_np = (
            params_to_numpy_f32(trainer._actor_kl_ref)
            if (
                (rl_cfg.ref_reset_every > 0 or rl_cfg.kl_ref_frozen_bc)
                and trainer._actor_kl_ref is not None
            )
            else None
        )
        a_opt_np = opt_state_to_numpy(state.actor_opt)
        q_opt_np = opt_state_to_numpy(state.privq_opt)
        canary_ema = compute_canary_logit_hash(state.actor_ema, actor_cfg)
        canary_lat = compute_canary_logit_hash(state.actor, actor_cfg)
        canary_eval = (
            compute_canary_logit_hash(eval_actor_p, actor_cfg)
            if a_eval_np is not None
            else canary_ema
        )

        m_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]] = [
            (
                "actor.ema.safetensors",
                a_ema_np,
                _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind="train_ema",
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    canary_hash=canary_ema,
                    style4=latest_style4,
                    wire_version=wire_version,
                    **_actor_b2_meta,
                    **_cfg_meta_flags(actor_cfg),
                ),
            ),
            (
                "privq.ema.safetensors",
                q_ema_np,
                _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=privq_preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind="privq_ema",
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    wire_version=wire_version,
                    **_cfg_meta_flags(privq_cfg),
                ),
            ),
            (
                "actor.latest.safetensors",
                a_lat_np,
                _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=False,
                    ema_kind="latest",
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    canary_hash=canary_lat,
                    style4=latest_style4,
                    wire_version=wire_version,
                    **_actor_b2_meta,
                    **_cfg_meta_flags(actor_cfg),
                ),
            ),
            (
                "privq.latest.safetensors",
                q_lat_np,
                _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=privq_preset,
                    backend=backend,
                    is_ema=False,
                    ema_kind="latest",
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    wire_version=wire_version,
                    **_cfg_meta_flags(privq_cfg),
                ),
            ),
        ]
        if a_eval_np is not None:
            m_blobs.append(
                (
                    "actor.eval_ema.safetensors",
                    a_eval_np,
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=True,
                        ema_kind="eval_ema",
                        gen=cur_gen,
                        total_decisions=total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        canary_hash=canary_eval,
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        if rl_cfg.enable_edm2_ema:
            edm2_actors = trainer.get_edm2_actors()
            for edm2_k, edm2_p in edm2_actors.items():
                if edm2_p is None:
                    continue
                edm2_meta = _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind=str(edm2_k),
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    canary_hash=compute_canary_logit_hash(edm2_p, actor_cfg),
                    style4=latest_style4,
                    wire_version=wire_version,
                    **_actor_b2_meta,
                    **_cfg_meta_flags(actor_cfg),
                )
                if edm2_k in edm2_sigma_by_key:
                    edm2_meta["edm2_sigma_rel"] = f"{edm2_sigma_by_key[edm2_k]:.6g}"
                edm2_meta["edm2_step"] = str(int(trainer._edm2_step))
                m_blobs.append(
                    (
                        f"actor.{edm2_k}.safetensors",
                        params_to_numpy_f32(edm2_p),
                        edm2_meta,
                    )
                )
        gpa_x_p = trainer.get_gpa_primal_actor(state)
        if gpa_x_p is not None:
            m_blobs.append(
                (
                    "actor.gpa_x.safetensors",
                    params_to_numpy_f32(gpa_x_p),
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=True,
                        ema_kind="gpa_x",
                        gen=cur_gen,
                        total_decisions=total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        canary_hash=compute_canary_logit_hash(gpa_x_p, actor_cfg),
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        bundle_only_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]] = []
        if use_actor_gpa and state.actor_opt.gpa_z is not None:
            bundle_only_blobs.append(
                (
                    "actor.gpa_z.safetensors",
                    params_to_numpy_f32(state.actor_opt.gpa_z),
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=False,
                        ema_kind="gpa_z",
                        gen=cur_gen,
                        total_decisions=total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        if a_kl_ref_np is not None:
            bundle_only_blobs.append(
                (
                    "actor.kl_ref.safetensors",
                    a_kl_ref_np,
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=not bool(rl_cfg.kl_ref_frozen_bc),
                        ema_kind="kl_ref_frozen_bc" if rl_cfg.kl_ref_frozen_bc else "kl_ref",
                        gen=0 if rl_cfg.kl_ref_frozen_bc else cur_gen,
                        total_decisions=0 if rl_cfg.kl_ref_frozen_bc else total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        if privq_init_np is not None:
            bundle_only_blobs.append(
                (
                    "privq_init.safetensors",
                    privq_init_np,
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=privq_preset,
                        backend=backend,
                        is_ema=False,
                        ema_kind="privq_init",
                        gen=0,
                        total_decisions=0,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        wire_version=wire_version,
                        **_cfg_meta_flags(privq_cfg),
                    ),
                )
            )
        if actor_init_np is not None:
            bundle_only_blobs.append(
                (
                    "actor_init.safetensors",
                    actor_init_np,
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=False,
                        ema_kind="actor_init",
                        gen=0,
                        total_decisions=0,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        wire_version=wire_version,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        opt_meta = {
            "git_sha": git_sha,
            "arch": args.preset,
            "gen": str(int(cur_gen)),
            "opt_mode": resolved_opt,
            "use_muon": "true" if use_muon else "false",
            "privq_factorization_a": "true" if args.privq_factorization_a else "false",
            "wire_version": str(wire_version),
            "max_events": str(int(actor_cfg.max_events)),
        }
        privq_opt_meta = {**opt_meta, "arch": privq_preset}
        o_blobs = [
            ("actor_opt.safetensors", a_opt_np, opt_meta),
            ("privq_opt.safetensors", q_opt_np, privq_opt_meta),
        ]
        rng_raw = (
            jax.random.key_data(state.rng_key)
            if hasattr(jax.random, "key_data")
            and jax.dtypes.issubdtype(state.rng_key.dtype, jax.dtypes.prng_key)
            else state.rng_key
        )
        rng_u32 = [
            int(x)
            for x in np.asarray(jax.device_get(rng_raw), dtype=np.uint32).reshape(-1).tolist()
        ]
        ts_dict = {
            "gen": int(cur_gen),
            "total_decisions": int(total_decs),
            "arch": args.preset,
            "privq_arch": privq_preset,
            "no_event_gru": bool(args.no_event_gru),
            "s3_equiv": bool(actor_cfg.enable_s3_equiv),
            "directed_graph_bias": bool(actor_cfg.directed_graph_bias),
            "enable_boardmix": bool(actor_cfg.enable_boardmix),
            "cand_direct": bool(actor_cfg.enable_cand_direct),
            "critic_perm24": bool(privq_cfg.critic_perm24),
            "critic_assign4x4": bool(privq_cfg.critic_assign4x4),
            "retro_event_pool": bool(actor_cfg.retro_event_pool),
            "retro_event_residual": bool(actor_cfg.retro_event_residual),
            "privq_factorization_a": bool(args.privq_factorization_a),
            "readout_mode": str(actor_cfg.readout_mode),
            "readout_tile_slots": int(actor_cfg.readout_tile_slots),
            "stage_start_gen": int(stage_start_gen),
            "stage_target_gens": int(stage_target_gens),
            "best_s1_pl120": float(best_s1_pl120),
            "eval_ref_label": str(eval_ref_label),
            "from_scratch": bool(from_scratch),
            "jax_rng_key_u32": rng_u32,
            "league_ckpt_paths": list(league_ckpt_paths),
            "league_slot_pl_sum": [float(x) for x in league_slot_pl_sum],
            "league_slot_eff_n": [float(x) for x in league_slot_eff_n],
            "league_slot_games": [float(x) for x in league_slot_games],
            "league_slot_target_g": [float(x) for x in league_slot_target_g],
            "league_slot_style4": [[float(v) for v in row] for row in league_slot_style4],
            "league_slot_style4_version": _STYLE4_VERSION,
            "trainer_state": trainer.export_trainer_state(),
            "ts": time.time(),
        }
        if static_league_opp_weights is not None:
            ts_dict["league_opp_weights"] = [float(w) for w in static_league_opp_weights]
        meta_dict = {
            "gen": int(cur_gen),
            "total_decisions": int(total_decs),
            "git_sha": git_sha,
            "arch": args.preset,
            "privq_arch": privq_preset,
            "no_event_gru": bool(args.no_event_gru),
            "s3_equiv": bool(actor_cfg.enable_s3_equiv),
            "directed_graph_bias": bool(actor_cfg.directed_graph_bias),
            "enable_boardmix": bool(actor_cfg.enable_boardmix),
            "cand_direct": bool(actor_cfg.enable_cand_direct),
            "critic_perm24": bool(privq_cfg.critic_perm24),
            "critic_assign4x4": bool(privq_cfg.critic_assign4x4),
            "retro_event_pool": bool(actor_cfg.retro_event_pool),
            "retro_event_residual": bool(actor_cfg.retro_event_residual),
            "readout_mode": str(actor_cfg.readout_mode),
            "readout_tile_slots": int(actor_cfg.readout_tile_slots),
            "backend": backend,
            "opt_mode": resolved_opt,
            "use_muon": use_muon,
            "privq_factorization_a": bool(args.privq_factorization_a),
            "wire_version": int(wire_version),
            "max_events": int(actor_cfg.max_events),
            "from_scratch": bool(from_scratch),
            "b1_norm_unseen": True,
            "canary_logit_hash_ema": canary_ema,
            "canary_logit_hash_eval": canary_eval,
            "ts": time.time(),
        }
        if static_league_opp_weights is not None:
            meta_dict["league_opp_weights"] = [float(w) for w in static_league_opp_weights]

        # Stage TV ring snapshot into resume_bundle.tmp/ on the main thread (zero in-place tearing!)
        stage_dir = bundle_dir.parent / f"{bundle_dir.name}.tmp"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        tv_staged: Path | None = None
        if trainer._tv_ring is not None:
            tv_staged = stage_dir / "tv_ring_state.npz"
            trainer._tv_ring.save_state_npz(tv_staged)

        active_league_snap = list(league_ckpt_paths)

        def _commit_bundle() -> None:
            save_resume_bundle_atomic(
                out_dir=out_dir,
                bundle_dir=bundle_dir,
                model_blobs=m_blobs,
                opt_blobs=o_blobs,
                ts_dict=ts_dict,
                meta_dict=meta_dict,
                stage_dir=stage_dir,
                tv_ring_staged_path=tv_staged,
                eval_ref_src=eval_ref_root_path if eval_ref_root_path.exists() else None,
                league_dir=league_dir if league_enabled else None,
                active_league_paths=active_league_snap if league_enabled else None,
                bundle_only_model_blobs=bundle_only_blobs or None,
            )

        if synchronous:
            _commit_bundle()
        else:
            pending_save = save_executor.submit(_commit_bundle)

    def _evict_league_slot(evict_idx: int) -> None:
        nonlocal pending_save
        evicted_p = league_pool.pop(evict_idx)
        evicted_rel = league_ckpt_paths.pop(evict_idx)
        _evict_league_slot_stats(
            league_slot_pl_sum,
            league_slot_eff_n,
            league_slot_games,
            evict_idx,
            slot_target_g=league_slot_target_g,
            slot_style4=league_slot_style4,
        )
        trainer.on_league_evict(evict_idx, len(league_pool), evicted_params=evicted_p)
        if evicted_rel:
            if pending_save is not None:
                pending_save.result()
                pending_save = None
            ev_path = Path(evicted_rel)
            if not ev_path.is_absolute():
                ev_path = out_dir / ev_path
            try:
                ev_res = ev_path.resolve()
                if ev_res.parent == league_dir.resolve() and ev_res.exists():
                    still_ref = any(
                        ((Path(p) if Path(p).is_absolute() else (out_dir / p)).resolve() == ev_res)
                        for p in league_ckpt_paths
                        if p
                    )
                    if not still_ref:
                        ev_res.unlink(missing_ok=True)
            except OSError:
                pass

    alert_hist: list[dict[str, float]] = []
    xprof_active = False
    last_saved_gen = start_gen - 1
    try:
        for gen in range(start_gen, args.gens + 1):
            if args.xprof_dir and not xprof_active and gen == int(args.xprof_start_gen):
                jax.block_until_ready((state.actor, state.privq))
                Path(args.xprof_dir).mkdir(parents=True, exist_ok=True)
                jax.profiler.start_trace(args.xprof_dir)
                xprof_active = True
                print(
                    f"[XPROF] Started live TPU trace -> {args.xprof_dir} at gen {gen}", flush=True
                )
            eff_stage_len = (
                int(stage_target_gens)
                if int(stage_target_gens) > 0
                else max(1, int(args.gens) - int(stage_start_gen))
            )
            stage_prog = min(
                1.0,
                max(
                    0.0,
                    float(gen - int(stage_start_gen) - 1) / float(max(1, eff_stage_len - 1)),
                ),
            )
            lam_shor_cur = float(rl_cfg.league_pfsp_lam_shor_start) + stage_prog * (
                float(rl_cfg.league_pfsp_lam_shor_end) - float(rl_cfg.league_pfsp_lam_shor_start)
            )
            if league_pool:
                if static_league_opp_weights is not None:
                    if len(static_league_opp_weights) != len(league_pool):
                        raise RuntimeError(
                            f"Static --league-opp-weights count ({len(static_league_opp_weights)}) "
                            f"!= league_pool size ({len(league_pool)})"
                        )
                    pfsp_w: np.ndarray | None = static_league_opp_weights
                else:
                    pfsp_w = _compute_pfsp_weights(
                        len(league_pool),
                        anchor_weight=eff_anchor_weight,
                        has_anchor=pin_init_anchor,
                        n_anchors=n_pinned_anchors,
                        slot_pl_sum=league_slot_pl_sum,
                        slot_games=league_slot_eff_n,
                        mode=args.league_pfsp_mode,
                        eb_prior_n=float(rl_cfg.league_pfsp_prior_n),
                        pl_scale=float(rl_cfg.league_pfsp_t_pl),
                        pfsp_power=float(rl_cfg.league_pfsp_power),
                        c_ucb=float(rl_cfg.league_pfsp_c_ucb),
                        lam_shor=lam_shor_cur,
                        min_anchor_weight=float(rl_cfg.league_min_anchor_weight),
                        min_dynamic_weight=float(rl_cfg.league_min_dynamic_weight),
                        anchor_relax_pl=float(args.league_anchor_relax_pl),
                        anchor_weight_floor=float(args.league_anchor_weight_floor),
                    )
            else:
                pfsp_w = None
            league_slot_deficit = (
                np.array(
                    [
                        (
                            -1.0e12
                            if (pfsp_w is not None and float(pfsp_w[i]) <= 1.0e-12)
                            else (float(t) - float(g))
                        )
                        for i, (t, g) in enumerate(zip(league_slot_target_g, league_slot_games))
                    ],
                    dtype=np.float64,
                )
                if (league_pool and static_league_opp_weights is None)
                else None
            )
            league_live_active = bool(
                league_pool and (pfsp_w is not None) and (float(np.sum(pfsp_w)) > 1.0e-12)
            )
            state, m = trainer.run_generation(
                state,
                pool,
                gen=gen,
                league_pool=league_pool if league_live_active else None,
                league_opp_weights=pfsp_w if league_live_active else None,
                league_slot_deficit=league_slot_deficit if league_live_active else None,
            )
            if xprof_active and gen >= int(args.xprof_end_gen):
                jax.block_until_ready((state.actor, state.privq))
                jax.profiler.stop_trace()
                xprof_active = False
                print(
                    f"[XPROF] Stopped live TPU trace at gen {gen} -> {args.xprof_dir}", flush=True
                )
            total_decs += int(m["decisions"])
            m["from_scratch"] = bool(from_scratch)
            m["total_decisions"] = float(total_decs)
            m["wall_s"] = time.perf_counter() - t_run0
            m["league_pool_size"] = float(len(league_pool))
            if float(m.get("hero_kyokus_done", m.get("kyokus_done", 0.0))) > 0.0:
                latest_style4 = _extract_style4_from_metrics(m)
            if league_pool:
                gen_total_opp_games = float(
                    sum(
                        float(cnt_g)
                        for _, cnt_g in trainer.last_league_slot_stats.values()
                        if float(cnt_g) > 0.0
                    )
                )
                _update_league_slot_stats(
                    league_slot_pl_sum,
                    league_slot_eff_n,
                    league_slot_games,
                    trainer.last_league_slot_stats,
                    max_eff_n=float(rl_cfg.league_pfsp_eff_n_cap),
                )
                assert pfsp_w is not None
                if gen_total_opp_games > 0.0:
                    pfsp_w_sum = max(float(np.sum(pfsp_w)), 1.0e-12)
                    for slot_i in range(len(league_pool)):
                        league_slot_target_g[slot_i] = (
                            float(league_slot_target_g[slot_i])
                            + (float(pfsp_w[slot_i]) / pfsp_w_sum) * gen_total_opp_games
                        )
                prior_n_eff = max(float(rl_cfg.league_pfsp_prior_n), 1.0e-6)
                for slot_i in range(len(league_pool)):
                    pl_hat_i = league_slot_pl_sum[slot_i] / (
                        league_slot_eff_n[slot_i] + prior_n_eff
                    )
                    m[f"league_slot_{slot_i}_pl120"] = float(pl_hat_i)
                    m[f"league_slot_{slot_i}_w"] = float(pfsp_w[slot_i])
                    m[f"league_slot_{slot_i}_games"] = float(league_slot_games[slot_i])
                    m[f"league_slot_{slot_i}_target_g"] = float(league_slot_target_g[slot_i])
                # P0-5 L2: Proactive purge of strongly dominated dynamic slots (eff_n >= 80, pl_hat > +25)
                n_pin_eff = n_pinned_anchors if pin_init_anchor else 0
                n_purged = 0
                while True:
                    purge_idx = _find_proactive_purge_idx(
                        league_slot_pl_sum,
                        league_slot_eff_n,
                        n_pin_eff,
                        eb_prior_n=float(rl_cfg.league_pfsp_prior_n),
                    )
                    if purge_idx is None:
                        break
                    _evict_league_slot(purge_idx)
                    n_purged += 1
                if n_purged > 0:
                    m["league_pool_size"] = float(len(league_pool))
                    m["league_purged_slots"] = float(n_purged)

            alerts = _check_alerts(
                m,
                alert_hist,
                kl_ref_frozen_bc=bool(rl_cfg.kl_ref_frozen_bc),
                ref_reset_every=int(rl_cfg.ref_reset_every),
            )
            alert_hist.append(m)
            if len(alert_hist) > 20:
                alert_hist.pop(0)
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(m) + "\n")
            if alerts:
                with alerts_path.open("a", encoding="utf-8") as f:
                    for a in alerts:
                        f.write(json.dumps(a) + "\n")

            vr2_log = (
                f" vr2(w={m.get('aivat_w_l2', 0.0):.2f} vr={m.get('aivat_vr_factor', 1.0):.2f}x "
                f"ch={int(m.get('aivat_active_ch', 0.0))} k={int(m.get('aivat_n_imag_kyoku', 0.0))} "
                f"{m.get('aivat_ms', 0.0):.1f}ms)"
                if rl_cfg.aivat_in_rl
                else ""
            )
            opd_buf_log = (
                f" opd_buf(l={m.get('opd_buf_loss', 0.0):.3f} r={m.get('opd_buf_grad_ratio', 0.0):.2f} "
                f"kl={m.get('opd_buf_kl_drift', 0.0):.3f} ov={m.get('opd_buf_ov_retention', 0.0):.2f} "
                f"n={int(m.get('opd_buf_active_roots', 0.0))})"
                if rl_cfg.opd_buffer_dir
                else ""
            )
            rltt_log = (
                f" rltt(kl={m.get('rltt_kl_k1_k2', 0.0):.4f} "
                f"ee={100.0 * m.get('rltt_early_exit_1e3', 0.0):.1f}%)"
                if "rltt_kl_k1_k2" in m
                else ""
            )
            ks_beta_val = float(m.get("kickstart_beta", m.get("ks_beta", 0.0)))
            ks_log = (
                f" ks(b={ks_beta_val:.2f} "
                f"kl={float(m.get('ks_kl_fwd', m.get('actor/ks_kl_fwd', m.get('kickstart_kl', 0.0)))):.2f} "
                f"ag={float(m.get('ks_top1_agree', m.get('actor/ks_top1_agree', m.get('kickstart_agree', 0.0)))):.2f} "
                f"gr={float(m.get('ks_grad_ratio', m.get('actor/ks_grad_ratio', m.get('kickstart_grad_ratio', 0.0)))):.2f} "
                f"{float(m.get('kickstart_ms', m.get('kickstart_teacher_ms', 0.0))):.0f}ms)"
                if ks_beta_val > 0.0
                else ""
            )
            kl_cov_log = (
                f" klcov(l={float(m.get('kl_cov_loss', m.get('actor/kl_cov_loss', 0.0))):.4f} "
                f"af={100.0 * float(m.get('kl_cov_active_frac', m.get('actor/kl_cov_active_frac', 0.0))):.2f}% "
                f"cov={float(m.get('kl_cov_pos_cov_mean', m.get('actor/kl_cov_pos_cov_mean', 0.0))):.3f})"
                if ("kl_cov_loss" in m or "actor/kl_cov_loss" in m)
                else ""
            )
            print(
                f"[gen {gen:4d}/{args.gens}] {m['decisions_per_sec']:7,.0f} dec/s | "
                f"gen={m['gen_s']:.2f}s (r={m['rollout_s']:.2f} sw={m['sweep_gae_s']:.2f} "
                f"fk={m['fork_s']:.2f} a={m['actor_upd_s']:.2f} c={m['critic_upd_s']:.2f}) | "
                f"ent={m.get('actor/entropy', 0.0):.3f} b1={m.get('actor/loss_b1', 0.0):.3f} "
                f"q_ce={m.get('critic/q_act_rk4_ce', 0.0):.3f} ev={m.get('critic_ev', 0.0):.3f} "
                f"tv_ce={m.get('tv_unif/tv_q_rk4_ce', 0.0):.3f} "
                f"hdl={m.get('hero_dealin_per_kyoku', 0.0):.3f} "
                f"tron={m.get('table_ron_per_kyoku', m.get('dealin_per_kyoku', 0.0)):.3f} "
                f"gn={m['actor_grad_norm']:.2f}/{m['critic_grad_norm']:.2f} "
                f"nf={int(m['nonfinite'])} al={len(alerts)}{vr2_log}{opd_buf_log}{rltt_log}{ks_log}{kl_cov_log}",
                flush=True,
            )

            # Dynamic multi-tier PFSP snapshot growth (P0-5 L1: wait for maturity + non-degenerate style!)
            league_mature = _is_league_mature(
                from_scratch=from_scratch,
                has_external_anchor=has_external_anchor,
                gen=gen,
                league_min_gen=int(args.league_min_gen),
                metrics=m,
            )
            if (
                league_enabled
                and static_league_opp_weights is None
                and league_mature
                and args.league_snapshot_every > 0
                and gen % args.league_snapshot_every == 0
            ):
                snap_actor = trainer.get_eval_actor(state)
                snap_path = league_dir / f"snap_gen{gen:04d}.safetensors"
                snap_np = params_to_numpy_f32(snap_actor)
                snap_style4 = _extract_style4_from_metrics(m)
                snap_meta = _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind="league_snap",
                    gen=gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    canary_hash=compute_canary_logit_hash(snap_actor, actor_cfg),
                    style4=snap_style4,
                    wire_version=wire_version,
                    **_actor_b2_meta,
                    **_cfg_meta_flags(actor_cfg),
                )
                save_safetensors_numpy(snap_path, snap_np, metadata=snap_meta)
                league_pool.append(jax.device_put(jax.tree.map(jnp.copy, snap_actor), dev))
                try:
                    rel_snap = str(snap_path.resolve().relative_to(out_dir.resolve()))
                except ValueError:
                    rel_snap = str(snap_path)
                league_ckpt_paths.append(rel_snap)
                league_slot_pl_sum.append(0.0)
                league_slot_eff_n.append(0.0)
                league_slot_games.append(0.0)
                league_slot_target_g.append(0.0)
                league_slot_style4.append(snap_style4)
                if len(league_pool) > eff_league_max_pool:
                    # P0-5 L2: Dominance-first eviction (eff_n>=40 & pl_hat>+15) before 4D style distance.
                    evict_idx = _select_league_evict_idx(
                        league_slot_pl_sum,
                        league_slot_eff_n,
                        league_slot_style4,
                        n_pinned_anchors if pin_init_anchor else 0,
                        eb_prior_n=float(rl_cfg.league_pfsp_prior_n),
                    )
                    _evict_league_slot(evict_idx)

            # Fast duplicate-deal bidirectional TPU H2H mid-eval vs S1 anchor (VR-1A indep_dir_seeds!)
            # P1 #11: Run evaluation BEFORE _flush_checkpoint_bundle so updated best_s1_pl120 is saved!
            # Skip inline eval when preempt_requested so checkpoint flush runs immediately before SIGKILL.
            best_improved = False
            ran_inline_eval = _should_run_inline_eval(
                gen,
                eval_every=args.eval_every,
                target_gens=args.gens,
                preempt_requested=preempt_requested,
            )
            if ran_inline_eval:
                tag = f"gen{gen:04d}"
                eval_actor_p = trainer.get_eval_actor(state)
                a_eval_np = params_to_numpy_f32(eval_actor_p)
                q_ema_np = params_to_numpy_f32(state.privq_ema)
                eval_meta_a = _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind="eval_ema" if rl_cfg.eval_ema_beta > 0.0 else "train_ema",
                    gen=gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    canary_hash=compute_canary_logit_hash(eval_actor_p, actor_cfg),
                    style4=latest_style4,
                    wire_version=wire_version,
                    **_actor_b2_meta,
                    **_cfg_meta_flags(actor_cfg),
                )
                eval_meta_q = _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=privq_preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind="privq_ema",
                    gen=gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    wire_version=wire_version,
                    **_cfg_meta_flags(privq_cfg),
                )
                _submit_async_save(
                    [
                        (out_dir / f"actor.ema.{tag}.safetensors", a_eval_np, eval_meta_a),
                        (out_dir / f"privq.ema.{tag}.safetensors", q_ema_np, eval_meta_q),
                    ]
                )
                ev_res = evaluate_h2h_tpu(
                    eval_actor_p,
                    s1_ref,
                    actor_cfg,
                    pool,
                    opp_cfg=eval_ref_cfg,
                    cohort=args.num_cohorts,
                    cohort2=args.num_cohorts + 1,
                    eval_seed=args.eval_seed,
                    num_quads_per_dir=args.eval_quads_per_dir,
                    indep_dir_seeds=args.indep_dir_seeds,
                    rollout_kernel_ops=ro_ops,
                    device=dev,
                )
                ev_res["gen"] = int(gen)
                ev_res["opp_type"] = eval_ref_label
                ev_res["opponent"] = eval_ref_label
                ev_path = eval_dir / f"{tag}_vs_{eval_ref_label}.json"
                _atomic_write_text(ev_path, json.dumps(ev_res, indent=2))
                print(
                    f"  [EVAL {tag} vs {eval_ref_label}] {ev_res['games']}g ({ev_res['games_per_sec']:.1f} g/s, {ev_res['wall_s']:.1f}s) | "
                    f"PL120={ev_res['arena_pl120']:+.2f}±{ev_res['arena_pl120_se']:.2f} "
                    f"[{ev_res['arena_pl120_ci95_lo']:+.2f}, {ev_res['arena_pl120_ci95_hi']:+.2f}] | "
                    f"pt7d={ev_res['pt7d']:+.2f} MR={ev_res['mean_rank']:.4f} "
                    f"call={ev_res['call_rate']:.3f} riichi={ev_res['riichi_rate']:.3f} "
                    f"to={ev_res.get('games_timed_out', 0)}",
                    flush=True,
                )
                if ev_res["arena_pl120"] > best_s1_pl120:
                    best_s1_pl120 = ev_res["arena_pl120"]
                    best_improved = True
                    _submit_async_save(
                        [
                            (out_dir / "actor.ema.best.safetensors", a_eval_np, eval_meta_a),
                            (out_dir / "privq.ema.best.safetensors", q_ema_np, eval_meta_q),
                        ]
                    )
            if _should_save_soup_snapshot(
                gen,
                soup_save_every=args.soup_save_every,
                soup_start_frac=args.soup_start_frac,
                target_gens=args.gens,
                ran_inline_eval=ran_inline_eval,
                preempt_requested=preempt_requested,
            ):
                tag = f"gen{gen:04d}"
                soup_actor_p = state.actor
                a_soup_np = params_to_numpy_f32(soup_actor_p)
                soup_meta_a = _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=False,
                    ema_kind="latest",
                    gen=gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    canary_hash=compute_canary_logit_hash(soup_actor_p, actor_cfg),
                    style4=latest_style4,
                    wire_version=wire_version,
                    **_actor_b2_meta,
                    **_cfg_meta_flags(actor_cfg),
                )
                _submit_async_save(
                    [(out_dir / f"actor.latest.{tag}.safetensors", a_soup_np, soup_meta_a)]
                )
                print(
                    f"  [SOUP] Queued raw endgame actor snapshot actor.latest.{tag}.safetensors",
                    flush=True,
                )

            if (
                rl_cfg.enable_edm2_ema
                and int(rl_cfg.edm2_snap_every) > 0
                and (gen % int(rl_cfg.edm2_snap_every) == 0 or gen == args.gens)
            ):
                edm2_actors_step = trainer.get_edm2_actors()
                edm2_step_blobs: list[tuple[Path, dict[str, np.ndarray], dict[str, str]]] = []
                for edm2_k, edm2_p in edm2_actors_step.items():
                    if edm2_p is None:
                        continue
                    edm2_s_meta = _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=True,
                        ema_kind=str(edm2_k),
                        gen=gen,
                        total_decisions=total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        canary_hash=compute_canary_logit_hash(edm2_p, actor_cfg),
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    )
                    if edm2_k in edm2_sigma_by_key:
                        edm2_s_meta["edm2_sigma_rel"] = f"{edm2_sigma_by_key[edm2_k]:.6g}"
                    edm2_s_meta["edm2_step"] = str(int(trainer._edm2_step))
                    edm2_step_blobs.append(
                        (
                            out_dir / f"actor.{edm2_k}.gen{gen:05d}.safetensors",
                            params_to_numpy_f32(edm2_p),
                            edm2_s_meta,
                        )
                    )
                if edm2_step_blobs:
                    _submit_async_save(edm2_step_blobs, synchronous=True)
                    pruned_edm2 = prune_edm2_step_snapshots(out_dir, int(rl_cfg.edm2_max_snaps))
                    if pruned_edm2:
                        print(
                            f"  [EDM2-SNAP] Saved gen{gen:05d} ({len(edm2_step_blobs)} tracks); "
                            f"pruned {len(pruned_edm2)} old snapshot(s) beyond max={rl_cfg.edm2_max_snaps}",
                            flush=True,
                        )

            # Periodic & milestone preemption-proof atomic saves (after eval so best_s1_pl120 is persisted!)
            if _should_flush_periodic_bundle(
                gen,
                save_every=args.save_every,
                target_gens=args.gens,
                best_improved=best_improved,
            ):
                _flush_checkpoint_bundle(gen, synchronous=(gen == args.gens or preempt_requested))
                last_saved_gen = gen

            if preempt_requested:
                if _needs_preempt_flush(
                    gen, preempt_requested=preempt_requested, last_saved_gen=last_saved_gen
                ):
                    print(
                        f"[PREEMPT] Flushing synchronous preemption-proof resume_bundle at gen={gen}...",
                        flush=True,
                    )
                    _flush_checkpoint_bundle(gen, synchronous=True)
                    last_saved_gen = gen
                else:
                    if pending_save is not None:
                        pending_save.result()
                        pending_save = None
                    print(
                        f"[PREEMPT] resume_bundle already flushed at gen={gen}; "
                        "skipping duplicate preempt flush to preserve resume_bundle.prev.",
                        flush=True,
                    )
                break
    finally:
        try:
            if xprof_active:
                with contextlib.suppress(Exception):
                    jax.block_until_ready((state.actor, state.privq))
                try:
                    jax.profiler.stop_trace()
                    print(
                        f"[XPROF] Stopped live TPU trace in finally -> {args.xprof_dir}", flush=True
                    )
                finally:
                    xprof_active = False
            if pending_save is not None:
                pending_save.result()
        finally:
            try:
                save_executor.shutdown(wait=True)
            finally:
                atexit.unregister(trainer.close)
                trainer.close()


if __name__ == "__main__":
    main()
