"""Filesystem, seed, atomic-write, and CLI timing helpers for v7.2 RL training."""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path

from hydra3_tpu.safetensors_io import get_git_sha

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _resolve_git_sha() -> str:
    """Resolve short git SHA via HYDRA3_GIT_SHA, safetensors_io.get_git_sha, or git rev-parse."""
    env_sha = os.environ.get("HYDRA3_GIT_SHA", "").strip()
    if env_sha and env_sha.lower() != "unknown":
        return env_sha
    sha = get_git_sha()
    if sha and sha.lower() != "unknown":
        return sha
    for cwd_cand in (_REPO_ROOT, Path.cwd()):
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
    gen: int,
    *,
    save_every: int,
    target_gens: int,
    best_improved: bool,
    pin_resume_gens: frozenset[int] = frozenset(),
) -> bool:
    """Return True when periodic or milestone checkpoint bundle flush should run at `gen`."""
    return (
        (save_every > 0 and gen % save_every == 0)
        or gen == target_gens
        or best_improved
        or (gen in pin_resume_gens)
    )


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


def parse_pin_resume_gens(spec: str) -> frozenset[int]:
    """Parse comma-separated positive generation integers from `--pin-resume-gens`."""
    s = str(spec or "").strip()
    if not s:
        return frozenset()
    vals: set[int] = set()
    for raw_tok in s.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        try:
            g = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"--pin-resume-gens must be comma-separated positive ints, got {spec!r}"
            ) from exc
        if g <= 0:
            raise ValueError(f"--pin-resume-gens entries must be > 0, got {g} in {spec!r}")
        vals.add(g)
    return frozenset(vals)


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
