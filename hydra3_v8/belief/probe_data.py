"""Belief probe data extraction, buffering, and checkpoint serialization helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8.belief.probe_model import FORBIDDEN_EVAL_SEEDS, ParamsDict


def validate_probe_seeds(train_seed: int, val_seed: int, ood_seed: int | None = None) -> None:
    """Reject canonical eval seeds (81000/91000) and identical train/val seeds."""
    for nm, v in (("train_seed", train_seed), ("val_seed", val_seed), ("ood_seed", ood_seed)):
        if v is not None and int(v) in FORBIDDEN_EVAL_SEEDS:
            raise ValueError(f"{nm}={v} forbidden (81000/91000 reserved for canonical eval)")
    if int(train_seed) == int(val_seed):
        raise ValueError(f"train_seed and val_seed must differ (both {train_seed})")


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Atomically write sorted JSON with fsync + rename so readers never observe partial files."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    try:
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def extract_opp_meld_and_riichi_np(tok_pub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract `[B, 3]` int32 `opp_meld_counts` (0..4) and `[B, 3]` bool `opp_riichi`."""
    tok, sl = np.asarray(tok_pub), rt.TOK_OPP_SEAT_SLICE
    w_tok = int(tok.shape[-1])
    mc = rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_MELD_COUNT_V71])
    if w_tok > rt.TOK_SEAT_COL_OPEN_MELD_COUNT:
        mc = np.maximum(mc, rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_OPEN_MELD_COUNT]))
    rii = rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_RIICHI_V71]) > 0.5
    if w_tok > rt.TOK_SEAT_COL_RIICHI:
        mc = np.maximum(mc, rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_MELD_COUNT]))
        rii = rii | (rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_RIICHI]) > 0.5)
    return np.clip(np.rint(mc * 4.0), 0, 4).astype(np.int32), np.asarray(rii, np.bool_)


def hash_non_belief_params(params: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over all sorted non-`belief.*` parameter arrays."""
    h = hashlib.sha256()
    for k in sorted(params):
        if not k.startswith(("belief.", "_")):
            v = params[k]
            a = np.ascontiguousarray(
                jax.device_get(v) if isinstance(v, jax.Array) else v, np.float32
            )
            h.update(k.encode("utf-8") + str(a.shape).encode("ascii") + a.tobytes())
    return h.hexdigest()


def _write_safetensors_atomic(
    path: Path, tensors: Mapping[str, np.ndarray], meta: Mapping[str, str], cfg: Any
) -> None:
    try:
        from hydra3_tpu.safetensors_io import save_safetensors_params

        save_safetensors_params(
            path, {k: jnp.asarray(v) for k, v in tensors.items()}, metadata=dict(meta), cfg=cfg
        )
    except ImportError:
        hdr: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in meta.items()}}
        chunks: list[bytes] = []
        off = 0
        for k in sorted(tensors):
            arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
            raw = arr.tobytes()
            hdr[k] = {
                "dtype": "F32",
                "shape": list(arr.shape),
                "data_offsets": [off, off + len(raw)],
            }
            chunks.append(raw)
            off += len(raw)
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        with open(tmp, "wb") as fh:
            fh.write(struct.pack("<Q", len(hb)) + hb)
            fh.writelines(chunks)
        os.replace(tmp, path)


def read_safetensors_meta_and_tensors(
    path: str | Path,
) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Read safetensors `__metadata__` and F32 tensors (uses `safetensors` lib when present)."""
    try:
        from safetensors import safe_open as st_open

        with st_open(str(path), framework="numpy") as f:
            ks = list(f.keys())
            return dict(f.metadata() or {}), {k: np.ascontiguousarray(f.get_tensor(k)) for k in ks}
    except ImportError:
        raw = Path(path).read_bytes()
        n = int(struct.unpack("<Q", raw[:8])[0])
        hdr = json.loads(raw[8 : 8 + n].decode("utf-8"))
        meta = dict(hdr.pop("__metadata__", {}))
        pay = memoryview(raw)[8 + n :]
        out = {}
        for k, info in hdr.items():
            s, e = info["data_offsets"]
            out[k] = np.frombuffer(pay[s:e], dtype=np.float32).reshape(info["shape"]).copy()
        return meta, out


def save_probe_checkpoints(
    actor_params: Mapping[str, Any],
    cfg: Any,
    base_meta: Mapping[str, str],
    trunk_sha: str,
    arm2_b: ParamsDict,
    arm3_b: ParamsDict,
    out_dir: str | Path,
    *,
    bce_wait_pos_weight: float = 4.0,
) -> tuple[Path, Path]:
    """Assert 100% bit-exact frozen trunk SHA-256 and write Arm 2/3 safetensors checkpoints."""
    base_np = {
        k: np.ascontiguousarray(jax.device_get(v) if isinstance(v, jax.Array) else v, np.float32)
        for k, v in actor_params.items()
        if not k.startswith("_")
    }
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    res: list[Path] = []
    specs = (
        ("belief_bce.safetensors", arm2_b, "bce", f"{float(bce_wait_pos_weight):.1f}"),
        ("belief_nwm.safetensors", arm3_b, "norm_wait_mass", "1.0"),
    )
    for fn, bp, mode, pw_s in specs:
        bp_np = {k: np.ascontiguousarray(jax.device_get(v), np.float32) for k, v in bp.items()}
        merged = {**base_np, **bp_np}
        if (sha := hash_non_belief_params(merged)) != trunk_sha:
            raise RuntimeError(f"Trunk mutated for {fn}: {trunk_sha} != {sha}")
        meta = dict(base_meta)
        meta.update(b2_mode=mode, b2_pos_weight=pw_s, b2_danger_pos_weight="1.0", trunk_sha256=sha)
        dst = out_p / fn
        _write_safetensors_atomic(dst, merged, meta, cfg)
        res.append(dst)
    return res[0], res[1]


def save_tier_probe_checkpoint(
    actor_params: Mapping[str, Any],
    cfg: Any,
    base_meta: Mapping[str, str],
    trunk_sha: str,
    arm3_b: ParamsDict,
    arm4_tier: ParamsDict,
    out_dir: str | Path,
) -> Path:
    """Assert bit-exact frozen trunk SHA-256 and write `belief_nwm_tier.safetensors`."""
    base_np = {
        k: np.ascontiguousarray(jax.device_get(v) if isinstance(v, jax.Array) else v, np.float32)
        for k, v in actor_params.items()
        if not k.startswith("_")
    }
    arm3_np = {k: np.ascontiguousarray(jax.device_get(v), np.float32) for k, v in arm3_b.items()}
    tier_np = {k: np.ascontiguousarray(jax.device_get(v), np.float32) for k, v in arm4_tier.items()}
    merged = {**base_np, **arm3_np, **tier_np}
    if (sha := hash_non_belief_params(merged)) != trunk_sha:
        raise RuntimeError(f"Trunk mutated for belief_nwm_tier.safetensors: {trunk_sha} != {sha}")
    meta = dict(base_meta)
    meta.update(
        b2_mode="norm_wait_mass",
        b2_pos_weight="1.0",
        b2_danger_pos_weight="1.0",
        b2_tier_mode="anchored_3x34x4",
        trunk_sha256=sha,
    )
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / "belief_nwm_tier.safetensors"
    _write_safetensors_atomic(dst, merged, meta, cfg)
    return dst


def build_persistent_lane_policy_table(batch_size: int, num_opps: int) -> np.ndarray:
    """Build fixed `[B, 4]` int32 seat->policy map (0=Hero, 1..M=opp); never rotates mid-kyoku."""
    b_i, m_i = int(batch_size), int(num_opps)
    tbl = np.zeros((b_i, 4), np.int32)
    if m_i <= 0:
        return tbl
    half = b_i // 2
    for g in range(b_i):
        hs, bo = g & 3, (g // 4) % m_i
        for o in range(3):
            tbl[g, (hs + 1 + o) & 3] = 1 + (bo if g < half else ((bo + o) % m_i))
    return tbl


class _BatchBuf:
    def __init__(self, bs: int) -> None:
        self.bs, self.n, self.buf = int(bs), 0, {}

    def push(self, rec: Mapping[str, np.ndarray]) -> None:
        mc, rii = extract_opp_meld_and_riichi_np(rec["tok_pub"])
        for k, a in (*rec.items(), ("opp_meld_counts", mc), ("opp_riichi", rii)):
            self.buf.setdefault(k, []).append(a)
        self.n += int(rec["tok_pub"].shape[0])

    def pop(self, pad: bool = False) -> dict[str, np.ndarray] | None:
        if self.n < self.bs and not (pad and self.n > 0):
            return None
        tk, out, rem = min(self.n, self.bs), {}, {}
        for k, ps in self.buf.items():
            c = np.concatenate(ps, axis=0)
            pw = ((0, self.bs - tk),) + ((0, 0),) * (c.ndim - 1)
            out[k] = np.ascontiguousarray(c[:tk] if tk == self.bs else np.pad(c[:tk], pw))
            if c.shape[0] > tk:
                rem[k] = [c[tk:]]
        self.buf, self.n = rem, self.n - tk
        out["hero_mask"] = np.arange(self.bs) < tk
        return out
