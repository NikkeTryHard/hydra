"""Offline WSM checkpoint merging (arXiv:2507.17634v2 Thm 3.1) and weight-space geometry tool.

Pure NumPy + safetensors (zero JAX/GPU/TPU dependency). Performs exact FP64 convex merges across
`uniform`, `one_minus_sqrt`, `cosine`, `ema`, and `custom` schedules with exact dtype preservation.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import struct
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

try:
    import ml_dtypes as _ml_dtypes
except ImportError:
    _ml_dtypes = None

WSM_MODES = ("uniform", "one_minus_sqrt", "cosine", "ema", "custom")
COMPAT_METADATA_KEYS = (
    "arch",
    "wire_version",
    "max_events",
    "readout_mode",
    "enable_s3_equiv",
    "directed_graph_bias",
    "retro_event_pool",
    "wire_features_v2",
    "privq_factorization_a",
    "rec_core_start",
    "rec_core_len",
    "rec_loops",
    "untie_loop_norms",
    "attnres_max_sources",
    "pin_prelude_attnres",
    "enable_scorer_pre_rmsnorm",
    "scorer_fp32_head",
)
_COMPAT_BOOL_KEYS = frozenset({"enable_scorer_pre_rmsnorm", "scorer_fp32_head"})
_ST_DTYPES = {"F64": ("<f8", 8), "F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": ("<u2", 2)}
_GEN_RE = re.compile(r"(?:^|[._/\-])gen[_-]?(\d+)(?=[._/\-]|$)", re.IGNORECASE)
_NAT_RE = re.compile(r"(\d+)")


def _norm_compat_meta_val(key: str, val: str | None) -> str | None:
    """Normalize boolean scorer metadata keys to match `swa_utils._norm_swa_compat_meta`."""
    if key not in _COMPAT_BOOL_KEYS:
        return val
    raw = "" if val is None else str(val).strip().lower()
    if raw in ("", "0", "false", "no"):
        return "false"
    if raw in ("1", "true", "yes"):
        return "true"
    return raw


def _read_exact(fh: Any, n: int, path: Path) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF in {path}: expected {n} bytes, got {len(buf)}")
    return buf


def _f64_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round FP64 array to little-endian BF16 bit patterns (`<u2`) with safe NaN masking."""
    if _ml_dtypes is not None:
        return np.ascontiguousarray(arr, dtype=_ml_dtypes.bfloat16).view("<u2")
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rnd = (
        (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    ).astype("<u2")
    return np.ascontiguousarray(np.where(is_nan, np.uint16(0x7FC0), rnd), dtype="<u2")


class _StView(NamedTuple):
    path: Path
    fh: Any
    meta: dict[str, str]
    base: int
    specs: dict[str, tuple[str, tuple[int, ...], int, int]]

    def read_f64(self, key: str) -> np.ndarray:
        dt, sh, lo, hi = self.specs[key]
        self.fh.seek(self.base + lo)
        raw = np.frombuffer(
            _read_exact(self.fh, hi - lo, self.path), dtype=_ST_DTYPES[dt][0]
        ).reshape(sh)
        out = (
            (raw.astype("<u4") << 16).view("<f4").astype(np.float64)
            if dt == "BF16"
            else raw.astype(np.float64, copy=False)
        )
        if not bool(np.all(np.isfinite(out))):
            raise ValueError(f"Non-finite values in {self.path} tensor {key!r}")
        return np.ascontiguousarray(out, dtype=np.float64)


@contextmanager
def _open_safetensors(path: Path) -> Iterator[_StView]:
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if size < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (hlen,) = struct.unpack("<Q", _read_exact(fh, 8, path))
        if not (0 < hlen <= 100_000_000 and 8 + hlen <= size):
            raise ValueError(f"Invalid safetensors header length {hlen} in {path}")
        hdr = json.loads(_read_exact(fh, hlen, path).decode("utf-8"))
        if not isinstance(hdr, dict):
            raise TypeError(f"Safetensors header must be a JSON object: {path}")
        meta: dict[str, str] = {}
        if "__metadata__" in hdr:
            rm = hdr.pop("__metadata__")
            if not isinstance(rm, dict):
                raise TypeError(f"Safetensors __metadata__ must be a JSON object: {path}")
            meta = {str(k): str(v) for k, v in rm.items()}
        base, dsize = 8 + hlen, size - 8 - hlen
        specs: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        for key, info in hdr.items():
            if not isinstance(info, dict):
                raise TypeError(f"Malformed tensor entry {key!r} in {path}")
            dt, raw_sh, offs = str(info["dtype"]), info["shape"], info["data_offsets"]
            if dt not in _ST_DTYPES:
                raise ValueError(f"Unsupported dtype {dt!r} for {key!r} in {path}")
            if not isinstance(raw_sh, list):
                raise TypeError(f"Malformed shape for {key!r} in {path}")
            sh = tuple(int(d) for d in raw_sh)
            if any(d < 0 for d in sh):
                raise ValueError(f"Negative shape dimension in {key!r} ({sh}): {path}")
            if not isinstance(offs, list) or len(offs) != 2:
                raise ValueError(f"Invalid data_offsets for {key!r} in {path}")
            lo, hi = int(offs[0]), int(offs[1])
            if not (0 <= lo <= hi <= dsize and hi - lo == math.prod(sh) * _ST_DTYPES[dt][1]):
                raise ValueError(f"Invalid data_offsets {[lo, hi]} for {key!r} in {path}")
            specs[str(key)] = (dt, sh, lo, hi)
        yield _StView(path, fh, meta, base, specs)


def save_safetensors_atomic(
    path: str | Path,
    tensors_f64: dict[str, np.ndarray],
    dtypes: dict[str, str],
    metadata: dict[str, str],
) -> None:
    """Atomically write 8-byte-aligned exact-dtype safetensors (`*.tmp.<pid>` + `fsync` + replace)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    payloads, off = [], 0
    ordered_keys = sorted(tensors_f64, key=lambda k: (-_ST_DTYPES[dtypes[k]][1], k))
    for key in ordered_keys:
        arr, dt = tensors_f64[key], dtypes[key]
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in tensor {key!r} before {dt} cast")
        if dt == "BF16":
            u16 = _f64_to_bf16_u16(arr)
            chk, raw = (u16.astype("<u4") << 16).view("<f4"), u16.tobytes()
        else:
            chk = np.ascontiguousarray(arr, dtype=_ST_DTYPES[dt][0])
            raw = chk.tobytes()
        if not bool(np.all(np.isfinite(chk))):
            raise ValueError(f"Merged {dt} tensor {key!r} overflowed to non-finite value")
        payloads.append(raw)
        header[key] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hdr_b = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_b += b" " * ((-len(hdr_b)) % 8)
    tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_b)) + hdr_b)
            fh.writelines(payloads)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out)
        with suppress(OSError):
            dfd = os.open(str(out.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
    except BaseException:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def extract_gen_from_path(path: str | Path) -> int | None:
    r"""Extract numeric generation token from `gen(\d+)` in filename, or `None` if absent."""
    m = _GEN_RE.search(Path(path).name)
    return int(m.group(1)) if m is not None else None


def resolve_checkpoints(
    *,
    ckpt_glob: str | None = None,
    ckpts: Sequence[str | Path] | None = None,
    last_n: int | None = None,
) -> list[Path]:
    """Resolve chronologically ordered unique checkpoint paths from `--ckpt-glob` or `--ckpts`."""
    if bool(ckpt_glob) == bool(ckpts):
        raise ValueError("Specify exactly one of ckpt_glob or ckpts")
    if ckpt_glob:
        found = {Path(p) for p in glob.glob(ckpt_glob, recursive=True) if Path(p).is_file()}

        def _sk(p: Path) -> tuple[int, Any, str]:
            g = extract_gen_from_path(p)
            if g is not None:
                return (0, g, str(p))
            return (
                1,
                [(0, int(t)) if t.isdigit() else (1, t) for t in _NAT_RE.split(p.name)],
                str(p),
            )

        paths = sorted(found, key=_sk)
    else:
        paths = [Path(p) for p in (ckpts or ())]
    if last_n is not None and last_n < 2:
        raise ValueError(f"last_n must be >= 2, got {last_n}")
    paths = paths[-last_n:] if last_n is not None else paths
    if len(paths) < 2:
        raise ValueError(f"Need at least 2 checkpoints to merge, got {len(paths)}")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Duplicate checkpoint paths detected")
    return paths


def cumulative_update_weights(weights: np.ndarray) -> np.ndarray:
    """Return Thm 3.1 effective update weights W_i = sum_{j=i..K-1} c_j in FP64."""
    return np.cumsum(np.asarray(weights, dtype=np.float64)[::-1], dtype=np.float64)[::-1]


def compute_wsm_weights(
    k: int,
    mode: str,
    *,
    gens: Sequence[float] | None = None,
    ema_beta: float | None = None,
    ema_half_life: float | None = None,
    custom_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute exact FP64 WSM merging weights c_0..c_{K-1} summing to 1.0 (c_j >= 0)."""
    if k < 2 or mode not in WSM_MODES:
        raise ValueError(f"Invalid WSM parameters: k={k} (need >= 2), mode={mode!r}")
    g = np.asarray(gens, dtype=np.float64) if gens is not None else None
    if g is not None and (
        len(g) != k or not (bool(np.all(np.isfinite(g))) and bool(np.all(np.diff(g) > 0.0)))
    ):
        raise ValueError(f"Expected {k} finite strictly increasing generations, got {gens}")
    if mode in ("uniform", "one_minus_sqrt", "cosine"):
        diffs = np.diff(g) if g is not None else None
        if diffs is None or bool(np.allclose(diffs, diffs[0], rtol=1e-12, atol=0.0)):
            u = np.linspace(0.0, 1.0, k + 1, dtype=np.float64)
            decay = (
                1.0 - u
                if mode == "uniform"
                else (
                    1.0 - np.sqrt(u)
                    if mode == "one_minus_sqrt"
                    else 0.5 * (1.0 + np.cos(math.pi * u))
                )
            )
            decay[0], decay[-1] = 1.0, 0.0
        else:
            assert g is not None
            t = (g - g[0]) / float(g[-1] - g[0])
            t[0], t[-1] = 0.0, 1.0
            t0, t1 = t[:-1], t[1:]
            if mode == "uniform":
                w_int = 1.0 - 0.5 * (t0 + t1)
            elif mode == "one_minus_sqrt":
                a, b = np.sqrt(t1), np.sqrt(t0)
                w_int = 1.0 - (2.0 / 3.0) * (a * a + a * b + b * b) / (a + b)
            else:
                h = 0.5 * (t1 - t0)
                s = 0.5 * ((1.0 - t0) + (1.0 - t1))
                ph = math.pi * h
                oms = np.where(
                    ph < 1e-2,
                    ph**2 / 6.0 - ph**4 / 120.0 + ph**6 / 5040.0,
                    1.0 - np.sinc(h),
                )
                w_int = 0.5 * oms + np.square(np.sin(0.5 * math.pi * s)) * (1.0 - oms)
            decay = np.concatenate(([1.0], w_int, [0.0]))
        raw = decay[:-1] - decay[1:]
    elif mode == "ema":
        if ema_beta is not None and ema_half_life is not None:
            raise ValueError("Specify at most one of ema_beta or ema_half_life")
        if ema_half_life is not None:
            if not (math.isfinite(ema_half_life) and ema_half_life > 0.0):
                raise ValueError(f"ema_half_life must be finite and > 0, got {ema_half_life}")
            t = g if g is not None else np.arange(k, dtype=np.float64)
            raw = np.exp2(-(t[-1] - t) / float(ema_half_life))
        else:
            beta = 0.85 if ema_beta is None else float(ema_beta)
            if not (math.isfinite(beta) and 0.0 < beta < 1.0):
                raise ValueError(f"ema_beta must be in (0, 1), got {beta}")
            if g is not None:
                step_unit = float(g[-1] - g[0]) / float(k - 1)
                ages = (g[-1] - g) / step_unit
            else:
                ages = np.arange(k - 1, -1, -1, dtype=np.float64)
            raw = np.power(beta, ages)
    else:
        if custom_weights is None or len(custom_weights) != k:
            raise ValueError(f"custom mode requires exactly {k} weights")
        raw = np.asarray(custom_weights, dtype=np.float64)
        if not bool(np.all(np.isfinite(raw))) or bool(np.any(raw < 0.0)):
            raise ValueError("custom weights must be finite and non-negative")
    total = float(np.sum(raw, dtype=np.float64))
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError("Weight sum must be positive and finite")
    w = np.maximum(raw, 0.0) / total
    return w / float(np.sum(w, dtype=np.float64))


def classify_layer_group(key: str) -> str:
    """Group Hydra3 parameter key into canonical architecture telemetry buckets."""
    if key in ("scorer.w_out", "scorer.b_out") or key.startswith("readout."):
        return "readout_w_out"
    pfx = key.split(".", 1)[0]
    if pfx in ("layers", "attnres", "rec", "final_norm"):
        return "transformer"
    return pfx if pfx in ("stem", "event_gru", "scorer", "critic", "belief") else "other"


def _rel_norms(sq: np.ndarray, denoms: np.ndarray | float) -> list[float]:
    arr = np.sqrt(np.maximum(sq, 0.0))
    den = np.full_like(arr, denoms) if isinstance(denoms, float) else denoms
    return np.where(den > 0.0, arr / np.where(den > 0.0, den, 1.0), 0.0).tolist()


def merge_checkpoints(
    paths: Sequence[str | Path],
    *,
    mode: str = "one_minus_sqrt",
    output_path: str | Path | None = None,
    stats_only: bool = False,
    ema_beta: float | None = None,
    ema_half_life: float | None = None,
    custom_weights: Sequence[float] | None = None,
    ignore_gen_spacing: bool = False,
) -> dict[str, Any]:
    """Validate, merge (unless `stats_only`), and compute geometry/plasticity telemetry."""
    plist = [Path(p) for p in paths]
    if len(plist) < 2 or (not stats_only and output_path is None):
        raise ValueError("Need >= 2 checkpoints and output_path (unless stats_only=True)")
    if len({p.resolve() for p in plist}) != len(plist):
        raise ValueError("Duplicate checkpoint paths detected")
    with ExitStack() as stack:
        readers = [stack.enter_context(_open_safetensors(p)) for p in plist]
        ref, ref_keys, k = readers[0], set(readers[0].specs), len(readers)
        for r in readers[1:]:
            if set(r.specs) != ref_keys:
                raise ValueError(f"Tensor key mismatch: {ref.path.name} vs {r.path.name}")
            for f in COMPAT_METADATA_KEYS:
                if _norm_compat_meta_val(f, ref.meta.get(f)) != _norm_compat_meta_val(
                    f, r.meta.get(f)
                ):
                    raise ValueError(
                        f"Metadata {f!r} mismatch: {ref.meta.get(f)!r} vs {r.meta.get(f)!r}"
                    )
            for key, s0 in ref.specs.items():
                if r.specs[key][:2] != s0[:2]:
                    raise ValueError(f"Spec mismatch for {key!r}: {s0[:2]} vs {r.specs[key][:2]}")
        keys = sorted(ref_keys)
        g_opt: list[int | None] = []
        for r in readers:
            g, mg = extract_gen_from_path(r.path), r.meta.get("gen", "")
            g_opt.append(g if g is not None else (int(mg) if mg.isdigit() else None))
        gens = [g for g in g_opt if g is not None] if all(g is not None for g in g_opt) else None
        if gens is not None and not all(gens[i] < gens[i + 1] for i in range(k - 1)):
            if not ignore_gen_spacing:
                raise ValueError(f"Checkpoint generations must be strictly increasing, got {gens}")
            gens = None
        weights = compute_wsm_weights(
            k,
            mode,
            gens=None if ignore_gen_spacing else gens,
            ema_beta=ema_beta,
            ema_half_life=ema_half_life,
            custom_weights=custom_weights,
        )
        gram, dm_tot, grp_acc, merged = np.zeros((k, k)), np.zeros(k), {}, {}
        dtypes = {key: ref.specs[key][0] for key in keys}
        for key in keys:
            n_el = math.prod(shape := ref.specs[key][1])
            mat = np.stack([r.read_f64(key).reshape(-1) for r in readers], axis=0)
            avg = np.tensordot(weights, mat, axes=([0], [0])) if n_el else np.zeros(0)
            if not stats_only:
                merged[key] = avg.reshape(shape)
            gk, msq = mat @ mat.T, float(np.dot(avg, avg))
            d0q, dsq = np.sum((mat - mat[0:1]) ** 2, 1), np.sum((mat[1:] - mat[:-1]) ** 2, 1)
            gram += gk
            dm_tot += np.sum((mat - avg[None]) ** 2, 1)
            grp = classify_layer_group(key)
            s = grp_acc.setdefault(grp, [0, 0, np.zeros(k), 0.0, np.zeros(k), np.zeros(k - 1), 0.0])
            s[0], s[1], s[3], s[6] = s[0] + 1, s[1] + n_el, s[3] + float(gk[0, k - 1]), s[6] + msq
            s[2], s[4], s[5] = s[2] + np.diag(gk), s[4] + d0q, s[5] + dsq
        latest_meta = dict(readers[-1].meta)

    d0_tot = sum((s[4] for s in grp_acc.values()), np.zeros(k))
    ds_tot = sum((s[5] for s in grp_acc.values()), np.zeros(k - 1))
    m_tot = sum(float(s[6]) for s in grp_acc.values())
    total_params = sum(int(s[1]) for s in grp_acc.values())
    norms = np.sqrt(np.maximum(np.diag(gram), 0.0))
    den = np.outer(norms, norms)
    cos = np.where(den > 0.0, np.clip(gram / np.where(den > 0.0, den, 1.0), -1.0, 1.0), 0.0)
    np.fill_diagonal(cos, np.where(norms > 0.0, 1.0, 0.0))
    names = [p.name for p in plist]
    sources = names if len(set(names)) == len(names) else [str(p) for p in plist]
    if not stats_only and output_path is not None:
        meta_out = {
            km: vm for km, vm in latest_meta.items() if km not in ("canary_logit_hash", "style4")
        }
        if "style4" in latest_meta:
            meta_out["wsm_latest_style4"] = latest_meta["style4"]
        meta_out["wsm_mode"], meta_out["wsm_num_ckpts"] = mode, str(k)
        meta_out["wsm_weights_json"] = json.dumps(weights.tolist(), separators=(",", ":"))
        meta_out["wsm_sources_json"] = json.dumps(sources, separators=(",", ":"))
        save_safetensors_atomic(output_path, merged, dtypes, meta_out)

    layer_groups: dict[str, dict[str, Any]] = {}
    for grp, (nt, np_, l2q, dot0l, d0s, dss, msq) in sorted(grp_acc.items()):
        gn = np.sqrt(np.maximum(l2q, 0.0))
        g0, gl = float(gn[0]), float(gn[-1])
        layer_groups[grp] = {
            "num_tensors": int(nt),
            "num_params": int(np_),
            "l2_norms": gn.tolist(),
            "merged_l2_norm": math.sqrt(max(msq, 0.0)),
            "l2_norm_ratio_last_vs_first": float(gl / g0) if g0 > 0.0 else 0.0,
            "rel_l2_from_first": _rel_norms(d0s, g0),
            "rel_l2_step": _rel_norms(dss, gn[:-1]),
            "cos_first_last": float(np.clip(dot0l / (g0 * gl), -1.0, 1.0))
            if (g0 * gl) > 0.0
            else 0.0,
        }
    off_diag = [float(cos[i, j]) for i in range(k) for j in range(i + 1, k)]
    return {
        "mode": mode,
        "stats_only": bool(stats_only),
        "output": None if stats_only or output_path is None else str(output_path),
        "num_ckpts": k,
        "num_tensors": len(keys),
        "total_params": total_params,
        "sources": sources,
        "generations": gens,
        "weights": weights.tolist(),
        "cumulative_update_weights": cumulative_update_weights(weights).tolist(),
        "l2_norms": norms.tolist(),
        "merged_l2_norm": math.sqrt(max(m_tot, 0.0)),
        "pairwise_cosine": cos.tolist(),
        "min_pairwise_cosine": min(off_diag) if off_diag else 1.0,
        "rel_l2_from_first": _rel_norms(d0_tot, float(norms[0])),
        "rel_l2_step": _rel_norms(ds_tot, norms[:-1]),
        "rel_l2_merged_to_each": _rel_norms(dm_tot, norms),
        "layer_groups": layer_groups,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline WSM checkpoint merge & geometry analyzer.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt-glob", help=r"Glob pattern auto-sorted by numeric gen(\d+).")
    src.add_argument("--ckpts", help="Comma-separated chronological checkpoint paths.")
    p.add_argument("-o", "--output", dest="output_path", help="Output merged safetensors path.")
    p.add_argument("--last-n", type=int, help="Trailing window size N >= 2.")
    p.add_argument("--stats-only", action="store_true", help="Geometry telemetry only.")
    p.add_argument("--json-out", help="Optional JSON report output path.")
    p.add_argument("--mode", choices=WSM_MODES, default="one_minus_sqrt")
    p.add_argument("--ema-beta", type=float, help="EMA decay factor in (0, 1).")
    p.add_argument("--ema-half-life", type=float, help="EMA half-life (> 0).")
    p.add_argument("--custom-weights", help="Comma-separated non-negative weights.")
    p.add_argument("--ignore-gen-spacing", action="store_true", help="Force u_j = j/K.")
    a = p.parse_args(argv)
    ckpts = [s.strip() for s in a.ckpts.split(",") if s.strip()] if a.ckpts else None
    cw = [float(s) for s in a.custom_weights.split(",") if s.strip()] if a.custom_weights else None
    paths = resolve_checkpoints(ckpt_glob=a.ckpt_glob, ckpts=ckpts, last_n=a.last_n)
    skip = {"ckpt_glob", "ckpts", "last_n", "json_out", "custom_weights"}
    opts = {k: v for k, v in vars(a).items() if k not in skip}
    payload = json.dumps(merge_checkpoints(paths, custom_weights=cw, **opts), indent=2)
    if a.json_out:
        out_p = Path(a.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
