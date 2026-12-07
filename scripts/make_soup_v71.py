#!/usr/bin/env python3
"""8-checkpoint FP32 SWA / trajectory soup builder for Hydra3 v7.1 checkpoints.

Pure Python stdlib + NumPy standalone safetensors reader/writer (zero PyTorch or
safetensors package dependency) so it runs identically in pixi and Colab G4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_V71 = "hydra3.policy.v71"
ARCH_VERSION_V71 = "v7.1"
WIRE_VERSION_V71 = "4"

MODEL_CONFIG_KEYS: tuple[str, ...] = (
    "width",
    "depth",
    "heads",
    "ff",
    "token_width",
    "num_actions",
    "critic_classes",
    "pma_seeds",
    "hl_gauss_bins",
    "belief_rank",
    "enable_belief_heads",
    "is_priv_critic",
)
OPTIONAL_CONFIG_KEYS: tuple[str, ...] = (
    "b3_outcome_classes",
    "priv_feat_dim",
    "logit_softcap",
    "rms_eps",
)
OPT_TENSOR_PREFIXES: tuple[str, ...] = ("opt.m.", "opt.v.")


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], int]:
    """Read and validate safetensors JSON header without loading tensor payloads."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path}: truncated safetensors file ({file_size} bytes)")
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(
                f"{path}: invalid safetensors header length {header_len} (file size {file_size})"
            )
        raw_header = fh.read(header_len)

    header = json.loads(raw_header.decode("utf-8"))
    if not isinstance(header, dict):
        raise TypeError(f"{path}: safetensors header is not a JSON object")

    raw_meta = header.pop("__metadata__", {})
    if raw_meta is None:
        raw_meta = {}
    if not isinstance(raw_meta, dict):
        raise TypeError(f"{path}: __metadata__ is not a JSON object")
    metadata = {str(k): str(v) for k, v in raw_meta.items()}

    data_base = 8 + header_len
    data_size = file_size - data_base
    tensors_info: dict[str, dict[str, Any]] = {}
    for name, info in header.items():
        if not isinstance(info, dict):
            raise TypeError(f"{path}: tensor entry '{name}' is not an object")
        offsets = info.get("data_offsets")
        shape = info.get("shape")
        dtype = info.get("dtype")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not isinstance(offsets, list)
            or len(offsets) != 2
        ):
            raise ValueError(f"{path}: malformed tensor header for '{name}'")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > data_size:
            raise ValueError(
                f"{path}: out-of-bounds data_offsets [{start}, {end}] for '{name}' "
                f"(payload size {data_size})"
            )
        tensors_info[str(name)] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [start, end],
        }
    return tensors_info, metadata, data_base


def read_tensor_f32(
    fh: Any,
    data_base: int,
    info: dict[str, Any],
    name: str,
    path: Path,
) -> np.ndarray:
    """Read a single FP32 tensor from an open safetensors file handle."""
    if info["dtype"] != "F32":
        raise ValueError(f"{path}: tensor '{name}' has dtype {info['dtype']}, expected F32")
    shape = tuple(int(d) for d in info["shape"])
    numel = math.prod(shape) if shape else 1
    start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    expected_bytes = numel * 4
    if end - start != expected_bytes:
        raise ValueError(
            f"{path}: tensor '{name}' byte size {end - start} != expected {expected_bytes}"
        )
    fh.seek(data_base + start)
    buf = fh.read(expected_bytes)
    if len(buf) != expected_bytes:
        raise ValueError(f"{path}: short read on tensor '{name}'")
    return np.frombuffer(buf, dtype=np.dtype("<f4")).reshape(shape)


def write_safetensors_atomic(
    path: Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    """Crash-safely write an FP32 safetensors file via temp file + fsync + os.replace."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    ordered_names = sorted(tensors)
    chunks: list[bytes] = []
    offset = 0
    for name in ordered_names:
        arr = np.ascontiguousarray(tensors[name], dtype=np.dtype("<f4"))
        raw = arr.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for chunk in chunks:
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _canon_meta_val(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.9g}"
    s = str(val).strip()
    low = s.lower()
    if low in ("true", "false"):
        return low
    return s


def _extract_model_config(metadata: dict[str, str], path: Path) -> dict[str, str]:
    cfg_json: dict[str, Any] = {}
    if raw_cfg := metadata.get("config"):
        parsed = json.loads(raw_cfg)
        if not isinstance(parsed, dict):
            raise TypeError(f"{path}: metadata 'config' must be a JSON object")
        cfg_json = parsed

    extracted: dict[str, str] = {}
    for key in MODEL_CONFIG_KEYS:
        in_flat = key in metadata and metadata[key] != ""
        in_json = key in cfg_json
        if not in_flat and not in_json:
            raise ValueError(f"{path}: missing required model config key '{key}'")
        v_flat = _canon_meta_val(metadata[key]) if in_flat else None
        v_json = _canon_meta_val(cfg_json[key]) if in_json else None
        if v_flat is not None and v_json is not None and v_flat != v_json:
            raise ValueError(
                f"{path}: metadata key '{key}' disagrees between flat ({v_flat}) "
                f"and config JSON ({v_json})"
            )
        extracted[key] = v_flat if v_flat is not None else str(v_json)

    for key in OPTIONAL_CONFIG_KEYS:
        in_flat = key in metadata and metadata[key] != ""
        in_json = key in cfg_json
        if not in_flat and not in_json:
            continue
        v_flat = _canon_meta_val(metadata[key]) if in_flat else None
        v_json = _canon_meta_val(cfg_json[key]) if in_json else None
        if v_flat is not None and v_json is not None and v_flat != v_json:
            raise ValueError(
                f"{path}: optional config key '{key}' disagrees between flat ({v_flat}) "
                f"and config JSON ({v_json})"
            )
        extracted[key] = v_flat if v_flat is not None else str(v_json)
    return extracted


def _extract_opt_step(metadata: dict[str, str]) -> int:
    if raw := metadata.get("opt_step"):
        return int(raw)
    if (raw_opt := metadata.get("opt")) and raw_opt != "null":
        parsed = json.loads(raw_opt)
        if isinstance(parsed, dict) and "step" in parsed:
            return int(parsed["step"])
    return 0


def _verify_v71_metadata(metadata: dict[str, str], path: Path) -> dict[str, str]:
    fmt = metadata.get("format")
    if fmt != FORMAT_V71:
        raise ValueError(f"{path}: format={fmt!r}, expected {FORMAT_V71!r}")
    arch = metadata.get("arch_version")
    if arch != ARCH_VERSION_V71:
        raise ValueError(f"{path}: arch_version={arch!r}, expected {ARCH_VERSION_V71!r}")
    wire = metadata.get("wire_version")
    if wire != WIRE_VERSION_V71:
        raise ValueError(f"{path}: wire_version={wire!r}, expected {WIRE_VERSION_V71!r}")
    return _extract_model_config(metadata, path)


def _natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    parts = re.split(r"(\d+)", path.name)
    return [(0, int(tok)) if tok.isdigit() else (1, tok) for tok in parts if tok]


def discover_snapshots(snapshot_dir: Path, glob_pattern: str, last_n: int) -> list[Path]:
    """Select the last N matching snapshot checkpoints using natural numeric sorting."""
    if last_n <= 0:
        raise ValueError(f"--last-n must be positive, got {last_n}")
    if not snapshot_dir.is_dir():
        raise ValueError(f"snapshot directory does not exist: {snapshot_dir}")
    matched = sorted(
        (p for p in snapshot_dir.glob(glob_pattern) if p.is_file()),
        key=_natural_sort_key,
    )
    if not matched:
        raise ValueError(f"no snapshots matched {glob_pattern!r} in {snapshot_dir}")
    if len(matched) < last_n:
        print(
            f"warning: requested --last-n {last_n}, found only {len(matched)} in {snapshot_dir}",
            file=sys.stderr,
        )
    return matched[-last_n:]


def parse_weights(raw: str | None, n_inputs: int) -> list[float]:
    """Parse optional comma-separated weights and normalize in FP64."""
    if raw is None:
        return [1.0 / float(n_inputs)] * n_inputs
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if len(parts) != n_inputs:
        raise ValueError(f"expected {n_inputs} weights, got {len(parts)}")
    vals = [float(tok) for tok in parts]
    if any(not math.isfinite(w) or w < 0.0 for w in vals):
        raise ValueError("all weights must be finite and non-negative")
    total = math.fsum(vals)
    if total <= 0.0:
        raise ValueError("sum of weights must be positive")
    return [w / total for w in vals]


def make_soup_v71(
    inputs: Sequence[Path],
    out_path: Path,
    weights: Sequence[float] | None = None,
    verify_lineage: bool = True,
) -> dict[str, Any]:
    """Average model weights of verified Hydra3 v7.1 checkpoints in FP64 -> FP32."""
    if not inputs:
        raise ValueError("at least one input checkpoint is required")
    in_paths = [Path(p) for p in inputs]
    n = len(in_paths)
    if weights is None:
        norm_w = [1.0 / float(n)] * n
    else:
        if len(weights) != n:
            raise ValueError(f"weight count ({len(weights)}) != input count ({n})")
        w_f64 = [float(w) for w in weights]
        if any(not math.isfinite(w) or w < 0.0 for w in w_f64):
            raise ValueError("all weights must be finite and non-negative")
        w_sum = math.fsum(w_f64)
        if w_sum <= 0.0:
            raise ValueError("sum of weights must be positive")
        norm_w = [w / w_sum for w in w_f64]

    headers: list[tuple[dict[str, dict[str, Any]], dict[str, str], int]] = []
    model_maps: list[dict[str, dict[str, Any]]] = []
    ref_cfg: dict[str, str] | None = None
    ref_names: list[str] | None = None
    ref_shapes: dict[str, list[int]] | None = None
    run_ids: set[str] = set()
    anchor_shas: set[str] = set()

    for path in in_paths:
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        t_info, md, data_base = read_safetensors_header(path)
        cfg = _verify_v71_metadata(md, path)
        if ref_cfg is None:
            ref_cfg = cfg
        elif cfg != ref_cfg:
            diffs = {
                k: (ref_cfg.get(k), cfg.get(k))
                for k in sorted(set(ref_cfg) | set(cfg))
                if ref_cfg.get(k) != cfg.get(k)
            }
            raise ValueError(f"{path}: model config mismatch vs {in_paths[0]}: {diffs}")

        if verify_lineage:
            run_ids.add(md.get("run_id", "").strip())
            anchor_shas.add(md.get("anchor_ckpt_sha256", "").strip())

        model_only = {
            name: info for name, info in t_info.items() if not name.startswith(OPT_TENSOR_PREFIXES)
        }
        if not model_only:
            raise ValueError(f"{path}: checkpoint contains no model parameter tensors")
        for name, info in model_only.items():
            if info["dtype"] != "F32":
                raise ValueError(f"{path}: tensor '{name}' has dtype {info['dtype']}, expected F32")

        names = sorted(model_only)
        shapes = {name: model_only[name]["shape"] for name in names}
        if ref_names is None:
            ref_names = names
            ref_shapes = shapes
        else:
            if names != ref_names:
                missing = sorted(set(ref_names) - set(names))
                extra = sorted(set(names) - set(ref_names))
                raise ValueError(
                    f"{path}: tensor name mismatch vs {in_paths[0]} "
                    f"(missing={missing[:5]}, extra={extra[:5]})"
                )
            assert ref_shapes is not None
            for name in names:
                if shapes[name] != ref_shapes[name]:
                    raise ValueError(
                        f"{path}: tensor '{name}' shape {shapes[name]} != {ref_shapes[name]}"
                    )

        headers.append((t_info, md, data_base))
        model_maps.append(model_only)

    if verify_lineage and len(run_ids) > 1:
        raise ValueError(f"lineage mismatch across inputs: run_id values {sorted(run_ids)}")
    if verify_lineage and len(anchor_shas) > 1:
        raise ValueError(
            f"lineage mismatch across inputs: anchor_ckpt_sha256 values {sorted(anchor_shas)}"
        )

    assert ref_names is not None and ref_shapes is not None
    total_params = sum(math.prod(ref_shapes[name]) for name in ref_names)

    for idx, path in enumerate(in_paths):
        md = headers[idx][1]
        if (raw_pc := md.get("param_count")) and int(raw_pc) != total_params:
            raise ValueError(
                f"{path}: metadata param_count={raw_pc} != model tensor numel={total_params}"
            )

    out_tensors: dict[str, np.ndarray] = {}
    pair_sq: dict[tuple[int, int], float] = {(i, j): 0.0 for i in range(n) for j in range(i + 1, n)}

    with ExitStack() as stack:
        handles = [stack.enter_context(p.open("rb")) for p in in_paths]
        for name in ref_names:
            shape = tuple(ref_shapes[name])
            arrs_f64: list[np.ndarray] = []
            acc = np.zeros(shape, dtype=np.float64)
            for idx, (fh, path) in enumerate(zip(handles, in_paths, strict=True)):
                arr_f32 = read_tensor_f32(fh, headers[idx][2], model_maps[idx][name], name, path)
                if not bool(np.all(np.isfinite(arr_f32))):
                    raise ValueError(f"{path}: non-finite (NaN/Inf) value in tensor '{name}'")
                arr_f64 = arr_f32.astype(np.float64, copy=False)
                acc += norm_w[idx] * arr_f64
                arrs_f64.append(arr_f64)

            out_f32 = acc.astype(np.float32)
            if not bool(np.all(np.isfinite(out_f32))):
                raise ValueError(f"non-finite output after averaging tensor '{name}'")
            out_tensors[name] = out_f32

            for i in range(n):
                ai = arrs_f64[i].ravel()
                for j in range(i + 1, n):
                    diff = ai - arrs_f64[j].ravel()
                    pair_sq[(i, j)] += float(np.dot(diff, diff))

    max_pairwise_l2 = math.sqrt(max(pair_sq.values())) if pair_sq else 0.0

    opt_steps = [_extract_opt_step(headers[idx][1]) for idx in range(n)]
    soup_sources = [
        {
            "path": str(path),
            "sha256": sha256_file(path),
            "weight": float(norm_w[idx]),
            "opt_step": opt_steps[idx],
        }
        for idx, path in enumerate(in_paths)
    ]

    max_step = max(opt_steps)
    best_idx = max(idx for idx, step in enumerate(opt_steps) if step == max_step)
    out_md = dict(headers[best_idx][1])
    out_md["format"] = FORMAT_V71
    out_md["arch_version"] = ARCH_VERSION_V71
    out_md["wire_version"] = WIRE_VERSION_V71
    out_md["has_optimizer"] = "false"
    out_md["opt_step"] = str(max_step)
    out_md["precision"] = "fp32"
    out_md["dtype"] = "fp32"
    out_md["param_count"] = str(total_params)
    if "opt" in out_md:
        out_md["opt"] = "null"
    out_md["soup_sources_json"] = json.dumps(soup_sources, separators=(",", ":"))

    write_safetensors_atomic(out_path, out_tensors, out_md)
    out_sha256 = sha256_file(out_path)

    return {
        "out": str(out_path),
        "num_inputs": n,
        "num_tensors": len(out_tensors),
        "total_params": total_params,
        "out_sha256": out_sha256,
        "max_pairwise_l2": max_pairwise_l2,
    }


def _make_synthetic_v71_md(
    *,
    width: int = 64,
    arch_version: str = ARCH_VERSION_V71,
    fmt: str = FORMAT_V71,
    wire_version: str = WIRE_VERSION_V71,
    is_priv_critic: bool = False,
    opt_step: int = 100,
    run_id: str = "selftest-run",
    param_count: int = 10,
) -> dict[str, str]:
    cfg_obj = {
        "width": width,
        "depth": 2,
        "heads": 4,
        "ff": 192,
        "token_width": 64,
        "num_actions": 125,
        "critic_classes": 4,
        "pma_seeds": 4,
        "hl_gauss_bins": 21,
        "belief_rank": 32,
        "enable_belief_heads": not is_priv_critic,
        "is_priv_critic": is_priv_critic,
    }
    return {
        "format": fmt,
        "arch_version": arch_version,
        "wire_version": wire_version,
        "config": json.dumps(cfg_obj, separators=(",", ":"), sort_keys=True),
        "width": str(width),
        "depth": "2",
        "heads": "4",
        "ff": "192",
        "token_width": "64",
        "num_actions": "125",
        "critic_classes": "4",
        "pma_seeds": "4",
        "hl_gauss_bins": "21",
        "belief_rank": "32",
        "enable_belief_heads": "false" if is_priv_critic else "true",
        "is_priv_critic": "true" if is_priv_critic else "false",
        "has_optimizer": "true",
        "opt_step": str(opt_step),
        "precision": "bf16_sr",
        "param_count": str(param_count),
        "run_id": run_id,
    }


def _assert_raises_value_error(fn: Any, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"expected ValueError for {label}, but call succeeded")


def run_self_test() -> dict[str, Any]:
    """Verify exact FP64->FP32 averaging, optimizer skipping, and mismatch rejection."""
    with tempfile.TemporaryDirectory(prefix="hydra3_soup_v71_test_") as tmp_dir:
        tmp = Path(tmp_dir)
        w1 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        b1 = np.array([0.25, -0.5, 0.75, 1.25], dtype=np.float32)
        w2 = np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32)
        b2 = np.array([0.75, 0.5, 1.25, 2.25], dtype=np.float32)
        w3 = np.array([[7.0, 11.0, 15.0], [10.0, 14.0, 18.0]], dtype=np.float32)
        b3 = np.array([2.0, 3.0, 4.0, 5.5], dtype=np.float32)

        c1 = tmp / "step_25000.safetensors"
        c2 = tmp / "step_50000.safetensors"
        c3 = tmp / "step_100000.safetensors"
        for path, w, b, step in (
            (c1, w1, b1, 25000),
            (c2, w2, b2, 50000),
            (c3, w3, b3, 100000),
        ):
            tensors = {
                "encoder.features.weight": w,
                "encoder.features.bias": b,
                "opt.m.encoder.features.weight": np.full_like(w, 999.0),
                "opt.v.encoder.features.weight": np.full_like(w, 123.0),
                "opt.m.encoder.features.bias": np.full_like(b, -42.0),
                "opt.v.encoder.features.bias": np.full_like(b, 7.0),
            }
            write_safetensors_atomic(path, tensors, _make_synthetic_v71_md(opt_step=step))

        out_uniform = tmp / "soup_uniform.safetensors"
        summary = make_soup_v71([c1, c2, c3], out_uniform)
        assert summary["num_inputs"] == 3
        assert summary["num_tensors"] == 2
        assert summary["total_params"] == 10
        assert summary["out_sha256"] == sha256_file(out_uniform)

        t_info, out_md, base = read_safetensors_header(out_uniform)
        assert sorted(t_info) == ["encoder.features.bias", "encoder.features.weight"]
        assert out_md["has_optimizer"] == "false"
        assert out_md["precision"] == "fp32"
        sources = json.loads(out_md["soup_sources_json"])
        assert [s["opt_step"] for s in sources] == [25000, 50000, 100000]
        assert all(len(s["sha256"]) == 64 for s in sources)

        exp_w = ((w1.astype(np.float64) + w2 + w3) / 3.0).astype(np.float32)
        exp_b = ((b1.astype(np.float64) + b2 + b3) / 3.0).astype(np.float32)
        with out_uniform.open("rb") as fh:
            got_w = read_tensor_f32(
                fh, base, t_info["encoder.features.weight"], "encoder.features.weight", out_uniform
            )
            got_b = read_tensor_f32(
                fh, base, t_info["encoder.features.bias"], "encoder.features.bias", out_uniform
            )
        assert np.array_equal(got_w, exp_w), f"weight mismatch: {got_w} vs {exp_w}"
        assert np.array_equal(got_b, exp_b), f"bias mismatch: {got_b} vs {exp_b}"

        d13 = np.concatenate([(w1 - w3).astype(np.float64).ravel(), (b1 - b3).astype(np.float64)])
        exp_l2 = math.sqrt(float(np.dot(d13, d13)))
        assert math.isclose(summary["max_pairwise_l2"], exp_l2, rel_tol=1e-12, abs_tol=1e-12)

        # Weighted average + natural numeric snapshot discovery check.
        picked = discover_snapshots(tmp, "step_*.safetensors", last_n=2)
        assert [p.name for p in picked] == ["step_50000.safetensors", "step_100000.safetensors"]
        out_weighted = tmp / "soup_weighted.safetensors"
        make_soup_v71(picked, out_weighted, weights=[0.25, 0.75])
        t_info_w, _, base_w = read_safetensors_header(out_weighted)
        exp_ww = (0.25 * w2.astype(np.float64) + 0.75 * w3.astype(np.float64)).astype(np.float32)
        with out_weighted.open("rb") as fh:
            got_ww = read_tensor_f32(
                fh,
                base_w,
                t_info_w["encoder.features.weight"],
                "encoder.features.weight",
                out_weighted,
            )
        assert np.array_equal(got_ww, exp_ww)

        # Config-JSON-only metadata (without duplicated flat keys) also works cleanly.
        json_only_md = {
            k: v
            for k, v in _make_synthetic_v71_md(opt_step=75000).items()
            if k not in MODEL_CONFIG_KEYS
        }
        c_json_only = tmp / "json_only.safetensors"
        write_safetensors_atomic(
            c_json_only,
            {"encoder.features.weight": w2, "encoder.features.bias": b2},
            json_only_md,
        )
        make_soup_v71([c1, c_json_only], tmp / "soup_json_only.safetensors")

        # Negative tests: mismatched width, arch_version, wire_version, NaN, and lineage run_id.
        bad_width = tmp / "bad_width.safetensors"
        write_safetensors_atomic(
            bad_width,
            {"encoder.features.weight": w1, "encoder.features.bias": b1},
            _make_synthetic_v71_md(width=128),
        )
        _assert_raises_value_error(
            lambda: make_soup_v71([c1, bad_width], tmp / "x1.safetensors"),
            "mismatched width",
        )

        bad_arch = tmp / "bad_arch.safetensors"
        write_safetensors_atomic(
            bad_arch,
            {"encoder.features.weight": w1, "encoder.features.bias": b1},
            _make_synthetic_v71_md(arch_version="v7"),
        )
        _assert_raises_value_error(
            lambda: make_soup_v71([c1, bad_arch], tmp / "x2.safetensors"),
            "mismatched arch_version",
        )

        bad_wire = tmp / "bad_wire.safetensors"
        write_safetensors_atomic(
            bad_wire,
            {"encoder.features.weight": w1, "encoder.features.bias": b1},
            _make_synthetic_v71_md(wire_version="1"),
        )
        _assert_raises_value_error(
            lambda: make_soup_v71([c1, bad_wire], tmp / "x3.safetensors"),
            "mismatched wire_version",
        )

        bad_nan = tmp / "bad_nan.safetensors"
        w_nan = w1.copy()
        w_nan[0, 1] = np.float32("nan")
        write_safetensors_atomic(
            bad_nan,
            {"encoder.features.weight": w_nan, "encoder.features.bias": b1},
            _make_synthetic_v71_md(),
        )
        _assert_raises_value_error(
            lambda: make_soup_v71([c1, bad_nan], tmp / "x4.safetensors"),
            "NaN tensor value",
        )

        diff_run = tmp / "diff_run.safetensors"
        write_safetensors_atomic(
            diff_run,
            {"encoder.features.weight": w2, "encoder.features.bias": b2},
            _make_synthetic_v71_md(run_id="other-run"),
        )
        _assert_raises_value_error(
            lambda: make_soup_v71([c1, diff_run], tmp / "x5.safetensors", verify_lineage=True),
            "mismatched run_id with verify_lineage=True",
        )
        make_soup_v71([c1, diff_run], tmp / "x5_ok.safetensors", verify_lineage=False)

        # Empty run_id / anchor_ckpt_sha256 must not bypass lineage check when mixed with tagged.
        empty_run = tmp / "empty_run.safetensors"
        write_safetensors_atomic(
            empty_run,
            {"encoder.features.weight": w2, "encoder.features.bias": b2},
            _make_synthetic_v71_md(run_id=""),
        )
        _assert_raises_value_error(
            lambda: make_soup_v71([c1, empty_run], tmp / "x6.safetensors", verify_lineage=True),
            "mixed empty and non-empty run_id with verify_lineage=True",
        )
        empty_run2 = tmp / "empty_run2.safetensors"
        write_safetensors_atomic(
            empty_run2,
            {"encoder.features.weight": w1, "encoder.features.bias": b1},
            _make_synthetic_v71_md(run_id=""),
        )
        make_soup_v71([empty_run, empty_run2], tmp / "x6_ok.safetensors", verify_lineage=True)

        tagged_anchor_md = _make_synthetic_v71_md(opt_step=30000)
        tagged_anchor_md["anchor_ckpt_sha256"] = "a" * 64
        tagged_anchor = tmp / "tagged_anchor.safetensors"
        write_safetensors_atomic(
            tagged_anchor,
            {"encoder.features.weight": w1, "encoder.features.bias": b1},
            tagged_anchor_md,
        )
        _assert_raises_value_error(
            lambda: make_soup_v71([c1, tagged_anchor], tmp / "x7.safetensors", verify_lineage=True),
            "mixed empty and non-empty anchor_ckpt_sha256 with verify_lineage=True",
        )

        # Metadata template must follow max opt_step (breaking ties by last input) and write opt_step.
        c_max_opt_json_md = _make_synthetic_v71_md(opt_step=120000)
        c_max_opt_json_md.pop("opt_step")
        c_max_opt_json_md["opt"] = json.dumps({"step": 120000})
        c_max_opt_json_md["bc_state_json"] = '{"epoch":1,"chunk_idx":999}'
        c_max_opt_json = tmp / "opt_json_max.safetensors"
        write_safetensors_atomic(
            c_max_opt_json,
            {"encoder.features.weight": w3, "encoder.features.bias": b3},
            c_max_opt_json_md,
        )
        out_unordered = tmp / "soup_unordered.safetensors"
        make_soup_v71([c_max_opt_json, c1, c2], out_unordered)
        _, unordered_md, _ = read_safetensors_header(out_unordered)
        assert unordered_md["opt_step"] == "120000"
        assert unordered_md["opt"] == "null"
        assert unordered_md["bc_state_json"] == '{"epoch":1,"chunk_idx":999}'

        tie_a_md = _make_synthetic_v71_md(opt_step=50000)
        tie_a_md["bc_state_json"] = '{"chunk_idx":1}'
        tie_b_md = _make_synthetic_v71_md(opt_step=50000)
        tie_b_md["bc_state_json"] = '{"chunk_idx":2}'
        tie_a = tmp / "tie_a.safetensors"
        tie_b = tmp / "tie_b.safetensors"
        write_safetensors_atomic(
            tie_a, {"encoder.features.weight": w1, "encoder.features.bias": b1}, tie_a_md
        )
        write_safetensors_atomic(
            tie_b, {"encoder.features.weight": w2, "encoder.features.bias": b2}, tie_b_md
        )
        out_tie = tmp / "soup_tie.safetensors"
        make_soup_v71([tie_a, tie_b], out_tie)
        _, tie_md, _ = read_safetensors_header(out_tie)
        assert tie_md["opt_step"] == "50000"
        assert tie_md["bc_state_json"] == '{"chunk_idx":2}'

    return {"self_test": "ok", "checks_passed": 13, "sample_max_pairwise_l2": exp_l2}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build an FP32 SWA / trajectory soup from Hydra3 v7.1 .safetensors checkpoints."
    )
    parser.add_argument("--inputs", nargs="+", type=Path, help="Input v7.1 .safetensors files.")
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        help="Directory of snapshot checkpoints (mutually exclusive with --inputs).",
    )
    parser.add_argument(
        "--last-n",
        type=int,
        default=8,
        help="Number of latest snapshots to average when using --snapshot-dir (default: 8).",
    )
    parser.add_argument(
        "--glob",
        default="step_*.safetensors",
        help="Glob pattern inside --snapshot-dir (default: 'step_*.safetensors').",
    )
    parser.add_argument("--out", type=Path, help="Output FP32 soup .safetensors path.")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional comma-separated non-negative weights (default: uniform 1/N).",
    )
    parser.add_argument(
        "--verify-lineage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify matching run_id / anchor_ckpt_sha256 across inputs (default: true).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run standalone synthetic self-test suite and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, sort_keys=False))
        return 0

    if bool(args.inputs) == bool(args.snapshot_dir):
        parser.error("provide exactly one of --inputs or --snapshot-dir")
    if args.out is None:
        parser.error("--out is required unless --self-test is set")

    in_paths = (
        list(args.inputs)
        if args.inputs
        else discover_snapshots(args.snapshot_dir, args.glob, args.last_n)
    )
    weights = parse_weights(args.weights, len(in_paths))
    summary = make_soup_v71(
        in_paths,
        args.out,
        weights=weights,
        verify_lineage=bool(args.verify_lineage),
    )
    print(json.dumps(summary, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
