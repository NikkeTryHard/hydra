#!/usr/bin/env python3
"""Convert Hydra3 PyTorch checkpoints (.pt) to/from zero-PyTorch safetensors v2."""

from __future__ import annotations

import argparse
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import torch

FORMAT_V1 = "hydra3.policy.v1"
FORMAT_V2 = "hydra3.policy.v2"

_DTYPE_TO_ST: dict[torch.dtype, tuple[str, int]] = {
    torch.float32: ("F32", 4),
    torch.bfloat16: ("BF16", 2),
    torch.float16: ("F16", 2),
    torch.float64: ("F64", 8),
    torch.int32: ("I32", 4),
    torch.int64: ("I64", 8),
    torch.int16: ("I16", 2),
    torch.int8: ("I8", 1),
    torch.uint8: ("U8", 1),
}
_ST_TO_DTYPE: dict[str, torch.dtype] = {st: dt for dt, (st, _) in _DTYPE_TO_ST.items()}


def _tensor_to_raw_bytes(tensor: torch.Tensor) -> bytes:
    cpu = tensor.detach().cpu().contiguous()
    if cpu.dtype == torch.bfloat16:
        return cpu.view(torch.uint16).numpy().tobytes()
    return cpu.numpy().tobytes()


def write_safetensors_atomic(
    path: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str],
) -> None:
    """Write a HuggingFace-compatible safetensors file with fsync + dir fsync."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    ordered_items = sorted(tensors.items(), key=lambda kv: kv[0])
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in ordered_items:
        if tensor.dtype not in _DTYPE_TO_ST:
            raise TypeError(f"unsupported safetensors dtype {tensor.dtype} for {name}")
        st_dtype, _ = _DTYPE_TO_ST[tensor.dtype]
        raw = _tensor_to_raw_bytes(tensor)
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(tensor.shape),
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
        with os.fdopen(fd, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for chunk in chunks:
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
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


def read_safetensors(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read a safetensors file back into CPU PyTorch tensors + metadata."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"truncated safetensors header: {path}")
    header_len = struct.unpack("<Q", data[:8])[0]
    if 8 + header_len > len(data):
        raise ValueError(f"invalid header length {header_len} in {path}")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    metadata: dict[str, str] = {str(k): str(v) for k, v in header.pop("__metadata__", {}).items()}
    base = 8 + header_len
    tensors: dict[str, torch.Tensor] = {}
    for name, info in header.items():
        dtype = _ST_TO_DTYPE[info["dtype"]]
        shape = tuple(int(d) for d in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = bytearray(data[base + start : base + end])
        if dtype == torch.bfloat16:
            t = torch.frombuffer(buf, dtype=torch.uint16).view(torch.bfloat16).reshape(shape)
        else:
            t = torch.frombuffer(buf, dtype=dtype).reshape(shape)
        tensors[name] = t.clone()
    return tensors, metadata


def convert_pt_to_safetensors(src: Path, dst: Path) -> dict[str, str]:
    payload = torch.load(src, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT_V1:
        raise ValueError(f"expected {FORMAT_V1} payload in {src}")

    weights: dict[str, torch.Tensor] = payload["weights"]
    config: dict[str, Any] = payload["config"]
    tensors: dict[str, torch.Tensor] = {}
    param_count = 0
    for key, tensor in weights.items():
        f32 = tensor.detach().cpu().to(torch.float32).contiguous()
        tensors[key] = f32
        param_count += f32.numel()

    opt_meta: dict[str, Any] | None = None
    optimizer = payload.get("optimizer")
    if optimizer is not None:
        param_keys = list(weights)
        state_map = optimizer.get("state", {})
        groups = optimizer.get("param_groups", [])
        step_val: int | None = None
        for idx, key in enumerate(param_keys):
            entry = state_map.get(idx)
            if entry is None:
                continue
            s = (
                int(entry["step"].item())
                if isinstance(entry["step"], torch.Tensor)
                else int(entry["step"])
            )
            if step_val is None:
                step_val = s
            elif step_val != s:
                raise ValueError(f"inconsistent AdamW step across params ({step_val} vs {s})")
            tensors[f"opt.m.{key}"] = entry["exp_avg"].detach().cpu().to(torch.float32).contiguous()
            tensors[f"opt.v.{key}"] = (
                entry["exp_avg_sq"].detach().cpu().to(torch.float32).contiguous()
            )
        if groups:
            g0 = groups[0]
            opt_meta = {
                "lr": float(g0.get("lr", 3e-4)),
                "betas": [
                    float(g0.get("betas", (0.9, 0.999))[0]),
                    float(g0.get("betas", (0.9, 0.999))[1]),
                ],
                "eps": float(g0.get("eps", 1e-8)),
                "weight_decay": float(g0.get("weight_decay", 1e-2)),
                "decoupled_weight_decay": True,
                "step": step_val or 0,
            }

    scorer = str(config.get("scorer", "edit"))
    metadata = {
        "format": FORMAT_V2,
        "wire": str(payload["wire"]),
        "utility": str(payload["utility"]),
        "config": json.dumps(config, separators=(",", ":"), sort_keys=True),
        "updates": str(int(payload["updates"])),
        "dtype": "fp32",
        "param_count": str(param_count),
        "tensor_schema": f"hydra3.nn.v1:{scorer}",
        "opt": json.dumps(opt_meta, separators=(",", ":"), sort_keys=True) if opt_meta else "null",
        "rng": "null",
    }
    write_safetensors_atomic(dst, tensors, metadata)
    return metadata


def convert_safetensors_to_pt(src: Path, dst: Path) -> dict[str, Any]:
    tensors, metadata = read_safetensors(src)
    if metadata.get("format") != FORMAT_V2:
        raise ValueError(f"expected {FORMAT_V2} metadata in {src}")
    config = json.loads(metadata["config"])
    weights = {
        k: v.to(torch.float32).contiguous() for k, v in tensors.items() if not k.startswith("opt.")
    }
    payload: dict[str, Any] = {
        "format": FORMAT_V1,
        "wire": int(metadata["wire"]),
        "utility": metadata["utility"],
        "config": config,
        "weights": weights,
        "optimizer": None,
        "updates": int(metadata.get("updates", "0")),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dst)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="Input .pt or .safetensors checkpoint")
    parser.add_argument("dst", type=Path, help="Output .safetensors or .pt checkpoint")
    parser.add_argument("--verify", action="store_true", help="Read back and assert 0.0 max error")
    args = parser.parse_args()

    if args.src.suffix == ".safetensors" and args.dst.suffix == ".pt":
        payload = convert_safetensors_to_pt(args.src, args.dst)
        if args.verify:
            src_t, _ = read_safetensors(args.src)
            reloaded = torch.load(args.dst, map_location="cpu", weights_only=True)["weights"]
            for k, v in payload["weights"].items():
                diff = float((reloaded[k] - src_t[k]).abs().max().item())
                assert diff == 0.0, f"round-trip mismatch on {k}: {diff}"
        n_params = sum(int(t.numel()) for t in payload["weights"].values())
        print(f"Converted {args.src} -> {args.dst} ({n_params} params, verified={args.verify})")
        return

    meta = convert_pt_to_safetensors(args.src, args.dst)
    if args.verify:
        orig = torch.load(args.src, map_location="cpu", weights_only=True)["weights"]
        loaded, loaded_meta = read_safetensors(args.dst)
        assert loaded_meta == meta, "metadata mismatch after round-trip"
        for k, v in orig.items():
            diff = float((loaded[k] - v.detach().cpu().to(torch.float32)).abs().max().item())
            assert diff == 0.0, f"round-trip mismatch on {k}: {diff}"
    print(
        f"Converted {args.src} -> {args.dst} ({meta['param_count']} params, verified={args.verify})"
    )


if __name__ == "__main__":
    main()
