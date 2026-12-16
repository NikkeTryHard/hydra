#!/usr/bin/env python3
"""Export external Mahjong models (Mortal 0308 v4) into zero-copy safetensors for native GPU mahcu."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {"__metadata__": metadata}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def fold_bn1d(
    sd: dict[str, torch.Tensor], prefix: str, eps: float = 1e-3
) -> tuple[np.ndarray, np.ndarray]:
    w = sd[f"{prefix}.weight"].detach().cpu().to(torch.float64).numpy()
    b = sd[f"{prefix}.bias"].detach().cpu().to(torch.float64).numpy()
    rm = sd[f"{prefix}.running_mean"].detach().cpu().to(torch.float64).numpy()
    rv = sd[f"{prefix}.running_var"].detach().cpu().to(torch.float64).numpy()
    scale = w / np.sqrt(rv + eps)
    shift = b - rm * scale
    return scale.astype(np.float32), shift.astype(np.float32)


def conv1d_to_nlc(w_tensor: torch.Tensor) -> np.ndarray:
    # PyTorch Conv1d weight: (Cout, Cin, K=3) -> NLC im2col row-major: (Cout, 3 * Cin)
    w = w_tensor.detach().cpu().to(torch.float32).numpy()
    assert w.ndim == 3 and w.shape[2] == 3, f"unexpected Conv1d weight shape {w.shape}"
    cout, cin, k = w.shape
    return np.ascontiguousarray(np.transpose(w, (0, 2, 1)).reshape(cout, k * cin))


def export_mortal_0308(src_pth: Path, dst_st: Path) -> None:
    ckpt = torch.load(str(src_pth), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    version = int(cfg["control"]["version"])
    conv_ch = int(cfg["resnet"]["conv_channels"])
    num_blocks = int(cfg["resnet"]["num_blocks"])
    assert version == 4 and conv_ch == 256 and num_blocks == 54, f"unexpected Mortal config: {cfg}"

    msd = ckpt["mortal"]
    qsd = ckpt["current_dqn"]

    out: dict[str, np.ndarray] = {}
    out["stem.weight"] = conv1d_to_nlc(msd["encoder.net.0.weight"])

    for b in range(num_blocks):
        idx = b + 1
        p = f"encoder.net.{idx}"
        s0, b0 = fold_bn1d(msd, f"{p}.res_unit.0", eps=1e-3)
        out[f"b{b}.bn0.scale"] = s0
        out[f"b{b}.bn0.shift"] = b0
        out[f"b{b}.conv0.weight"] = conv1d_to_nlc(msd[f"{p}.res_unit.2.weight"])

        s1, b1 = fold_bn1d(msd, f"{p}.res_unit.3", eps=1e-3)
        out[f"b{b}.bn1.scale"] = s1
        out[f"b{b}.bn1.shift"] = b1
        out[f"b{b}.conv1.weight"] = conv1d_to_nlc(msd[f"{p}.res_unit.5.weight"])

        out[f"b{b}.ca.fc0.weight"] = (
            msd[f"{p}.ca.shared_mlp.0.weight"].detach().cpu().float().numpy()
        )
        out[f"b{b}.ca.fc0.bias"] = msd[f"{p}.ca.shared_mlp.0.bias"].detach().cpu().float().numpy()
        out[f"b{b}.ca.fc1.weight"] = (
            msd[f"{p}.ca.shared_mlp.2.weight"].detach().cpu().float().numpy()
        )
        out[f"b{b}.ca.fc1.bias"] = msd[f"{p}.ca.shared_mlp.2.bias"].detach().cpu().float().numpy()

    hs, hb = fold_bn1d(msd, "encoder.net.55", eps=1e-3)
    out["head.bn.scale"] = hs
    out["head.bn.shift"] = hb
    out["head.conv.weight"] = conv1d_to_nlc(msd["encoder.net.57.weight"])
    out["head.conv.bias"] = msd["encoder.net.57.bias"].detach().cpu().float().numpy()

    # Permute Linear(1088 -> 1024) input layout from (32, 34) to NLC (34, 32) so zero transpose at runtime!
    fc_w = msd["encoder.net.60.weight"].detach().cpu().float().numpy()
    assert fc_w.shape == (1024, 1088), f"unexpected head.fc shape {fc_w.shape}"
    fc_w_nlc = np.ascontiguousarray(
        np.transpose(fc_w.reshape(1024, 32, 34), (0, 2, 1)).reshape(1024, 1088)
    )
    out["head.fc.weight"] = fc_w_nlc
    out["head.fc.bias"] = msd["encoder.net.60.bias"].detach().cpu().float().numpy()

    out["dqn.weight"] = qsd["net.weight"].detach().cpu().float().numpy()
    out["dqn.bias"] = qsd["net.bias"].detach().cpu().float().numpy()

    meta = {
        "model": "mortal_v4_0308",
        "version": str(version),
        "conv_channels": str(conv_ch),
        "num_blocks": str(num_blocks),
        "source": str(src_pth),
    }
    write_safetensors(dst_st, out, meta)
    print(f"Exported {len(out)} tensors ({dst_st.stat().st_size / 1e6:.2f} MB) -> {dst_st}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mortal-pth",
        type=Path,
        default=Path("v7/v7.1/eval/mortal-models/v4/model_v4_20240308_mortal_min.pth"),
    )
    ap.add_argument(
        "--mortal-out",
        type=Path,
        default=Path("v7/v7.2/eval/ext_weights/mortal_0308.safetensors"),
    )
    args = ap.parse_args()
    export_mortal_0308(args.mortal_pth, args.mortal_out)


if __name__ == "__main__":
    main()
