"""Fast CPU unit tests for scripts/merge_v72_branches.py (MRG-3: SLERP, Bone Soups, RegMean++)."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
mrg_mod = importlib.import_module("merge_v72_branches")
_mod = importlib.import_module("_common.safetensors_io")
read_safetensors_header = _mod.read_safetensors_header
read_tensor_f32 = _mod.read_tensor_f32
sha256_file = _mod.sha256_file
write_safetensors_atomic = _mod.write_safetensors_atomic


def _make_meta(
    *,
    gen: int = 320,
    ema_kind: str = "edm2_0075",
    is_ema: str = "true",
    enable_s3_equiv: str = "true",
    arch: str = "5m_clean",
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    meta: dict[str, str] = {
        "arch": arch,
        "backend": "tier2",
        "git_sha": "testsha01",
        "opt_mode": "pion",
        "privq_factorization_a": "true",
        "wire_version": "7",
        "wire_features_v2": "true",
        "enable_event_gru": "true",
        "enable_s3_equiv": enable_s3_equiv,
        "directed_graph_bias": "true",
        "enable_cand_direct": "true",
        "ema_kind": ema_kind,
        "is_ema": is_ema,
        "gen": str(gen),
        "total_decisions": str(gen * 65536),
    }
    if extra:
        meta.update(extra)
    return meta


def _write_ckpt(path: Path, tensors: dict[str, np.ndarray], meta: dict[str, str]) -> Path:
    write_safetensors_atomic(
        path,
        {k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()},
        meta,
    )
    return path


def _load_ckpt(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    info, meta, base = read_safetensors_header(path)
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as fh:
        for k, entry in info.items():
            out[k] = read_tensor_f32(fh, base, entry, k, path).copy()
    return out, meta


def _make_s3_mini_5m_tensors(
    rng: np.random.Generator, *, w: int = 8, f: int = 16
) -> dict[str, np.ndarray]:
    """Create a miniature S3-equivariant checkpoint with exact 5m_clean tensor names."""
    sb1 = rng.standard_normal((w, w)).astype(np.float64)
    sb1 /= np.linalg.norm(sb1, axis=-1, keepdims=True)
    sb2 = rng.standard_normal((w, w)).astype(np.float64)
    sb2 /= np.linalg.norm(sb2, axis=-1, keepdims=True)

    raw: dict[str, np.ndarray] = {
        "stem.w": rng.standard_normal((w, 12)).astype(np.float32) * 0.2,
        "stem.pos_emb": rng.standard_normal((39, w)).astype(np.float32) * 0.1,
        "stem.gamma": np.ones((w,), dtype=np.float32),
        "event_gru.emb_table": rng.standard_normal((56, 8)).astype(np.float32) * 0.1,
        "event_gru.gru_wx": rng.standard_normal((8, 24)).astype(np.float32) * 0.2,
        "event_gru.gru_bx": rng.standard_normal((24,)).astype(np.float32) * 0.1,
        "layers.0.gamma_pre_attn": np.ones((w,), dtype=np.float32),
        "layers.0.w_qgkv": rng.standard_normal((4 * w, w)).astype(np.float32) * 0.2,
        "layers.0.gamma_q": np.ones((w,), dtype=np.float32),
        "layers.0.gamma_k": np.ones((w,), dtype=np.float32),
        "layers.0.w_o": rng.standard_normal((w, w)).astype(np.float32) * 0.2,
        "layers.0.gamma_pre_ffn": np.ones((w,), dtype=np.float32),
        "layers.0.w_gate_up": rng.standard_normal((2 * f, w)).astype(np.float32) * 0.2,
        "layers.0.w_down": rng.standard_normal((w, f)).astype(np.float32) * 0.2,
        "final_norm.gamma": np.ones((w,), dtype=np.float32),
        "scorer.w_tile_prim": rng.standard_normal((w, w)).astype(np.float32) * 0.2,
        "scorer.w_cand_feat": rng.standard_normal((w, 6)).astype(np.float32) * 0.2,
        "scorer.b": rng.standard_normal((w,)).astype(np.float32) * 0.1,
        "scorer.w_mid": rng.standard_normal((w, w)).astype(np.float32) * 0.2,
        "scorer.b_mid": rng.standard_normal((w,)).astype(np.float32) * 0.1,
        "scorer.w_out": rng.standard_normal((w,)).astype(np.float32) * 0.2,
        "scorer.b_out": rng.standard_normal((1,)).astype(np.float32) * 0.1,
        "belief.w_b1_seat": rng.standard_normal((6, w)).astype(np.float32) * 0.2,
        "belief.w_b1_tile": rng.standard_normal((6, w)).astype(np.float32) * 0.2,
        "belief.w_b1_red5": rng.standard_normal((3 * 6, w)).astype(np.float32) * 0.2,
        "belief.b1_bias": rng.standard_normal((4, 37)).astype(np.float32) * 0.1,
        "belief.w_b2_wait": rng.standard_normal((3, w)).astype(np.float32) * 0.2,
        "belief.b_b2_wait": rng.standard_normal((3,)).astype(np.float32) * 0.1,
        "belief.w_b2_danger": rng.standard_normal((3, w)).astype(np.float32) * 0.2,
        "belief.b_b2_danger": rng.standard_normal((3,)).astype(np.float32) * 0.1,
        "reading.w_opp_seat": rng.standard_normal((8, w)).astype(np.float32) * 0.2,
        "reading.b_opp_seat": rng.standard_normal((8,)).astype(np.float32) * 0.1,
        "reading.w_tile_dpts": rng.standard_normal((3, w)).astype(np.float32) * 0.2,
        "reading.b_tile_dpts": rng.standard_normal((3,)).astype(np.float32) * 0.1,
        "critic.pma_seeds": rng.standard_normal((4, w)).astype(np.float32) * 0.2,
        "critic.w_in": rng.standard_normal((w, 4 * w)).astype(np.float32) * 0.2,
        "critic.b_in": rng.standard_normal((w,)).astype(np.float32) * 0.1,
        "critic.w_sb1": sb1.astype(np.float32),
        "critic.w_sb2": sb2.astype(np.float32),
        "critic.alpha_sb1": np.array([0.25], dtype=np.float32),
        "critic.alpha_sb2": np.array([0.25], dtype=np.float32),
        "critic.w_rank4": rng.standard_normal((16, w)).astype(np.float32) * 0.2,
        "critic.b_rank4": rng.standard_normal((16,)).astype(np.float32) * 0.1,
        "critic.w_hlgauss": rng.standard_normal((21, w)).astype(np.float32) * 0.2,
        "critic.b_hlgauss": rng.standard_normal((21,)).astype(np.float32) * 0.1,
    }
    return mrg_mod.project_s3_equiv_numpy(raw)


__all__ = [
    "_REPO_ROOT",
    "_SCRIPTS_DIR",
    "Path",
    "_load_ckpt",
    "_make_meta",
    "_make_s3_mini_5m_tensors",
    "_write_ckpt",
    "json",
    "mrg_mod",
    "np",
    "pytest",
    "read_safetensors_header",
    "read_tensor_f32",
    "sha256_file",
    "sys",
    "write_safetensors_atomic",
]
