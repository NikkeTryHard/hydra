"""CPU unit and JAX gradient/training tests for Report #9 Wave B distillation (`B0 + B1`)."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import math
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import Self

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "hydra3_tpu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

jax = importlib.import_module("jax")
jnp = importlib.import_module("jax.numpy")
np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
_mod = importlib.import_module("hydra3_v8.distill_r9_wave_b_tpu")
FORBIDDEN_EVAL_SEEDS = _mod.FORBIDDEN_EVAL_SEEDS
PL120_SCALE = _mod.PL120_SCALE
Z_80 = _mod.Z_80
Z_90 = _mod.Z_90
DistillConfig = _mod.DistillConfig
assert_disjoint_clusters = _mod.assert_disjoint_clusters
distill_actor_tpu = _mod.distill_actor_tpu
evaluate_bank_c_gate_np = _mod.evaluate_bank_c_gate_np
evaluate_student_bank_c_gate_np = _mod.evaluate_student_bank_c_gate_np
is_trainable_param = _mod.is_trainable_param
kish_bessel_paired_stats_np = _mod.kish_bessel_paired_stats_np
make_stratified_batches = _mod.make_stratified_batches
masked_categorical_fkl_loss = _mod.masked_categorical_fkl_loss
nominate_bank_a_challenger_np = _mod.nominate_bank_a_challenger_np
predict_actor_probs_batched = _mod.predict_actor_probs_batched
save_distilled_checkpoint = _mod.save_distilled_checkpoint
validate_internal_opp_ckpt = _mod.validate_internal_opp_ckpt
validate_wave_b_seed = _mod.validate_wave_b_seed
verify_bank_b_root_np = _mod.verify_bank_b_root_np


def _install_safetensors_shim_if_missing() -> None:
    """Provide a working pure-Python `safetensors` shim when running under local pixi CPU."""
    if "safetensors" in sys.modules or importlib.util.find_spec("safetensors") is not None:
        return
    import json
    import struct

    st_mod = types.ModuleType("safetensors")
    st_np_mod = types.ModuleType("safetensors.numpy")
    st_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors", loader=None)
    st_np_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors.numpy", loader=None)

    def _raw_read(path: str | Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
        raw = Path(path).read_bytes()
        n = int(struct.unpack("<Q", raw[:8])[0])
        hdr = json.loads(raw[8 : 8 + n].decode("utf-8"))
        meta, pay = dict(hdr.pop("__metadata__", {})), memoryview(raw)[8 + n :]
        out = {
            k: np.frombuffer(pay[i["data_offsets"][0] : i["data_offsets"][1]], np.float32)
            .reshape(i["shape"])
            .copy()
            for k, i in hdr.items()
        }
        return meta, out

    class _SafeOpen:
        def __init__(self, path: str, framework: str = "numpy") -> None:
            self._meta, self._tensors = _raw_read(path)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def keys(self) -> list[str]:
            return list(self._tensors.keys())

        def metadata(self) -> dict[str, str]:
            return dict(self._meta)

        def get_tensor(self, k: str) -> np.ndarray:
            return self._tensors[k]

    def _save_file(
        tensors: dict[str, np.ndarray], path: str, metadata: dict[str, str] | None = None
    ) -> None:
        hdr: dict[str, object] = {}
        if metadata:
            hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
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
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hb)) + hb)
            fh.writelines(chunks)

    def _load_file(path: str) -> dict[str, np.ndarray]:
        return _raw_read(path)[1]

    st_mod.__dict__["safe_open"] = _SafeOpen
    st_mod.__dict__["numpy"] = st_np_mod
    st_np_mod.__dict__["save_file"] = _save_file
    st_np_mod.__dict__["load_file"] = _load_file
    sys.modules["safetensors"] = st_mod
    sys.modules["safetensors.numpy"] = st_np_mod


_install_safetensors_shim_if_missing()

_mod = importlib.import_module("hydra3_tpu.config")
V72ModelConfig = _mod.V72ModelConfig
make_v72_model_config = _mod.make_v72_model_config
payoff_vector = _mod.payoff_vector
_mod = importlib.import_module("hydra3_tpu.safetensors_io")
compute_canary_logit_hash = _mod.compute_canary_logit_hash
expected_param_specs = _mod.expected_param_specs
init_model_params = _mod.init_model_params
load_safetensors_metadata = _mod.load_safetensors_metadata
load_safetensors_params = _mod.load_safetensors_params


def _tiny_actor_cfg() -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_wave_b",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        enable_event_gru=False,
        enable_attn_res=False,
        wire_version=6,
    )


def _make_synth_dataset(
    n_rows: int,
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    seed: int,
    *,
    is_override: bool,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tok = rng.normal(0.0, 0.25, size=(n_rows, 39, cfg.wire_width)).astype(np.float32)
    tok_u16 = (tok.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    ev = np.zeros((n_rows, cfg.max_events), dtype=np.uint32)
    el = np.zeros((n_rows,), dtype=np.int32)
    db = np.full((n_rows, 32, 16), -1, dtype=np.int8)
    lc = rng.integers(3, 8, size=(n_rows,), dtype=np.int32)
    for i in range(n_rows):
        for k in range(int(lc[i])):
            db[i, k, 0] = k
            db[i, k, 1] = 1
            db[i, k, 3] = (k * 3 + i) % 34
            db[i, k, 7] = (k * 3 + i) % 34
    base_data = {
        "tok_pub": tok_u16,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": db,
        "legal_counts": lc,
    }
    pi0 = predict_actor_probs_batched(params, cfg, base_data, batch_size=min(32, max(4, n_rows)))
    tgt = pi0.copy()
    if is_override:
        for i in range(n_rows):
            k_n = int(lc[i])
            order = np.argsort(-pi0[i, :k_n])
            a0, a1 = int(order[0]), int(order[1])
            shift = min(0.12, 0.5 * float(pi0[i, a0]))
            tgt[i, a0] -= shift
            tgt[i, a1] += shift
    weights = (
        rng.uniform(0.5, 1.5, size=(n_rows,)).astype(np.float32)
        if is_override
        else np.ones(n_rows, dtype=np.float32)
    )
    return {**base_data, "target_q": tgt.astype(np.float32), "weights": weights}


__all__ = [
    "FORBIDDEN_EVAL_SEEDS",
    "PL120_SCALE",
    "Z_80",
    "Z_90",
    "_REPO_ROOT",
    "DistillConfig",
    "Path",
    "Self",
    "V72ModelConfig",
    "_install_safetensors_shim_if_missing",
    "_make_synth_dataset",
    "_p",
    "_tiny_actor_cfg",
    "assert_disjoint_clusters",
    "compute_canary_logit_hash",
    "distill_actor_tpu",
    "evaluate_bank_c_gate_np",
    "evaluate_student_bank_c_gate_np",
    "expected_param_specs",
    "importlib",
    "init_model_params",
    "is_trainable_param",
    "jax",
    "jnp",
    "kish_bessel_paired_stats_np",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "make_stratified_batches",
    "make_v72_model_config",
    "masked_categorical_fkl_loss",
    "math",
    "nominate_bank_a_challenger_np",
    "np",
    "os",
    "payoff_vector",
    "predict_actor_probs_batched",
    "pytest",
    "save_distilled_checkpoint",
    "sys",
    "tempfile",
    "types",
    "validate_internal_opp_ckpt",
    "validate_wave_b_seed",
    "verify_bank_b_root_np",
]
