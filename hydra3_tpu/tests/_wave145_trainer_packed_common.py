"""Wave-145F CPU unit & 0-ULP parity tests for opt-in `--packed-tok-pub` RL trainer path."""
# ruff: noqa: E402

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILD_TPU_DIR = _REPO_ROOT / "build" / "hydra3-tpu"
if _BUILD_TPU_DIR.is_dir() and str(_BUILD_TPU_DIR) not in sys.path:
    sys.path.insert(0, str(_BUILD_TPU_DIR))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    default_max_events_for_wire,
    wire_has_tok_ext,
)
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    unpack_tok_pub_packed_jax,
)
from hydra3_tpu.model import forward_model
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.single_interv import (
    SingleIntervConfig,
    detect_semantic_gates_dense_bk,
    init_table_exploration_state,
    sample_single_intervention_dense_bk,
)
from hydra3_tpu.tpu_buffers import (
    ContiguousCriticReplayRing,
    CriticReplayGroup,
    TerminalVerifiedRing,
)
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    _build_otb_phi_state_tb,
    _extract_cert_top_mask,
    _flat_raw_k_split_bounds,
    _flat_slice_span,
    _flat_slice_start,
    _flat_total_words,
    _make_lean_raw1_slices,
    _unpack_flat_raw1_actor_packed_split_bf16,
    build_commitment_gate_q_beh_bk,
    make_initial_train_state,
    pack_rollout_infer_params,
    stamp_delta_u4,
)

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from train_tpu_v72 import create_mahcu_tpu_pool  # type: ignore[import-not-found]


def _align128(n_words: int) -> int:
    return ((int(n_words) + 127) // 128) * 128


def _make_raw_k_slices(
    k_steps: int, bc: int, *, wire_version: int = 6, packed_tok_pub: bool = False
) -> dict[str, Any]:
    """Build exact 128-u32-aligned `flat_raw_k_slices` dict matching Wave-145D C++ contract."""
    m = int(k_steps) * int(bc)
    max_ev = default_max_events_for_wire(wire_version)
    cur = 0

    def _take(raw_words: int) -> tuple[int, int]:
        nonlocal cur
        s = cur
        e = cur + _align128(raw_words)
        cur = e
        return (s, e)

    out: dict[str, Any] = {}
    if packed_tok_pub:
        out["tok_meta_u16"] = _take((m * TOK_META_ROWS * 128) // 2)
    else:
        out["tok_pub_pad128_u16"] = _take((m * 39 * 128) // 2)
    out["priv_extra_u16"] = _take((m * 39 * PRIV_EXTRA_COLS) // 2)
    if wire_has_tok_ext(wire_version):
        out["tok_ext_u16"] = _take((m * 39 * TOK_EXT_COLS_V73) // 2)
    if packed_tok_pub:
        out["tok_tile_u32"] = _take(m * TOK_TILE_U32_COLS)
    out["events_u32"] = _take(m * max_ev)
    out["event_lens"] = _take(m)
    cur = ((cur + 1023) // 1024) * 1024
    out["desc_bk"] = _take((m * 32 * 16) // 4)
    out["legal_counts"] = _take(m)
    out["b1_cd1_u8"] = _take(m * 37)
    out["b2_wait_u32"] = _take(m * 6)
    out["b2_danger_u32"] = _take(m * 6)
    out["actor_seat"] = _take(m)
    out["total_words"] = (0, cur)
    out["wire_version"] = int(wire_version)
    out["max_events"] = int(max_ev)
    if packed_tok_pub:
        out["packed_tok_pub"] = True
    return out


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.dtype(jnp.bfloat16)).view(np.uint16)


def _make_synthetic_packed_batch(
    batch_size: int, seed: int = 145
) -> tuple[np.ndarray, np.ndarray, jax.Array]:
    """Generate rich random bit-packed `(tok_tile_u32, tok_meta_u16)` + exact unpacked BF16."""
    rng = np.random.default_rng(seed)
    b = int(batch_size)
    tile = np.zeros((b, TOK_TILE_U32_COLS), dtype=np.uint32)

    # Populate w0..w7 across all 34 tiles (rows 0..31 in S0/S1, rows 32..33 in S2[0..15]).
    w_all = rng.integers(0, 1 << 32, size=(b, 8, 34), dtype=np.uint32)
    # Keep col108 in 0..4 and valid_b active on most tiles for realistic density.
    w_all[:, 0, :] |= np.uint32(1)
    for w in range(4):
        tile[:, w * 32 : (w + 1) * 32] = w_all[:, w, :32]
        tile[:, 256 + w * 2 : 256 + w * 2 + 2] = w_all[:, w, 32:34]
    for w in range(4):
        tile[:, 128 + w * 32 : 128 + (w + 1) * 32] = w_all[:, 4 + w, :32]
        tile[:, 256 + (4 + w) * 2 : 256 + (4 + w) * 2 + 2] = w_all[:, 4 + w, 32:34]

    # S2[100] = inv_du_f32 (realistic 1 / unseen_draws)
    inv_du = rng.uniform(0.01, 0.25, size=(b,)).astype(np.float32)
    tile[:, 256 + 100] = inv_du.view(np.uint32)

    # S2[96..99] = dama_row_ids[16] initialized to 0xFF, populate 4 active dama slots + dense col112.
    tile[:, 256 + 96 : 256 + 100] = np.uint32(0xFFFFFFFF)
    c112_vals = np.zeros((b, 34), dtype=np.float32)
    for bi in range(b):
        chosen_rows = rng.choice(34, size=6, replace=False)
        for slot_i, r_idx in enumerate(chosen_rows[:4].tolist()):
            val_112 = float(rng.choice([0.0, 0.25, 0.5, 1.0]))
            c112_vals[bi, r_idx] = val_112
            lo16 = int(_f32_to_bf16_u16(np.float32(val_112)))
            hi16 = int(_f32_to_bf16_u16(np.float32(rng.uniform(0.0, 1.0))))
            tile[bi, 256 + 16 + slot_i] = np.uint32(lo16 | (hi16 << 16))
            id_w = 256 + 96 + (slot_i >> 2)
            sh = (slot_i & 3) * 8
            tile[bi, id_w] = (tile[bi, id_w] & ~np.uint32(0xFF << sh)) | np.uint32(r_idx << sh)
        for r_idx in chosen_rows[4:].tolist():
            c112_vals[bi, r_idx] = 1.0
        for r_idx in range(34):
            u16 = int(_f32_to_bf16_u16(np.float32(c112_vals[bi, r_idx])))
            sh = 16 if (r_idx & 1) else 0
            tile[bi, 256 + 104 + (r_idx >> 1)] |= np.uint32(u16 << sh)

    meta_f32 = rng.uniform(-0.5, 1.2, size=(b, TOK_META_ROWS, 128)).astype(np.float32)
    # Put clean binary/threshold values on key seat & match columns.
    meta_f32[:, 0, 4] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 1:4, 26] = rng.choice([0.0, 1.0], size=(b, 3)).astype(np.float32)
    meta_f32[:, 1:4, 33] = rng.choice([0.0, 0.25, 0.5, 0.75], size=(b, 3)).astype(np.float32)
    meta_f32[:, 4, 1] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 4, 2] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 4, 9] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 4, 10] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 4, 89] = rng.uniform(0.0, 1.0, size=(b,)).astype(np.float32)
    meta_f32[:, 4, 114:117] = rng.choice([0.0, 1.0], size=(b, 3)).astype(np.float32)
    # Clean suit-discard & meld-suit columns for S3 permutation tests.
    meta_f32[:, 0:4, 45:48] = rng.uniform(0.0, 1.0, size=(b, 4, 3)).astype(np.float32)
    for k_c, s_c in ((65, 66), (71, 72), (77, 78), (83, 84)):
        present = rng.choice([0.0, 1.0], size=(b, 4)).astype(np.float32)
        meta_f32[:, 0:4, k_c] = present
        suits = rng.integers(0, 4, size=(b, 4)).astype(np.float32) / np.float32(3.0)
        meta_f32[:, 0:4, s_c] = np.where(present > 0.0, suits, np.float32(0.0))

    meta_u16 = _f32_to_bf16_u16(meta_f32)
    tok_unpacked = unpack_tok_pub_packed_jax(jnp.asarray(tile), jnp.asarray(meta_u16))
    return tile, meta_u16, tok_unpacked


def _make_tiny_model_cfgs(wire_version: int = 6) -> tuple[V72ModelConfig, V72ModelConfig]:
    actor_cfg = V72ModelConfig(
        preset="tiny_test",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        wire_version=wire_version,
    )
    privq_cfg = V72ModelConfig(
        preset="tiny_test",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        wire_version=wire_version,
    )
    return actor_cfg, privq_cfg


def _assert_raises(exc_type: type[BaseException], match: str, fn: Any) -> None:
    try:
        fn()
    except exc_type as exc:
        assert match in str(exc), f"Expected {match!r} in {str(exc)!r}"
        return
    raise AssertionError(f"Expected {exc_type.__name__} matching {match!r}")


def _check_raw1_split_bounds_and_lean_slices_packed(wire_version: int) -> None:
    """Verify 7.8x smaller BF16 token prefix + intact lean b1/b2 strip + seat preservation (v6 & v8)."""
    bc = 128
    sl_unpacked = _make_raw_k_slices(1, bc, wire_version=wire_version, packed_tok_pub=False)
    sl_packed = _make_raw_k_slices(1, bc, wire_version=wire_version, packed_tok_pub=True)

    ok_u, _, n_tok_bf_u, _, _, s_tail_u = _flat_raw_k_split_bounds(sl_unpacked, bc)
    ok_p, s_meta_p, n_meta_bf_p, s_priv_p, n_priv_bf_p, s_tail_p = _flat_raw_k_split_bounds(
        sl_packed, bc
    )
    assert ok_u and ok_p
    assert n_tok_bf_u == bc * 39 * 128
    assert n_meta_bf_p == bc * TOK_META_ROWS * 128
    assert abs((n_tok_bf_u / n_meta_bf_p) - 7.8) < 1e-12
    assert s_meta_p == 0
    assert s_priv_p >= _flat_slice_span(sl_packed, "tok_meta_u16")
    assert n_priv_bf_p == bc * 39 * PRIV_EXTRA_COLS
    assert s_tail_p < s_tail_u
    assert _flat_slice_start(sl_packed, "tok_tile_u32") == s_tail_p

    can_lean, lean, lean_end, orig_seat_s, lean_seat_s, seat_span = _make_lean_raw1_slices(
        sl_packed, bc
    )
    assert can_lean is True
    assert lean["packed_tok_pub"] is True
    assert lean_end <= orig_seat_s
    assert lean_seat_s >= s_tail_p
    assert seat_span == bc
    saved_bytes = (_flat_total_words(sl_packed) - lean_end) * 4
    assert saved_bytes == bc * (37 + 6 + 6) * 4  # Exact 196 B/lane stripped!

    # Populate a raw1 slab, relocate actor_seat as host does, and verify unpack parity!
    raw_u32 = np.zeros((_flat_total_words(sl_packed),), dtype=np.uint32)
    tile_np, meta_u16, _ = _make_synthetic_packed_batch(bc, seed=70 + wire_version)
    s_m = _flat_slice_start(lean, "tok_meta_u16")
    raw_u32[s_m : s_m + (bc * TOK_META_ROWS * 128) // 2] = meta_u16.view(np.uint32).reshape(-1)
    s_t = _flat_slice_start(lean, "tok_tile_u32")
    raw_u32[s_t : s_t + bc * TOK_TILE_U32_COLS] = tile_np.reshape(-1)
    seats_np = np.arange(bc, dtype=np.int32) & 3
    raw_u32[orig_seat_s : orig_seat_s + bc] = seats_np.view(np.uint32)
    # Non-overlapping lean seat relocation leaves orig_seat_s intact while populating lean_seat_s.
    np.copyto(raw_u32[lean_seat_s:lean_end], raw_u32[orig_seat_s : orig_seat_s + seat_span])
    assert np.array_equal(raw_u32[orig_seat_s : orig_seat_s + bc].view(np.int32), seats_np)

    bf16_d = jnp.asarray(raw_u32[:s_tail_p].view(np.dtype(jnp.bfloat16)))
    tail_d = jnp.asarray(raw_u32[s_tail_p:lean_end])
    out_tile, out_meta, _, _, _, _ = _unpack_flat_raw1_actor_packed_split_bf16(
        bf16_d, tail_d, bc, lean, wire_version=wire_version
    )
    assert np.array_equal(np.asarray(out_tile), tile_np)
    assert np.array_equal(np.asarray(jax.lax.bitcast_convert_type(out_meta, jnp.uint16)), meta_u16)


__all__ = [
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "TOK_EXT_COLS_V73",
    "TOK_META_ROWS",
    "TOK_TILE_U32_COLS",
    "WIRE_VERSION_V8",
    "WIRE_VERSION_V72",
    "WIRE_VERSION_V73",
    "_BUILD_TPU_DIR",
    "_REPO_ROOT",
    "_SCRIPTS_DIR",
    "Any",
    "ContiguousCriticReplayRing",
    "CriticReplayGroup",
    "Hydra3TpuTrainer",
    "PackedRolloutGroup",
    "Path",
    "SingleIntervConfig",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "_align128",
    "_assert_raises",
    "_build_otb_phi_state_tb",
    "_check_raw1_split_bounds_and_lean_slices_packed",
    "_extract_cert_top_mask",
    "_f32_to_bf16_u16",
    "_flat_raw_k_split_bounds",
    "_flat_slice_span",
    "_flat_slice_start",
    "_flat_total_words",
    "_make_lean_raw1_slices",
    "_make_raw_k_slices",
    "_make_synthetic_packed_batch",
    "_make_tiny_model_cfgs",
    "_unpack_flat_raw1_actor_packed_split_bf16",
    "annotations",
    "build_commitment_gate_q_beh_bk",
    "create_mahcu_tpu_pool",
    "default_max_events_for_wire",
    "detect_semantic_gates_dense_bk",
    "forward_model",
    "init_model_params",
    "init_table_exploration_state",
    "jax",
    "jnp",
    "make_initial_train_state",
    "np",
    "os",
    "pack_rollout_infer_params",
    "sample_single_intervention_dense_bk",
    "stamp_delta_u4",
    "sys",
    "tempfile",
    "time",
    "unpack_tok_pub_packed_jax",
    "wire_has_tok_ext",
]
