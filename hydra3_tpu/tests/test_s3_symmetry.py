"""Pure-CPU unit tests for the standalone online S_3 suit symmetry module (wire_version=6, 7).

Tests all 6 S_3 permutations (plus all 36 group-closure pairs) across all 7 wire tensor
types on both synthetic edge-case tensors and live `wire_version=7` batches encoded by
`MahCuTpuPool`.
"""

from __future__ import annotations

# ruff: noqa: E402
import importlib
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
for _ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
    if _ext_dir.is_dir() and str(_ext_dir) not in sys.path:
        sys.path.append(str(_ext_dir))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    LEGACY_V5_PUBLIC_WIRE_WIDTH,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    build_edge_type_39x39,
)
from hydra3_tpu.model import _decode_chi_geom_onehot
from hydra3_tpu.rl_loss import unpack_b2_bits
from hydra3_tpu.s3_symmetry import (
    GREEN_COL_IDX,
    GREEN_FACES,
    MELD_KIND_COLS,
    MELD_SUIT_COLS,
    S3_ACTION_ID_LUT,
    S3_COMPOSE,
    S3_DESC_FACE_LUT,
    S3_GREEN_MASK_34,
    S3_INV_PERM_IDS,
    S3_INV_PERMS,
    S3_MELD_SUIT_IDX_LUT,
    S3_MELD_SUIT_LUT,
    S3_NUM_PERMS,
    S3_PERMS,
    S3_TILE37_GATHER,
    S3_TILE37_LUT,
    S3_TOKEN39_GATHER,
    SUIT_DISC_COL_START,
    compose_perm_id,
    invert_perm_id,
    permute_b1_cd1,
    permute_b2_mask_u32,
    permute_desc_bk,
    permute_events_u32,
    permute_priv_extra,
    permute_privq_batch,
    permute_tok_ext,
    permute_tok_pub,
)


def _pack_pub_event(
    rel_seat: int,
    kind: int,
    tile37: int,
    post_riichi: int = 0,
    turn_bucket: int = 0,
    meld_lo: int = 0,
    reserved: int = 0,
) -> np.uint32:
    """Pack a `PublicEventV72` bitfield matching `token_wire_v72.hpp:60-68`."""
    word = (
        (rel_seat & 0x3)
        | ((kind & 0xF) << 2)
        | ((tile37 & 0x3F) << 6)
        | ((post_riichi & 0x1) << 12)
        | ((turn_bucket & 0x7) << 13)
        | ((meld_lo & 0x3F) << 16)
        | ((reserved & 0x3FF) << 22)
    )
    return np.uint32(word)


def _tile37_to_face_np(tile37: np.ndarray) -> np.ndarray:
    face = np.where(tile37 < 34, tile37, -1)
    face = np.where(tile37 == 34, 4, face)
    face = np.where(tile37 == 35, 13, face)
    face = np.where(tile37 == 36, 22, face)
    return face


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _bit_equal(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> bool:
    """Exact bit-for-bit equality check across BF16, FP32, and integer arrays."""
    na = np.asarray(a)
    nb = np.asarray(b)
    if na.shape != nb.shape or na.dtype != nb.dtype:
        return False
    if na.dtype == np.dtype(jnp.bfloat16):
        return bool(
            np.array_equal(
                np.ascontiguousarray(na).view(np.uint16),
                np.ascontiguousarray(nb).view(np.uint16),
            )
        )
    if na.dtype == np.float32:
        return bool(
            np.array_equal(
                np.ascontiguousarray(na).view(np.uint32),
                np.ascontiguousarray(nb).view(np.uint32),
            )
        )
    return bool(np.array_equal(na, nb))


def _popcount_u32(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.uint32)
    v = v - ((v >> np.uint32(1)) & np.uint32(0x55555555))
    v = (v & np.uint32(0x33333333)) + ((v >> np.uint32(2)) & np.uint32(0x33333333))
    return (((v + (v >> np.uint32(4))) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> (
        np.uint32(24)
    )


def _import_mahcu_tpu_ext() -> Any:
    return importlib.import_module("_mahcu_tpu_ext")


def test_static_tables_and_group_axioms() -> None:
    """Verify table shapes/dtypes, S_3 group axioms, and 39x39 graph-edge equivariance."""
    expected_perms = np.array(
        [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]],
        dtype=np.int32,
    )
    assert S3_PERMS.shape == (6, 3) and S3_PERMS.dtype == jnp.int32
    assert S3_INV_PERMS.shape == (6, 3) and S3_INV_PERMS.dtype == jnp.int32
    assert S3_INV_PERM_IDS.shape == (6,) and S3_INV_PERM_IDS.dtype == jnp.int32
    assert S3_COMPOSE.shape == (6, 6) and S3_COMPOSE.dtype == jnp.int32
    assert S3_TOKEN39_GATHER.shape == (6, 39) and S3_TOKEN39_GATHER.dtype == jnp.int32
    assert S3_TILE37_GATHER.shape == (6, 37) and S3_TILE37_GATHER.dtype == jnp.int32
    assert S3_TILE37_LUT.shape == (6, 64) and S3_TILE37_LUT.dtype == jnp.uint32
    assert S3_DESC_FACE_LUT.shape == (6, 64) and S3_DESC_FACE_LUT.dtype == jnp.int32
    assert S3_ACTION_ID_LUT.shape == (6, 128) and S3_ACTION_ID_LUT.dtype == jnp.int32
    assert S3_MELD_SUIT_IDX_LUT.shape == (6, 4) and S3_MELD_SUIT_IDX_LUT.dtype == jnp.int32
    assert S3_MELD_SUIT_LUT.shape == (6, 4) and S3_MELD_SUIT_LUT.dtype == jnp.float32
    assert S3_GREEN_MASK_34.shape == (34,) and S3_GREEN_MASK_34.dtype == jnp.float32
    assert np.array_equal(np.asarray(S3_PERMS), expected_perms)

    # Exact inverses and group associativity over all 6^3 = 216 triples.
    for p in range(S3_NUM_PERMS):
        inv_p = int(invert_perm_id(p))
        assert int(compose_perm_id(inv_p, p)) == 0
        assert int(compose_perm_id(p, inv_p)) == 0
        for s in range(3):
            assert int(S3_INV_PERMS[p, int(S3_PERMS[p, s])]) == s
            assert int(S3_PERMS[p, int(S3_INV_PERMS[p, s])]) == s
        for p2 in range(S3_NUM_PERMS):
            for p3 in range(S3_NUM_PERMS):
                lhs = int(compose_perm_id(p3, compose_perm_id(p2, p)))
                rhs = int(compose_perm_id(compose_perm_id(p3, p2), p))
                assert lhs == rhs

    # Verify the 39x39 Graph-Bias edge matrix is strictly S_3-equivariant.
    edge39 = build_edge_type_39x39()
    for p in range(S3_NUM_PERMS):
        g = np.asarray(S3_TOKEN39_GATHER[p], dtype=np.int32)
        assert np.array_equal(edge39[np.ix_(g, g)], edge39), f"Graph edge matrix not S3-inv p={p}"


def _build_synthetic_tok_pub(rng: np.random.Generator, B: int, cols: int) -> np.ndarray:
    """Construct synthetic tok_pub [B, 39, cols] covering Trap #2, Trap #3, and col 95."""
    tok = rng.normal(0.0, 0.5, size=(B, SEQ_LEN, cols)).astype(np.float32)

    # Stamp canonical green mask on col 95 for rows 0..33 on active lanes [0..B-2].
    tok[:, :34, GREEN_COL_IDX] = 0.0
    for gf in GREEN_FACES:
        tok[:-1, gf, GREEN_COL_IDX] = 1.0

    # Trap #2: distinct per-suit discard fractions in rows 34..37, cols 45..48.
    for b in range(B - 1):
        for rel in range(4):
            raw = rng.integers(1, 9, size=(4,)).astype(np.float32)
            tok[b, 34 + rel, SUIT_DISC_COL_START : SUIT_DISC_COL_START + 4] = raw / np.sum(raw)

    # Trap #3: mix empty melds (0.0), Man (0/3), Pin (1/3), Sou (2/3), and Honor (1.0)
    # across all 4 seats (rows 34..37) and all 4 meld slots (cols {65/66, 71/72, 77/78, 83/84}).
    kind_choices = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    suit_choices = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float32)
    for b in range(B - 1):
        for rel in range(4):
            row = 34 + rel
            # Guarantee every meld type appears deterministically in batch 0.
            for m in range(4):
                ck = MELD_KIND_COLS[m]
                cs = MELD_SUIT_COLS[m]
                if b == 0 and rel == 0:
                    # Empty, Man, Pin, Honor
                    kinds = (0.0, 0.25, 0.50, 1.0)
                    suits = (0.0, 0.0, 1.0 / 3.0, 1.0)
                    tok[b, row, ck] = kinds[m]
                    tok[b, row, cs] = suits[m]
                elif b == 0 and rel == 1:
                    # Sou, Empty, Honor, Man
                    kinds = (0.75, 0.0, 0.50, 0.25)
                    suits = (2.0 / 3.0, 0.0, 1.0, 0.0)
                    tok[b, row, ck] = kinds[m]
                    tok[b, row, cs] = suits[m]
                else:
                    k_idx = int(rng.integers(0, len(kind_choices)))
                    tok[b, row, ck] = kind_choices[k_idx]
                    if k_idx == 0:
                        tok[b, row, cs] = 0.0
                    else:
                        tok[b, row, cs] = suit_choices[int(rng.integers(0, len(suit_choices)))]

    # Make the final lane [B-1] an exact zero-padded lane to verify zero-pad preservation.
    tok[-1, :, :] = 0.0
    return tok


def test_synthetic_tok_pub_all_traps_and_dtypes() -> None:
    """Verify tok_pub across C in {112, 128}, BF16/U16/F32, Trap #2, Trap #3, and col 95."""
    rng = np.random.default_rng(202601)
    B = 4
    perms_np = np.asarray(S3_PERMS, dtype=np.int32)

    for cols in (PUBLIC_WIRE_WIDTH, LEGACY_V5_PUBLIC_WIRE_WIDTH):
        tok_f32 = _build_synthetic_tok_pub(rng, B, cols)
        variants: list[tuple[str, jax.Array]] = [
            ("bf16", jnp.asarray(tok_f32, dtype=jnp.bfloat16)),
            ("u16", jnp.asarray(_f32_to_bf16_u16(tok_f32), dtype=jnp.uint16)),
            ("f32", jnp.asarray(tok_f32, dtype=jnp.float32)),
        ]
        for dt_name, tok in variants:
            for preserve_green in (True, False):
                # 1. p == 0 is bit-for-bit identical.
                out0 = permute_tok_pub(tok, 0, preserve_green_mask=preserve_green)
                assert _bit_equal(out0, tok), f"tok_pub C={cols} {dt_name} p=0 not bit-identical"

                # 2. Exact inverse across all 6 permutations + Trap #2/#3/col 95 checks.
                for p in range(S3_NUM_PERMS):
                    inv_p = int(invert_perm_id(p))
                    y = permute_tok_pub(tok, p, preserve_green_mask=preserve_green)
                    rt = permute_tok_pub(y, inv_p, preserve_green_mask=preserve_green)
                    assert _bit_equal(rt, tok), (
                        f"tok_pub C={cols} {dt_name} green={preserve_green} p={p} round-trip failed"
                    )

                    y_f = (
                        _bf16_u16_to_f32(np.asarray(y))
                        if dt_name == "u16"
                        else np.asarray(y, dtype=np.float32)
                    )
                    x_f = (
                        _bf16_u16_to_f32(np.asarray(tok))
                        if dt_name == "u16"
                        else np.asarray(tok, dtype=np.float32)
                    )

                    # Zero-padded final lane must remain strictly all zeros.
                    assert float(np.max(np.abs(y_f[-1]))) == 0.0

                    # Honors (27..33) and match row (38) remain bit-identical.
                    assert np.array_equal(y_f[:, 27:34, :], x_f[:, 27:34, :])
                    assert np.array_equal(y_f[:, 38, :], x_f[:, 38, :])

                    # Col 95 (is_green_face) behavior under both modes.
                    if preserve_green:
                        expected_g = np.asarray(S3_GREEN_MASK_34, dtype=np.float32)
                        for b in range(B - 1):
                            assert np.array_equal(y_f[b, :34, GREEN_COL_IDX], expected_g)
                    else:
                        new_sou = int(perms_np[p, 2])
                        exp_moved = np.zeros((34,), dtype=np.float32)
                        for r in (1, 2, 3, 5, 7):
                            exp_moved[new_sou * 9 + r] = 1.0
                        exp_moved[32] = 1.0
                        for b in range(B - 1):
                            assert np.array_equal(y_f[b, :34, GREEN_COL_IDX], exp_moved)

                    # Trap #2: suit_disc_cnt cols 45..47 remap per S3_PERMS[p]; col 48 fixed.
                    for old_s in range(3):
                        new_s = int(perms_np[p, old_s])
                        assert np.array_equal(
                            y_f[:, 34:38, SUIT_DISC_COL_START + new_s],
                            x_f[:, 34:38, SUIT_DISC_COL_START + old_s],
                        )
                    assert np.array_equal(
                        y_f[:, 34:38, SUIT_DISC_COL_START + 3],
                        x_f[:, 34:38, SUIT_DISC_COL_START + 3],
                    )

                    # Trap #3: meld suit cols {66, 72, 78, 84} remap ONLY on present suited melds.
                    for ck, cs in zip(MELD_KIND_COLS, MELD_SUIT_COLS):
                        for b in range(B - 1):
                            for row in range(34, 38):
                                kv = float(x_f[b, row, ck])
                                sv_in = float(x_f[b, row, cs])
                                sv_out = float(y_f[b, row, cs])
                                if kv <= 0.0:
                                    # Empty meld must never be corrupted to 1/3 or 2/3.
                                    assert sv_out == 0.0, f"Empty meld corrupted at p={p}: {sv_out}"
                                else:
                                    old_s = round(sv_in * 3.0)
                                    if old_s == 3:
                                        assert sv_out == 1.0, f"Honor meld corrupted at p={p}"
                                    else:
                                        new_s = int(perms_np[p, old_s])
                                        assert round(sv_out * 3.0) == new_s, (
                                            f"Suited meld mismatch p={p}: {old_s}->{new_s}, "
                                            f"got {sv_out}"
                                        )

                # 3. Full 36-pair group closure apply(p2, apply(p1, x)) == apply(p2 o p1, x).
                for p1 in range(S3_NUM_PERMS):
                    y1 = permute_tok_pub(tok, p1, preserve_green_mask=preserve_green)
                    for p2 in range(S3_NUM_PERMS):
                        y21 = permute_tok_pub(y1, p2, preserve_green_mask=preserve_green)
                        q = int(compose_perm_id(p2, p1))
                        yq = permute_tok_pub(tok, q, preserve_green_mask=preserve_green)
                        assert _bit_equal(y21, yq), (
                            f"tok_pub closure failed C={cols} {dt_name} green={preserve_green} "
                            f"p1={p1} p2={p2} q={q}"
                        )


def test_synthetic_tok_ext_priv_extra_b1_b2() -> None:
    """Verify tok_ext, priv_extra, b1_cd1_u8, and b2_u32 across all 6 perms & 36 closures."""
    rng = np.random.default_rng(202602)
    B = 5
    perms_np = np.asarray(S3_PERMS, dtype=np.int32)

    tok_ext_f32 = rng.normal(0.0, 1.0, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32)
    priv_ex_f32 = rng.normal(0.0, 1.0, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)
    tok_ext_bf = jnp.asarray(tok_ext_f32, dtype=jnp.bfloat16)
    tok_ext_u16 = jnp.asarray(_f32_to_bf16_u16(tok_ext_f32), dtype=jnp.uint16)
    priv_ex_bf = jnp.asarray(priv_ex_f32, dtype=jnp.bfloat16)
    priv_ex_u16 = jnp.asarray(_f32_to_bf16_u16(priv_ex_f32), dtype=jnp.uint16)

    # b1_cd1_u8: realistic counts in 0..4 on black tiles 0..33 and 0..1 on red fives 34..36.
    b1_np = np.zeros((B, 4, 37), dtype=np.uint8)
    b1_np[:, :, :34] = rng.integers(0, 5, size=(B, 4, 34), dtype=np.uint8)
    b1_np[:, :, 34:37] = rng.integers(0, 2, size=(B, 4, 3), dtype=np.uint8)
    b1 = jnp.asarray(b1_np, dtype=jnp.uint8)

    # b2_u32: pack distinct 9-bit patterns in man/pin/sou, honors 27..31 in lo, and bits 32..33 +
    # sentinel upper bits in hi.
    b2_np = np.zeros((B, 3, 2), dtype=np.uint32)
    b2_np[:, :, 0] = rng.integers(0, 1 << 32, size=(B, 3), dtype=np.uint64).astype(np.uint32)
    b2_np[:, :, 1] = rng.integers(0, 4, size=(B, 3), dtype=np.uint32) | np.uint32(0xA5000000)
    # Guarantee explicit single-bit patterns for 1m (bit 0), 9p (bit 17), 5s (bit 22), East (27),
    # Haku (31), Hatsu (hi bit 0), Chun (hi bit 1).
    b2_np[0, 0, 0] = np.uint32((1 << 0) | (1 << 17) | (1 << 22) | (1 << 27) | (1 << 31))
    b2_np[0, 0, 1] = np.uint32(0x3)
    b2 = jnp.asarray(b2_np, dtype=jnp.uint32)
    b2_unpacked_ref = np.asarray(unpack_b2_bits(b2), dtype=np.float32)

    for fn, arr in (
        (permute_tok_ext, tok_ext_bf),
        (permute_tok_ext, tok_ext_u16),
        (permute_priv_extra, priv_ex_bf),
        (permute_priv_extra, priv_ex_u16),
        (permute_b1_cd1, b1),
        (permute_b2_mask_u32, b2),
    ):
        assert _bit_equal(fn(arr, 0), arr), f"{fn.__name__} p=0 identity failed"
        for p in range(S3_NUM_PERMS):
            inv_p = int(invert_perm_id(p))
            y = fn(arr, p)
            assert _bit_equal(fn(y, inv_p), arr), f"{fn.__name__} p={p} inverse failed"
        for p1 in range(S3_NUM_PERMS):
            y1 = fn(arr, p1)
            for p2 in range(S3_NUM_PERMS):
                q = int(compose_perm_id(p2, p1))
                assert _bit_equal(fn(y1, p2), fn(arr, q)), f"{fn.__name__} closure {p1},{p2}"

    # Verify exact semantic mapping for b1_cd1_u8 and b2_u32.
    for p in range(S3_NUM_PERMS):
        b1_p = np.asarray(permute_b1_cd1(b1, p))
        assert np.array_equal(b1_p[:, :, 27:34], b1_np[:, :, 27:34])
        assert np.array_equal(np.sum(b1_p, axis=-1), np.sum(b1_np, axis=-1))
        for old_s in range(3):
            new_s = int(perms_np[p, old_s])
            assert np.array_equal(b1_p[:, :, 34 + new_s], b1_np[:, :, 34 + old_s])
            assert np.array_equal(
                b1_p[:, :, new_s * 9 : (new_s + 1) * 9],
                b1_np[:, :, old_s * 9 : (old_s + 1) * 9],
            )

        b2_p = permute_b2_mask_u32(b2, p)
        b2_p_np = np.asarray(b2_p)
        # Upper bits 27..31 of lo and all 32 bits of hi must be bit-for-bit untouched.
        assert np.array_equal(
            b2_p_np[:, :, 0] & np.uint32(0xF8000000),
            b2_np[:, :, 0] & np.uint32(0xF8000000),
        )
        assert np.array_equal(b2_p_np[:, :, 1], b2_np[:, :, 1])
        # Exact popcount conservation on lo and hi.
        assert np.array_equal(_popcount_u32(b2_p_np[:, :, 0]), _popcount_u32(b2_np[:, :, 0]))
        # Exact equivariance with rl_loss.unpack_b2_bits!
        gather34 = np.asarray(S3_TOKEN39_GATHER[p, :34], dtype=np.int32)
        assert np.array_equal(np.asarray(unpack_b2_bits(b2_p)), b2_unpacked_ref[:, :, gather34])


def test_synthetic_events_u32_and_desc_bk() -> None:
    """Verify events_u32 (T=72, 96) and desc_bk (all dtypes + sentinels + zero-pad)."""
    rng = np.random.default_rng(202603)
    B = 4
    perms_np = np.asarray(S3_PERMS, dtype=np.int32)

    # 1. events_u32 for both T=72 (v6) and T=96 (v7).
    for t_ev in (MAX_EVENTS_V72, MAX_EVENTS_V73):
        ev_np = np.zeros((B, t_ev), dtype=np.uint32)
        # Slot 0: pad word 0x00000000 (must stay 0x00000000!)
        ev_np[:, 0] = np.uint32(0)
        # Slot 1: DiscTed of 1m (tile37=0, meld_lo=0) -> meld_lo must stay 0!
        ev_np[:, 1] = _pack_pub_event(rel_seat=1, kind=1, tile37=0, post_riichi=1, turn_bucket=3)
        # Slot 2: DiscTsumo of red 0p (tile37=35, meld_lo=0)
        ev_np[:, 2] = _pack_pub_event(rel_seat=2, kind=2, tile37=35, post_riichi=0, turn_bucket=5)
        # Slot 3: Chi on 1m-2m-3m called on 1m (tile37=0, meld_lo=0!)
        ev_np[:, 3] = _pack_pub_event(rel_seat=3, kind=3, tile37=0, meld_lo=0, turn_bucket=2)
        # Slot 4: Chi on 4p-0p-6p called on red 0p (tile37=35 -> face 13, meld_lo=12)
        ev_np[:, 4] = _pack_pub_event(rel_seat=0, kind=3, tile37=35, meld_lo=12, turn_bucket=4)
        # Slot 5: Chi on 7s-8s-9s called on 9s (tile37=26, meld_lo=24)
        ev_np[:, 5] = _pack_pub_event(rel_seat=1, kind=3, tile37=26, meld_lo=24, turn_bucket=6)
        # Slot 6: Pon of red 0s (tile37=36, meld_lo=22)
        ev_np[:, 6] = _pack_pub_event(rel_seat=2, kind=4, tile37=36, meld_lo=22, turn_bucket=3)
        # Slot 7: Daiminkan of 1m (tile37=0, meld_lo=0)
        ev_np[:, 7] = _pack_pub_event(rel_seat=3, kind=5, tile37=0, meld_lo=0, turn_bucket=7)
        # Slot 8: Kakan of Hatsu (tile37=32, meld_lo=32) — honor stays fixed!
        ev_np[:, 8] = _pack_pub_event(rel_seat=0, kind=6, tile37=32, meld_lo=32, turn_bucket=4)
        # Slot 9: Ankan of red 0m (tile37=34, meld_lo=4)
        ev_np[:, 9] = _pack_pub_event(rel_seat=1, kind=7, tile37=34, meld_lo=4, turn_bucket=5)
        # Slot 10: Riichi decl on 5s (tile37=22, meld_lo=0)
        ev_np[:, 10] = _pack_pub_event(rel_seat=2, kind=8, tile37=22, meld_lo=0, post_riichi=1)
        # Slot 11: DoraReveal of East (tile37=27, meld_lo=0)
        ev_np[:, 11] = _pack_pub_event(rel_seat=0, kind=9, tile37=27, meld_lo=0)
        # Slot 12: Sentinel tile37=37 on DiscTed -> stays 37
        ev_np[:, 12] = _pack_pub_event(rel_seat=1, kind=1, tile37=37, meld_lo=0, reserved=0x155)
        # Random extra events in slots 13..30
        for b in range(B):
            for t in range(13, 31):
                kd = int(rng.integers(1, 10))
                t37 = int(rng.integers(0, 37))
                mlo = 0
                if kd == 3:
                    suit = int(rng.integers(0, 3))
                    lo_r = int(rng.integers(0, 7))
                    mlo = suit * 9 + lo_r
                    t37 = mlo + int(rng.integers(0, 3))
                elif kd in (4, 5, 6, 7):
                    mlo = int(_tile37_to_face_np(np.asarray(t37)))
                ev_np[b, t] = _pack_pub_event(
                    rel_seat=int(rng.integers(0, 4)),
                    kind=kd,
                    tile37=t37,
                    post_riichi=int(rng.integers(0, 2)),
                    turn_bucket=int(rng.integers(0, 8)),
                    meld_lo=mlo,
                )

        ev = jnp.asarray(ev_np, dtype=jnp.uint32)
        assert _bit_equal(permute_events_u32(ev, 0), ev)

        for p in range(S3_NUM_PERMS):
            inv_p = int(invert_perm_id(p))
            y = permute_events_u32(ev, p)
            assert _bit_equal(permute_events_u32(y, inv_p), ev)
            yn = np.asarray(y, dtype=np.uint32)
            # Padding zeros remain exactly 0.
            assert np.all(yn[:, 0] == 0)
            assert np.all(yn[:, 31:] == 0)
            # Non-meld events keep meld_lo == 0.
            for slot in (1, 2, 10, 11, 12):
                assert np.all(((yn[:, slot] >> np.uint32(16)) & np.uint32(0x3F)) == 0)
            # Reserved bits and non-tile fields untouched everywhere.
            keep_mask = np.uint32(0xFFC0F03F)
            assert np.array_equal(yn & keep_mask, ev_np & keep_mask)
            # Chi geometry `face(tile37) - meld_lo` strictly preserved on all Chi events.
            for slot in (3, 4, 5):
                t_in = ((ev_np[:, slot] >> np.uint32(6)) & np.uint32(0x3F)).astype(np.int32)
                m_in = ((ev_np[:, slot] >> np.uint32(16)) & np.uint32(0x3F)).astype(np.int32)
                t_out = ((yn[:, slot] >> np.uint32(6)) & np.uint32(0x3F)).astype(np.int32)
                m_out = ((yn[:, slot] >> np.uint32(16)) & np.uint32(0x3F)).astype(np.int32)
                assert np.array_equal(
                    _tile37_to_face_np(t_out) - m_out, _tile37_to_face_np(t_in) - m_in
                )
            # Honor Kakan (slot 8) and Honor DoraReveal (slot 11) and sentinel 37 (slot 12) untouched.
            assert np.array_equal(yn[:, 8], ev_np[:, 8])
            assert np.array_equal(yn[:, 11], ev_np[:, 11])
            assert np.array_equal(yn[:, 12], ev_np[:, 12])

        for p1 in range(S3_NUM_PERMS):
            y1 = permute_events_u32(ev, p1)
            for p2 in range(S3_NUM_PERMS):
                q = int(compose_perm_id(p2, p1))
                assert _bit_equal(permute_events_u32(y1, p2), permute_events_u32(ev, q))

    # 2. desc_bk [B, 32, 16] across signed (int8, int16, int32) and unsigned (uint8) dtypes.
    desc_i32 = np.zeros((B, 32, 16), dtype=np.int32)
    for b in range(B):
        # Slot 0: Discard 1m (action=0, kind=1, src=4, pri=0, rem=[0, -1, -1, -1])
        desc_i32[b, 0] = [0, 1, 4, 0, 0, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 0]
        # Slot 1: Discard red 0p (action=35, kind=1, src=4, pri=13, pri_red=1, rem=[13, -1, -1, -1])
        desc_i32[b, 1] = [35, 1, 4, 13, 1, 0, 0, 13, -1, -1, -1, 1, 0, 0, 0, 0]
        # Slot 2: Discard Honor Chun (action=33, kind=1, src=4, pri=33, rem=[33, -1, -1, -1])
        desc_i32[b, 2] = [33, 1, 4, 33, 0, 0, 0, 33, -1, -1, -1, 0, 0, 0, 0, 0]
        # Slot 3: Chi-L on 4m with 5m,6m (action=78, kind=4, src=3, pri=3, rem=[4, 5, -1, -1])
        desc_i32[b, 3] = [78, 4, 3, 3, 0, 0, 0, 4, 5, -1, -1, 0, 0, 0, 0, 1]
        # Slot 4: Chi-M on 5p with 4p,6p (action=80, kind=4, src=3, pri=13, rem=[12, 14, -1, -1])
        desc_i32[b, 4] = [80, 4, 3, 13, 0, 0, 0, 12, 14, -1, -1, 0, 0, 0, 0, 1]
        # Slot 5: Chi-R on 9s with 7s,8s (action=82, kind=4, src=3, pri=26, rem=[24, 25, -1, -1])
        desc_i32[b, 5] = [82, 4, 3, 26, 0, 0, 0, 24, 25, -1, -1, 0, 0, 0, 0, 1]
        # Slot 6: Ankan on 2s (action=37+19=56, kind=7, src=4, pri=-1, rem=[19, 19, 19, 19])
        desc_i32[b, 6] = [56, 7, 4, -1, 0, 0, 0, 19, 19, 19, 19, 0, 0, 0, 0, 0]
        # Slot 7: Fused Riichi discard red 0s (action=87+36=123, kind=3, pri=22, rem=[22,-1,-1,-1])
        desc_i32[b, 7] = [123, 3, 4, 22, 1, 0, 1, 22, -1, -1, -1, 1, 0, 0, 0, 0]
        # Slot 8: Pass (action=84, kind=0, src=4, pri=-1, rem=[-1,-1,-1,-1])
        desc_i32[b, 8] = [84, 0, 4, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0]
        # Slot 9: Synthetic sentinel face=34 in pri/rem (must stay 34!)
        desc_i32[b, 9] = [86, 12, 4, 34, 0, 0, 0, 34, -1, -1, -1, 0, 0, 0, 0, 0]
        # Slots 10..31: exact zero-padded slots (all 16 bytes == 0, matching MahCuTpuPool!)

    for dt in (jnp.int8, jnp.int16, jnp.int32):
        desc = jnp.asarray(desc_i32, dtype=dt)
        chi_ref = np.asarray(_decode_chi_geom_onehot(desc.astype(jnp.int32)))
        for remap_act in (True, False):
            assert _bit_equal(permute_desc_bk(desc, 0, remap_action_id=remap_act), desc)
            for p in range(S3_NUM_PERMS):
                inv_p = int(invert_perm_id(p))
                y = permute_desc_bk(desc, p, remap_action_id=remap_act)
                assert y.dtype == dt
                assert _bit_equal(permute_desc_bk(y, inv_p, remap_action_id=remap_act), desc)
                yn = np.asarray(y, dtype=np.int32)
                # Zero-padded slots 10..31 stay strictly all zeros.
                assert np.all(yn[:, 10:, :] == 0)
                # Honor slot 2, Pass slot 8, sentinel-34 slot 9 remain unchanged.
                assert np.array_equal(yn[:, 2], desc_i32[:, 2])
                assert np.array_equal(yn[:, 8], desc_i32[:, 8])
                assert np.array_equal(yn[:, 9], desc_i32[:, 9])
                # Chi geometry one-hot is 100% invariant under S_3!
                assert np.array_equal(
                    np.asarray(_decode_chi_geom_onehot(y.astype(jnp.int32))), chi_ref
                )
                # Check action_id remapping vs preservation.
                if remap_act:
                    assert int(yn[0, 0, 0]) == int(perms_np[p, 0]) * 9
                    assert int(yn[0, 1, 0]) == 34 + int(perms_np[p, 1])
                    assert int(yn[0, 6, 0]) == 37 + int(perms_np[p, 2]) * 9 + 1
                    assert int(yn[0, 7, 0]) == 121 + int(perms_np[p, 2])
                else:
                    assert np.array_equal(yn[:, :, 0], desc_i32[:, :, 0])
            for p1 in range(S3_NUM_PERMS):
                y1 = permute_desc_bk(desc, p1, remap_action_id=remap_act)
                for p2 in range(S3_NUM_PERMS):
                    q = int(compose_perm_id(p2, p1))
                    assert _bit_equal(
                        permute_desc_bk(y1, p2, remap_action_id=remap_act),
                        permute_desc_bk(desc, q, remap_action_id=remap_act),
                    )

    # Unsigned uint8 sentinel=255 check (plus 2D chosen_desc [B, 16]).
    desc_u8_np = np.where(desc_i32 < 0, 255, desc_i32).astype(np.uint8)
    desc_u8 = jnp.asarray(desc_u8_np, dtype=jnp.uint8)
    chosen_u8 = desc_u8[:, 3, :]  # [B, 16]
    for p in range(S3_NUM_PERMS):
        inv_p = int(invert_perm_id(p))
        y_u8 = permute_desc_bk(desc_u8, p)
        assert y_u8.dtype == jnp.uint8
        assert _bit_equal(permute_desc_bk(y_u8, inv_p), desc_u8)
        assert np.all(np.asarray(y_u8)[:, 8, 3] == 255)
        assert np.all(np.asarray(y_u8)[:, 8, 7:11] == 255)
        y_ch = permute_desc_bk(chosen_u8, p)
        assert y_ch.shape == (B, 16) and y_ch.dtype == jnp.uint8
        assert _bit_equal(permute_desc_bk(y_ch, inv_p), chosen_u8)


def test_jit_batched_per_sample_and_privq_batch() -> None:
    """Verify @jax.jit, ambiguous batch sizes B in {3, 4, 32, 39}, and permute_privq_batch."""
    rng = np.random.default_rng(202604)

    @jax.jit
    def _jit_batch_perm(batch: dict[str, Any], perm_ids: jax.Array) -> dict[str, Any]:
        return permute_privq_batch(batch, perm_ids)

    # Test ambiguous batch sizes colliding with 3 opps, 4 b1 rows, 32 cands, and 39 tokens!
    for B in (3, 4, 32, 39):
        perm_ids = jnp.asarray(np.arange(B, dtype=np.int32) % S3_NUM_PERMS, dtype=jnp.int32)
        inv_ids = invert_perm_id(perm_ids)

        tok_pub = jnp.asarray(
            _build_synthetic_tok_pub(rng, B, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16
        )
        tok_ext = jnp.asarray(
            rng.normal(0.0, 1.0, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)), dtype=jnp.bfloat16
        )
        priv_ex = jnp.asarray(
            rng.normal(0.0, 1.0, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)), dtype=jnp.bfloat16
        )
        cand_feat = jnp.asarray(
            rng.normal(0.0, 1.0, size=(B, 32, CAND_FEAT_COLS_V73)), dtype=jnp.bfloat16
        )
        events = jnp.zeros((B, MAX_EVENTS_V73), dtype=jnp.uint32)
        events = events.at[:, 0].set(_pack_pub_event(1, 3, 13, meld_lo=12))
        events = events.at[:, 1].set(_pack_pub_event(2, 1, 34, meld_lo=0))
        desc_bk = jnp.zeros((B, 32, 16), dtype=jnp.int8)
        desc_bk = desc_bk.at[:, 0, :].set(
            jnp.asarray([78, 4, 3, 3, 0, 0, 0, 4, 5, -1, -1, 0, 0, 0, 0, 1], dtype=jnp.int8)
        )
        chosen_desc = desc_bk[:, 0, :]
        b1 = jnp.asarray(rng.integers(0, 4, size=(B, 4, 37), dtype=np.uint8), dtype=jnp.uint8)
        b2_w = jnp.asarray(
            rng.integers(0, 1 << 27, size=(B, 3, 2), dtype=np.uint32), dtype=jnp.uint32
        )
        b2_d = jnp.asarray(
            rng.integers(0, 1 << 27, size=(B, 3, 2), dtype=np.uint32), dtype=jnp.uint32
        )
        returns = jnp.asarray(rng.normal(0.0, 1.0, size=(B,)), dtype=jnp.float32)

        batch: dict[str, Any] = {
            "tok_pub_bf16": tok_pub,
            "tok_ext_bf16": tok_ext,
            "priv_extra_bf16": priv_ex,
            "events_u32": events,
            "desc_bk": desc_bk,
            "chosen_desc_i8": chosen_desc,
            "b1_cd1_u8": b1,
            "b2_wait_u32": b2_w,
            "b2_danger_u32": b2_d,
            "cand_feat_bf16": cand_feat,
            "returns": returns,
            "optional_none": None,
        }
        perm_b = _jit_batch_perm(batch, perm_ids)
        rt_b = _jit_batch_perm(perm_b, inv_ids)

        # Exact round-trip on every tensor & untouched passthrough on invariant fields.
        for k, v in batch.items():
            if v is None:
                assert perm_b[k] is None and rt_b[k] is None
            else:
                assert _bit_equal(rt_b[k], v), f"B={B} key={k} round-trip failed"
        assert _bit_equal(perm_b["cand_feat_bf16"], cand_feat)
        assert _bit_equal(perm_b["returns"], returns)

        # Per-sample slice matches scalar permute_* bit-for-bit (catches any B==3/4/32/39 bug!).
        for b in (0, 1, B - 1):
            pb = int(perm_ids[b])
            assert _bit_equal(perm_b["tok_pub_bf16"][b], permute_tok_pub(tok_pub[b], pb))
            assert _bit_equal(perm_b["tok_ext_bf16"][b], permute_tok_ext(tok_ext[b], pb))
            assert _bit_equal(perm_b["priv_extra_bf16"][b], permute_priv_extra(priv_ex[b], pb))
            assert _bit_equal(perm_b["events_u32"][b], permute_events_u32(events[b], pb))
            assert _bit_equal(perm_b["desc_bk"][b], permute_desc_bk(desc_bk[b], pb))
            assert _bit_equal(perm_b["chosen_desc_i8"][b], permute_desc_bk(chosen_desc[b], pb))
            assert _bit_equal(perm_b["b1_cd1_u8"][b], permute_b1_cd1(b1[b], pb))
            assert _bit_equal(perm_b["b2_wait_u32"][b], permute_b2_mask_u32(b2_w[b], pb))
            assert _bit_equal(perm_b["b2_danger_u32"][b], permute_b2_mask_u32(b2_d[b], pb))

    # Verify scalar perm_id works directly on permute_privq_batch too.
    scalar_p = permute_privq_batch(batch, 3)
    scalar_rt = permute_privq_batch(scalar_p, int(invert_perm_id(3)))
    for k, v in batch.items():
        if v is not None:
            assert _bit_equal(scalar_rt[k], v), f"scalar permute_privq_batch key={k} failed"


def test_real_mahcu_tpu_pool_wire_v7() -> None:
    """Verify exact round-trip & conservation laws on real wire_version=7 MahCuTpuPool batches."""
    mext = _import_mahcu_tpu_ext()
    B = 16
    pool = mext.MahCuTpuPool(
        _TABLES_DIR,
        batch_per_cohort=B,
        num_cohorts=1,
        num_threads=2,
        seed=7321,
        privq_factorization_a=True,
        wire_version=WIRE_VERSION_V73,
    )
    pool.reset_cohort(0, True, True)
    rng = np.random.default_rng(7321)

    # Step 64 ticks, preferring call actions (kind in 4..6) when legal so real melds, rivers,
    # events, tok_ext, priv_extra, desc_bk, b1_cd1_u8, and b2 masks are richly populated.
    for _ in range(64):
        v_step = pool.views(0)
        lcs = np.asarray(v_step["legal_counts"], dtype=np.int32)
        dbk = np.asarray(v_step["desc_bk"], dtype=np.int8)
        aids = np.asarray(v_step["cand_action_id_bk"], dtype=np.int32)
        chosen = np.zeros((B,), dtype=np.int32)
        for b in range(B):
            lc = max(1, int(lcs[b]))
            call_slots = [k for k in range(lc) if int(dbk[b, k, 1]) in (4, 5, 6)]
            slot = call_slots[0] if call_slots else int(rng.integers(0, lc))
            chosen[b] = int(aids[b, slot])
        pool.step_and_encode(0, chosen, encode_priv=True, auto_reset=True, skip_compact=True)

    view = pool.views(0)
    tok_pub_u16 = jnp.asarray(np.array(view["tok_pub_pad128_u16"], copy=True), dtype=jnp.uint16)
    tok_ext_u16 = jnp.asarray(np.array(view["tok_ext_u16"], copy=True), dtype=jnp.uint16)
    priv_extra_u16 = jnp.asarray(np.array(view["priv_extra_u16"], copy=True), dtype=jnp.uint16)
    events_u32 = jnp.asarray(np.array(view["events_u32"], copy=True), dtype=jnp.uint32)
    event_lens = np.array(view["event_lens"], dtype=np.int32, copy=True)
    desc_bk = jnp.asarray(np.array(view["desc_bk"], copy=True), dtype=jnp.int8)
    legal_counts = np.array(view["legal_counts"], dtype=np.int32, copy=True)
    b1_cd1_u8 = jnp.asarray(np.array(view["b1_cd1_u8"], copy=True), dtype=jnp.uint8)
    b2_wait_u32 = jnp.asarray(
        np.ascontiguousarray(view["b2_wait_u64"], dtype=np.uint64).view(np.uint32).reshape(B, 3, 2),
        dtype=jnp.uint32,
    )
    b2_danger_u32 = jnp.asarray(
        np.ascontiguousarray(view["b2_danger_u64"], dtype=np.uint64)
        .view(np.uint32)
        .reshape(B, 3, 2),
        dtype=jnp.uint32,
    )
    cand_feat_u16 = jnp.asarray(np.array(view["cand_feat_u16"], copy=True), dtype=jnp.uint16)

    # Sanity-check that real game state populated non-trivial wire tensors.
    tok_pub_f32_ref = _bf16_u16_to_f32(np.asarray(tok_pub_u16))
    tok_ext_f32_ref = _bf16_u16_to_f32(np.asarray(tok_ext_u16))
    priv_ex_f32_ref = _bf16_u16_to_f32(np.asarray(priv_extra_u16))
    assert float(np.sum(tok_pub_f32_ref[:, :34, 0])) > 0.0
    assert float(np.sum(tok_pub_f32_ref[:, 34:38, 45:48])) > 0.0
    assert bool(np.any(np.asarray(events_u32) != 0))
    assert bool(np.any(np.asarray(tok_ext_u16) != 0))
    assert bool(np.any(np.asarray(priv_extra_u16) != 0))
    assert int(np.sum(np.asarray(b1_cd1_u8))) > 0

    real_batch: dict[str, Any] = {
        "tok_pub_pad128_u16": tok_pub_u16,
        "tok_ext_u16": tok_ext_u16,
        "priv_extra_u16": priv_extra_u16,
        "events_u32": events_u32,
        "desc_bk": desc_bk,
        "b1_cd1_u8": b1_cd1_u8,
        "b2_wait_u32": b2_wait_u32,
        "b2_danger_u32": b2_danger_u32,
        "cand_feat_u16": cand_feat_u16,
    }
    perms_np = np.asarray(S3_PERMS, dtype=np.int32)
    chi_ref = np.asarray(_decode_chi_geom_onehot(desc_bk.astype(jnp.int32)))
    b2_w_unpacked_ref = np.asarray(unpack_b2_bits(b2_wait_u32))
    b2_d_unpacked_ref = np.asarray(unpack_b2_bits(b2_danger_u32))
    green_ref = np.asarray(S3_GREEN_MASK_34, dtype=np.float32)

    # 1. Verify all 6 scalar permutations on real wire_version=7 state.
    for p in range(S3_NUM_PERMS):
        inv_p = int(invert_perm_id(p))
        perm_b = permute_privq_batch(real_batch, p, preserve_green_mask=True)
        rt_b = permute_privq_batch(perm_b, inv_p, preserve_green_mask=True)

        if p == 0:
            for k, v in real_batch.items():
                assert _bit_equal(perm_b[k], v), f"Real v7 p=0 not bit-identical on {k}"

        for k, v in real_batch.items():
            assert _bit_equal(rt_b[k], v), f"Real v7 p={p} round-trip failed on {k}"

        # Conservation laws on tok_pub.
        tp_f = _bf16_u16_to_f32(np.asarray(perm_b["tok_pub_pad128_u16"]))
        # Hero hand tile counts & seen tile sums conserved per game.
        assert np.allclose(
            np.sum(tp_f[:, :34, 0], axis=-1), np.sum(tok_pub_f32_ref[:, :34, 0], axis=-1), atol=1e-5
        )
        assert np.allclose(
            np.sum(tp_f[:, :34, 4], axis=-1), np.sum(tok_pub_f32_ref[:, :34, 4], axis=-1), atol=1e-5
        )
        # Green mask col 95 stays strictly canonical on all active games.
        for b in range(B):
            assert np.array_equal(tp_f[b, :34, GREEN_COL_IDX], green_ref)
        # Trap #2: suit discard count sums conserved & permuted per S3_PERMS[p].
        assert np.allclose(
            np.sum(tp_f[:, 34:38, 45:48], axis=-1),
            np.sum(tok_pub_f32_ref[:, 34:38, 45:48], axis=-1),
            atol=1e-5,
        )
        for old_s in range(3):
            new_s = int(perms_np[p, old_s])
            assert np.array_equal(
                tp_f[:, 34:38, SUIT_DISC_COL_START + new_s],
                tok_pub_f32_ref[:, 34:38, SUIT_DISC_COL_START + old_s],
            )
        # Trap #3: meld presence & empty/honor/suited meld invariants.
        for ck, cs in zip(MELD_KIND_COLS, MELD_SUIT_COLS):
            assert np.array_equal(tp_f[:, 34:38, ck], tok_pub_f32_ref[:, 34:38, ck])
            present_m = tok_pub_f32_ref[:, 34:38, ck] > 0.0
            assert np.all(tp_f[:, 34:38, cs][~present_m] == 0.0)
            old_suit_i = np.rint(tok_pub_f32_ref[:, 34:38, cs] * 3.0).astype(np.int32)
            honor_m = present_m & (old_suit_i == 3)
            assert np.all(tp_f[:, 34:38, cs][honor_m] == 1.0)
            suited_m = present_m & (old_suit_i < 3)
            if bool(np.any(suited_m)):
                new_suit_i = np.rint(tp_f[:, 34:38, cs] * 3.0).astype(np.int32)
                assert np.array_equal(new_suit_i[suited_m], perms_np[p, old_suit_i[suited_m]])

        # Conservation laws on tok_ext and priv_extra.
        te_f = _bf16_u16_to_f32(np.asarray(perm_b["tok_ext_u16"]))
        pe_f = _bf16_u16_to_f32(np.asarray(perm_b["priv_extra_u16"]))
        assert np.array_equal(te_f[:, 27:, :], tok_ext_f32_ref[:, 27:, :])
        assert np.array_equal(pe_f[:, 27:, :], priv_ex_f32_ref[:, 27:, :])
        assert np.allclose(
            np.sum(te_f[:, :34, :], axis=1), np.sum(tok_ext_f32_ref[:, :34, :], axis=1), atol=1e-4
        )
        assert np.allclose(
            np.sum(pe_f[:, :34, :], axis=1), np.sum(priv_ex_f32_ref[:, :34, :], axis=1), atol=1e-4
        )

        # events_u32 padding zeros & kind/Chi geometry invariants.
        ev_p = np.asarray(perm_b["events_u32"], dtype=np.uint32)
        ev_ref = np.asarray(events_u32, dtype=np.uint32)
        for b in range(B):
            el = int(event_lens[b])
            assert np.all(ev_p[b, el:] == 0)
        assert np.array_equal(ev_p & np.uint32(0xFFC0F03F), ev_ref & np.uint32(0xFFC0F03F))

        # desc_bk zero-padded slots & Chi geometry conserved.
        db_p = np.asarray(perm_b["desc_bk"], dtype=np.int8)
        for b in range(B):
            lc = int(legal_counts[b])
            assert np.all(db_p[b, lc:, :] == 0)
        assert np.array_equal(
            np.asarray(_decode_chi_geom_onehot(perm_b["desc_bk"].astype(jnp.int32))), chi_ref
        )

        # b1_cd1_u8 row sums and red-five totals conserved.
        b1_p = np.asarray(perm_b["b1_cd1_u8"], dtype=np.uint8)
        b1_ref = np.asarray(b1_cd1_u8, dtype=np.uint8)
        assert np.array_equal(np.sum(b1_p, axis=-1), np.sum(b1_ref, axis=-1))
        assert np.array_equal(
            np.sum(b1_p[:, :, 34:37], axis=-1), np.sum(b1_ref[:, :, 34:37], axis=-1)
        )

        # b2 wait/danger popcounts conserved and unpack_b2_bits equivariant.
        gather34 = np.asarray(S3_TOKEN39_GATHER[p, :34], dtype=np.int32)
        b2w_p = np.asarray(perm_b["b2_wait_u32"], dtype=np.uint32)
        b2d_p = np.asarray(perm_b["b2_danger_u32"], dtype=np.uint32)
        assert np.array_equal(_popcount_u32(b2w_p), _popcount_u32(np.asarray(b2_wait_u32)))
        assert np.array_equal(_popcount_u32(b2d_p), _popcount_u32(np.asarray(b2_danger_u32)))
        assert np.array_equal(
            np.asarray(unpack_b2_bits(perm_b["b2_wait_u32"])), b2_w_unpacked_ref[:, :, gather34]
        )
        assert np.array_equal(
            np.asarray(unpack_b2_bits(perm_b["b2_danger_u32"])), b2_d_unpacked_ref[:, :, gather34]
        )

    # 2. Verify mixed per-sample perm_ids [B] round-trip cleanly on the real v7 batch.
    mixed_p = jnp.asarray(np.arange(B, dtype=np.int32) % S3_NUM_PERMS, dtype=jnp.int32)
    mixed_out = permute_privq_batch(real_batch, mixed_p, preserve_green_mask=True)
    mixed_rt = permute_privq_batch(mixed_out, invert_perm_id(mixed_p), preserve_green_mask=True)
    for k, v in real_batch.items():
        assert _bit_equal(mixed_rt[k], v), f"Real v7 mixed per-sample round-trip failed on {k}"


def main() -> int:
    tests = (
        test_static_tables_and_group_axioms,
        test_synthetic_tok_pub_all_traps_and_dtypes,
        test_synthetic_tok_ext_priv_extra_b1_b2,
        test_synthetic_events_u32_and_desc_bk,
        test_jit_batched_per_sample_and_privq_batch,
        test_real_mahcu_tpu_pool_wire_v7,
    )
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} S_3 symmetry tests PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
