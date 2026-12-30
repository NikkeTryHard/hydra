"""Packing, static tables and tile-selection utilities for S39 TPU v6e kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.config import RED5_FACES, SEQ_LEN

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _build_packed_128_tables(
    edge_type_39: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build static [128, 128] 3-game edge/mask + MXU one-hot tables (zero gather/scatter!)."""
    et = np.asarray(edge_type_39, dtype=np.int32)
    n_edges = int(np.max(et)) + 1
    edge_128 = np.full((128, 128), n_edges, dtype=np.int32)
    mask_128 = np.full((128, 128), -1.0e9, dtype=np.float32)
    for g in range(3):
        o = g * 39
        edge_128[o : o + 39, o : o + 39] = et
        mask_128[o : o + 39, o : o + 39] = 0.0
    for r in range(117, 128):
        mask_128[r, r] = 0.0
    # [E, 16384] exact 0/1 indicator for zero-gather MXU b_graph expansion
    e128_oh = np.zeros((n_edges, 128 * 128), dtype=np.float32)
    flat_e128 = edge_128.reshape(-1)
    for e in range(n_edges):
        e128_oh[e, flat_e128 == e] = 1.0
    # [1521, E] exact FP32 indicator for 3-block diagonal fold -> zero-scatter d_b_graph
    e39_oh = np.zeros((39 * 39, n_edges), dtype=np.float32)
    flat_e39 = et.reshape(-1)
    for e in range(n_edges):
        e39_oh[flat_e39 == e, e] = 1.0
    return edge_128, mask_128, e128_oh, e39_oh


def pack_games_3_3d(x_b39w: jax.Array, align_sb: int = 8) -> tuple[jax.Array, int, int]:
    """Pack [B, 39, W] -> [n_sb3, 128, W] with n_sb3 aligned (align_sb=8 => M_pad % 1024 == 0)."""
    B, S, W = x_b39w.shape
    assert S == 39
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    if b_pad > B:
        x_b39w = jnp.pad(x_b39w, ((0, b_pad - B), (0, 0), (0, 0)))
    x_sb = x_b39w.reshape(n_sb, 117, W)
    x_sb = jnp.pad(x_sb, ((0, 0), (0, 11), (0, 0)))  # [n_sb, 128, W]
    return x_sb, n_sb, B


def unpack_games_3_3d(x_sb: jax.Array, n_sb: int, B: int) -> jax.Array:
    W = x_sb.shape[-1]
    return x_sb.reshape(n_sb, 128, W)[:, :117, :].reshape(n_sb * 3, 39, W)[:B]


# Legacy aliases preserved for backward compatibility with older tests/benchmarks
def pack_games_6_3d(x_b39w: jax.Array, align_sb: int = 4) -> tuple[jax.Array, int, int]:
    return pack_games_3_3d(x_b39w, align_sb=align_sb * 2)


def unpack_games_6_3d(x_sb: jax.Array, n_sb: int, B: int) -> jax.Array:
    return unpack_games_3_3d(x_sb, n_sb, B)


def _init_2sb_zero_blocks(q_mat, k_mat, v_mat, do_mat=None):
    """Pre-zero static off-diagonal zero blocks of [256, 256] BF16 pairing matrices ONCE."""
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    q_mat[0:128, 128:256] = z128
    q_mat[128:256, 0:128] = z128
    k_mat[0:64, 128:256] = z64
    k_mat[64:128, 0:128] = z64
    k_mat[128:192, 128:256] = z64
    k_mat[192:256, 0:128] = z64
    v_mat[0:64, 128:256] = z64
    v_mat[64:128, 0:128] = z64
    v_mat[128:192, 128:256] = z64
    v_mat[192:256, 0:128] = z64
    if do_mat is not None:
        do_mat[0:128, 128:256] = z128
        do_mat[128:256, 0:128] = z128


def _choose_head_sb_tile(n_sb: int) -> int:
    """Pick largest superblock tile in (8, 6, 4, 2, 1) cleanly dividing `n_sb` (zero HBM pad)."""
    for cand in (8, 6, 4, 2, 1):
        if n_sb % cand == 0:
            return cand
    return 1


def _build_pma4_valid_16x128() -> np.ndarray:
    """Static [16, 128] FP32 mask: 3 games x 4 PMA seeds on [0:39, 39:78, 78:117], 4 zero rows."""
    valid = np.zeros((16, 128), dtype=np.float32)
    for g in range(3):
        o = g * SEQ_LEN
        valid[g * 4 : (g + 1) * 4, o : o + SEQ_LEN] = 1.0
    return valid


_PMA4_VALID_16X128_NP = _build_pma4_valid_16x128()


def _build_belief_sb_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build static 8x128-aligned binary selection tables for packed 3-game BeliefHeads."""
    g_zr = np.zeros((40, 128), dtype=np.float32)
    s_r5_t = np.zeros((24, 128), dtype=np.float32)
    tile_mask = np.zeros((128, 128), dtype=np.float32)
    for g in range(3):
        o = g * SEQ_LEN
        tile_mask[o : o + 34, :] = 1.0
        for z in range(4):
            g_zr[g * 4 + z, o + 35 + z] = 1.0
        for r_idx, face in enumerate(RED5_FACES):
            g_zr[16 + r_idx * 8 + g, o + face] = 1.0
            s_r5_t[r_idx * 8 + g, o + 34 + r_idx] = 1.0
    return g_zr, s_r5_t, tile_mask


_BELIEF_G_ZR_NP, _BELIEF_S_R5_T_NP, _BELIEF_TILE_MASK_NP = _build_belief_sb_tables()
