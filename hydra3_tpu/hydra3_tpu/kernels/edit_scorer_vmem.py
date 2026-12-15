"""Wave-8 Rank 2 (Option A): 7-Game-Packed VMEM Pallas EditScorer for TPU v6e-1 Trillium.

Replaces Wave-7's `edit_scorer_sc.py` (which fell back to `jnp.searchsorted`, `51,082` scalar
`gather_fusion` ops, and 5x raw HBM `.at[spread_idx].add` scatter-adds) with two pure-VMEM
Pallas Mosaic TPU kernels using `256x256` MXU block-diagonal gathers (`M @ X`) and scatter-adds
(`M^T @ dY`):

1. `edit_scorer_all_k_vmem` (Actor F+B, Rollout, Sweep `actor_ema`/`privq_ema`, Eval):
   - Packs `bg = 28` (`4 x 7`) games per grid tile (`7 * 34 = 238 <= 256` tiles, `7 * 32 = 224 <= 256`
     candidates -> 88-93% MXU fill on `256x256` Trillium MXUs).
   - Projects `tiles` (`[1024, W]`), `seats` (`[128, W]`), and `glob` (`[32, W]`) ONCE inside VMEM.
   - Fuses `shared_tbl [35, W]` + `seat_proj [28, W]` + `glob_proj [7, W]` into a single
     `[128, W]` VMEM table (`40 + 32 + 8 + 48 = 128`, 100% 8-sublane aligned) so ONE
     `[256, 128] @ [128, W]` MXU matmul computes `p_shared + p_src + p_glob` simultaneously in
     forward and `d_shared_tbl` + `d_seat_proj` + `d_glob_proj` simultaneously in backward!
   - Runs full MLP tail (`silu -> w_mid + b_mid + res -> silu -> w_head_8`) strictly inside VMEM
     and writes ONLY `[n_tiles, 8, 1024]` FP32 head outputs (`2.36 MiB` at `B=2048`) to HBM.
   - Selective VMEM remat backward (`~15 MiB` VMEM, zero huge saved activations in HBM), zero
     `jnp.searchsorted`, zero HBM gather/scatter-add, zero SparseCore.
   - Accepts host-preformatted `desc_bk [B, 32, 16]` i8 directly (zero `gather_fusion.9`), with
     `gather_desc_bk` fallback when only compact `desc_i8` + `cand_offsets` + `legal_counts` are
     passed.

2. `edit_scorer_chosen_vmem` (PrivQCritic chosen-action training, 1 candidate per game):
   - Packs `bg = 112` (`16 x 7`) games per grid tile (`16` sub-blocks of `7` games -> `128`
     padded chosen rows, `2` halves of `56` games -> `224 <= 256` seats).
   - Gathers `t_pri`, `t_ed0`, `t_ed1` per 7-game sub-block via ONE stacked `[32, 256] @ [256, W]`
     MXU matmul (3x fewer MXU weight loads on `tiles_256` than separate gathers) and gathers
     `s_src` via TWO `[64, 256] @ [256, W]` MXU matmuls, then executes ALL dense projections and
     MLP layers on compact `[128, W]` / `[256, W]` rows inside VMEM.
   - Backward scatters gradients directly back into `d_tiles` via `M_3^T @ dT_32` and `d_seats`
     via `M_src^T @ d_ssrc` on the MXU with zero HBM scatter-add.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.lax as lax
import jax.numpy as jnp

from ..config import V72ModelConfig
from ..model import (
    ParamsDict,
    _bf16,
    _f32,
    _pack_shared_scorer_table,
    edit_scorer_forward,
)
from . import make_tpu_compiler_params, pl, pltpu

_K_MAX = 32
_G_SUB = 7           # 7 * 34 = 238 <= 256 tiles; 7 * 32 = 224 <= 256 candidates
_SB_PER_TILE_K = 4   # bg = 4 * 7 = 28 games -> 4 * 256 = 1024 cands = 8 * 128 native tile
_BG_ALL_K = _SB_PER_TILE_K * _G_SUB  # 28

_SB_PER_TILE_CH = 16  # bg = 16 * 7 = 112 games -> 16 * 8 = 128 chosen rows = 128 native lanes
_BG_CHOSEN = _SB_PER_TILE_CH * _G_SUB  # 112

_SHARED_ROWS = 35
_SHARED_PAD = 40     # 40 % 8 == 0; 40 + 32 (seats) + 8 (glob) + 48 (pad) = 128
_HEAD_CH_PAD = 8     # row 0 = w_out, rows 1..4 = w_q_rank4, rows 5..7 = zero pad


# ---------------------------------------------------------------------------
# Public Helper: Compact -> Dense [B, 32, 16] Descriptor Fallback
# ---------------------------------------------------------------------------


def gather_desc_bk(
    desc_i8: jax.Array,       # [TC, 16] i8
    cand_offsets: jax.Array,  # [B] i32
    legal_counts: jax.Array,  # [B] i32
) -> jax.Array:
    """Gather compact `[TC, 16]` descriptors into dense `[B, 32, 16]` i8 (fallback when host `desc_bk` omitted)."""
    TC = desc_i8.shape[0]
    slot_k = jnp.arange(_K_MAX, dtype=jnp.int32)[None, :]
    lc = jnp.clip(legal_counts.astype(jnp.int32), 0, _K_MAX)[:, None]
    offs = cand_offsets.astype(jnp.int32)[:, None]
    valid_bk = slot_k < lc
    flat_src = jnp.where(valid_bk, jnp.minimum(offs + slot_k, jnp.int32(max(TC - 1, 0))), jnp.int32(0))
    return desc_i8[flat_src]


# ---------------------------------------------------------------------------
# Internal Packing / Unpacking Helpers (100% Native (8, 128) Mosaic Shapes)
# ---------------------------------------------------------------------------


def _pack_shared_table_40(params: ParamsDict, *, fp32_matmul: bool) -> jax.Array:
    """Pack all 35 shared scorer embeddings into `[40, W]` (8-sublane aligned)."""
    if fp32_matmul:
        tbl35 = jnp.concatenate(
            [
                _f32(params["scorer.b"])[None, :],
                _f32(params["scorer.null_prim"])[None, :],
                _f32(params["scorer.null_seat"])[None, :],
                _f32(params["scorer.kind_emb"]),
                _f32(params["scorer.scal_emb"]),
                _f32(params["scorer.edit_cnt_emb"]),
                _f32(params["scorer.edit_red_emb"])[None, :],
            ],
            axis=0,
        )
        return jnp.pad(tbl35, ((0, _SHARED_PAD - _SHARED_ROWS), (0, 0)), constant_values=jnp.float32(0.0))
    tbl35 = _pack_shared_scorer_table(params)
    return jnp.pad(tbl35, ((0, _SHARED_PAD - _SHARED_ROWS), (0, 0)), constant_values=jnp.bfloat16(0.0))


def _pack_w_head_8(
    params: ParamsDict,
    *,
    use_q_rank4: bool,
    fp32_matmul: bool,
) -> jax.Array:
    """Pack `[w_out; w_q_rank4; zeros]` into `[8, W]` (row 0 = w_out, rows 1..4 = w_q_rank4)."""
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    W = params["scorer.w_out"].shape[0]
    w_out = params["scorer.w_out"].astype(mat_dtype)[None, :]  # [1, W]
    if use_q_rank4 and ("scorer.w_q_rank4" in params):
        w_q4 = params["scorer.w_q_rank4"].astype(mat_dtype)    # [4, W]
    else:
        w_q4 = jnp.zeros((4, W), dtype=mat_dtype)
    z3 = jnp.zeros((3, W), dtype=mat_dtype)
    return jnp.concatenate([w_out, w_q4, z3], axis=0)          # [8, W]


def _pack_desc_4words_u32(
    desc_i8: jax.Array,    # [..., 16] i8
    valid_mask: jax.Array, # [...] bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Endian-safe bit-pack of 16 signed int8 bytes + valid_bit (in unused byte 0) into 4 uint32 words."""
    d_u32 = lax.bitcast_convert_type(desc_i8.astype(jnp.int8), jnp.uint8).astype(jnp.uint32)
    v_u32 = valid_mask.astype(jnp.uint32)
    u32 = jnp.uint32
    w0 = v_u32 | (d_u32[..., 1] << u32(8)) | (d_u32[..., 2] << u32(16)) | (d_u32[..., 3] << u32(24))
    w1 = d_u32[..., 4] | (d_u32[..., 5] << u32(8)) | (d_u32[..., 6] << u32(16)) | (d_u32[..., 7] << u32(24))
    w2 = d_u32[..., 8] | (d_u32[..., 9] << u32(8)) | (d_u32[..., 10] << u32(16)) | (d_u32[..., 11] << u32(24))
    w3 = d_u32[..., 12] | (d_u32[..., 13] << u32(8)) | (d_u32[..., 14] << u32(16)) | (d_u32[..., 15] << u32(24))
    return w0, w1, w2, w3


def _pack_encoded_all_k(encoded: jax.Array, n_tiles: int, mat_dtype: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack `[B, 39, W]` into 7-game-aligned `(tiles [T,1024,W], seats [T,128,W], glob [T,32,W])`."""
    B, S, W = encoded.shape
    assert S == 39, f"Expected 39 tokens, got {S}"
    assert W % 128 == 0, f"Width W={W} must be divisible by 128 for Mosaic TPU"
    b_pad = n_tiles * _BG_ALL_K
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    enc_m = encoded.astype(mat_dtype)
    if b_pad > B:
        enc_m = jnp.pad(enc_m, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=zero_m)
    tiles = enc_m[:, 0:34, :].reshape(n_tiles, _SB_PER_TILE_K, _G_SUB * 34, W)
    tiles = jnp.pad(tiles, ((0, 0), (0, 0), (0, 256 - _G_SUB * 34), (0, 0)), constant_values=zero_m)
    tiles = tiles.reshape(n_tiles, _SB_PER_TILE_K * 256, W)

    seats = enc_m[:, 34:38, :].reshape(n_tiles, _SB_PER_TILE_K, _G_SUB * 4, W)
    seats = jnp.pad(seats, ((0, 0), (0, 0), (0, 32 - _G_SUB * 4), (0, 0)), constant_values=zero_m)
    seats = seats.reshape(n_tiles, _SB_PER_TILE_K * 32, W)

    glob = enc_m[:, 38:39, :].reshape(n_tiles, _SB_PER_TILE_K, _G_SUB, W)
    glob = jnp.pad(glob, ((0, 0), (0, 0), (0, 8 - _G_SUB), (0, 0)), constant_values=zero_m)
    glob = glob.reshape(n_tiles, _SB_PER_TILE_K * 8, W)
    return tiles, seats, glob


def _unpack_d_encoded_all_k(
    d_tiles: jax.Array,  # [n_tiles, 1024, W]
    d_seats: jax.Array,  # [n_tiles, 128, W]
    d_glob: jax.Array,   # [n_tiles, 32, W]
    B: int,
) -> jax.Array:
    """Inverse of `_pack_encoded_all_k`: reconstruct `[B, 39, W]` gradient."""
    n_tiles, _, W = d_tiles.shape
    b_pad = n_tiles * _BG_ALL_K
    dt = d_tiles.reshape(n_tiles, _SB_PER_TILE_K, 256, W)[:, :, : _G_SUB * 34, :].reshape(b_pad, 34, W)[:B]
    ds = d_seats.reshape(n_tiles, _SB_PER_TILE_K, 32, W)[:, :, : _G_SUB * 4, :].reshape(b_pad, 4, W)[:B]
    dg = d_glob.reshape(n_tiles, _SB_PER_TILE_K, 8, W)[:, :, :_G_SUB, :].reshape(b_pad, 1, W)[:B]
    return jnp.concatenate([dt, ds, dg], axis=1)


def _pack_desc_all_k(desc_bk: jax.Array, valid_bk: jax.Array, n_tiles: int) -> jax.Array:
    """Pack `desc_bk [B, 32, 16]` i8 + `valid_bk [B, 32]` bool -> `[n_tiles, 4, 8, 128]` uint32."""
    B = desc_bk.shape[0]
    b_pad = n_tiles * _BG_ALL_K
    w0, w1, w2, w3 = _pack_desc_4words_u32(desc_bk, valid_bk)  # each [B, 32] u32
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)                # [4, B, 32] u32
    if b_pad > B:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.uint32(0))
    # [4, n_tiles, 4_sb, 224] -> pad 224 -> 256 -> [n_tiles, 4, 1024] -> [n_tiles, 4, 8, 128]
    w_all = w_all.reshape(4, n_tiles, _SB_PER_TILE_K, _G_SUB * _K_MAX)
    w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, 0), (0, 256 - _G_SUB * _K_MAX)), constant_values=jnp.uint32(0))
    w_all = jnp.swapaxes(w_all, 0, 1).reshape(n_tiles, 4, 8, 128)
    return w_all


def _unpack_head_out_all_k(out_8x1024: jax.Array, B: int) -> tuple[jax.Array, jax.Array]:
    """Unpack `[n_tiles, 8, 1024]` f32 -> `(raw_out [B, 32], q_rk4_raw [B, 32, 4])`."""
    n_tiles = out_8x1024.shape[0]
    b_pad = n_tiles * _BG_ALL_K
    # [n_tiles, 8, 4_sb, 256] -> slice :224 -> [n_tiles, 8, 4_sb, 7, 32]
    trimmed = out_8x1024.reshape(n_tiles, _HEAD_CH_PAD, _SB_PER_TILE_K, 256)[:, :, :, : _G_SUB * _K_MAX]
    raw_out = trimmed[:, 0, :, :].reshape(b_pad, _K_MAX)[:B, :]
    q_rk4 = jnp.moveaxis(trimmed[:, 1:5, :, :].reshape(n_tiles, 4, _BG_ALL_K, _K_MAX), 1, -1).reshape(b_pad, _K_MAX, 4)[:B, :, :]
    return raw_out, q_rk4


def _pack_dy_all_k(
    d_raw_out: jax.Array,   # [B, 32] f32
    d_q_rk4: jax.Array,     # [B, 32, 4] f32
    valid_bk: jax.Array,    # [B, 32] bool
    n_tiles: int,
) -> jax.Array:
    """Pack `(d_raw_out [B, 32], d_q_rk4 [B, 32, 4])` masked by `valid_bk` -> `[n_tiles, 8, 1024]` f32."""
    B = d_raw_out.shape[0]
    b_pad = n_tiles * _BG_ALL_K
    vf = valid_bk.astype(jnp.float32)
    ch0 = (d_raw_out.astype(jnp.float32) * vf)[:, None, :]                 # [B, 1, 32]
    ch14 = jnp.moveaxis(d_q_rk4.astype(jnp.float32) * vf[..., None], -1, 1)  # [B, 4, 32]
    ch57 = jnp.zeros((B, 3, _K_MAX), dtype=jnp.float32)
    dy8 = jnp.concatenate([ch0, ch14, ch57], axis=1)                        # [B, 8, 32]
    if b_pad > B:
        dy8 = jnp.pad(dy8, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=jnp.float32(0.0))
    # [n_tiles, 4_sb, 7, 8, 32] -> [n_tiles, 8, 4_sb, 224] -> pad 256 -> [n_tiles, 8, 1024]
    dy8 = dy8.reshape(n_tiles, _SB_PER_TILE_K, _G_SUB, _HEAD_CH_PAD, _K_MAX)
    dy8 = jnp.transpose(dy8, (0, 3, 1, 2, 4)).reshape(n_tiles, _HEAD_CH_PAD, _SB_PER_TILE_K, _G_SUB * _K_MAX)
    dy8 = jnp.pad(dy8, ((0, 0), (0, 0), (0, 0), (0, 256 - _G_SUB * _K_MAX)), constant_values=jnp.float32(0.0))
    return dy8.reshape(n_tiles, _HEAD_CH_PAD, _SB_PER_TILE_K * 256)


# ---------------------------------------------------------------------------
# Intra-Kernel Zero-Spill Mosaic Decoder Helper (Pure 2D (R, 128) VPU Ops!)
# ---------------------------------------------------------------------------


def _decode_chunk_2d(
    w0: jax.Array,           # [R, 128] u32 (replicated across 128 lanes)
    w1: jax.Array,           # [R, 128] u32
    w2: jax.Array,           # [R, 128] u32
    w3: jax.Array,           # [R, 128] u32
    g_local: jax.Array,      # [R, 128] i32 (game index in 0..6 for tile/seat/glob offset)
    *,
    include_seat_glob_in_msh: bool,
    mat_dtype: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Decode `R` candidate descriptors strictly on `(R, 128)` tiles (ZERO `i1` reshapes, <= 18 VREGs).

    Returns:
      - `m_sh`: `[R, 128]` `mat_dtype` (shared features cols `0..34`; plus seat `40..67` & glob `72..78`
        when `include_seat_glob_in_msh=True`)
      - `pri_col`: `[R, 128]` `i32` (`g_local*34 + pri` when `valid & pri_ok`, else `-1`)
      - `ed0_col`: `[R, 128]` `i32` (`g_local*34 + rem_f0` when `valid & is_first[0]`, else `-1`)
      - `ed1_col`: `[R, 128]` `i32` (`g_local*34 + rem_f1` when `valid & is_first[1]`, else `-1`)
      - `src_col`: `[R, 128]` `i32` (`g_local*4 + src` when `valid & src_ok`, else `-1`)
      - `m_pri_ok`: `[R, 128]` `i32` (`1` iff `valid & pri_ok`, else `0`)
      - `m_ed0_ok`: `[R, 128]` `i32` (`1` iff `valid & is_first[0]`, else `0`)
      - `m_ed1_ok`: `[R, 128]` `i32` (`1` iff `valid & is_first[1]`, else `0`)
    """
    R = w0.shape[0]
    u32 = jnp.uint32
    cols128 = lax.broadcasted_iota(jnp.int32, (R, 128), 1)
    is_flag_col = (cols128 <= 2) | ((cols128 >= 16) & (cols128 <= 29))
    sh_amt = jnp.where(is_flag_col, cols128, 31).astype(u32)

    # Unpack w0: [valid | kind | src | pri]
    valid = (w0 & u32(0xFF)) != u32(0)
    raw_kind = ((w0 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    kind = jnp.where(raw_kind >= 128, 0, jnp.minimum(raw_kind, 12))
    raw_src = ((w0 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    src_ok = raw_src < 4
    raw_pri = ((w0 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    pri_ok = raw_pri < 34

    g_tile = g_local * 34
    pri_col = jnp.where(valid & pri_ok, g_tile + raw_pri, -1)
    src_col_rel = jnp.where(valid & src_ok, g_local * 4 + raw_src, -1)
    kind_col = jnp.where(valid, 3 + kind, -1)
    m_pri_ok = (valid & pri_ok).astype(jnp.int32)

    # Start bitmask for cols {0, 1, 2, 16..29}
    fb = u32(1)  # col 0: scorer.b
    fb = fb | ((~pri_ok).astype(u32) << u32(1))    # col 1: null_prim
    fb = fb | ((~src_ok).astype(u32) << u32(2))    # col 2: null_seat
    fb = fb | (src_ok.astype(u32) << u32(20))      # scal[4]: src_ok
    fb = fb | (pri_ok.astype(u32) << u32(21))      # scal[5]: pri_ok

    # Unpack w1: [flag4 | flag5 | flag6 | rem_f0]
    b4 = (w1 & u32(0xFF)).astype(jnp.int32)
    b5 = ((w1 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b6 = ((w1 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    rf0 = ((w1 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro0 = rf0 < 34
    fb = fb | ((pri_ok & (b4 > 0) & (b4 < 128)).astype(u32) << u32(16))  # scal[0]
    fb = fb | (((b5 > 0) & (b5 < 128)).astype(u32) << u32(17))           # scal[1]
    fb = fb | (((b6 > 0) & (b6 < 128)).astype(u32) << u32(18))           # scal[2]
    fb = fb | (ro0.astype(u32) << u32(22))                               # scal[6]: rem_ok[0]

    # Unpack w2: [rem_f1 | rem_f2 | rem_f3 | rem_r0]
    rf1 = (w2 & u32(0xFF)).astype(jnp.int32)
    rf2 = ((w2 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    rf3 = ((w2 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b11 = ((w2 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro1 = rf1 < 34
    ro2 = rf2 < 34
    ro3 = rf3 < 34
    rr0 = ro0 & (b11 > 0) & (b11 < 128)
    fb = fb | (ro1.astype(u32) << u32(23))  # scal[7]: rem_ok[1]
    fb = fb | (ro2.astype(u32) << u32(24))  # scal[8]: rem_ok[2]
    fb = fb | (ro3.astype(u32) << u32(25))  # scal[9]: rem_ok[3]
    fb = fb | (rr0.astype(u32) << u32(26))  # scal[10]: rem_r[0]

    # Unpack w3: [rem_r1 | rem_r2 | rem_r3 | flag15]
    b12 = (w3 & u32(0xFF)).astype(jnp.int32)
    b13 = ((w3 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b14 = ((w3 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b15 = ((w3 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    rr1 = ro1 & (b12 > 0) & (b12 < 128)
    rr2 = ro2 & (b13 > 0) & (b13 < 128)
    rr3 = ro3 & (b14 > 0) & (b14 < 128)
    fb = fb | (((b15 > 0) & (b15 < 128)).astype(u32) << u32(19))  # scal[3]: flag15
    fb = fb | (rr1.astype(u32) << u32(27))                        # scal[11]: rem_r[1]
    fb = fb | (rr2.astype(u32) << u32(28))                        # scal[12]: rem_r[2]
    fb = fb | (rr3.astype(u32) << u32(29))                        # scal[13]: rem_r[3]
    fb = jnp.where(valid, fb, u32(0))

    # Exact 4-slot deduplication (matches model.py:648-659 verbatim!)
    e01 = ro0 & ro1 & (rf0 == rf1)
    e02 = ro0 & ro2 & (rf0 == rf2)
    e03 = ro0 & ro3 & (rf0 == rf3)
    e12 = ro1 & ro2 & (rf1 == rf2)
    e13 = ro1 & ro3 & (rf1 == rf3)
    e23 = ro2 & ro3 & (rf2 == rf3)

    if0 = ro0
    if1 = ro1 & (~e01)
    if2 = ro2 & (~e02) & (~e12)
    if3 = ro3 & (~e03) & (~e13) & (~e23)

    ci0 = e01.astype(jnp.int32) + e02.astype(jnp.int32) + e03.astype(jnp.int32)
    ci1 = e12.astype(jnp.int32) + e13.astype(jnp.int32)
    ci2 = e23.astype(jnp.int32)

    hr0 = rr0 | (e01 & rr1) | (e02 & rr2) | (e03 & rr3)
    hr1 = rr1 | (e12 & rr2) | (e13 & rr3)
    hr2 = rr2 | (e23 & rr3)
    hr3 = rr3

    red_sum = (
        (valid & if0 & hr0).astype(jnp.int32)
        + (valid & if1 & hr1).astype(jnp.int32)
        + (valid & if2 & hr2).astype(jnp.int32)
        + (valid & if3 & hr3).astype(jnp.int32)
    )

    c0_col = jnp.where(valid & if0, 30 + ci0, -1)
    c1_col = jnp.where(valid & if1, 30 + ci1, -1)
    c2_col = jnp.where(valid & if2, 30 + ci2, -1)
    c3_col = jnp.where(valid & if3, 30, -1)

    ed0_col = jnp.where(valid & if0, g_tile + rf0, -1)
    ed1_col = jnp.where(valid & if1, g_tile + rf1, -1)
    m_ed0_ok = (valid & if0).astype(jnp.int32)
    m_ed1_ok = (valid & if1).astype(jnp.int32)

    # Assemble M_sh [R, 128] in exact int32 -> cast ONCE to mat_dtype
    m_sh_i = ((fb >> sh_amt) & u32(1)).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == kind_col).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == c0_col).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == c1_col).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == c2_col).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == c3_col).astype(jnp.int32)
    m_sh_i = m_sh_i + jnp.where(cols128 == 34, red_sum, 0)
    if include_seat_glob_in_msh:
        seat_col_msh = jnp.where(valid & src_ok, _SHARED_PAD + g_local * 4 + raw_src, -1)
        glob_col_msh = jnp.where(valid, (_SHARED_PAD + 32) + g_local, -1)
        m_sh_i = m_sh_i + (cols128 == seat_col_msh).astype(jnp.int32)
        m_sh_i = m_sh_i + (cols128 == glob_col_msh).astype(jnp.int32)

    return (
        m_sh_i.astype(mat_dtype),
        pri_col,
        ed0_col,
        ed1_col,
        src_col_rel,
        m_pri_ok,
        m_ed0_ok,
        m_ed1_ok,
    )


def _build_all_k_selectors(
    desc_ref,     # VMEM [4, 8, 128] u32
    w2d_buf,      # VMEM [4, 1024, 128] u32
    mpri_buf,     # VMEM [4, 256, 256] mat_dtype
    med_buf,      # VMEM [4, 256, 256] mat_dtype
    msh_buf,      # VMEM [4, 256, 128] mat_dtype
    *,
    mat_dtype: Any,
) -> None:
    """Decode `desc_ref [4, 8, 128]` into `mpri_buf`, `med_buf`, `msh_buf` with peak <= 18 VREGs."""
    # Broadcast each 1D (1024,) word into (1024, 128) (exact proven event_gru_vmem.py pattern, zero 1D slices!)
    for kw in range(4):
        wk_1024 = desc_ref[kw, :, :].reshape(-1)
        w2d_buf[kw, :, :] = jnp.broadcast_to(wk_1024[:, None], (1024, 128))

    row64 = lax.broadcasted_iota(jnp.int32, (64, 128), 0)
    hi_half = jnp.where(row64 >= 32, 1, 0)
    cols256 = lax.broadcasted_iota(jnp.int32, (64, 256), 1)

    def _sb_body(s, _):
        def _chunk_body(q, _):
            r_off = q * 64
            r_abs = s * 256 + r_off
            g_loc = q * 2 + hi_half
            w0 = w2d_buf[0, pl.ds(r_abs, 64), :]
            w1 = w2d_buf[1, pl.ds(r_abs, 64), :]
            w2 = w2d_buf[2, pl.ds(r_abs, 64), :]
            w3 = w2d_buf[3, pl.ds(r_abs, 64), :]
            m_sh_64, pri_c, ed0_c, ed1_c, _, _, _, _ = _decode_chunk_2d(
                w0, w1, w2, w3, g_loc, include_seat_glob_in_msh=True, mat_dtype=mat_dtype
            )
            msh_buf[s, pl.ds(r_off, 64), :] = m_sh_64
            pri_256 = jnp.concatenate([pri_c, pri_c], axis=1)
            mpri_buf[s, pl.ds(r_off, 64), :] = (cols256 == pri_256).astype(mat_dtype)
            ed0_256 = jnp.concatenate([ed0_c, ed0_c], axis=1)
            ed1_256 = jnp.concatenate([ed1_c, ed1_c], axis=1)
            med_buf[s, pl.ds(r_off, 64), :] = (
                (cols256 == ed0_256).astype(mat_dtype) + (cols256 == ed1_256).astype(mat_dtype)
            )
            return None

        lax.fori_loop(0, 4, _chunk_body, None)
        return None

    lax.fori_loop(0, _SB_PER_TILE_K, _sb_body, None)


# ---------------------------------------------------------------------------
# Kernel 1: 7-Game-Packed All-K EditScorer (Fwd + Custom VJP Bwd)
# ---------------------------------------------------------------------------


def _edit_scorer_all_k_fwd_pallas(
    tiles_pad: jax.Array,     # [n_tiles, 1024, W] mat_dtype
    seats_pad: jax.Array,     # [n_tiles, 128, W] mat_dtype
    glob_pad: jax.Array,      # [n_tiles, 32, W] mat_dtype
    desc_w4: jax.Array,       # [n_tiles, 4, 8, 128] u32
    w_tp: jax.Array,          # [W, W] mat_dtype
    w_te: jax.Array,          # [W, W] mat_dtype
    w_seat: jax.Array,        # [W, W] mat_dtype
    w_glob: jax.Array,        # [W, W] mat_dtype
    w_mid: jax.Array,         # [W, W] mat_dtype
    b_mid_8: jax.Array,       # [8, W] f32
    shared_40: jax.Array,     # [40, W] mat_dtype
    w_head_8: jax.Array,      # [8, W] mat_dtype
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
) -> jax.Array:
    n_tiles, _, W = tiles_pad.shape
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST} if fp32_matmul else {"preferred_element_type": jnp.float32}
    )

    def _fwd_kernel(
        tiles_ref, seats_ref, glob_ref, desc_ref,
        wtp_ref, wte_ref, wseat_ref, wglob_ref, wmid_ref, bmid_ref, sh_ref, whead_ref,
        out_ref,
        w2d_buf, mpri_buf, med_buf, msh_buf,
        tp_buf, te_buf, sp_buf, gp_buf, a_sub_buf, h1_buf, mid_buf, h2_buf,
    ):
        # 1. Project 28 games' tokens ONCE in VMEM (zero HBM tile_pe / state_73!)
        tp_buf[...] = lax.dot_general(
            tiles_ref[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        te_buf[...] = lax.dot_general(
            tiles_ref[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        sp_buf[...] = lax.dot_general(
            seats_ref[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        gp_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        # 2. Decode descriptors into 7-game selector matrices (1.25 MiB VMEM, <= 18 VREGs)
        _build_all_k_selectors(desc_ref, w2d_buf, mpri_buf, med_buf, msh_buf, mat_dtype=mat_dtype)

        sh40 = sh_ref[...]
        z48 = jnp.zeros((128 - _SHARED_PAD - 32 - 8, W), dtype=mat_dtype)

        # 3. 4 x 7-game [256, 256] MXU gathers + fused [256, 128] shared+seat+glob -> Layer-1 SiLU
        def _sb_fwd(s, _):
            r0 = s * 256
            a_sub_buf[...] = lax.dot_general(
                mpri_buf[s, :, :], tp_buf[pl.ds(r0, 256), :], (((1,), (0,)), ((), ())), **dot_kw
            )
            a_sub_buf[...] = a_sub_buf[...] + lax.dot_general(
                med_buf[s, :, :], te_buf[pl.ds(r0, 256), :], (((1,), (0,)), ((), ())), **dot_kw
            )
            s128 = jnp.concatenate(
                [sh40, sp_buf[pl.ds(s * 32, 32), :], gp_buf[pl.ds(s * 8, 8), :], z48], axis=0
            )
            a_sub_buf[...] = a_sub_buf[...] + lax.dot_general(
                msh_buf[s, :, :], s128, (((1,), (0,)), ((), ())), **dot_kw
            )
            for c in range(0, W, 128):
                h1_buf[pl.ds(r0, 256), c : c + 128] = jax.nn.silu(
                    a_sub_buf[:, c : c + 128]
                ).astype(mat_dtype)
            return None

        lax.fori_loop(0, _SB_PER_TILE_K, _sb_fwd, None)

        # 4. Batched Layer-2 MLP (pre-act residual INSIDE SiLU) + Head Projection
        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        def _mlp_act_sb(s, _):
            r0 = s * 256
            for c in range(0, W, 128):
                bm_c = bmid_ref[:, c : c + 128][None, :, :]
                mm_c = mid_buf[pl.ds(r0, 256), c : c + 128].astype(jnp.float32)
                h1_c = h1_buf[pl.ds(r0, 256), c : c + 128].astype(jnp.float32)
                v_c = ((mm_c + h1_c).reshape(32, 8, 128) + bm_c).reshape(256, 128)
                h2_buf[pl.ds(r0, 256), c : c + 128] = jax.nn.silu(v_c).astype(mat_dtype)
            return None

        lax.fori_loop(0, _SB_PER_TILE_K, _mlp_act_sb, None)

        # Output: [8, W] @ [1024, W]^T -> [8, 1024] f32 (single native (8, 128)-tiled MXU matmul!)
        out_ref[...] = lax.dot_general(
            whead_ref[...], h2_buf[...], (((1,), (1,)), ((), ())), **dot_kw
        )

    scratch = (
        pltpu.VMEM((4, 1024, 128), jnp.uint32),      # w2d_buf (2.00 MiB)
        pltpu.VMEM((4, 256, 256), mat_dtype),        # mpri_buf (0.50 MiB)
        pltpu.VMEM((4, 256, 256), mat_dtype),        # med_buf (0.50 MiB)
        pltpu.VMEM((4, 256, 128), mat_dtype),        # msh_buf (0.25 MiB)
        pltpu.VMEM((1024, W), mat_dtype),            # tp_buf (0.75 MiB)
        pltpu.VMEM((1024, W), mat_dtype),            # te_buf (0.75 MiB)
        pltpu.VMEM((128, W), mat_dtype),             # sp_buf (0.09 MiB)
        pltpu.VMEM((32, W), mat_dtype),              # gp_buf (0.02 MiB)
        pltpu.VMEM((256, W), jnp.float32),           # a_sub_buf (0.38 MiB)
        pltpu.VMEM((1024, W), mat_dtype),            # h1_buf (0.75 MiB)
        pltpu.VMEM((1024, W), mat_dtype),            # mid_buf (0.75 MiB)
        pltpu.VMEM((1024, W), mat_dtype),            # h2_buf (0.75 MiB)
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, _HEAD_CH_PAD, 1024), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((None, 1024, W), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((None, 32, W), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((None, 4, 8, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ],
        out_specs=pl.BlockSpec((None, _HEAD_CH_PAD, 1024), lambda bi: (bi, 0, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_all_k_vmem_fwd",
    )(
        tiles_pad, seats_pad, glob_pad, desc_w4,
        w_tp, w_te, w_seat, w_glob, w_mid, b_mid_8, shared_40, w_head_8,
    )


def _edit_scorer_all_k_bwd_pallas(
    tiles_pad: jax.Array,     # [n_tiles, 1024, W] mat_dtype
    seats_pad: jax.Array,     # [n_tiles, 128, W] mat_dtype
    glob_pad: jax.Array,      # [n_tiles, 32, W] mat_dtype
    desc_w4: jax.Array,       # [n_tiles, 4, 8, 128] u32
    dy_8x1024: jax.Array,     # [n_tiles, 8, 1024] f32 (zeroed on invalid/padded slots!)
    w_tp: jax.Array,          # [W, W] mat_dtype
    w_te: jax.Array,          # [W, W] mat_dtype
    w_seat: jax.Array,        # [W, W] mat_dtype
    w_glob: jax.Array,        # [W, W] mat_dtype
    w_mid: jax.Array,         # [W, W] mat_dtype
    b_mid_8: jax.Array,       # [8, W] f32
    shared_40: jax.Array,     # [40, W] mat_dtype
    w_head_8: jax.Array,      # [8, W] mat_dtype
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
):
    n_tiles, _, W = tiles_pad.shape
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST} if fp32_matmul else {"preferred_element_type": jnp.float32}
    )

    def _bwd_kernel(
        tiles_ref, seats_ref, glob_ref, desc_ref, dy_ref,
        wtp_ref, wte_ref, wseat_ref, wglob_ref, wmid_ref, bmid_ref, sh_ref, whead_ref,
        dtiles_out, dseats_out, dglob_out,
        dwtp_out, dwte_out, dwseat_out, dwglob_out, dwmid_out, dbmid_out, dsh_out, dwhead_out,
        # Global FP32 dW accumulators (~2.9 MiB)
        dwtp_acc, dwte_acc, dwseat_acc, dwglob_acc, dwmid_acc, dbmid_acc, dsh_acc, dwhead_acc,
        # Per-tile VMEM working buffers (~10.5 MiB)
        w2d_buf, mpri_buf, med_buf, msh_buf,
        tp_buf, te_buf, sp_buf, gp_buf,
        a_all_buf, h1_buf, mid_buf, h2_buf, dv_f_buf,
    ):
        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            z_ww = jnp.zeros((W, W), dtype=jnp.float32)
            dwtp_acc[...] = z_ww
            dwte_acc[...] = z_ww
            dwseat_acc[...] = z_ww
            dwglob_acc[...] = z_ww
            dwmid_acc[...] = z_ww
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((_SHARED_PAD, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        # 1. Selective VMEM Remat of Fwd (keeps mpri_buf, med_buf, msh_buf for Bwd!)
        tp_buf[...] = lax.dot_general(
            tiles_ref[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        te_buf[...] = lax.dot_general(
            tiles_ref[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        sp_buf[...] = lax.dot_general(
            seats_ref[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        gp_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        _build_all_k_selectors(desc_ref, w2d_buf, mpri_buf, med_buf, msh_buf, mat_dtype=mat_dtype)

        sh40 = sh_ref[...]
        z48 = jnp.zeros((128 - _SHARED_PAD - 32 - 8, W), dtype=mat_dtype)

        def _sb_remat(s, _):
            r0 = s * 256
            a_s = lax.dot_general(
                mpri_buf[s, :, :], tp_buf[pl.ds(r0, 256), :], (((1,), (0,)), ((), ())), **dot_kw
            )
            a_s = a_s + lax.dot_general(
                med_buf[s, :, :], te_buf[pl.ds(r0, 256), :], (((1,), (0,)), ((), ())), **dot_kw
            )
            s128 = jnp.concatenate(
                [sh40, sp_buf[pl.ds(s * 32, 32), :], gp_buf[pl.ds(s * 8, 8), :], z48], axis=0
            )
            a_s = a_s + lax.dot_general(
                msh_buf[s, :, :], s128, (((1,), (0,)), ((), ())), **dot_kw
            )
            a_all_buf[pl.ds(r0, 256), :] = a_s
            for c in range(0, W, 128):
                h1_buf[pl.ds(r0, 256), c : c + 128] = jax.nn.silu(
                    a_all_buf[pl.ds(r0, 256), c : c + 128]
                ).astype(mat_dtype)
            return None

        lax.fori_loop(0, _SB_PER_TILE_K, _sb_remat, None)

        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        def _mlp_remat(s, _):
            r0 = s * 256
            for c in range(0, W, 128):
                bm_c = bmid_ref[:, c : c + 128][None, :, :]
                mm_c = mid_buf[pl.ds(r0, 256), c : c + 128].astype(jnp.float32)
                h1_c = h1_buf[pl.ds(r0, 256), c : c + 128].astype(jnp.float32)
                v_c = ((mm_c + h1_c).reshape(32, 8, 128) + bm_c).reshape(256, 128)
                h2_buf[pl.ds(r0, 256), c : c + 128] = jax.nn.silu(v_c).astype(mat_dtype)
            return None

        lax.fori_loop(0, _SB_PER_TILE_K, _mlp_remat, None)

        # 2. Backprop Head (w_head_8 [8, W]) -> dwhead_acc & chunked dh2 -> dv
        dy_m = dy_ref[...].astype(mat_dtype)  # [8, 1024]
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )

        # Now h2_buf is free -> overwrite h2_buf with dv_m [1024, W] mat_dtype, dv_f_buf with dv [1024, W] f32!
        whead_v = whead_ref[...]

        def _bwd_l2_sb(s, _):
            r0 = s * 256
            dh2_s = lax.dot_general(
                dy_ref[:, pl.ds(r0, 256)].astype(mat_dtype), whead_v, (((0,), (0,)), ((), ())), **dot_kw
            )  # [256, W] f32
            for c in range(0, W, 128):
                bm_c = bmid_ref[:, c : c + 128][None, :, :]
                mm_c = mid_buf[pl.ds(r0, 256), c : c + 128].astype(jnp.float32)
                h1_c = h1_buf[pl.ds(r0, 256), c : c + 128].astype(jnp.float32)
                v_c = ((mm_c + h1_c).reshape(32, 8, 128) + bm_c).reshape(256, 128)
                sig_v = jax.nn.sigmoid(v_c)
                dv_c = dh2_s[:, c : c + 128] * sig_v * (1.0 + v_c * (1.0 - sig_v))
                dv_f_buf[pl.ds(r0, 256), c : c + 128] = dv_c
                h2_buf[pl.ds(r0, 256), c : c + 128] = dv_c.astype(mat_dtype)
                dbmid_acc[:, c : c + 128] = dbmid_acc[:, c : c + 128] + jnp.sum(
                    dv_c.reshape(32, 8, 128), axis=0
                )
            return None

        lax.fori_loop(0, _SB_PER_TILE_K, _bwd_l2_sb, None)

        # 3. Backprop Layer 2 GEMM (dw_mid) + residual skip + Layer 1 SiLU -> da_buf (reuses mid_buf!)
        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            h2_buf[...], h1_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        wmid_v = wmid_ref[...]

        def _bwd_l1_sb(s, _):
            r0 = s * 256
            dh1_mm_s = lax.dot_general(
                h2_buf[pl.ds(r0, 256), :], wmid_v, (((1,), (0,)), ((), ())), **dot_kw
            )  # [256, W] f32
            for c in range(0, W, 128):
                dh1_c = dh1_mm_s[:, c : c + 128] + dv_f_buf[pl.ds(r0, 256), c : c + 128]
                a_c = a_all_buf[pl.ds(r0, 256), c : c + 128]
                sig_a = jax.nn.sigmoid(a_c)
                da_c = dh1_c * sig_a * (1.0 + a_c * (1.0 - sig_a))
                mid_buf[pl.ds(r0, 256), c : c + 128] = da_c.astype(mat_dtype)
            return None

        lax.fori_loop(0, _SB_PER_TILE_K, _bwd_l1_sb, None)

        # 4. 7-Game MXU Scatter-Add: M_pri^T @ da, M_ed^T @ da, M_sh^T @ da (reuses tp_buf, te_buf, sp_buf, gp_buf!)
        def _bwd_scatter_sb(s, _):
            r0 = s * 256
            da_s = mid_buf[pl.ds(r0, 256), :]  # [256, W] mat_dtype
            tp_buf[pl.ds(r0, 256), :] = lax.dot_general(
                mpri_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            te_buf[pl.ds(r0, 256), :] = lax.dot_general(
                med_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            d_s128 = lax.dot_general(
                msh_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            )  # [128, W] f32
            dsh_acc[...] = dsh_acc[...] + d_s128[0:_SHARED_PAD, :]
            sp_buf[pl.ds(s * 32, 32), :] = d_s128[_SHARED_PAD : _SHARED_PAD + 32, :].astype(mat_dtype)
            gp_buf[pl.ds(s * 8, 8), :] = d_s128[_SHARED_PAD + 32 : _SHARED_PAD + 40, :].astype(mat_dtype)
            return None

        lax.fori_loop(0, _SB_PER_TILE_K, _bwd_scatter_sb, None)

        # 5. Backprop Token Projections (dw_tile_prim, dw_tile_edit, dw_seat, dw_glob + d_encoded!)
        dwtp_acc[...] = dwtp_acc[...] + lax.dot_general(
            tp_buf[...], tiles_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwte_acc[...] = dwte_acc[...] + lax.dot_general(
            te_buf[...], tiles_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwseat_acc[...] = dwseat_acc[...] + lax.dot_general(
            sp_buf[...], seats_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwglob_acc[...] = dwglob_acc[...] + lax.dot_general(
            gp_buf[...], glob_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )

        wtp_v = wtp_ref[...]
        wte_v = wte_ref[...]

        def _bwd_dtiles_sb(s, _):
            r0 = s * 256
            dt_s = lax.dot_general(
                tp_buf[pl.ds(r0, 256), :], wtp_v, (((1,), (0,)), ((), ())), **dot_kw
            ) + lax.dot_general(
                te_buf[pl.ds(r0, 256), :], wte_v, (((1,), (0,)), ((), ())), **dot_kw
            )
            dtiles_out[pl.ds(r0, 256), :] = dt_s.astype(mat_dtype)
            return None

        lax.fori_loop(0, _SB_PER_TILE_K, _bwd_dtiles_sb, None)

        dseats_out[...] = lax.dot_general(
            sp_buf[...], wseat_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dglob_out[...] = lax.dot_general(
            gp_buf[...], wglob_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtp_out[...] = dwtp_acc[...]
            dwte_out[...] = dwte_acc[...]
            dwseat_out[...] = dwseat_acc[...]
            dwglob_out[...] = dwglob_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_out[...] = dbmid_acc[...]
            dsh_out[...] = dsh_acc[...]
            dwhead_out[...] = dwhead_acc[...]

    out_shape = (
        jax.ShapeDtypeStruct((n_tiles, 1024, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, 128, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, 32, W), mat_dtype),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((_SHARED_PAD, W), jnp.float32),
        jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
    )
    in_specs = [
        pl.BlockSpec((None, 1024, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 32, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, 8, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, _HEAD_CH_PAD, 1024), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((8, W), lambda bi: (0, 0)),
        pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
        pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
    ]
    out_specs = (
        pl.BlockSpec((None, 1024, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 32, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((8, W), lambda bi: (0, 0)),
        pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
        pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
    )
    scratch = (
        # Global FP32 dW accumulators (~2.9 MiB)
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((_SHARED_PAD, W), jnp.float32),
        pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),
        # Per-tile VMEM working buffers (~10.5 MiB)
        pltpu.VMEM((4, 1024, 128), jnp.uint32),      # w2d_buf
        pltpu.VMEM((4, 256, 256), mat_dtype),        # mpri_buf
        pltpu.VMEM((4, 256, 256), mat_dtype),        # med_buf
        pltpu.VMEM((4, 256, 128), mat_dtype),        # msh_buf
        pltpu.VMEM((1024, W), mat_dtype),            # tp_buf
        pltpu.VMEM((1024, W), mat_dtype),            # te_buf
        pltpu.VMEM((128, W), mat_dtype),             # sp_buf
        pltpu.VMEM((32, W), mat_dtype),              # gp_buf
        pltpu.VMEM((1024, W), jnp.float32),          # a_all_buf
        pltpu.VMEM((1024, W), mat_dtype),            # h1_buf
        pltpu.VMEM((1024, W), mat_dtype),            # mid_buf
        pltpu.VMEM((1024, W), mat_dtype),            # h2_buf
        pltpu.VMEM((1024, W), jnp.float32),          # dv_f_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=out_shape,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_all_k_vmem_bwd",
    )(
        tiles_pad, seats_pad, glob_pad, desc_w4, dy_8x1024,
        w_tp, w_te, w_seat, w_glob, w_mid, b_mid_8, shared_40, w_head_8,
    )


def _make_all_k_core_op(*, fp32_matmul: bool = False, interpret: bool = False):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16

    @jax.custom_vjp
    def _core_op(
        encoded: jax.Array,      # [B, 39, W]
        desc_bk: jax.Array,      # [B, 32, 16] i8
        valid_bk: jax.Array,     # [B, 32] bool
        w_tp: jax.Array,         # [W, W]
        w_te: jax.Array,         # [W, W]
        w_seat: jax.Array,       # [W, W]
        w_glob: jax.Array,       # [W, W]
        w_mid: jax.Array,        # [W, W]
        b_mid: jax.Array,        # [W]
        shared_40: jax.Array,    # [40, W]
        w_head_8: jax.Array,     # [8, W]
    ) -> tuple[jax.Array, jax.Array]:
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + _BG_ALL_K - 1) // _BG_ALL_K
        tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype)
        desc_w4 = _pack_desc_all_k(desc_bk, valid_bk, n_tiles)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        out_8 = _edit_scorer_all_k_fwd_pallas(
            tiles_p, seats_p, glob_p, desc_w4,
            w_tp.astype(mat_dtype), w_te.astype(mat_dtype),
            w_seat.astype(mat_dtype), w_glob.astype(mat_dtype),
            w_mid.astype(mat_dtype), b_mid_8,
            shared_40.astype(mat_dtype), w_head_8.astype(mat_dtype),
            fp32_matmul=fp32_matmul, interpret=interpret,
        )
        return _unpack_head_out_all_k(out_8, B)

    def _fwd(encoded, desc_bk, valid_bk, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8):
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + _BG_ALL_K - 1) // _BG_ALL_K
        tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype)
        desc_w4 = _pack_desc_all_k(desc_bk, valid_bk, n_tiles)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tp_m = w_tp.astype(mat_dtype)
        w_te_m = w_te.astype(mat_dtype)
        w_seat_m = w_seat.astype(mat_dtype)
        w_glob_m = w_glob.astype(mat_dtype)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_m = shared_40.astype(mat_dtype)
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_all_k_fwd_pallas(
            tiles_p, seats_p, glob_p, desc_w4,
            w_tp_m, w_te_m, w_seat_m, w_glob_m, w_mid_m, b_mid_8, sh_m, wh_m,
            fp32_matmul=fp32_matmul, interpret=interpret,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (encoded, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8)
        )
        res = (
            tiles_p, seats_p, glob_p, desc_w4, valid_bk,
            w_tp_m, w_te_m, w_seat_m, w_glob_m, w_mid_m, b_mid_8, sh_m, wh_m,
            dt_carriers,
        )
        return _unpack_head_out_all_k(out_8, B), res

    def _bwd(res, g_outs):
        (
            tiles_p, seats_p, glob_p, desc_w4, valid_bk,
            w_tp_m, w_te_m, w_seat_m, w_glob_m, w_mid_m, b_mid_8, sh_m, wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        B = valid_bk.shape[0]
        n_tiles = tiles_p.shape[0]
        dy_8 = _pack_dy_all_k(d_raw_out, d_q_rk4, valid_bk, n_tiles)
        (
            d_tiles_p, d_seats_p, d_glob_p,
            dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid_8, d_sh40, dw_head8,
        ) = _edit_scorer_all_k_bwd_pallas(
            tiles_p, seats_p, glob_p, desc_w4, dy_8,
            w_tp_m, w_te_m, w_seat_m, w_glob_m, w_mid_m, b_mid_8, sh_m, wh_m,
            fp32_matmul=fp32_matmul, interpret=interpret,
        )
        d_enc = _unpack_d_encoded_all_k(d_tiles_p, d_seats_p, d_glob_p, B)
        db_mid = jnp.sum(db_mid_8, axis=0)
        raw_grads = (d_enc, dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
        typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
        return (typed[0], None, None, *typed[1:])

    _core_op.defvjp(_fwd, _bwd)
    return _core_op


_ALL_K_CORE_CACHE: dict[tuple[bool, bool], Any] = {}


def _get_all_k_core_op(*, fp32_matmul: bool, interpret: bool):
    key = (bool(fp32_matmul), bool(interpret))
    op = _ALL_K_CORE_CACHE.get(key)
    if op is None:
        op = _make_all_k_core_op(fp32_matmul=fp32_matmul, interpret=interpret)
        _ALL_K_CORE_CACHE[key] = op
    return op


def edit_scorer_all_k_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,                       # [B, 39, W] bf16/f32
    desc_i8: jax.Array | None = None,         # [TC, 16] i8 (legacy compact buffer; optional if desc_bk given)
    cand_game_id: jax.Array | None = None,    # [TC] i32 (only used if falling back to ragged)
    *,
    desc_bk: jax.Array | None = None,         # [B, 32, 16] i8 (Wave-8 host-preformatted fast path!)
    cand_offsets: jax.Array | None = None,    # [B] i32
    legal_counts: jax.Array | None = None,    # [B] i32
    legal_mask: jax.Array | None = None,      # [B, 32] bool (optional alternative to legal_counts)
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    return_q_rank4: bool | None = None,
    fp32_matmul: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Wave-8 Option-A 7-Game-Packed VMEM Pallas All-K EditScorer (drop-in for `edit_scorer_forward`).

    Zero `jnp.searchsorted`, zero HBM gather/scatter-add, zero SparseCore.
    When `desc_bk [B, 32, 16]` i8 is provided (from C++ host pool), executes with ZERO descriptor
    gather; otherwise gathers `desc_bk` via `gather_desc_bk(desc_i8, cand_offsets, legal_counts)`.
    """
    B = encoded.shape[0]
    if desc_bk is None:
        if desc_i8 is None:
            raise ValueError("edit_scorer_all_k_vmem requires either `desc_bk` or `desc_i8`.")
        if cand_offsets is None or legal_counts is None:
            assert cand_game_id is not None, "Ragged fallback requires `cand_game_id`."
            return edit_scorer_forward(
                params, cfg, encoded, desc_i8, cand_game_id,
                return_dense_bk=return_dense_bk, u4=u4, emit_regret_head=emit_regret_head,
            )
        desc_bk_use = gather_desc_bk(desc_i8, cand_offsets, legal_counts)
    else:
        desc_bk_use = desc_bk

    slot_k = jnp.arange(_K_MAX, dtype=jnp.int32)[None, :]
    if legal_mask is not None:
        valid_bk = legal_mask.astype(jnp.bool_)
    elif legal_counts is not None:
        valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, _K_MAX)[:, None]
    else:
        valid_bk = jnp.ones((B, _K_MAX), dtype=jnp.bool_)

    has_q_rank4_w = "scorer.w_q_rank4" in params
    if return_q_rank4 is None:
        use_q_rank4 = bool(cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and has_q_rank4_w)
    else:
        use_q_rank4 = bool(return_q_rank4) and has_q_rank4_w

    shared_40 = _pack_shared_table_40(params, fp32_matmul=fp32_matmul)
    w_head_8 = _pack_w_head_8(params, use_q_rank4=use_q_rank4, fp32_matmul=fp32_matmul)
    core_op = _get_all_k_core_op(fp32_matmul=fp32_matmul, interpret=interpret)

    raw_out_bk, q_rk4_raw_bk = core_op(
        encoded,
        desc_bk_use,
        valid_bk,
        params["scorer.w_tile_prim"],
        params["scorer.w_tile_edit"],
        params["scorer.w_seat"],
        params["scorer.w_glob"],
        params["scorer.w_mid"],
        params["scorer.b_mid"],
        shared_40,
        w_head_8,
    )

    vf = valid_bk.astype(jnp.float32)
    if use_q_rank4:
        q_rk4_bk = (q_rk4_raw_bk + _f32(params["scorer.b_q_rank4"])[None, None, :]) * vf[..., None]
        q_probs = jax.nn.softmax(q_rk4_bk, axis=-1)
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        logits_bk = jnp.sum(q_probs * u4_vec[None, None, :], axis=-1) * vf
        regret_bk = None
        if emit_regret_head:
            regret_bk = (raw_out_bk + _f32(params["scorer.b_out"])[0]) * vf
    else:
        raw_plus_b = raw_out_bk + _f32(params["scorer.b_out"])[0]
        cap = 0.0 if cfg.is_priv_qcritic else cfg.logit_softcap
        logits_bk = ((cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b) * vf
        q_rk4_bk = None
        regret_bk = None

    if return_dense_bk or (desc_i8 is None) or (cand_offsets is None):
        return logits_bk, q_rk4_bk, regret_bk

    TC = desc_i8.shape[0]
    offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
    flat_dst = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, jnp.int32(TC)), jnp.int32(TC))
    action_logits = jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(logits_bk)[:TC]
    q_rk4 = None
    if q_rk4_bk is not None:
        q_rk4 = jnp.zeros((TC + 1, 4), dtype=jnp.float32).at[flat_dst].add(q_rk4_bk)[:TC]
    regret_logits = None
    if regret_bk is not None:
        regret_logits = jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(regret_bk)[:TC]
    return action_logits, q_rk4, regret_logits


# ---------------------------------------------------------------------------
# Kernel 2: 7-Game-Packed VMEM Chosen-Action EditScorer (PrivQCritic)
# ---------------------------------------------------------------------------


def _pack_encoded_chosen(
    encoded: jax.Array, n_tiles: int, mat_dtype: Any
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack `[B, 39, W]` into 16x7-game tiles:
      - `tiles`: `[n_tiles, 16, 256, W]` (16 sub-blocks x 238->256 tiles)
      - `seats`: `[n_tiles, 2, 256, W]` (2 halves x 56 games x 4 seats = 224->256 seats!)
      - `glob`:  `[n_tiles, 128, W]` (16 sub-blocks x 7->8 globals = 128 rows!)
    """
    B, S, W = encoded.shape
    assert S == 39 and W % 128 == 0
    b_pad = n_tiles * _BG_CHOSEN
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    enc_m = encoded.astype(mat_dtype)
    if b_pad > B:
        enc_m = jnp.pad(enc_m, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=zero_m)

    tiles = enc_m[:, 0:34, :].reshape(n_tiles, _SB_PER_TILE_CH, _G_SUB * 34, W)
    tiles = jnp.pad(tiles, ((0, 0), (0, 0), (0, 256 - _G_SUB * 34), (0, 0)), constant_values=zero_m)

    # 2 halves of 8*7=56 games -> 56*4=224 seats <= 256!
    seats = enc_m[:, 34:38, :].reshape(n_tiles, 2, 8 * _G_SUB * 4, W)
    seats = jnp.pad(seats, ((0, 0), (0, 0), (0, 256 - 8 * _G_SUB * 4), (0, 0)), constant_values=zero_m)

    glob = enc_m[:, 38:39, :].reshape(n_tiles, _SB_PER_TILE_CH, _G_SUB, W)
    glob = jnp.pad(glob, ((0, 0), (0, 0), (0, 8 - _G_SUB), (0, 0)), constant_values=zero_m)
    glob = glob.reshape(n_tiles, _SB_PER_TILE_CH * 8, W)  # [n_tiles, 128, W]
    return tiles, seats, glob


def _unpack_d_encoded_chosen(
    d_tiles: jax.Array,  # [n_tiles, 16, 256, W]
    d_seats: jax.Array,  # [n_tiles, 2, 256, W]
    d_glob: jax.Array,   # [n_tiles, 128, W]
    B: int,
) -> jax.Array:
    n_tiles, _, _, W = d_tiles.shape
    b_pad = n_tiles * _BG_CHOSEN
    dt = d_tiles[:, :, : _G_SUB * 34, :].reshape(b_pad, 34, W)[:B]
    ds = d_seats[:, :, : 8 * _G_SUB * 4, :].reshape(b_pad, 4, W)[:B]
    dg = d_glob.reshape(n_tiles, _SB_PER_TILE_CH, 8, W)[:, :, :_G_SUB, :].reshape(b_pad, 1, W)[:B]
    return jnp.concatenate([dt, ds, dg], axis=1)


def _pack_desc_chosen(chosen_desc_2d: jax.Array, n_tiles: int) -> jax.Array:
    """Pack `chosen_desc_2d [B, 16]` i8 -> `[n_tiles, 4, 128, 128]` u32 (replicated along 128 lanes).

    Replicating along the minor 128-lane dim gives 100% native `(8, 128)` loads inside the
    16-subblock `lax.fori_loop` with zero 1D->2D casts and only ~4.8 MiB total at B=2048.
    """
    B = chosen_desc_2d.shape[0]
    b_pad = n_tiles * _BG_CHOSEN
    valid = jnp.ones((B,), dtype=jnp.bool_)
    w0, w1, w2, w3 = _pack_desc_4words_u32(chosen_desc_2d, valid)  # each [B] u32
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)                    # [4, B] u32
    if b_pad > B:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - B)), constant_values=jnp.uint32(0))
    # [4, n_tiles, 16, 7] -> pad 7 -> 8 -> [n_tiles, 4, 128] -> broadcast [n_tiles, 4, 128, 128]
    w_all = w_all.reshape(4, n_tiles, _SB_PER_TILE_CH, _G_SUB)
    w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, 0), (0, 8 - _G_SUB)), constant_values=jnp.uint32(0))
    w_all = jnp.swapaxes(w_all, 0, 1).reshape(n_tiles, 4, _SB_PER_TILE_CH * 8)
    return jnp.broadcast_to(w_all[..., None], (n_tiles, 4, _SB_PER_TILE_CH * 8, 128))


def _unpack_head_out_chosen(out_8x128: jax.Array, B: int) -> tuple[jax.Array, jax.Array]:
    """Unpack `[n_tiles, 8, 128]` f32 -> `(raw_out [B], q_rk4_raw [B, 4])`."""
    n_tiles = out_8x128.shape[0]
    b_pad = n_tiles * _BG_CHOSEN
    trimmed = out_8x128.reshape(n_tiles, _HEAD_CH_PAD, _SB_PER_TILE_CH, 8)[:, :, :, :_G_SUB]
    raw_out = trimmed[:, 0, :, :].reshape(b_pad)[:B]
    q_rk4 = jnp.moveaxis(trimmed[:, 1:5, :, :].reshape(n_tiles, 4, _BG_CHOSEN), 1, -1).reshape(b_pad, 4)[:B, :]
    return raw_out, q_rk4


def _pack_dy_chosen(d_raw_out: jax.Array, d_q_rk4: jax.Array, n_tiles: int) -> jax.Array:
    """Pack `(d_raw_out [B], d_q_rk4 [B, 4])` -> `[n_tiles, 8, 128]` f32 (padded slots exact 0)."""
    B = d_raw_out.shape[0]
    b_pad = n_tiles * _BG_CHOSEN
    ch0 = d_raw_out.astype(jnp.float32)[:, None]       # [B, 1]
    ch14 = d_q_rk4.astype(jnp.float32)                 # [B, 4]
    ch57 = jnp.zeros((B, 3), dtype=jnp.float32)        # [B, 3]
    dy8 = jnp.concatenate([ch0, ch14, ch57], axis=1)   # [B, 8]
    if b_pad > B:
        dy8 = jnp.pad(dy8, ((0, b_pad - B), (0, 0)), constant_values=jnp.float32(0.0))
    dy8 = dy8.reshape(n_tiles, _SB_PER_TILE_CH, _G_SUB, _HEAD_CH_PAD)
    dy8 = jnp.transpose(dy8, (0, 3, 1, 2))             # [n_tiles, 8, 16, 7]
    dy8 = jnp.pad(dy8, ((0, 0), (0, 0), (0, 0), (0, 8 - _G_SUB)), constant_values=jnp.float32(0.0))
    return dy8.reshape(n_tiles, _HEAD_CH_PAD, _SB_PER_TILE_CH * 8)


def _build_chosen_selectors(
    desc_ref,     # VMEM [4, 128, 128] u32
    m3_buf,       # VMEM [16, 32, 256] mat_dtype (stacked [M_pri_8; M_ed0_8; M_ed1_8; zeros_8])
    msrc_buf,     # VMEM [2, 64, 256] mat_dtype (2 halves x 56 games -> 224<=256 seats)
    wsh_buf,      # VMEM [128, 128] mat_dtype
    mask4_buf,    # VMEM [4, 128, 128] f32 (valid masks: 0=pri, 1=ed0, 2=ed1, 3=src)
    *,
    mat_dtype: Any,
) -> None:
    """Decode 112 chosen actions into `m3_buf`, `msrc_buf`, `wsh_buf`, `mask4_buf` (<= 16 VREGs)."""
    g_loc8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    cols256_8 = lax.broadcasted_iota(jnp.int32, (8, 256), 1)
    z8_256 = jnp.zeros((8, 256), dtype=mat_dtype)

    def _sb_body(s, _):
        r0 = s * 8
        w0 = desc_ref[0, pl.ds(r0, 8), :]
        w1 = desc_ref[1, pl.ds(r0, 8), :]
        w2 = desc_ref[2, pl.ds(r0, 8), :]
        w3 = desc_ref[3, pl.ds(r0, 8), :]
        m_sh8, pri_c, ed0_c, ed1_c, src_rel, m_pri, m_ed0, m_ed1 = _decode_chunk_2d(
            w0, w1, w2, w3, g_loc8, include_seat_glob_in_msh=False, mat_dtype=mat_dtype
        )
        wsh_buf[pl.ds(r0, 8), :] = m_sh8
        mask4_buf[0, pl.ds(r0, 8), :] = m_pri.astype(jnp.float32)
        mask4_buf[1, pl.ds(r0, 8), :] = m_ed0.astype(jnp.float32)
        mask4_buf[2, pl.ds(r0, 8), :] = m_ed1.astype(jnp.float32)
        mask4_buf[3, pl.ds(r0, 8), :] = (src_rel >= 0).astype(jnp.float32)

        mp8 = (cols256_8 == jnp.concatenate([pri_c, pri_c], axis=1)).astype(mat_dtype)
        me0 = (cols256_8 == jnp.concatenate([ed0_c, ed0_c], axis=1)).astype(mat_dtype)
        me1 = (cols256_8 == jnp.concatenate([ed1_c, ed1_c], axis=1)).astype(mat_dtype)
        m3_buf[s, :, :] = jnp.concatenate([mp8, me0, me1, z8_256], axis=0)

        # Seat selector in half h = s // 8, sub-slot q = s % 8 (each sub-slot owns 7*4 = 28 seats!)
        h = lax.shift_right_logical(s.astype(jnp.uint32), jnp.uint32(3)).astype(jnp.int32)
        q = s - h * 8
        src_abs = jnp.where(src_rel >= 0, q * (_G_SUB * 4) + src_rel, -1)
        ms8 = (cols256_8 == jnp.concatenate([src_abs, src_abs], axis=1)).astype(mat_dtype)
        msrc_buf[h, pl.ds(q * 8, 8), :] = ms8
        return None

    lax.fori_loop(0, _SB_PER_TILE_CH, _sb_body, None)


def _edit_scorer_chosen_fwd_pallas(
    tiles_pad: jax.Array,     # [n_tiles, 16, 256, W] mat_dtype
    seats_pad: jax.Array,     # [n_tiles, 2, 256, W] mat_dtype
    glob_pad: jax.Array,      # [n_tiles, 128, W] mat_dtype
    desc_w4: jax.Array,       # [n_tiles, 4, 128, 128] u32
    w_tp: jax.Array,          # [W, W] mat_dtype
    w_te: jax.Array,          # [W, W] mat_dtype
    w_seat: jax.Array,        # [W, W] mat_dtype
    w_glob: jax.Array,        # [W, W] mat_dtype
    w_mid: jax.Array,         # [W, W] mat_dtype
    b_mid_8: jax.Array,       # [8, W] f32
    shared_128: jax.Array,    # [128, W] mat_dtype
    w_head_8: jax.Array,      # [8, W] mat_dtype
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
) -> jax.Array:
    n_tiles, _, _, W = tiles_pad.shape
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST} if fp32_matmul else {"preferred_element_type": jnp.float32}
    )

    def _fwd_kernel(
        tiles_ref, seats_ref, glob_ref, desc_ref,
        wtp_ref, wte_ref, wseat_ref, wglob_ref, wmid_ref, bmid_ref, sh_ref, whead_ref,
        out_ref,
        m3_buf, msrc_buf, wsh_buf, mask4_buf,
        tpri_buf, ted01_buf, ssrc_buf,
    ):
        _build_chosen_selectors(desc_ref, m3_buf, msrc_buf, wsh_buf, mask4_buf, mat_dtype=mat_dtype)

        # 1. Gather ONLY chosen tiles via ONE [32, 256] @ [256, W] MXU matmul per 7-game sub-block!
        def _gather_sb(s, _):
            r0 = s * 8
            t32 = lax.dot_general(
                m3_buf[s, :, :], tiles_ref[s, :, :], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)  # [32, W]
            tpri_buf[pl.ds(r0, 8), :] = t32[0:8, :]
            ted01_buf[pl.ds(r0, 8), :] = t32[8:16, :]
            ted01_buf[pl.ds(128 + r0, 8), :] = t32[16:24, :]
            return None

        lax.fori_loop(0, _SB_PER_TILE_CH, _gather_sb, None)

        # 2. Gather chosen seats via TWO [64, 256] @ [256, W] MXU matmuls!
        ssrc_buf[0:64, :] = lax.dot_general(
            msrc_buf[0, :, :], seats_ref[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[64:128, :] = lax.dot_general(
            msrc_buf[1, :, :], seats_ref[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        # 3. Compact [128, W] / [256, W] projections (exact BF16 rounding match to model.py:764-785!)
        p_pri = lax.dot_general(tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        p_ed01 = lax.dot_general(ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        p_src = lax.dot_general(ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        p_glob = lax.dot_general(glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        p_sh = lax.dot_general(wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw)  # [128, W] f32

        # 4. Sum 5 terms + Layer-1 SiLU (chunked by W=128 -> <= 16 VREGs!)
        m_p = mask4_buf[0, :, :]
        m_e0 = mask4_buf[1, :, :]
        m_e1 = mask4_buf[2, :, :]
        m_s = mask4_buf[3, :, :]
        h1_chunks = []
        for c in range(0, W, 128):
            a_c = (
                p_glob[:, c : c + 128].astype(jnp.float32)
                + p_pri[:, c : c + 128].astype(jnp.float32) * m_p
                + p_ed01[0:128, c : c + 128].astype(jnp.float32) * m_e0
                + p_ed01[128:256, c : c + 128].astype(jnp.float32) * m_e1
                + p_src[:, c : c + 128].astype(jnp.float32) * m_s
                + p_sh[:, c : c + 128]
            )
            h1_chunks.append(jax.nn.silu(a_c).astype(mat_dtype))
        h1 = jnp.concatenate(h1_chunks, axis=1)  # [128, W] mat_dtype

        # 5. Layer-2 pre-act residual INSIDE SiLU + Head Projection -> [8, 128] f32
        mid_mm = lax.dot_general(h1, wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        h2_chunks = []
        for c in range(0, W, 128):
            bm_c = bmid_ref[:, c : c + 128][None, :, :]
            v_c = (
                (mid_mm[:, c : c + 128].astype(jnp.float32) + h1[:, c : c + 128].astype(jnp.float32)).reshape(
                    16, 8, 128
                )
                + bm_c
            ).reshape(128, 128)
            h2_chunks.append(jax.nn.silu(v_c).astype(mat_dtype))
        h2 = jnp.concatenate(h2_chunks, axis=1)  # [128, W] mat_dtype

        out_ref[...] = lax.dot_general(whead_ref[...], h2, (((1,), (1,)), ((), ())), **dot_kw)

    scratch = (
        pltpu.VMEM((_SB_PER_TILE_CH, 32, 256), mat_dtype),  # m3_buf (0.25 MiB)
        pltpu.VMEM((2, 64, 256), mat_dtype),                # msrc_buf (0.06 MiB)
        pltpu.VMEM((128, 128), mat_dtype),                  # wsh_buf (0.03 MiB)
        pltpu.VMEM((4, 128, 128), jnp.float32),             # mask4_buf (0.25 MiB)
        pltpu.VMEM((128, W), mat_dtype),                    # tpri_buf (0.09 MiB)
        pltpu.VMEM((256, W), mat_dtype),                    # ted01_buf (0.19 MiB)
        pltpu.VMEM((128, W), mat_dtype),                    # ssrc_buf (0.09 MiB)
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, _HEAD_CH_PAD, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((None, _SB_PER_TILE_CH, 256, W), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((None, 2, 256, W), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((None, 4, 128, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ],
        out_specs=pl.BlockSpec((None, _HEAD_CH_PAD, 128), lambda bi: (bi, 0, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_vmem_fwd",
    )(
        tiles_pad, seats_pad, glob_pad, desc_w4,
        w_tp, w_te, w_seat, w_glob, w_mid, b_mid_8, shared_128, w_head_8,
    )


def _edit_scorer_chosen_bwd_pallas(
    tiles_pad: jax.Array,     # [n_tiles, 16, 256, W] mat_dtype
    seats_pad: jax.Array,     # [n_tiles, 2, 256, W] mat_dtype
    glob_pad: jax.Array,      # [n_tiles, 128, W] mat_dtype
    desc_w4: jax.Array,       # [n_tiles, 4, 128, 128] u32
    dy_8x128: jax.Array,      # [n_tiles, 8, 128] f32
    w_tp: jax.Array,          # [W, W] mat_dtype
    w_te: jax.Array,          # [W, W] mat_dtype
    w_seat: jax.Array,        # [W, W] mat_dtype
    w_glob: jax.Array,        # [W, W] mat_dtype
    w_mid: jax.Array,         # [W, W] mat_dtype
    b_mid_8: jax.Array,       # [8, W] f32
    shared_128: jax.Array,    # [128, W] mat_dtype
    w_head_8: jax.Array,      # [8, W] mat_dtype
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
):
    n_tiles, _, _, W = tiles_pad.shape
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST} if fp32_matmul else {"preferred_element_type": jnp.float32}
    )

    def _bwd_kernel(
        tiles_ref, seats_ref, glob_ref, desc_ref, dy_ref,
        wtp_ref, wte_ref, wseat_ref, wglob_ref, wmid_ref, bmid_ref, sh_ref, whead_ref,
        dtiles_out, dseats_out, dglob_out,
        dwtp_out, dwte_out, dwseat_out, dwglob_out, dwmid_out, dbmid_out, dsh_out, dwhead_out,
        dwtp_acc, dwte_acc, dwseat_acc, dwglob_acc, dwmid_acc, dbmid_acc, dsh_acc, dwhead_acc,
        m3_buf, msrc_buf, wsh_buf, mask4_buf,
        tpri_buf, ted01_buf, ssrc_buf, a_buf, h1_buf, mid_buf, dtpri_buf, dted01_buf,
    ):
        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            z_ww = jnp.zeros((W, W), dtype=jnp.float32)
            dwtp_acc[...] = z_ww
            dwte_acc[...] = z_ww
            dwseat_acc[...] = z_ww
            dwglob_acc[...] = z_ww
            dwmid_acc[...] = z_ww
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        _build_chosen_selectors(desc_ref, m3_buf, msrc_buf, wsh_buf, mask4_buf, mat_dtype=mat_dtype)

        # 1. Selective VMEM Remat
        def _gather_sb(s, _):
            r0 = s * 8
            t32 = lax.dot_general(
                m3_buf[s, :, :], tiles_ref[s, :, :], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            tpri_buf[pl.ds(r0, 8), :] = t32[0:8, :]
            ted01_buf[pl.ds(r0, 8), :] = t32[8:16, :]
            ted01_buf[pl.ds(128 + r0, 8), :] = t32[16:24, :]
            return None

        lax.fori_loop(0, _SB_PER_TILE_CH, _gather_sb, None)

        ssrc_buf[0:64, :] = lax.dot_general(
            msrc_buf[0, :, :], seats_ref[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[64:128, :] = lax.dot_general(
            msrc_buf[1, :, :], seats_ref[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        p_pri = lax.dot_general(tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        p_ed01 = lax.dot_general(ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        p_src = lax.dot_general(ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        p_glob = lax.dot_general(glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw).astype(mat_dtype)
        p_sh = lax.dot_general(wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw)

        m_p = mask4_buf[0, :, :]
        m_e0 = mask4_buf[1, :, :]
        m_e1 = mask4_buf[2, :, :]
        m_s = mask4_buf[3, :, :]
        for c in range(0, W, 128):
            a_c = (
                p_glob[:, c : c + 128].astype(jnp.float32)
                + p_pri[:, c : c + 128].astype(jnp.float32) * m_p
                + p_ed01[0:128, c : c + 128].astype(jnp.float32) * m_e0
                + p_ed01[128:256, c : c + 128].astype(jnp.float32) * m_e1
                + p_src[:, c : c + 128].astype(jnp.float32) * m_s
                + p_sh[:, c : c + 128]
            )
            a_buf[:, c : c + 128] = a_c
            h1_buf[:, c : c + 128] = jax.nn.silu(a_c).astype(mat_dtype)

        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        h2_chunks = []
        for c in range(0, W, 128):
            bm_c = bmid_ref[:, c : c + 128][None, :, :]
            v_c = (
                (mid_buf[:, c : c + 128].astype(jnp.float32) + h1_buf[:, c : c + 128].astype(jnp.float32)).reshape(
                    16, 8, 128
                )
                + bm_c
            ).reshape(128, 128)
            h2_chunks.append(jax.nn.silu(v_c).astype(mat_dtype))
        h2 = jnp.concatenate(h2_chunks, axis=1)  # [128, W]

        # 2. Backprop Head & Layer-2 pre-act residual SiLU
        dy_m = dy_ref[...].astype(mat_dtype)  # [8, 128]
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2, (((1,), (0,)), ((), ())), **dot_kw
        )
        dh2 = lax.dot_general(dy_m, whead_ref[...], (((0,), (0,)), ((), ())), **dot_kw)  # [128, W] f32

        dv_f_chunks = []
        dv_m_chunks = []
        for c in range(0, W, 128):
            bm_c = bmid_ref[:, c : c + 128][None, :, :]
            v_c = (
                (mid_buf[:, c : c + 128].astype(jnp.float32) + h1_buf[:, c : c + 128].astype(jnp.float32)).reshape(
                    16, 8, 128
                )
                + bm_c
            ).reshape(128, 128)
            sig_v = jax.nn.sigmoid(v_c)
            dv_c = dh2[:, c : c + 128] * sig_v * (1.0 + v_c * (1.0 - sig_v))
            dbmid_acc[:, c : c + 128] = dbmid_acc[:, c : c + 128] + jnp.sum(dv_c.reshape(16, 8, 128), axis=0)
            dv_f_chunks.append(dv_c)
            dv_m_chunks.append(dv_c.astype(mat_dtype))
        dv_f = jnp.concatenate(dv_f_chunks, axis=1)  # [128, W] f32
        dv_m = jnp.concatenate(dv_m_chunks, axis=1)  # [128, W] mat_dtype

        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            dv_m, h1_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dh1_mm = lax.dot_general(dv_m, wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw)  # [128, W] f32

        # 3. Backprop Layer-1 SiLU -> masked term gradients
        da_f_chunks = []
        dp_pri_chunks = []
        dp_ed0_chunks = []
        dp_ed1_chunks = []
        dp_src_chunks = []
        for c in range(0, W, 128):
            dh1_c = dh1_mm[:, c : c + 128] + dv_f[:, c : c + 128]
            a_c = a_buf[:, c : c + 128]
            sig_a = jax.nn.sigmoid(a_c)
            da_c = dh1_c * sig_a * (1.0 + a_c * (1.0 - sig_a))
            da_f_chunks.append(da_c.astype(mat_dtype))
            dp_pri_chunks.append((da_c * m_p).astype(mat_dtype))
            dp_ed0_chunks.append((da_c * m_e0).astype(mat_dtype))
            dp_ed1_chunks.append((da_c * m_e1).astype(mat_dtype))
            dp_src_chunks.append((da_c * m_s).astype(mat_dtype))
        da_m = jnp.concatenate(da_f_chunks, axis=1)
        dp_pri = jnp.concatenate(dp_pri_chunks, axis=1)
        dp_ed01 = jnp.concatenate(
            [jnp.concatenate(dp_ed0_chunks, axis=1), jnp.concatenate(dp_ed1_chunks, axis=1)], axis=0
        )  # [256, W]
        dp_src = jnp.concatenate(dp_src_chunks, axis=1)

        # 4. Backprop Projections + Shared Table
        dsh_acc[...] = dsh_acc[...] + lax.dot_general(
            wsh_buf[...], da_m, (((0,), (0,)), ((), ())), **dot_kw
        )
        dwtp_acc[...] = dwtp_acc[...] + lax.dot_general(
            dp_pri, tpri_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwte_acc[...] = dwte_acc[...] + lax.dot_general(
            dp_ed01, ted01_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwseat_acc[...] = dwseat_acc[...] + lax.dot_general(
            dp_src, ssrc_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwglob_acc[...] = dwglob_acc[...] + lax.dot_general(
            da_m, glob_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )

        dtpri_buf[...] = lax.dot_general(dp_pri, wtp_ref[...], (((1,), (0,)), ((), ())), **dot_kw).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(dp_ed01, wte_ref[...], (((1,), (0,)), ((), ())), **dot_kw).astype(mat_dtype)
        d_ssrc = lax.dot_general(dp_src, wseat_ref[...], (((1,), (0,)), ((), ())), **dot_kw).astype(mat_dtype)
        dglob_out[...] = lax.dot_general(da_m, wglob_ref[...], (((1,), (0,)), ((), ())), **dot_kw).astype(mat_dtype)

        # 5. Zero-HBM-Scatter MXU Scatter-Add back into d_tiles & d_seats!
        z8_w = jnp.zeros((8, W), dtype=mat_dtype)

        def _scatter_sb(s, _):
            r0 = s * 8
            dt32 = jnp.concatenate(
                [
                    dtpri_buf[pl.ds(r0, 8), :],
                    dted01_buf[pl.ds(r0, 8), :],
                    dted01_buf[pl.ds(128 + r0, 8), :],
                    z8_w,
                ],
                axis=0,
            )  # [32, W]
            dtiles_out[s, :, :] = lax.dot_general(
                m3_buf[s, :, :], dt32, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            return None

        lax.fori_loop(0, _SB_PER_TILE_CH, _scatter_sb, None)

        dseats_out[0, :, :] = lax.dot_general(
            msrc_buf[0, :, :], d_ssrc[0:64, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dseats_out[1, :, :] = lax.dot_general(
            msrc_buf[1, :, :], d_ssrc[64:128, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtp_out[...] = dwtp_acc[...]
            dwte_out[...] = dwte_acc[...]
            dwseat_out[...] = dwseat_acc[...]
            dwglob_out[...] = dwglob_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_out[...] = dbmid_acc[...]
            dsh_out[...] = dsh_acc[...]
            dwhead_out[...] = dwhead_acc[...]

    out_shape = (
        jax.ShapeDtypeStruct((n_tiles, _SB_PER_TILE_CH, 256, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, 2, 256, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, 128, W), mat_dtype),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((128, W), jnp.float32),
        jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
    )
    in_specs = [
        pl.BlockSpec((None, _SB_PER_TILE_CH, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 2, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, 128, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, _HEAD_CH_PAD, 128), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((8, W), lambda bi: (0, 0)),
        pl.BlockSpec((128, W), lambda bi: (0, 0)),
        pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
    ]
    out_specs = (
        pl.BlockSpec((None, _SB_PER_TILE_CH, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 2, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((8, W), lambda bi: (0, 0)),
        pl.BlockSpec((128, W), lambda bi: (0, 0)),
        pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
    )
    scratch = (
        # Global FP32 dW accumulators (~3.0 MiB)
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),
        # Per-tile VMEM working buffers (~1.8 MiB)
        pltpu.VMEM((_SB_PER_TILE_CH, 32, 256), mat_dtype),  # m3_buf
        pltpu.VMEM((2, 64, 256), mat_dtype),                # msrc_buf
        pltpu.VMEM((128, 128), mat_dtype),                  # wsh_buf
        pltpu.VMEM((4, 128, 128), jnp.float32),             # mask4_buf
        pltpu.VMEM((128, W), mat_dtype),                    # tpri_buf
        pltpu.VMEM((256, W), mat_dtype),                    # ted01_buf
        pltpu.VMEM((128, W), mat_dtype),                    # ssrc_buf
        pltpu.VMEM((128, W), jnp.float32),                  # a_buf
        pltpu.VMEM((128, W), mat_dtype),                    # h1_buf
        pltpu.VMEM((128, W), mat_dtype),                    # mid_buf
        pltpu.VMEM((128, W), mat_dtype),                    # dtpri_buf
        pltpu.VMEM((256, W), mat_dtype),                    # dted01_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=out_shape,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_vmem_bwd",
    )(
        tiles_pad, seats_pad, glob_pad, desc_w4, dy_8x128,
        w_tp, w_te, w_seat, w_glob, w_mid, b_mid_8, shared_128, w_head_8,
    )


def _make_chosen_core_op(*, fp32_matmul: bool = False, interpret: bool = False):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16

    @jax.custom_vjp
    def _core_op(
        encoded: jax.Array,         # [B, 39, W]
        chosen_desc_2d: jax.Array,  # [B, 16] i8
        w_tp: jax.Array,
        w_te: jax.Array,
        w_seat: jax.Array,
        w_glob: jax.Array,
        w_mid: jax.Array,
        b_mid: jax.Array,
        shared_40: jax.Array,       # [40, W]
        w_head_8: jax.Array,        # [8, W]
    ) -> tuple[jax.Array, jax.Array]:
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
        tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
        desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        sh_128 = jnp.pad(shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0)
        out_8 = _edit_scorer_chosen_fwd_pallas(
            tiles_p, seats_p, glob_p, desc_w4,
            w_tp.astype(mat_dtype), w_te.astype(mat_dtype),
            w_seat.astype(mat_dtype), w_glob.astype(mat_dtype),
            w_mid.astype(mat_dtype), b_mid_8, sh_128, w_head_8.astype(mat_dtype),
            fp32_matmul=fp32_matmul, interpret=interpret,
        )
        return _unpack_head_out_chosen(out_8, B)

    def _fwd(encoded, chosen_desc_2d, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8):
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
        tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
        desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tp_m = w_tp.astype(mat_dtype)
        w_te_m = w_te.astype(mat_dtype)
        w_seat_m = w_seat.astype(mat_dtype)
        w_glob_m = w_glob.astype(mat_dtype)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_128 = jnp.pad(shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0)
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_chosen_fwd_pallas(
            tiles_p, seats_p, glob_p, desc_w4,
            w_tp_m, w_te_m, w_seat_m, w_glob_m, w_mid_m, b_mid_8, sh_128, wh_m,
            fp32_matmul=fp32_matmul, interpret=interpret,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (encoded, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8)
        )
        res = (
            tiles_p, seats_p, glob_p, desc_w4,
            w_tp_m, w_te_m, w_seat_m, w_glob_m, w_mid_m, b_mid_8, sh_128, wh_m,
            dt_carriers,
        )
        return _unpack_head_out_chosen(out_8, B), res

    def _bwd(res, g_outs):
        (
            tiles_p, seats_p, glob_p, desc_w4,
            w_tp_m, w_te_m, w_seat_m, w_glob_m, w_mid_m, b_mid_8, sh_128, wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        B = d_raw_out.shape[0]
        n_tiles = tiles_p.shape[0]
        dy_8 = _pack_dy_chosen(d_raw_out, d_q_rk4, n_tiles)
        (
            d_tiles_p, d_seats_p, d_glob_p,
            dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid_8, d_sh128, dw_head8,
        ) = _edit_scorer_chosen_bwd_pallas(
            tiles_p, seats_p, glob_p, desc_w4, dy_8,
            w_tp_m, w_te_m, w_seat_m, w_glob_m, w_mid_m, b_mid_8, sh_128, wh_m,
            fp32_matmul=fp32_matmul, interpret=interpret,
        )
        d_enc = _unpack_d_encoded_chosen(d_tiles_p, d_seats_p, d_glob_p, B)
        db_mid = jnp.sum(db_mid_8, axis=0)
        d_sh40 = d_sh128[:_SHARED_PAD, :]
        raw_grads = (d_enc, dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
        typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
        return (typed[0], None, *typed[1:])

    _core_op.defvjp(_fwd, _bwd)
    return _core_op


_CHOSEN_CORE_CACHE: dict[tuple[bool, bool], Any] = {}


def _get_chosen_core_op(*, fp32_matmul: bool, interpret: bool):
    key = (bool(fp32_matmul), bool(interpret))
    op = _CHOSEN_CORE_CACHE.get(key)
    if op is None:
        op = _make_chosen_core_op(fp32_matmul=fp32_matmul, interpret=interpret)
        _CHOSEN_CORE_CACHE[key] = op
    return op


def edit_scorer_chosen_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,               # [B, 39, W] bf16/f32
    chosen_desc_i8: jax.Array,        # [B, 16] or [B, 1, 16] i8
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    return_q_rank4: bool | None = None,
    keepdims: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Wave-8 Option-A 7-Game VMEM Chosen-Action EditScorer (drop-in for `edit_scorer_chosen_forward`)."""
    squeeze_out = (chosen_desc_i8.ndim == 2) and (not keepdims)
    if chosen_desc_i8.ndim == 3:
        assert chosen_desc_i8.shape[1] == 1, f"Expected [B, 1, 16], got {chosen_desc_i8.shape}"
        desc_2d = chosen_desc_i8[:, 0, :]
    else:
        desc_2d = chosen_desc_i8

    has_q_rank4_w = "scorer.w_q_rank4" in params
    if return_q_rank4 is None:
        use_q_rank4 = bool(cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and has_q_rank4_w)
    else:
        use_q_rank4 = bool(return_q_rank4) and has_q_rank4_w

    shared_40 = _pack_shared_table_40(params, fp32_matmul=fp32_matmul)
    w_head_8 = _pack_w_head_8(params, use_q_rank4=use_q_rank4, fp32_matmul=fp32_matmul)
    core_op = _get_chosen_core_op(fp32_matmul=fp32_matmul, interpret=interpret)

    raw_out, q_rk4_raw = core_op(
        encoded,
        desc_2d,
        params["scorer.w_tile_prim"],
        params["scorer.w_tile_edit"],
        params["scorer.w_seat"],
        params["scorer.w_glob"],
        params["scorer.w_mid"],
        params["scorer.b_mid"],
        shared_40,
        w_head_8,
    )

    if use_q_rank4:
        q_rk4 = q_rk4_raw + _f32(params["scorer.b_q_rank4"])[None, :]
        q_probs = jax.nn.softmax(q_rk4, axis=-1)
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        action_logits = jnp.sum(q_probs * u4_vec[None, :], axis=-1)
        regret_logits = None
        if emit_regret_head:
            regret_logits = raw_out + _f32(params["scorer.b_out"])[0]
    else:
        raw_plus_b = raw_out + _f32(params["scorer.b_out"])[0]
        cap = 0.0 if cfg.is_priv_qcritic else cfg.logit_softcap
        action_logits = (cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b
        q_rk4 = None
        regret_logits = None

    if not squeeze_out:
        action_logits = action_logits[:, None]
        if q_rk4 is not None:
            q_rk4 = q_rk4[:, None, :]
        if regret_logits is not None:
            regret_logits = regret_logits[:, None]
    return action_logits, q_rk4, regret_logits


def make_edit_scorer_vmem_ops(
    *,
    interpret: bool = False,
    fp32_matmul: bool = False,
) -> dict[str, Any]:
    """Factory returning `dispatch.py`-ready Wave-8 Option-A VMEM EditScorer operators."""
    return {
        "edit_scorer_all_k": partial(edit_scorer_all_k_vmem, interpret=interpret, fp32_matmul=fp32_matmul),
        "edit_scorer_chosen": partial(edit_scorer_chosen_vmem, interpret=interpret, fp32_matmul=fp32_matmul),
    }


__all__ = [
    "gather_desc_bk",
    "edit_scorer_all_k_vmem",
    "edit_scorer_chosen_vmem",
    "make_edit_scorer_vmem_ops",
]
