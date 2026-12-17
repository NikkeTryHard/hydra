"""VMEM-resident Pallas Mosaic TPU v6e-1 SOL kernels for Epsilon-Prism v760.

Implements both the standalone SOL-P7 attention kernels (`eps_rel_self_attn_pallas`,
`eps_cand_cross_attn_pallas`) and the end-to-end zero-copy SOL-P8 fused VMEM pipeline:

1. `eps_state_embed_pallas`: Pre-contracted exact FP32 VMEM `vperm` embeddings for G/P/T/E
   + continuous MXU dot + valid-sequence masking + `attr_16` packing directly into `[B_pad, 256, S128]`
   (eliminating 46x `pred` `one_hot`, `concatenate`, `bf16_split`, and `%copy-start.2/3` VMEM evict).
2. `eps_encoder0_fused_pallas`: Full fused `encoder0` (`RMSNorm + QKV + RelSelfAttn + Out + Res +
   FFN_Norm + Up + SiLU + Down + Res`) in transposed `[256, 256]` Dual-MXU ping-pong layout with
   zero HBM pads, zero head transposes, and zero `[B, S, 512]` FFN writes.
3. `eps_encoder1_fused_pallas`: Full fused `encoder1` (`Q=39`) + `finalNorm` + `cand_kv` +
   `tile_states_proj` + `st0`, eliminating `states f32[B, 39, 256]` (`%copy-start.1` VMEM evict)
   and `_pack_kv_fixed` completely.
4. `eps_cand_dv_fused_pallas`: Full fused `CandidateLayer + DiscardValue` (`CandEmbed + TileSel +
   QNorm + Q + CandCrossAttn + Out + Res + FFN + Res + DiscardValue`) in 256-cand super-tiles.
5. `eps_value_graph_head_pallas`: Fused VMEM `ValueGraphHead` (`span_w` / `disc_w_t` zero-XLU
   `axis=0` softmax, `base_z` `vperm`, 3x `RMSNorm`, split `g_hid` + once-per-game `st0` proj,
   exact FP32 `g_out` / `g_exact_out` / `g_out_bias`, `rep_b`, `base_b`).

Every VMEM BlockSpec, scratch buffer, and register tile obeys strict `(8k, 128m)` alignment,
zero `bool` (`i1`) broadcasts, zero `int16 -> uint32` bitcasts, and `<= 48 MiB` total DB VMEM.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..kernels import make_tpu_compiler_params, pl, pltpu

EPS_FIXED: int = 39
EPS_HEADS: int = 8
EPS_HEAD_DIM: int = 16
EPS_ATTN_DIM: int = 128
EPS_CAND_CODES: int = 109
EPS_REL_ATTR_W: int = 9
EPS_REL_VOCAB: int = 112
_LOG2E: float = 1.4426950408889634


def _build_tile_rel_lut_np() -> tuple[np.ndarray, np.ndarray]:
    """Build exact `[35, 35]` `s1` and `s2` LUTs matching `eps_tile_rel_23` verbatim."""
    s1 = np.zeros((35, 35), dtype=np.int32)
    s2 = np.zeros((35, 35), dtype=np.int32)
    for u in range(1, 35):
        q = u - 1
        for v in range(1, 35):
            k = v - 1
            if q == k:
                r = 0
            elif q < 27 and k < 27:
                if (q // 9) == (k // 9):
                    d = k - q
                    r = (d + 9) if d < 0 else (d + 8)
                else:
                    r = 17 if (q % 9) == (k % 9) else 18
            elif q < 27 or k < 27:
                r = 22
            elif q < 31 and k < 31:
                r = 19
            elif q >= 31 and k >= 31:
                r = 20
            else:
                r = 21
            if r < 15:
                s1[u, v] = r + 1
            else:
                s2[u, v] = r - 14
    return s1, s2


def _build_own_rel_lut_np() -> np.ndarray:
    """Build exact `[5, 5]` `s3` owner-relation LUT matching `build_rel_codes_matrix` verbatim."""
    s3 = np.zeros((5, 5), dtype=np.int32)
    for oq in range(5):
        for ok in range(5):
            if oq > 0 and ok > 0:
                s3[oq, ok] = 1 + ((ok - oq + 4) & 3)
            elif oq == 0 and ok > 0:
                s3[oq, ok] = 4 + ok
            elif oq > 0 and ok == 0:
                s3[oq, ok] = 8 + oq
    return s3


_TILE_S1_LUT_NP, _TILE_S2_LUT_NP = _build_tile_rel_lut_np()
_OWN_S3_LUT_NP = _build_own_rel_lut_np()


def _phase_jnp(ev: jax.Array, rk: jax.Array) -> jax.Array:
    """Exact phase(ev, rk) matching `build_rel_codes_matrix` in `ext_epsilon_tpu.hpp`."""
    return jnp.where(
        rk > 0,
        jnp.int32(1) + (ev >= rk).astype(jnp.int32) + (ev > rk).astype(jnp.int32),
        jnp.int32(0),
    )


def rel_attr_to_rel_codes(
    rel_attr: jax.Array,
    valid_seq: jax.Array | None = None,
) -> jax.Array:
    """Convert compact `rel_attr [B, S, 9]` to bit-exact `rel_codes [B, S, S, 2]` int16.

    Matches `build_rel_codes_matrix` (`ext_epsilon_tpu.hpp:1259-1360`) bit-for-bit across all
    7 relational nibble slots `(s0..s6)` and padded rows/cols (`q >= valid_seq` or `k >= valid_seq`).
    """
    a = jnp.asarray(rel_attr, dtype=jnp.int32)
    bsz, s_len, _ = a.shape
    pos = jnp.arange(s_len, dtype=jnp.int32)
    t_type = jnp.where(
        pos == 0,
        jnp.int32(0),
        jnp.where(pos < 5, jnp.int32(1), jnp.where(pos < EPS_FIXED, jnp.int32(2), jnp.int32(3))),
    )
    tq = t_type[None, :, None]
    tk = t_type[None, None, :]

    aq0 = jnp.clip(a[:, :, 0], 0, 34)[:, :, None]
    ak0 = jnp.clip(a[:, :, 0], 0, 34)[:, None, :]
    oq = jnp.clip(a[:, :, 1], 0, 4)[:, :, None]
    ok = jnp.clip(a[:, :, 1], 0, 4)[:, None, :]
    aq2 = a[:, :, 2][:, :, None]
    ak2 = a[:, :, 2][:, None, :]
    ak3 = a[:, :, 3][:, None, :]
    aq4 = a[:, :, 4][:, :, None]
    aq5 = a[:, :, 5][:, :, None]
    ak5 = a[:, :, 5][:, None, :]
    e_plus_1 = a[:, 0, 2][:, None, None]

    s0 = jnp.int32(4) * tq + tk

    s1_lut = jnp.asarray(_TILE_S1_LUT_NP, dtype=jnp.int32)
    s2_lut = jnp.asarray(_TILE_S2_LUT_NP, dtype=jnp.int32)
    s3_lut = jnp.asarray(_OWN_S3_LUT_NP, dtype=jnp.int32)
    s1 = s1_lut[aq0, ak0]
    s2 = s2_lut[aq0, ak0]
    s3 = s3_lut[oq, ok]

    after_last = ((aq4 > 0) & (ak2 > aq4)).astype(jnp.int32)
    s4_ev = jnp.int32(1) + _phase_jnp(ak2, ak3) + jnp.int32(4) * after_last
    s4_seat = jnp.int32(9) + _phase_jnp(aq2, ak3)
    s4 = jnp.where(tk == 3, s4_ev, jnp.where((tq == 3) & (tk == 1), s4_seat, jnp.int32(0)))

    d = ak2 - aq2
    mag = jnp.abs(d)
    stp = (
        (mag >= 1).astype(jnp.int32)
        + (mag >= 2).astype(jnp.int32)
        + (mag >= 4).astype(jnp.int32)
        + (mag >= 8).astype(jnp.int32)
    )
    sgn = jnp.where(d > 0, jnp.int32(1), jnp.where(d < 0, jnp.int32(-1), jnp.int32(0)))
    s5_ee = jnp.int32(5) + sgn * stp
    age = e_plus_1 - ak2
    s5_fe = (
        jnp.int32(10)
        + (age >= 5).astype(jnp.int32)
        + (age >= 9).astype(jnp.int32)
        + (age >= 17).astype(jnp.int32)
    )
    s5 = jnp.where(
        (tq == 3) & (tk == 3), s5_ee, jnp.where((tq != 3) & (tk == 3), s5_fe, jnp.int32(0))
    )

    fwd = (aq5 > 0) & (aq5 == ak2)
    bwd = (~fwd) & (ak5 > 0) & (ak5 == aq2)
    s6_ee = fwd.astype(jnp.int32) + jnp.int32(2) * bwd.astype(jnp.int32)

    ak_saf = jnp.where(
        oq == 2,
        a[:, None, :, 6],
        jnp.where(oq == 3, a[:, None, :, 7], jnp.where(oq == 4, a[:, None, :, 8], jnp.int32(0))),
    )
    aq_saf = jnp.where(
        ok == 2,
        a[:, :, None, 6],
        jnp.where(ok == 3, a[:, :, None, 7], jnp.where(ok == 4, a[:, :, None, 8], jnp.int32(0))),
    )
    s6 = jnp.where(
        (tq == 3) & (tk == 3),
        s6_ee,
        jnp.where(
            (tq == 1) & (tk == 2) & (oq >= 2),
            jnp.int32(3) + ak_saf,
            jnp.where(
                (tq == 2) & (tk == 1) & (ok >= 2),
                jnp.int32(7) + aq_saf,
                jnp.int32(0),
            ),
        ),
    )

    u16 = jnp.uint16
    w0 = (
        (s0.astype(jnp.uint32) & jnp.uint32(0xF))
        | ((s1.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(4))
        | ((s2.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(8))
        | ((s3.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(12))
    ).astype(u16)
    w1 = (
        (s4.astype(jnp.uint32) & jnp.uint32(0xF))
        | ((s5.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(4))
        | ((s6.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(8))
    ).astype(u16)
    codes = jnp.stack([w0.astype(jnp.int16), w1.astype(jnp.int16)], axis=-1)
    if valid_seq is not None:
        vs = jnp.asarray(valid_seq, dtype=jnp.int32).reshape(bsz, 1, 1)
        mask = (pos[None, :, None] < vs) & (pos[None, None, :] < vs)
        codes = jnp.where(mask[..., None], codes, jnp.int16(0))
    return codes


def _vperm_axis1(tbl: jax.Array, idx: jax.Array) -> jax.Array:
    """Hardware TPU XLU `tpu.dynamic_gather` along `axis=1` (`[R, 128]` with `0..127` indices)."""
    dnums = lax.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(1,),
        start_index_map=(1,),
        operand_batching_dims=(0,),
        start_indices_batching_dims=(0,),
    )
    return lax.gather(
        tbl,
        idx[..., None],
        dnums,
        (1, 1),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _select4(
    idx: jax.Array,
    c0: jax.Array,
    c1: jax.Array,
    c2: jax.Array,
    c3: jax.Array,
) -> jax.Array:
    """Branchless 4-way VPU select for `idx` in `{0, 1, 2, 3}` (0 VREGs for SMEM scalars)."""
    return jnp.where(
        idx >= 2,
        jnp.where(idx >= 3, c3, c2),
        jnp.where(idx >= 1, c1, c0),
    )


def _pack_8_rows(
    r0: jax.Array,
    r1: jax.Array,
    r2: jax.Array,
    r3: jax.Array,
    r4: jax.Array,
    r5: jax.Array,
    r6: jax.Array,
    r7: jax.Array,
) -> jax.Array:
    """Pack eight `(1, 128)` f32 rows into one `(8, 128)` VREG via pure `(8, 128)` VPU selects."""
    sub = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    lo = jnp.where(
        sub >= 2,
        jnp.where(sub >= 3, jnp.broadcast_to(r3, (8, 128)), jnp.broadcast_to(r2, (8, 128))),
        jnp.where(sub >= 1, jnp.broadcast_to(r1, (8, 128)), jnp.broadcast_to(r0, (8, 128))),
    )
    hi = jnp.where(
        sub >= 6,
        jnp.where(sub >= 7, jnp.broadcast_to(r7, (8, 128)), jnp.broadcast_to(r6, (8, 128))),
        jnp.where(sub >= 5, jnp.broadcast_to(r5, (8, 128)), jnp.broadcast_to(r4, (8, 128))),
    )
    return jnp.where(sub >= 4, hi, lo)


def _choose_bt(count: int, max_bt: int) -> int:
    """Pick largest power-of-two tile `<= max_bt` dividing `count` cleanly."""
    bt = min(max_bt, max(1, count))
    while bt > 1:
        if count % bt == 0:
            return bt
        bt //= 2
    return 1


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _make_k_strips(s8: int) -> tuple[tuple[int, int], ...]:
    """Partition `0..s8` into `<= 64`-row 8-aligned strips never crossing `128`-row boundaries."""
    strips: list[tuple[int, int]] = []
    if s8 <= 0:
        return ()
    first8 = min(8, s8)
    strips.append((0, first8))
    cur = first8
    if cur < min(32, s8):
        nxt = min(32, s8)
        strips.append((cur, nxt))
        cur = nxt
    while cur < s8:
        chunk_end = ((cur // 128) + 1) * 128
        nxt = min(cur + 64, chunk_end, s8)
        strips.append((cur, nxt))
        cur = nxt
    return tuple(strips)


def _pack_rel_bias_tables(rel_table: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Precompute pinned VMEM `m40_all [320, 128]`, `t56_tbl [8, 128]`, and SMEM `rt_smem [8, 128]`.

    Subtracts `t1[0] + t2[0]` into `base` so tile index `a0 == 0` has identically zero rows/cols,
    reducing tile+owner bilinear rank to `34 + 5 = 39 <= 40` rows and total `K_aug`/`Q_aug` to
    exact `64` rows (`4 x 64 = 256` single systolic tile for 2 games x 2 heads).
    """
    rt = rel_table.astype(jnp.float32)  # [112, 8]
    t0 = rt[0:16, :]
    t1 = rt[16:32, :]
    t2 = rt[32:48, :]
    t3 = rt[48:64, :]
    t4 = rt[64:80, :]
    t5 = rt[80:96, :]
    t6 = rt[96:112, :]

    s1_idx = jnp.asarray(_TILE_S1_LUT_NP, dtype=jnp.int32)  # [35, 35]
    s2_idx = jnp.asarray(_TILE_S2_LUT_NP, dtype=jnp.int32)  # [35, 35]
    s3_idx = jnp.asarray(_OWN_S3_LUT_NP, dtype=jnp.int32)  # [5, 5]

    base_tile = t1[0:1, :] + t2[0:1, :]  # [1, 8]
    m_tile_34 = jnp.transpose(
        t1[s1_idx[1:, 1:]] + t2[s2_idx[1:, 1:]] - base_tile[None, :, :],
        (2, 1, 0),
    )  # [8, 34, 34]
    m_own = jnp.transpose(t3[s3_idx], (2, 1, 0))  # [8, 5, 5]

    m_40 = jnp.zeros((EPS_HEADS, 40, 128), dtype=jnp.float32)
    m_40 = m_40.at[:, 0:34, 0:34].set(m_tile_34)
    m_40 = m_40.at[:, 34:39, 34:39].set(m_own)
    m40_all = m_40.reshape(EPS_HEADS * 40, 128)

    base = base_tile + t4[0:1, :] + t5[0:1, :] + t6[0:1, :]
    dt4 = t4 - t4[0:1, :]
    dt5 = t5 - t5[0:1, :]
    dt6 = t6 - t6[0:1, :]
    d4_extra = dt4[5:9, :] - dt4[1:5, :]

    # t56_tbl [8, 128]:
    #   16*s6 + s5 (s6 in 0..2, s5 in 0..9 -> cols 0..41): dt5_eff[s5] + dt6_eff[s6]
    #   64: 0.0, 65..68: d4_extra[0..3]
    z18 = jnp.zeros((1, EPS_HEADS), dtype=jnp.float32)
    dt5_eff = jnp.concatenate([z18, dt5[1:10, :]], axis=0)  # [10, 8]
    dt6_eff = jnp.concatenate([z18, dt6[1:3, :]], axis=0)  # [3, 8]
    t56_tbl = jnp.zeros((EPS_HEADS, 128), dtype=jnp.float32)
    for s6_i in range(3):
        t56_tbl = t56_tbl.at[:, 16 * s6_i : 16 * s6_i + 10].set(
            (dt5_eff + dt6_eff[s6_i : s6_i + 1, :]).T
        )
    t56_tbl = t56_tbl.at[:, 65:69].set(d4_extra.T)

    rt_smem = jnp.zeros((EPS_HEADS, 128), dtype=jnp.float32)
    rt_smem = rt_smem.at[:, 0:16].set((t0 + base).T)
    rt_smem = rt_smem.at[:, 16:32].set(dt4.T)
    rt_smem = rt_smem.at[:, 32:48].set(dt5.T)
    rt_smem = rt_smem.at[:, 48:64].set(dt6.T)
    rt_smem = rt_smem.at[:, 64:68].set(d4_extra.T)
    return m40_all, t56_tbl, rt_smem


def _pack_attr_16(
    rel_attr: jax.Array,
    k_valid: jax.Array,
    s128: int,
) -> jax.Array:
    """Pack `rel_attr [B, S, 9]` + `k_valid [B, S]` into `(8k, 128m)` `[B, 16, S128]` int32."""
    bsz, s_len, _ = rel_attr.shape
    a = jnp.asarray(rel_attr, dtype=jnp.int32)
    a0 = jnp.clip(a[:, :, 0], 0, 34)
    a1 = jnp.clip(a[:, :, 1], 0, 4)
    a2 = a[:, :, 2]
    a3 = a[:, :, 3]
    a4 = a[:, :, 4]
    a5 = a[:, :, 5]
    a6 = jnp.clip(a[:, :, 6], 0, 3)
    a7 = jnp.clip(a[:, :, 7], 0, 3)
    a8 = jnp.clip(a[:, :, 8], 0, 3)
    kv = k_valid.astype(jnp.int32)

    e_plus_1 = jnp.broadcast_to(a[:, 0:1, 2], (bsz, s_len))
    if s_len >= 5:
        rk1 = jnp.broadcast_to(a[:, 1:2, 3], (bsz, s_len))
        rk2 = jnp.broadcast_to(a[:, 2:3, 3], (bsz, s_len))
        rk3 = jnp.broadcast_to(a[:, 3:4, 3], (bsz, s_len))
        rk4 = jnp.broadcast_to(a[:, 4:5, 3], (bsz, s_len))
        ok_pk = jnp.broadcast_to(
            a1[:, 1:2]
            | (a1[:, 2:3] << jnp.int32(4))
            | (a1[:, 3:4] << jnp.int32(8))
            | (a1[:, 4:5] << jnp.int32(12)),
            (bsz, s_len),
        )
    else:
        z0 = jnp.zeros((bsz, s_len), dtype=jnp.int32)
        rk1 = z0
        rk2 = z0
        rk3 = z0
        rk4 = z0
        ok_pk = z0

    packed = jnp.stack(
        [a0, a1, a2, a3, a4, a5, kv, e_plus_1, a6, a7, a8, rk1, rk2, rk3, rk4, ok_pk],
        axis=1,
    )  # [B, 16, S]
    if s128 > s_len:
        packed = jnp.pad(packed, ((0, 0), (0, 0), (0, s128 - s_len)), constant_values=jnp.int32(0))
    return packed


def _pack_qkv_heads(x: jax.Array, seq_pad: int, scale: float = 1.0) -> jax.Array:
    """Reshape `[B, L, 128]` -> `(8k, 128m)`-aligned `[B, 8, 16, seq_pad]` f32."""
    bsz, length, _ = x.shape
    xh = x.astype(jnp.float32)
    if scale != 1.0:
        xh = xh * jnp.float32(scale)
    xh = jnp.transpose(xh.reshape(bsz, length, EPS_HEADS, EPS_HEAD_DIM), (0, 2, 3, 1))
    if seq_pad > length:
        xh = jnp.pad(xh, ((0, 0), (0, 0), (0, 0), (0, seq_pad - length)))
    return xh


def _unpack_out_heads(out_h: jax.Array, q_len: int) -> jax.Array:
    """Inverse of `_pack_qkv_heads`: `[B, 8, 16, Q_pad]` -> `[B, Q, 128]` f32."""
    bsz = out_h.shape[0]
    return jnp.transpose(out_h[:, :, :, :q_len], (0, 3, 1, 2)).reshape(bsz, q_len, EPS_ATTN_DIM)


def _broadcast_col_from_row(row_1x128: jax.Array) -> jax.Array:
    """Broadcast `(1, 128)` token vector into `(128, 128)` columns via 4-cycle XLU transpose."""
    return jnp.swapaxes(jnp.broadcast_to(row_1x128, (128, 128)), 0, 1)


def _tok_type_from_pos(pos: jax.Array, lim: int) -> jax.Array:
    """Map local token positions to type `{0, 1, 2, 3}` (or `-1` for `pos >= lim`)."""
    t = jnp.where(
        pos == 0,
        jnp.int32(0),
        jnp.where(pos < 5, jnp.int32(1), jnp.where(pos < EPS_FIXED, jnp.int32(2), jnp.int32(3))),
    )
    return jnp.where(pos < jnp.int32(lim), t, jnp.int32(-1))


def _build_u40_chunk(a0_1x128: jax.Array, a1_1x128: jax.Array) -> jax.Array:
    """Build exact `[40, 128]` 0/1 indicator (`0..33` tile `a0-1`, `34..38` owner `a1+34`, `39`=0)."""
    r40 = lax.broadcasted_iota(jnp.int32, (40, 128), 0)
    target = jnp.where(
        r40 >= jnp.int32(34),
        jnp.broadcast_to(a1_1x128, (40, 128)) + jnp.int32(34),
        jnp.broadcast_to(a0_1x128, (40, 128)) - jnp.int32(1),
    )
    return (target == r40).astype(jnp.float32)


def _build_q_extra8(ab0_q: jax.Array, local_q_pos_1x128: jax.Array, q_len: int) -> jax.Array:
    """Build game-shared `[8, 128]` rows `56..63` of `Q_aug` (`s6b_0..2`, `0`, `tq == 0..3`)."""
    z1 = jnp.zeros((1, 128), dtype=jnp.float32)
    tq = _tok_type_from_pos(local_q_pos_1x128, q_len)
    oq = ab0_q[1:2, :]
    is_tq1 = tq == 1
    return _pack_8_rows(
        (is_tq1 & (oq == 2)).astype(jnp.float32),
        (is_tq1 & (oq == 3)).astype(jnp.float32),
        (is_tq1 & (oq == 4)).astype(jnp.float32),
        z1,
        (tq == 0).astype(jnp.float32),
        is_tq1.astype(jnp.float32),
        (tq == 2).astype(jnp.float32),
        (tq == 3).astype(jnp.float32),
    )


def _build_k_extra8(
    ab1_k: jax.Array,
    ph_k: jax.Array,
    age_bin: jax.Array,
    c0: int,
    s_len: int,
    has_events: bool,
    rt_ref: Any,
    h: int,
) -> jax.Array:
    """Build head-specific `[8, 128]` rows `56..63` of `K_aug` (`k_s6b_0..2`, `0`, `k_s0_0..3`)."""
    z1 = jnp.zeros((1, 128), dtype=jnp.float32)
    pos_k = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(c0)
    tk = _tok_type_from_pos(pos_k, s_len)
    is_tk2 = tk == 2
    is_tk3 = tk == 3

    dt6_3 = rt_ref[h, 51]
    dt6_4 = rt_ref[h, 52]
    dt6_5 = rt_ref[h, 53]
    dt6_6 = rt_ref[h, 54]
    k_s6b_0 = jnp.where(is_tk2, _select4(ab1_k[0:1, :], dt6_3, dt6_4, dt6_5, dt6_6), z1)
    k_s6b_1 = jnp.where(is_tk2, _select4(ab1_k[1:2, :], dt6_3, dt6_4, dt6_5, dt6_6), z1)
    k_s6b_2 = jnp.where(is_tk2, _select4(ab1_k[2:3, :], dt6_3, dt6_4, dt6_5, dt6_6), z1)

    if has_events:
        d4_no = jnp.where(
            is_tk3,
            _select4(ph_k, rt_ref[h, 17], rt_ref[h, 18], rt_ref[h, 19], rt_ref[h, 20]),
            z1,
        )
        d5_age = jnp.where(
            is_tk3,
            _select4(age_bin, rt_ref[h, 42], rt_ref[h, 43], rt_ref[h, 44], rt_ref[h, 45]),
            z1,
        )
    else:
        d4_no = z1
        d5_age = z1

    tk_safe = jnp.maximum(tk, jnp.int32(0))
    k_s0_0 = (
        _select4(tk_safe, rt_ref[h, 0], rt_ref[h, 1], rt_ref[h, 2], rt_ref[h, 3]) + d4_no + d5_age
    )
    k_s0_1 = (
        _select4(tk_safe, rt_ref[h, 4], rt_ref[h, 5], rt_ref[h, 6], rt_ref[h, 7]) + d4_no + d5_age
    )
    k_s0_2 = (
        _select4(tk_safe, rt_ref[h, 8], rt_ref[h, 9], rt_ref[h, 10], rt_ref[h, 11]) + d4_no + d5_age
    )
    k_s0_3 = _select4(tk_safe, rt_ref[h, 12], rt_ref[h, 13], rt_ref[h, 14], rt_ref[h, 15]) + d4_no
    return _pack_8_rows(k_s6b_0, k_s6b_1, k_s6b_2, z1, k_s0_0, k_s0_1, k_s0_2, k_s0_3)


def _build_seat_bias_8(
    ab0_q: jax.Array,
    ab1_q: jax.Array,
    local_q_pos_1x128: jax.Array,
    q_len: int,
    has_ev_q: bool,
    rt_ref: Any,
    h: int,
) -> jax.Array:
    """Build exact `[8, 128]` `s4b + s6c` bias for key rows `k = 1..4` (rows `0, 5, 6, 7` = 0)."""
    z1 = jnp.zeros((1, 128), dtype=jnp.float32)
    tq = _tok_type_from_pos(local_q_pos_1x128, q_len)
    is_tq2 = tq == 2
    is_tq3 = tq == 3

    dt6_7 = rt_ref[h, 55]
    dt6_8 = rt_ref[h, 56]
    dt6_9 = rt_ref[h, 57]
    dt6_10 = rt_ref[h, 58]
    q_s6c_0 = jnp.where(is_tq2, _select4(ab1_q[0:1, :], dt6_7, dt6_8, dt6_9, dt6_10), z1)
    q_s6c_1 = jnp.where(is_tq2, _select4(ab1_q[1:2, :], dt6_7, dt6_8, dt6_9, dt6_10), z1)
    q_s6c_2 = jnp.where(is_tq2, _select4(ab1_q[2:3, :], dt6_7, dt6_8, dt6_9, dt6_10), z1)

    dt4_9 = rt_ref[h, 25]
    dt4_10 = rt_ref[h, 26]
    dt4_11 = rt_ref[h, 27]
    dt4_12 = rt_ref[h, 28]
    aq2 = ab0_q[2:3, :]
    ok_pk = ab1_q[7:8, :]

    seat_rows: list[jax.Array] = []
    for k_i in range(4):
        ok_k = jnp.bitwise_and(ok_pk >> jnp.int32(4 * k_i), jnp.int32(0xF))
        s6c_k = jnp.where(
            ok_k == 2,
            q_s6c_0,
            jnp.where(ok_k == 3, q_s6c_1, jnp.where(ok_k == 4, q_s6c_2, z1)),
        )
        if has_ev_q:
            s4b_k = jnp.where(
                is_tq3,
                _select4(
                    _phase_jnp(aq2, ab1_q[3 + k_i : 4 + k_i, :]),
                    dt4_9,
                    dt4_10,
                    dt4_11,
                    dt4_12,
                ),
                z1,
            )
            seat_rows.append(s4b_k + s6c_k)
        else:
            seat_rows.append(s6c_k)
    return _pack_8_rows(z1, seat_rows[0], seat_rows[1], seat_rows[2], seat_rows[3], z1, z1, z1)


def _compute_ev_d4x_strip(
    ak2_c: jax.Array,
    ph_k_c: jax.Array,
    ak5_c: jax.Array | None,
    ab0_q: jax.Array,
    q_local_pos_2d: jax.Array,
    k0: int,
    q_len: int,
    s_len: int,
    has_ev_q: bool,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute game-shared `d4x_idx` (`64..68`) and `ev_idx` (`0..41`) for strip `[k0:k0+kr]`."""
    kr = int(ak2_c.shape[0])
    k_pos = lax.broadcasted_iota(jnp.int32, (kr, 128), 0) + jnp.int32(k0)
    k_is_ev = (k_pos >= jnp.int32(EPS_FIXED)) & (k_pos < jnp.int32(s_len))
    aq4_b = jnp.broadcast_to(ab0_q[4:5, :], (kr, 128))
    after_last = k_is_ev & (aq4_b > 0) & (ak2_c > aq4_b)
    d4x_idx = jnp.int32(64) + jnp.where(after_last, jnp.int32(1) + ph_k_c, jnp.int32(0))
    if not has_ev_q:
        return d4x_idx, None

    assert ak5_c is not None
    q_is_ev = (q_local_pos_2d >= jnp.int32(EPS_FIXED)) & (q_local_pos_2d < jnp.int32(q_len))
    ee = k_is_ev & q_is_ev
    aq2_b = jnp.broadcast_to(ab0_q[2:3, :], (kr, 128))
    d = ak2_c - aq2_b
    pos_v = jnp.where(
        d >= 4,
        jnp.where(d >= 8, jnp.int32(9), jnp.int32(8)),
        jnp.where(d >= 2, jnp.int32(7), jnp.where(d >= 1, jnp.int32(6), jnp.int32(5))),
    )
    neg_v = jnp.where(
        d <= -4,
        jnp.where(d <= -8, jnp.int32(1), jnp.int32(2)),
        jnp.where(d <= -2, jnp.int32(3), jnp.int32(4)),
    )
    s5_val = jnp.where(d >= 0, pos_v, neg_v)

    aq5_b = jnp.broadcast_to(ab0_q[5:6, :], (kr, 128))
    fwd = ee & (aq5_b > 0) & (aq5_b == ak2_c)
    bwd = ee & (~fwd) & (ak5_c > 0) & (ak5_c == aq2_b)
    s6_val = jnp.where(fwd, jnp.int32(1), jnp.where(bwd, jnp.int32(2), jnp.int32(0)))
    ev_idx = jnp.where(ee, s5_val + jnp.int32(16) * s6_val, jnp.int32(0))
    return d4x_idx, ev_idx


def _softmax_epilogue_strip(
    s_buf: Any,
    p_buf: Any,
    r_off: int,
    c_off: int,
    kv_col_buf: Any,
    kv_slot: int | None,
    t56_h: jax.Array,
    seat_bias_8: jax.Array,
    d4x_idx_buf: Any,
    ev_idx_buf: Any,
    idx_slot: int | None,
    idx_c0: int,
    k_strips: tuple[tuple[int, int], ...],
    *,
    has_events: bool,
    has_ev_q: bool,
    use_exact_softmax: bool,
) -> None:
    """Zero-XLU `axis=0` VREG-safe epilogue + softmax over one `[S8, 128]` quadrant."""
    neg_inf = jnp.float32(-1.0e30)
    log2e = jnp.float32(_LOG2E)
    mx = jnp.full((1, 128), -1.0e30, dtype=jnp.float32)

    for k0, k1 in k_strips:
        kr = k1 - k0
        st = s_buf[r_off + k0 : r_off + k1, c_off : c_off + 128]
        if k0 == 0:
            st = st + seat_bias_8
        if has_events and k1 > EPS_FIXED:
            tbl = jnp.broadcast_to(t56_h, (kr, 128))
            ek0 = k0 - 32
            ek1 = k1 - 32
            d4x_sl = (
                d4x_idx_buf[idx_slot, ek0:ek1, idx_c0 : idx_c0 + 128]
                if idx_slot is not None
                else d4x_idx_buf[ek0:ek1, idx_c0 : idx_c0 + 128]
            )
            st = st + _vperm_axis1(tbl, d4x_sl)
            if has_ev_q:
                ev_sl = (
                    ev_idx_buf[idx_slot, ek0:ek1, idx_c0 : idx_c0 + 128]
                    if idx_slot is not None
                    else ev_idx_buf[ek0:ek1, idx_c0 : idx_c0 + 128]
                )
                st = st + _vperm_axis1(tbl, ev_sl)
        kv_sl = kv_col_buf[kv_slot, k0:k1, :] if kv_slot is not None else kv_col_buf[k0:k1, :]
        st = jnp.where(kv_sl > 0, st, neg_inf)
        s_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] = st
        mx = jnp.maximum(mx, jnp.max(st, axis=0, keepdims=True))

    sm = jnp.zeros((1, 128), dtype=jnp.float32)
    for k0, k1 in k_strips:
        st = s_buf[r_off + k0 : r_off + k1, c_off : c_off + 128]
        e = jnp.exp(st - mx) if use_exact_softmax else jnp.exp2((st - mx) * log2e)
        p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] = e
        sm = sm + jnp.sum(e, axis=0, keepdims=True)

    if use_exact_softmax:
        for k0, k1 in k_strips:
            p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] = (
                p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] / sm
            )
    else:
        inv_sm = lax.reciprocal(sm)
        for k0, k1 in k_strips:
            p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] = (
                p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] * inv_sm
            )


def _eps_rel_self_attn_4g_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_attr: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Regime 1 (`Q <= 64, S <= 128`): 4-game x 2-head dense `[256, 256]` Dual-MXU kernel."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    has_ev_q = q_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    b_pad = _align_up(bsz, 4)
    n_sp = b_pad // 4
    if bt is not None:
        if bt <= 0 or bsz % bt != 0:
            raise ValueError(f"eps_rel_self_attn_pallas: B={bsz} not divisible by bt={bt}")
        eff_sp = _choose_bt(n_sp, max(1, bt // 4))
    else:
        eff_sp = _choose_bt(n_sp, 2)
    n_tiles = n_sp // eff_sp

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    # Pack 4 games of Q [B_pad, Q, 128] -> [n_sp, 8, 16, 256] (64 cols/game).
    q_h = _pack_qkv_heads(_pad_b(q), 64, scale=0.25)  # [b_pad, 8, 16, 64]
    q_sp = jnp.transpose(
        q_h.reshape(n_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 64), (0, 2, 3, 1, 4)
    ).reshape(n_sp, EPS_HEADS, EPS_HEAD_DIM, 256)
    k_sp = _pack_qkv_heads(_pad_b(k), 128).reshape(n_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 128)
    v_sp = _pack_qkv_heads(_pad_b(v), 128).reshape(n_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 128)
    attr_k_sp = _pack_attr_16(_pad_b(rel_attr), _pad_b(k_valid), 128).reshape(n_sp, 4, 16, 128)
    attr_q_pad = attr_k_sp[:, :, :, :q_len]
    attr_q_64 = jnp.pad(attr_q_pad, ((0, 0), (0, 0), (0, 0), (0, 64 - q_len)))
    attr_q_sp = jnp.transpose(attr_q_64, (0, 2, 1, 3)).reshape(n_sp, 16, 256)

    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        q_ref,
        k_ref,
        v_ref,
        ak_ref,
        aq_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        out_ref,
        uq_buf,
        eq_buf,
        k_mat_a,
        q_mat_a,
        s_buf_a,
        p_buf_a,
        v_mat_a,
        o_buf_a,
        k_mat_b,
        q_mat_b,
        s_buf_b,
        p_buf_b,
        v_mat_b,
        o_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = attn_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]  # [8, 128]
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)
        z16_128 = jnp.zeros((16, 128), dtype=jnp.float32)
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        local_q1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))

        # Pre-zero static unused blocks ONCE per program.
        uq_buf[40:128, 0:128] = jnp.zeros((88, 128), dtype=jnp.float32)
        uq_buf[40:128, 128:256] = jnp.zeros((88, 128), dtype=jnp.float32)
        for km, qm, vm, pb in (
            (k_mat_a, q_mat_a, v_mat_a, p_buf_a),
            (k_mat_b, q_mat_b, v_mat_b, p_buf_b),
        ):
            for r0, c_zero in (
                (0, 128),
                (64, 128),
                (128, 0),
                (192, 0),
                (256, 128),
                (320, 128),
                (384, 0),
                (448, 0),
            ):
                km[r0 : r0 + 64, c_zero : c_zero + 128] = z64_128
            for r0 in (0, 64, 128, 192):
                qm[r0 : r0 + 64, 128:256] = z64_128
            for r0 in (256, 320, 384, 448):
                qm[r0 : r0 + 64, 0:128] = z64_128
            for r0, c_zero in (
                (0, 128),
                (16, 128),
                (32, 0),
                (48, 0),
                (64, 128),
                (80, 128),
                (96, 0),
                (112, 0),
            ):
                vm[r0 : r0 + 16, c_zero : c_zero + 128] = z16_128
            if s8 < 128:
                zt = jnp.zeros((128 - s8, 128), dtype=jnp.float32)
                pb[s8:128, 0:128] = zt
                pb[s8:128, 128:256] = zt
                pb[128 + s8 : 256, 0:128] = zt
                pb[128 + s8 : 256, 128:256] = zt

        def _sp_body(sp: Any, _: Any) -> None:
            # 1. Build uq_buf [128, 256] for all 4 games & run 1 all-8-head m40 @ uq GEMM.
            aq0_l = aq_ref[sp, 0:8, 0:128]
            aq1_l = aq_ref[sp, 8:16, 0:128]
            aq0_r = aq_ref[sp, 0:8, 128:256]
            aq1_r = aq_ref[sp, 8:16, 128:256]
            uq_buf[0:40, 0:128] = _build_u40_chunk(aq0_l[0:1, :], aq0_l[1:2, :])
            uq_buf[0:40, 128:256] = _build_u40_chunk(aq0_r[0:1, :], aq0_r[1:2, :])
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=attn_prec,
                preferred_element_type=jnp.float32,
            )

            # 2. Write game-shared Q_extra8 once into both Q_mat_A and Q_mat_B.
            qe_l = _build_q_extra8(aq0_l, local_q1, q_len)
            qe_r = _build_q_extra8(aq0_r, local_q1, q_len)
            qe_g0 = jnp.where(iota_c8 < jnp.int32(64), qe_l, jnp.float32(0.0))
            qe_g1 = jnp.where(iota_c8 >= jnp.int32(64), qe_l, jnp.float32(0.0))
            qe_g2 = jnp.where(iota_c8 < jnp.int32(64), qe_r, jnp.float32(0.0))
            qe_g3 = jnp.where(iota_c8 >= jnp.int32(64), qe_r, jnp.float32(0.0))
            for qm in (q_mat_a, q_mat_b):
                qm[56:64, 0:128] = qe_g0
                qm[120:128, 0:128] = qe_g1
                qm[184:192, 0:128] = qe_g0
                qm[248:256, 0:128] = qe_g1
                qm[312:320, 128:256] = qe_g2
                qm[376:384, 128:256] = qe_g3
                qm[440:448, 128:256] = qe_g2
                qm[504:512, 128:256] = qe_g3

            # 3. Write game-shared U_k_40 into K_mat_A/B + precompute ph_k, age_bin, kv, ev/d4x idx.
            ph_list: list[jax.Array] = []
            age_list: list[jax.Array] = []
            ak1_list: list[jax.Array] = []
            for gi, r_h0, r_h1 in ((0, 0, 128), (1, 64, 192), (2, 256, 384), (3, 320, 448)):
                ab0 = ak_ref[sp, gi, 0:8, :]
                ab1 = ak_ref[sp, gi, 8:16, :]
                ak1_list.append(ab1)
                uk = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                for km in (k_mat_a, k_mat_b):
                    km[r_h0 + 16 : r_h0 + 56, 0:128] = uk
                    km[r_h1 + 16 : r_h1 + 56, 128:256] = uk
                ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
                age_g = ab0[7:8, :] - ab0[2:3, :]
                age_bin_g = (
                    (age_g >= 5).astype(jnp.int32)
                    + (age_g >= 9).astype(jnp.int32)
                    + (age_g >= 17).astype(jnp.int32)
                )
                ph_list.append(ph_g)
                age_list.append(age_bin_g)

            # Build paired kv_col, d4x_idx, ev_idx in <= 64-row VREG-safe strips.
            for slot_i, (g_lo, g_hi, aq0_pair) in enumerate(((0, 1, aq0_l), (2, 3, aq0_r))):
                ab0_lo = ak_ref[sp, g_lo, 0:8, :]
                ab0_hi = ak_ref[sp, g_hi, 0:8, :]
                for k0, k1 in k_strips:
                    kr = k1 - k0
                    iota_k = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                    kv_lo = _broadcast_col_from_row(ab0_lo[6:7, :])[k0:k1, :]
                    kv_hi = _broadcast_col_from_row(ab0_hi[6:7, :])[k0:k1, :]
                    kv_col_buf[slot_i, k0:k1, :] = jnp.where(iota_k < jnp.int32(64), kv_lo, kv_hi)

                    if has_events and k1 > EPS_FIXED:
                        ek0 = k0 - 32
                        ek1 = k1 - 32
                        ak2_pair = jnp.where(
                            iota_k < jnp.int32(64),
                            _broadcast_col_from_row(ab0_lo[2:3, :])[k0:k1, :],
                            _broadcast_col_from_row(ab0_hi[2:3, :])[k0:k1, :],
                        )
                        ph_pair = jnp.where(
                            iota_k < jnp.int32(64),
                            _broadcast_col_from_row(ph_list[g_lo])[k0:k1, :],
                            _broadcast_col_from_row(ph_list[g_hi])[k0:k1, :],
                        )
                        ak5_pair = None
                        if has_ev_q:
                            ak5_pair = jnp.where(
                                iota_k < jnp.int32(64),
                                _broadcast_col_from_row(ab0_lo[5:6, :])[k0:k1, :],
                                _broadcast_col_from_row(ab0_hi[5:6, :])[k0:k1, :],
                            )
                        qloc_2d = jnp.where(iota_k < jnp.int32(64), iota_k, iota_k - jnp.int32(64))
                        d4i, evi = _compute_ev_d4x_strip(
                            ak2_pair,
                            ph_pair,
                            ak5_pair,
                            aq0_pair,
                            qloc_2d,
                            k0,
                            q_len,
                            s_len,
                            has_ev_q,
                        )
                        d4x_idx_buf[slot_i, ek0:ek1, :] = d4i
                        if evi is not None:
                            ev_idx_buf[slot_i, ek0:ek1, :] = evi

            # 4. Dual-MXU A/B ping-pong across 2 waves of 2 head-pairs each: (h0..3), (h4..7).
            def _fill_kq(km: Any, qm: Any, h0: int, h1: int) -> None:
                for hi, h, r_g0, r_g1, r_g2, r_g3, c_k in (
                    (0, h0, 0, 64, 256, 320, 0),
                    (1, h1, 128, 192, 384, 448, 128),
                ):
                    _ = hi
                    ql = q_ref[sp, h, :, 0:128]
                    qr = q_ref[sp, h, :, 128:256]
                    eq_l = eq_buf[h * 40 : (h + 1) * 40, 0:128]
                    eq_r = eq_buf[h * 40 : (h + 1) * 40, 128:256]
                    qm[r_g0 : r_g0 + 16, 0:128] = jnp.where(
                        iota_c16 < jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    qm[r_g0 + 16 : r_g0 + 56, 0:128] = jnp.where(
                        iota_c40 < jnp.int32(64), eq_l, jnp.float32(0.0)
                    )
                    qm[r_g1 : r_g1 + 16, 0:128] = jnp.where(
                        iota_c16 >= jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    qm[r_g1 + 16 : r_g1 + 56, 0:128] = jnp.where(
                        iota_c40 >= jnp.int32(64), eq_l, jnp.float32(0.0)
                    )
                    qm[r_g2 : r_g2 + 16, 128:256] = jnp.where(
                        iota_c16 < jnp.int32(64), qr, jnp.float32(0.0)
                    )
                    qm[r_g2 + 16 : r_g2 + 56, 128:256] = jnp.where(
                        iota_c40 < jnp.int32(64), eq_r, jnp.float32(0.0)
                    )
                    qm[r_g3 : r_g3 + 16, 128:256] = jnp.where(
                        iota_c16 >= jnp.int32(64), qr, jnp.float32(0.0)
                    )
                    qm[r_g3 + 16 : r_g3 + 56, 128:256] = jnp.where(
                        iota_c40 >= jnp.int32(64), eq_r, jnp.float32(0.0)
                    )
                    for gi, r_base in ((0, r_g0), (1, r_g1), (2, r_g2), (3, r_g3)):
                        km[r_base : r_base + 16, c_k : c_k + 128] = k_ref[sp, gi, h, :, :]
                        km[r_base + 56 : r_base + 64, c_k : c_k + 128] = _build_k_extra8(
                            ak1_list[gi],
                            ph_list[gi],
                            age_list[gi],
                            0,
                            s_len,
                            has_events,
                            rt_ref,
                            h,
                        )

            def _run_softmax_and_v(sb: Any, pb: Any, vm: Any, h0: int, h1: int) -> None:
                for h_off, h in ((0, h0), (128, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    sb_l = _build_seat_bias_8(aq0_l, aq1_l, local_q1, q_len, has_ev_q, rt_ref, h)
                    sb_r = _build_seat_bias_8(aq0_r, aq1_r, local_q1, q_len, has_ev_q, rt_ref, h)
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        0,
                        kv_col_buf,
                        0,
                        t56_h,
                        sb_l,
                        d4x_idx_buf,
                        ev_idx_buf,
                        0,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_ev_q,
                        use_exact_softmax=use_exact,
                    )
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        128,
                        kv_col_buf,
                        1,
                        t56_h,
                        sb_r,
                        d4x_idx_buf,
                        ev_idx_buf,
                        1,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_ev_q,
                        use_exact_softmax=use_exact,
                    )
                vm[0:16, 0:128] = v_ref[sp, 0, h0, :, :]
                vm[16:32, 0:128] = v_ref[sp, 1, h0, :, :]
                vm[32:48, 128:256] = v_ref[sp, 0, h1, :, :]
                vm[48:64, 128:256] = v_ref[sp, 1, h1, :, :]
                vm[64:80, 0:128] = v_ref[sp, 2, h0, :, :]
                vm[80:96, 0:128] = v_ref[sp, 3, h0, :, :]
                vm[96:112, 128:256] = v_ref[sp, 2, h1, :, :]
                vm[112:128, 128:256] = v_ref[sp, 3, h1, :, :]

            def _store_o(ob: Any, h0: int, h1: int) -> None:
                out_ref[sp, h0, :, 0:128] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[0:16, 0:128], ob[16:32, 0:128]
                )
                out_ref[sp, h1, :, 0:128] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[32:48, 0:128], ob[48:64, 0:128]
                )
                out_ref[sp, h0, :, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[64:80, 128:256], ob[80:96, 128:256]
                )
                out_ref[sp, h1, :, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[96:112, 128:256], ob[112:128, 128:256]
                )

            for ha0, ha1, hb0, hb1 in ((0, 1, 2, 3), (4, 5, 6, 7)):
                _fill_kq(k_mat_a, q_mat_a, ha0, ha1)
                _fill_kq(k_mat_b, q_mat_b, hb0, hb1)
                s_buf_a[...] = lax.dot_general(
                    k_mat_a[...],
                    q_mat_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_mat_b[...],
                    q_mat_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _run_softmax_and_v(s_buf_a, p_buf_a, v_mat_a, ha0, ha1)
                _run_softmax_and_v(s_buf_b, p_buf_b, v_mat_b, hb0, hb1)
                o_buf_a[...] = lax.dot_general(
                    v_mat_a[...],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                o_buf_b[...] = lax.dot_general(
                    v_mat_b[...],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _store_o(o_buf_a, ha0, ha1)
                _store_o(o_buf_b, hb0, hb1)

        lax.fori_loop(0, eff_sp, _sp_body, None)

    scratch_shapes = (
        pltpu.VMEM((128, 256), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 256), jnp.float32),  # eq_buf
        pltpu.VMEM((512, 256), jnp.float32),  # k_mat_a
        pltpu.VMEM((512, 256), jnp.float32),  # q_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_a
        pltpu.VMEM((128, 256), jnp.float32),  # v_mat_a
        pltpu.VMEM((128, 256), jnp.float32),  # o_buf_a
        pltpu.VMEM((512, 256), jnp.float32),  # k_mat_b
        pltpu.VMEM((512, 256), jnp.float32),  # q_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_b
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_b
        pltpu.VMEM((128, 256), jnp.float32),  # v_mat_b
        pltpu.VMEM((128, 256), jnp.float32),  # o_buf_b
        pltpu.VMEM((2, s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_sp = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_4g_q{q_len}_s{s_len}_sp{eff_sp}",
        out_shape=jax.ShapeDtypeStruct((n_sp, EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_sp, EPS_HEADS, EPS_HEAD_DIM, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 4, 16, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 16, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_sp, EPS_HEADS, EPS_HEAD_DIM, 256), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_sp, k_sp, v_sp, attr_k_sp, attr_q_sp, m40_all, t56_tbl, rt_smem)

    # Unpack [n_sp, 8, 16, 4, 64] -> [B, Q, 128].
    out_4 = jnp.transpose(
        out_sp.reshape(n_sp, EPS_HEADS, EPS_HEAD_DIM, 4, 64), (0, 3, 1, 2, 4)
    ).reshape(b_pad, EPS_HEADS, EPS_HEAD_DIM, 64)
    return _unpack_out_heads(out_4[:bsz], q_len)


def _eps_rel_self_attn_2g_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_attr: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Regime 2 (`64 < Q <= 128, S <= 128`): 2-game x 2-head exact `[256, 256, 256]` Dual-MXU."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    has_ev_q = q_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    b_pad = _align_up(bsz, 2)
    n_sp = b_pad // 2
    if bt is not None:
        if bt <= 0 or bsz % bt != 0:
            raise ValueError(f"eps_rel_self_attn_pallas: B={bsz} not divisible by bt={bt}")
        eff_sp = _choose_bt(n_sp, max(1, bt // 2))
    else:
        eff_sp = _choose_bt(n_sp, 4)
    n_tiles = n_sp // eff_sp

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    q_sp = _pack_qkv_heads(_pad_b(q), 128, scale=0.25).reshape(
        n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128
    )
    k_sp = _pack_qkv_heads(_pad_b(k), 128).reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128)
    v_sp = _pack_qkv_heads(_pad_b(v), 128).reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128)
    attr_sp = _pack_attr_16(_pad_b(rel_attr), _pad_b(k_valid), 128).reshape(n_sp, 2, 16, 128)

    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        q_ref,
        k_ref,
        v_ref,
        attr_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        out_ref,
        uq_buf,
        eq_buf,
        k_mat_a,
        q_mat_a,
        s_buf_a,
        p_buf_a,
        v_mat_a,
        o_buf_a,
        k_mat_b,
        q_mat_b,
        s_buf_b,
        p_buf_b,
        v_mat_b,
        o_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = attn_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)
        z16_128 = jnp.zeros((16, 128), dtype=jnp.float32)
        q_pos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)

        uq_buf[40:128, 0:128] = jnp.zeros((88, 128), dtype=jnp.float32)
        uq_buf[40:128, 128:256] = jnp.zeros((88, 128), dtype=jnp.float32)
        for km, qm, vm, pb in (
            (k_mat_a, q_mat_a, v_mat_a, p_buf_a),
            (k_mat_b, q_mat_b, v_mat_b, p_buf_b),
        ):
            km[0:64, 128:256] = z64_128
            km[64:128, 0:128] = z64_128
            km[128:192, 128:256] = z64_128
            km[192:256, 0:128] = z64_128
            qm[0:64, 128:256] = z64_128
            qm[64:128, 128:256] = z64_128
            qm[128:192, 0:128] = z64_128
            qm[192:256, 0:128] = z64_128
            vm[0:16, 128:256] = z16_128
            vm[16:32, 0:128] = z16_128
            vm[32:48, 128:256] = z16_128
            vm[48:64, 0:128] = z16_128
            if s8 < 128:
                zt = jnp.zeros((128 - s8, 128), dtype=jnp.float32)
                pb[s8:128, 0:128] = zt
                pb[s8:128, 128:256] = zt
                pb[128 + s8 : 256, 0:128] = zt
                pb[128 + s8 : 256, 128:256] = zt

        def _sp_body(sp: Any, _: Any) -> None:
            ab0_a = attr_ref[sp, 0, 0:8, :]
            ab1_a = attr_ref[sp, 0, 8:16, :]
            ab0_b = attr_ref[sp, 1, 0:8, :]
            ab1_b = attr_ref[sp, 1, 8:16, :]

            uk_a = _build_u40_chunk(ab0_a[0:1, :], ab0_a[1:2, :])
            uk_b = _build_u40_chunk(ab0_b[0:1, :], ab0_b[1:2, :])
            uq_buf[0:40, 0:128] = uk_a
            uq_buf[0:40, 128:256] = uk_b
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=attn_prec,
                preferred_element_type=jnp.float32,
            )

            qe_a = _build_q_extra8(ab0_a, q_pos1, q_len)
            qe_b = _build_q_extra8(ab0_b, q_pos1, q_len)
            for km, qm in ((k_mat_a, q_mat_a), (k_mat_b, q_mat_b)):
                km[16:56, 0:128] = uk_a
                km[80:120, 128:256] = uk_a
                km[144:184, 0:128] = uk_b
                km[208:248, 128:256] = uk_b
                qm[56:64, 0:128] = qe_a
                qm[120:128, 0:128] = qe_a
                qm[184:192, 128:256] = qe_b
                qm[248:256, 128:256] = qe_b

            ph_a = _phase_jnp(ab0_a[2:3, :], ab0_a[3:4, :])
            ph_b = _phase_jnp(ab0_b[2:3, :], ab0_b[3:4, :])
            age_a = ab0_a[7:8, :] - ab0_a[2:3, :]
            age_b = ab0_b[7:8, :] - ab0_b[2:3, :]
            age_bin_a = (
                (age_a >= 5).astype(jnp.int32)
                + (age_a >= 9).astype(jnp.int32)
                + (age_a >= 17).astype(jnp.int32)
            )
            age_bin_b = (
                (age_b >= 5).astype(jnp.int32)
                + (age_b >= 9).astype(jnp.int32)
                + (age_b >= 17).astype(jnp.int32)
            )

            for gi, ab0_g, ph_g in ((0, ab0_a, ph_a), (1, ab0_b, ph_b)):
                kv_col_buf[gi, :, :] = _broadcast_col_from_row(ab0_g[6:7, :])[0:s8, :]
                if has_events:
                    ak2_c = _broadcast_col_from_row(ab0_g[2:3, :])[32:s8, :]
                    ph_c = _broadcast_col_from_row(ph_g)[32:s8, :]
                    ak5_c = _broadcast_col_from_row(ab0_g[5:6, :])[32:s8, :] if has_ev_q else None
                    for k0, k1 in k_strips:
                        if k1 <= EPS_FIXED:
                            continue
                        ek0 = k0 - 32
                        ek1 = k1 - 32
                        kr = k1 - k0
                        qpos_2d = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                        d4i, evi = _compute_ev_d4x_strip(
                            ak2_c[ek0:ek1, :],
                            ph_c[ek0:ek1, :],
                            None if ak5_c is None else ak5_c[ek0:ek1, :],
                            ab0_g,
                            qpos_2d,
                            k0,
                            q_len,
                            s_len,
                            has_ev_q,
                        )
                        d4x_idx_buf[gi, ek0:ek1, :] = d4i
                        if evi is not None:
                            ev_idx_buf[gi, ek0:ek1, :] = evi

            def _fill_kq(km: Any, qm: Any, h0: int, h1: int) -> None:
                qm[0:16, 0:128] = q_ref[sp, 0, h0, :, :]
                qm[16:56, 0:128] = eq_buf[h0 * 40 : (h0 + 1) * 40, 0:128]
                qm[64:80, 0:128] = q_ref[sp, 0, h1, :, :]
                qm[80:120, 0:128] = eq_buf[h1 * 40 : (h1 + 1) * 40, 0:128]
                qm[128:144, 128:256] = q_ref[sp, 1, h0, :, :]
                qm[144:184, 128:256] = eq_buf[h0 * 40 : (h0 + 1) * 40, 128:256]
                qm[192:208, 128:256] = q_ref[sp, 1, h1, :, :]
                qm[208:248, 128:256] = eq_buf[h1 * 40 : (h1 + 1) * 40, 128:256]

                km[0:16, 0:128] = k_ref[sp, 0, h0, :, :]
                km[56:64, 0:128] = _build_k_extra8(
                    ab1_a, ph_a, age_bin_a, 0, s_len, has_events, rt_ref, h0
                )
                km[64:80, 128:256] = k_ref[sp, 0, h1, :, :]
                km[120:128, 128:256] = _build_k_extra8(
                    ab1_a, ph_a, age_bin_a, 0, s_len, has_events, rt_ref, h1
                )
                km[128:144, 0:128] = k_ref[sp, 1, h0, :, :]
                km[184:192, 0:128] = _build_k_extra8(
                    ab1_b, ph_b, age_bin_b, 0, s_len, has_events, rt_ref, h0
                )
                km[192:208, 128:256] = k_ref[sp, 1, h1, :, :]
                km[248:256, 128:256] = _build_k_extra8(
                    ab1_b, ph_b, age_bin_b, 0, s_len, has_events, rt_ref, h1
                )

            def _run_softmax_and_v(sb: Any, pb: Any, vm: Any, h0: int, h1: int) -> None:
                for h_off, h in ((0, h0), (128, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    sb_a = _build_seat_bias_8(ab0_a, ab1_a, q_pos1, q_len, has_ev_q, rt_ref, h)
                    sb_b = _build_seat_bias_8(ab0_b, ab1_b, q_pos1, q_len, has_ev_q, rt_ref, h)
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        0,
                        kv_col_buf,
                        0,
                        t56_h,
                        sb_a,
                        d4x_idx_buf,
                        ev_idx_buf,
                        0,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_ev_q,
                        use_exact_softmax=use_exact,
                    )
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        128,
                        kv_col_buf,
                        1,
                        t56_h,
                        sb_b,
                        d4x_idx_buf,
                        ev_idx_buf,
                        1,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_ev_q,
                        use_exact_softmax=use_exact,
                    )
                vm[0:16, 0:128] = v_ref[sp, 0, h0, :, :]
                vm[16:32, 128:256] = v_ref[sp, 0, h1, :, :]
                vm[32:48, 0:128] = v_ref[sp, 1, h0, :, :]
                vm[48:64, 128:256] = v_ref[sp, 1, h1, :, :]

            def _store_o(ob: Any, h0: int, h1: int) -> None:
                out_ref[sp, 0, h0, :, :] = ob[0:16, 0:128]
                out_ref[sp, 0, h1, :, :] = ob[16:32, 0:128]
                out_ref[sp, 1, h0, :, :] = ob[32:48, 128:256]
                out_ref[sp, 1, h1, :, :] = ob[48:64, 128:256]

            for ha0, ha1, hb0, hb1 in ((0, 1, 2, 3), (4, 5, 6, 7)):
                _fill_kq(k_mat_a, q_mat_a, ha0, ha1)
                _fill_kq(k_mat_b, q_mat_b, hb0, hb1)
                s_buf_a[...] = lax.dot_general(
                    k_mat_a[...],
                    q_mat_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_mat_b[...],
                    q_mat_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _run_softmax_and_v(s_buf_a, p_buf_a, v_mat_a, ha0, ha1)
                _run_softmax_and_v(s_buf_b, p_buf_b, v_mat_b, hb0, hb1)
                o_buf_a[...] = lax.dot_general(
                    v_mat_a[...],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                o_buf_b[...] = lax.dot_general(
                    v_mat_b[...],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _store_o(o_buf_a, ha0, ha1)
                _store_o(o_buf_b, hb0, hb1)

        lax.fori_loop(0, eff_sp, _sp_body, None)

    scratch_shapes = (
        pltpu.VMEM((128, 256), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 256), jnp.float32),  # eq_buf
        pltpu.VMEM((256, 256), jnp.float32),  # k_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # q_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_a
        pltpu.VMEM((64, 256), jnp.float32),  # v_mat_a
        pltpu.VMEM((64, 256), jnp.float32),  # o_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # k_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # q_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_b
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_b
        pltpu.VMEM((64, 256), jnp.float32),  # v_mat_b
        pltpu.VMEM((64, 256), jnp.float32),  # o_buf_b
        pltpu.VMEM((2, s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_sp = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_2g_q{q_len}_s{s_len}_sp{eff_sp}",
        out_shape=jax.ShapeDtypeStruct((n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, 16, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(
            (eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_sp, k_sp, v_sp, attr_sp, m40_all, t56_tbl, rt_smem)
    out_h = out_sp.reshape(b_pad, EPS_HEADS, EPS_HEAD_DIM, 128)
    return _unpack_out_heads(out_h[:bsz], q_len)


def _eps_rel_self_attn_long_2g_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_attr: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Regime 3a (`Q <= 64, S > 128`, e.g. `q39_s151`): 2-game packed + Dual-Head A/B ping-pong."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    s128 = _align_up(s_len, 128)
    s8 = _align_up(s_len, 8)
    s_chunks = s128 // 128
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    has_ev_q = q_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    b_pad = _align_up(bsz, 2)
    n_sp = b_pad // 2
    if bt is not None:
        if bt <= 0 or bsz % bt != 0:
            raise ValueError(f"eps_rel_self_attn_pallas: B={bsz} not divisible by bt={bt}")
        eff_sp = _choose_bt(n_sp, max(1, bt // 2))
    else:
        eff_sp = _choose_bt(n_sp, 2)
    n_tiles = n_sp // eff_sp

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    q_h = _pack_qkv_heads(_pad_b(q), 64, scale=0.25)
    q_sp = jnp.transpose(
        q_h.reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 64), (0, 2, 3, 1, 4)
    ).reshape(n_sp, EPS_HEADS, EPS_HEAD_DIM, 128)
    k_sp = _pack_qkv_heads(_pad_b(k), s128).reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, s128)
    v_sp = _pack_qkv_heads(_pad_b(v), s128).reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, s128)
    attr_k_sp = _pack_attr_16(_pad_b(rel_attr), _pad_b(k_valid), s128).reshape(n_sp, 2, 16, s128)
    attr_q_64 = jnp.pad(attr_k_sp[:, :, :, :q_len], ((0, 0), (0, 0), (0, 0), (0, 64 - q_len)))
    attr_q_sp = jnp.transpose(attr_q_64, (0, 2, 1, 3)).reshape(n_sp, 16, 128)

    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        q_ref,
        k_ref,
        v_ref,
        ak_ref,
        aq_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        out_ref,
        uq_buf,
        eq_buf,
        k_mat_a,
        q_mat_a,
        s_buf_a,
        p_buf_a,
        v_mat_a,
        o_buf_a,
        k_mat_b,
        q_mat_b,
        s_buf_b,
        p_buf_b,
        v_mat_b,
        o_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = attn_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        local_q1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))

        uq_buf[40:128, :] = jnp.zeros((88, 128), dtype=jnp.float32)
        if s8 < s128:
            zt = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            p_buf_a[s8:s128, :] = zt
            p_buf_b[s8:s128, :] = zt

        def _sp_body(sp: Any, _: Any) -> None:
            aq0 = aq_ref[sp, 0:8, :]
            aq1 = aq_ref[sp, 8:16, :]
            uq_buf[0:40, :] = _build_u40_chunk(aq0[0:1, :], aq0[1:2, :])
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=attn_prec,
                preferred_element_type=jnp.float32,
            )

            qe = _build_q_extra8(aq0, local_q1, q_len)
            qe_g0 = jnp.where(iota_c8 < jnp.int32(64), qe, jnp.float32(0.0))
            qe_g1 = jnp.where(iota_c8 >= jnp.int32(64), qe, jnp.float32(0.0))
            for qm in (q_mat_a, q_mat_b):
                qm[56:64, :] = qe_g0
                qm[120:128, :] = qe_g1

            ph_chunks: list[list[jax.Array]] = [[], []]
            age_chunks: list[list[jax.Array]] = [[], []]
            ak1_chunks: list[list[jax.Array]] = [[], []]
            for gi, r_k in ((0, 0), (1, 64)):
                for sc in range(s_chunks):
                    c0 = sc * 128
                    c1 = c0 + 128
                    ab0 = ak_ref[sp, gi, 0:8, c0:c1]
                    ab1 = ak_ref[sp, gi, 8:16, c0:c1]
                    ak1_chunks[gi].append(ab1)
                    uk = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                    k_mat_a[r_k + 16 : r_k + 56, c0:c1] = uk
                    k_mat_b[r_k + 16 : r_k + 56, c0:c1] = uk
                    ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
                    age_g = ab0[7:8, :] - ab0[2:3, :]
                    age_bin_g = (
                        (age_g >= 5).astype(jnp.int32)
                        + (age_g >= 9).astype(jnp.int32)
                        + (age_g >= 17).astype(jnp.int32)
                    )
                    ph_chunks[gi].append(ph_g)
                    age_chunks[gi].append(age_bin_g)

            for k0, k1 in k_strips:
                sc = k0 // 128
                c0 = sc * 128
                c1 = c0 + 128
                r_lo = k0 - c0
                r_hi = k1 - c0
                kr = k1 - k0
                ab0_0 = ak_ref[sp, 0, 0:8, c0:c1]
                ab0_1 = ak_ref[sp, 1, 0:8, c0:c1]
                iota_k = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                kv_col_buf[k0:k1, :] = jnp.where(
                    iota_k < jnp.int32(64),
                    _broadcast_col_from_row(ab0_0[6:7, :])[r_lo:r_hi, :],
                    _broadcast_col_from_row(ab0_1[6:7, :])[r_lo:r_hi, :],
                )
                if has_events and k1 > EPS_FIXED:
                    ek0 = k0 - 32
                    ek1 = k1 - 32
                    ak2_pair = jnp.where(
                        iota_k < jnp.int32(64),
                        _broadcast_col_from_row(ab0_0[2:3, :])[r_lo:r_hi, :],
                        _broadcast_col_from_row(ab0_1[2:3, :])[r_lo:r_hi, :],
                    )
                    ph_pair = jnp.where(
                        iota_k < jnp.int32(64),
                        _broadcast_col_from_row(ph_chunks[0][sc])[r_lo:r_hi, :],
                        _broadcast_col_from_row(ph_chunks[1][sc])[r_lo:r_hi, :],
                    )
                    ak5_pair = None
                    if has_ev_q:
                        ak5_pair = jnp.where(
                            iota_k < jnp.int32(64),
                            _broadcast_col_from_row(ab0_0[5:6, :])[r_lo:r_hi, :],
                            _broadcast_col_from_row(ab0_1[5:6, :])[r_lo:r_hi, :],
                        )
                    qloc_2d = jnp.where(iota_k < jnp.int32(64), iota_k, iota_k - jnp.int32(64))
                    d4i, evi = _compute_ev_d4x_strip(
                        ak2_pair,
                        ph_pair,
                        ak5_pair,
                        aq0,
                        qloc_2d,
                        k0,
                        q_len,
                        s_len,
                        has_ev_q,
                    )
                    d4x_idx_buf[ek0:ek1, :] = d4i
                    if evi is not None:
                        ev_idx_buf[ek0:ek1, :] = evi

            def _fill_kq(km: Any, qm: Any, h: int) -> None:
                qh = q_ref[sp, h, :, :]
                eqh = eq_buf[h * 40 : (h + 1) * 40, :]
                qm[0:16, :] = jnp.where(iota_c16 < jnp.int32(64), qh, jnp.float32(0.0))
                qm[16:56, :] = jnp.where(iota_c40 < jnp.int32(64), eqh, jnp.float32(0.0))
                qm[64:80, :] = jnp.where(iota_c16 >= jnp.int32(64), qh, jnp.float32(0.0))
                qm[80:120, :] = jnp.where(iota_c40 >= jnp.int32(64), eqh, jnp.float32(0.0))
                for gi, r_k in ((0, 0), (1, 64)):
                    km[r_k : r_k + 16, :] = k_ref[sp, gi, h, :, :]
                    for sc in range(s_chunks):
                        c0 = sc * 128
                        c1 = c0 + 128
                        km[r_k + 56 : r_k + 64, c0:c1] = _build_k_extra8(
                            ak1_chunks[gi][sc],
                            ph_chunks[gi][sc],
                            age_chunks[gi][sc],
                            c0,
                            s_len,
                            has_events,
                            rt_ref,
                            h,
                        )

            for h0, h1 in ((0, 1), (2, 3), (4, 5), (6, 7)):
                _fill_kq(k_mat_a, q_mat_a, h0)
                _fill_kq(k_mat_b, q_mat_b, h1)
                s_buf_a[...] = lax.dot_general(
                    k_mat_a[...],
                    q_mat_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_mat_b[...],
                    q_mat_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                for sb, pb, vm, h in (
                    (s_buf_a, p_buf_a, v_mat_a, h0),
                    (s_buf_b, p_buf_b, v_mat_b, h1),
                ):
                    t56_h = t56_all[h : h + 1, :]
                    seat8 = _build_seat_bias_8(aq0, aq1, local_q1, q_len, has_ev_q, rt_ref, h)
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        0,
                        0,
                        kv_col_buf,
                        None,
                        t56_h,
                        seat8,
                        d4x_idx_buf,
                        ev_idx_buf,
                        None,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_ev_q,
                        use_exact_softmax=use_exact,
                    )
                    vm[0:16, :] = v_ref[sp, 0, h, :, :]
                    vm[16:32, :] = v_ref[sp, 1, h, :, :]
                o_buf_a[...] = lax.dot_general(
                    v_mat_a[...],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                o_buf_b[...] = lax.dot_general(
                    v_mat_b[...],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                out_ref[sp, h0, :, :] = jnp.where(
                    iota_c16 < jnp.int32(64), o_buf_a[0:16, :], o_buf_a[16:32, :]
                )
                out_ref[sp, h1, :, :] = jnp.where(
                    iota_c16 < jnp.int32(64), o_buf_b[0:16, :], o_buf_b[16:32, :]
                )

        lax.fori_loop(0, eff_sp, _sp_body, None)

    scratch_shapes = (
        pltpu.VMEM((128, 128), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 128), jnp.float32),  # eq_buf
        pltpu.VMEM((128, s128), jnp.float32),  # k_mat_a
        pltpu.VMEM((128, 128), jnp.float32),  # q_mat_a
        pltpu.VMEM((s128, 128), jnp.float32),  # s_buf_a
        pltpu.VMEM((s128, 128), jnp.float32),  # p_buf_a
        pltpu.VMEM((32, s128), jnp.float32),  # v_mat_a
        pltpu.VMEM((32, 128), jnp.float32),  # o_buf_a
        pltpu.VMEM((128, s128), jnp.float32),  # k_mat_b
        pltpu.VMEM((128, 128), jnp.float32),  # q_mat_b
        pltpu.VMEM((s128, 128), jnp.float32),  # s_buf_b
        pltpu.VMEM((s128, 128), jnp.float32),  # p_buf_b
        pltpu.VMEM((32, s128), jnp.float32),  # v_mat_b
        pltpu.VMEM((32, 128), jnp.float32),  # o_buf_b
        pltpu.VMEM((s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_sp = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_l2g_q{q_len}_s{s_len}_sp{eff_sp}",
        out_shape=jax.ShapeDtypeStruct((n_sp, EPS_HEADS, EPS_HEAD_DIM, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_sp, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, 16, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 16, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_sp, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_sp, k_sp, v_sp, attr_k_sp, attr_q_sp, m40_all, t56_tbl, rt_smem)
    out_2 = jnp.transpose(
        out_sp.reshape(n_sp, EPS_HEADS, EPS_HEAD_DIM, 2, 64), (0, 3, 1, 2, 4)
    ).reshape(b_pad, EPS_HEADS, EPS_HEAD_DIM, 64)
    return _unpack_out_heads(out_2[:bsz], q_len)


def _eps_rel_self_attn_long_1g_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_attr: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Regime 3b (`Q > 64, S > 128`, e.g. `q151_s151`): 64-row K/Q_aug + Dual-Head A/B ping-pong."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    q128 = _align_up(q_len, 128)
    s128 = _align_up(s_len, 128)
    s8 = _align_up(s_len, 8)
    q_chunks = q128 // 128
    s_chunks = s128 // 128
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    has_ev_q = q_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    eff_bt = _choose_bt(bsz, 4) if bt is None else int(bt)
    if eff_bt <= 0 or bsz % eff_bt != 0:
        raise ValueError(f"eps_rel_self_attn_pallas: B={bsz} not divisible by bt={eff_bt}")
    n_tiles = bsz // eff_bt

    q_h_all = _pack_qkv_heads(q, q128, scale=0.25)
    k_h_all = _pack_qkv_heads(k, s128)
    v_h_all = _pack_qkv_heads(v, s128)
    attr_all = _pack_attr_16(rel_attr, k_valid, s128)
    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        q_ref,
        k_ref,
        v_ref,
        attr_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        out_ref,
        uq_buf,
        eq_buf,
        q_aug_a,
        k_aug_a,
        s_buf_a,
        p_buf_a,
        q_aug_b,
        k_aug_b,
        s_buf_b,
        p_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = attn_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z88_128 = jnp.zeros((88, 128), dtype=jnp.float32)

        for qc in range(q_chunks):
            uq_buf[40:128, qc * 128 : (qc + 1) * 128] = z88_128
        if s8 < s128:
            z_tail = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            for qc in range(q_chunks):
                p_buf_a[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail
                p_buf_b[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail

        def _game_body(g: Any, _: Any) -> None:
            ph_chunks: list[jax.Array] = []
            age_chunks: list[jax.Array] = []
            ak1_chunks: list[jax.Array] = []
            for sc in range(s_chunks):
                c0 = sc * 128
                c1 = c0 + 128
                ab0 = attr_ref[g, 0:8, c0:c1]
                ab1 = attr_ref[g, 8:16, c0:c1]
                ak1_chunks.append(ab1)
                u40_s = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                k_aug_a[16:56, c0:c1] = u40_s
                k_aug_b[16:56, c0:c1] = u40_s
                if sc < q_chunks:
                    uq_buf[0:40, c0:c1] = u40_s
                    qpos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(c0)
                    qe = _build_q_extra8(ab0, qpos1, q_len)
                    q_aug_a[56:64, c0:c1] = qe
                    q_aug_b[56:64, c0:c1] = qe

                ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
                age_g = ab0[7:8, :] - ab0[2:3, :]
                age_bin_g = (
                    (age_g >= 5).astype(jnp.int32)
                    + (age_g >= 9).astype(jnp.int32)
                    + (age_g >= 17).astype(jnp.int32)
                )
                ph_chunks.append(ph_g)
                age_chunks.append(age_bin_g)
                if c0 < s8:
                    rows = min(128, s8 - c0)
                    kv_col_buf[c0 : c0 + rows, :] = _broadcast_col_from_row(ab0[6:7, :])[0:rows, :]

            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=attn_prec,
                preferred_element_type=jnp.float32,
            )

            if has_events:
                for k0, k1 in k_strips:
                    if k1 <= EPS_FIXED:
                        continue
                    sc = k0 // 128
                    sc0 = sc * 128
                    sc1 = sc0 + 128
                    r_lo = k0 - sc0
                    r_hi = k1 - sc0
                    kr = k1 - k0
                    ek0 = k0 - 32
                    ek1 = k1 - 32
                    ab0_k = attr_ref[g, 0:8, sc0:sc1]
                    ak2_c = _broadcast_col_from_row(ab0_k[2:3, :])[r_lo:r_hi, :]
                    ph_c = _broadcast_col_from_row(ph_chunks[sc])[r_lo:r_hi, :]
                    ak5_c = (
                        _broadcast_col_from_row(ab0_k[5:6, :])[r_lo:r_hi, :] if has_ev_q else None
                    )
                    for qc in range(q_chunks):
                        qc0 = qc * 128
                        qc1 = qc0 + 128
                        ab0_q = attr_ref[g, 0:8, qc0:qc1]
                        qpos_2d = lax.broadcasted_iota(jnp.int32, (kr, 128), 1) + jnp.int32(qc0)
                        d4i, evi = _compute_ev_d4x_strip(
                            ak2_c,
                            ph_c,
                            ak5_c,
                            ab0_q,
                            qpos_2d,
                            k0,
                            q_len,
                            s_len,
                            has_ev_q,
                        )
                        d4x_idx_buf[ek0:ek1, qc0:qc1] = d4i
                        if evi is not None:
                            ev_idx_buf[ek0:ek1, qc0:qc1] = evi

            def _fill_kq(km: Any, qm: Any, h: int) -> None:
                qm[0:16, :] = q_ref[g, h, :, :]
                qm[16:56, :] = eq_buf[h * 40 : (h + 1) * 40, :]
                km[0:16, :] = k_ref[g, h, :, :]
                for sc in range(s_chunks):
                    c0 = sc * 128
                    c1 = c0 + 128
                    km[56:64, c0:c1] = _build_k_extra8(
                        ak1_chunks[sc],
                        ph_chunks[sc],
                        age_chunks[sc],
                        c0,
                        s_len,
                        has_events,
                        rt_ref,
                        h,
                    )

            for h0, h1 in ((0, 1), (2, 3), (4, 5), (6, 7)):
                _fill_kq(k_aug_a, q_aug_a, h0)
                _fill_kq(k_aug_b, q_aug_b, h1)
                s_buf_a[...] = lax.dot_general(
                    k_aug_a[...],
                    q_aug_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_aug_b[...],
                    q_aug_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                for sb, pb, h in ((s_buf_a, p_buf_a, h0), (s_buf_b, p_buf_b, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    for qc in range(q_chunks):
                        qc0 = qc * 128
                        qc1 = qc0 + 128
                        ab0_q = attr_ref[g, 0:8, qc0:qc1]
                        ab1_q = attr_ref[g, 8:16, qc0:qc1]
                        qpos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(qc0)
                        seat8 = _build_seat_bias_8(ab0_q, ab1_q, qpos1, q_len, has_ev_q, rt_ref, h)
                        _softmax_epilogue_strip(
                            sb,
                            pb,
                            0,
                            qc0,
                            kv_col_buf,
                            None,
                            t56_h,
                            seat8,
                            d4x_idx_buf,
                            ev_idx_buf,
                            None,
                            qc0,
                            k_strips,
                            has_events=has_events,
                            has_ev_q=has_ev_q,
                            use_exact_softmax=use_exact,
                        )
                out_ref[g, h0, :, :] = lax.dot_general(
                    v_ref[g, h0, :, :],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                out_ref[g, h1, :, :] = lax.dot_general(
                    v_ref[g, h1, :, :],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )

        lax.fori_loop(0, eff_bt, _game_body, None)

    scratch_shapes = (
        pltpu.VMEM((128, q128), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, q128), jnp.float32),  # eq_buf
        pltpu.VMEM((64, q128), jnp.float32),  # q_aug_a
        pltpu.VMEM((64, s128), jnp.float32),  # k_aug_a
        pltpu.VMEM((s128, q128), jnp.float32),  # s_buf_a
        pltpu.VMEM((s128, q128), jnp.float32),  # p_buf_a
        pltpu.VMEM((64, q128), jnp.float32),  # q_aug_b
        pltpu.VMEM((64, s128), jnp.float32),  # k_aug_b
        pltpu.VMEM((s128, q128), jnp.float32),  # s_buf_b
        pltpu.VMEM((s128, q128), jnp.float32),  # p_buf_b
        pltpu.VMEM((s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((ev_rows, q128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((ev_rows, q128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_h = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_l1g_q{q_len}_s{s_len}_bt{eff_bt}",
        out_shape=jax.ShapeDtypeStruct((bsz, EPS_HEADS, EPS_HEAD_DIM, q128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, q128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, 16, s128), lambda i: (i, 0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, q128), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_h_all, k_h_all, v_h_all, attr_all, m40_all, t56_tbl, rt_smem)
    return _unpack_out_heads(out_h, q_len)


def _eps_rel_self_attn_attr_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_attr: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Dispatch `RelBias(rel_attr) + RelSelfAttn` to the optimal 256x256 Dual-MXU regime."""
    q_len = int(q.shape[1])
    s_len = int(k.shape[1])
    if s_len <= 128:
        if q_len <= 64:
            return _eps_rel_self_attn_4g_pallas(
                q,
                k,
                v,
                rel_attr,
                k_valid,
                rel_table,
                attn_prec=attn_prec,
                bt=bt,
                interpret=interpret,
            )
        return _eps_rel_self_attn_2g_pallas(
            q, k, v, rel_attr, k_valid, rel_table, attn_prec=attn_prec, bt=bt, interpret=interpret
        )
    if q_len <= 64:
        return _eps_rel_self_attn_long_2g_pallas(
            q, k, v, rel_attr, k_valid, rel_table, attn_prec=attn_prec, bt=bt, interpret=interpret
        )
    return _eps_rel_self_attn_long_1g_pallas(
        q, k, v, rel_attr, k_valid, rel_table, attn_prec=attn_prec, bt=bt, interpret=interpret
    )


def _eps_rel_self_attn_codes_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_codes: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """VMEM-resident fused `RelBias(rel_codes) + RelSelfAttn` legacy fallback (0 HBM rb/rel_oh)."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    q128 = _align_up(q_len, 128)
    s128 = _align_up(s_len, 128)
    s8 = _align_up(s_len, 8)
    q_chunks = q128 // 128
    eff_bt = _choose_bt(bsz, 8) if bt is None else int(bt)
    if eff_bt <= 0 or bsz % eff_bt != 0:
        raise ValueError(f"eps_rel_self_attn_codes_pallas: B={bsz} not divisible by bt={eff_bt}")
    n_tiles = bsz // eff_bt
    k_strips = _make_k_strips(s8)

    q_h_all = _pack_qkv_heads(q, q128, scale=0.25)
    k_h_all = _pack_qkv_heads(k, s128)
    v_h_all = _pack_qkv_heads(v, s128)

    w0 = rel_codes[..., 0].astype(jnp.uint16).astype(jnp.uint32)
    w1 = rel_codes[..., 1].astype(jnp.uint16).astype(jnp.uint32)
    rc_t = jnp.swapaxes(jnp.bitwise_or(w0, w1 << jnp.uint32(16)), 1, 2)
    rc_pad = jnp.pad(
        rc_t,
        ((0, 0), (0, s8 - s_len), (0, q128 - q_len)),
        constant_values=jnp.uint32(0),
    )

    kv_pad = jnp.pad(
        k_valid.astype(jnp.int32),
        ((0, 0), (0, s8 - s_len)),
        constant_values=jnp.int32(0),
    )
    kv_col_all = jnp.broadcast_to(kv_pad[:, :, None], (bsz, s8, 128))

    rt_pad = jnp.pad(
        rel_table.astype(jnp.float32).T,
        ((0, 0), (0, 128 - EPS_REL_VOCAB)),
        constant_values=jnp.float32(0.0),
    )

    def _kernel(
        q_ref,
        k_ref,
        v_ref,
        rc_ref,
        kv_ref,
        rt_ref,
        out_ref,
        s_buf,
        p_buf,
    ) -> None:
        neg_inf = jnp.float32(-1.0e30)
        log2e = jnp.float32(_LOG2E)
        use_exact_softmax = attn_prec == lax.Precision.HIGHEST
        rt_all = rt_ref[...]
        if s8 < s128:
            z_tail = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            for qc in range(q_chunks):
                p_buf[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail

        def _game_body(g: Any, _: Any) -> None:
            for h in range(EPS_HEADS):
                rt_h = rt_all[h : h + 1, :]
                s_buf[...] = lax.dot_general(
                    k_ref[g, h, :, :],
                    q_ref[g, h, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                for qc in range(q_chunks):
                    c0 = qc * 128
                    c1 = c0 + 128
                    mx = jnp.full((1, 128), -1.0e30, dtype=jnp.float32)
                    for k0, k1 in k_strips:
                        kr = k1 - k0
                        tbl = jnp.broadcast_to(rt_h, (kr, 128))
                        pk = rc_ref[g, k0:k1, c0:c1]
                        mask15 = jnp.uint32(0xF)
                        rb = _vperm_axis1(tbl, jnp.bitwise_and(pk, mask15).astype(jnp.int32))
                        for slot in range(1, 7):
                            nib = jnp.bitwise_and(pk >> jnp.uint32(4 * slot), mask15).astype(
                                jnp.int32
                            )
                            rb = rb + _vperm_axis1(tbl, nib + jnp.int32(16 * slot))
                        st = s_buf[k0:k1, c0:c1] + rb
                        st = jnp.where(kv_ref[g, k0:k1, :] > 0, st, neg_inf)
                        s_buf[k0:k1, c0:c1] = st
                        mx = jnp.maximum(mx, jnp.max(st, axis=0, keepdims=True))

                    sm = jnp.zeros((1, 128), dtype=jnp.float32)
                    for k0, k1 in k_strips:
                        st = s_buf[k0:k1, c0:c1]
                        e = jnp.exp(st - mx) if use_exact_softmax else jnp.exp2((st - mx) * log2e)
                        p_buf[k0:k1, c0:c1] = e
                        sm = sm + jnp.sum(e, axis=0, keepdims=True)

                    if use_exact_softmax:
                        for k0, k1 in k_strips:
                            p_buf[k0:k1, c0:c1] = p_buf[k0:k1, c0:c1] / sm
                    else:
                        inv_sm = lax.reciprocal(sm)
                        for k0, k1 in k_strips:
                            p_buf[k0:k1, c0:c1] = p_buf[k0:k1, c0:c1] * inv_sm

                out_ref[g, h, :, :] = lax.dot_general(
                    v_ref[g, h, :, :],
                    p_buf[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )

        lax.fori_loop(0, eff_bt, _game_body, None)

    scratch_shapes = (
        pltpu.VMEM((s128, q128), jnp.float32),
        pltpu.VMEM((s128, q128), jnp.float32),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_h = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_codes_q{q_len}_s{s_len}_bt{eff_bt}",
        out_shape=jax.ShapeDtypeStruct((bsz, EPS_HEADS, EPS_HEAD_DIM, q128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, q128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, s8, q128), lambda i: (i, 0, 0)),
            pl.BlockSpec((eff_bt, s8, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, q128), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_h_all, k_h_all, v_h_all, rc_pad, kv_col_all, rt_pad)
    return _unpack_out_heads(out_h, q_len)


def eps_rel_self_attn_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    rel_attr: jax.Array | None = None,
    rel_codes: jax.Array | None = None,
    attn_prec: lax.Precision = lax.Precision.HIGH,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Fused VMEM Pallas `RelBias + RelSelfAttn` over `[B, Q, 128]` / `[B, S, 128]`.

    Pass `rel_attr [B, S, 9]` (preferred compact path) or `rel_codes [B, Q, S, 2]` (legacy).
    """
    if rel_attr is not None:
        return _eps_rel_self_attn_attr_pallas(
            q,
            k,
            v,
            rel_attr,
            k_valid,
            rel_table,
            attn_prec=attn_prec,
            bt=bt,
            interpret=interpret,
        )
    if rel_codes is not None:
        return _eps_rel_self_attn_codes_pallas(
            q,
            k,
            v,
            rel_codes,
            k_valid,
            rel_table,
            attn_prec=attn_prec,
            bt=bt,
            interpret=interpret,
        )
    raise ValueError("eps_rel_self_attn_pallas requires either `rel_attr` or `rel_codes`")


def _cand_pack_params(t_max: int) -> tuple[int, int, int, int, int, int]:
    """Return `(t_slot, g_pack, h_grp, n_hgrp, m_grp, k_grp)` for `t_max <= 128`."""
    if t_max <= 32:
        # 8 games x 32 cands = 256 cols; 2 heads x 8 games x 16 dims = 256 K.
        return 32, 8, 2, 4, 80, 256
    if t_max <= 64:
        # 4 games x 64 cands = 256 cols; 4 heads x 4 games x 16 dims = 256 K.
        return 64, 4, 4, 2, 160, 256
    # 2 games x 128 cands = 256 cols; 4 heads x 2 games x 16 dims = 128 K.
    return 128, 2, 4, 2, 160, 128


def _eps_cand_cross_attn_le128_pallas(
    q_flat: jax.Array,
    k_fixed: jax.Array,
    v_fixed: jax.Array,
    safe_tc: jax.Array,
    cand_code_k: jax.Array,
    cand_code_v: jax.Array,
    *,
    code_splits: int = 2,
    attn_prec: lax.Precision = lax.Precision.HIGH,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """256-cand super-tile Dual-MXU + `(8, 128)` `vperm` `CandCrossAttn` for `t_max <= 128`."""
    _ = code_splits
    bsz, t_max, _ = q_flat.shape
    t_slot, g_pack, h_grp, n_hgrp, m_grp, k_grp = _cand_pack_params(t_max)

    b_pad = _align_up(bsz, g_pack)
    n_super = b_pad // g_pack
    if bt is not None:
        if bt <= 0 or bsz % bt != 0:
            raise ValueError(f"eps_cand_cross_attn_pallas: B={bsz} not divisible by bt={bt}")
        eff_st = _choose_bt(n_super, max(1, bt // g_pack))
    else:
        eff_st = _choose_bt(n_super, 4)
    n_tiles = n_super // eff_st

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    # Pack Q [B_pad, T, 128] -> [n_super, 8, 16, 256] (g_pack games x t_slot cols).
    q_h = _pack_qkv_heads(_pad_b(q_flat), t_slot, scale=0.25)  # [b_pad, 8, 16, t_slot]
    q_st = jnp.transpose(
        q_h.reshape(n_super, g_pack, EPS_HEADS, EPS_HEAD_DIM, t_slot), (0, 2, 3, 1, 4)
    ).reshape(n_super, EPS_HEADS, EPS_HEAD_DIM, 256)

    # Pack KF/VF [B_pad, 39, 8, 16] -> compact [n_super, n_hgrp, 40, k_grp] (0 wasted HBM!).
    def _pack_kv_fixed(x: jax.Array) -> jax.Array:
        xp = jnp.pad(_pad_b(x).astype(jnp.float32), ((0, 0), (0, 1), (0, 0), (0, 0)))
        # [n_super, g_pack, 40, n_hgrp, h_grp, 16] -> [n_super, n_hgrp, 40, h_grp, g_pack, 16]
        xr = xp.reshape(n_super, g_pack, 40, n_hgrp, h_grp, EPS_HEAD_DIM)
        return jnp.transpose(xr, (0, 3, 2, 4, 1, 5)).reshape(n_super, n_hgrp, 40, k_grp)

    kf_st = _pack_kv_fixed(k_fixed)
    vf_st = _pack_kv_fixed(v_fixed)

    # Pack TC [B_pad, T, 39] -> [n_super, 40, 256] int32 (key on axis 1, cand on axis 2).
    tc_p = jnp.pad(
        _pad_b(safe_tc).astype(jnp.int32),
        ((0, 0), (0, t_slot - t_max), (0, 1)),
        constant_values=jnp.int32(0),
    )  # [b_pad, t_slot, 40]
    tc_st = jnp.transpose(tc_p.reshape(n_super, 256, 40), (0, 2, 1))

    # Pinned VMEM weights:
    #   ck_pair [4, 32, 256] block-diagonal [ck_h0 (16x128), 0; 0, ck_h1 (16x128)]
    #   cv_d    [16, 8, 128] ([d, h, code]) for 1-instruction (8, 128) _vperm_axis1!
    ck_3d = cand_code_k.astype(jnp.float32).reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    cv_3d = cand_code_v.astype(jnp.float32).reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    ck_pad = jnp.pad(jnp.transpose(ck_3d, (1, 2, 0)), ((0, 0), (0, 0), (0, 128 - EPS_CAND_CODES)))
    ck_pair = jnp.zeros((4, 32, 256), dtype=jnp.float32)
    for p in range(4):
        ck_pair = ck_pair.at[p, 0:16, 0:128].set(ck_pad[2 * p])
        ck_pair = ck_pair.at[p, 16:32, 128:256].set(ck_pad[2 * p + 1])
    cv_d = jnp.pad(
        jnp.transpose(cv_3d, (2, 1, 0)), ((0, 0), (0, 0), (0, 128 - EPS_CAND_CODES))
    )  # [16, 8, 128]

    def _kernel(
        q_ref,
        kf_ref,
        vf_ref,
        tc_ref,
        ck_ref,
        cv_ref,
        out_ref,
        tc_pad_buf,
        tc_t0_buf,
        tc_t1_buf,
        q_ck_a,
        q_ck_b,
        tmp128_buf,
        qk_code_buf,
        kf_bd_a,
        q_bd_a,
        qk_fix_a,
        o_grp_a,
        kf_bd_b,
        q_bd_b,
        qk_fix_b,
        o_grp_b,
        w_h_buf,
        vfix_buf,
        w_s_buf,
        vcode_d_buf,
    ) -> None:
        log2e = jnp.float32(_LOG2E)
        neg_inf = jnp.float32(-1.0e30)
        use_exact = attn_prec == lax.Precision.HIGHEST
        row_valid39 = lax.broadcasted_iota(jnp.int32, (40, 128), 0) < jnp.int32(EPS_FIXED)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        z_40_128 = jnp.zeros((40, 128), dtype=jnp.float32)

        # Pre-zero static padding bands ONCE per program.
        tc_pad_buf[40:128, :] = jnp.zeros((88, 128), dtype=jnp.int32)
        for kbd, qbd in ((kf_bd_a, q_bd_a), (kf_bd_b, q_bd_b)):
            if g_pack == 8:
                kbd[0:40, 128:256] = z_40_128
                kbd[40:80, 0:128] = z_40_128
            elif g_pack == 4:
                kbd[0:40, 128:256] = z_40_128
                kbd[40:80, 128:256] = z_40_128
                kbd[80:120, 0:128] = z_40_128
                kbd[120:160, 0:128] = z_40_128
            for r0 in range(0, k_grp, 32):
                qbd[r0 : r0 + 32, 0:128] = jnp.zeros((32, 128), dtype=jnp.float32)
                qbd[r0 : r0 + 32, 128:256] = jnp.zeros((32, 128), dtype=jnp.float32)

        def _fill_kv_bd(dst: Any, src_ref: Any, s: Any, hg: int) -> None:
            if g_pack == 8:
                dst[0:40, 0:128] = src_ref[s, hg, :, 0:128]
                dst[40:80, 128:256] = src_ref[s, hg, :, 128:256]
            elif g_pack == 4:
                sl = src_ref[s, hg, :, 0:128]
                sr = src_ref[s, hg, :, 128:256]
                dst[0:40, 0:128] = jnp.where(iota_c40 < jnp.int32(64), sl, jnp.float32(0.0))
                dst[40:80, 0:128] = jnp.where(iota_c40 >= jnp.int32(64), sl, jnp.float32(0.0))
                dst[80:120, 128:256] = jnp.where(iota_c40 < jnp.int32(64), sr, jnp.float32(0.0))
                dst[120:160, 128:256] = jnp.where(iota_c40 >= jnp.int32(64), sr, jnp.float32(0.0))
            else:
                s0 = src_ref[s, hg, :, :]
                dst[0:40, :] = jnp.where(iota_c40 < jnp.int32(32), s0, jnp.float32(0.0))
                dst[40:80, :] = jnp.where(
                    (iota_c40 >= jnp.int32(32)) & (iota_c40 < jnp.int32(64)),
                    s0,
                    jnp.float32(0.0),
                )
                dst[80:120, :] = jnp.where(
                    (iota_c40 >= jnp.int32(64)) & (iota_c40 < jnp.int32(96)),
                    s0,
                    jnp.float32(0.0),
                )
                dst[120:160, :] = jnp.where(iota_c40 >= jnp.int32(96), s0, jnp.float32(0.0))

        def _fill_q_bd(dst: Any, s: Any, hg: int) -> None:
            for hi in range(h_grp):
                h = hg * h_grp + hi
                ql = q_ref[s, h, :, 0:128]
                qr = q_ref[s, h, :, 128:256]
                if g_pack == 8:
                    rb = hi * 128
                    for gi in range(4):
                        lo = gi * 32
                        hi_c = lo + 32
                        m = (iota_c16 >= jnp.int32(lo)) & (iota_c16 < jnp.int32(hi_c))
                        dst[rb + gi * 16 : rb + (gi + 1) * 16, 0:128] = jnp.where(
                            m, ql, jnp.float32(0.0)
                        )
                        dst[rb + (4 + gi) * 16 : rb + (5 + gi) * 16, 128:256] = jnp.where(
                            m, qr, jnp.float32(0.0)
                        )
                elif g_pack == 4:
                    rb = hi * 64
                    dst[rb : rb + 16, 0:128] = jnp.where(
                        iota_c16 < jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    dst[rb + 16 : rb + 32, 0:128] = jnp.where(
                        iota_c16 >= jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    dst[rb + 32 : rb + 48, 128:256] = jnp.where(
                        iota_c16 < jnp.int32(64), qr, jnp.float32(0.0)
                    )
                    dst[rb + 48 : rb + 64, 128:256] = jnp.where(
                        iota_c16 >= jnp.int32(64), qr, jnp.float32(0.0)
                    )
                else:
                    rb = hi * 32
                    dst[rb : rb + 16, 0:128] = ql
                    dst[rb + 16 : rb + 32, 128:256] = qr

        def _extract_vfix(ob: Any, hg: int) -> None:
            for hi in range(h_grp):
                h = hg * h_grp + hi
                if g_pack == 8:
                    rb = hi * 128
                    l01 = jnp.where(
                        iota_c16 < jnp.int32(32),
                        ob[rb : rb + 16, 0:128],
                        ob[rb + 16 : rb + 32, 0:128],
                    )
                    l23 = jnp.where(
                        iota_c16 < jnp.int32(96),
                        ob[rb + 32 : rb + 48, 0:128],
                        ob[rb + 48 : rb + 64, 0:128],
                    )
                    vfix_buf[h, :, 0:128] = jnp.where(iota_c16 < jnp.int32(64), l01, l23)
                    r01 = jnp.where(
                        iota_c16 < jnp.int32(32),
                        ob[rb + 64 : rb + 80, 128:256],
                        ob[rb + 80 : rb + 96, 128:256],
                    )
                    r23 = jnp.where(
                        iota_c16 < jnp.int32(96),
                        ob[rb + 96 : rb + 112, 128:256],
                        ob[rb + 112 : rb + 128, 128:256],
                    )
                    vfix_buf[h, :, 128:256] = jnp.where(iota_c16 < jnp.int32(64), r01, r23)
                elif g_pack == 4:
                    rb = hi * 64
                    vfix_buf[h, :, 0:128] = jnp.where(
                        iota_c16 < jnp.int32(64),
                        ob[rb : rb + 16, 0:128],
                        ob[rb + 16 : rb + 32, 0:128],
                    )
                    vfix_buf[h, :, 128:256] = jnp.where(
                        iota_c16 < jnp.int32(64),
                        ob[rb + 32 : rb + 48, 128:256],
                        ob[rb + 48 : rb + 64, 128:256],
                    )
                else:
                    rb = hi * 32
                    vfix_buf[h, :, 0:128] = ob[rb : rb + 16, 0:128]
                    vfix_buf[h, :, 128:256] = ob[rb + 16 : rb + 32, 128:256]

        def _gather_qk_code_pair(qck_buf: Any, h0: int, h1: int) -> None:
            for h_loc, c_code in ((h0, 0), (h1, 128)):
                for half, tc_t in ((0, tc_t0_buf), (1, tc_t1_buf)):
                    r_cand = half * 128
                    for strip in (0, 32, 64, 96):
                        qck_s = qck_buf[r_cand + strip : r_cand + strip + 32, c_code : c_code + 128]
                        tc_s = tc_t[strip : strip + 32, :]
                        tmp128_buf[strip : strip + 32, :] = _vperm_axis1(qck_s, tc_s)
                    qk_code_buf[h_loc, 0:40, r_cand : r_cand + 128] = jnp.swapaxes(
                        tmp128_buf[...], 0, 1
                    )[0:40, :]

        def _softmax_hgrp(qk_fix_buf: Any, hg: int) -> None:
            for hi in range(h_grp):
                h = hg * h_grp + hi
                r0 = hi * 40
                r1 = r0 + 40
                for c0 in (0, 128):
                    c1 = c0 + 128
                    logits = jnp.where(
                        row_valid39,
                        qk_fix_buf[r0:r1, c0:c1] + qk_code_buf[h, 0:40, c0:c1],
                        neg_inf,
                    )
                    mx = jnp.max(logits, axis=0, keepdims=True)
                    e_raw = jnp.exp(logits - mx) if use_exact else jnp.exp2((logits - mx) * log2e)
                    e = jnp.where(row_valid39, e_raw, jnp.float32(0.0))
                    sm = jnp.sum(e, axis=0, keepdims=True)
                    w = (e / sm) if use_exact else (e * lax.reciprocal(sm))
                    w_h_buf[hg, r0:r1, c0:c1] = w

        def _super_body(s: Any, _: Any) -> None:
            # 1. Transpose tc [40, 256] -> two [128_cand, 128_key] tiles ONCE across all 8 heads.
            tc_pad_buf[0:40, :] = tc_ref[s, 0:40, 0:128]
            tc_t0_buf[...] = jnp.swapaxes(tc_pad_buf[...], 0, 1)
            tc_pad_buf[0:40, :] = tc_ref[s, 0:40, 128:256]
            tc_t1_buf[...] = jnp.swapaxes(tc_pad_buf[...], 0, 1)

            # 2. Dual-MXU q_ck [256, 32] @ [32, 256] + hardware vperm qk_code -> qk_code_buf.
            for pa, pb in ((0, 1), (2, 3)):
                qa = jnp.concatenate([q_ref[s, 2 * pa, :, :], q_ref[s, 2 * pa + 1, :, :]], axis=0)
                qb = jnp.concatenate([q_ref[s, 2 * pb, :, :], q_ref[s, 2 * pb + 1, :, :]], axis=0)
                q_ck_a[...] = lax.dot_general(
                    qa,
                    ck_ref[pa, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                q_ck_b[...] = lax.dot_general(
                    qb,
                    ck_ref[pb, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _gather_qk_code_pair(q_ck_a, 2 * pa, 2 * pa + 1)
                _gather_qk_code_pair(q_ck_b, 2 * pb, 2 * pb + 1)

            # 3. Dual-MXU paired qk_fix + zero-XLU axis=0 softmax + Dual-MXU paired v_fix.
            for hga in range(0, n_hgrp, 2):
                hgb = hga + 1
                _fill_kv_bd(kf_bd_a, kf_ref, s, hga)
                _fill_q_bd(q_bd_a, s, hga)
                _fill_kv_bd(kf_bd_b, kf_ref, s, hgb)
                _fill_q_bd(q_bd_b, s, hgb)
                qk_fix_a[...] = lax.dot_general(
                    kf_bd_a[...],
                    q_bd_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                qk_fix_b[...] = lax.dot_general(
                    kf_bd_b[...],
                    q_bd_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _softmax_hgrp(qk_fix_a, hga)
                _softmax_hgrp(qk_fix_b, hgb)

                _fill_kv_bd(kf_bd_a, vf_ref, s, hga)
                _fill_kv_bd(kf_bd_b, vf_ref, s, hgb)
                o_grp_a[...] = lax.dot_general(
                    kf_bd_a[...],
                    w_h_buf[hga, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                o_grp_b[...] = lax.dot_general(
                    kf_bd_b[...],
                    w_h_buf[hgb, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _extract_vfix(o_grp_a, hga)
                _extract_vfix(o_grp_b, hgb)

            # 4. Exact FP32 (8, 128) lane-parallel vperm v_code + v_fix -> out_ref.
            for c0 in (0, 128):
                c1 = c0 + 128
                # Repack w_h_buf [n_hgrp, h_grp*40, 256] -> w_s_buf [40, 8, 128].
                for s0 in (0, 8, 16, 24, 32):
                    w8_heads = [
                        w_h_buf[
                            h // h_grp,
                            (h % h_grp) * 40 + s0 : (h % h_grp) * 40 + s0 + 8,
                            c0:c1,
                        ]
                        for h in range(EPS_HEADS)
                    ]
                    lim_k = 7 if s0 == 32 else 8
                    for k_i in range(lim_k):
                        w_s_buf[s0 + k_i, :, :] = _pack_8_rows(
                            w8_heads[0][k_i : k_i + 1, :],
                            w8_heads[1][k_i : k_i + 1, :],
                            w8_heads[2][k_i : k_i + 1, :],
                            w8_heads[3][k_i : k_i + 1, :],
                            w8_heads[4][k_i : k_i + 1, :],
                            w8_heads[5][k_i : k_i + 1, :],
                            w8_heads[6][k_i : k_i + 1, :],
                            w8_heads[7][k_i : k_i + 1, :],
                        )

                z8 = jnp.zeros((EPS_HEADS, 128), dtype=jnp.float32)
                init_acc = tuple(z8 for _ in range(EPS_HEAD_DIM))

                def _make_s8_body(col0: int, col1: int):
                    def _s8_body(blk_i: Any, acc: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
                        s0 = blk_i * 8
                        tc_8 = tc_ref[s, pl.ds(s0, 8), col0:col1]  # [8, 128] i32
                        cur = list(acc)
                        for k_i in range(8):
                            w_s = w_s_buf[s0 + k_i, :, :]  # [8, 128]
                            tc_s = jnp.broadcast_to(tc_8[k_i : k_i + 1, :], (EPS_HEADS, 128))
                            for d in range(EPS_HEAD_DIM):
                                cur[d] = cur[d] + w_s * _vperm_axis1(cv_ref[d, :, :], tc_s)
                        return tuple(cur)

                    return _s8_body

                acc_main = lax.fori_loop(0, 4, _make_s8_body(c0, c1), init_acc)
                cur_tail = list(acc_main)
                tc_tail = tc_ref[s, 32:40, c0:c1]
                for k_i in range(7):
                    w_s = w_s_buf[32 + k_i, :, :]
                    tc_s = jnp.broadcast_to(tc_tail[k_i : k_i + 1, :], (EPS_HEADS, 128))
                    for d in range(EPS_HEAD_DIM):
                        cur_tail[d] = cur_tail[d] + w_s * _vperm_axis1(cv_ref[d, :, :], tc_s)

                for d in range(EPS_HEAD_DIM):
                    vcode_d_buf[d, :, :] = cur_tail[d]

                # Repack vcode_d_buf [16, 8, 128] -> [8, 16, 128] in 8-VREG halves + add vfix_buf.
                vd_lo = [vcode_d_buf[d, :, :] for d in range(8)]
                for h in range(EPS_HEADS):
                    vc_lo = _pack_8_rows(
                        vd_lo[0][h : h + 1, :],
                        vd_lo[1][h : h + 1, :],
                        vd_lo[2][h : h + 1, :],
                        vd_lo[3][h : h + 1, :],
                        vd_lo[4][h : h + 1, :],
                        vd_lo[5][h : h + 1, :],
                        vd_lo[6][h : h + 1, :],
                        vd_lo[7][h : h + 1, :],
                    )
                    out_ref[s, h, 0:8, c0:c1] = vfix_buf[h, 0:8, c0:c1] + vc_lo
                vd_hi = [vcode_d_buf[8 + d, :, :] for d in range(8)]
                for h in range(EPS_HEADS):
                    vc_hi = _pack_8_rows(
                        vd_hi[0][h : h + 1, :],
                        vd_hi[1][h : h + 1, :],
                        vd_hi[2][h : h + 1, :],
                        vd_hi[3][h : h + 1, :],
                        vd_hi[4][h : h + 1, :],
                        vd_hi[5][h : h + 1, :],
                        vd_hi[6][h : h + 1, :],
                        vd_hi[7][h : h + 1, :],
                    )
                    out_ref[s, h, 8:16, c0:c1] = vfix_buf[h, 8:16, c0:c1] + vc_hi

        lax.fori_loop(0, eff_st, _super_body, None)

    scratch_shapes = (
        pltpu.VMEM((128, 128), jnp.int32),  # tc_pad_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_t0_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_t1_buf
        pltpu.VMEM((256, 256), jnp.float32),  # q_ck_a
        pltpu.VMEM((256, 256), jnp.float32),  # q_ck_b
        pltpu.VMEM((128, 128), jnp.float32),  # tmp128_buf
        pltpu.VMEM((EPS_HEADS, 40, 256), jnp.float32),  # qk_code_buf
        pltpu.VMEM((m_grp, k_grp), jnp.float32),  # kf_bd_a (reused for vf_bd_a)
        pltpu.VMEM((k_grp, 256), jnp.float32),  # q_bd_a
        pltpu.VMEM((m_grp, 256), jnp.float32),  # qk_fix_a
        pltpu.VMEM((k_grp, 256), jnp.float32),  # o_grp_a
        pltpu.VMEM((m_grp, k_grp), jnp.float32),  # kf_bd_b (reused for vf_bd_b)
        pltpu.VMEM((k_grp, 256), jnp.float32),  # q_bd_b
        pltpu.VMEM((m_grp, 256), jnp.float32),  # qk_fix_b
        pltpu.VMEM((k_grp, 256), jnp.float32),  # o_grp_b
        pltpu.VMEM((n_hgrp, m_grp, 256), jnp.float32),  # w_h_buf
        pltpu.VMEM((EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),  # vfix_buf
        pltpu.VMEM((40, EPS_HEADS, 128), jnp.float32),  # w_s_buf
        pltpu.VMEM((EPS_HEAD_DIM, EPS_HEADS, 128), jnp.float32),  # vcode_d_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_st = pl.pallas_call(
        _kernel,
        name=f"eps_cand_cross_attn_t{t_max}_gp{g_pack}_st{eff_st}",
        out_shape=jax.ShapeDtypeStruct((n_super, EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_st, EPS_HEADS, EPS_HEAD_DIM, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_st, n_hgrp, 40, k_grp), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_st, n_hgrp, 40, k_grp), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_st, 40, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((4, 32, 256), lambda i: (0, 0, 0)),
            pl.BlockSpec((EPS_HEAD_DIM, EPS_HEADS, 128), lambda i: (0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((eff_st, EPS_HEADS, EPS_HEAD_DIM, 256), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_st, kf_st, vf_st, tc_st, ck_pair, cv_d)

    out_g = jnp.transpose(
        out_st.reshape(n_super, EPS_HEADS, EPS_HEAD_DIM, g_pack, t_slot), (0, 3, 1, 2, 4)
    ).reshape(b_pad, EPS_HEADS, EPS_HEAD_DIM, t_slot)
    return _unpack_out_heads(out_g[:bsz], t_max)


def eps_cand_cross_attn_pallas(
    q_flat: jax.Array,
    k_fixed: jax.Array,
    v_fixed: jax.Array,
    safe_tc: jax.Array,
    cand_code_k: jax.Array,
    cand_code_v: jax.Array,
    *,
    code_splits: int = 2,
    attn_prec: lax.Precision = lax.Precision.HIGH,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """VMEM-resident fused `CandCrossAttn` eliminating `[B*T, 39, 109]` HBM traffic.

    Uses 256-candidate super-tile Dual-MXU packing for `q_ck`, `qk_fix`, and `v_fix`, zero-XLU
    `axis=0` softmax over `[40, 128]` tiles, and exact FP32 `(8, 128)` lane-parallel
    `tpu.dynamic_gather` (`_vperm_axis1`) for `v_code` (zero `TC8`, zero `bf16_split`, zero `wtc`).
    """
    bsz, t_max, _ = q_flat.shape
    if t_max <= 128:
        return _eps_cand_cross_attn_le128_pallas(
            q_flat,
            k_fixed,
            v_fixed,
            safe_tc,
            cand_code_k,
            cand_code_v,
            code_splits=code_splits,
            attn_prec=attn_prec,
            bt=bt,
            interpret=interpret,
        )
    # General fallback for t_max > 128: tile T into 128-cand chunks along batch.
    t_pad = _align_up(t_max, 128)
    n_tc = t_pad // 128
    q_p = jnp.pad(q_flat, ((0, 0), (0, t_pad - t_max), (0, 0))).reshape(
        bsz * n_tc, 128, EPS_ATTN_DIM
    )
    tc_p = jnp.pad(safe_tc, ((0, 0), (0, t_pad - t_max), (0, 0))).reshape(
        bsz * n_tc, 128, EPS_FIXED
    )
    kf_r = jnp.repeat(k_fixed, n_tc, axis=0)
    vf_r = jnp.repeat(v_fixed, n_tc, axis=0)
    out_p = _eps_cand_cross_attn_le128_pallas(
        q_p,
        kf_r,
        vf_r,
        tc_p,
        cand_code_k,
        cand_code_v,
        code_splits=code_splits,
        attn_prec=attn_prec,
        bt=None,
        interpret=interpret,
    )
    return out_p.reshape(bsz, t_pad, EPS_ATTN_DIM)[:, :t_max, :]


EPS_HIDDEN: int = 256
EPS_FFN: int = 512
EPS_GATE_KINDS: int = 6

# Exact FieldPack specifications matching epsilon_net.py / epsilon_prism_net_kernels.cu
_V_EMB_G = (0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 19)
_V_OFF_G = (0, 5, 10, 23, 40, 57, 76, 95, 99, 104, 143)
_V_FLG_G = (7, 8, 9, 10, 11, 12, 13, 17, 18, 20)

_V_EMB_P = (0, 1, 2, 3, 7, 8, 9, 10, 11, 14, 16, 17, 18, 19, 20)
_V_OFF_P = (0, 5, 10, 15, 25, 30, 35, 122, 128, 137, 163, 178, 193, 208, 223)
_V_FLG_P = (4, 5, 6, 12, 13, 15)

_V_EMB_T = (0, 1, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15)
_V_OFF_T = (0, 35, 44, 49, 54, 63, 67, 71, 75, 78, 81, 84)
_V_FLG_T = (2, 3, 7, 8, 16, 17)

_V_EMB_E = (0, 1, 2, 6, 7, 8, 9, 10)
_V_OFF_E = (0, 8, 13, 54, 59, 94, 99, 104)
_V_FLG_E = (3, 4, 5, 11)

_V_EMB_C = (0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
_V_OFF_C = (0, 12, 47, 53, 92, 100, 110, 118, 133, 168, 182, 186, 210, 224, 236, 249)
_V_FLG_C = (4, 5)


def _build_onehot_plan(
    emb_cols: tuple[int, ...],
    offs: tuple[int, ...],
    tab_rows: int,
) -> tuple[
    tuple[tuple[int, int, int], ...],
    tuple[tuple[int, tuple[tuple[int, int, int], ...]], ...],
    int,
    np.ndarray,
]:
    """Build compile-time zero-XLU 8-row stripe one-hot plan (+ bias row at `tab_rows`).

    Returns `(fields, stripes, cat_pad, field_oh)` where:
      - `fields`: tuple of `(col_i, off_i, width_i)` per categorical field
      - `stripes`: tuple of `(r0, segments)` for each 8-row stripe in `0..cat_pad`;
        each segment is `(j_start, j_end, owner)` with `owner >= 0` (field idx), `-1` (bias row),
        or `-2` (zero pad row)
      - `cat_pad`: `align_up(tab_rows + 1, 8)` (always leaves room for bias row `tab_rows`).
    """
    widths = [(offs[i + 1] if i + 1 < len(offs) else tab_rows) - offs[i] for i in range(len(offs))]
    field_oh = np.zeros((tab_rows, len(emb_cols)), dtype=np.float32)
    fields: list[tuple[int, int, int]] = []
    row_owner: list[int] = [-2] * _align_up(tab_rows + 1, 8)
    for f_i, (col, off, w) in enumerate(zip(emb_cols, offs, widths, strict=True)):
        field_oh[off : off + w, f_i] = 1.0
        fields.append((col, off, w))
        for r in range(off, off + w):
            row_owner[r] = f_i
    row_owner[tab_rows] = -1  # constant 1.0 bias row
    cat_pad = len(row_owner)
    stripes: list[tuple[int, tuple[tuple[int, int, int], ...]]] = []
    for r0 in range(0, cat_pad, 8):
        segs: list[tuple[int, int, int]] = []
        j = 0
        while j < 8:
            own = row_owner[r0 + j]
            j_end = j + 1
            while j_end < 8 and row_owner[r0 + j_end] == own:
                j_end += 1
            segs.append((j, j_end, own))
            j = j_end
        stripes.append((r0, tuple(segs)))
    return tuple(fields), tuple(stripes), cat_pad, field_oh


_OH_FLDS_G, _OH_STR_G, _CAT_PAD_G, _FOH_G = _build_onehot_plan(_V_EMB_G, _V_OFF_G, 149)
_OH_FLDS_P, _OH_STR_P, _CAT_PAD_P, _FOH_P = _build_onehot_plan(_V_EMB_P, _V_OFF_P, 238)
_OH_FLDS_T, _OH_STR_T, _CAT_PAD_T, _FOH_T = _build_onehot_plan(_V_EMB_T, _V_OFF_T, 91)
_OH_FLDS_E, _OH_STR_E, _CAT_PAD_E, _FOH_E = _build_onehot_plan(_V_EMB_E, _V_OFF_E, 193)
_OH_FLDS_C, _OH_STR_C, _CAT_PAD_C, _FOH_C = _build_onehot_plan(_V_EMB_C, _V_OFF_C, 255)


def _precontract_embed_matrix_t(
    tab: jax.Array,
    proj_w: jax.Array,
    proj_b: jax.Array,
    field_oh: np.ndarray,
    cat_pad: int,
    cont_pad: int,
) -> jax.Array:
    """Pre-contract `[W_emb; bias; pad; W_cont; pad]` in exact FP32 as `[cat_pad + cont_pad, 256]`.

    Keeping the minor dim at `256` (`2 * 128`) satisfies TPU VMEM alignment for every K without
    wasting padding, and `lax.dot_general(..., (((0,), (0,)), ((), ())))` fuses LHS transpose on MXU.
    """
    n_rows, emb_dim = int(tab.shape[0]), int(tab.shape[1])
    n_emb = int(field_oh.shape[1])
    cat_in = n_emb * emb_dim
    tab_exp = (jnp.asarray(field_oh)[:, :, None] * tab.astype(jnp.float32)[:, None, :]).reshape(
        n_rows, cat_in
    )
    w_emb = jnp.matmul(
        tab_exp, proj_w[:cat_in].astype(jnp.float32), precision=lax.Precision.HIGHEST
    )  # [n_rows, 256]
    b_row = proj_b.astype(jnp.float32)[None, :]  # [1, 256]
    cat_parts = [w_emb, b_row]
    if cat_pad > n_rows + 1:
        cat_parts.append(jnp.zeros((cat_pad - n_rows - 1, EPS_HIDDEN), dtype=jnp.float32))
    w_cont_raw = proj_w[cat_in:].astype(jnp.float32)  # [n_cont, 256]
    n_cont = int(w_cont_raw.shape[0])
    cont_parts = [w_cont_raw]
    if cont_pad > n_cont:
        cont_parts.append(jnp.zeros((cont_pad - n_cont, EPS_HIDDEN), dtype=jnp.float32))
    return jnp.concatenate([*cat_parts, *cont_parts], axis=0)


def _gemm_lhs_t_pallas(
    lhs_t: jax.Array,
    rhs: jax.Array,
    *,
    use_bf16: bool,
    prec: lax.Precision,
) -> jax.Array:
    """Exact precision-preserving VMEM matmul (`lhs_t.T @ rhs`, FP32 accumulator)."""
    if use_bf16:
        return lax.dot_general(
            lhs_t.astype(jnp.bfloat16),
            rhs.astype(jnp.bfloat16),
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    return lax.dot_general(
        lhs_t,
        rhs,
        (((0,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )


def _sum8_32(v32: jax.Array) -> jax.Array:
    """Pure-VPU balanced 2-deep pairwise sum `(32, 128) -> (8, 128)` with zero XLU."""
    return (v32[0:8] + v32[8:16]) + (v32[16:24] + v32[24:32])


def _silu_f32(x: jax.Array, *, use_exact: bool = False) -> jax.Array:
    """Single-EUP-op TPU v6e `vtanh` SiLU (`<= 1e-7` err), or exact `jax.nn.silu` in FP32 mode."""
    if use_exact:
        return jax.nn.silu(x)
    return x * (jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x) + jnp.float32(0.5))


def _gemm_pallas(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    use_bf16: bool,
    prec: lax.Precision,
) -> jax.Array:
    """Exact precision-preserving VMEM matmul (`lhs @ rhs`, FP32 accumulator)."""
    if use_bf16:
        return lax.dot_general(
            lhs.astype(jnp.bfloat16),
            rhs.astype(jnp.bfloat16),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    return lax.dot_general(
        lhs,
        rhs,
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )


def _rmsnorm_256_vmem(
    src_ref: Any,
    dst_ref: Any,
    vec_ref: Any,
    gain_off: int,
    n_cols: int,
) -> None:
    """Zero-XLU 32-row VREG-safe exact FP32 `RMSNorm` along `axis=0` on `[256, n_cols]`."""
    inv_256 = jnp.float32(1.0 / 256.0)
    eps = jnp.float32(1.0e-5)
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for r0 in range(0, 256, 32):
            v = src_ref[r0 : r0 + 32, c0:c1]
            acc8 = acc8 + _sum8_32(v * v)
        rstd = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_256 + eps)
        for r0 in range(0, 256, 32):
            dst_ref[r0 : r0 + 32, c0:c1] = (
                src_ref[r0 : r0 + 32, c0:c1] * rstd * vec_ref[gain_off + r0 : gain_off + r0 + 32, :]
            )


def _add_bias_2d_vmem(
    buf_ref: Any,
    vec_ref: Any,
    bias_off: int,
    n_rows: int,
    n_cols: int,
) -> None:
    """In-place 32-row VREG-safe bias add on `[n_rows, n_cols]` from pre-broadcast `vec_ref`."""
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        for r0 in range(0, n_rows, 32):
            buf_ref[r0 : r0 + 32, c0:c1] = (
                buf_ref[r0 : r0 + 32, c0:c1] + vec_ref[bias_off + r0 : bias_off + r0 + 32, :]
            )


def _res_add_bias_rmsnorm_256_vmem(
    h_ref: Any,
    delta_ref: Any,
    vec_ref: Any,
    bias_off: int,
    gain_off: int,
    dst_norm_ref: Any,
    n_cols: int,
) -> None:
    """Fused `h += delta + bias` + zero-XLU `RMSNorm(h, gain) -> dst_norm` in 32-row stripes."""
    inv_256 = jnp.float32(1.0 / 256.0)
    eps = jnp.float32(1.0e-5)
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for r0 in range(0, 256, 32):
            hv = (
                h_ref[r0 : r0 + 32, c0:c1]
                + delta_ref[r0 : r0 + 32, c0:c1]
                + vec_ref[bias_off + r0 : bias_off + r0 + 32, :]
            )
            h_ref[r0 : r0 + 32, c0:c1] = hv
            acc8 = acc8 + _sum8_32(hv * hv)
        rstd = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_256 + eps)
        for r0 in range(0, 256, 32):
            dst_norm_ref[r0 : r0 + 32, c0:c1] = (
                h_ref[r0 : r0 + 32, c0:c1] * rstd * vec_ref[gain_off + r0 : gain_off + r0 + 32, :]
            )


def _silu_bias_512_vmem(
    mid_ref: Any,
    vec_ref: Any,
    bias_off: int,
    n_cols: int,
    *,
    use_exact: bool = False,
) -> None:
    """In-place 32-row VREG-safe `SiLU(mid + bias)` on `[512, n_cols]`."""
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        for r0 in range(0, 512, 32):
            mid_ref[r0 : r0 + 32, c0:c1] = _silu_f32(
                mid_ref[r0 : r0 + 32, c0:c1] + vec_ref[bias_off + r0 : bias_off + r0 + 32, :],
                use_exact=use_exact,
            )


def _res_add_bias_256_vmem(
    h_ref: Any,
    delta_ref: Any,
    vec_ref: Any,
    bias_off: int,
    n_cols: int,
) -> None:
    """In-place 32-row VREG-safe `h += delta + bias` on `[256, n_cols]`."""
    for c0 in range(0, n_cols, 128):
        c1 = c0 + 128
        for r0 in range(0, 256, 32):
            h_ref[r0 : r0 + 32, c0:c1] = (
                h_ref[r0 : r0 + 32, c0:c1]
                + delta_ref[r0 : r0 + 32, c0:c1]
                + vec_ref[bias_off + r0 : bias_off + r0 + 32, :]
            )


def _ffn_out_epilogue_dual(
    o_a: Any,
    h_a: Any,
    x_a: Any,
    mid_a: Any,
    o_b: Any,
    h_b: Any,
    x_b: Any,
    mid_b: Any,
    w_out_ref: Any,
    w_up_ref: Any,
    w_down_ref: Any,
    vec_ref: Any,
    *,
    off_out_b: int,
    off_ffn_norm: int,
    off_up_b: int,
    off_down_b: int,
    n_cols: int,
    use_bf16: bool,
    gemm_prec: lax.Precision,
) -> None:
    """Dual-MXU A/B ping-pong `Out + Res + RMSNorm + Up + SiLU + Down + Res` on `[256, n_cols]`."""
    x_a[...] = _gemm_pallas(w_out_ref[...], o_a[...], use_bf16=use_bf16, prec=gemm_prec)
    x_b[...] = _gemm_pallas(w_out_ref[...], o_b[...], use_bf16=use_bf16, prec=gemm_prec)

    _res_add_bias_rmsnorm_256_vmem(h_a, x_a, vec_ref, off_out_b, off_ffn_norm, x_a, n_cols)
    mid_a[...] = _gemm_pallas(w_up_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
    _res_add_bias_rmsnorm_256_vmem(h_b, x_b, vec_ref, off_out_b, off_ffn_norm, x_b, n_cols)
    mid_b[...] = _gemm_pallas(w_up_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)

    use_exact = (not use_bf16) and (gemm_prec == lax.Precision.HIGHEST)
    _silu_bias_512_vmem(mid_a, vec_ref, off_up_b, n_cols, use_exact=use_exact)
    x_a[...] = _gemm_pallas(w_down_ref[...], mid_a[...], use_bf16=use_bf16, prec=gemm_prec)
    _silu_bias_512_vmem(mid_b, vec_ref, off_up_b, n_cols, use_exact=use_exact)
    x_b[...] = _gemm_pallas(w_down_ref[...], mid_b[...], use_bf16=use_bf16, prec=gemm_prec)

    _res_add_bias_256_vmem(h_a, x_a, vec_ref, off_down_b, n_cols)
    _res_add_bias_256_vmem(h_b, x_b, vec_ref, off_down_b, n_cols)


def _ffn_out_epilogue_single(
    o_a: Any,
    h_a: Any,
    x_a: Any,
    mid_a: Any,
    w_out_ref: Any,
    w_up_ref: Any,
    w_down_ref: Any,
    vec_ref: Any,
    *,
    off_out_b: int,
    off_ffn_norm: int,
    off_up_b: int,
    off_down_b: int,
    n_cols: int,
    use_bf16: bool,
    gemm_prec: lax.Precision,
) -> None:
    """Single-cohort `Out + Res + RMSNorm + Up + SiLU + Down + Res` fallback (when `eff_st == 1`)."""
    x_a[...] = _gemm_pallas(w_out_ref[...], o_a[...], use_bf16=use_bf16, prec=gemm_prec)
    _res_add_bias_rmsnorm_256_vmem(h_a, x_a, vec_ref, off_out_b, off_ffn_norm, x_a, n_cols)
    mid_a[...] = _gemm_pallas(w_up_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
    use_exact = (not use_bf16) and (gemm_prec == lax.Precision.HIGHEST)
    _silu_bias_512_vmem(mid_a, vec_ref, off_up_b, n_cols, use_exact=use_exact)
    x_a[...] = _gemm_pallas(w_down_ref[...], mid_a[...], use_bf16=use_bf16, prec=gemm_prec)
    _res_add_bias_256_vmem(h_a, x_a, vec_ref, off_down_b, n_cols)


def _fill_onehot_128(
    cat_2d: jax.Array,
    fields: tuple[tuple[int, int, int], ...],
    stripes: tuple[tuple[int, tuple[tuple[int, int, int], ...]], ...],
    tab_rows: int,
    x_dst: Any,
    c0: int,
) -> None:
    """Fill `x_dst[0:cat_pad, c0:c0+128]` with exact 0/1 one-hot indicators + bias row (0 XLU).

    Uses pure `(8, 128)` `int32` compares (zero `bool` broadcasts, zero `tpu.dynamic_gather`).
    """
    c1 = c0 + 128
    sub8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    one_8 = jnp.ones((8, 128), dtype=jnp.float32)
    zero_8 = jnp.zeros((8, 128), dtype=jnp.float32)
    bias_8 = jnp.full((8, 128), tab_rows, dtype=jnp.int32)
    pad_8 = jnp.full((8, 128), -1, dtype=jnp.int32)

    idx_f = [
        jnp.clip(cat_2d[col_i : col_i + 1, :], jnp.int32(0), jnp.int32(w_i - 1)) + jnp.int32(off_i)
        for col_i, off_i, w_i in fields
    ]

    def _seg_target(own: int) -> jax.Array:
        if own >= 0:
            return jnp.broadcast_to(idx_f[own], (8, 128))
        if own == -1:
            return bias_8
        return pad_8

    def _build_target(segs: tuple[tuple[int, int, int], ...]) -> jax.Array:
        if len(segs) == 1:
            return _seg_target(segs[0][2])
        mid = len(segs) // 2
        split_j = segs[mid][0]
        return jnp.where(
            sub8 < jnp.int32(split_j), _build_target(segs[:mid]), _build_target(segs[mid:])
        )

    for r0, segs in stripes:
        target = _build_target(segs)
        x_dst[r0 : r0 + 8, c0:c1] = jnp.where((sub8 + jnp.int32(r0)) == target, one_8, zero_8)


def eps_state_embed_pallas(
    round_cat: jax.Array | None,
    round_scalar: jax.Array | None,
    seat_cat: jax.Array | None,
    seat_scalar: jax.Array | None,
    tile_cat: jax.Array | None,
    event_cat: jax.Array | None,
    event_scalar: jax.Array | None,
    n_events: jax.Array,
    rel_attr: jax.Array | None,
    *,
    tab_g: jax.Array,
    proj_g_w: jax.Array,
    proj_g_b: jax.Array,
    tab_p: jax.Array,
    proj_p_w: jax.Array,
    proj_p_b: jax.Array,
    tab_t: jax.Array,
    proj_t_w: jax.Array,
    proj_t_b: jax.Array,
    tab_e: jax.Array,
    proj_e_w: jax.Array,
    proj_e_b: jax.Array,
    use_bf16: bool = False,
    gemm_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
    packed_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
    bsz_override: int | None = None,
    e_max_override: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-XLU MXU one-hot G/P/T/E embedding + int16 `rel_attr` VMEM cast -> `(h0_T, attr_16)`.

    Eliminates all G/P/T/E categorical `vperm`s, all T/E 256-ch concat/shift `vperm`s, all
    `attr_16` scalar `vperm`s, all XLA flag-concat bloat (`g/p/t/e_cont_t` computed inside VMEM),
    and `s32[B, S, 9]` VMEM evictions (keeps `rel_attr` in `int16` through VMEM DMA).
    Accepts either raw dict tensors or zero-copy 2D-packed `(gp_cat_256, t_cat_256, e_cat_256,
    scl_256, ra_i16_256)` via `packed_inputs`.
    """
    if packed_inputs is not None:
        assert bsz_override is not None and e_max_override is not None
        bsz = int(bsz_override)
        e_max = int(e_max_override)
    else:
        assert round_cat is not None and event_cat is not None
        bsz = int(round_cat.shape[0])
        e_max = int(event_cat.shape[1])
    s_len = EPS_FIXED + e_max
    s128 = _align_up(s_len, 128)
    s_chunks = s128 // 128
    b_pad = _align_up(bsz, 8)
    bg = _choose_bt(b_pad, 16 if s_len <= 128 else 8)
    n_tiles = b_pad // bg
    n_pairs = bg // 2
    n_t_256 = bg // 4
    has_e = e_max > 0
    e_per_blk = 4 if e_max <= 32 else (2 if e_max <= 64 else 1)
    e_slot = 128 // e_per_blk
    n_e_blk = bg // e_per_blk if has_e else 2
    n_e_256 = n_e_blk // 2
    n_scl_rows = 16 if has_e else 8
    n_ra_256 = (bg // 2) if s_chunks == 1 else bg

    def _pad_b(x: jax.Array) -> jax.Array:
        if int(x.shape[0]) == b_pad:
            return x
        return jnp.pad(x, ((0, b_pad - int(x.shape[0])),) + ((0, 0),) * (x.ndim - 1))

    # Pre-contract all 4 embedding+bias+cont matrices in exact FP32 (< 0.72 MiB pinned total!).
    w_g_t = _precontract_embed_matrix_t(tab_g, proj_g_w, proj_g_b, _FOH_G, _CAT_PAD_G, 16)
    w_p_t = _precontract_embed_matrix_t(tab_p, proj_p_w, proj_p_b, _FOH_P, _CAT_PAD_P, 8)
    w_t_t = _precontract_embed_matrix_t(tab_t, proj_t_w, proj_t_b, _FOH_T, _CAT_PAD_T, 8)
    w_e_t = _precontract_embed_matrix_t(tab_e, proj_e_w, proj_e_b, _FOH_E, _CAT_PAD_E, 8)

    if packed_inputs is not None:
        gp_cat_256, t_cat_256, e_cat_256, scl_256, ra_i16_256 = packed_inputs
        # Slice only 3 rows x 5 cols in int16 (~7.5 KB) for SMEM attr_16 metadata!
        if s_chunks == 1:
            ra_h0 = ra_i16_256[:, :, 1:4, 0:5]
            ra_h1 = ra_i16_256[:, :, 1:4, 128:133]
            ra_h5 = jnp.stack([ra_h0, ra_h1], axis=2).reshape(b_pad, 3, 5).astype(jnp.int32)
        else:
            ra_h5 = ra_i16_256[:, :, 1:4, 0:5].reshape(b_pad, 3, 5).astype(jnp.int32)
        ep1_1d = ra_h5[:, 1, 0]
        rk1_1d = ra_h5[:, 2, 1]
        rk2_1d = ra_h5[:, 2, 2]
        rk3_1d = ra_h5[:, 2, 3]
        rk4_1d = ra_h5[:, 2, 4]
        ok_14 = jnp.clip(ra_h5[:, 0, 1:5], jnp.int32(0), jnp.int32(4))
    else:
        assert (
            round_cat is not None
            and round_scalar is not None
            and seat_cat is not None
            and seat_scalar is not None
            and tile_cat is not None
            and event_cat is not None
            and event_scalar is not None
            and rel_attr is not None
        )
        # Pack G (cols 0..bg-1) and P (cols 128+16..128+16+4*bg-1) into one [n_tiles, 24, 256].
        rc_p = _pad_b(round_cat.astype(jnp.int32)).reshape(n_tiles, bg, 21)
        g_cat_128 = jnp.pad(
            jnp.transpose(rc_p, (0, 2, 1)), ((0, 0), (0, 3), (0, 128 - bg))
        )  # [n_tiles, 24, 128]
        sc_p = _pad_b(seat_cat.astype(jnp.int32)).reshape(n_tiles, bg * 4, 21)
        p_cat_128 = jnp.pad(
            jnp.transpose(sc_p, (0, 2, 1)), ((0, 0), (0, 3), (16, 128 - 16 - bg * 4))
        )  # [n_tiles, 24, 128]
        gp_cat_256 = jnp.concatenate([g_cat_128, p_cat_128], axis=2)  # [n_tiles, 24, 256]

        # Transpose T BEFORE padding minor dims, keeping axis=-2 a multiple of 8 (0% T(8,128) bloat!).
        tc_2g = _pad_b(tile_cat.astype(jnp.int32)).reshape(n_tiles, n_pairs, 68, 18)
        tc_h = jnp.pad(
            jnp.transpose(tc_2g, (0, 1, 3, 2)),
            ((0, 0), (0, 0), (0, 6), (0, 128 - 68)),
        )  # [n_tiles, n_pairs, 24, 128]
        t_cat_256 = jnp.concatenate(
            [tc_h[:, 0::2, :, :], tc_h[:, 1::2, :, :]], axis=-1
        )  # [n_tiles, n_t_256, 24, 256]

        # Transpose E BEFORE padding minor dims (no 16 MB e_flg / e_cont_t!).
        if has_e:
            ec_raw = _pad_b(event_cat.astype(jnp.int32))
            if e_slot == e_max:
                e_cat_256 = jnp.pad(
                    jnp.transpose(ec_raw.reshape(n_tiles, n_e_256, 256, 12), (0, 1, 3, 2)),
                    ((0, 0), (0, 0), (0, 4), (0, 0)),
                )
            else:
                ec_t = jnp.transpose(ec_raw, (0, 2, 1))
                ec_p = jnp.pad(ec_t, ((0, 0), (0, 4), (0, e_slot - e_max)))
                e_cat_256 = jnp.transpose(
                    ec_p.reshape(n_tiles, n_e_256, 2 * e_per_blk, 16, e_slot),
                    (0, 1, 3, 2, 4),
                ).reshape(n_tiles, n_e_256, 16, 256)
        else:
            e_cat_256 = jnp.zeros((n_tiles, 1, 16, 256), dtype=jnp.int32)

        # Pack all scalars (round_scalar, seat_scalar, event_scalar) into [n_tiles, 8/16, 256].
        rs_row = jnp.pad(
            _pad_b(round_scalar.astype(jnp.float32)).reshape(n_tiles, 1, bg),
            ((0, 0), (0, 0), (0, 256 - bg)),
        )
        ss_rows = jnp.pad(
            jnp.transpose(
                _pad_b(seat_scalar.astype(jnp.float32)).reshape(n_tiles, bg * 4, 2), (0, 2, 1)
            ),
            ((0, 0), (0, 0), (128 + 16, 128 - 16 - bg * 4)),
        )
        gp_scl_8 = jnp.pad(
            jnp.concatenate([rs_row, ss_rows], axis=1), ((0, 0), (0, 5), (0, 0))
        )  # [n_tiles, 8, 256]
        if has_e:
            es_2d = _pad_b(event_scalar.astype(jnp.float32)).reshape(b_pad, e_max)
            if e_slot > e_max:
                es_2d = jnp.pad(es_2d, ((0, 0), (0, e_slot - e_max)))
            e_scl_8 = jnp.pad(
                es_2d.reshape(n_tiles, n_e_256, 256), ((0, 0), (0, 8 - n_e_256), (0, 0))
            )
            scl_256 = jnp.concatenate([gp_scl_8, e_scl_8], axis=1)  # [n_tiles, 16, 256]
        else:
            scl_256 = gp_scl_8  # [n_tiles, 8, 256]

        # Keep rel_attr strictly int16 (never materialize 27 MB s32[B, S, 9]!).
        ra_h5 = _pad_b(rel_attr[:, :5, :]).astype(jnp.int32)  # [b_pad, 5, 9] (~1 MB phys)
        ep1_1d = ra_h5[:, 0, 2]
        rk1_1d = ra_h5[:, 1, 3]
        rk2_1d = ra_h5[:, 2, 3]
        rk3_1d = ra_h5[:, 3, 3]
        rk4_1d = ra_h5[:, 4, 3]
        ok_14 = jnp.clip(ra_h5[:, 1:5, 1], jnp.int32(0), jnp.int32(4))

        ra_i16 = _pad_b(rel_attr.astype(jnp.int16))  # [b_pad, s_len, 9] int16
        ra_p16 = jnp.pad(
            jnp.transpose(ra_i16, (0, 2, 1)), ((0, 0), (0, 7), (0, s128 - s_len))
        )  # [b_pad, 16, s128] int16 (2 MB phys!)
        if s_chunks == 1:
            ra_by_tile = ra_p16.reshape(n_tiles, bg, 16, 128)
            ra_i16_256 = jnp.concatenate(
                [ra_by_tile[:, 0::2, :, :], ra_by_tile[:, 1::2, :, :]], axis=-1
            )  # [n_tiles, n_ra_256, 16, 256] (0% T(8,128) bloat!)
        else:
            ra_i16_256 = ra_p16.reshape(n_tiles, bg, 16, 256)

    # Pre-pack per-game scalar attr_16 metadata in SMEM (16 KB, 0 XLU vperms for attr_16!).
    vs_1d = jnp.minimum(EPS_FIXED + _pad_b(n_events.astype(jnp.int32)), jnp.int32(s_len))
    ok_pk_1d = (
        ok_14[:, 0]
        | (ok_14[:, 1] << jnp.int32(4))
        | (ok_14[:, 2] << jnp.int32(8))
        | (ok_14[:, 3] << jnp.int32(12))
    )
    ra_meta_smem = jnp.stack(
        [vs_1d, ep1_1d, rk1_1d, rk2_1d, rk3_1d, rk4_1d, ok_pk_1d, jnp.zeros_like(vs_1d)],
        axis=-1,
    ).reshape(n_tiles, bg, 8)  # [n_tiles, bg, 8] int32 in SMEM

    k_g = _CAT_PAD_G + 16
    k_p = _CAT_PAD_P + 8
    k_t = _CAT_PAD_T + 8
    k_e = _CAT_PAD_E + 8

    def _kernel(
        gp_cat_ref,
        t_cat_ref,
        e_cat_ref,
        scl_ref,
        ra_ref,
        w_g_ref,
        w_p_ref,
        w_t_ref,
        w_e_ref,
        ra_meta_ref,
        h0_out_ref,
        attr_out_ref,
        x_gp_buf,
        x_t_buf,
        x_e_buf,
        gp_buf,
        y_t_a,
        y_e_a,
        y_t_b,
        y_e_b,
    ) -> None:
        pid = pl.program_id(0)
        col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
        col24 = lax.broadcasted_iota(jnp.int32, (24, 128), 1)
        col16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        col8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        z1_f = jnp.zeros((1, 128), dtype=jnp.float32)

        # 1. Zero-XLU MXU embed for G (cols 0..bg-1) and P (cols 16..16+4*bg-1) -> gp_buf.
        g_cat = gp_cat_ref[0, 0:24, 0:128]
        g_scl = scl_ref[0, 0:1, 0:128]
        _fill_onehot_128(g_cat, _OH_FLDS_G, _OH_STR_G, 149, x_gp_buf, 0)
        x_gp_buf[_CAT_PAD_G : _CAT_PAD_G + 8, :] = _pack_8_rows(
            g_cat[7:8, :].astype(jnp.float32),
            g_cat[8:9, :].astype(jnp.float32),
            g_cat[9:10, :].astype(jnp.float32),
            g_cat[10:11, :].astype(jnp.float32),
            g_cat[11:12, :].astype(jnp.float32),
            g_cat[12:13, :].astype(jnp.float32),
            g_cat[13:14, :].astype(jnp.float32),
            g_cat[17:18, :].astype(jnp.float32),
        )
        x_gp_buf[_CAT_PAD_G + 8 : k_g, :] = _pack_8_rows(
            g_cat[18:19, :].astype(jnp.float32),
            g_cat[20:21, :].astype(jnp.float32),
            g_scl,
            z1_f,
            z1_f,
            z1_f,
            z1_f,
            z1_f,
        )
        gp_buf[...] = _gemm_lhs_t_pallas(
            w_g_ref[...], x_gp_buf[0:k_g, :], use_bf16=use_bf16, prec=gemm_prec
        )

        p_cat = gp_cat_ref[0, 0:24, 128:256]
        p_scl0 = scl_ref[0, 1:2, 128:256]
        p_scl1 = scl_ref[0, 2:3, 128:256]
        _fill_onehot_128(p_cat, _OH_FLDS_P, _OH_STR_P, 238, x_gp_buf, 0)
        x_gp_buf[_CAT_PAD_P:k_p, :] = _pack_8_rows(
            p_cat[4:5, :].astype(jnp.float32),
            p_cat[5:6, :].astype(jnp.float32),
            p_cat[6:7, :].astype(jnp.float32),
            p_cat[12:13, :].astype(jnp.float32),
            p_cat[13:14, :].astype(jnp.float32),
            p_cat[15:16, :].astype(jnp.float32),
            p_scl0,
            p_scl1,
        )
        # Reuse y_t_a[:, 0:128] as temp P output before merging cols 16..127 into gp_buf.
        y_t_a[:, 0:128] = _gemm_lhs_t_pallas(
            w_p_ref[...], x_gp_buf[0:k_p, :], use_bf16=use_bf16, prec=gemm_prec
        )
        for r0 in range(0, 256, 32):
            r1 = r0 + 32
            gp_buf[r0:r1, :] = jnp.where(
                col32 >= jnp.int32(16), y_t_a[r0:r1, 0:128], gp_buf[r0:r1, :]
            )

        e_scl_lo = scl_ref[0, 8:16, 0:128] if has_e else None
        e_scl_hi = scl_ref[0, 8:16, 128:256] if has_e else None

        def _pack_attr_game(g: int) -> None:
            vs_g = ra_meta_ref[pid, g, 0]
            e_p1 = ra_meta_ref[pid, g, 1]
            rk1 = ra_meta_ref[pid, g, 2]
            rk2 = ra_meta_ref[pid, g, 3]
            rk3 = ra_meta_ref[pid, g, 4]
            rk4 = ra_meta_ref[pid, g, 5]
            ok_pk = ra_meta_ref[pid, g, 6]
            for sc in range(s_chunks):
                c0 = sc * 128
                c1 = c0 + 128
                if s_chunks == 1:
                    ra_blk = g // 2
                    ra_c0 = (g % 2) * 128
                    raw16 = ra_ref[0, ra_blk, 0:16, ra_c0 : ra_c0 + 128].astype(jnp.int32)
                else:
                    raw16 = ra_ref[0, g, 0:16, c0:c1].astype(jnp.int32)
                r_lo = raw16[0:8, :]
                r_hi = raw16[8:16, :]
                pos_c = col1 + jnp.int32(c0)
                in_s = pos_c < jnp.int32(s_len)
                a0_c = jnp.clip(r_lo[0:1, :], jnp.int32(0), jnp.int32(34))
                a1_c = jnp.clip(r_lo[1:2, :], jnp.int32(0), jnp.int32(4))
                kv_c = (pos_c < vs_g).astype(jnp.int32)
                ep1_c = jnp.where(in_s, e_p1, jnp.int32(0))
                attr_out_ref[0, g, 0:8, c0:c1] = _pack_8_rows(
                    a0_c, a1_c, r_lo[2:3, :], r_lo[3:4, :], r_lo[4:5, :], r_lo[5:6, :], kv_c, ep1_c
                )
                a6_c = jnp.clip(r_lo[6:7, :], jnp.int32(0), jnp.int32(3))
                a7_c = jnp.clip(r_lo[7:8, :], jnp.int32(0), jnp.int32(3))
                a8_c = jnp.clip(r_hi[0:1, :], jnp.int32(0), jnp.int32(3))
                attr_out_ref[0, g, 8:16, c0:c1] = _pack_8_rows(
                    a6_c,
                    a7_c,
                    a8_c,
                    jnp.where(in_s, rk1, jnp.int32(0)),
                    jnp.where(in_s, rk2, jnp.int32(0)),
                    jnp.where(in_s, rk3, jnp.int32(0)),
                    jnp.where(in_s, rk4, jnp.int32(0)),
                    jnp.where(in_s, ok_pk, jnp.int32(0)),
                )

        idx_t_g0 = jnp.clip(col24 - jnp.int32(5), jnp.int32(0), jnp.int32(127))
        idx_t_g1 = jnp.clip(col24 + jnp.int32(34 - 5), jnp.int32(0), jnp.int32(127))

        def _build_pair_t(pair_idx: int) -> None:
            # Shift raw 24-row T block to final cols 5..38 (3 VREG vperms/game) & extract flags!
            tb = pair_idx // 2
            tc_c0 = (pair_idx % 2) * 128
            tc_raw_p = t_cat_ref[0, tb, 0:24, tc_c0 : tc_c0 + 128]
            for sub, idx_t in ((0, idx_t_g0), (1, idx_t_g1)):
                c0 = sub * 128
                tc_s = _vperm_axis1(tc_raw_p, idx_t)
                _fill_onehot_128(tc_s, _OH_FLDS_T, _OH_STR_T, 91, x_t_buf, c0)
                x_t_buf[_CAT_PAD_T:k_t, c0 : c0 + 128] = _pack_8_rows(
                    tc_s[2:3, :].astype(jnp.float32),
                    tc_s[3:4, :].astype(jnp.float32),
                    tc_s[7:8, :].astype(jnp.float32),
                    tc_s[8:9, :].astype(jnp.float32),
                    tc_s[16:17, :].astype(jnp.float32),
                    tc_s[17:18, :].astype(jnp.float32),
                    z1_f,
                    z1_f,
                )

        def _fill_e_half(ec_s: jax.Array, es_s: jax.Array, c0: int) -> None:
            _fill_onehot_128(ec_s, _OH_FLDS_E, _OH_STR_E, 193, x_e_buf, c0)
            x_e_buf[_CAT_PAD_E:k_e, c0 : c0 + 128] = _pack_8_rows(
                ec_s[3:4, :].astype(jnp.float32),
                ec_s[4:5, :].astype(jnp.float32),
                ec_s[5:6, :].astype(jnp.float32),
                ec_s[11:12, :].astype(jnp.float32),
                es_s,
                z1_f,
                z1_f,
                z1_f,
            )

        if s_chunks == 1:
            # 2a. Short sequence (E <= 89, s128 = 128): ping-pong pair p MXU || pair p-1 XLU(v_gp)!
            def _compute_pair_short(pair_idx: int, yt_dst: Any, ye_dst: Any) -> None:
                _build_pair_t(pair_idx)
                yt_dst[...] = _gemm_lhs_t_pallas(
                    w_t_ref[...], x_t_buf[...], use_bf16=use_bf16, prec=gemm_prec
                )
                if has_e:
                    assert e_scl_lo is not None and e_scl_hi is not None
                    for sub in (0, 1):
                        g = 2 * pair_idx + sub
                        e_blk = g // e_per_blk
                        eb2 = e_blk // 2
                        eh256 = e_blk % 2
                        ec_c0 = eh256 * 128
                        e_off = (g % e_per_blk) * e_slot
                        idx_e16 = jnp.clip(
                            jnp.int32(e_off - EPS_FIXED) + col16, jnp.int32(0), jnp.int32(127)
                        )
                        idx_e8 = jnp.clip(
                            jnp.int32(e_off - EPS_FIXED) + col8, jnp.int32(0), jnp.int32(127)
                        )
                        ec_s = _vperm_axis1(e_cat_ref[0, eb2, 0:16, ec_c0 : ec_c0 + 128], idx_e16)
                        es_blk = e_scl_lo if eh256 == 0 else e_scl_hi
                        es_s = _vperm_axis1(es_blk, idx_e8)[eb2 : eb2 + 1, :]
                        _fill_e_half(ec_s, es_s, sub * 128)
                    ye_dst[...] = _gemm_lhs_t_pallas(
                        w_e_ref[...], x_e_buf[...], use_bf16=use_bf16, prec=gemm_prec
                    )

            def _merge_store_short(pair_idx: int, yt_src: Any, ye_src: Any) -> None:
                for sub in (0, 1):
                    g = 2 * pair_idx + sub
                    c0 = sub * 128
                    c1 = c0 + 128
                    vs_g = ra_meta_ref[pid, g, 0]
                    m_valid0 = col32 < vs_g
                    idx_gp = jnp.where(
                        col32 == jnp.int32(0),
                        jnp.int32(g),
                        jnp.clip(jnp.int32(16 + 4 * g - 1) + col32, jnp.int32(0), jnp.int32(127)),
                    )
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        v_gp = _vperm_axis1(gp_buf[r0:r1, :], idx_gp)
                        v_fix = jnp.where(col32 < jnp.int32(5), v_gp, yt_src[r0:r1, c0:c1])
                        if has_e:
                            v_all = jnp.where(
                                col32 < jnp.int32(EPS_FIXED), v_fix, ye_src[r0:r1, c0:c1]
                            )
                        else:
                            v_all = v_fix
                        h0_out_ref[0, g, r0:r1, 0:128] = jnp.where(
                            m_valid0, v_all, jnp.float32(0.0)
                        )
                    _pack_attr_game(g)

            _compute_pair_short(0, y_t_a, y_e_a)
            for p_i in range(1, n_pairs):
                if (p_i & 1) == 1:
                    _compute_pair_short(p_i, y_t_b, y_e_b)
                    _merge_store_short(p_i - 1, y_t_a, y_e_a)
                else:
                    _compute_pair_short(p_i, y_t_a, y_e_a)
                    _merge_store_short(p_i - 1, y_t_b, y_e_b)
            if ((n_pairs - 1) & 1) == 0:
                _merge_store_short(n_pairs - 1, y_t_a, y_e_a)
            else:
                _merge_store_short(n_pairs - 1, y_t_b, y_e_b)
        else:
            # 2b. Long sequence (90 <= E <= 128, s128 = 256): each game's E fills [208, 256] directly!
            assert has_e and e_scl_lo is not None and e_scl_hi is not None
            idx_e0_16 = jnp.clip(col16 - jnp.int32(EPS_FIXED), jnp.int32(0), jnp.int32(127))
            idx_e0_8 = jnp.clip(col8 - jnp.int32(EPS_FIXED), jnp.int32(0), jnp.int32(127))
            idx_e1_16 = jnp.clip(col16 + jnp.int32(128 - EPS_FIXED), jnp.int32(0), jnp.int32(127))
            idx_e1_8 = jnp.clip(col8 + jnp.int32(128 - EPS_FIXED), jnp.int32(0), jnp.int32(127))

            for p_i in range(n_pairs):
                g0 = 2 * p_i
                g1 = g0 + 1
                _build_pair_t(p_i)
                y_t_a[...] = _gemm_lhs_t_pallas(
                    w_t_ref[...], x_t_buf[...], use_bf16=use_bf16, prec=gemm_prec
                )
                for eh256, ye_dst in ((0, y_e_a), (1, y_e_b)):
                    ec_c0 = eh256 * 128
                    ec_raw_g = e_cat_ref[0, p_i, 0:16, ec_c0 : ec_c0 + 128]
                    es_blk = e_scl_lo if eh256 == 0 else e_scl_hi
                    _fill_e_half(
                        _vperm_axis1(ec_raw_g, idx_e0_16),
                        _vperm_axis1(es_blk, idx_e0_8)[p_i : p_i + 1, :],
                        0,
                    )
                    _fill_e_half(
                        _vperm_axis1(ec_raw_g, idx_e1_16),
                        _vperm_axis1(es_blk, idx_e1_8)[p_i : p_i + 1, :],
                        128,
                    )
                    ye_dst[...] = _gemm_lhs_t_pallas(
                        w_e_ref[...], x_e_buf[...], use_bf16=use_bf16, prec=gemm_prec
                    )

                for sub, g_loc, ye_src in ((0, g0, y_e_a), (1, g1, y_e_b)):
                    c0 = sub * 128
                    c1 = c0 + 128
                    vs_g = ra_meta_ref[pid, g_loc, 0]
                    m_valid0 = col32 < vs_g
                    m_valid1 = (col32 + jnp.int32(128)) < vs_g
                    idx_gp = jnp.where(
                        col32 == jnp.int32(0),
                        jnp.int32(g_loc),
                        jnp.clip(
                            jnp.int32(16 + 4 * g_loc - 1) + col32, jnp.int32(0), jnp.int32(127)
                        ),
                    )
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        v_gp = _vperm_axis1(gp_buf[r0:r1, :], idx_gp)
                        v_fix = jnp.where(col32 < jnp.int32(5), v_gp, y_t_a[r0:r1, c0:c1])
                        v_all = jnp.where(col32 < jnp.int32(EPS_FIXED), v_fix, ye_src[r0:r1, 0:128])
                        h0_out_ref[0, g_loc, r0:r1, 0:128] = jnp.where(
                            m_valid0, v_all, jnp.float32(0.0)
                        )
                        h0_out_ref[0, g_loc, r0:r1, 128:256] = jnp.where(
                            m_valid1, ye_src[r0:r1, 128:256], jnp.float32(0.0)
                        )
                    _pack_attr_game(g_loc)

    scratch_shapes = (
        pltpu.VMEM((k_p, 128), jnp.float32),  # x_gp_buf (reused for G [0:k_g] and P [0:k_p])
        pltpu.VMEM((k_t, 256), jnp.float32),  # x_t_buf
        pltpu.VMEM((k_e, 256), jnp.float32),  # x_e_buf
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # gp_buf
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # y_t_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # y_e_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # y_t_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # y_e_b
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    h0_out, attr_out = pl.pallas_call(
        _kernel,
        name=f"eps_state_embed_e{e_max}_bg{bg}",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, bg, EPS_HIDDEN, s128), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles, bg, 16, s128), jnp.int32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((1, 24, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, n_t_256, 24, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, n_e_256, 16, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, n_scl_rows, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, n_ra_256, 16, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((k_g, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((k_p, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((k_t, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((k_e, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((1, bg, EPS_HIDDEN, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, bg, 16, s128), lambda i: (i, 0, 0, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=32,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        gp_cat_256,
        t_cat_256,
        e_cat_256,
        scl_256,
        ra_i16_256,
        w_g_t,
        w_p_t,
        w_t_t,
        w_e_t,
        ra_meta_smem,
    )
    return h0_out.reshape(b_pad, EPS_HIDDEN, s128), attr_out.reshape(b_pad, 16, s128)


def _pack_enc_vec_t(
    attn_norm: jax.Array,
    qkv_b: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_b: jax.Array,
    down_b: jax.Array,
    final_gain: jax.Array | None = None,
    cand_kv_b: jax.Array | None = None,
) -> jax.Array:
    """Pack pre-broadcast `[rows, 128]` FP32 norms & biases with exact 0.25 Q-bias bake."""
    qkv_b_s = jnp.concatenate(
        [qkv_b[:128].astype(jnp.float32) * jnp.float32(0.25), qkv_b[128:].astype(jnp.float32)],
        axis=0,
    )
    parts = [
        attn_norm.astype(jnp.float32),
        qkv_b_s,
        out_b.astype(jnp.float32),
        ffn_norm.astype(jnp.float32),
        up_b.astype(jnp.float32),
        down_b.astype(jnp.float32),
    ]
    if final_gain is not None:
        parts.append(final_gain.astype(jnp.float32))
    if cand_kv_b is not None:
        parts.append(cand_kv_b.astype(jnp.float32))
    v1d = jnp.concatenate(parts, axis=0)
    return jnp.broadcast_to(v1d[:, None], (int(v1d.shape[0]), 128))


# Row offsets inside `_pack_enc_vec_t`
_EOFF_ATTN_NORM = 0
_EOFF_Q_B = 256
_EOFF_KV_B = 384
_EOFF_OUT_B = 640
_EOFF_FFN_NORM = 896
_EOFF_UP_B = 1152
_EOFF_DOWN_B = 1664
_EOFF_FINAL_GAIN = 1920
_EOFF_CAND_KV_B = 2176


def _eps_encoder0_short_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    interpret: bool,
) -> jax.Array:
    """Full fused `encoder0` (`S <= 128`): 2g Dual-MXU Attention + Dual-Cohort A/B Prologue/FFN."""
    b_pad = int(h_in_t.shape[0])
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    # b_pad is a multiple of 8 -> n_sp2 = b_pad // 2 is a multiple of 4 -> n_quad = b_pad // 4 >= 2.
    n_quad = b_pad // 4
    eff_q = _choose_bt(n_quad, 2)  # 4 or 8 games per tile
    n_tiles = n_quad // eff_q

    h_q = h_in_t.reshape(n_quad, 2, 2, EPS_HIDDEN, 128)
    attr_q = attr_16.reshape(n_quad, 2, 2, 16, 128)

    w_qkv_t = jnp.concatenate(
        [
            qkv_w[:, :128].astype(jnp.float32).T * jnp.float32(0.25),
            qkv_w[:, 128:].astype(jnp.float32).T,
        ],
        axis=0,
    )  # [384, 256]
    w_out_t = out_w.astype(jnp.float32).T  # [256, 128]
    w_up_t = up_w.astype(jnp.float32).T  # [512, 256]
    w_down_t = down_w.astype(jnp.float32).T  # [256, 512]
    vec_t = _pack_enc_vec_t(attn_norm, qkv_b, out_b, ffn_norm, up_b, down_b)
    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        h_ref,
        attr_ref,
        w_qkv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        vec_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        h_out_ref,
        h_a,
        x_a,
        qkv_a,
        o_a,
        mid_a,
        h_b,
        x_b,
        qkv_b_buf,
        o_b,
        mid_b,
        uq_buf,
        eq_buf,
        k_mat_a,
        q_mat_a,
        s_buf_a,
        p_buf_a,
        v_mat_a,
        o_buf_a,
        k_mat_b,
        q_mat_b,
        s_buf_b,
        p_buf_b,
        v_mat_b,
        o_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = gemm_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)
        z16_128 = jnp.zeros((16, 128), dtype=jnp.float32)
        q_pos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)

        uq_buf[40:128, 0:128] = jnp.zeros((88, 128), dtype=jnp.float32)
        uq_buf[40:128, 128:256] = jnp.zeros((88, 128), dtype=jnp.float32)
        for km, qm, vm, pb in (
            (k_mat_a, q_mat_a, v_mat_a, p_buf_a),
            (k_mat_b, q_mat_b, v_mat_b, p_buf_b),
        ):
            km[0:64, 128:256] = z64_128
            km[64:128, 0:128] = z64_128
            km[128:192, 128:256] = z64_128
            km[192:256, 0:128] = z64_128
            qm[0:64, 128:256] = z64_128
            qm[64:128, 128:256] = z64_128
            qm[128:192, 0:128] = z64_128
            qm[192:256, 0:128] = z64_128
            vm[0:16, 128:256] = z16_128
            vm[16:32, 0:128] = z16_128
            vm[32:48, 128:256] = z16_128
            vm[48:64, 0:128] = z16_128
            if s8 < 128:
                zt = jnp.zeros((128 - s8, 128), dtype=jnp.float32)
                pb[s8:128, 0:128] = zt
                pb[s8:128, 128:256] = zt
                pb[128 + s8 : 256, 0:128] = zt
                pb[128 + s8 : 256, 128:256] = zt

        def _run_attn_2g(q_i: Any, pair_slot: int, qkv_buf: Any, o_dst: Any) -> None:
            ab0_a = attr_ref[q_i, pair_slot, 0, 0:8, :]
            ab1_a = attr_ref[q_i, pair_slot, 0, 8:16, :]
            ab0_b = attr_ref[q_i, pair_slot, 1, 0:8, :]
            ab1_b = attr_ref[q_i, pair_slot, 1, 8:16, :]

            uk_a = _build_u40_chunk(ab0_a[0:1, :], ab0_a[1:2, :])
            uk_b = _build_u40_chunk(ab0_b[0:1, :], ab0_b[1:2, :])
            uq_buf[0:40, 0:128] = uk_a
            uq_buf[0:40, 128:256] = uk_b
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

            qe_a = _build_q_extra8(ab0_a, q_pos1, s_len)
            qe_b = _build_q_extra8(ab0_b, q_pos1, s_len)
            for km, qm in ((k_mat_a, q_mat_a), (k_mat_b, q_mat_b)):
                km[16:56, 0:128] = uk_a
                km[80:120, 128:256] = uk_a
                km[144:184, 0:128] = uk_b
                km[208:248, 128:256] = uk_b
                qm[56:64, 0:128] = qe_a
                qm[120:128, 0:128] = qe_a
                qm[184:192, 128:256] = qe_b
                qm[248:256, 128:256] = qe_b

            ph_a = _phase_jnp(ab0_a[2:3, :], ab0_a[3:4, :])
            ph_b = _phase_jnp(ab0_b[2:3, :], ab0_b[3:4, :])
            age_a = ab0_a[7:8, :] - ab0_a[2:3, :]
            age_b = ab0_b[7:8, :] - ab0_b[2:3, :]
            age_bin_a = (
                (age_a >= 5).astype(jnp.int32)
                + (age_a >= 9).astype(jnp.int32)
                + (age_a >= 17).astype(jnp.int32)
            )
            age_bin_b = (
                (age_b >= 5).astype(jnp.int32)
                + (age_b >= 9).astype(jnp.int32)
                + (age_b >= 17).astype(jnp.int32)
            )

            for gi, ab0_g, ph_g in ((0, ab0_a, ph_a), (1, ab0_b, ph_b)):
                kv_col_buf[gi, :, :] = _broadcast_col_from_row(ab0_g[6:7, :])[0:s8, :]
                if has_events:
                    ak2_c = _broadcast_col_from_row(ab0_g[2:3, :])[32:s8, :]
                    ph_c = _broadcast_col_from_row(ph_g)[32:s8, :]
                    ak5_c = _broadcast_col_from_row(ab0_g[5:6, :])[32:s8, :]
                    for k0, k1 in k_strips:
                        if k1 <= EPS_FIXED:
                            continue
                        ek0 = k0 - 32
                        ek1 = k1 - 32
                        kr = k1 - k0
                        qpos_2d = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                        d4i, evi = _compute_ev_d4x_strip(
                            ak2_c[ek0:ek1, :],
                            ph_c[ek0:ek1, :],
                            ak5_c[ek0:ek1, :],
                            ab0_g,
                            qpos_2d,
                            k0,
                            s_len,
                            s_len,
                            True,
                        )
                        d4x_idx_buf[gi, ek0:ek1, :] = d4i
                        assert evi is not None
                        ev_idx_buf[gi, ek0:ek1, :] = evi

            def _fill_kq(km: Any, qm: Any, h0: int, h1: int) -> None:
                qm[0:16, 0:128] = qkv_buf[h0 * 16 : (h0 + 1) * 16, 0:128]
                qm[16:56, 0:128] = eq_buf[h0 * 40 : (h0 + 1) * 40, 0:128]
                qm[64:80, 0:128] = qkv_buf[h1 * 16 : (h1 + 1) * 16, 0:128]
                qm[80:120, 0:128] = eq_buf[h1 * 40 : (h1 + 1) * 40, 0:128]
                qm[128:144, 128:256] = qkv_buf[h0 * 16 : (h0 + 1) * 16, 128:256]
                qm[144:184, 128:256] = eq_buf[h0 * 40 : (h0 + 1) * 40, 128:256]
                qm[192:208, 128:256] = qkv_buf[h1 * 16 : (h1 + 1) * 16, 128:256]
                qm[208:248, 128:256] = eq_buf[h1 * 40 : (h1 + 1) * 40, 128:256]

                km[0:16, 0:128] = qkv_buf[128 + h0 * 16 : 128 + (h0 + 1) * 16, 0:128]
                km[56:64, 0:128] = _build_k_extra8(
                    ab1_a, ph_a, age_bin_a, 0, s_len, has_events, rt_ref, h0
                )
                km[64:80, 128:256] = qkv_buf[128 + h1 * 16 : 128 + (h1 + 1) * 16, 0:128]
                km[120:128, 128:256] = _build_k_extra8(
                    ab1_a, ph_a, age_bin_a, 0, s_len, has_events, rt_ref, h1
                )
                km[128:144, 0:128] = qkv_buf[128 + h0 * 16 : 128 + (h0 + 1) * 16, 128:256]
                km[184:192, 0:128] = _build_k_extra8(
                    ab1_b, ph_b, age_bin_b, 0, s_len, has_events, rt_ref, h0
                )
                km[192:208, 128:256] = qkv_buf[128 + h1 * 16 : 128 + (h1 + 1) * 16, 128:256]
                km[248:256, 128:256] = _build_k_extra8(
                    ab1_b, ph_b, age_bin_b, 0, s_len, has_events, rt_ref, h1
                )

            def _run_softmax_and_v(sb: Any, pb: Any, vm: Any, h0: int, h1: int) -> None:
                for h_off, h in ((0, h0), (128, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    sb_a = _build_seat_bias_8(ab0_a, ab1_a, q_pos1, s_len, has_events, rt_ref, h)
                    sb_b = _build_seat_bias_8(ab0_b, ab1_b, q_pos1, s_len, has_events, rt_ref, h)
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        0,
                        kv_col_buf,
                        0,
                        t56_h,
                        sb_a,
                        d4x_idx_buf,
                        ev_idx_buf,
                        0,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_events,
                        use_exact_softmax=use_exact,
                    )
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        128,
                        kv_col_buf,
                        1,
                        t56_h,
                        sb_b,
                        d4x_idx_buf,
                        ev_idx_buf,
                        1,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_events,
                        use_exact_softmax=use_exact,
                    )
                vm[0:16, 0:128] = qkv_buf[256 + h0 * 16 : 256 + (h0 + 1) * 16, 0:128]
                vm[16:32, 128:256] = qkv_buf[256 + h1 * 16 : 256 + (h1 + 1) * 16, 0:128]
                vm[32:48, 0:128] = qkv_buf[256 + h0 * 16 : 256 + (h0 + 1) * 16, 128:256]
                vm[48:64, 128:256] = qkv_buf[256 + h1 * 16 : 256 + (h1 + 1) * 16, 128:256]

            def _store_o(ob: Any, h0: int, h1: int) -> None:
                o_dst[h0 * 16 : (h0 + 1) * 16, 0:128] = ob[0:16, 0:128]
                o_dst[h1 * 16 : (h1 + 1) * 16, 0:128] = ob[16:32, 0:128]
                o_dst[h0 * 16 : (h0 + 1) * 16, 128:256] = ob[32:48, 128:256]
                o_dst[h1 * 16 : (h1 + 1) * 16, 128:256] = ob[48:64, 128:256]

            for ha0, ha1, hb0, hb1 in ((0, 1, 2, 3), (4, 5, 6, 7)):
                _fill_kq(k_mat_a, q_mat_a, ha0, ha1)
                _fill_kq(k_mat_b, q_mat_b, hb0, hb1)
                s_buf_a[...] = lax.dot_general(
                    k_mat_a[...],
                    q_mat_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_mat_b[...],
                    q_mat_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                _run_softmax_and_v(s_buf_a, p_buf_a, v_mat_a, ha0, ha1)
                _run_softmax_and_v(s_buf_b, p_buf_b, v_mat_b, hb0, hb1)
                o_buf_a[...] = lax.dot_general(
                    v_mat_a[...],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                o_buf_b[...] = lax.dot_general(
                    v_mat_b[...],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                _store_o(o_buf_a, ha0, ha1)
                _store_o(o_buf_b, hb0, hb1)

        def _quad_body(q_i: Any, _: Any) -> None:
            # 1. Load 4 games into Cohort A (pair 0) and Cohort B (pair 1) + Dual-MXU RMSNorm+QKV.
            h_a[:, 0:128] = h_ref[q_i, 0, 0, :, :]
            h_a[:, 128:256] = h_ref[q_i, 0, 1, :, :]
            h_b[:, 0:128] = h_ref[q_i, 1, 0, :, :]
            h_b[:, 128:256] = h_ref[q_i, 1, 1, :, :]

            _rmsnorm_256_vmem(h_a, x_a, vec_ref, _EOFF_ATTN_NORM, 256)
            qkv_a[...] = _gemm_pallas(w_qkv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _rmsnorm_256_vmem(h_b, x_b, vec_ref, _EOFF_ATTN_NORM, 256)
            qkv_b_buf[...] = _gemm_pallas(
                w_qkv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(qkv_a, vec_ref, _EOFF_Q_B, 384, 256)
            _add_bias_2d_vmem(qkv_b_buf, vec_ref, _EOFF_Q_B, 384, 256)

            # 2. RelSelfAttn on pair A and pair B.
            _run_attn_2g(q_i, 0, qkv_a, o_a)
            _run_attn_2g(q_i, 1, qkv_b_buf, o_b)

            # 3. Dual-MXU Out + Res + FFN_Norm + Up + SiLU + Down + Res.
            _ffn_out_epilogue_dual(
                o_a,
                h_a,
                x_a,
                mid_a,
                o_b,
                h_b,
                x_b,
                mid_b,
                w_out_ref,
                w_up_ref,
                w_down_ref,
                vec_ref,
                off_out_b=_EOFF_OUT_B,
                off_ffn_norm=_EOFF_FFN_NORM,
                off_up_b=_EOFF_UP_B,
                off_down_b=_EOFF_DOWN_B,
                n_cols=256,
                use_bf16=use_bf16,
                gemm_prec=gemm_prec,
            )

            h_out_ref[q_i, 0, 0, :, :] = h_a[:, 0:128]
            h_out_ref[q_i, 0, 1, :, :] = h_a[:, 128:256]
            h_out_ref[q_i, 1, 0, :, :] = h_b[:, 0:128]
            h_out_ref[q_i, 1, 1, :, :] = h_b[:, 128:256]

        lax.fori_loop(0, eff_q, _quad_body, None)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((384, 256), jnp.float32),  # qkv_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((384, 256), jnp.float32),  # qkv_b_buf
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((128, 256), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 256), jnp.float32),  # eq_buf
        pltpu.VMEM((256, 256), jnp.float32),  # k_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # q_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_a
        pltpu.VMEM((64, 256), jnp.float32),  # v_mat_a
        pltpu.VMEM((64, 256), jnp.float32),  # o_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # k_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # q_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_b
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_b
        pltpu.VMEM((64, 256), jnp.float32),  # v_mat_b
        pltpu.VMEM((64, 256), jnp.float32),  # o_buf_b
        pltpu.VMEM((2, s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_q = pl.pallas_call(
        _kernel,
        name=f"eps_enc0_fused_s{s_len}_eq{eff_q}",
        out_shape=jax.ShapeDtypeStruct((n_quad, 2, 2, EPS_HIDDEN, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_q, 2, 2, EPS_HIDDEN, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_q, 2, 2, 16, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((384, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_q, 2, 2, EPS_HIDDEN, 128), lambda i: (i, 0, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(h_q, attr_q, w_qkv_t, w_out_t, w_up_t, w_down_t, vec_t, m40_all, t56_tbl, rt_smem)
    return out_q.reshape(b_pad, EPS_HIDDEN, 128)


def _eps_encoder0_long_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    interpret: bool,
) -> jax.Array:
    """Full fused `encoder0` (`128 < S <= 256`, e.g. `S=151`): Dual-Cohort A/B 1g `[256, 256]`."""
    b_pad = int(h_in_t.shape[0])
    s128 = 256
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    k_strips = _make_k_strips(s8)

    n_pairs = b_pad // 2
    eff_p = _choose_bt(n_pairs, 2)  # 2 or 4 games per tile
    n_tiles = n_pairs // eff_p

    h_p = h_in_t.reshape(n_pairs, 2, EPS_HIDDEN, s128)
    attr_p = attr_16.reshape(n_pairs, 2, 16, s128)

    w_qkv_t = jnp.concatenate(
        [
            qkv_w[:, :128].astype(jnp.float32).T * jnp.float32(0.25),
            qkv_w[:, 128:].astype(jnp.float32).T,
        ],
        axis=0,
    )
    w_out_t = out_w.astype(jnp.float32).T
    w_up_t = up_w.astype(jnp.float32).T
    w_down_t = down_w.astype(jnp.float32).T
    vec_t = _pack_enc_vec_t(attn_norm, qkv_b, out_b, ffn_norm, up_b, down_b)
    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        h_ref,
        attr_ref,
        w_qkv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        vec_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        h_out_ref,
        h_a,
        x_a,
        qkv_a,
        o_a,
        mid_a,
        h_b,
        x_b,
        qkv_b_buf,
        o_b,
        mid_b,
        uq_buf,
        eq_buf,
        q_aug_a,
        k_aug_a,
        s_buf_a,
        p_buf_a,
        q_aug_b,
        k_aug_b,
        s_buf_b,
        p_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = gemm_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z88_128 = jnp.zeros((88, 128), dtype=jnp.float32)
        for qc in (0, 1):
            uq_buf[40:128, qc * 128 : (qc + 1) * 128] = z88_128
        if s8 < s128:
            z_tail = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            for qc in (0, 1):
                p_buf_a[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail
                p_buf_b[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail

        def _run_attn_1g(pi: Any, g_slot: int, qkv_buf: Any, o_dst: Any) -> None:
            ph_chunks: list[jax.Array] = []
            age_chunks: list[jax.Array] = []
            ak1_chunks: list[jax.Array] = []
            for sc in (0, 1):
                c0 = sc * 128
                c1 = c0 + 128
                ab0 = attr_ref[pi, g_slot, 0:8, c0:c1]
                ab1 = attr_ref[pi, g_slot, 8:16, c0:c1]
                ak1_chunks.append(ab1)
                u40_s = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                k_aug_a[16:56, c0:c1] = u40_s
                k_aug_b[16:56, c0:c1] = u40_s
                uq_buf[0:40, c0:c1] = u40_s
                qpos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(c0)
                qe = _build_q_extra8(ab0, qpos1, s_len)
                q_aug_a[56:64, c0:c1] = qe
                q_aug_b[56:64, c0:c1] = qe
                ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
                age_g = ab0[7:8, :] - ab0[2:3, :]
                age_bin_g = (
                    (age_g >= 5).astype(jnp.int32)
                    + (age_g >= 9).astype(jnp.int32)
                    + (age_g >= 17).astype(jnp.int32)
                )
                ph_chunks.append(ph_g)
                age_chunks.append(age_bin_g)
                if c0 < s8:
                    rows = min(128, s8 - c0)
                    kv_col_buf[c0 : c0 + rows, :] = _broadcast_col_from_row(ab0[6:7, :])[0:rows, :]

            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

            for k0, k1 in k_strips:
                if k1 <= EPS_FIXED:
                    continue
                sc = k0 // 128
                sc0 = sc * 128
                sc1 = sc0 + 128
                r_lo = k0 - sc0
                r_hi = k1 - sc0
                kr = k1 - k0
                ek0 = k0 - 32
                ek1 = k1 - 32
                ab0_k = attr_ref[pi, g_slot, 0:8, sc0:sc1]
                ak2_c = _broadcast_col_from_row(ab0_k[2:3, :])[r_lo:r_hi, :]
                ph_c = _broadcast_col_from_row(ph_chunks[sc])[r_lo:r_hi, :]
                ak5_c = _broadcast_col_from_row(ab0_k[5:6, :])[r_lo:r_hi, :]
                for qc in (0, 1):
                    qc0 = qc * 128
                    qc1 = qc0 + 128
                    ab0_q = attr_ref[pi, g_slot, 0:8, qc0:qc1]
                    qpos_2d = lax.broadcasted_iota(jnp.int32, (kr, 128), 1) + jnp.int32(qc0)
                    d4i, evi = _compute_ev_d4x_strip(
                        ak2_c, ph_c, ak5_c, ab0_q, qpos_2d, k0, s_len, s_len, True
                    )
                    d4x_idx_buf[ek0:ek1, qc0:qc1] = d4i
                    assert evi is not None
                    ev_idx_buf[ek0:ek1, qc0:qc1] = evi

            def _fill_kq(km: Any, qm: Any, h: int) -> None:
                qm[0:16, :] = qkv_buf[h * 16 : (h + 1) * 16, :]
                qm[16:56, :] = eq_buf[h * 40 : (h + 1) * 40, :]
                km[0:16, :] = qkv_buf[128 + h * 16 : 128 + (h + 1) * 16, :]
                for sc in (0, 1):
                    c0 = sc * 128
                    c1 = c0 + 128
                    km[56:64, c0:c1] = _build_k_extra8(
                        ak1_chunks[sc], ph_chunks[sc], age_chunks[sc], c0, s_len, True, rt_ref, h
                    )

            for h0, h1 in ((0, 1), (2, 3), (4, 5), (6, 7)):
                _fill_kq(k_aug_a, q_aug_a, h0)
                _fill_kq(k_aug_b, q_aug_b, h1)
                s_buf_a[...] = lax.dot_general(
                    k_aug_a[...],
                    q_aug_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_aug_b[...],
                    q_aug_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                for sb, pb, h in ((s_buf_a, p_buf_a, h0), (s_buf_b, p_buf_b, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    for qc in (0, 1):
                        qc0 = qc * 128
                        qc1 = qc0 + 128
                        ab0_q = attr_ref[pi, g_slot, 0:8, qc0:qc1]
                        ab1_q = attr_ref[pi, g_slot, 8:16, qc0:qc1]
                        qpos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(qc0)
                        seat8 = _build_seat_bias_8(ab0_q, ab1_q, qpos1, s_len, True, rt_ref, h)
                        _softmax_epilogue_strip(
                            sb,
                            pb,
                            0,
                            qc0,
                            kv_col_buf,
                            None,
                            t56_h,
                            seat8,
                            d4x_idx_buf,
                            ev_idx_buf,
                            None,
                            qc0,
                            k_strips,
                            has_events=True,
                            has_ev_q=True,
                            use_exact_softmax=use_exact,
                        )
                o_dst[h0 * 16 : (h0 + 1) * 16, :] = lax.dot_general(
                    qkv_buf[256 + h0 * 16 : 256 + (h0 + 1) * 16, :],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                o_dst[h1 * 16 : (h1 + 1) * 16, :] = lax.dot_general(
                    qkv_buf[256 + h1 * 16 : 256 + (h1 + 1) * 16, :],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )

        def _pair_body(pi: Any, _: Any) -> None:
            h_a[...] = h_ref[pi, 0, :, :]
            h_b[...] = h_ref[pi, 1, :, :]
            _rmsnorm_256_vmem(h_a, x_a, vec_ref, _EOFF_ATTN_NORM, 256)
            qkv_a[...] = _gemm_pallas(w_qkv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _rmsnorm_256_vmem(h_b, x_b, vec_ref, _EOFF_ATTN_NORM, 256)
            qkv_b_buf[...] = _gemm_pallas(
                w_qkv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(qkv_a, vec_ref, _EOFF_Q_B, 384, 256)
            _add_bias_2d_vmem(qkv_b_buf, vec_ref, _EOFF_Q_B, 384, 256)

            _run_attn_1g(pi, 0, qkv_a, o_a)
            _run_attn_1g(pi, 1, qkv_b_buf, o_b)

            _ffn_out_epilogue_dual(
                o_a,
                h_a,
                x_a,
                mid_a,
                o_b,
                h_b,
                x_b,
                mid_b,
                w_out_ref,
                w_up_ref,
                w_down_ref,
                vec_ref,
                off_out_b=_EOFF_OUT_B,
                off_ffn_norm=_EOFF_FFN_NORM,
                off_up_b=_EOFF_UP_B,
                off_down_b=_EOFF_DOWN_B,
                n_cols=256,
                use_bf16=use_bf16,
                gemm_prec=gemm_prec,
            )
            h_out_ref[pi, 0, :, :] = h_a[...]
            h_out_ref[pi, 1, :, :] = h_b[...]

        lax.fori_loop(0, eff_p, _pair_body, None)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((384, 256), jnp.float32),  # qkv_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((384, 256), jnp.float32),  # qkv_b_buf
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((128, s128), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, s128), jnp.float32),  # eq_buf
        pltpu.VMEM((64, s128), jnp.float32),  # q_aug_a
        pltpu.VMEM((64, s128), jnp.float32),  # k_aug_a
        pltpu.VMEM((s128, s128), jnp.float32),  # s_buf_a
        pltpu.VMEM((s128, s128), jnp.float32),  # p_buf_a
        pltpu.VMEM((64, s128), jnp.float32),  # q_aug_b
        pltpu.VMEM((64, s128), jnp.float32),  # k_aug_b
        pltpu.VMEM((s128, s128), jnp.float32),  # s_buf_b
        pltpu.VMEM((s128, s128), jnp.float32),  # p_buf_b
        pltpu.VMEM((s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((ev_rows, s128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((ev_rows, s128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_p = pl.pallas_call(
        _kernel,
        name=f"eps_enc0_long_s{s_len}_ep{eff_p}",
        out_shape=jax.ShapeDtypeStruct((n_pairs, 2, EPS_HIDDEN, s128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_p, 2, EPS_HIDDEN, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_p, 2, 16, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((384, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_p, 2, EPS_HIDDEN, s128), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(h_p, attr_p, w_qkv_t, w_out_t, w_up_t, w_down_t, vec_t, m40_all, t56_tbl, rt_smem)
    return out_p.reshape(b_pad, EPS_HIDDEN, s128)


def eps_encoder0_fused_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    use_bf16: bool = False,
    gemm_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
) -> jax.Array:
    """Full fused VMEM `encoder0` (`[b_pad, 256, s128] -> [b_pad, 256, s128]`)."""
    if s_len <= 128:
        return _eps_encoder0_short_pallas(
            h_in_t,
            attr_16,
            s_len,
            attn_norm=attn_norm,
            qkv_w=qkv_w,
            qkv_b=qkv_b,
            rel_table=rel_table,
            out_w=out_w,
            out_b=out_b,
            ffn_norm=ffn_norm,
            up_w=up_w,
            up_b=up_b,
            down_w=down_w,
            down_b=down_b,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
    return _eps_encoder0_long_pallas(
        h_in_t,
        attr_16,
        s_len,
        attn_norm=attn_norm,
        qkv_w=qkv_w,
        qkv_b=qkv_b,
        rel_table=rel_table,
        out_w=out_w,
        out_b=out_b,
        ffn_norm=ffn_norm,
        up_w=up_w,
        up_b=up_b,
        down_w=down_w,
        down_b=down_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )


def _pack_pair_64_vmem(
    src_a_256x128: Any,
    src_b_256x128: Any,
    dst_ref: Any,
    dst_c0: int,
    *,
    src_a_c0: int = 0,
    src_b_c0: int = 0,
) -> None:
    """Pack cols `0..63` of two `[256, 128]` tiles into `[256, dst_c0:dst_c0+128]` via `vperm`."""
    col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    sh32 = jnp.maximum(col32 - jnp.int32(64), jnp.int32(0))
    for r0 in range(0, 256, 32):
        r1 = r0 + 32
        va = src_a_256x128[r0:r1, src_a_c0 : src_a_c0 + 128]
        vb = _vperm_axis1(src_b_256x128[r0:r1, src_b_c0 : src_b_c0 + 128], sh32)
        dst_ref[r0:r1, dst_c0 : dst_c0 + 128] = jnp.where(col32 < jnp.int32(64), va, vb)


def _extract_8g_st0(
    x_a: Any,
    x_b: Any,
    tmp_st0: Any,
    st0_out_ref: Any,
) -> None:
    """Extract col `{0, 64, 128, 192}` from `x_a` and `x_b` `[256, 256]` into `st0_out [8, 256]`."""
    col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    i_01 = jnp.where(col32 == jnp.int32(1), jnp.int32(64), jnp.int32(0))
    i_23 = jnp.where(col32 == jnp.int32(3), jnp.int32(64), jnp.int32(0))
    i_45 = jnp.where(col32 == jnp.int32(5), jnp.int32(64), jnp.int32(0))
    i_67 = jnp.where(col32 == jnp.int32(7), jnp.int32(64), jnp.int32(0))
    for r0 in range(0, 256, 32):
        r1 = r0 + 32
        v01 = _vperm_axis1(x_a[r0:r1, 0:128], i_01)
        v23 = _vperm_axis1(x_a[r0:r1, 128:256], i_23)
        v45 = _vperm_axis1(x_b[r0:r1, 0:128], i_45)
        v67 = _vperm_axis1(x_b[r0:r1, 128:256], i_67)
        v03 = jnp.where(col32 < jnp.int32(2), v01, v23)
        v47 = jnp.where(col32 < jnp.int32(6), v45, v67)
        tmp_st0[r0:r1, :] = jnp.where(col32 < jnp.int32(4), v03, v47)
    st0_out_ref[0:8, 0:128] = jnp.swapaxes(tmp_st0[0:128, :], 0, 1)[0:8, :]
    st0_out_ref[0:8, 128:256] = jnp.swapaxes(tmp_st0[128:256, :], 0, 1)[0:8, :]


def _store_masked_kv_4g(
    src_buf: Any,
    vec_ref: Any,
    bias_off: int,
    dst_ref: Any,
    dst_idx: Any,
) -> None:
    """Add `cand_kv_b` and zero `local_col >= 39` while storing `[256, 256]` -> `kv_4g`."""
    col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    loc32 = jnp.where(col32 < jnp.int32(64), col32, col32 - jnp.int32(64))
    m_fix = loc32 < jnp.int32(EPS_FIXED)
    for c0 in (0, 128):
        c1 = c0 + 128
        for r0 in range(0, 256, 32):
            r1 = r0 + 32
            v = src_buf[r0:r1, c0:c1] + vec_ref[bias_off + r0 : bias_off + r1, :]
            dst_ref[dst_idx, r0:r1, c0:c1] = jnp.where(m_fix, v, jnp.float32(0.0))


def _store_masked_tile_proj_4g(
    src_buf: Any,
    dst_ref: Any,
    dst_idx: Any,
) -> None:
    """Zero outside `5 <= local_col < 39` while storing `[256, 256]` -> `tile_proj_4g`."""
    col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    loc32 = jnp.where(col32 < jnp.int32(64), col32, col32 - jnp.int32(64))
    m_tile = (loc32 >= jnp.int32(5)) & (loc32 < jnp.int32(EPS_FIXED))
    for c0 in (0, 128):
        c1 = c0 + 128
        for r0 in range(0, 256, 32):
            r1 = r0 + 32
            dst_ref[dst_idx, r0:r1, c0:c1] = jnp.where(
                m_tile, src_buf[r0:r1, c0:c1], jnp.float32(0.0)
            )


def _eps_encoder1_short_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    final_gain: jax.Array,
    cand_kv_w: jax.Array,
    cand_kv_b: jax.Array,
    cand_tile_entry_w: jax.Array,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full fused `encoder1` (`Q=39, S<=128`) + `finalNorm + cand_kv + tile_proj + st0`."""
    b_pad = int(h_in_t.shape[0])
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    # b_pad is multiple of 8 -> n_sp4 = b_pad // 4 is ALWAYS even -> n_oct = b_pad // 8 >= 1.
    n_sp4 = b_pad // 4
    n_oct = b_pad // 8
    eff_oct = 1
    n_tiles = n_oct

    h_oct = h_in_t.reshape(n_oct, 2, 4, EPS_HIDDEN, 128)
    attr_oct = attr_16.reshape(n_oct, 2, 4, 16, 128)

    w_q_t = qkv_w[:, :128].astype(jnp.float32).T * jnp.float32(0.25)  # [128, 256]
    w_kv_t = qkv_w[:, 128:].astype(jnp.float32).T  # [256, 256]
    w_out_t = out_w.astype(jnp.float32).T
    w_up_t = up_w.astype(jnp.float32).T
    w_down_t = down_w.astype(jnp.float32).T
    w_ckv_t = cand_kv_w.astype(jnp.float32).T  # [256, 256]
    w_tile_t = cand_tile_entry_w.astype(jnp.float32).T  # [256, 256]
    vec_t = _pack_enc_vec_t(
        attn_norm,
        qkv_b,
        out_b,
        ffn_norm,
        up_b,
        down_b,
        final_gain=final_gain,
        cand_kv_b=cand_kv_b,
    )
    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        h_ref,
        attr_ref,
        w_q_ref,
        w_kv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        w_ckv_ref,
        w_tile_ref,
        vec_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        kv_4g_out_ref,
        tile_proj_out_ref,
        st0_out_ref,
        h_q_a,
        x_a,
        o_a,
        mid_a,
        h_q_b,
        x_b,
        o_b,
        mid_b,
        kv_01_buf,
        kv_23_buf,
        q_4g_buf,
        aq_buf,
        tmp_st0,
        uq_buf,
        eq_buf,
        k_mat_a,
        q_mat_a,
        s_buf_a,
        p_buf_a,
        v_mat_a,
        o_buf_a,
        k_mat_b,
        q_mat_b,
        s_buf_b,
        p_buf_b,
        v_mat_b,
        o_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = gemm_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)
        z16_128 = jnp.zeros((16, 128), dtype=jnp.float32)
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        local_q1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))
        sh8 = jnp.maximum(iota_c8 - jnp.int32(64), jnp.int32(0))
        loc8 = jnp.where(iota_c8 < jnp.int32(64), iota_c8, iota_c8 - jnp.int32(64))

        uq_buf[40:128, 0:128] = jnp.zeros((88, 128), dtype=jnp.float32)
        uq_buf[40:128, 128:256] = jnp.zeros((88, 128), dtype=jnp.float32)
        for km, qm, vm, pb in (
            (k_mat_a, q_mat_a, v_mat_a, p_buf_a),
            (k_mat_b, q_mat_b, v_mat_b, p_buf_b),
        ):
            for r0, c_zero in (
                (0, 128),
                (64, 128),
                (128, 0),
                (192, 0),
                (256, 128),
                (320, 128),
                (384, 0),
                (448, 0),
            ):
                km[r0 : r0 + 64, c_zero : c_zero + 128] = z64_128
            for r0 in (0, 64, 128, 192):
                qm[r0 : r0 + 64, 128:256] = z64_128
            for r0 in (256, 320, 384, 448):
                qm[r0 : r0 + 64, 0:128] = z64_128
            for r0, c_zero in (
                (0, 128),
                (16, 128),
                (32, 0),
                (48, 0),
                (64, 128),
                (80, 128),
                (96, 0),
                (112, 0),
            ):
                vm[r0 : r0 + 16, c_zero : c_zero + 128] = z16_128
            if s8 < 128:
                zt = jnp.zeros((128 - s8, 128), dtype=jnp.float32)
                pb[s8:128, 0:128] = zt
                pb[s8:128, 128:256] = zt
                pb[128 + s8 : 256, 0:128] = zt
                pb[128 + s8 : 256, 128:256] = zt

        def _prep_and_attn_4g(sp_slot: int, h_q_dst: Any, o_dst: Any) -> None:
            # 1. Dual-MXU RMSNorm + KV over 4 games (0..1 in x_a -> kv_01, 2..3 in x_b -> kv_23).
            x_a[:, 0:128] = h_ref[0, sp_slot, 0, :, :]
            x_a[:, 128:256] = h_ref[0, sp_slot, 1, :, :]
            x_b[:, 0:128] = h_ref[0, sp_slot, 2, :, :]
            x_b[:, 128:256] = h_ref[0, sp_slot, 3, :, :]

            # Save residual fixed-39 columns into h_q_dst BEFORE RMSNorm overwrites x_a/x_b!
            _pack_pair_64_vmem(x_a, x_a, h_q_dst, 0, src_a_c0=0, src_b_c0=128)
            _pack_pair_64_vmem(x_b, x_b, h_q_dst, 128, src_a_c0=0, src_b_c0=128)

            _rmsnorm_256_vmem(x_a, x_a, vec_ref, _EOFF_ATTN_NORM, 256)
            kv_01_buf[...] = _gemm_pallas(
                w_kv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _rmsnorm_256_vmem(x_b, x_b, vec_ref, _EOFF_ATTN_NORM, 256)
            kv_23_buf[...] = _gemm_pallas(
                w_kv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(kv_01_buf, vec_ref, _EOFF_KV_B, 256, 256)
            _add_bias_2d_vmem(kv_23_buf, vec_ref, _EOFF_KV_B, 256, 256)

            # Pack normalized fixed-39 columns of 4 games into mid_a[0:256, 0:256] -> Q_4g.
            _pack_pair_64_vmem(x_a, x_a, mid_a, 0, src_a_c0=0, src_b_c0=128)
            _pack_pair_64_vmem(x_b, x_b, mid_a, 128, src_a_c0=0, src_b_c0=128)
            q_4g_buf[...] = _gemm_pallas(
                w_q_ref[...], mid_a[0:256, :], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(q_4g_buf, vec_ref, _EOFF_Q_B, 128, 256)

            # Pack attr_q [16, 256] directly in VMEM (zero attr_q_sp HBM tensor!).
            for c0_aq, g_ev, g_od in ((0, 0, 1), (128, 2, 3)):
                for r0 in (0, 8):
                    a_ev = attr_ref[0, sp_slot, g_ev, r0 : r0 + 8, :]
                    a_od = _vperm_axis1(attr_ref[0, sp_slot, g_od, r0 : r0 + 8, :], sh8)
                    aq = jnp.where(iota_c8 < jnp.int32(64), a_ev, a_od)
                    aq_buf[r0 : r0 + 8, c0_aq : c0_aq + 128] = jnp.where(
                        loc8 < jnp.int32(EPS_FIXED), aq, jnp.int32(0)
                    )

            # 2. SOL-P7 4g Dual-MXU Attention core.
            aq0_l = aq_buf[0:8, 0:128]
            aq1_l = aq_buf[8:16, 0:128]
            aq0_r = aq_buf[0:8, 128:256]
            aq1_r = aq_buf[8:16, 128:256]
            uq_buf[0:40, 0:128] = _build_u40_chunk(aq0_l[0:1, :], aq0_l[1:2, :])
            uq_buf[0:40, 128:256] = _build_u40_chunk(aq0_r[0:1, :], aq0_r[1:2, :])
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

            qe_l = _build_q_extra8(aq0_l, local_q1, EPS_FIXED)
            qe_r = _build_q_extra8(aq0_r, local_q1, EPS_FIXED)
            qe_g0 = jnp.where(iota_c8 < jnp.int32(64), qe_l, jnp.float32(0.0))
            qe_g1 = jnp.where(iota_c8 >= jnp.int32(64), qe_l, jnp.float32(0.0))
            qe_g2 = jnp.where(iota_c8 < jnp.int32(64), qe_r, jnp.float32(0.0))
            qe_g3 = jnp.where(iota_c8 >= jnp.int32(64), qe_r, jnp.float32(0.0))
            for qm in (q_mat_a, q_mat_b):
                qm[56:64, 0:128] = qe_g0
                qm[120:128, 0:128] = qe_g1
                qm[184:192, 0:128] = qe_g0
                qm[248:256, 0:128] = qe_g1
                qm[312:320, 128:256] = qe_g2
                qm[376:384, 128:256] = qe_g3
                qm[440:448, 128:256] = qe_g2
                qm[504:512, 128:256] = qe_g3

            ph_list: list[jax.Array] = []
            age_list: list[jax.Array] = []
            ak1_list: list[jax.Array] = []
            for gi, r_h0, r_h1 in ((0, 0, 128), (1, 64, 192), (2, 256, 384), (3, 320, 448)):
                ab0 = attr_ref[0, sp_slot, gi, 0:8, :]
                ab1 = attr_ref[0, sp_slot, gi, 8:16, :]
                ak1_list.append(ab1)
                uk = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                for km in (k_mat_a, k_mat_b):
                    km[r_h0 + 16 : r_h0 + 56, 0:128] = uk
                    km[r_h1 + 16 : r_h1 + 56, 128:256] = uk
                ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
                age_g = ab0[7:8, :] - ab0[2:3, :]
                age_bin_g = (
                    (age_g >= 5).astype(jnp.int32)
                    + (age_g >= 9).astype(jnp.int32)
                    + (age_g >= 17).astype(jnp.int32)
                )
                ph_list.append(ph_g)
                age_list.append(age_bin_g)

            for slot_i, (g_lo, g_hi, aq0_pair) in enumerate(((0, 1, aq0_l), (2, 3, aq0_r))):
                ab0_lo = attr_ref[0, sp_slot, g_lo, 0:8, :]
                ab0_hi = attr_ref[0, sp_slot, g_hi, 0:8, :]
                for k0, k1 in k_strips:
                    kr = k1 - k0
                    iota_k = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                    kv_lo = _broadcast_col_from_row(ab0_lo[6:7, :])[k0:k1, :]
                    kv_hi = _broadcast_col_from_row(ab0_hi[6:7, :])[k0:k1, :]
                    kv_col_buf[slot_i, k0:k1, :] = jnp.where(iota_k < jnp.int32(64), kv_lo, kv_hi)
                    if has_events and k1 > EPS_FIXED:
                        ek0 = k0 - 32
                        ek1 = k1 - 32
                        ak2_pair = jnp.where(
                            iota_k < jnp.int32(64),
                            _broadcast_col_from_row(ab0_lo[2:3, :])[k0:k1, :],
                            _broadcast_col_from_row(ab0_hi[2:3, :])[k0:k1, :],
                        )
                        ph_pair = jnp.where(
                            iota_k < jnp.int32(64),
                            _broadcast_col_from_row(ph_list[g_lo])[k0:k1, :],
                            _broadcast_col_from_row(ph_list[g_hi])[k0:k1, :],
                        )
                        qloc_2d = jnp.where(iota_k < jnp.int32(64), iota_k, iota_k - jnp.int32(64))
                        d4i, _ = _compute_ev_d4x_strip(
                            ak2_pair,
                            ph_pair,
                            None,
                            aq0_pair,
                            qloc_2d,
                            k0,
                            EPS_FIXED,
                            s_len,
                            False,
                        )
                        d4x_idx_buf[slot_i, ek0:ek1, :] = d4i

            def _k_slice(gi: int, h: int) -> jax.Array:
                r0 = h * 16
                if gi == 0:
                    return kv_01_buf[r0 : r0 + 16, 0:128]
                if gi == 1:
                    return kv_01_buf[r0 : r0 + 16, 128:256]
                if gi == 2:
                    return kv_23_buf[r0 : r0 + 16, 0:128]
                return kv_23_buf[r0 : r0 + 16, 128:256]

            def _v_slice(gi: int, h: int) -> jax.Array:
                r0 = 128 + h * 16
                if gi == 0:
                    return kv_01_buf[r0 : r0 + 16, 0:128]
                if gi == 1:
                    return kv_01_buf[r0 : r0 + 16, 128:256]
                if gi == 2:
                    return kv_23_buf[r0 : r0 + 16, 0:128]
                return kv_23_buf[r0 : r0 + 16, 128:256]

            def _fill_kq(km: Any, qm: Any, h0: int, h1: int) -> None:
                for h, r_g0, r_g1, r_g2, r_g3, c_k in (
                    (h0, 0, 64, 256, 320, 0),
                    (h1, 128, 192, 384, 448, 128),
                ):
                    ql = q_4g_buf[h * 16 : (h + 1) * 16, 0:128]
                    qr = q_4g_buf[h * 16 : (h + 1) * 16, 128:256]
                    eq_l = eq_buf[h * 40 : (h + 1) * 40, 0:128]
                    eq_r = eq_buf[h * 40 : (h + 1) * 40, 128:256]
                    qm[r_g0 : r_g0 + 16, 0:128] = jnp.where(
                        iota_c16 < jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    qm[r_g0 + 16 : r_g0 + 56, 0:128] = jnp.where(
                        iota_c40 < jnp.int32(64), eq_l, jnp.float32(0.0)
                    )
                    qm[r_g1 : r_g1 + 16, 0:128] = jnp.where(
                        iota_c16 >= jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    qm[r_g1 + 16 : r_g1 + 56, 0:128] = jnp.where(
                        iota_c40 >= jnp.int32(64), eq_l, jnp.float32(0.0)
                    )
                    qm[r_g2 : r_g2 + 16, 128:256] = jnp.where(
                        iota_c16 < jnp.int32(64), qr, jnp.float32(0.0)
                    )
                    qm[r_g2 + 16 : r_g2 + 56, 128:256] = jnp.where(
                        iota_c40 < jnp.int32(64), eq_r, jnp.float32(0.0)
                    )
                    qm[r_g3 : r_g3 + 16, 128:256] = jnp.where(
                        iota_c16 >= jnp.int32(64), qr, jnp.float32(0.0)
                    )
                    qm[r_g3 + 16 : r_g3 + 56, 128:256] = jnp.where(
                        iota_c40 >= jnp.int32(64), eq_r, jnp.float32(0.0)
                    )
                    for gi, r_base in ((0, r_g0), (1, r_g1), (2, r_g2), (3, r_g3)):
                        km[r_base : r_base + 16, c_k : c_k + 128] = _k_slice(gi, h)
                        km[r_base + 56 : r_base + 64, c_k : c_k + 128] = _build_k_extra8(
                            ak1_list[gi],
                            ph_list[gi],
                            age_list[gi],
                            0,
                            s_len,
                            has_events,
                            rt_ref,
                            h,
                        )

            def _run_softmax_and_v(sb: Any, pb: Any, vm: Any, h0: int, h1: int) -> None:
                for h_off, h in ((0, h0), (128, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    sb_l = _build_seat_bias_8(aq0_l, aq1_l, local_q1, EPS_FIXED, False, rt_ref, h)
                    sb_r = _build_seat_bias_8(aq0_r, aq1_r, local_q1, EPS_FIXED, False, rt_ref, h)
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        0,
                        kv_col_buf,
                        0,
                        t56_h,
                        sb_l,
                        d4x_idx_buf,
                        ev_idx_buf,
                        0,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=False,
                        use_exact_softmax=use_exact,
                    )
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        128,
                        kv_col_buf,
                        1,
                        t56_h,
                        sb_r,
                        d4x_idx_buf,
                        ev_idx_buf,
                        1,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=False,
                        use_exact_softmax=use_exact,
                    )
                vm[0:16, 0:128] = _v_slice(0, h0)
                vm[16:32, 0:128] = _v_slice(1, h0)
                vm[32:48, 128:256] = _v_slice(0, h1)
                vm[48:64, 128:256] = _v_slice(1, h1)
                vm[64:80, 0:128] = _v_slice(2, h0)
                vm[80:96, 0:128] = _v_slice(3, h0)
                vm[96:112, 128:256] = _v_slice(2, h1)
                vm[112:128, 128:256] = _v_slice(3, h1)

            def _store_o(ob: Any, h0: int, h1: int) -> None:
                o_dst[h0 * 16 : (h0 + 1) * 16, 0:128] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[0:16, 0:128], ob[16:32, 0:128]
                )
                o_dst[h1 * 16 : (h1 + 1) * 16, 0:128] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[32:48, 0:128], ob[48:64, 0:128]
                )
                o_dst[h0 * 16 : (h0 + 1) * 16, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[64:80, 128:256], ob[80:96, 128:256]
                )
                o_dst[h1 * 16 : (h1 + 1) * 16, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[96:112, 128:256], ob[112:128, 128:256]
                )

            for ha0, ha1, hb0, hb1 in ((0, 1, 2, 3), (4, 5, 6, 7)):
                _fill_kq(k_mat_a, q_mat_a, ha0, ha1)
                _fill_kq(k_mat_b, q_mat_b, hb0, hb1)
                s_buf_a[...] = lax.dot_general(
                    k_mat_a[...],
                    q_mat_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_mat_b[...],
                    q_mat_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                _run_softmax_and_v(s_buf_a, p_buf_a, v_mat_a, ha0, ha1)
                _run_softmax_and_v(s_buf_b, p_buf_b, v_mat_b, hb0, hb1)
                o_buf_a[...] = lax.dot_general(
                    v_mat_a[...],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                o_buf_b[...] = lax.dot_general(
                    v_mat_b[...],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                _store_o(o_buf_a, ha0, ha1)
                _store_o(o_buf_b, hb0, hb1)

        # Process 2x 4g super-tiles (8 games) -> Dual-MXU Out+FFN+FinalNorm+CandKV+TileProj+st0!
        _prep_and_attn_4g(0, h_q_a, o_a)
        _prep_and_attn_4g(1, h_q_b, o_b)

        _ffn_out_epilogue_dual(
            o_a,
            h_q_a,
            x_a,
            mid_a,
            o_b,
            h_q_b,
            x_b,
            mid_b,
            w_out_ref,
            w_up_ref,
            w_down_ref,
            vec_ref,
            off_out_b=_EOFF_OUT_B,
            off_ffn_norm=_EOFF_FFN_NORM,
            off_up_b=_EOFF_UP_B,
            off_down_b=_EOFF_DOWN_B,
            n_cols=256,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
        )

        # Fused finalNorm -> states_4g (in x_a, x_b) -> st0 + cand_kv + tile_states_proj!
        _rmsnorm_256_vmem(h_q_a, x_a, vec_ref, _EOFF_FINAL_GAIN, 256)
        _rmsnorm_256_vmem(h_q_b, x_b, vec_ref, _EOFF_FINAL_GAIN, 256)
        _extract_8g_st0(x_a, x_b, tmp_st0, st0_out_ref)

        h_q_a[...] = _gemm_pallas(w_ckv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        h_q_b[...] = _gemm_pallas(w_ckv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_kv_4g(h_q_a, vec_ref, _EOFF_CAND_KV_B, kv_4g_out_ref, 0)
        h_q_a[...] = _gemm_pallas(w_tile_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_kv_4g(h_q_b, vec_ref, _EOFF_CAND_KV_B, kv_4g_out_ref, 1)
        h_q_b[...] = _gemm_pallas(w_tile_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_tile_proj_4g(h_q_a, tile_proj_out_ref, 0)
        _store_masked_tile_proj_4g(h_q_b, tile_proj_out_ref, 1)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_q_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_q_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # kv_01_buf
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # kv_23_buf
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # q_4g_buf
        pltpu.VMEM((16, 256), jnp.int32),  # aq_buf
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # tmp_st0
        pltpu.VMEM((128, 256), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 256), jnp.float32),  # eq_buf
        pltpu.VMEM((512, 256), jnp.float32),  # k_mat_a
        pltpu.VMEM((512, 256), jnp.float32),  # q_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_a
        pltpu.VMEM((128, 256), jnp.float32),  # v_mat_a
        pltpu.VMEM((128, 256), jnp.float32),  # o_buf_a
        pltpu.VMEM((512, 256), jnp.float32),  # k_mat_b
        pltpu.VMEM((512, 256), jnp.float32),  # q_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_b
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_b
        pltpu.VMEM((128, 256), jnp.float32),  # v_mat_b
        pltpu.VMEM((128, 256), jnp.float32),  # o_buf_b
        pltpu.VMEM((2, s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    kv_4g_out, tile_proj_out, st0_out = pl.pallas_call(
        _kernel,
        name=f"eps_enc1_fused_s{s_len}_eo{eff_oct}",
        out_shape=(
            jax.ShapeDtypeStruct((n_sp4, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((n_sp4, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, EPS_HIDDEN), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((1, 2, 4, EPS_HIDDEN, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((1, 2, 4, 16, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((EPS_ATTN_DIM, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((2, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((2, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((8, EPS_HIDDEN), lambda i: (i, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        h_oct,
        attr_oct,
        w_q_t,
        w_kv_t,
        w_out_t,
        w_up_t,
        w_down_t,
        w_ckv_t,
        w_tile_t,
        vec_t,
        m40_all,
        t56_tbl,
        rt_smem,
    )
    return kv_4g_out, tile_proj_out, st0_out


def _eps_encoder1_long_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    final_gain: jax.Array,
    cand_kv_w: jax.Array,
    cand_kv_b: jax.Array,
    cand_tile_entry_w: jax.Array,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full fused `encoder1` (`Q=39, 128<S<=256`, e.g. `S=151`) + `finalNorm+cand_kv+tile_proj`."""
    b_pad = int(h_in_t.shape[0])
    s128 = 256
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    k_strips = _make_k_strips(s8)

    n_sp4 = b_pad // 4
    n_oct = b_pad // 8
    h_oct = h_in_t.reshape(n_oct, 2, 2, 2, EPS_HIDDEN, s128)
    attr_oct = attr_16.reshape(n_oct, 2, 2, 2, 16, s128)

    w_q_t = qkv_w[:, :128].astype(jnp.float32).T * jnp.float32(0.25)
    w_kv_t = qkv_w[:, 128:].astype(jnp.float32).T
    w_out_t = out_w.astype(jnp.float32).T
    w_up_t = up_w.astype(jnp.float32).T
    w_down_t = down_w.astype(jnp.float32).T
    w_ckv_t = cand_kv_w.astype(jnp.float32).T
    w_tile_t = cand_tile_entry_w.astype(jnp.float32).T
    vec_t = _pack_enc_vec_t(
        attn_norm,
        qkv_b,
        out_b,
        ffn_norm,
        up_b,
        down_b,
        final_gain=final_gain,
        cand_kv_b=cand_kv_b,
    )
    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        h_ref,
        attr_ref,
        w_q_ref,
        w_kv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        w_ckv_ref,
        w_tile_ref,
        vec_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        kv_4g_out_ref,
        tile_proj_out_ref,
        st0_out_ref,
        h_q_a,
        x_a,
        o_a,
        mid_a,
        h_q_b,
        x_b,
        o_b,
        mid_b,
        kv_g0_buf,
        kv_g1_buf,
        q_2g_buf,
        xq_2g_buf,
        aq_buf,
        tmp_st0,
        uq_buf,
        eq_buf,
        k_mat_a,
        q_mat_a,
        s_buf_a,
        p_buf_a,
        v_mat_a,
        o_buf_a,
        k_mat_b,
        q_mat_b,
        s_buf_b,
        p_buf_b,
        v_mat_b,
        o_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = gemm_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        local_q1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))
        sh8 = jnp.maximum(iota_c8 - jnp.int32(64), jnp.int32(0))
        loc8 = jnp.where(iota_c8 < jnp.int32(64), iota_c8, iota_c8 - jnp.int32(64))

        uq_buf[40:128, :] = jnp.zeros((88, 128), dtype=jnp.float32)
        if s8 < s128:
            zt = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            p_buf_a[s8:s128, :] = zt
            p_buf_b[s8:s128, :] = zt

        def _prep_and_attn_2g(
            sp4_i: int, half_i: int, h_q_dst: Any, o_dst: Any, dst_c0: int
        ) -> None:
            x_a[...] = h_ref[0, sp4_i, half_i, 0, :, :]
            x_b[...] = h_ref[0, sp4_i, half_i, 1, :, :]
            _pack_pair_64_vmem(x_a, x_b, h_q_dst, dst_c0, src_a_c0=0, src_b_c0=0)

            _rmsnorm_256_vmem(x_a, x_a, vec_ref, _EOFF_ATTN_NORM, 256)
            kv_g0_buf[...] = _gemm_pallas(
                w_kv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _rmsnorm_256_vmem(x_b, x_b, vec_ref, _EOFF_ATTN_NORM, 256)
            kv_g1_buf[...] = _gemm_pallas(
                w_kv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(kv_g0_buf, vec_ref, _EOFF_KV_B, 256, 256)
            _add_bias_2d_vmem(kv_g1_buf, vec_ref, _EOFF_KV_B, 256, 256)

            _pack_pair_64_vmem(x_a, x_b, xq_2g_buf, 0, src_a_c0=0, src_b_c0=0)
            q_2g_buf[...] = _gemm_pallas(
                w_q_ref[...], xq_2g_buf[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(q_2g_buf, vec_ref, _EOFF_Q_B, 128, 128)

            for r0 in (0, 8):
                a_ev = attr_ref[0, sp4_i, half_i, 0, r0 : r0 + 8, 0:128]
                a_od = _vperm_axis1(attr_ref[0, sp4_i, half_i, 1, r0 : r0 + 8, 0:128], sh8)
                aq = jnp.where(iota_c8 < jnp.int32(64), a_ev, a_od)
                aq_buf[r0 : r0 + 8, :] = jnp.where(loc8 < jnp.int32(EPS_FIXED), aq, jnp.int32(0))

            aq0 = aq_buf[0:8, :]
            aq1 = aq_buf[8:16, :]
            uq_buf[0:40, :] = _build_u40_chunk(aq0[0:1, :], aq0[1:2, :])
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

            qe = _build_q_extra8(aq0, local_q1, EPS_FIXED)
            qe_g0 = jnp.where(iota_c8 < jnp.int32(64), qe, jnp.float32(0.0))
            qe_g1 = jnp.where(iota_c8 >= jnp.int32(64), qe, jnp.float32(0.0))
            for qm in (q_mat_a, q_mat_b):
                qm[56:64, :] = qe_g0
                qm[120:128, :] = qe_g1

            ph_chunks: list[list[jax.Array]] = [[], []]
            age_chunks: list[list[jax.Array]] = [[], []]
            ak1_chunks: list[list[jax.Array]] = [[], []]
            for gi, r_k in ((0, 0), (1, 64)):
                for sc in (0, 1):
                    c0 = sc * 128
                    c1 = c0 + 128
                    ab0 = attr_ref[0, sp4_i, half_i, gi, 0:8, c0:c1]
                    ab1 = attr_ref[0, sp4_i, half_i, gi, 8:16, c0:c1]
                    ak1_chunks[gi].append(ab1)
                    uk = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                    k_mat_a[r_k + 16 : r_k + 56, c0:c1] = uk
                    k_mat_b[r_k + 16 : r_k + 56, c0:c1] = uk
                    ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
                    age_g = ab0[7:8, :] - ab0[2:3, :]
                    age_bin_g = (
                        (age_g >= 5).astype(jnp.int32)
                        + (age_g >= 9).astype(jnp.int32)
                        + (age_g >= 17).astype(jnp.int32)
                    )
                    ph_chunks[gi].append(ph_g)
                    age_chunks[gi].append(age_bin_g)

            for k0, k1 in k_strips:
                sc = k0 // 128
                c0 = sc * 128
                c1 = c0 + 128
                r_lo = k0 - c0
                r_hi = k1 - c0
                kr = k1 - k0
                ab0_0 = attr_ref[0, sp4_i, half_i, 0, 0:8, c0:c1]
                ab0_1 = attr_ref[0, sp4_i, half_i, 1, 0:8, c0:c1]
                iota_k = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                kv_col_buf[k0:k1, :] = jnp.where(
                    iota_k < jnp.int32(64),
                    _broadcast_col_from_row(ab0_0[6:7, :])[r_lo:r_hi, :],
                    _broadcast_col_from_row(ab0_1[6:7, :])[r_lo:r_hi, :],
                )
                if k1 > EPS_FIXED:
                    ek0 = k0 - 32
                    ek1 = k1 - 32
                    ak2_pair = jnp.where(
                        iota_k < jnp.int32(64),
                        _broadcast_col_from_row(ab0_0[2:3, :])[r_lo:r_hi, :],
                        _broadcast_col_from_row(ab0_1[2:3, :])[r_lo:r_hi, :],
                    )
                    ph_pair = jnp.where(
                        iota_k < jnp.int32(64),
                        _broadcast_col_from_row(ph_chunks[0][sc])[r_lo:r_hi, :],
                        _broadcast_col_from_row(ph_chunks[1][sc])[r_lo:r_hi, :],
                    )
                    qloc_2d = jnp.where(iota_k < jnp.int32(64), iota_k, iota_k - jnp.int32(64))
                    d4i, _ = _compute_ev_d4x_strip(
                        ak2_pair, ph_pair, None, aq0, qloc_2d, k0, EPS_FIXED, s_len, False
                    )
                    d4x_idx_buf[ek0:ek1, :] = d4i

            def _fill_kq(km: Any, qm: Any, h: int) -> None:
                qh = q_2g_buf[h * 16 : (h + 1) * 16, :]
                eqh = eq_buf[h * 40 : (h + 1) * 40, :]
                qm[0:16, :] = jnp.where(iota_c16 < jnp.int32(64), qh, jnp.float32(0.0))
                qm[16:56, :] = jnp.where(iota_c40 < jnp.int32(64), eqh, jnp.float32(0.0))
                qm[64:80, :] = jnp.where(iota_c16 >= jnp.int32(64), qh, jnp.float32(0.0))
                qm[80:120, :] = jnp.where(iota_c40 >= jnp.int32(64), eqh, jnp.float32(0.0))
                km[0:16, :] = kv_g0_buf[h * 16 : (h + 1) * 16, :]
                km[64:80, :] = kv_g1_buf[h * 16 : (h + 1) * 16, :]
                for gi, r_k in ((0, 0), (1, 64)):
                    for sc in (0, 1):
                        c0 = sc * 128
                        c1 = c0 + 128
                        km[r_k + 56 : r_k + 64, c0:c1] = _build_k_extra8(
                            ak1_chunks[gi][sc],
                            ph_chunks[gi][sc],
                            age_chunks[gi][sc],
                            c0,
                            s_len,
                            True,
                            rt_ref,
                            h,
                        )

            for h0, h1 in ((0, 1), (2, 3), (4, 5), (6, 7)):
                _fill_kq(k_mat_a, q_mat_a, h0)
                _fill_kq(k_mat_b, q_mat_b, h1)
                s_buf_a[...] = lax.dot_general(
                    k_mat_a[...],
                    q_mat_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_mat_b[...],
                    q_mat_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                for sb, pb, vm, h in (
                    (s_buf_a, p_buf_a, v_mat_a, h0),
                    (s_buf_b, p_buf_b, v_mat_b, h1),
                ):
                    t56_h = t56_all[h : h + 1, :]
                    seat8 = _build_seat_bias_8(aq0, aq1, local_q1, EPS_FIXED, False, rt_ref, h)
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        0,
                        0,
                        kv_col_buf,
                        None,
                        t56_h,
                        seat8,
                        d4x_idx_buf,
                        ev_idx_buf,
                        None,
                        0,
                        k_strips,
                        has_events=True,
                        has_ev_q=False,
                        use_exact_softmax=use_exact,
                    )
                    vm[0:16, :] = kv_g0_buf[128 + h * 16 : 128 + (h + 1) * 16, :]
                    vm[16:32, :] = kv_g1_buf[128 + h * 16 : 128 + (h + 1) * 16, :]
                o_buf_a[...] = lax.dot_general(
                    v_mat_a[...],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                o_buf_b[...] = lax.dot_general(
                    v_mat_b[...],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                o_dst[h0 * 16 : (h0 + 1) * 16, dst_c0 : dst_c0 + 128] = jnp.where(
                    iota_c16 < jnp.int32(64), o_buf_a[0:16, :], o_buf_a[16:32, :]
                )
                o_dst[h1 * 16 : (h1 + 1) * 16, dst_c0 : dst_c0 + 128] = jnp.where(
                    iota_c16 < jnp.int32(64), o_buf_b[0:16, :], o_buf_b[16:32, :]
                )

        # Build two 4-game blocks (8 games total) -> Dual-MXU Out+FFN+FinalNorm+CandKV+TileProj+st0.
        _prep_and_attn_2g(0, 0, h_q_a, o_a, 0)
        _prep_and_attn_2g(0, 1, h_q_a, o_a, 128)
        _prep_and_attn_2g(1, 0, h_q_b, o_b, 0)
        _prep_and_attn_2g(1, 1, h_q_b, o_b, 128)

        _ffn_out_epilogue_dual(
            o_a,
            h_q_a,
            x_a,
            mid_a,
            o_b,
            h_q_b,
            x_b,
            mid_b,
            w_out_ref,
            w_up_ref,
            w_down_ref,
            vec_ref,
            off_out_b=_EOFF_OUT_B,
            off_ffn_norm=_EOFF_FFN_NORM,
            off_up_b=_EOFF_UP_B,
            off_down_b=_EOFF_DOWN_B,
            n_cols=256,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
        )
        _rmsnorm_256_vmem(h_q_a, x_a, vec_ref, _EOFF_FINAL_GAIN, 256)
        _rmsnorm_256_vmem(h_q_b, x_b, vec_ref, _EOFF_FINAL_GAIN, 256)
        _extract_8g_st0(x_a, x_b, tmp_st0, st0_out_ref)

        h_q_a[...] = _gemm_pallas(w_ckv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        h_q_b[...] = _gemm_pallas(w_ckv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_kv_4g(h_q_a, vec_ref, _EOFF_CAND_KV_B, kv_4g_out_ref, 0)
        h_q_a[...] = _gemm_pallas(w_tile_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_kv_4g(h_q_b, vec_ref, _EOFF_CAND_KV_B, kv_4g_out_ref, 1)
        h_q_b[...] = _gemm_pallas(w_tile_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_tile_proj_4g(h_q_a, tile_proj_out_ref, 0)
        _store_masked_tile_proj_4g(h_q_b, tile_proj_out_ref, 1)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_q_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_q_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((EPS_HIDDEN, s128), jnp.float32),  # kv_g0_buf
        pltpu.VMEM((EPS_HIDDEN, s128), jnp.float32),  # kv_g1_buf
        pltpu.VMEM((EPS_ATTN_DIM, 128), jnp.float32),  # q_2g_buf
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # xq_2g_buf
        pltpu.VMEM((16, 128), jnp.int32),  # aq_buf
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # tmp_st0
        pltpu.VMEM((128, 128), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 128), jnp.float32),  # eq_buf
        pltpu.VMEM((128, s128), jnp.float32),  # k_mat_a
        pltpu.VMEM((128, 128), jnp.float32),  # q_mat_a
        pltpu.VMEM((s128, 128), jnp.float32),  # s_buf_a
        pltpu.VMEM((s128, 128), jnp.float32),  # p_buf_a
        pltpu.VMEM((32, s128), jnp.float32),  # v_mat_a
        pltpu.VMEM((32, 128), jnp.float32),  # o_buf_a
        pltpu.VMEM((128, s128), jnp.float32),  # k_mat_b
        pltpu.VMEM((128, 128), jnp.float32),  # q_mat_b
        pltpu.VMEM((s128, 128), jnp.float32),  # s_buf_b
        pltpu.VMEM((s128, 128), jnp.float32),  # p_buf_b
        pltpu.VMEM((32, s128), jnp.float32),  # v_mat_b
        pltpu.VMEM((32, 128), jnp.float32),  # o_buf_b
        pltpu.VMEM((s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    kv_4g_out, tile_proj_out, st0_out = pl.pallas_call(
        _kernel,
        name=f"eps_enc1_long_s{s_len}",
        out_shape=(
            jax.ShapeDtypeStruct((n_sp4, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((n_sp4, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, EPS_HIDDEN), jnp.float32),
        ),
        grid=(n_oct,),
        in_specs=[
            pl.BlockSpec((1, 2, 2, 2, EPS_HIDDEN, s128), lambda i: (i, 0, 0, 0, 0, 0)),
            pl.BlockSpec((1, 2, 2, 2, 16, s128), lambda i: (i, 0, 0, 0, 0, 0)),
            pl.BlockSpec((EPS_ATTN_DIM, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((2, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((2, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((8, EPS_HIDDEN), lambda i: (i, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        h_oct,
        attr_oct,
        w_q_t,
        w_kv_t,
        w_out_t,
        w_up_t,
        w_down_t,
        w_ckv_t,
        w_tile_t,
        vec_t,
        m40_all,
        t56_tbl,
        rt_smem,
    )
    return kv_4g_out, tile_proj_out, st0_out


def eps_encoder1_fused_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    final_gain: jax.Array,
    cand_kv_w: jax.Array,
    cand_kv_b: jax.Array,
    cand_tile_entry_w: jax.Array,
    use_bf16: bool = False,
    gemm_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full fused `encoder1` (`Q=39`) + `finalNorm + cand_kv + tile_proj + st0` (0 `states` HBM)."""
    if s_len <= 128:
        return _eps_encoder1_short_pallas(
            h_in_t,
            attr_16,
            s_len,
            attn_norm=attn_norm,
            qkv_w=qkv_w,
            qkv_b=qkv_b,
            rel_table=rel_table,
            out_w=out_w,
            out_b=out_b,
            ffn_norm=ffn_norm,
            up_w=up_w,
            up_b=up_b,
            down_w=down_w,
            down_b=down_b,
            final_gain=final_gain,
            cand_kv_w=cand_kv_w,
            cand_kv_b=cand_kv_b,
            cand_tile_entry_w=cand_tile_entry_w,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
    return _eps_encoder1_long_pallas(
        h_in_t,
        attr_16,
        s_len,
        attn_norm=attn_norm,
        qkv_w=qkv_w,
        qkv_b=qkv_b,
        rel_table=rel_table,
        out_w=out_w,
        out_b=out_b,
        ffn_norm=ffn_norm,
        up_w=up_w,
        up_b=up_b,
        down_w=down_w,
        down_b=down_b,
        final_gain=final_gain,
        cand_kv_w=cand_kv_w,
        cand_kv_b=cand_kv_b,
        cand_tile_entry_w=cand_tile_entry_w,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )


# Row offsets inside `_pack_cand_vec_t`
_COFF_PROJ_B = 0
_COFF_QNORM = 256
_COFF_Q_B = 512
_COFF_OUT_B = 640
_COFF_FFN_NORM = 896
_COFF_UP_B = 1152
_COFF_DOWN_B = 1664
_COFF_DV_NORM = 1920
_COFF_DV_HID_B = 2176
_COFF_DV_OUT = 2432


def _pack_cand_vec_t(
    cand_proj_b: jax.Array,
    cand_qnorm: jax.Array,
    cand_q_b: jax.Array,
    cand_out_b: jax.Array,
    cand_ffn_norm: jax.Array,
    cand_up_b: jax.Array,
    cand_down_b: jax.Array,
    dv_norm: jax.Array,
    dv_hid_b: jax.Array,
    dv_out: jax.Array,
) -> jax.Array:
    """Pack pre-broadcast `[2688, 128]` FP32 norms/biases/dv_out (with 0.25 Q-bias bake)."""
    v1d = jnp.concatenate(
        [
            cand_proj_b.astype(jnp.float32),
            cand_qnorm.astype(jnp.float32),
            cand_q_b.astype(jnp.float32) * jnp.float32(0.25),
            cand_out_b.astype(jnp.float32),
            cand_ffn_norm.astype(jnp.float32),
            cand_up_b.astype(jnp.float32),
            cand_down_b.astype(jnp.float32),
            dv_norm.astype(jnp.float32),
            dv_hid_b.astype(jnp.float32),
            dv_out.astype(jnp.float32),
        ],
        axis=0,
    )
    return jnp.broadcast_to(v1d[:, None], (int(v1d.shape[0]), 128))


def eps_cand_dv_fused_pallas(
    kv_4g: jax.Array,
    tile_proj_4g: jax.Array,
    trans_cat: jax.Array | None,
    trans_scalar: jax.Array | None,
    discard_exact: jax.Array | None,
    safe_tc: jax.Array | None,
    *,
    cand_tab: jax.Array,
    cand_proj_w: jax.Array,
    cand_proj_b: jax.Array,
    cand_qnorm: jax.Array,
    cand_q_w: jax.Array,
    cand_q_b: jax.Array,
    cand_code_k: jax.Array,
    cand_code_v: jax.Array,
    cand_out_w: jax.Array,
    cand_out_b: jax.Array,
    cand_ffn_norm: jax.Array,
    cand_up_w: jax.Array,
    cand_up_b: jax.Array,
    cand_down_w: jax.Array,
    cand_down_b: jax.Array,
    dv_norm: jax.Array,
    dv_hid_w: jax.Array,
    dv_hid_b: jax.Array,
    dv_out: jax.Array,
    dv_exact: jax.Array,
    use_bf16: bool = False,
    gemm_prec: lax.Precision = lax.Precision.HIGH,
    head_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
    packed_inputs: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    bsz_override: int | None = None,
    t_max_override: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Full fused VMEM `CandidateLayer + DiscardValue` (`T <= 128`, 0 intermediate HBM writes).

    Fuses: `CandEmbed` (zero-XLU MXU one-hot + VMEM flag extract + 16-cont) + `TileSel` (1-op
    `vperm`) + `QNorm + Q` (0.25 baked) + `CandCrossAttn` (256-cand Dual-MXU + 8-for-8 flat-BB
    `v_code` XLU||MXU overlap + in-VMEM `trans_code` clip) + `Out + Res + FFN + Res` +
    `DiscardValue`. Accepts either raw dict tensors or zero-copy 2D-packed `(tc_st, cand_cat_st,
    cand_cont_st)` via `packed_inputs`.

    Returns `(cand_z_st [n_super, 256, 256], b_val_st [n_super, 8, 256])` ready for direct
    ingestion by `eps_value_graph_head_pallas`.
    """
    if packed_inputs is not None:
        assert bsz_override is not None and t_max_override is not None
        bsz = int(bsz_override)
        t_max = int(t_max_override)
    else:
        assert trans_cat is not None
        bsz, t_max, _ = trans_cat.shape
    if t_max > 128:
        raise ValueError(f"eps_cand_dv_fused_pallas requires t_max <= 128, got {t_max}")
    t_slot, g_pack, h_grp, n_hgrp, m_grp, k_grp = _cand_pack_params(t_max)
    b_pad = int(kv_4g.shape[0]) * 4
    n_super = b_pad // g_pack
    eff_st = _choose_bt(n_super, 2)
    dual_st = eff_st == 2
    n_tiles = n_super // eff_st

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    if packed_inputs is not None:
        tc_st, cand_cat_st, cand_cont_st = packed_inputs
    else:
        assert (
            trans_cat is not None
            and trans_scalar is not None
            and discard_exact is not None
            and safe_tc is not None
        )

        # Transpose BEFORE padding feature dims so TPU T(8,128) never allocates 16 MB padded temps!
        def _pack_cand_feat(x_3d: jax.Array, f_pad_lo: int, f_pad_hi: int) -> jax.Array:
            f_in = int(x_3d.shape[2])
            f_out = f_in + f_pad_lo + f_pad_hi
            xp_b = _pad_b(x_3d)
            if t_slot == t_max:
                xt = jnp.transpose(xp_b.reshape(n_super, 256, f_in), (0, 2, 1))
                if f_pad_lo == 0 and f_pad_hi == 0:
                    return xt
                return jnp.pad(xt, ((0, 0), (f_pad_lo, f_pad_hi), (0, 0)))
            xt = jnp.transpose(xp_b, (0, 2, 1))  # [b_pad, f_in, t_max]
            xp = jnp.pad(xt, ((0, 0), (f_pad_lo, f_pad_hi), (0, t_slot - t_max)))
            return jnp.transpose(xp.reshape(n_super, g_pack, f_out, t_slot), (0, 2, 1, 3)).reshape(
                n_super, f_out, 256
            )

        tc_st = _pack_cand_feat(safe_tc.astype(jnp.int32), 0, 1)  # [n_super, 40, 256]
        cand_cat_st = _pack_cand_feat(trans_cat.astype(jnp.int32), 0, 6)  # [n_super, 24, 256]
        # Rows 0..1 filled in VMEM from ccat_ref[4:6]; rows 2..7 = trans_scalar; 8..15 = discard_exact.
        ts_st = _pack_cand_feat(trans_scalar.astype(jnp.float32), 2, 0)  # [n_super, 8, 256]
        de_st = _pack_cand_feat(discard_exact.astype(jnp.float32), 0, 0)  # [n_super, 8, 256]
        cand_cont_st = jnp.concatenate([ts_st, de_st], axis=1)  # [n_super, 16, 256]

    # Map enc1's [n_sp4, 256, 256] outputs directly into [n_tiles, n_kv_per_tile, 256, 256] (0 copy!).
    if g_pack == 8:
        kv_in = kv_4g.reshape(n_tiles, eff_st * 2, EPS_HIDDEN, 256)
        tp_in = tile_proj_4g.reshape(n_tiles, eff_st * 2, EPS_HIDDEN, 256)
    elif g_pack == 4:
        kv_in = kv_4g.reshape(n_tiles, eff_st, EPS_HIDDEN, 256)
        tp_in = tile_proj_4g.reshape(n_tiles, eff_st, EPS_HIDDEN, 256)
    else:
        # g_pack == 2 -> eff_st == 2 -> 4 games/tile = exactly 1 4g block per tile!
        kv_in = kv_4g.reshape(n_tiles, 1, EPS_HIDDEN, 256)
        tp_in = tile_proj_4g.reshape(n_tiles, 1, EPS_HIDDEN, 256)
    n_kv_blk = int(kv_in.shape[1])

    # Pre-contract CandEmbed [255 cat + 1 bias + 16 cont, 256] in exact FP32 (0.27 MiB, 0 vperms!).
    k_c = _CAT_PAD_C + 16
    w_c_t = _precontract_embed_matrix_t(
        cand_tab, cand_proj_w, cand_proj_b, _FOH_C, _CAT_PAD_C, 16
    )  # [272, 256]
    w_q_t = cand_q_w.astype(jnp.float32).T * jnp.float32(0.25)  # [128, 256]
    w_out_t = cand_out_w.astype(jnp.float32).T  # [256, 128]
    w_up_t = cand_up_w.astype(jnp.float32).T  # [512, 256]
    w_down_t = cand_down_w.astype(jnp.float32).T  # [256, 512]
    w_dv_hid_t = dv_hid_w.astype(jnp.float32).T  # [256, 256]
    vec_c_t = _pack_cand_vec_t(
        cand_proj_b,
        cand_qnorm,
        cand_q_b,
        cand_out_b,
        cand_ffn_norm,
        cand_up_b,
        cand_down_b,
        dv_norm,
        dv_hid_b,
        dv_out,
    )
    dv_ex_t = jnp.broadcast_to(dv_exact.astype(jnp.float32)[:, None], (8, 128))

    ck_3d = cand_code_k.astype(jnp.float32).reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    cv_3d = cand_code_v.astype(jnp.float32).reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    ck_pad = jnp.pad(jnp.transpose(ck_3d, (1, 2, 0)), ((0, 0), (0, 0), (0, 128 - EPS_CAND_CODES)))
    ck_pair = jnp.zeros((4, 32, 256), dtype=jnp.float32)
    for p in range(4):
        ck_pair = ck_pair.at[p, 0:16, 0:128].set(ck_pad[2 * p])
        ck_pair = ck_pair.at[p, 16:32, 128:256].set(ck_pad[2 * p + 1])
    cv_d = jnp.pad(
        jnp.transpose(cv_3d, (2, 1, 0)), ((0, 0), (0, 0), (0, 128 - EPS_CAND_CODES))
    )  # [16, 8, 128]

    def _kernel(
        kv_ref,
        tp_ref,
        tc_ref,
        ccat_ref,
        ccont_ref,
        w_c_ref,
        w_q_ref,
        ck_ref,
        cv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        w_dv_hid_ref,
        vec_ref,
        dv_ex_ref,
        cand_z_out_ref,
        b_val_out_ref,
        ch_a,
        x_a,
        q_a,
        o_a,
        mid_a,
        ch_b,
        x_b,
        q_b,
        o_b,
        mid_b,
        x_c_buf,
        tc_pad_buf,
        tc_t0_buf,
        tc_t1_buf,
        q_ck_a,
        q_ck_b,
        tmp128_buf,
        qk_code_buf,
        kf_bd_a,
        q_bd_a,
        qk_fix_a,
        o_grp_a,
        kf_bd_b,
        q_bd_b,
        qk_fix_b,
        o_grp_b,
        w_h_buf,
        vfix_a,
        vfix_b,
        w_s_buf,
    ) -> None:
        log2e = jnp.float32(_LOG2E)
        neg_inf = jnp.float32(-1.0e30)
        use_exact = gemm_prec == lax.Precision.HIGHEST
        row_valid39 = lax.broadcasted_iota(jnp.int32, (40, 128), 0) < jnp.int32(EPS_FIXED)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        sh_r64_40 = jnp.bitwise_and(iota_c40 - jnp.int32(64), jnp.int32(127))
        sh_l64_40 = jnp.bitwise_and(iota_c40 + jnp.int32(64), jnp.int32(127))
        z_40_128 = jnp.zeros((40, 128), dtype=jnp.float32)

        tc_pad_buf[40:128, :] = jnp.zeros((88, 128), dtype=jnp.int32)
        for qbd in (q_bd_a, q_bd_b):
            for r0 in range(0, k_grp, 32):
                qbd[r0 : r0 + 32, 0:128] = jnp.zeros((32, 128), dtype=jnp.float32)
                qbd[r0 : r0 + 32, 128:256] = jnp.zeros((32, 128), dtype=jnp.float32)

        def _cand_embed_mxu(st_slot: int, ch_dst: Any) -> None:
            sub8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
            for half in (0, 1):
                c0 = half * 128
                c1 = c0 + 128
                cat_h = ccat_ref[st_slot, :, c0:c1]
                _fill_onehot_128(cat_h, _OH_FLDS_C, _OH_STR_C, 255, x_c_buf, c0)
                f01 = jnp.where(
                    sub8 == jnp.int32(0),
                    jnp.broadcast_to(cat_h[4:5, :].astype(jnp.float32), (8, 128)),
                    jnp.broadcast_to(cat_h[5:6, :].astype(jnp.float32), (8, 128)),
                )
                x_c_buf[_CAT_PAD_C : _CAT_PAD_C + 8, c0:c1] = jnp.where(
                    sub8 < jnp.int32(2), f01, ccont_ref[st_slot, 0:8, c0:c1]
                )
                x_c_buf[_CAT_PAD_C + 8 : k_c, c0:c1] = ccont_ref[st_slot, 8:16, c0:c1]
            ch_dst[...] = _gemm_lhs_t_pallas(
                w_c_ref[...], x_c_buf[...], use_bf16=use_bf16, prec=gemm_prec
            )

        def _tile_sel_add(st_slot: int, ch_dst: Any) -> None:
            for half in (0, 1):
                c0 = half * 128
                c1 = c0 + 128
                cat_h = ccat_ref[st_slot, :, c0:c1]
                tid_1 = jnp.where(cat_h[3:4, :] > jnp.int32(0), cat_h[3:4, :], cat_h[1:2, :])
                v_tid = (tid_1 >= jnp.int32(1)) & (tid_1 <= jnp.int32(34))
                if g_pack == 4:
                    base_1 = jnp.where(col1 < jnp.int32(64), jnp.int32(4), jnp.int32(68))
                    tidx32 = jnp.broadcast_to(
                        jnp.where(v_tid, tid_1 + base_1, jnp.int32(0)), (32, 128)
                    )
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        ch_dst[r0:r1, c0:c1] = ch_dst[r0:r1, c0:c1] + _vperm_axis1(
                            tp_ref[0, st_slot, r0:r1, c0:c1], tidx32
                        )
                elif g_pack == 2:
                    tp_c0 = st_slot * 128
                    tp_c1 = tp_c0 + 128
                    base_i = jnp.int32(4 if half == 0 else 68)
                    tidx32 = jnp.broadcast_to(
                        jnp.where(v_tid, tid_1 + base_i, jnp.int32(0)), (32, 128)
                    )
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        ch_dst[r0:r1, c0:c1] = ch_dst[r0:r1, c0:c1] + _vperm_axis1(
                            tp_ref[0, 0, r0:r1, tp_c0:tp_c1], tidx32
                        )
                else:
                    tp_blk = st_slot * 2 + half
                    b_lo = jnp.where(col1 < jnp.int32(32), jnp.int32(4), jnp.int32(68))
                    b_hi = jnp.where(col1 < jnp.int32(96), jnp.int32(4), jnp.int32(68))
                    idx_lo32 = jnp.broadcast_to(
                        jnp.where(v_tid, tid_1 + b_lo, jnp.int32(0)), (32, 128)
                    )
                    idx_hi32 = jnp.broadcast_to(
                        jnp.where(v_tid, tid_1 + b_hi, jnp.int32(0)), (32, 128)
                    )
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        v_lo = _vperm_axis1(tp_ref[0, tp_blk, r0:r1, 0:128], idx_lo32)
                        v_hi = _vperm_axis1(tp_ref[0, tp_blk, r0:r1, 128:256], idx_hi32)
                        ch_dst[r0:r1, c0:c1] = ch_dst[r0:r1, c0:c1] + jnp.where(
                            col32 < jnp.int32(64), v_lo, v_hi
                        )

        def _fill_kv_bd_from_4g(dst: Any, st_slot: int, is_v: bool, hg: int) -> None:
            r_kv = 128 if is_v else 0
            if g_pack == 2:
                c_kv = st_slot * 128
                t01 = jnp.swapaxes(kv_ref[0, 0, r_kv : r_kv + 128, c_kv : c_kv + 128], 0, 1)
                kg0 = t01[0:40, :]
                kg1 = t01[64:104, :]
                if hg == 0:
                    g0_s = kg0
                    g1_s = _vperm_axis1(kg1, sh_r64_40)
                else:
                    g0_s = _vperm_axis1(kg0, sh_l64_40)
                    g1_s = kg1
                kb = jnp.where(iota_c40 < jnp.int32(64), g0_s, g1_s)
                for hi in range(4):
                    lo0 = hi * 16
                    lo1 = 64 + lo0
                    m = ((iota_c40 >= jnp.int32(lo0)) & (iota_c40 < jnp.int32(lo0 + 16))) | (
                        (iota_c40 >= jnp.int32(lo1)) & (iota_c40 < jnp.int32(lo1 + 16))
                    )
                    dst[hi * 40 : (hi + 1) * 40, :] = jnp.where(m, kb, z_40_128)
            elif g_pack == 4:
                for half_c in (0, 128):
                    t_pair = jnp.swapaxes(
                        kv_ref[0, st_slot, r_kv : r_kv + 128, half_c : half_c + 128], 0, 1
                    )
                    kg0 = t_pair[0:40, :]
                    kg1 = t_pair[64:104, :]
                    if hg == 0:
                        g0_s = kg0
                        g1_s = _vperm_axis1(kg1, sh_r64_40)
                    else:
                        g0_s = _vperm_axis1(kg0, sh_l64_40)
                        g1_s = kg1
                    kb = jnp.where(iota_c40 < jnp.int32(64), g0_s, g1_s)
                    for hi in range(4):
                        lo0 = hi * 16
                        lo1 = 64 + lo0
                        m = ((iota_c40 >= jnp.int32(lo0)) & (iota_c40 < jnp.int32(lo0 + 16))) | (
                            (iota_c40 >= jnp.int32(lo1)) & (iota_c40 < jnp.int32(lo1 + 16))
                        )
                        dst[hi * 40 : (hi + 1) * 40, half_c : half_c + 128] = jnp.where(
                            m, kb, z_40_128
                        )
            else:
                idx_hg = jnp.bitwise_and(iota_c40, jnp.int32(31)) + jnp.int32(hg * 32)
                mod32 = jnp.bitwise_and(iota_c40, jnp.int32(31))
                for blk_off, half_c in ((0, 0), (1, 128)):
                    kv_b = st_slot * 2 + blk_off
                    t01 = jnp.swapaxes(kv_ref[0, kv_b, r_kv : r_kv + 128, 0:128], 0, 1)
                    t23 = jnp.swapaxes(kv_ref[0, kv_b, r_kv : r_kv + 128, 128:256], 0, 1)
                    p0 = _vperm_axis1(t01[0:40, :], idx_hg)
                    p1 = _vperm_axis1(t01[64:104, :], idx_hg)
                    p2 = _vperm_axis1(t23[0:40, :], idx_hg)
                    p3 = _vperm_axis1(t23[64:104, :], idx_hg)
                    k4 = jnp.where(
                        iota_c40 < jnp.int32(64),
                        jnp.where(iota_c40 < jnp.int32(32), p0, p1),
                        jnp.where(iota_c40 < jnp.int32(96), p2, p3),
                    )
                    dst[0:40, half_c : half_c + 128] = jnp.where(
                        mod32 < jnp.int32(16), k4, z_40_128
                    )
                    dst[40:80, half_c : half_c + 128] = jnp.where(
                        mod32 >= jnp.int32(16), k4, z_40_128
                    )

        def _fill_q_bd(dst: Any, q_buf: Any, hg: int) -> None:
            for hi in range(h_grp):
                h = hg * h_grp + hi
                ql = q_buf[h * 16 : (h + 1) * 16, 0:128]
                qr = q_buf[h * 16 : (h + 1) * 16, 128:256]
                if g_pack == 8:
                    for gi in range(4):
                        lo = gi * 32
                        m = (iota_c16 >= jnp.int32(lo)) & (iota_c16 < jnp.int32(lo + 32))
                        r0 = gi * 32 + hi * 16
                        dst[r0 : r0 + 16, 0:128] = jnp.where(m, ql, jnp.float32(0.0))
                        dst[128 + r0 : 128 + r0 + 16, 128:256] = jnp.where(m, qr, jnp.float32(0.0))
                elif g_pack == 4:
                    r0 = hi * 16
                    dst[r0 : r0 + 16, 0:128] = jnp.where(
                        iota_c16 < jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    dst[64 + r0 : 64 + r0 + 16, 0:128] = jnp.where(
                        iota_c16 >= jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    dst[128 + r0 : 128 + r0 + 16, 128:256] = jnp.where(
                        iota_c16 < jnp.int32(64), qr, jnp.float32(0.0)
                    )
                    dst[192 + r0 : 192 + r0 + 16, 128:256] = jnp.where(
                        iota_c16 >= jnp.int32(64), qr, jnp.float32(0.0)
                    )
                else:
                    r0 = hi * 16
                    dst[r0 : r0 + 16, 0:128] = ql
                    dst[64 + r0 : 64 + r0 + 16, 128:256] = qr

        def _extract_vfix(ob: Any, hg: int, vfix_dst: Any) -> None:
            for hi in range(h_grp):
                h = hg * h_grp + hi
                if g_pack == 8:
                    r0 = hi * 16
                    l01 = jnp.where(
                        iota_c16 < jnp.int32(32),
                        ob[r0 : r0 + 16, 0:128],
                        ob[32 + r0 : 32 + r0 + 16, 0:128],
                    )
                    l23 = jnp.where(
                        iota_c16 < jnp.int32(96),
                        ob[64 + r0 : 64 + r0 + 16, 0:128],
                        ob[96 + r0 : 96 + r0 + 16, 0:128],
                    )
                    vfix_dst[h, :, 0:128] = jnp.where(iota_c16 < jnp.int32(64), l01, l23)
                    r01 = jnp.where(
                        iota_c16 < jnp.int32(32),
                        ob[128 + r0 : 128 + r0 + 16, 128:256],
                        ob[160 + r0 : 160 + r0 + 16, 128:256],
                    )
                    r23 = jnp.where(
                        iota_c16 < jnp.int32(96),
                        ob[192 + r0 : 192 + r0 + 16, 128:256],
                        ob[224 + r0 : 224 + r0 + 16, 128:256],
                    )
                    vfix_dst[h, :, 128:256] = jnp.where(iota_c16 < jnp.int32(64), r01, r23)
                elif g_pack == 4:
                    r0 = hi * 16
                    vfix_dst[h, :, 0:128] = jnp.where(
                        iota_c16 < jnp.int32(64),
                        ob[r0 : r0 + 16, 0:128],
                        ob[64 + r0 : 64 + r0 + 16, 0:128],
                    )
                    vfix_dst[h, :, 128:256] = jnp.where(
                        iota_c16 < jnp.int32(64),
                        ob[128 + r0 : 128 + r0 + 16, 128:256],
                        ob[192 + r0 : 192 + r0 + 16, 128:256],
                    )
                else:
                    r0 = hi * 16
                    vfix_dst[h, :, 0:128] = ob[r0 : r0 + 16, 0:128]
                    vfix_dst[h, :, 128:256] = ob[64 + r0 : 64 + r0 + 16, 128:256]

        tc_max_i = jnp.int32(EPS_CAND_CODES - 1)

        def _prep_tc(st_slot: int) -> None:
            tc_pad_buf[0:40, :] = jnp.clip(tc_ref[st_slot, 0:40, 0:128], jnp.int32(0), tc_max_i)
            tc_t0_buf[...] = jnp.swapaxes(tc_pad_buf[...], 0, 1)
            tc_pad_buf[0:40, :] = jnp.clip(tc_ref[st_slot, 0:40, 128:256], jnp.int32(0), tc_max_i)
            tc_t1_buf[...] = jnp.swapaxes(tc_pad_buf[...], 0, 1)

        def _q_ck_one(q_buf: Any, p_idx: int, qck_dst: Any) -> None:
            qck_dst[...] = lax.dot_general(
                q_buf[p_idx * 32 : (p_idx + 1) * 32, :],
                ck_ref[p_idx, :, :],
                (((0,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

        def _gather_qk_code_pair(qck_buf: Any, h0: int, h1: int) -> None:
            for h_loc, c_code in ((h0, 0), (h1, 128)):
                for half, tc_t in ((0, tc_t0_buf), (1, tc_t1_buf)):
                    r_cand = half * 128
                    for strip in (0, 32, 64, 96):
                        qck_s = qck_buf[r_cand + strip : r_cand + strip + 32, c_code : c_code + 128]
                        tc_s = tc_t[strip : strip + 32, :]
                        tmp128_buf[strip : strip + 32, :] = _vperm_axis1(qck_s, tc_s)
                    qk_code_buf[h_loc, 0:40, r_cand : r_cand + 128] = jnp.swapaxes(
                        tmp128_buf[...], 0, 1
                    )[0:40, :]

        def _qk_fix_pair(st_slot: int, q_buf: Any, hga: int, hgb: int) -> None:
            _fill_kv_bd_from_4g(kf_bd_a, st_slot, False, hga)
            _fill_q_bd(q_bd_a, q_buf, hga)
            _fill_kv_bd_from_4g(kf_bd_b, st_slot, False, hgb)
            _fill_q_bd(q_bd_b, q_buf, hgb)
            qk_fix_a[...] = lax.dot_general(
                kf_bd_a[...],
                q_bd_a[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )
            qk_fix_b[...] = lax.dot_general(
                kf_bd_b[...],
                q_bd_b[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

        def _softmax_hgrp(qk_fix_buf: Any, hg: int) -> None:
            for hi in range(h_grp):
                h = hg * h_grp + hi
                r0 = hi * 40
                r1 = r0 + 40
                for c0 in (0, 128):
                    c1 = c0 + 128
                    logits = jnp.where(
                        row_valid39,
                        qk_fix_buf[r0:r1, c0:c1] + qk_code_buf[h, 0:40, c0:c1],
                        neg_inf,
                    )
                    mx = jnp.max(logits, axis=0, keepdims=True)
                    e_raw = jnp.exp(logits - mx) if use_exact else jnp.exp2((logits - mx) * log2e)
                    e = jnp.where(row_valid39, e_raw, jnp.float32(0.0))
                    sm = jnp.sum(e, axis=0, keepdims=True)
                    w_h_buf[hg, r0:r1, c0:c1] = (e / sm) if use_exact else (e * lax.reciprocal(sm))

        def _v_fix_pair(st_slot: int, hga: int, hgb: int, vfix_dst: Any) -> None:
            _fill_kv_bd_from_4g(kf_bd_a, st_slot, True, hga)
            _fill_kv_bd_from_4g(kf_bd_b, st_slot, True, hgb)
            o_grp_a[...] = lax.dot_general(
                kf_bd_a[...],
                w_h_buf[hga, :, :],
                (((0,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )
            o_grp_b[...] = lax.dot_general(
                kf_bd_b[...],
                w_h_buf[hgb, :, :],
                (((0,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )
            _extract_vfix(o_grp_a, hga, vfix_dst)
            _extract_vfix(o_grp_b, hgb, vfix_dst)

        def _pack_ws_256() -> None:
            for c0 in (0, 128):
                c1 = c0 + 128
                for s0 in (0, 8, 16, 24, 32):
                    w8_heads = [
                        w_h_buf[
                            h // h_grp,
                            (h % h_grp) * 40 + s0 : (h % h_grp) * 40 + s0 + 8,
                            c0:c1,
                        ]
                        for h in range(EPS_HEADS)
                    ]
                    lim_k = 7 if s0 == 32 else 8
                    for k_i in range(lim_k):
                        w_s_buf[s0 + k_i, :, c0:c1] = _pack_8_rows(
                            w8_heads[0][k_i : k_i + 1, :],
                            w8_heads[1][k_i : k_i + 1, :],
                            w8_heads[2][k_i : k_i + 1, :],
                            w8_heads[3][k_i : k_i + 1, :],
                            w8_heads[4][k_i : k_i + 1, :],
                            w8_heads[5][k_i : k_i + 1, :],
                            w8_heads[6][k_i : k_i + 1, :],
                            w8_heads[7][k_i : k_i + 1, :],
                        )

        def _run_vcode_dhalf(
            st_slot: int,
            c0: int,
            d_base: int,
            vfix_src: Any,
            o_dst: Any,
        ) -> None:
            """Flat-BB 8-VREG-accumulator `v_code` for 8 dims (`d_base..d_base+7`, 0 `scf.for`)."""
            c1 = c0 + 128
            z8 = jnp.zeros((EPS_HEADS, 128), dtype=jnp.float32)
            cur = [z8, z8, z8, z8, z8, z8, z8, z8]
            for s0 in (0, 8, 16, 24, 32):
                tc_8 = jnp.clip(tc_ref[st_slot, s0 : s0 + 8, c0:c1], jnp.int32(0), tc_max_i)
                lim_k = 7 if s0 == 32 else 8
                for k_i in range(lim_k):
                    w_s = w_s_buf[s0 + k_i, :, c0:c1]
                    tc_s = jnp.broadcast_to(tc_8[k_i : k_i + 1, :], (EPS_HEADS, 128))
                    for j in range(8):
                        cur[j] = cur[j] + w_s * _vperm_axis1(cv_ref[d_base + j, :, :], tc_s)
            for h in range(EPS_HEADS):
                vc_8 = _pack_8_rows(
                    cur[0][h : h + 1, :],
                    cur[1][h : h + 1, :],
                    cur[2][h : h + 1, :],
                    cur[3][h : h + 1, :],
                    cur[4][h : h + 1, :],
                    cur[5][h : h + 1, :],
                    cur[6][h : h + 1, :],
                    cur[7][h : h + 1, :],
                )
                o_dst[h * 16 + d_base : h * 16 + d_base + 8, c0:c1] = (
                    vfix_src[h, d_base : d_base + 8, c0:c1] + vc_8
                )

        def _dv_epilogue_store(st_slot: int, dv_h_buf: Any) -> None:
            z1_f = jnp.zeros((1, 128), dtype=jnp.float32)
            dv_ex = dv_ex_ref[...]  # [8, 128]
            use_exact_dv = head_prec == lax.Precision.HIGHEST
            for c0 in (0, 128):
                c1 = c0 + 128
                acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    u = _silu_f32(
                        dv_h_buf[r0:r1, c0:c1]
                        + vec_ref[_COFF_DV_HID_B + r0 : _COFF_DV_HID_B + r1, :],
                        use_exact=use_exact_dv,
                    )
                    acc8 = acc8 + _sum8_32(u * vec_ref[_COFF_DV_OUT + r0 : _COFF_DV_OUT + r1, :])
                bv = jnp.sum(acc8, axis=0, keepdims=True) + jnp.sum(
                    ccont_ref[st_slot, 8:16, c0:c1] * dv_ex, axis=0, keepdims=True
                )
                b_val_out_ref[st_slot, 0:8, c0:c1] = _pack_8_rows(
                    bv, z1_f, z1_f, z1_f, z1_f, z1_f, z1_f, z1_f
                )

        if dual_st:
            # Stage 0 & 1: Prepare A up to w_s_buf + vfix_a (zero-XLU MXU embed + q_ck || qk_code).
            _cand_embed_mxu(0, ch_a)
            _tile_sel_add(0, ch_a)
            _rmsnorm_256_vmem(ch_a, x_a, vec_ref, _COFF_QNORM, 256)
            q_a[...] = _gemm_pallas(w_q_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _add_bias_2d_vmem(q_a, vec_ref, _COFF_Q_B, 128, 256)

            _prep_tc(0)
            _q_ck_one(q_a, 0, q_ck_a)
            _q_ck_one(q_a, 1, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 0, 1)
            _q_ck_one(q_a, 2, q_ck_a)
            _gather_qk_code_pair(q_ck_b, 2, 3)
            _q_ck_one(q_a, 3, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 4, 5)
            _qk_fix_pair(0, q_a, 0, 1)
            _gather_qk_code_pair(q_ck_b, 6, 7)
            _softmax_hgrp(qk_fix_a, 0)
            _softmax_hgrp(qk_fix_b, 1)
            _v_fix_pair(0, 0, 1, vfix_a)
            for hga in range(2, n_hgrp, 2):
                hgb = hga + 1
                _qk_fix_pair(0, q_a, hga, hgb)
                _softmax_hgrp(qk_fix_a, hga)
                _softmax_hgrp(qk_fix_b, hgb)
                _v_fix_pair(0, hga, hgb, vfix_a)
            _pack_ws_256()

            # Stage 2: 4-for-4 overlap v_code(A) XLU || B's CandEmbed, Q+q_ck, qk_fix, v_fix MXU!
            _cand_embed_mxu(1, ch_b)
            _run_vcode_dhalf(0, 0, 0, vfix_a, o_a)
            _tile_sel_add(1, ch_b)
            _rmsnorm_256_vmem(ch_b, x_b, vec_ref, _COFF_QNORM, 256)
            q_b[...] = _gemm_pallas(w_q_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
            _add_bias_2d_vmem(q_b, vec_ref, _COFF_Q_B, 128, 256)
            _prep_tc(1)
            _q_ck_one(q_b, 0, q_ck_a)
            _q_ck_one(q_b, 1, q_ck_b)
            _run_vcode_dhalf(0, 0, 8, vfix_a, o_a)
            _gather_qk_code_pair(q_ck_a, 0, 1)
            _q_ck_one(q_b, 2, q_ck_a)
            _gather_qk_code_pair(q_ck_b, 2, 3)
            _q_ck_one(q_b, 3, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 4, 5)
            _gather_qk_code_pair(q_ck_b, 6, 7)
            _qk_fix_pair(1, q_b, 0, 1)
            _run_vcode_dhalf(0, 128, 0, vfix_a, o_a)
            _softmax_hgrp(qk_fix_a, 0)
            _softmax_hgrp(qk_fix_b, 1)
            _v_fix_pair(1, 0, 1, vfix_b)
            for hga in range(2, n_hgrp, 2):
                hgb = hga + 1
                _qk_fix_pair(1, q_b, hga, hgb)
                _softmax_hgrp(qk_fix_a, hga)
                _softmax_hgrp(qk_fix_b, hgb)
                _v_fix_pair(1, hga, hgb, vfix_b)
            _run_vcode_dhalf(0, 128, 8, vfix_a, o_a)

            # Stage 3: Pack B's w_h_buf -> w_s_buf, then overlap Out+Up+Down+DV(A) MXU || v_code(B) XLU!
            _pack_ws_256()
            use_exact_ffn = (not use_bf16) and (gemm_prec == lax.Precision.HIGHEST)
            x_a[...] = _gemm_pallas(w_out_ref[...], o_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _run_vcode_dhalf(1, 0, 0, vfix_b, o_b)
            _res_add_bias_rmsnorm_256_vmem(
                ch_a, x_a, vec_ref, _COFF_OUT_B, _COFF_FFN_NORM, x_a, 256
            )
            mid_a[...] = _gemm_pallas(w_up_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _run_vcode_dhalf(1, 0, 8, vfix_b, o_b)
            _silu_bias_512_vmem(mid_a, vec_ref, _COFF_UP_B, 256, use_exact=use_exact_ffn)
            x_a[...] = _gemm_pallas(w_down_ref[...], mid_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _run_vcode_dhalf(1, 128, 0, vfix_b, o_b)
            _res_add_bias_256_vmem(ch_a, x_a, vec_ref, _COFF_DOWN_B, 256)
            cand_z_out_ref[0, :, :] = ch_a[...]
            _rmsnorm_256_vmem(ch_a, x_a, vec_ref, _COFF_DV_NORM, 256)
            ch_a[...] = _gemm_pallas(w_dv_hid_ref[...], x_a[...], use_bf16=False, prec=head_prec)
            _run_vcode_dhalf(1, 128, 8, vfix_b, o_b)
            _dv_epilogue_store(0, ch_a)

            # Stage 4: Final Out+FFN+DV for B (full 256-col MXU efficiency).
            _ffn_out_epilogue_single(
                o_b,
                ch_b,
                x_b,
                mid_b,
                w_out_ref,
                w_up_ref,
                w_down_ref,
                vec_ref,
                off_out_b=_COFF_OUT_B,
                off_ffn_norm=_COFF_FFN_NORM,
                off_up_b=_COFF_UP_B,
                off_down_b=_COFF_DOWN_B,
                n_cols=256,
                use_bf16=use_bf16,
                gemm_prec=gemm_prec,
            )
            cand_z_out_ref[1, :, :] = ch_b[...]
            _rmsnorm_256_vmem(ch_b, x_b, vec_ref, _COFF_DV_NORM, 256)
            ch_b[...] = _gemm_pallas(w_dv_hid_ref[...], x_b[...], use_bf16=False, prec=head_prec)
            _dv_epilogue_store(1, ch_b)
        else:
            _cand_embed_mxu(0, ch_a)
            _tile_sel_add(0, ch_a)
            _rmsnorm_256_vmem(ch_a, x_a, vec_ref, _COFF_QNORM, 256)
            q_a[...] = _gemm_pallas(w_q_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _add_bias_2d_vmem(q_a, vec_ref, _COFF_Q_B, 128, 256)

            _prep_tc(0)
            _q_ck_one(q_a, 0, q_ck_a)
            _q_ck_one(q_a, 1, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 0, 1)
            _q_ck_one(q_a, 2, q_ck_a)
            _gather_qk_code_pair(q_ck_b, 2, 3)
            _q_ck_one(q_a, 3, q_ck_b)
            _gather_qk_code_pair(q_ck_a, 4, 5)
            _qk_fix_pair(0, q_a, 0, 1)
            _gather_qk_code_pair(q_ck_b, 6, 7)
            _softmax_hgrp(qk_fix_a, 0)
            _softmax_hgrp(qk_fix_b, 1)
            _v_fix_pair(0, 0, 1, vfix_a)
            for hga in range(2, n_hgrp, 2):
                hgb = hga + 1
                _qk_fix_pair(0, q_a, hga, hgb)
                _softmax_hgrp(qk_fix_a, hga)
                _softmax_hgrp(qk_fix_b, hgb)
                _v_fix_pair(0, hga, hgb, vfix_a)
            _pack_ws_256()
            _run_vcode_dhalf(0, 0, 0, vfix_a, o_a)
            _run_vcode_dhalf(0, 0, 8, vfix_a, o_a)
            _run_vcode_dhalf(0, 128, 0, vfix_a, o_a)
            _run_vcode_dhalf(0, 128, 8, vfix_a, o_a)

            _ffn_out_epilogue_single(
                o_a,
                ch_a,
                x_a,
                mid_a,
                w_out_ref,
                w_up_ref,
                w_down_ref,
                vec_ref,
                off_out_b=_COFF_OUT_B,
                off_ffn_norm=_COFF_FFN_NORM,
                off_up_b=_COFF_UP_B,
                off_down_b=_COFF_DOWN_B,
                n_cols=256,
                use_bf16=use_bf16,
                gemm_prec=gemm_prec,
            )
            cand_z_out_ref[0, :, :] = ch_a[...]
            _rmsnorm_256_vmem(ch_a, x_a, vec_ref, _COFF_DV_NORM, 256)
            ch_a[...] = _gemm_pallas(w_dv_hid_ref[...], x_a[...], use_bf16=False, prec=head_prec)
            _dv_epilogue_store(0, ch_a)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # ch_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # q_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # ch_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # q_b
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((k_c, 256), jnp.float32),  # x_c_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_pad_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_t0_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_t1_buf
        pltpu.VMEM((256, 256), jnp.float32),  # q_ck_a
        pltpu.VMEM((256, 256), jnp.float32),  # q_ck_b
        pltpu.VMEM((128, 128), jnp.float32),  # tmp128_buf
        pltpu.VMEM((EPS_HEADS, 40, 256), jnp.float32),  # qk_code_buf
        pltpu.VMEM((m_grp, k_grp), jnp.float32),  # kf_bd_a
        pltpu.VMEM((k_grp, 256), jnp.float32),  # q_bd_a
        pltpu.VMEM((m_grp, 256), jnp.float32),  # qk_fix_a
        pltpu.VMEM((k_grp, 256), jnp.float32),  # o_grp_a
        pltpu.VMEM((m_grp, k_grp), jnp.float32),  # kf_bd_b
        pltpu.VMEM((k_grp, 256), jnp.float32),  # q_bd_b
        pltpu.VMEM((m_grp, 256), jnp.float32),  # qk_fix_b
        pltpu.VMEM((k_grp, 256), jnp.float32),  # o_grp_b
        pltpu.VMEM((n_hgrp, m_grp, 256), jnp.float32),  # w_h_buf
        pltpu.VMEM((EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),  # vfix_a
        pltpu.VMEM((EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),  # vfix_b
        pltpu.VMEM((40, EPS_HEADS, 256), jnp.float32),  # w_s_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    cand_z_st, b_val_st = pl.pallas_call(
        _kernel,
        name=f"eps_cand_dv_fused_t{t_max}_gp{g_pack}_st{eff_st}",
        out_shape=(
            jax.ShapeDtypeStruct((n_super, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((n_super, 8, 256), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((1, n_kv_blk, EPS_HIDDEN, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, n_kv_blk, EPS_HIDDEN, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_st, 40, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((eff_st, 24, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((eff_st, 16, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((k_c, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_ATTN_DIM, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((4, 32, 256), lambda i: (0, 0, 0)),
            pl.BlockSpec((EPS_HEAD_DIM, EPS_HEADS, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_c_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((8, 128), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((eff_st, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((eff_st, 8, 256), lambda i: (i, 0, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        kv_in,
        tp_in,
        tc_st,
        cand_cat_st,
        cand_cont_st,
        w_c_t,
        w_q_t,
        ck_pair,
        cv_d,
        w_out_t,
        w_up_t,
        w_down_t,
        w_dv_hid_t,
        vec_c_t,
        dv_ex_t,
    )
    return cand_z_st, b_val_st


def eps_value_graph_head_pallas(
    cand_z_st: jax.Array,
    b_val_st: jax.Array,
    st0: jax.Array,
    action_col: jax.Array | None,
    action_exact: jax.Array | None,
    n_actions: jax.Array,
    *,
    t_max: int,
    g_norm: jax.Array,
    g_hid_w: jax.Array,
    g_hid_b: jax.Array,
    g_kind_off: jax.Array,
    g_exact_proj_t: jax.Array,
    g_out: jax.Array,
    g_out_bias: jax.Array,
    g_exact_out: jax.Array,
    head_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
    packed_inputs: tuple[jax.Array, jax.Array] | None = None,
    bsz_override: int | None = None,
    a_max_override: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused VMEM `ValueGraphHead` (`T <= 128, A <= 63`, 0 `[B, A, 768]` / `[B, 2A+1, 256]` HBM).

    Computes `disc_b/disc_w/disc_w_t`, `span_w` (zero-XLU `axis=0` softmax), `chosen_v`/`bar`,
    `base_z` (1-op `vperm`), 3x `RMSNorm`, split `g_hid` + once-per-game `st0` proj, `aux`,
    `SiLU`, exact FP32 `g_out` / `g_exact_out` / `g_out_bias`, plus `rep_b`, `base_b`, and
    `base_rep_valid` for zero-gather score composition. Passes `n_actions` via `pltpu.SMEM`
    (eliminating 16 MB broadcast+concat) and accepts zero-copy 2D-packed `(ac_4g, ae_4g)`.
    """
    if packed_inputs is not None:
        assert bsz_override is not None and a_max_override is not None
        bsz = int(bsz_override)
        a_max = int(a_max_override)
    else:
        assert action_col is not None
        bsz, a_max, _ = action_col.shape
    if a_max > 63 or t_max > 128:
        raise ValueError(
            f"eps_value_graph_head_pallas requires A<=63, T<=128; got A={a_max}, T={t_max}"
        )
    _t_slot, g_pack, _, _, _, _ = _cand_pack_params(t_max)
    b_pad = int(st0.shape[0])
    n_sp4 = b_pad // 4
    n_oct = b_pad // 8  # 8 games = 2x 4g blocks (Cohort A & Cohort B!)
    n_z_per_oct = 8 // g_pack  # 1 (g_pack=8), 2 (g_pack=4), 4 (g_pack=2)

    def _pad_b(x: jax.Array) -> jax.Array:
        if int(x.shape[0]) == b_pad:
            return x
        return jnp.pad(x, ((0, b_pad - int(x.shape[0])),) + ((0, 0),) * (x.ndim - 1))

    # Precompute st0 @ g_hid_w[512:768] ONCE per game (48x fewer FLOPs than per-action concat!).
    st0_proj = jnp.matmul(
        st0.astype(jnp.float32),
        g_hid_w[512:768].astype(jnp.float32),
        precision=head_prec,
    )  # [b_pad, 256]

    na_smem = _pad_b(n_actions.astype(jnp.int32)).reshape(n_oct, 8)  # 2 KB in SMEM!
    if packed_inputs is not None:
        ac_4g, ae_4g = packed_inputs
    else:
        assert action_col is not None and action_exact is not None
        # Transpose BEFORE padding feature dims (eliminates 16 MB broadcast + concat!).
        ac_t = jnp.transpose(_pad_b(action_col.astype(jnp.int32)), (0, 2, 1))  # [b_pad, 6, a_max]
        ac_p = jnp.pad(ac_t, ((0, 0), (0, 2), (0, 64 - a_max)))  # [b_pad, 8, 64]
        ac_4g = jnp.transpose(ac_p.reshape(n_oct, 2, 4, 8, 64), (0, 1, 3, 2, 4)).reshape(
            n_oct, 2, 8, 256
        )

        ae_t = jnp.transpose(
            _pad_b(action_exact.astype(jnp.float32)), (0, 2, 1)
        )  # [b_pad, 10, a_max]
        ae_p = jnp.pad(ae_t, ((0, 0), (0, 6), (0, 64 - a_max)))  # [b_pad, 16, 64]
        ae_4g = jnp.transpose(ae_p.reshape(n_oct, 2, 4, 16, 64), (0, 1, 3, 2, 4)).reshape(
            n_oct, 2, 16, 256
        )

    cz_in = cand_z_st.reshape(n_oct, n_z_per_oct, EPS_HIDDEN, 256)
    bv_in = b_val_st.reshape(n_oct, n_z_per_oct, 8, 256)

    # Pinned VMEM weights (< 1.4 MiB total).
    w_gh0_t = g_hid_w[0:256].astype(jnp.float32).T  # [256, 256]
    w_gh1_t = g_hid_w[256:512].astype(jnp.float32).T  # [256, 256]
    aux_w_raw = jnp.concatenate(
        [
            g_exact_proj_t.astype(jnp.float32).reshape(EPS_GATE_KINDS * 10, EPS_HIDDEN),
            g_kind_off.astype(jnp.float32),
        ],
        axis=0,
    ).T  # [256, 66]
    w_aux_t = jnp.pad(aux_w_raw, ((0, 0), (0, 128 - 66)))  # [256, 128]
    g_norm_t = jnp.broadcast_to(g_norm.astype(jnp.float32)[:, None], (EPS_HIDDEN, 128))
    g_hid_b_t = jnp.broadcast_to(g_hid_b.astype(jnp.float32)[:, None], (EPS_HIDDEN, 128))
    g_out_t = jnp.pad(
        g_out.astype(jnp.float32).T, ((0, 0), (0, 128 - EPS_GATE_KINDS))
    )  # [256, 128]
    # Pack g_exact_out [10, 6] + g_out_bias [1, 6] -> [16, 128]
    g_ex_bias = jnp.zeros((16, 128), dtype=jnp.float32)
    g_ex_bias = g_ex_bias.at[0:10, 0:EPS_GATE_KINDS].set(g_exact_out.astype(jnp.float32).T)
    g_ex_bias = g_ex_bias.at[10, 0:EPS_GATE_KINDS].set(g_out_bias.astype(jnp.float32))

    def _kernel(
        cz_ref,
        bv_ref,
        st0p_ref,
        ac_ref,
        ae_ref,
        w_gh0_ref,
        w_gh1_ref,
        w_aux_ref,
        g_norm_ref,
        g_hid_b_ref,
        g_out_ref,
        g_ex_bias_ref,
        na_ref,
        out_vals_ref,
        w_mat_0,
        w_mat_1,
        cz_a,
        ch_a,
        bn_a,
        gh_a,
        aux_in_a,
        cz_b,
        ch_b,
        bn_b,
        gh_b,
        aux_in_b,
        st0_t_buf,
        meta_a,
        meta_b,
    ) -> None:
        pid = pl.program_id(0)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        col32 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
        col64 = lax.broadcasted_iota(jnp.int32, (64, 128), 1)
        row64 = lax.broadcasted_iota(jnp.int32, (64, 128), 0)
        ai_loc1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))
        g_off1 = jnp.where(col1 < jnp.int32(64), jnp.int32(0), jnp.int32(64))
        bar_idx32 = jnp.where(col32 < jnp.int32(64), jnp.int32(63), jnp.int32(127))
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)

        # Pre-zero unused rows of aux_in_a/b [128, 256] (rows 66..127 -> 72..127).
        for ab in (aux_in_a, aux_in_b):
            ab[64:128, 0:128] = z64_128
            ab[64:128, 128:256] = z64_128

        # Transpose 8 games' st0_proj [8, 256] -> st0_t_buf [256, 128] (cols 0..7 = games 0..7).
        w_mat_0[0:8, :] = st0p_ref[0:8, 0:128]
        w_mat_0[8:128, :] = jnp.zeros((120, 128), dtype=jnp.float32)
        st0_t_buf[0:128, :] = jnp.swapaxes(w_mat_0[...], 0, 1)
        w_mat_0[0:8, :] = st0p_ref[0:8, 128:256]
        st0_t_buf[128:256, :] = jnp.swapaxes(w_mat_0[...], 0, 1)

        def _vperm_row(row_1x128: jax.Array, idx_1x128: jax.Array) -> jax.Array:
            return _vperm_axis1(
                jnp.broadcast_to(row_1x128, (8, 128)),
                jnp.broadcast_to(idx_1x128, (8, 128)),
            )[0:1, :]

        def _prep_4g_cohort(
            slot4: int,
            cz_buf: Any,
            ch_buf: Any,
            bn_buf: Any,
            aux_buf: Any,
            meta_buf: Any,
        ) -> None:
            for half_i in (0, 1):
                c0 = half_i * 128
                c1 = c0 + 128
                ac = ac_ref[0, slot4, 0:8, c0:c1]  # [8, 128] i32
                first_t = ac[1:2, :]
                cnt_t = ac[2:3, :]
                role = ac[3:4, :]
                base_ai = ac[4:5, :]
                rep = ac[5:6, :]
                n_act = jnp.where(
                    col1 < jnp.int32(64),
                    na_ref[pid, slot4 * 4 + half_i * 2],
                    na_ref[pid, slot4 * 4 + half_i * 2 + 1],
                )

                act_valid1 = (ai_loc1 < jnp.int32(a_max)) & (ai_loc1 < n_act)
                is_gate1 = act_valid1 & (role >= jnp.int32(1)) & (role <= jnp.int32(6))
                kind1 = jnp.clip(role - jnp.int32(1), jnp.int32(0), jnp.int32(EPS_GATE_KINDS - 1))
                use_base1 = (role == jnp.int32(1)) | (role == jnp.int32(2)) | (role == jnp.int32(5))

                safe_rep = jnp.clip(rep, jnp.int32(0), jnp.int32(a_max - 1)) + g_off1
                rep_first_t = _vperm_row(first_t, safe_rep)
                rep_cnt_t = _vperm_row(cnt_t, safe_rep)

                base_valid1 = (base_ai >= jnp.int32(0)) & (base_ai < n_act)
                safe_base_ai = jnp.clip(base_ai, jnp.int32(0), jnp.int32(a_max - 1)) + g_off1
                base_rep = _vperm_row(rep, safe_base_ai)
                base_rep_valid1 = base_valid1 & (base_rep >= jnp.int32(0)) & (base_rep < n_act)
                safe_base_rep = jnp.clip(base_rep, jnp.int32(0), jnp.int32(a_max - 1)) + g_off1
                base_t = jnp.clip(
                    _vperm_row(first_t, safe_base_rep), jnp.int32(0), jnp.int32(t_max - 1)
                )

                # Extract b_val rows for g_ev (0..t_max-1) and g_od (0..t_max-1).
                if g_pack == 4:
                    bv_pair = bv_ref[0, slot4, 0:8, c0:c1][0:1, :]
                    b_ev = bv_pair
                    b_od = _vperm_row(
                        bv_pair, jnp.bitwise_and(col1 + jnp.int32(64), jnp.int32(127))
                    )
                    disc_t_idx = jnp.clip(first_t, jnp.int32(0), jnp.int32(t_max - 1)) + g_off1
                    disc_b = _vperm_row(bv_pair, disc_t_idx)
                    rep_t0_idx = jnp.clip(rep_first_t, jnp.int32(0), jnp.int32(t_max - 1)) + g_off1
                    rep_b = _vperm_row(bv_pair, rep_t0_idx)
                    base_b = jnp.where(
                        base_rep_valid1,
                        _vperm_row(bv_pair, base_t + g_off1),
                        jnp.float32(0.0),
                    )
                elif g_pack == 2:
                    sub_i = slot4 * 2 + half_i
                    b_ev = bv_ref[0, sub_i, 0:8, 0:128][0:1, :]
                    b_od = bv_ref[0, sub_i, 0:8, 128:256][0:1, :]
                    dt_c = jnp.clip(first_t, jnp.int32(0), jnp.int32(t_max - 1))
                    disc_b = jnp.where(
                        col1 < jnp.int32(64), _vperm_row(b_ev, dt_c), _vperm_row(b_od, dt_c)
                    )
                    rt_c = jnp.clip(rep_first_t, jnp.int32(0), jnp.int32(t_max - 1))
                    rep_b = jnp.where(
                        col1 < jnp.int32(64), _vperm_row(b_ev, rt_c), _vperm_row(b_od, rt_c)
                    )
                    bb_raw = jnp.where(
                        col1 < jnp.int32(64), _vperm_row(b_ev, base_t), _vperm_row(b_od, base_t)
                    )
                    base_b = jnp.where(base_rep_valid1, bb_raw, jnp.float32(0.0))
                else:
                    # g_pack == 8: slot4=0 -> cols 0:128 (g0..g3), slot4=1 -> cols 128:256 (g4..g7).
                    bv_4 = bv_ref[0, 0, 0:8, slot4 * 128 : (slot4 + 1) * 128][0:1, :]
                    ev_off = half_i * 64
                    od_off = ev_off + 32
                    b_ev = _vperm_row(
                        bv_4, jnp.bitwise_and(col1 + jnp.int32(ev_off), jnp.int32(127))
                    )
                    b_od = _vperm_row(
                        bv_4, jnp.bitwise_and(col1 + jnp.int32(od_off), jnp.int32(127))
                    )
                    off_g = jnp.where(col1 < jnp.int32(64), jnp.int32(ev_off), jnp.int32(od_off))
                    disc_b = _vperm_row(
                        bv_4, jnp.clip(first_t, jnp.int32(0), jnp.int32(t_max - 1)) + off_g
                    )
                    rep_b = _vperm_row(
                        bv_4, jnp.clip(rep_first_t, jnp.int32(0), jnp.int32(t_max - 1)) + off_g
                    )
                    base_b = jnp.where(
                        base_rep_valid1, _vperm_row(bv_4, base_t + off_g), jnp.float32(0.0)
                    )

                # Save per-action metadata (kind, is_gate, rep_b, base_b, base_rep_valid) in meta_buf.
                meta_buf[0:8, c0:c1] = _pack_8_rows(
                    kind1.astype(jnp.float32),
                    is_gate1.astype(jnp.float32),
                    rep_b,
                    base_b,
                    base_rep_valid1.astype(jnp.float32),
                    jnp.zeros((1, 128), dtype=jnp.float32),
                    jnp.zeros((1, 128), dtype=jnp.float32),
                    jnp.zeros((1, 128), dtype=jnp.float32),
                )

                # 1. disc_w + disc_w_t for g_ev (rows 0:64) and g_od (rows 64:128) via zero-XLU axis=0!
                is_dr1 = act_valid1 & (role == jnp.int32(0)) & (rep == ai_loc1)
                dr_val_col = _broadcast_col_from_row(
                    jnp.where(is_dr1, disc_b, jnp.float32(-1.0e30))
                )  # [128, 128]
                mx_ev = jnp.max(dr_val_col[0:64, :], axis=0, keepdims=True)
                mx_od = jnp.max(dr_val_col[64:128, :], axis=0, keepdims=True)
                dmax1 = jnp.where(col1 < jnp.int32(64), mx_ev, mx_od)
                de_arg = jnp.where(
                    is_dr1, (disc_b - dmax1) * jnp.float32(100.0), jnp.float32(-1000.0)
                )
                dw_un = jnp.where(is_dr1, jnp.exp(de_arg), jnp.float32(0.0))
                dw_col = _broadcast_col_from_row(dw_un)
                sm_ev = jnp.sum(dw_col[0:64, :], axis=0, keepdims=True)
                sm_od = jnp.sum(dw_col[64:128, :], axis=0, keepdims=True)
                dsum1 = jnp.where(col1 < jnp.int32(64), sm_ev, sm_od)
                dw = jnp.where(
                    dsum1 > jnp.float32(0.0),
                    dw_un / jnp.maximum(dsum1, jnp.float32(1.0e-30)),
                    jnp.float32(0.0),
                )
                dt_c1 = jnp.clip(first_t, jnp.int32(0), jnp.int32(t_max - 1))
                dt_col = _broadcast_col_from_row(dt_c1)
                dw_norm_col = _broadcast_col_from_row(dw)
                # Scatter-sum dw into t = 0..127 (axis=0 sum over 64 actions -> [1, 128] each!).
                dwt_ev = jnp.sum(
                    jnp.where(dt_col[0:64, :] == col64, dw_norm_col[0:64, :], jnp.float32(0.0)),
                    axis=0,
                    keepdims=True,
                )
                dwt_od = jnp.sum(
                    jnp.where(dt_col[64:128, :] == col64, dw_norm_col[64:128, :], jnp.float32(0.0)),
                    axis=0,
                    keepdims=True,
                )

                # 2. span_w_T [T_slot, 128] + disc_w_t in cols 63 / 127 -> CZ = Z @ W!
                b_ev_col = _broadcast_col_from_row(b_ev)  # [128, 128]
                b_od_col = _broadcast_col_from_row(b_od)
                dwt_ev_col = _broadcast_col_from_row(dwt_ev)
                dwt_od_col = _broadcast_col_from_row(dwt_od)
                rf_64 = jnp.broadcast_to(rep_first_t, (64, 128))
                rc_64 = jnp.broadcast_to(rep_cnt_t, (64, 128))
                r_end_64 = rf_64 + rc_64

                if g_pack == 4:
                    # T_slot = 64: g_ev in [0:64, 0:64], g_od in [64:128, 64:128] of w_mat_0.
                    in_s = (row64 >= rf_64) & (row64 < r_end_64) & (row64 < jnp.int32(t_max))
                    sb = jnp.where(col64 < jnp.int32(64), b_ev_col[0:64, :], b_od_col[0:64, :])
                    smax = jnp.max(jnp.where(in_s, sb, jnp.float32(-1.0e30)), axis=0, keepdims=True)
                    se = jnp.where(
                        in_s,
                        jnp.exp(
                            jnp.where(in_s, (sb - smax) * jnp.float32(100.0), jnp.float32(-1000.0))
                        ),
                        jnp.float32(0.0),
                    )
                    ssum = jnp.sum(se, axis=0, keepdims=True)
                    sw = se / jnp.maximum(ssum, jnp.float32(1.0e-30))
                    w_top = jnp.where(
                        col64 == jnp.int32(63),
                        dwt_ev_col[0:64, :],
                        jnp.where(col64 < jnp.int32(a_max), sw, jnp.float32(0.0)),
                    )
                    w_bot = jnp.where(
                        col64 == jnp.int32(127),
                        dwt_od_col[0:64, :],
                        jnp.where(
                            (col64 >= jnp.int32(64)) & (col64 < jnp.int32(64 + a_max)),
                            sw,
                            jnp.float32(0.0),
                        ),
                    )
                    w_mat_0[0:64, :] = w_top
                    w_mat_0[64:128, :] = w_bot
                    cz_buf[:, c0:c1] = _gemm_pallas(
                        cz_ref[0, slot4, :, c0:c1], w_mat_0[...], use_bf16=False, prec=head_prec
                    )
                elif g_pack == 2:
                    # T_slot = 128: two 64-row halves -> Dual-MXU Z_ev @ w_mat_0 + Z_od @ w_mat_1!
                    sub_i = slot4 * 2 + half_i
                    smax = jnp.full((1, 128), -1.0e30, dtype=jnp.float32)
                    for r_off in (0, 64):
                        tr = row64 + jnp.int32(r_off)
                        in_s = (tr >= rf_64) & (tr < r_end_64) & (tr < jnp.int32(t_max))
                        sb = jnp.where(
                            col64 < jnp.int32(64),
                            b_ev_col[r_off : r_off + 64, :],
                            b_od_col[r_off : r_off + 64, :],
                        )
                        smax = jnp.maximum(
                            smax,
                            jnp.max(
                                jnp.where(in_s, sb, jnp.float32(-1.0e30)), axis=0, keepdims=True
                            ),
                        )
                    ssum = jnp.zeros((1, 128), dtype=jnp.float32)
                    for r_off in (0, 64):
                        tr = row64 + jnp.int32(r_off)
                        in_s = (tr >= rf_64) & (tr < r_end_64) & (tr < jnp.int32(t_max))
                        sb = jnp.where(
                            col64 < jnp.int32(64),
                            b_ev_col[r_off : r_off + 64, :],
                            b_od_col[r_off : r_off + 64, :],
                        )
                        se = jnp.where(
                            in_s,
                            jnp.exp(
                                jnp.where(
                                    in_s, (sb - smax) * jnp.float32(100.0), jnp.float32(-1000.0)
                                )
                            ),
                            jnp.float32(0.0),
                        )
                        w_mat_0[r_off : r_off + 64, :] = se
                        ssum = ssum + jnp.sum(se, axis=0, keepdims=True)
                    for r_off in (0, 64):
                        se = w_mat_0[r_off : r_off + 64, :]
                        sw = se / jnp.maximum(ssum, jnp.float32(1.0e-30))
                        w_mat_0[r_off : r_off + 64, :] = jnp.where(
                            col64 == jnp.int32(63),
                            dwt_ev_col[r_off : r_off + 64, :],
                            jnp.where(col64 < jnp.int32(a_max), sw, jnp.float32(0.0)),
                        )
                        w_mat_1[r_off : r_off + 64, :] = jnp.where(
                            col64 == jnp.int32(127),
                            dwt_od_col[r_off : r_off + 64, :],
                            jnp.where(
                                (col64 >= jnp.int32(64)) & (col64 < jnp.int32(64 + a_max)),
                                sw,
                                jnp.float32(0.0),
                            ),
                        )
                    ch_buf[:, c0:c1] = _gemm_pallas(
                        cz_ref[0, sub_i, :, 0:128], w_mat_0[...], use_bf16=False, prec=head_prec
                    )
                    bn_buf[:, c0:c1] = _gemm_pallas(
                        cz_ref[0, sub_i, :, 128:256], w_mat_1[...], use_bf16=False, prec=head_prec
                    )
                    for r0 in range(0, 256, 32):
                        cz_buf[r0 : r0 + 32, c0:c1] = (
                            ch_buf[r0 : r0 + 32, c0:c1] + bn_buf[r0 : r0 + 32, c0:c1]
                        )
                else:
                    # g_pack == 8 (T_slot = 32): g_ev at ev_off..ev_off+32, g_od at od_off..od_off+32.
                    row32 = lax.broadcasted_iota(jnp.int32, (32, 128), 0)
                    rf_32 = jnp.broadcast_to(rep_first_t, (32, 128))
                    r_end_32 = rf_32 + jnp.broadcast_to(rep_cnt_t, (32, 128))
                    in_s = (row32 >= rf_32) & (row32 < r_end_32) & (row32 < jnp.int32(t_max))
                    sb = jnp.where(col32 < jnp.int32(64), b_ev_col[0:32, :], b_od_col[0:32, :])
                    smax = jnp.max(jnp.where(in_s, sb, jnp.float32(-1.0e30)), axis=0, keepdims=True)
                    se = jnp.where(
                        in_s,
                        jnp.exp(
                            jnp.where(in_s, (sb - smax) * jnp.float32(100.0), jnp.float32(-1000.0))
                        ),
                        jnp.float32(0.0),
                    )
                    ssum = jnp.sum(se, axis=0, keepdims=True)
                    sw = se / jnp.maximum(ssum, jnp.float32(1.0e-30))
                    w_ev = jnp.where(
                        col32 == jnp.int32(63),
                        dwt_ev_col[0:32, :],
                        jnp.where(col32 < jnp.int32(a_max), sw, jnp.float32(0.0)),
                    )
                    w_od = jnp.where(
                        col32 == jnp.int32(127),
                        dwt_od_col[0:32, :],
                        jnp.where(
                            (col32 >= jnp.int32(64)) & (col32 < jnp.int32(64 + a_max)),
                            sw,
                            jnp.float32(0.0),
                        ),
                    )
                    w_mat_0[0:64, :] = z64_128
                    w_mat_0[64:128, :] = z64_128
                    ev_off = half_i * 64
                    w_mat_0[ev_off : ev_off + 32, :] = w_ev
                    w_mat_0[ev_off + 32 : ev_off + 64, :] = w_od
                    cz_buf[:, c0:c1] = _gemm_pallas(
                        cz_ref[0, 0, :, slot4 * 128 : (slot4 + 1) * 128],
                        w_mat_0[...],
                        use_bf16=False,
                        prec=head_prec,
                    )

                # 3. base_z via exact FP32 vperm (0 base_t_oh matmul!), mask by base_rep_valid.
                brv32 = jnp.broadcast_to(base_rep_valid1.astype(jnp.int32), (32, 128)) > jnp.int32(
                    0
                )
                if g_pack == 4:
                    bt32 = jnp.broadcast_to(base_t + g_off1, (32, 128))
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        bz = _vperm_axis1(cz_ref[0, slot4, r0:r1, c0:c1], bt32)
                        bn_buf[r0:r1, c0:c1] = jnp.where(brv32, bz, jnp.float32(0.0))
                elif g_pack == 2:
                    sub_i = slot4 * 2 + half_i
                    bt32 = jnp.broadcast_to(base_t, (32, 128))
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        bz_e = _vperm_axis1(cz_ref[0, sub_i, r0:r1, 0:128], bt32)
                        bz_o = _vperm_axis1(cz_ref[0, sub_i, r0:r1, 128:256], bt32)
                        bn_buf[r0:r1, c0:c1] = jnp.where(
                            brv32, jnp.where(col32 < jnp.int32(64), bz_e, bz_o), jnp.float32(0.0)
                        )
                else:
                    ev_off = half_i * 64
                    off_g = jnp.where(
                        col1 < jnp.int32(64), jnp.int32(ev_off), jnp.int32(ev_off + 32)
                    )
                    bt32 = jnp.broadcast_to(base_t + off_g, (32, 128))
                    for r0 in range(0, 256, 32):
                        r1 = r0 + 32
                        bz = _vperm_axis1(
                            cz_ref[0, 0, r0:r1, slot4 * 128 : (slot4 + 1) * 128], bt32
                        )
                        bn_buf[r0:r1, c0:c1] = jnp.where(brv32, bz, jnp.float32(0.0))

                # Build aux_in [128, 128] (rows 0..59 = ae_k, rows 60..65 = kind_oh).
                ae_16 = ae_ref[0, slot4, 0:16, c0:c1]
                k_eq = [
                    (kind1 == jnp.int32(ki)).astype(jnp.float32) for ki in range(EPS_GATE_KINDS)
                ]
                aux_rows: list[jax.Array] = []
                for ki in range(EPS_GATE_KINDS):
                    km = k_eq[ki]
                    for j_i in range(10):
                        aux_rows.append(ae_16[j_i : j_i + 1, :] * km)
                for ki in range(EPS_GATE_KINDS):
                    aux_rows.append(k_eq[ki])
                z1_aux = jnp.zeros((1, 128), dtype=jnp.float32)
                while len(aux_rows) < 72:
                    aux_rows.append(z1_aux)
                for rb in range(0, 72, 8):
                    aux_buf[rb : rb + 8, c0:c1] = _pack_8_rows(*aux_rows[rb : rb + 8])

            # RMSNorm CZ (ch_norm + bar_norm) and base_z_norm + select b_norm & apply is_gate mask.
            _rmsnorm_256_vmem(cz_buf, ch_buf, g_norm_ref, 0, 256)
            _rmsnorm_256_vmem(bn_buf, bn_buf, g_norm_ref, 0, 256)
            for half_i in (0, 1):
                c0 = half_i * 128
                c1 = c0 + 128
                ac = ac_ref[0, slot4, 0:8, c0:c1]
                role = ac[3:4, :]
                n_act = jnp.where(
                    col1 < jnp.int32(64),
                    na_ref[pid, slot4 * 4 + half_i * 2],
                    na_ref[pid, slot4 * 4 + half_i * 2 + 1],
                )
                act_valid1 = (ai_loc1 < jnp.int32(a_max)) & (ai_loc1 < n_act)
                is_gate1 = act_valid1 & (role >= jnp.int32(1)) & (role <= jnp.int32(6))
                use_base1 = (role == jnp.int32(1)) | (role == jnp.int32(2)) | (role == jnp.int32(5))
                m_gate32 = jnp.broadcast_to(is_gate1.astype(jnp.int32), (32, 128)) > jnp.int32(0)
                m_base32 = jnp.broadcast_to(use_base1.astype(jnp.int32), (32, 128)) > jnp.int32(0)
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    ch_s = ch_buf[r0:r1, c0:c1]
                    bar_s = _vperm_axis1(ch_s, bar_idx32)
                    bn_s = jnp.where(m_base32, bn_buf[r0:r1, c0:c1], bar_s)
                    ch_buf[r0:r1, c0:c1] = jnp.where(m_gate32, ch_s, jnp.float32(0.0))
                    bn_buf[r0:r1, c0:c1] = jnp.where(m_gate32, bn_s, jnp.float32(0.0))

        def _finish_4g_cohort(slot4: int, gh_buf: Any, aux_res_buf: Any, meta_buf: Any) -> None:
            g_base = slot4 * 4
            g_ex_b = g_ex_bias_ref[...]  # [16, 128]
            z1_f = jnp.zeros((1, 128), dtype=jnp.float32)
            for half_i in (0, 1):
                c0 = half_i * 128
                c1 = c0 + 128
                meta = meta_buf[0:8, c0:c1]
                kind1 = meta[0:1, :].astype(jnp.int32)
                is_gate1 = meta[1:2, :] > jnp.float32(0.5)
                rep_b = meta[2:3, :]
                base_b = meta[3:4, :]
                brv_f = meta[4:5, :]

                k32 = jnp.broadcast_to(kind1, (32, 128))
                st0_idx32 = jnp.where(
                    col32 < jnp.int32(64),
                    jnp.int32(g_base + half_i * 2),
                    jnp.int32(g_base + half_i * 2 + 1),
                )
                m_gate32 = jnp.broadcast_to(is_gate1.astype(jnp.int32), (32, 128)) > jnp.int32(0)

                acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    st0_s = jnp.where(
                        m_gate32,
                        _vperm_axis1(st0_t_buf[r0:r1, :], st0_idx32),
                        jnp.float32(0.0),
                    )
                    u = _silu_f32(
                        gh_buf[r0:r1, c0:c1]
                        + st0_s
                        + g_hid_b_ref[r0:r1, :]
                        + aux_res_buf[r0:r1, c0:c1],
                        use_exact=(head_prec == lax.Precision.HIGHEST),
                    )
                    go_v = _vperm_axis1(g_out_ref[r0:r1, :], k32)
                    acc8 = acc8 + _sum8_32(u * go_v)
                g_out_sel = jnp.sum(acc8, axis=0, keepdims=True)

                # Exact FP32 g_exact_out + g_out_bias via 16-row vperm.
                k16 = jnp.broadcast_to(kind1, (16, 128))
                ex_b_sel = _vperm_axis1(g_ex_b, k16)  # rows 0..9 = g_exact_out, row 10 = bias
                ae_16 = ae_ref[0, slot4, 0:16, c0:c1]
                g_ex_sel = jnp.sum(ae_16[0:8, :] * ex_b_sel[0:8, :], axis=0, keepdims=True) + (
                    ae_16[8:9, :] * ex_b_sel[8:9, :] + ae_16[9:10, :] * ex_b_sel[9:10, :]
                )
                g_bias_sel = ex_b_sel[10:11, :]
                delta = jnp.where(is_gate1, g_bias_sel + g_out_sel + g_ex_sel, jnp.float32(0.0))

                out_vals_ref[slot4, 0:8, c0:c1] = _pack_8_rows(
                    delta, rep_b, base_b, brv_f, z1_f, z1_f, z1_f, z1_f
                )

        # Dual-MXU across Cohort A (games 0..3) and Cohort B (games 4..7)!
        _prep_4g_cohort(0, cz_a, ch_a, bn_a, aux_in_a, meta_a)
        _prep_4g_cohort(1, cz_b, ch_b, bn_b, aux_in_b, meta_b)

        gh_a[...] = _gemm_pallas(w_gh0_ref[...], ch_a[...], use_bf16=False, prec=head_prec)
        gh_b[...] = _gemm_pallas(w_gh0_ref[...], ch_b[...], use_bf16=False, prec=head_prec)
        ch_a[...] = _gemm_pallas(w_gh1_ref[...], bn_a[...], use_bf16=False, prec=head_prec)
        ch_b[...] = _gemm_pallas(w_gh1_ref[...], bn_b[...], use_bf16=False, prec=head_prec)
        for c0 in (0, 128):
            c1 = c0 + 128
            for r0 in range(0, 256, 32):
                r1 = r0 + 32
                gh_a[r0:r1, c0:c1] = gh_a[r0:r1, c0:c1] + ch_a[r0:r1, c0:c1]
                gh_b[r0:r1, c0:c1] = gh_b[r0:r1, c0:c1] + ch_b[r0:r1, c0:c1]
        bn_a[...] = _gemm_pallas(w_aux_ref[...], aux_in_a[...], use_bf16=False, prec=head_prec)
        bn_b[...] = _gemm_pallas(w_aux_ref[...], aux_in_b[...], use_bf16=False, prec=head_prec)

        _finish_4g_cohort(0, gh_a, bn_a, meta_a)
        _finish_4g_cohort(1, gh_b, bn_b, meta_b)

    scratch_shapes = (
        pltpu.VMEM((128, 128), jnp.float32),  # w_mat_0
        pltpu.VMEM((128, 128), jnp.float32),  # w_mat_1
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # cz_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # ch_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # bn_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # gh_a
        pltpu.VMEM((128, 256), jnp.float32),  # aux_in_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # cz_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # ch_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # bn_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # gh_b
        pltpu.VMEM((128, 256), jnp.float32),  # aux_in_b
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # st0_t_buf
        pltpu.VMEM((8, 256), jnp.float32),  # meta_a
        pltpu.VMEM((8, 256), jnp.float32),  # meta_b
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_vals = pl.pallas_call(
        _kernel,
        name=f"eps_vgh_fused_t{t_max}_a{a_max}_gp{g_pack}",
        out_shape=jax.ShapeDtypeStruct((n_sp4, 8, 256), jnp.float32),
        grid=(n_oct,),
        in_specs=[
            pl.BlockSpec((1, n_z_per_oct, EPS_HIDDEN, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, n_z_per_oct, 8, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((8, EPS_HIDDEN), lambda i: (i, 0)),
            pl.BlockSpec((1, 2, 8, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, 2, 16, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, 128), lambda i: (0, 0)),
            pl.BlockSpec((16, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((2, 8, 256), lambda i: (i, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=32,
            fuse_transposed_lhs=False,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        cz_in,
        bv_in,
        st0_proj,
        ac_4g,
        ae_4g,
        w_gh0_t,
        w_gh1_t,
        w_aux_t,
        g_norm_t,
        g_hid_b_t,
        g_out_t,
        g_ex_bias,
        na_smem,
    )
    # Unpack [n_sp4, 8, 4, 64] -> [bsz, a_max] for (delta_val, rep_b, base_b, base_rep_valid).
    ov = jnp.transpose(out_vals.reshape(n_sp4, 8, 4, 64), (0, 2, 1, 3)).reshape(b_pad, 8, 64)
    ov_b = ov[:bsz, :, :a_max]
    return ov_b[:, 0, :], ov_b[:, 1, :], ov_b[:, 2, :], ov_b[:, 3, :] > jnp.float32(0.5)


def estimate_epsilon_vmem_bytes(
    *,
    bsz: int,
    e_max: int,
    t_max: int,
    bt: int | None = None,
) -> dict[str, dict[str, int]]:
    """Compute exact VMEM budgets (explicit + worst-case 2x double-buffered BlockSpecs)."""
    s_len = EPS_FIXED + e_max
    s8 = _align_up(s_len, 8)
    s128 = _align_up(s_len, 128)
    ev_rows = max(8, s8 - 32)
    rel_pinned = (EPS_HEADS * 40 * 128 + EPS_HEADS * 128) * 4

    def _rel_budget(q_len: int) -> dict[str, int]:
        if s_len <= 128:
            if q_len <= 64:
                n_sp = _align_up(bsz, 4) // 4
                eff_sp = _choose_bt(n_sp, 2 if bt is None else max(1, bt // 4))
                io_stream = (
                    eff_sp * EPS_HEADS * EPS_HEAD_DIM * 256 * 4 * 2  # q + out
                    + eff_sp * 4 * EPS_HEADS * EPS_HEAD_DIM * 128 * 4 * 2  # k + v
                    + eff_sp * (4 * 16 * 128 + 16 * 256) * 4  # attr_k + attr_q
                )
                scratch = (
                    128 * 256
                    + EPS_HEADS * 40 * 256
                    + 2 * (512 * 256 * 2 + 256 * 256 * 2 + 128 * 256 * 2)
                    + 2 * s8 * 128
                    + 2 * 2 * ev_rows * 128
                ) * 4
            else:
                n_sp = _align_up(bsz, 2) // 2
                eff_sp = _choose_bt(n_sp, 4 if bt is None else max(1, bt // 2))
                io_stream = (
                    eff_sp * 2 * EPS_HEADS * EPS_HEAD_DIM * 128 * 4 * 4  # q, k, v, out
                    + eff_sp * 2 * 16 * 128 * 4  # attr
                )
                scratch = (
                    128 * 256
                    + EPS_HEADS * 40 * 256
                    + 2 * (256 * 256 * 4 + 64 * 256 * 2)
                    + 2 * s8 * 128
                    + 2 * 2 * ev_rows * 128
                ) * 4
        elif q_len <= 64:
            n_sp = _align_up(bsz, 2) // 2
            eff_sp = _choose_bt(n_sp, 2 if bt is None else max(1, bt // 2))
            io_stream = (
                eff_sp * EPS_HEADS * EPS_HEAD_DIM * 128 * 4 * 2
                + eff_sp * 2 * EPS_HEADS * EPS_HEAD_DIM * s128 * 4 * 2
                + eff_sp * (2 * 16 * s128 + 16 * 128) * 4
            )
            scratch = (
                128 * 128
                + EPS_HEADS * 40 * 128
                + 2 * (128 * s128 + 128 * 128 + s128 * 128 * 2 + 32 * s128 + 32 * 128)
                + s8 * 128
                + 2 * ev_rows * 128
            ) * 4
        else:
            q128 = _align_up(q_len, 128)
            eff_bt = _choose_bt(bsz, 4) if bt is None else int(bt)
            io_stream = (
                eff_bt * EPS_HEADS * EPS_HEAD_DIM * q128 * 4 * 2
                + eff_bt * EPS_HEADS * EPS_HEAD_DIM * s128 * 4 * 2
                + eff_bt * 16 * s128 * 4
            )
            scratch = (
                128 * q128
                + EPS_HEADS * 40 * q128
                + 2 * (64 * q128 + 64 * s128 + 2 * s128 * q128)
                + s8 * 128
                + 2 * ev_rows * q128
            ) * 4
        return {
            "io_single_bytes": io_stream,
            "pinned_bytes": rel_pinned,
            "scratch_bytes": scratch,
            "total_single_bytes": io_stream + rel_pinned + scratch,
            "total_db_bytes": 2 * io_stream + rel_pinned + scratch,
        }

    eff_t = min(t_max, 128)
    _, g_pack, _, n_hgrp, m_grp, k_grp = _cand_pack_params(eff_t)
    n_super = _align_up(bsz, g_pack) // g_pack
    eff_st = _choose_bt(n_super, 4 if bt is None else max(1, bt // g_pack))
    cand_io = (
        eff_st * EPS_HEADS * EPS_HEAD_DIM * 256 * 4 * 2  # q + out
        + eff_st * n_hgrp * 40 * k_grp * 4 * 2  # kf + vf
        + eff_st * 40 * 256 * 4  # tc
    )
    cand_pinned = (4 * 32 * 256 + EPS_HEAD_DIM * EPS_HEADS * 128) * 4
    cand_scratch = (
        3 * 128 * 128
        + 2 * 256 * 256
        + 128 * 128
        + EPS_HEADS * 40 * 256
        + 2 * (m_grp * k_grp + 2 * k_grp * 256 + m_grp * 256)
        + n_hgrp * m_grp * 256
        + EPS_HEADS * EPS_HEAD_DIM * 256
        + 40 * EPS_HEADS * 128
        + EPS_HEAD_DIM * EPS_HEADS * 128
    ) * 4
    # SOL-P10 fused kernel budgets (all strictly <= 16 MiB DB VMEM, int16 rel_attr DMA).
    b_pad8 = _align_up(bsz, 8)
    bg_emb = _choose_bt(b_pad8, 16 if s_len <= 128 else 8)
    n_t_256 = bg_emb // 4
    e_per_blk = 4 if e_max <= 32 else (2 if e_max <= 64 else 1)
    n_e_256 = (bg_emb // e_per_blk) // 2 if e_max > 0 else 1
    n_scl_rows = 16 if e_max > 0 else 8
    n_ra_256 = (bg_emb // 2) if s128 == 128 else bg_emb
    k_g = _CAT_PAD_G + 16
    k_p = _CAT_PAD_P + 8
    k_t = _CAT_PAD_T + 8
    k_e = _CAT_PAD_E + 8
    emb_io = (
        (24 + n_t_256 * 24 + n_e_256 * 16 + n_scl_rows) * 256 * 4
        + n_ra_256 * 16 * 256 * 2
        + bg_emb * (EPS_HIDDEN + 16) * s128 * 4
    )
    emb_pinned = (k_g + k_p + k_t + k_e) * EPS_HIDDEN * 4
    emb_scratch = (k_p * 128 + (k_t + k_e) * 256 + EPS_HIDDEN * 128 + 4 * EPS_HIDDEN * 256) * 4

    enc_w_pinned = (384 * 256 + 256 * 128 + 512 * 256 + 256 * 512 + 1920 * 128) * 4 + rel_pinned
    if s_len <= 128:
        eff_q0 = _choose_bt(b_pad8 // 4, 2)
        enc0_f_io = (eff_q0 * 4 * (2 * EPS_HIDDEN + 16) * 128) * 4
        enc0_f_scratch = (
            2 * (EPS_HIDDEN * 256 * 2 + 384 * 256 + EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + 128 * 256
            + EPS_HEADS * 40 * 256
            + 2 * (256 * 256 * 4 + 64 * 256 * 2)
            + 2 * s8 * 128
            + 2 * 2 * ev_rows * 128
        ) * 4
        enc1_f_io = (8 * (EPS_HIDDEN + 16) * 128 + 2 * 2 * EPS_HIDDEN * 256 + 8 * EPS_HIDDEN) * 4
        enc1_f_scratch = (
            2 * (EPS_HIDDEN * 256 * 2 + EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + 2 * EPS_HIDDEN * 256
            + EPS_ATTN_DIM * 256
            + 16 * 256
            + EPS_HIDDEN * 128
            + 128 * 256
            + EPS_HEADS * 40 * 256
            + 2 * (512 * 256 * 2 + 256 * 256 * 2 + 128 * 256 * 2)
            + 2 * s8 * 128
            + 2 * 2 * ev_rows * 128
        ) * 4
    else:
        eff_p0 = _choose_bt(b_pad8 // 2, 2)
        enc0_f_io = (eff_p0 * 2 * (2 * EPS_HIDDEN + 16) * s128) * 4
        enc0_f_scratch = (
            2 * (EPS_HIDDEN * 256 * 2 + 384 * 256 + EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + 128 * s128
            + EPS_HEADS * 40 * s128
            + 2 * (64 * s128 * 2 + 2 * s128 * s128)
            + s8 * 128
            + 2 * ev_rows * s128
        ) * 4
        enc1_f_io = (8 * (EPS_HIDDEN + 16) * s128 + 2 * 2 * EPS_HIDDEN * 256 + 8 * EPS_HIDDEN) * 4
        enc1_f_scratch = (
            2 * (EPS_HIDDEN * 256 * 2 + EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + 2 * EPS_HIDDEN * s128
            + EPS_ATTN_DIM * 128
            + EPS_HIDDEN * 128 * 2
            + 16 * 128
            + 128 * 128
            + EPS_HEADS * 40 * 128
            + 2 * (128 * s128 + 128 * 128 + 2 * s128 * 128 + 32 * s128 + 32 * 128)
            + s8 * 128
            + 2 * ev_rows * 128
        ) * 4
    enc1_w_pinned = enc_w_pinned + (2 * 256 * 256 + 512 * 128) * 4

    n_sup8 = b_pad8 // g_pack
    eff_st_f = _choose_bt(n_sup8, 2)
    n_kv_f = eff_st_f * 2 if g_pack == 8 else (eff_st_f if g_pack == 4 else 1)
    k_c = _CAT_PAD_C + 16
    cand_f_io = (
        2 * n_kv_f * EPS_HIDDEN * 256 + eff_st_f * (40 + 24 + 16 + EPS_HIDDEN + 8) * 256
    ) * 4
    cand_f_pinned = (
        cand_pinned
        + (
            k_c * EPS_HIDDEN
            + 128 * 256
            + 256 * 128
            + 512 * 256
            + 256 * 512
            + 256 * 256
            + 2688 * 128
            + 8 * 128
        )
        * 4
    )
    cand_f_scratch = (
        cand_scratch
        + (
            2 * (2 * EPS_HIDDEN * 256 + 2 * EPS_ATTN_DIM * 256 + EPS_FFN * 256)
            + k_c * 256
            + EPS_HEADS * EPS_HEAD_DIM * 256
            + 40 * EPS_HEADS * 128
            - EPS_HEAD_DIM * EPS_HEADS * 128
        )
        * 4
    )

    n_z_oct = 8 // g_pack
    vgh_io = (n_z_oct * (EPS_HIDDEN + 8) * 256 + 8 * EPS_HIDDEN + 2 * (8 + 16 + 8) * 256) * 4
    vgh_pinned = (2 * EPS_HIDDEN * EPS_HIDDEN + 4 * EPS_HIDDEN * 128 + 16 * 128) * 4
    vgh_scratch = (
        2 * 128 * 128 + 2 * (4 * EPS_HIDDEN * 256 + 128 * 256 + 8 * 256) + EPS_HIDDEN * 128
    ) * 4

    def _entry(io_b: int, pin_b: int, scr_b: int) -> dict[str, int]:
        return {
            "io_single_bytes": io_b,
            "pinned_bytes": pin_b,
            "scratch_bytes": scr_b,
            "total_single_bytes": io_b + pin_b + scr_b,
            "total_db_bytes": 2 * io_b + pin_b + scr_b,
        }

    return {
        "enc0_rel_self_attn": _rel_budget(s_len),
        "enc1_rel_self_attn": _rel_budget(EPS_FIXED),
        "cand_cross_attn": _entry(cand_io, cand_pinned, cand_scratch),
        "state_embed_fused": _entry(emb_io, emb_pinned, emb_scratch),
        "enc0_fused": _entry(enc0_f_io, enc_w_pinned, enc0_f_scratch),
        "enc1_fused": _entry(enc1_f_io, enc1_w_pinned, enc1_f_scratch),
        "cand_dv_fused": _entry(cand_f_io, cand_f_pinned, cand_f_scratch),
        "value_graph_head_fused": _entry(vgh_io, vgh_pinned, vgh_scratch),
    }


def eps_pack_2d_spec(
    bsz: int,
    max_ev: int,
    max_tr: int,
    max_act: int,
) -> dict[str, Any]:
    """Compute exact 8-row-aligned, 256-col `T(8,128)`-native 2D packing layout for Epsilon TPU.

    Every tensor slice along `axis=0` starts and ends on a multiple of 8 rows with minor dim 256,
    allowing zero-copy HBM slicing directly into `eps_state_embed_pallas`,
    `eps_cand_dv_fused_pallas`, and `eps_value_graph_head_pallas` (0 `T(1024)->T(8,128)` reshapes,
    0 XLA transposes/pads/concats).
    """
    if max_ev > 128 or max_tr > 128 or max_act > 63:
        raise ValueError(
            f"eps_pack_2d_spec requires E<=128, T<=128, A<=63; got {(max_ev, max_tr, max_act)}"
        )
    s_len = EPS_FIXED + max_ev
    s128 = _align_up(s_len, 128)
    s_chunks = s128 // 128
    b_pad = _align_up(bsz, 8)
    bg = _choose_bt(b_pad, 16 if s_len <= 128 else 8)
    n_tiles = b_pad // bg
    n_t_256 = bg // 4
    has_e = max_ev > 0
    e_per_blk = 4 if max_ev <= 32 else (2 if max_ev <= 64 else 1)
    e_slot = 128 // e_per_blk
    n_e_blk = bg // e_per_blk if has_e else 2
    n_e_256 = n_e_blk // 2
    n_scl_rows = 16 if has_e else 8
    n_ra_256 = (bg // 2) if s_chunks == 1 else bg
    t_slot, g_pack, _, _, _, _ = _cand_pack_params(max_tr)
    n_super = b_pad // g_pack
    n_sp4 = b_pad // 4
    n_oct = b_pad // 8
    n_b256 = max(1, (b_pad + 255) // 256)
    n_meta_rows = _align_up(2 * n_b256, 8)

    def _pack_rows(
        items: tuple[tuple[str, int, tuple[int, ...]], ...],
    ) -> tuple[dict[str, tuple[int, int, tuple[int, ...]]], int]:
        cur = 0
        out: dict[str, tuple[int, int, tuple[int, ...]]] = {}
        for name, n_rows, shp in items:
            out[name] = (cur, cur + n_rows, shp)
            cur += n_rows
        return out, cur

    i32_slices, total_i32_rows = _pack_rows(
        (
            ("gp_cat", n_tiles * 24, (n_tiles, 24, 256)),
            ("t_cat", n_tiles * n_t_256 * 24, (n_tiles, n_t_256, 24, 256)),
            (
                "e_cat",
                n_tiles * n_e_256 * 16 if has_e else 0,
                (n_tiles, n_e_256, 16, 256),
            ),
            ("tc_st", n_super * 40, (n_super, 40, 256)),
            ("cand_cat_st", n_super * 24, (n_super, 24, 256)),
            ("ac_4g", n_sp4 * 8, (n_oct, 2, 8, 256)),
            ("meta", n_meta_rows, (n_meta_rows, 256)),
        )
    )
    f32_slices, total_f32_rows = _pack_rows(
        (
            ("scl_st", n_tiles * n_scl_rows, (n_tiles, n_scl_rows, 256)),
            ("cand_cont_st", n_super * 16, (n_super, 16, 256)),
            ("ae_4g", n_sp4 * 16, (n_oct, 2, 16, 256)),
        )
    )
    i16_slices, total_i16_rows = _pack_rows(
        (("ra_i16", n_tiles * n_ra_256 * 16, (n_tiles, n_ra_256, 16, 256)),)
    )
    return {
        "bsz": bsz,
        "b_pad": b_pad,
        "max_ev": max_ev,
        "max_tr": max_tr,
        "max_act": max_act,
        "s_len": s_len,
        "s128": s128,
        "s_chunks": s_chunks,
        "bg": bg,
        "n_tiles": n_tiles,
        "n_t_256": n_t_256,
        "e_per_blk": e_per_blk,
        "e_slot": e_slot,
        "n_e_256": n_e_256,
        "n_scl_rows": n_scl_rows,
        "n_ra_256": n_ra_256,
        "t_slot": t_slot,
        "g_pack": g_pack,
        "n_super": n_super,
        "n_sp4": n_sp4,
        "n_oct": n_oct,
        "n_b256": n_b256,
        "i32_slices": i32_slices,
        "f32_slices": f32_slices,
        "i16_slices": i16_slices,
        "i32_shape": (total_i32_rows, 256),
        "f32_shape": (total_f32_rows, 256),
        "i16_shape": (total_i16_rows, 256),
    }


def pack_eps_dict_to_2d(batch: dict[str, Any]) -> dict[str, Any]:
    """Pack a standard 18-key Epsilon dict into 3 `T(8,128)`-native `[R, 256]` NumPy arrays."""
    rc = np.asarray(batch["round_cat"], dtype=np.int32)
    rs = np.asarray(batch["round_scalar"], dtype=np.float32).reshape(rc.shape[0])
    sc = np.asarray(batch["seat_cat"], dtype=np.int32)
    ss = np.asarray(batch["seat_scalar"], dtype=np.float32).reshape(rc.shape[0], 4, 2)
    tc = np.asarray(batch["tile_cat"], dtype=np.int32)
    ec = np.asarray(batch["event_cat"], dtype=np.int32)
    es = np.asarray(batch["event_scalar"], dtype=np.float32).reshape(rc.shape[0], ec.shape[1])
    ne = np.asarray(batch["n_events"], dtype=np.int32).reshape(rc.shape[0])
    ra = np.asarray(batch["rel_attr"], dtype=np.int16)
    tcat = np.asarray(batch["trans_cat"], dtype=np.int32)
    tscl = np.asarray(batch["trans_scalar"], dtype=np.float32)
    tcod = np.asarray(batch["trans_code"], dtype=np.int32)
    dex = np.asarray(batch["discard_exact"], dtype=np.float32)
    acol = np.asarray(batch["action_col"], dtype=np.int32)
    aex = np.asarray(batch["action_exact"], dtype=np.float32)
    prio = np.asarray(batch["prior"], dtype=np.float32)
    nact = np.asarray(batch["n_actions"], dtype=np.int32).reshape(rc.shape[0])

    bsz = int(rc.shape[0])
    max_ev = int(ec.shape[1])
    max_tr = int(tcat.shape[1])
    max_act = int(acol.shape[1])
    sp = eps_pack_2d_spec(bsz, max_ev, max_tr, max_act)
    b_pad = int(sp["b_pad"])
    bg = int(sp["bg"])
    n_tiles = int(sp["n_tiles"])
    n_t_256 = int(sp["n_t_256"])
    e_slot = int(sp["e_slot"])
    n_e_256 = int(sp["n_e_256"])
    s_len = int(sp["s_len"])
    s_chunks = int(sp["s_chunks"])
    n_ra_256 = int(sp["n_ra_256"])
    t_slot = int(sp["t_slot"])
    n_super = int(sp["n_super"])
    n_oct = int(sp["n_oct"])
    n_b256 = int(sp["n_b256"])

    def _pad_np(x: np.ndarray) -> np.ndarray:
        if x.shape[0] == b_pad:
            return x
        return np.pad(x, ((0, b_pad - x.shape[0]),) + ((0, 0),) * (x.ndim - 1))

    i32_2d = np.zeros(sp["i32_shape"], dtype=np.int32)
    f32_2d = np.zeros(sp["f32_shape"], dtype=np.float32)
    i16_2d = np.zeros(sp["i16_shape"], dtype=np.int16)

    # 1. gp_cat [n_tiles, 24, 256]
    r0, r1, shp = sp["i32_slices"]["gp_cat"]
    gp = i32_2d[r0:r1].reshape(shp)
    gp[:, 0:21, 0:bg] = np.transpose(_pad_np(rc).reshape(n_tiles, bg, 21), (0, 2, 1))
    gp[:, 0:21, 128 + 16 : 128 + 16 + bg * 4] = np.transpose(
        _pad_np(sc).reshape(n_tiles, bg * 4, 21), (0, 2, 1)
    )

    # 2. t_cat [n_tiles, n_t_256, 24, 256]
    r0, r1, shp = sp["i32_slices"]["t_cat"]
    t_v = i32_2d[r0:r1].reshape(shp)
    tc_4 = np.transpose(_pad_np(tc).reshape(n_tiles, n_t_256, 2, 68, 18), (0, 1, 4, 2, 3))
    t_v[:, :, 0:18, 0:68] = tc_4[:, :, :, 0, :]
    t_v[:, :, 0:18, 128 : 128 + 68] = tc_4[:, :, :, 1, :]

    # 3. e_cat [n_tiles, n_e_256, 16, 256]
    if max_ev > 0:
        r0, r1, shp = sp["i32_slices"]["e_cat"]
        e_v = i32_2d[r0:r1].reshape(shp)
        ec_p = _pad_np(ec)
        if e_slot > max_ev:
            ec_p = np.pad(ec_p, ((0, 0), (0, e_slot - max_ev), (0, 0)))
        e_v[:, :, 0:12, :] = np.transpose(ec_p.reshape(n_tiles, n_e_256, 256, 12), (0, 1, 3, 2))

    # 4. tc_st [n_super, 40, 256] & cand_cat_st [n_super, 24, 256]
    r0, r1, shp = sp["i32_slices"]["tc_st"]
    tc_v = i32_2d[r0:r1].reshape(shp)
    tcod_p = _pad_np(tcod)
    if t_slot > max_tr:
        tcod_p = np.pad(tcod_p, ((0, 0), (0, t_slot - max_tr), (0, 0)))
    tc_v[:, 0:39, :] = np.transpose(tcod_p.reshape(n_super, 256, 39), (0, 2, 1))

    r0, r1, shp = sp["i32_slices"]["cand_cat_st"]
    cc_v = i32_2d[r0:r1].reshape(shp)
    tcat_p = _pad_np(tcat)
    if t_slot > max_tr:
        tcat_p = np.pad(tcat_p, ((0, 0), (0, t_slot - max_tr), (0, 0)))
    cc_v[:, 0:18, :] = np.transpose(tcat_p.reshape(n_super, 256, 18), (0, 2, 1))

    # 5. ac_4g [n_oct, 2, 8, 256]
    r0, r1, shp = sp["i32_slices"]["ac_4g"]
    ac_v = i32_2d[r0:r1].reshape(shp)
    ac_p = np.pad(_pad_np(acol), ((0, 0), (0, 64 - max_act), (0, 0)))
    ac_v[:, :, 0:6, :] = np.transpose(ac_p.reshape(n_oct, 2, 256, 6), (0, 1, 3, 2))

    # 6. meta [n_meta_rows, 256]: n_events then n_actions
    r0, r1, _ = sp["i32_slices"]["meta"]
    meta_v = i32_2d[r0:r1]
    meta_v[0:n_b256].reshape(-1)[:b_pad] = _pad_np(ne)
    meta_v[n_b256 : 2 * n_b256].reshape(-1)[:b_pad] = _pad_np(nact)

    # 7. scl_st [n_tiles, n_scl_rows, 256]
    r0, r1, shp = sp["f32_slices"]["scl_st"]
    scl_v = f32_2d[r0:r1].reshape(shp)
    scl_v[:, 0, 0:bg] = _pad_np(rs).reshape(n_tiles, bg)
    scl_v[:, 1:3, 128 + 16 : 128 + 16 + bg * 4] = np.transpose(
        _pad_np(ss).reshape(n_tiles, bg * 4, 2), (0, 2, 1)
    )
    if max_ev > 0:
        es_p = _pad_np(es)
        if e_slot > max_ev:
            es_p = np.pad(es_p, ((0, 0), (0, e_slot - max_ev)))
        scl_v[:, 8 : 8 + n_e_256, :] = es_p.reshape(n_tiles, n_e_256, 256)

    # 8. cand_cont_st [n_super, 16, 256] (rows 2..7 = trans_scalar, 8..15 = discard_exact)
    r0, r1, shp = sp["f32_slices"]["cand_cont_st"]
    cf_v = f32_2d[r0:r1].reshape(shp)
    tscl_p = _pad_np(tscl)
    dex_p = _pad_np(dex)
    if t_slot > max_tr:
        tscl_p = np.pad(tscl_p, ((0, 0), (0, t_slot - max_tr), (0, 0)))
        dex_p = np.pad(dex_p, ((0, 0), (0, t_slot - max_tr), (0, 0)))
    cf_v[:, 2:8, :] = np.transpose(tscl_p.reshape(n_super, 256, 6), (0, 2, 1))
    cf_v[:, 8:16, :] = np.transpose(dex_p.reshape(n_super, 256, 8), (0, 2, 1))

    # 9. ae_4g [n_oct, 2, 16, 256] (rows 0..9 = action_exact, row 10 = prior)
    r0, r1, shp = sp["f32_slices"]["ae_4g"]
    ae_v = f32_2d[r0:r1].reshape(shp)
    ae_p = np.pad(_pad_np(aex), ((0, 0), (0, 64 - max_act), (0, 0)))
    ae_v[:, :, 0:10, :] = np.transpose(ae_p.reshape(n_oct, 2, 256, 10), (0, 1, 3, 2))
    pr_p = np.pad(_pad_np(prio), ((0, 0), (0, 64 - max_act)))
    ae_v[:, :, 10, :] = pr_p.reshape(n_oct, 2, 256)

    # 10. ra_i16 [n_tiles, n_ra_256, 16, 256]
    r0, r1, shp = sp["i16_slices"]["ra_i16"]
    ra_v = i16_2d[r0:r1].reshape(shp)
    ra_p = np.transpose(_pad_np(ra), (0, 2, 1))  # [b_pad, 9, s_len]
    if s_chunks == 1:
        ra_pairs = ra_p.reshape(n_tiles, n_ra_256, 2, 9, s_len)
        ra_v[:, :, 0:9, 0:s_len] = ra_pairs[:, :, 0, :, :]
        ra_v[:, :, 0:9, 128 : 128 + s_len] = ra_pairs[:, :, 1, :, :]
    else:
        ra_v[:, :, 0:9, 0:s_len] = ra_p.reshape(n_tiles, bg, 9, s_len)

    return {
        "eps_i32_2d": i32_2d,
        "eps_f32_2d": f32_2d,
        "eps_i16_2d": i16_2d,
        "bsz": bsz,
        "max_ev": max_ev,
        "max_tr": max_tr,
        "max_act": max_act,
    }


__all__ = [
    "EPS_ATTN_DIM",
    "EPS_CAND_CODES",
    "EPS_FFN",
    "EPS_FIXED",
    "EPS_GATE_KINDS",
    "EPS_HEADS",
    "EPS_HEAD_DIM",
    "EPS_HIDDEN",
    "EPS_REL_ATTR_W",
    "EPS_REL_VOCAB",
    "eps_cand_cross_attn_pallas",
    "eps_cand_dv_fused_pallas",
    "eps_encoder0_fused_pallas",
    "eps_encoder1_fused_pallas",
    "eps_pack_2d_spec",
    "eps_rel_self_attn_pallas",
    "eps_state_embed_pallas",
    "eps_value_graph_head_pallas",
    "estimate_epsilon_vmem_bytes",
    "pack_eps_dict_to_2d",
    "rel_attr_to_rel_codes",
]
