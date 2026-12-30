from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from .tables import (
    _S3_ACTION_ID_LUT_NP,
    _S3_DESC_FACE_LUT_NP,
    _S3_INV_PERMS_NP,
    _S3_PACKED_S01_GATHER_NP,
    _S3_TILE34_GATHER_NP,
    _S3_TILE37_GATHER_NP,
    GREEN_COL_IDX,
    PermId,
    _permute_seat_rows_s3,
    _permute_tokens39_rows,
    _sanitize_seat_rows_s3,
)


def permute_tok_pub(
    tok_pub: jax.Array,
    perm_id: PermId,
    *,
    preserve_green_mask: bool = True,
) -> jax.Array:
    """Apply S_3 suit permutation `perm_id` to public wire tokens `[..., 39, C]` (`C in {112, 128}`).

    Handles BF16, uint16-bitcast BF16, FP32, and FP16 while preserving the exact input dtype:
    1. Gathers suited tile rows `0..26` via `S3_TOKEN39_GATHER[perm_id]` (honors `27..33`,
       seats `34..37`, and match `38` remain in place).
    2. Col `95` (`is_green_face`, `mahcu_tpu_wire.hpp:1062`): when `preserve_green_mask=True`
       (default), keeps col `95` anchored to physical tile positions `{2s, 3s, 4s, 6s, 8s, Hatsu}`
       so permuted observations remain legal Riichi states (and zero-padded rows stay zero);
       when `False`, col `95` moves along with the permuted suited rows `0..26`.
    3. Trap #2 (`mahcu_tpu_wire.hpp:518-524`): permutes seat rows `34..37`, cols `45..47`
       (`suit_disc_cnt` for Man/Pin/Sou), leaving col `48` (honors) untouched.
    4. Trap #3 (`mahcu_tpu_wire.hpp:1083-1108`): remaps seat rows `34..37`, cols
       `{66, 72, 78, 84}` (4 compact melds' `suit / 3.0`) strictly when the paired meld-present
       kind col `{65, 71, 77, 83} > 0.0` and `suit < 3`, preserving empty melds (`0.0`) and
       honor melds (`1.0`) bit-for-bit.
    """
    if tok_pub.ndim < 2 or tok_pub.shape[-2] != 39 or tok_pub.shape[-1] < 96:
        raise ValueError(
            f"Expected tok_pub shape [..., 39, C] with C >= 96 (112 or 128), got {tok_pub.shape}"
        )

    is_u16 = tok_pub.dtype == jnp.uint16
    work = lax.bitcast_convert_type(tok_pub, jnp.bfloat16) if is_u16 else tok_pub
    p_arr = jnp.asarray(perm_id, dtype=jnp.int32)

    # 1. Permute suited tile rows 0..26 along axis -2.
    out = _permute_tokens39_rows(work, p_arr)

    # 2. Col 95 (is_green_face): keep physically anchored to 2s/3s/4s/6s/8s/Hatsu by default.
    if preserve_green_mask:
        out = out.at[..., 0:27, GREEN_COL_IDX].set(work[..., 0:27, GREEN_COL_IDX])

    # 3 & 4. Traps #2 and #3 on seat rows 34..37.
    out = out.at[..., 34:38, :].set(_permute_seat_rows_s3(out[..., 34:38, :], p_arr))

    return lax.bitcast_convert_type(out, jnp.uint16) if is_u16 else out


def permute_tok_pub_packed(
    tok_tile_u32: jax.Array,
    tok_meta_bf16: jax.Array,
    perm_idx: PermId,
) -> tuple[jax.Array, jax.Array]:
    """Apply S_3 suit permutation `perm_idx` directly to packed `(tok_tile_u32, tok_meta_bf16)`.

    0-ULP bit-exact to `permute_tok_pub(unpack_tok_pub_packed_jax(tile, meta), perm_idx)`:
    1. Permutes suited tile rows `0..26` inside word-major `S0` (`[0..127]`) and `S1`
       (`[128..255]`), leaving honor rows `27..31` and `S2[0..15]` (`32..33`) untouched.
       Col 95 (`is_green_face`) is derived physically on unpack, matching `preserve_green_mask=True`.
    2. Branchlessly remaps packed `dama_row_ids[16]` (`S2[96..99]`, 4 little-endian `uint32`
       holding `u8[16]`) on suited rows `0..26`, preserving honors `27..33` and `0xFF` sentinels.
    3. Permutes dense `col112_bf16[34]` (`S2[104..120]`, 17 `uint32` pairs) across rows `0..26`
       while preserving honor rows `27..33` (including row 27 sharing word `117` with row 26).
    4. Applies Traps #2/#3 on seat rows `0..3` of `tok_meta_bf16` `[..., 5, 128]`, preserving
       match row `4` and exact input dtype (`uint16` / `bfloat16` / `float32` / `float16`).
    """
    if tok_tile_u32.ndim < 1 or tok_tile_u32.shape[-1] != 384:
        raise ValueError(f"Expected tok_tile_u32 shape [..., 384], got {tok_tile_u32.shape}")
    if tok_meta_bf16.ndim < 2 or tok_meta_bf16.shape[-2] != 5 or tok_meta_bf16.shape[-1] < 96:
        raise ValueError(
            f"Expected tok_meta_bf16 shape [..., 5, C] with C >= 96, got {tok_meta_bf16.shape}"
        )

    tile = tok_tile_u32.astype(jnp.uint32)
    lead = tile.shape[:-1]
    p_arr = jnp.asarray(perm_idx, dtype=jnp.int32)
    s01_gather = jnp.asarray(_S3_PACKED_S01_GATHER_NP)
    t34_gather = jnp.asarray(_S3_TILE34_GATHER_NP)

    # 1. Permute suited tile rows 0..26 inside S0 and S1.
    s0 = tile[..., 0:128]
    s1 = tile[..., 128:256]
    s2 = tile[..., 256:384]
    if p_arr.ndim == 0:
        s0_p = jnp.take(s0, s01_gather[p_arr], axis=-1)
        s1_p = jnp.take(s1, s01_gather[p_arr], axis=-1)
    else:
        p_lead = jnp.broadcast_to(p_arr, lead)
        g_s01 = s01_gather[p_lead]  # [*lead, 128]
        s0_p = jnp.take_along_axis(s0, g_s01, axis=-1)
        s1_p = jnp.take_along_axis(s1, g_s01, axis=-1)

    # 2. Branchlessly remap dama_row_ids[16] in S2[96..99] (forward old_r -> new_r on 0..26).
    p_i32 = p_arr if p_arr.ndim == 0 else jnp.broadcast_to(p_arr, lead)[..., None]
    i0 = jnp.int32(0)
    i1 = jnp.int32(1)
    i2 = jnp.int32(2)
    i9 = jnp.int32(9)
    i18 = jnp.int32(18)
    i27 = jnp.int32(27)
    s0_map = p_i32 >> i1
    p_odd = (p_i32 & i1) != i0
    s1_map = jnp.where(p_odd, jnp.where(s0_map == i2, i1, i2), jnp.where(s0_map == i0, i1, i0))
    s2_map = jnp.int32(3) - s0_map - s1_map
    d0 = s0_map * i9
    d1 = s1_map * i9 - i9
    d2 = s2_map * i9 - i18

    ids_u32 = s2[..., 96:100]  # [*lead, 4] u32
    u32 = jnp.uint32
    remapped_ids = u32(0)
    for byte_i in range(4):
        sh = u32(byte_i * 8)
        raw_b = ((ids_u32 >> sh) & u32(0xFF)).astype(jnp.int32)
        b_delta = jnp.where(raw_b < i9, d0, jnp.where(raw_b < i18, d1, d2))
        mapped_b = jnp.where(raw_b < i27, raw_b + b_delta, raw_b).astype(u32)
        remapped_ids = remapped_ids | (mapped_b << sh)

    # 3. Permute dense col112_bf16[34] in S2[104..120] (17 u32 pairs; word 117 shares r=26 & r=27).
    c112_pairs = s2[..., 104:121]  # [*lead, 17] u32
    lo_17 = c112_pairs & u32(0xFFFF)
    hi_17 = c112_pairs >> u32(16)
    c112_34 = jnp.stack([lo_17, hi_17], axis=-1).reshape((*lead, 34))
    if p_arr.ndim == 0:
        c112_34_p = jnp.take(c112_34, t34_gather[p_arr], axis=-1)
    else:
        p_lead = jnp.broadcast_to(p_arr, lead)
        c112_34_p = jnp.take_along_axis(c112_34, t34_gather[p_lead], axis=-1)
    c112_pairs_p = c112_34_p[..., 0::2] | (c112_34_p[..., 1::2] << u32(16))

    s2_p = s2.at[..., 96:100].set(remapped_ids).at[..., 104:121].set(c112_pairs_p)
    tile_out = jnp.concatenate([s0_p, s1_p, s2_p], axis=-1)

    # 4. Permute seat rows 0..3 of tok_meta_bf16 (Traps #2/#3); row 4 (match) untouched.
    is_u16 = tok_meta_bf16.dtype == jnp.uint16
    meta_work = lax.bitcast_convert_type(tok_meta_bf16, jnp.bfloat16) if is_u16 else tok_meta_bf16
    meta_out = meta_work.at[..., 0:4, :].set(_permute_seat_rows_s3(meta_work[..., 0:4, :], p_arr))
    meta_ret = lax.bitcast_convert_type(meta_out, jnp.uint16) if is_u16 else meta_out
    return tile_out, meta_ret


def permute_tok_ext(tok_ext: jax.Array, perm_id: PermId) -> jax.Array:
    """Apply S_3 suit permutation `perm_id` to wire_version=7 `tok_ext` `[..., 39, 16]`."""
    return _permute_tokens39_rows(tok_ext, perm_id)


def permute_priv_extra(priv_extra: jax.Array, perm_id: PermId) -> jax.Array:
    """Apply S_3 suit permutation `perm_id` to privileged critic `priv_extra` `[..., 39, 16]`."""
    return _permute_tokens39_rows(priv_extra, perm_id)


def permute_events_u32(events_u32: jax.Array, perm_id: PermId) -> jax.Array:
    """Apply S_3 suit permutation `perm_id` to packed `PublicEventV72` `[..., T_ev]` uint32.

    Exact bit layout (`token_wire_v72.hpp:60-68`, `model.py:390-405`):
    - bits `0..1`: `rel_seat` (unchanged)
    - bits `2..5`: `kind` (`0` = pad, `1..9` = valid public events; unchanged)
    - bits `6..11`: `tile37` (remapped identically to `S3_TILE37_LUT` iff `kind in 1..9`)
    - bit `12`: `post_riichi` (unchanged)
    - bits `13..15`: `turn_bucket` (unchanged)
    - bits `16..21`: `meld_lo` (remapped identically to `S3_DESC_FACE_LUT` iff `kind in 3..7`
      for Chi/Pon/Daiminkan/Kakan/Ankan; left `0` on pad/discard/riichi/dora events)
    - bits `22..31`: `reserved` (unchanged)

    Uses pure branchless VPU arithmetic with zero dynamic LUT gathers or integer division on
    `[..., T_ev]` tensors (`-48..49 ms/gen` on TPU v6e vs 64-entry LUT gathers).
    """
    if events_u32.ndim < 1:
        raise ValueError(f"Expected events_u32 with ndim >= 1, got shape {events_u32.shape}")

    ev = events_u32.astype(jnp.uint32)
    p_arr = jnp.asarray(perm_id, dtype=jnp.int32)
    p_i32 = p_arr if p_arr.ndim == 0 else jnp.broadcast_to(p_arr, ev.shape[:-1])[..., None]

    # Exact branchless S_3 suit mapping (s0, s1, s2) in {0, 1, 2} for canonical perm_id in 0..5:
    #   0:[0,1,2], 1:[0,2,1], 2:[1,0,2], 3:[1,2,0], 4:[2,0,1], 5:[2,1,0]
    i0 = jnp.int32(0)
    i1 = jnp.int32(1)
    i2 = jnp.int32(2)
    i9 = jnp.int32(9)
    i18 = jnp.int32(18)
    i27 = jnp.int32(27)
    i34 = jnp.int32(34)
    s0 = p_i32 >> i1
    p_odd = (p_i32 & i1) != i0
    s1 = jnp.where(p_odd, jnp.where(s0 == i2, i1, i2), jnp.where(s0 == i0, i1, i0))
    s2 = jnp.int32(3) - s0 - s1

    # Signed per-suit offsets: suited face x in [9*k, 9*k+8] maps to x + (s_k - k) * 9
    # with zero VPU integer division and zero dynamic LUT gathers.
    d0 = s0 * i9
    d1 = s1 * i9 - i9
    d2 = s2 * i9 - i18

    raw_kind = (ev >> jnp.uint32(2)) & jnp.uint32(0xF)
    tile37_i32 = ((ev >> jnp.uint32(6)) & jnp.uint32(0x3F)).astype(jnp.int32)
    meld_lo_i32 = ((ev >> jnp.uint32(16)) & jnp.uint32(0x3F)).astype(jnp.int32)

    valid_ev = (raw_kind >= jnp.uint32(1)) & (raw_kind <= jnp.uint32(9))
    is_meld_ev = (raw_kind >= jnp.uint32(3)) & (raw_kind <= jnp.uint32(7))

    t_delta = jnp.where(tile37_i32 < i9, d0, jnp.where(tile37_i32 < i18, d1, d2))
    suited_t37 = tile37_i32 + t_delta
    red_t37 = i34 + jnp.where(tile37_i32 == i34, s0, jnp.where(tile37_i32 == jnp.int32(35), s1, s2))
    mapped_t37 = jnp.where(
        tile37_i32 < i27,
        suited_t37,
        jnp.where((tile37_i32 >= i34) & (tile37_i32 < jnp.int32(37)), red_t37, tile37_i32),
    )
    new_tile37 = jnp.where(valid_ev, mapped_t37, tile37_i32).astype(jnp.uint32)

    m_delta = jnp.where(meld_lo_i32 < i9, d0, jnp.where(meld_lo_i32 < i18, d1, d2))
    new_meld_lo = jnp.where(
        is_meld_ev & (meld_lo_i32 < i27), meld_lo_i32 + m_delta, meld_lo_i32
    ).astype(jnp.uint32)

    clear_mask = jnp.uint32(0xFFC0F03F)
    return (ev & clear_mask) | (new_tile37 << jnp.uint32(6)) | (new_meld_lo << jnp.uint32(16))


def permute_desc_bk(
    desc_bk: jax.Array,
    perm_id: PermId,
    *,
    remap_action_id: bool = True,
) -> jax.Array:
    """Apply S_3 suit permutation `perm_id` to action descriptors `[..., 32, 16]` or `[..., 16]`.

    Supports `int8`, `int16`, `int32`, `uint8`, and `int64`, preserving the exact input dtype:
    - Col `3` (`kActionPrimaryFace`) and cols `7..10` (`kActionRemovalFirst..+3`): remaps suited
      faces `0..26` via `S3_DESC_FACE_LUT`; leaves honors `27..33`, sentinels (`-1`, `34`, `255`),
      and zero-padded candidate rows (`all == 0`, `mahcu_tpu_pool.hpp:5170`) untouched.
    - Col `0` (`kActionId`, `action.hpp:9-33`): when `remap_action_id=True` (default), remaps
      suit-dependent v7.1+ action IDs (`0..26`, `34..36`, `37..63`, `87..113`, `121..123`) so
      `action_id` stays consistent with `primary_face` and `removal[0..3]`. Note: `model.py`
      `_decode_edit_desc` ignores col `0` and reads only cols `1..15`.
    """
    if desc_bk.ndim < 1 or desc_bk.shape[-1] != 16:
        raise ValueError(f"Expected desc_bk shape [..., 16] or [..., 32, 16], got {desc_bk.shape}")

    orig_dtype = desc_bk.dtype
    d = desc_bk.astype(jnp.int32)
    p_arr = jnp.asarray(perm_id, dtype=jnp.int32)

    # Resolve perm_id broadcasting cleanly without colliding when B == K (e.g. B == 32).
    if p_arr.ndim == 0:
        p_row = p_arr
    elif d.ndim == 1:
        p_row = jnp.broadcast_to(p_arr, ())
    elif d.ndim == 2:
        p_row = jnp.broadcast_to(p_arr, d.shape[:-1])
    elif p_arr.shape == d.shape[:-1]:
        p_row = p_arr
    else:
        p_row = jnp.broadcast_to(jnp.broadcast_to(p_arr, d.shape[:-2])[..., None], d.shape[:-1])

    is_zero_pad = jnp.all(d == 0, axis=-1)
    face_lut = jnp.asarray(_S3_DESC_FACE_LUT_NP)

    # Col 3: kActionPrimaryFace
    pri = d[..., 3]
    pri_in_range = (pri >= 0) & (pri < 27) & (~is_zero_pad)
    pri_safe = jnp.where(pri_in_range, pri, 0)
    d = d.at[..., 3].set(jnp.where(pri_in_range, face_lut[p_row, pri_safe], pri))

    # Cols 7..10: kActionRemovalFirst + 0..3
    rem = d[..., 7:11]
    rem_in_range = (rem >= 0) & (rem < 27) & (~is_zero_pad[..., None])
    rem_safe = jnp.where(rem_in_range, rem, 0)
    p_rem = p_row if p_row.ndim == 0 else p_row[..., None]
    d = d.at[..., 7:11].set(jnp.where(rem_in_range, face_lut[p_rem, rem_safe], rem))

    # Optional Col 0: kActionId (suit-dependent discards / self-kans / fused Riichi IDs)
    if remap_action_id:
        act_lut = jnp.asarray(_S3_ACTION_ID_LUT_NP)
        act = d[..., 0]
        act_in_range = (act >= 0) & (act < 125) & (~is_zero_pad)
        act_safe = jnp.where(act_in_range, act, 0)
        d = d.at[..., 0].set(jnp.where(act_in_range, act_lut[p_row, act_safe], act))

    return d.astype(orig_dtype)


def permute_b1_cd1(b1_cd1_u8: jax.Array, perm_id: PermId) -> jax.Array:
    """Apply S_3 suit permutation `perm_id` to B1 belief targets `[..., 4, 37]` (or `[..., 37]`).

    Permutes black suited cols `0..26` and red-five cols `34..36` (`0m/0p/0s`) using
    `S3_TILE37_GATHER`, leaving honor cols `27..33` fixed and preserving the exact dtype.
    """
    if b1_cd1_u8.ndim < 1 or b1_cd1_u8.shape[-1] != 37:
        raise ValueError(f"Expected b1_cd1_u8 shape [..., 4, 37], got {b1_cd1_u8.shape}")

    p_arr = jnp.asarray(perm_id, dtype=jnp.int32)
    tile37_gather = jnp.asarray(_S3_TILE37_GATHER_NP)
    if p_arr.ndim == 0:
        return jnp.take(b1_cd1_u8, tile37_gather[p_arr], axis=-1)
    if b1_cd1_u8.ndim >= 2 and b1_cd1_u8.shape[-2] == 4 and p_arr.shape != b1_cd1_u8.shape[:-1]:
        p_lead = jnp.broadcast_to(p_arr, b1_cd1_u8.shape[:-2])
        gather_idx = tile37_gather[p_lead][..., None, :]  # [*lead, 1, 37]
    else:
        p_lead = jnp.broadcast_to(p_arr, b1_cd1_u8.shape[:-1])
        gather_idx = tile37_gather[p_lead]
    return jnp.take_along_axis(b1_cd1_u8, gather_idx, axis=-1)


def permute_b2_mask_u32(b2_u32: jax.Array, perm_id: PermId) -> jax.Array:
    """Apply S_3 suit permutation `perm_id` to packed B2 masks `[..., 3, 2]` (or `[..., 2]`) u32.

    Permutes the three 9-bit suit slices `[0..8]` (Man), `[9..17]` (Pin), and `[18..26]` (Sou)
    inside `lo = b2_u32[..., 0]` while leaving bits `27..31` of `lo` and all 32 bits of
    `hi = b2_u32[..., 1]` (honors `32..33`) untouched (`rl_loss.py:165-182`).
    """
    if b2_u32.ndim < 1 or b2_u32.shape[-1] != 2:
        raise ValueError(f"Expected b2_u32 shape [..., 3, 2], got {b2_u32.shape}")

    lo = b2_u32[..., 0].astype(jnp.uint32)
    hi = b2_u32[..., 1].astype(jnp.uint32)
    mask9 = jnp.uint32(0x1FF)
    s0 = lo & mask9
    s1 = (lo >> jnp.uint32(9)) & mask9
    s2 = (lo >> jnp.uint32(18)) & mask9
    upper = lo & jnp.uint32(0xF8000000)
    suits = jnp.stack([s0, s1, s2], axis=-1)  # [..., 3] u32

    p_arr = jnp.asarray(perm_id, dtype=jnp.int32)
    inv3_tbl = jnp.asarray(_S3_INV_PERMS_NP)
    if p_arr.ndim == 0:
        new_suits = jnp.take(suits, inv3_tbl[p_arr], axis=-1)
    elif b2_u32.ndim >= 2 and b2_u32.shape[-2] == 3 and p_arr.shape != b2_u32.shape[:-1]:
        p_lead = jnp.broadcast_to(p_arr, b2_u32.shape[:-2])
        inv3 = inv3_tbl[p_lead][..., None, :]  # [*lead, 1, 3]
        new_suits = jnp.take_along_axis(suits, inv3, axis=-1)
    else:
        p_lead = jnp.broadcast_to(p_arr, b2_u32.shape[:-1])
        new_suits = jnp.take_along_axis(suits, inv3_tbl[p_lead], axis=-1)

    new_lo = (
        new_suits[..., 0]
        | (new_suits[..., 1] << jnp.uint32(9))
        | (new_suits[..., 2] << jnp.uint32(18))
        | upper
    )
    return jnp.stack([new_lo, hi], axis=-1)


_TOK_PUB_KEYS: frozenset[str] = frozenset(
    {
        "tok_pub",
        "tok_pub_bf16",
        "tok_pub_u16",
        "tok_pub_pad128_u16",
        "tokens_bf16",
        "tokens_priv_bf16",
    }
)
_TOK_EXT_KEYS: frozenset[str] = frozenset(
    {
        "tok_ext",
        "tok_ext_bf16",
        "tok_ext_u16",
        "tokens_ext_bf16",
    }
)
_PRIV_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "priv_extra",
        "priv_extra_bf16",
        "priv_extra_u16",
        "tokens_priv_extra_bf16",
    }
)
_EVENTS_KEYS: frozenset[str] = frozenset({"events_u32", "events"})
_DESC_KEYS: frozenset[str] = frozenset({"desc_bk", "chosen_desc_i8", "chosen_desc", "desc_i8"})
_B1_KEYS: frozenset[str] = frozenset({"b1_cd1_u8", "b1_target_u8"})
_B2_KEYS: frozenset[str] = frozenset({"b2_wait_u32", "b2_danger_u32"})


def permute_privq_batch(
    batch_dict: Mapping[str, Any],
    perm_ids: PermId,
    *,
    preserve_green_mask: bool = True,
    remap_action_id: bool = True,
) -> dict[str, Any]:
    """Permute all suit-dependent tensors in a PrivQ / Actor / Pool batch dictionary.

    Supports both a scalar `perm_ids` (uniform across the batch) and per-sample `perm_ids`
    `[B]` (e.g., 4 diverse suit views in Option S3-B PrivQ Replay). All suit-invariant
    fields (`event_lens`, `legal_counts`, `cand_feat*`, `returns`, `rank4_soft_tgt`,
    `hlgauss_*`, `chosen_local`, etc.) and `None` entries are passed through unchanged.
    """
    out: dict[str, Any] = {}
    for key, val in batch_dict.items():
        if val is None:
            out[key] = None
        elif key in _TOK_PUB_KEYS:
            out[key] = permute_tok_pub(val, perm_ids, preserve_green_mask=preserve_green_mask)
        elif key in _TOK_EXT_KEYS:
            out[key] = permute_tok_ext(val, perm_ids)
        elif key in _PRIV_EXTRA_KEYS:
            out[key] = permute_priv_extra(val, perm_ids)
        elif key in _EVENTS_KEYS:
            out[key] = permute_events_u32(val, perm_ids)
        elif key in _DESC_KEYS:
            out[key] = permute_desc_bk(val, perm_ids, remap_action_id=remap_action_id)
        elif key in _B1_KEYS:
            out[key] = permute_b1_cd1(val, perm_ids)
        elif key in _B2_KEYS:
            out[key] = permute_b2_mask_u32(val, perm_ids)
        else:
            out[key] = val
    return out


def sanitize_tok_pub_s3(tok_pub: jax.Array) -> jax.Array:
    """Sanitize all 3 suit-breaking features in `tok_pub` `[..., 39, C]` for exact S_3 equivariance.

    Preserves `uint16` (bitcast <-> bf16), `bfloat16`, `float32`, and `float16`:
    - Trap #1: zeros ONLY suited tile rows `0..26`, col `95` (`is_green_face`); leaves rows `27..38`
      (including Hatsu row `32` and seat col `95`) untouched via a single static VPU mask.
    - Trap #2: sorts seat rows `34..37`, cols `45..47` (per-suit discard fractions) along `axis=-1`
      via an exact branchless 3-CAS compare-exchange network in FP32 (eliminates XLA `sort`),
      casting back to `work.dtype`.
    - Trap #3: replaces suited meld suit entries on seat rows `34..37`, cols `{66, 72, 78, 84}`
      where `(meld_kind > 0.0) & (old_suit < 3)` with `0.5` in `work.dtype`, leaving empty (`0.0`)
      and honor (`1.0`) melds untouched without strided scatter ops.
    """
    if tok_pub.ndim < 2 or tok_pub.shape[-2] != 39 or tok_pub.shape[-1] < 96:
        raise ValueError(
            f"Expected tok_pub shape [..., 39, C] with C >= 96 (112 or 128), got {tok_pub.shape}"
        )

    is_u16 = tok_pub.dtype == jnp.uint16
    work = lax.bitcast_convert_type(tok_pub, jnp.bfloat16) if is_u16 else tok_pub

    cols = work.shape[-1]
    row_idx = jnp.arange(39, dtype=jnp.int32)[:, None]
    col_idx = jnp.arange(cols, dtype=jnp.int32)
    zero = jnp.asarray(0.0, dtype=work.dtype)

    # Trap #1: zero col 95 strictly on suited tile rows 0..26 via a static [39, C] VPU mask
    # (never touch honor/seat/match rows 27..38).
    out = jnp.where((row_idx < 27) & (col_idx[None, :] == GREEN_COL_IDX), zero, work)

    # Traps #2 and #3 both operate strictly on seat rows 34..37.
    out = out.at[..., 34:38, :].set(_sanitize_seat_rows_s3(work[..., 34:38, :]))
    return lax.bitcast_convert_type(out, jnp.uint16) if is_u16 else out


def sanitize_tok_pub_s3_packed(tok_meta_bf16: jax.Array) -> jax.Array:
    """Apply S_3 Traps #2 and #3 strictly to packed `tok_meta_bf16` `[..., 5, C]` (`C >= 96`).

    Trap #1 (zeroing suited col 95 on rows `0..26`) is fused directly into the packed VMEM/JAX
    unpacker (`s3_zero_suited_green=True`), avoiding any HBM read-modify-write over tile rows.
    Preserves `uint16` (bitcast <-> bf16), `bfloat16`, `float32`, and `float16`, and leaves
    match row `4` (`row 38`) untouched.
    """
    if tok_meta_bf16.ndim < 2 or tok_meta_bf16.shape[-2] != 5 or tok_meta_bf16.shape[-1] < 96:
        raise ValueError(
            f"Expected tok_meta_bf16 shape [..., 5, C] with C >= 96, got {tok_meta_bf16.shape}"
        )
    is_u16 = tok_meta_bf16.dtype == jnp.uint16
    work = lax.bitcast_convert_type(tok_meta_bf16, jnp.bfloat16) if is_u16 else tok_meta_bf16
    out = work.at[..., 0:4, :].set(_sanitize_seat_rows_s3(work[..., 0:4, :]))
    return lax.bitcast_convert_type(out, jnp.uint16) if is_u16 else out


def _project_s3_equiv_dict(tree: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    """Orthogonally project the 4 suit-indexed Region-B tensors onto the S_3-tied subspace."""
    out: dict[str, jax.Array] = dict(tree)

    if "stem.pos_emb" in out:
        arr = out["stem.pos_emb"]
        w_dim = arr.shape[-1]
        suited = arr[0:27].astype(jnp.float32).reshape(3, 9, w_dim)
        suited_mean = jnp.broadcast_to(jnp.mean(suited, axis=0, keepdims=True), (3, 9, w_dim))
        out["stem.pos_emb"] = arr.at[0:27].set(suited_mean.reshape(27, w_dim).astype(arr.dtype))

    if "event_gru.emb_table" in out:
        arr = out["event_gru.emb_table"]
        d_dim = arr.shape[-1]
        suited = arr[14:41].astype(jnp.float32).reshape(3, 9, d_dim)
        suited_mean = jnp.broadcast_to(jnp.mean(suited, axis=0, keepdims=True), (3, 9, d_dim))
        red5 = arr[48:51].astype(jnp.float32)
        red5_mean = jnp.broadcast_to(jnp.mean(red5, axis=0, keepdims=True), (3, d_dim))
        arr = arr.at[14:41].set(suited_mean.reshape(27, d_dim).astype(arr.dtype))
        arr = arr.at[48:51].set(red5_mean.astype(arr.dtype))
        out["event_gru.emb_table"] = arr

    if "belief.w_b1_red5" in out:
        arr = out["belief.w_b1_red5"]
        r_dim = arr.shape[0] // 3
        w_dim = arr.shape[-1]
        red5_w = arr.astype(jnp.float32).reshape(3, r_dim, w_dim)
        red5_w_mean = jnp.broadcast_to(jnp.mean(red5_w, axis=0, keepdims=True), (3, r_dim, w_dim))
        out["belief.w_b1_red5"] = red5_w_mean.reshape(arr.shape).astype(arr.dtype)

    if "belief.b1_bias" in out:
        arr = out["belief.b1_bias"]
        n_zones = arr.shape[0]
        suited_b = arr[:, 0:27].astype(jnp.float32).reshape(n_zones, 3, 9)
        suited_b_mean = jnp.broadcast_to(jnp.mean(suited_b, axis=1, keepdims=True), (n_zones, 3, 9))
        red5_b = arr[:, 34:37].astype(jnp.float32)
        red5_b_mean = jnp.broadcast_to(jnp.mean(red5_b, axis=1, keepdims=True), (n_zones, 3))
        arr = arr.at[:, 0:27].set(suited_b_mean.reshape(n_zones, 27).astype(arr.dtype))
        arr = arr.at[:, 34:37].set(red5_b_mean.astype(arr.dtype))
        out["belief.b1_bias"] = arr

    return out


def project_s3_equiv_params(params: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    """Return a new parameter dict with the 4 suit-indexed Region-B tensors tied across suits."""
    return _project_s3_equiv_dict(params)


def project_s3_equiv_grads(grads: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    """Return a new gradient dict with the 4 suit-indexed Region-B tensors projected across suits."""
    return _project_s3_equiv_dict(grads)
