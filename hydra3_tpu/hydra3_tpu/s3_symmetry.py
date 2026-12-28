"""Standalone Online S_3 Suit Symmetry Module for Hydra3 v7.2 / v7.3 (wire_version=6, 7).

Provides JIT-friendly, pure-JAX, BF16/uint16-safe S_3 suit-permutation transforms across
all 6 permutations of the three numbered suits `(man=0, pin=1, sou=2)` for Option S3-B
multi-view PrivQ Replay and future S3-C equivariance.

Verified wire layout citations:
- `tok_pub` `[..., 39, C]` (`C in {112, 128}`):
  - Rows `0..26`: suited tile faces (`0..8` Man, `9..17` Pin, `18..26` Sou); rows `27..33`:
    honors; rows `34..37`: seats (Hero, Shimo, Toimen, Kami); row `38`: match token
    (`hydra3_tpu/cpp/mahcu_tpu_wire.hpp:335-820`).
  - Tile col `95`: `is_green_face(f)` (`{19, 20, 21, 23, 25, 32}` for Ryuuiisou,
    `hydra3_tpu/cpp/mahcu_tpu_wire.hpp:1062`, `mahcu/include/mahcu/token_wire_v72.hpp:86-89`).
  - Seat rows `34..37`, cols `45..47`: per-suit discard fractions (`man/pin/sou`; col `48`
    is honors, `hydra3_tpu/cpp/mahcu_tpu_wire.hpp:518-524`).
  - Seat rows `34..37`, cols `{66, 72, 78, 84}`: compact meld `suit / 3.0` (`{0/3, 1/3, 2/3}`
    for suited melds, `1.0` for honors, `0.0` for empty melds), gated on meld-present cols
    `{65, 71, 77, 83} > 0.0` (`hydra3_tpu/cpp/mahcu_tpu_wire.hpp:1083-1108`).
- `tok_ext` `[..., 39, 16]` (wire_version=7): suited rows `0..26` permute; rows `27..38` are
  suit-invariant (`hydra3_tpu/cpp/mahcu_tpu_wire.hpp:2466-3380`, `v73_wire_features.hpp`).
- `priv_extra` `[..., 39, 16]`: suited rows `0..26` permute; rows `27..38` are suit-invariant
  (`hydra3_tpu/cpp/mahcu_tpu_wire.hpp:2202-2311`).
- `cand_feat` `[..., 32, 16]` / `[..., 16]` (wire_version=7): all 16 per-candidate scalars
  are suit-invariant (`hydra3_tpu/cpp/mahcu_tpu_wire.hpp:3325-3342`).
- `events_u32` `[..., T_ev]` (`T_ev in {72, 96}`): 32-bit `PublicEventV72` with `kind` at
  bits `2..5`, `tile37` at bits `6..11` (valid iff `kind in 1..9`), and `meld_lo` at bits
  `16..21` (valid iff `kind in 3..7`, `0` otherwise; `token_wire_v72.hpp:60-68`,
  `hydra3_tpu/hydra3_tpu/model.py:390-405`).
- `desc_bk` `[..., 32, 16]` / `chosen_desc_i8` `[..., 16]`: `kActionId` at col `0`
  (`action.hpp:9-33`, `token_wire_v71.hpp:1185-1220`), `kActionPrimaryFace` at col `3`,
  `kActionRemovalFirst..+3` at cols `7..10` (`mahcu/include/mahcu/token_wire.hpp:73-84`).
  Unused slots in `desc_bk` are zero-padded (`mahcu_tpu_pool.hpp:5170`); unused fields on
  valid actions use sentinel `-1` (`int8`/`int32`) or `255` (`uint8`).
- `b1_cd1_u8` `[..., 4, 37]`: `0..26` black suited tiles, `27..33` honors, `34..36` red
  fives `0m/0p/0s` (`hydra3_tpu/cpp/mahcu_tpu_wire.hpp:2303-2394`).
- `b2_wait_u32` / `b2_danger_u32` `[..., 3, 2]`: little-endian pair `(lo, hi)` packing 34
  tile-face bits (`lo` bits `0..8` Man, `9..17` Pin, `18..26` Sou, `27..31` honors `27..31`;
  `hi` bits `0..1` honors `32..33`; `hydra3_tpu/hydra3_tpu/rl_loss.py:165-182`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

PermId = int | jax.Array | np.ndarray

S3_NUM_PERMS: int = 6
GREEN_FACES: tuple[int, ...] = (19, 20, 21, 23, 25, 32)
GREEN_COL_IDX: int = 95
SUIT_DISC_COL_START: int = 45
MELD_KIND_COLS: tuple[int, ...] = (65, 71, 77, 83)
MELD_SUIT_COLS: tuple[int, ...] = (66, 72, 78, 84)


def _build_s3_tables() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    # Canonical lexicographical S_3 ordering on (man=0, pin=1, sou=2).
    # Note: perm_id=2 ([1, 0, 2]) swaps man <-> pin while fixing sou (Ryuuiisou-safe subgroup).
    perms = np.array(
        [
            [0, 1, 2],  # 0: identity
            [0, 2, 1],  # 1: swap Pin <-> Sou
            [1, 0, 2],  # 2: swap Man <-> Pin
            [1, 2, 0],  # 3: 3-cycle Man->Pin->Sou->Man
            [2, 0, 1],  # 4: 3-cycle Man->Sou->Pin->Man
            [2, 1, 0],  # 5: swap Man <-> Sou
        ],
        dtype=np.int32,
    )
    perm_to_id = {tuple(int(v) for v in perms[p]): p for p in range(S3_NUM_PERMS)}

    inv_perms = np.empty((S3_NUM_PERMS, 3), dtype=np.int32)
    inv_perm_ids = np.empty((S3_NUM_PERMS,), dtype=np.int32)
    compose = np.empty((S3_NUM_PERMS, S3_NUM_PERMS), dtype=np.int32)

    for p in range(S3_NUM_PERMS):
        for s in range(3):
            inv_perms[p, int(perms[p, s])] = s
        inv_perm_ids[p] = perm_to_id[tuple(int(v) for v in inv_perms[p])]

    for p2 in range(S3_NUM_PERMS):
        for p1 in range(S3_NUM_PERMS):
            comp = tuple(int(perms[p2, int(perms[p1, s])]) for s in range(3))
            compose[p2, p1] = perm_to_id[comp]

    # Row-gather table for [..., 39, C] tokens:
    #   x_perm[..., new_t, :] = x[..., S3_TOKEN39_GATHER[p, new_t], :]
    # Uses inverse perm so old_suit moves to new_suit = S3_PERMS[p, old_suit].
    tok39_gather = np.broadcast_to(np.arange(39, dtype=np.int32), (S3_NUM_PERMS, 39)).copy()
    for p in range(S3_NUM_PERMS):
        for new_t in range(27):
            new_s, rank = divmod(new_t, 9)
            old_s = int(inv_perms[p, new_s])
            tok39_gather[p, new_t] = old_s * 9 + rank

    # Packed TokPubPacked S0/S1 word-major gather table [6, 128] int32:
    # S0 packs w[0..3][0..31], S1 packs w[4..7][0..31] (`w*32 + r`); honors 27..31 stay fixed.
    packed_s01_gather = np.broadcast_to(np.arange(128, dtype=np.int32), (S3_NUM_PERMS, 128)).copy()
    for p in range(S3_NUM_PERMS):
        for w in range(4):
            base = w * 32
            for new_r in range(27):
                packed_s01_gather[p, base + new_r] = base + int(tok39_gather[p, new_r])

    tile34_gather = tok39_gather[:, :34].copy()

    # Column-gather table for [..., 4, 37] b1_cd1_u8:
    #   b1_perm[..., new_t] = b1[..., S3_TILE37_GATHER[p, new_t]]
    tile37_gather = np.broadcast_to(np.arange(37, dtype=np.int32), (S3_NUM_PERMS, 37)).copy()
    for p in range(S3_NUM_PERMS):
        for new_t in range(27):
            new_s, rank = divmod(new_t, 9)
            tile37_gather[p, new_t] = int(inv_perms[p, new_s]) * 9 + rank
        for new_r in range(3):
            tile37_gather[p, 34 + new_r] = 34 + int(inv_perms[p, new_r])

    # Forward value LUT [6, 64] uint32 for 6-bit tile37 in events_u32:
    # remaps 0..26 suited faces and 34..36 red fives; leaves 27..33 honors and >=37 untouched.
    tile37_lut = np.broadcast_to(np.arange(64, dtype=np.uint32), (S3_NUM_PERMS, 64)).copy()
    for p in range(S3_NUM_PERMS):
        for old_t in range(27):
            old_s, rank = divmod(old_t, 9)
            tile37_lut[p, old_t] = np.uint32(int(perms[p, old_s]) * 9 + rank)
        for old_r in range(3):
            tile37_lut[p, 34 + old_r] = np.uint32(34 + int(perms[p, old_r]))

    # Forward value LUT [6, 64] int32 for 34-face fields in desc_bk and meld_lo:
    # remaps 0..26 suited faces; leaves 27..33 honors and 34..63 sentinels untouched.
    desc_face_lut = np.broadcast_to(np.arange(64, dtype=np.int32), (S3_NUM_PERMS, 64)).copy()
    for p in range(S3_NUM_PERMS):
        for old_f in range(27):
            old_s, rank = divmod(old_f, 9)
            desc_face_lut[p, old_f] = int(perms[p, old_s]) * 9 + rank

    # Forward value LUT [6, 128] int32 for desc_bk col 0 (v7.1+ 125-action IDs):
    #   0..26: black discards; 34..36: red-5 discards; 37..63: suited self-kans;
    #   87..113: fused-Riichi black discards; 121..123: fused-Riichi red-5 discards.
    action_id_lut = np.broadcast_to(np.arange(128, dtype=np.int32), (S3_NUM_PERMS, 128)).copy()
    for p in range(S3_NUM_PERMS):
        for old_f in range(27):
            new_f = int(desc_face_lut[p, old_f])
            action_id_lut[p, old_f] = new_f
            action_id_lut[p, 37 + old_f] = 37 + new_f
            action_id_lut[p, 87 + old_f] = 87 + new_f
        for old_r in range(3):
            new_r = int(perms[p, old_r])
            action_id_lut[p, 34 + old_r] = 34 + new_r
            action_id_lut[p, 121 + old_r] = 121 + new_r

    # Forward meld-suit LUTs [6, 4]: indices {0, 1, 2} permute via S3_PERMS, honor 3 stays 3.
    meld_suit_idx_lut = np.empty((S3_NUM_PERMS, 4), dtype=np.int32)
    meld_suit_idx_lut[:, :3] = perms
    meld_suit_idx_lut[:, 3] = 3
    meld_suit_lut = meld_suit_idx_lut.astype(np.float32) / np.float32(3.0)

    green_mask_34 = np.zeros((34,), dtype=np.float32)
    for gf in GREEN_FACES:
        green_mask_34[gf] = 1.0

    for arr in (
        perms,
        inv_perms,
        inv_perm_ids,
        compose,
        tok39_gather,
        tile37_gather,
        tile37_lut,
        desc_face_lut,
        action_id_lut,
        meld_suit_idx_lut,
        meld_suit_lut,
        green_mask_34,
        packed_s01_gather,
        tile34_gather,
    ):
        arr.setflags(write=False)

    return (
        perms,
        inv_perms,
        inv_perm_ids,
        compose,
        tok39_gather,
        tile37_gather,
        tile37_lut,
        desc_face_lut,
        action_id_lut,
        meld_suit_idx_lut,
        meld_suit_lut,
        green_mask_34,
        packed_s01_gather,
        tile34_gather,
    )


(
    _S3_PERMS_NP,
    _S3_INV_PERMS_NP,
    _S3_INV_PERM_IDS_NP,
    _S3_COMPOSE_NP,
    _S3_TOKEN39_GATHER_NP,
    _S3_TILE37_GATHER_NP,
    _S3_TILE37_LUT_NP,
    _S3_DESC_FACE_LUT_NP,
    _S3_ACTION_ID_LUT_NP,
    _S3_MELD_SUIT_IDX_LUT_NP,
    _S3_MELD_SUIT_LUT_NP,
    _S3_GREEN_MASK_34_NP,
    _S3_PACKED_S01_GATHER_NP,
    _S3_TILE34_GATHER_NP,
) = _build_s3_tables()

# Keep exported lookup tables as read-only NumPy arrays so importing this module never
# eagerly initializes JAX/libtpu before CLI scripts configure LIBTPU_INIT_ARGS.
for _tbl in (
    _S3_PERMS_NP,
    _S3_INV_PERMS_NP,
    _S3_INV_PERM_IDS_NP,
    _S3_COMPOSE_NP,
    _S3_TOKEN39_GATHER_NP,
    _S3_TILE37_GATHER_NP,
    _S3_TILE37_LUT_NP,
    _S3_DESC_FACE_LUT_NP,
    _S3_ACTION_ID_LUT_NP,
    _S3_MELD_SUIT_IDX_LUT_NP,
    _S3_MELD_SUIT_LUT_NP,
    _S3_GREEN_MASK_34_NP,
    _S3_PACKED_S01_GATHER_NP,
    _S3_TILE34_GATHER_NP,
):
    _tbl.flags.writeable = False

S3_PERMS: np.ndarray = _S3_PERMS_NP
S3_INV_PERMS: np.ndarray = _S3_INV_PERMS_NP
S3_INV_PERM_IDS: np.ndarray = _S3_INV_PERM_IDS_NP
S3_COMPOSE: np.ndarray = _S3_COMPOSE_NP
S3_TOKEN39_GATHER: np.ndarray = _S3_TOKEN39_GATHER_NP
S3_TILE37_GATHER: np.ndarray = _S3_TILE37_GATHER_NP
S3_TILE37_LUT: np.ndarray = _S3_TILE37_LUT_NP
S3_DESC_FACE_LUT: np.ndarray = _S3_DESC_FACE_LUT_NP
S3_ACTION_ID_LUT: np.ndarray = _S3_ACTION_ID_LUT_NP
S3_MELD_SUIT_IDX_LUT: np.ndarray = _S3_MELD_SUIT_IDX_LUT_NP
S3_MELD_SUIT_LUT: np.ndarray = _S3_MELD_SUIT_LUT_NP
S3_GREEN_MASK_34: np.ndarray = _S3_GREEN_MASK_34_NP


def invert_perm_id(perm_id: PermId) -> jax.Array:
    """Return the exact group inverse `p^{-1}` in `0..5` for scalar or batched `perm_id`."""
    p = jnp.asarray(perm_id, dtype=jnp.int32)
    return jnp.asarray(_S3_INV_PERM_IDS_NP)[p]


def compose_perm_id(perm_after: PermId, perm_before: PermId) -> jax.Array:
    """Return `q` such that `apply(q, x) == apply(perm_after, apply(perm_before, x))`."""
    p2 = jnp.asarray(perm_after, dtype=jnp.int32)
    p1 = jnp.asarray(perm_before, dtype=jnp.int32)
    return jnp.asarray(_S3_COMPOSE_NP)[p2, p1]


def _permute_tokens39_rows(tokens: jax.Array, perm_id: PermId) -> jax.Array:
    """Permute suited tile rows `0..26` along axis `-2` of `[..., 39, C]` tensors."""
    if tokens.ndim < 2 or tokens.shape[-2] != 39:
        raise ValueError(f"Expected token tensor with shape [..., 39, C], got {tokens.shape}")
    p_arr = jnp.asarray(perm_id, dtype=jnp.int32)
    tok_gather = jnp.asarray(_S3_TOKEN39_GATHER_NP)
    if p_arr.ndim == 0:
        return jnp.take(tokens, tok_gather[p_arr], axis=-2)
    p_lead = jnp.broadcast_to(p_arr, tokens.shape[:-2])
    gather_idx = tok_gather[p_lead]  # [*lead, 39]
    return jnp.take_along_axis(tokens, gather_idx[..., None], axis=-2)


def _permute_seat_rows_s3(seats: jax.Array, p_arr: jax.Array) -> jax.Array:
    """Apply Traps #2 and #3 suit permutation strictly on seat rows `[..., 4, C]` (`34..37`)."""
    lead = seats.shape[:-2]
    inv3_tbl = jnp.asarray(_S3_INV_PERMS_NP)
    suit_disc = seats[..., SUIT_DISC_COL_START : SUIT_DISC_COL_START + 3]  # [*lead, 4, 3]
    if p_arr.ndim == 0:
        new_suit_disc = jnp.take(suit_disc, inv3_tbl[p_arr], axis=-1)
    else:
        p_lead = jnp.broadcast_to(p_arr, lead)
        inv3 = inv3_tbl[p_lead]  # [*lead, 3]
        new_suit_disc = jnp.take_along_axis(suit_disc, inv3[..., None, :], axis=-1)
    out = seats.at[..., SUIT_DISC_COL_START : SUIT_DISC_COL_START + 3].set(new_suit_disc)

    meld_kind = out[..., 65:89:6]  # [*lead, 4, 4]
    meld_suit = out[..., 66:90:6]  # [*lead, 4, 4]
    meld_present = meld_kind.astype(jnp.float32) > jnp.float32(0.0)
    old_suit = jnp.clip(
        jnp.rint(meld_suit.astype(jnp.float32) * jnp.float32(3.0)).astype(jnp.int32), 0, 3
    )
    if p_arr.ndim == 0:
        p_meld = p_arr
    else:
        p_meld = jnp.broadcast_to(p_arr, lead)[..., None, None]  # [*lead, 1, 1]
    new_suit_idx = jnp.asarray(_S3_MELD_SUIT_IDX_LUT_NP)[p_meld, old_suit]
    remapped_suit = jnp.asarray(_S3_MELD_SUIT_LUT_NP)[p_meld, old_suit].astype(seats.dtype)
    should_update = meld_present & (old_suit < 3) & (new_suit_idx != old_suit)
    new_meld_suit = jnp.where(should_update, remapped_suit, meld_suit)
    return out.at[..., 66:90:6].set(new_meld_suit)


def _sanitize_seat_rows_s3(seats: jax.Array) -> jax.Array:
    """Apply Traps #2 and #3 sanitization strictly on seat rows `[..., 4, C]` (`34..37`)."""
    cols = seats.shape[-1]
    col_idx = jnp.arange(cols, dtype=jnp.int32)
    half = jnp.asarray(0.5, dtype=seats.dtype)

    # Trap #2: exact branchless 3-CAS compare-exchange sorting network in FP32.
    a = seats[..., SUIT_DISC_COL_START].astype(jnp.float32)
    b = seats[..., SUIT_DISC_COL_START + 1].astype(jnp.float32)
    c = seats[..., SUIT_DISC_COL_START + 2].astype(jnp.float32)
    ab_lo = jnp.minimum(a, b)
    ab_hi = jnp.maximum(a, b)
    hi = jnp.maximum(ab_hi, c)
    t = jnp.minimum(ab_hi, c)
    lo = jnp.minimum(ab_lo, t)
    mid = jnp.maximum(ab_lo, t)

    # Trap #3: replace suited meld suit entries (meld_present & old_suit < 3) with 0.5.
    meld_kind = seats[..., 65:89:6].astype(jnp.float32)
    meld_suit = seats[..., 66:90:6].astype(jnp.float32)
    meld_rep = (meld_kind > jnp.float32(0.0)) & (
        jnp.clip(jnp.rint(meld_suit * jnp.float32(3.0)).astype(jnp.int32), 0, 3) < 3
    )
    replace_meld = (
        ((col_idx == MELD_SUIT_COLS[0]) & meld_rep[..., 0:1])
        | ((col_idx == MELD_SUIT_COLS[1]) & meld_rep[..., 1:2])
        | ((col_idx == MELD_SUIT_COLS[2]) & meld_rep[..., 2:3])
        | ((col_idx == MELD_SUIT_COLS[3]) & meld_rep[..., 3:4])
    )
    out = jnp.where(replace_meld, half, seats)
    out = jnp.where(col_idx == SUIT_DISC_COL_START, lo.astype(seats.dtype)[..., None], out)
    out = jnp.where(col_idx == SUIT_DISC_COL_START + 1, mid.astype(seats.dtype)[..., None], out)
    out = jnp.where(col_idx == SUIT_DISC_COL_START + 2, hi.astype(seats.dtype)[..., None], out)
    return out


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


__all__ = [
    "GREEN_COL_IDX",
    "GREEN_FACES",
    "MELD_KIND_COLS",
    "MELD_SUIT_COLS",
    "S3_ACTION_ID_LUT",
    "S3_COMPOSE",
    "S3_DESC_FACE_LUT",
    "S3_GREEN_MASK_34",
    "S3_INV_PERMS",
    "S3_INV_PERM_IDS",
    "S3_MELD_SUIT_IDX_LUT",
    "S3_MELD_SUIT_LUT",
    "S3_NUM_PERMS",
    "S3_PERMS",
    "S3_TILE37_GATHER",
    "S3_TILE37_LUT",
    "S3_TOKEN39_GATHER",
    "SUIT_DISC_COL_START",
    "compose_perm_id",
    "invert_perm_id",
    "permute_b1_cd1",
    "permute_b2_mask_u32",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_priv_extra",
    "permute_privq_batch",
    "permute_tok_ext",
    "permute_tok_pub",
    "permute_tok_pub_packed",
    "project_s3_equiv_grads",
    "project_s3_equiv_params",
    "sanitize_tok_pub_s3",
    "sanitize_tok_pub_s3_packed",
]
