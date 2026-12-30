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

import jax
import jax.numpy as jnp
import numpy as np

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
