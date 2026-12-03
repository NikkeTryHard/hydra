"""Select final encoder outputs without removing any token from the attention context."""

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

from .model_schema import (
    ACTION_ID,
    ACTION_PRIMARY_FACE,
    ACTION_REMOVAL_COUNT,
    ACTION_REMOVAL_FIRST,
    ACTION_SOURCE,
    MATCH_TOKEN,
    SEAT_TOKENS,
    SELF_SEAT_TOKEN,
    TILE_FACES,
    TOKEN_COUNT,
)

_C_ID = tl.constexpr(ACTION_ID)
_C_PRIMARY = tl.constexpr(ACTION_PRIMARY_FACE)
_C_REMOVAL = tl.constexpr(ACTION_REMOVAL_FIRST)
_C_SLOTS = tl.constexpr(ACTION_REMOVAL_COUNT)
_C_SOURCE = tl.constexpr(ACTION_SOURCE)
_C_FACES = tl.constexpr(TILE_FACES)
_C_SEATS = tl.constexpr(SEAT_TOKENS)
_C_ALWAYS = tl.constexpr((1 << SELF_SEAT_TOKEN) | (1 << MATCH_TOKEN))


@triton.jit
def _token_bit(index, present):
    return tl.where(present, tl.full((), 1, tl.int64) << tl.where(present, index, 0), 0)


@triton.jit
def _union(left, right):
    return left | right


@triton.jit
def _readout_rows_kernel(
    actions, selected, inverse, stride_b, stride_k, stride_field,
    k: tl.constexpr, n: tl.constexpr, capacity: tl.constexpr,
    block_k: tl.constexpr, block_t: tl.constexpr,
):
    batch = tl.program_id(0)
    slot = tl.arange(0, block_k)
    base = actions + batch * stride_b + slot * stride_k
    legal = (slot < k) & (tl.load(base + _C_ID * stride_field, slot < k, other=-1) >= 0)
    seat = tl.load(base + _C_SOURCE * stride_field, slot < k, other=-1)
    primary = tl.load(base + _C_PRIMARY * stride_field, slot < k, other=-1)
    bits = _token_bit(_C_FACES + seat, legal & (seat >= 0) & (seat < _C_SEATS))
    bits |= _token_bit(primary, legal & (primary >= 0) & (primary < _C_FACES))
    for j in tl.static_range(_C_SLOTS):
        face = tl.load(base + (_C_REMOVAL + j) * stride_field, slot < k, other=-1)
        bits |= _token_bit(face, legal & (face >= 0) & (face < _C_FACES))
    needed = tl.reduce(bits, 0, _union) | _C_ALWAYS
    token = tl.arange(0, block_t)
    active = ((needed >> token.to(tl.int64)) & 1).to(tl.int32)
    total = tl.sum(active, 0)
    tl.device_assert(total <= capacity, "readout capacity is smaller than the native chunk bound")
    rank = tl.cumsum(active, 0) - active
    # Fill unused capacity with distinct real tokens. Both maps are then one-to-one,
    # so backward is the inverse gather, not a scatter with contended atomic adds.
    position = tl.where(active != 0, rank, total + token - rank)
    tl.store(selected + batch * capacity + position, token, (token < n) & (position < capacity))
    tl.store(inverse + batch * n + token, tl.where(position < capacity, position, -1), token < n)


_READOUT_ROWS: Any = _readout_rows_kernel


@triton_op("hydra3::readout_rows", mutates_args={})
def readout_rows(actions: Tensor, capacity: int) -> tuple[Tensor, Tensor]:
    """Build gather and inverse maps. The caller supplies a proven upper bound on live tokens."""
    batch, k, _ = actions.shape
    selected = actions.new_empty((batch, capacity), dtype=torch.int32)
    inverse = actions.new_empty((batch, TOKEN_COUNT), dtype=torch.int32)
    wrap_triton(_READOUT_ROWS)[(batch,)](
        actions, selected, inverse, *actions.stride(), k, TOKEN_COUNT, capacity,
        triton.next_power_of_2(k), triton.next_power_of_2(TOKEN_COUNT), num_warps=1,
    )
    return selected, inverse


def packed_scorer_inputs(
    encoded: Tensor, actions: Tensor, counts: Tensor, reds: Tensor, selected: Tensor, inverse: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Use packed row IDs for faces, but preserve the canonical seat order and descriptor flags."""
    def remap(faces: Tensor) -> Tensor:
        valid = (faces >= 0) & (faces < TILE_FACES)
        ids = faces.clamp(0, TILE_FACES - 1).long().flatten(1)
        slots = inverse.gather(1, ids).reshape_as(faces)
        return torch.where(valid, slots, -1).to(faces.dtype)

    first = ACTION_REMOVAL_FIRST
    end = first + ACTION_REMOVAL_COUNT
    actions = torch.cat((
        actions[..., :ACTION_PRIMARY_FACE],
        remap(actions[..., ACTION_PRIMARY_FACE:ACTION_PRIMARY_FACE + 1]),
        actions[..., ACTION_PRIMARY_FACE + 1:first],
        remap(actions[..., first:end]),
        actions[..., end:],
    ), dim=-1)
    # Seat and filler slots are never addressed as tile faces. The critic's
    # own seat and match slot, and every legal source seat, are always present.
    tile_ids = selected.clamp_max(TILE_FACES - 1).long()
    seat_ids = inverse[:, TILE_FACES:].clamp_min(0).long().unsqueeze(-1)
    context = encoded.gather(1, seat_ids.expand(-1, -1, encoded.shape[-1]))
    return actions, counts.gather(1, tile_ids), reds.gather(1, tile_ids), context


@triton.jit
def _select_rows_kernel(
    x, mapping, out, stride_b, stride_t, stride_d, map_b, map_t,
    rows: tl.constexpr, width: tl.constexpr, block_d: tl.constexpr, block_r: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = tile // tl.cdiv(rows, block_r)
    row = (tile % tl.cdiv(rows, block_r)) * block_r + tl.arange(0, block_r)
    col = tl.arange(0, block_d)
    source = tl.load(mapping + batch * map_b + row * map_t, row < rows, other=-1)
    value = tl.load(
        x + batch * stride_b + tl.maximum(source, 0)[:, None] * stride_t + col[None, :] * stride_d,
        (source >= 0)[:, None] & (col < width)[None, :], other=0.0,
    )
    tl.store(out + (batch * rows + row[:, None]) * width + col[None, :], value,
             (row < rows)[:, None] & (col < width)[None, :])


_SELECT_ROWS: Any = _select_rows_kernel


@triton_op("hydra3::select_token_rows", mutates_args={})
def select_token_rows(x: Tensor, mapping: Tensor, inverse: Tensor) -> Tensor:
    """Gather a partial permutation independently per state, writing zero for missing rows."""
    batch, rows = mapping.shape
    width = x.shape[-1]
    out = x.new_empty((batch, rows, width))
    wrap_triton(_SELECT_ROWS)[(batch * triton.cdiv(rows, 8),)](
        x, mapping, out, *x.stride(), *mapping.stride(), rows, width,
        triton.next_power_of_2(width), 8, num_warps=4,
    )
    return out


def _save_maps(ctx: Any, inputs: tuple[Tensor, Tensor, Tensor], output: Tensor) -> None:
    _, mapping, inverse = inputs
    ctx.save_for_backward(mapping, inverse)


def _backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
    mapping, inverse = ctx.saved_tensors
    return select_token_rows(grad, inverse, mapping), None, None


select_token_rows.register_autograd(_backward, setup_context=_save_maps)
