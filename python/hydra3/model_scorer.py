"""Candidate scorers over one shared rich-state encoding.

Both scorers read the same encoded state, global actor and match context, and
raw semantic action fields. The edit scorer adds the private hand-change
channel: the difference of one shared nonlinear map applied to the before and
after own count/red state of every touched tile, with duplicate face slots
aggregated before pooling.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layernorm import can_use_triton_cat2_layernorm, triton_bf16_cat2_layer_norm
from .model_action import ActionView, action_view, gather_tiles
from .model_descriptor import DescriptorEncoder
from .model_encoder import layer_norm
from .model_schema import (
    ACTION_REMOVAL_COUNT,
    MAX_OWN_COUNT,
    TILE_FACES,
)
from .scorer_kernels import (
    can_use_fused_desc_edit,
    can_use_triton_linear,
    can_use_triton_linear_gelu,
    fused_descriptor_and_edit_fwd,
    triton_bf16_linear,
    triton_bf16_linear_gelu,
)

# Own count and own red for one side of a before/after state pair.
_EDIT_STATE_COUNT = 2


class EditScorer(nn.Module):
    """Fuses the private hand change with the shared public action descriptor."""

    slot_precedes: Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
        self.descriptor = DescriptorEncoder(width)
        self.edit = nn.Sequential(
            nn.Linear(width + _EDIT_STATE_COUNT, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        fused_width = 2 * width
        self.fuse = nn.Sequential(
            nn.LayerNorm(fused_width),
            nn.Linear(fused_width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        slots = ACTION_REMOVAL_COUNT
        self.register_buffer(
            "slot_precedes",
            torch.tril(torch.ones(slots, slots, dtype=torch.bool), diagonal=-1),
            persistent=False,
        )

    def forward(
        self,
        encoded: Tensor,
        candidates: Tensor,
        own_counts: Tensor,
        own_reds: Tensor,
        *,
        context: Tensor | None = None,
    ) -> Tensor:
        width = encoded.shape[-1]
        desc_first = self.descriptor.projection[0]
        edit_first = self.edit[0]
        edit_second = self.edit[2]
        assert (
            isinstance(desc_first, nn.Linear)
            and isinstance(edit_first, nn.Linear)
            and isinstance(edit_second, nn.Linear)
        )
        # A packed readout has already remapped every primary and removal face;
        # its separate context contains the seats followed by the match token.
        batch = encoded.shape[0]
        w0 = desc_first.weight
        w_prim = w0[:, 2 * width : 3 * width]
        w_rem = w0[:, 3 * width : 4 * width]
        w_edit_tile = edit_first.weight[:, :width]
        tiles = encoded[:, :TILE_FACES] if context is None else encoded
        tile_in = tiles.reshape(-1, width)
        w_tile_all = torch.cat((w_prim, w_rem, w_edit_tile), dim=0)
        if can_use_triton_linear(tile_in, w_tile_all):
            tile_all = triton_bf16_linear(tile_in, w_tile_all).view(batch, tiles.shape[1], 3 * width)
        else:
            tile_all = F.linear(tile_in, w_tile_all).view(batch, tiles.shape[1], 3 * width)
        if can_use_fused_desc_edit(encoded, candidates, own_counts, own_reds):
            from .model_schema import SEAT_TOKENS, TILE_TOKENS

            w_kind = w0[:, :width]
            w_seat = w0[:, width : 2 * width]
            w_match = w0[:, 4 * width : 5 * width]
            w_actor = w0[:, 5 * width : 6 * width]
            w_scal = w0[:, 6 * width :]

            kind_table = F.linear(self.descriptor.kind.weight, w_kind)
            if context is None:
                context = encoded[:, TILE_TOKENS:]
            seats = context[:, :SEAT_TOKENS].reshape(-1, width)
            seat_proj = F.linear(seats, w_seat).view(batch, SEAT_TOKENS, width)
            null_seat_proj = F.linear(self.descriptor.null_seat, w_seat)
            null_prim = F.linear(self.descriptor.null_tile, w_prim)
            global_in = torch.cat((context[:, SEAT_TOKENS], context[:, 0]), dim=-1)
            global_term = F.linear(global_in, torch.cat((w_match, w_actor), dim=1), desc_first.bias)

            w_state = edit_first.weight[:, width:]
            w_count = w_state[:, 0] * (1.0 / MAX_OWN_COUNT)
            w_red = w_state[:, 1]
            assert edit_first.bias is not None

            desc_hidden, delta_hidden = fused_descriptor_and_edit_fwd(
                candidates,
                own_counts,
                own_reds,
                kind_table,
                seat_proj,
                null_seat_proj,
                tile_all,
                null_prim,
                global_term,
                w_scal,
                w_count,
                w_red,
                edit_first.bias,
            )
            desc_second = self.descriptor.projection[2]
            if isinstance(desc_second, nn.Linear) and can_use_triton_linear(
                desc_hidden, desc_second.weight
            ):
                public = triton_bf16_linear(desc_hidden, desc_second.weight, desc_second.bias)
            else:
                public = desc_second(desc_hidden)
            if can_use_triton_linear(delta_hidden, edit_second.weight):
                private = triton_bf16_linear(delta_hidden, edit_second.weight)
            else:
                private = F.linear(delta_hidden, edit_second.weight)
        else:
            tile_prim, tile_rem, tile_edit = tile_all.chunk(3, dim=-1)
            view = action_view(candidates)
            public = self.descriptor.forward_projected(encoded, view, tile_prim, tile_rem)
            private = self.private_edit(encoded, view, own_counts, own_reds, tile_edit=tile_edit)

        fuse_norm = self.fuse[0]
        assert isinstance(fuse_norm, nn.LayerNorm)
        if (
            can_use_triton_cat2_layernorm(private, public, fuse_norm.weight, fuse_norm.bias)
            and fuse_norm.weight is not None
            and fuse_norm.bias is not None
        ):
            fused = triton_bf16_cat2_layer_norm(
                private, public, fuse_norm.weight, fuse_norm.bias, fuse_norm.eps
            )
        else:
            fused = layer_norm(fuse_norm, torch.cat((private, public), dim=-1))
        fuse_first = self.fuse[1]
        fuse_second = self.fuse[3]
        if (
            isinstance(fuse_first, nn.Linear)
            and isinstance(fuse_second, nn.Linear)
            and can_use_triton_linear_gelu(fused, fuse_first)
        ):
            h = triton_bf16_linear_gelu(fused, fuse_first)
            if can_use_triton_linear(h, fuse_second.weight):
                return triton_bf16_linear(h, fuse_second.weight, fuse_second.bias)
            return fuse_second(h)
        fused_2d = fused.reshape(-1, fused.shape[-1])
        return self.fuse[3](self.fuse[2](self.fuse[1](fused_2d))).view(*fused.shape[:-1], width)

    def private_edit(
        self,
        encoded: Tensor,
        view: ActionView,
        own_counts: Tensor,
        own_reds: Tensor,
        *,
        tile_edit: Tensor | None = None,
    ) -> Tensor:
        """Pool one edit record per affected face, never per duplicate slot.

        The removal block is authoritative: ordinary discards, riichi and
        claims carry their actor-owned removals there. Duplicate face slots are
        aggregated with pairwise slot equality so each affected face yields one
        before/after state pair.

        Algebraically factors ``edit[0]`` over the 34 tiles (avoiding an unaligned
        K=D+2 GEMM and 60 MB [B, K, 4, 2, D+2] stack) and factors linear ``edit[2]``
        outside the before/after difference and slot sum (8x fewer rows, identical
        result since ``edit[2].bias`` cancels in the difference).
        """
        width = encoded.shape[-1]
        edit_first = self.edit[0]
        edit_second = self.edit[2]
        assert isinstance(edit_first, nn.Linear) and isinstance(edit_second, nn.Linear)
        if tile_edit is None:
            tile_edit = F.linear(encoded[:, :TILE_FACES], edit_first.weight[:, :width])

        slot_present = view.removal_present
        safe_faces = view.removal
        slot_red = view.removal_red

        count = safe_faces.shape[1]
        same_face = safe_faces.unsqueeze(-1) == safe_faces.unsqueeze(-2)
        same_present = same_face & slot_present.unsqueeze(-2)
        duplicate = (same_present & self.slot_precedes).any(dim=-1)
        unique = slot_present & ~duplicate

        before_count = torch.gather(own_counts.unsqueeze(1).expand(-1, count, -1), 2, safe_faces)
        before_red = torch.gather(own_reds.unsqueeze(1).expand(-1, count, -1), 2, safe_faces)
        removed = same_present.sum(dim=-1).to(before_count.dtype)
        removed_red = (
            (same_present.to(slot_red.dtype) * slot_red.unsqueeze(-2))
            .sum(dim=-1)
            .to(before_red.dtype)
        )
        after_count = (before_count - removed).clamp(0, MAX_OWN_COUNT)
        after_red = (before_red - removed_red).clamp(0, 1)

        tiles = gather_tiles(tile_edit, safe_faces, slot_present)
        dtype = tiles.dtype
        w_state = edit_first.weight[:, width:].to(dtype)
        b_edit = edit_first.bias.to(dtype)
        w_count = w_state[:, 0] * (1.0 / MAX_OWN_COUNT)
        w_red = w_state[:, 1]

        before_proj = (
            b_edit
            + before_count.to(dtype).unsqueeze(-1) * w_count
            + before_red.to(dtype).unsqueeze(-1) * w_red
        )
        after_proj = (
            b_edit
            + after_count.to(dtype).unsqueeze(-1) * w_count
            + after_red.to(dtype).unsqueeze(-1) * w_red
        )
        diff = F.gelu(tiles + after_proj) - F.gelu(tiles + before_proj)
        delta_hidden = (diff * unique.unsqueeze(-1).to(dtype)).sum(dim=-2, dtype=dtype)
        return F.linear(delta_hidden, edit_second.weight)


class PlainScorer(nn.Module):
    """Rich-state control without an explicit before/after hand edit."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.descriptor = DescriptorEncoder(width)

    def forward(self, encoded: Tensor, candidates: Tensor) -> Tensor:
        representation, _ = self.descriptor(encoded, candidates)
        return representation
