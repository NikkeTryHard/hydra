"""Raw semantic action descriptor plus global actor and match context."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model_action import ActionView, action_view, gather_projected_seat, gather_tiles
from .model_schema import (
    ACTION_KIND_COUNT,
    ACTION_REMOVAL_COUNT,
    MATCH_TOKEN,
    SEAT_TOKENS,
    SELF_SEAT_TOKEN,
    TILE_FACES,
    TILE_TOKENS,
)

# Kind, source seat, primary tile, consumed tiles, match token and actor token.
_VECTOR_COUNT = 6
# Primary red, drawn marker, riichi and claim bits; source and primary presence;
# removal presence and red bits for every removal slot.
_SCALAR_COUNT = 4 + 2 + 2 * ACTION_REMOVAL_COUNT


class DescriptorEncoder(nn.Module):
    """Shared candidate features: kind, touched tiles/seat and public markers."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.kind = nn.Embedding(ACTION_KIND_COUNT, width)
        self.null_seat = nn.Parameter(torch.zeros(width))
        self.null_tile = nn.Parameter(torch.zeros(width))
        self.projection = nn.Sequential(
            nn.Linear(_VECTOR_COUNT * width + _SCALAR_COUNT, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    def forward_projected(
        self,
        encoded: Tensor,
        view: ActionView,
        tile_prim: Tensor,
        tile_rem: Tensor,
    ) -> Tensor:
        """Evaluate the first projection algebraically without materializing [B, K, 6D+14].

        Each semantic block of ``projection[0].weight`` multiplies its small source
        tensor (34 tiles, 4 seats, 13 kinds, or 1 global pair per state) before
        candidate gathering, avoiding a [B, K, 782] concat and misaligned K=782 GEMM
        while keeping identical parameters and mathematical output.
        """
        width = encoded.shape[-1]
        first = self.projection[0]
        assert isinstance(first, nn.Linear)
        w0 = first.weight
        b0 = first.bias
        w_kind = w0[:, :width]
        w_seat = w0[:, width : 2 * width]
        w_prim = w0[:, 2 * width : 3 * width]
        w_match = w0[:, 4 * width : 5 * width]
        w_actor = w0[:, 5 * width : 6 * width]
        w_scal = w0[:, 6 * width :]

        kind_table = F.linear(self.kind.weight, w_kind)
        kind_term = F.embedding(view.kind, kind_table)

        batch = encoded.shape[0]
        seats = encoded[:, TILE_TOKENS : TILE_TOKENS + SEAT_TOKENS].reshape(-1, width)
        seat_proj = F.linear(seats, w_seat).view(batch, SEAT_TOKENS, width)
        null_seat_proj = F.linear(self.null_seat, w_seat)
        seat_term = gather_projected_seat(
            seat_proj, view.source, view.source_present, null_seat_proj
        )

        null_prim = F.linear(self.null_tile, w_prim)
        prim_term = gather_tiles(
            tile_prim,
            view.primary.unsqueeze(-1),
            view.primary_present.unsqueeze(-1),
            null_prim,
        ).squeeze(2)

        rem_gathered = gather_tiles(tile_rem, view.removal, view.removal_present)
        rem_term = rem_gathered.sum(dim=2, dtype=tile_rem.dtype)

        global_in = torch.cat((encoded[:, MATCH_TOKEN], encoded[:, SELF_SEAT_TOKEN]), dim=-1)
        global_term = F.linear(global_in, torch.cat((w_match, w_actor), dim=1), b0).unsqueeze(1)

        scalars = torch.cat(
            (
                view.primary_red.unsqueeze(-1),
                view.drawn_discard.unsqueeze(-1),
                view.declare_riichi.unsqueeze(-1),
                view.claim_intent.unsqueeze(-1),
                view.source_present.to(torch.float32).unsqueeze(-1),
                view.primary_present.to(torch.float32).unsqueeze(-1),
                view.removal_present.to(torch.float32),
                view.removal_red,
            ),
            dim=-1,
        ).to(encoded.dtype)
        # Pad 14 scalar columns to 16 on CUDA BF16 so Tensor Core GEMMs stay align8.
        if encoded.is_cuda and scalars.dtype == torch.bfloat16:
            scalars = F.pad(scalars, (0, 2))
            w_scal = F.pad(w_scal, (0, 2))
        scal_term = F.linear(scalars, w_scal)

        hidden = F.gelu(kind_term + seat_term + prim_term + rem_term + global_term + scal_term)
        return self.projection[2](hidden)

    def forward(self, encoded: Tensor, candidates: Tensor) -> tuple[Tensor, ActionView]:
        view = action_view(candidates)
        batch, _, width = encoded.shape
        first = self.projection[0]
        assert isinstance(first, nn.Linear)
        w0 = first.weight
        w_prim = w0[:, 2 * width : 3 * width]
        w_rem = w0[:, 3 * width : 4 * width]
        tile_in = encoded[:, :TILE_FACES].reshape(-1, width)
        tile_both = F.linear(tile_in, torch.cat((w_prim, w_rem), dim=0)).view(
            batch, TILE_FACES, 2 * width
        )
        tile_prim, tile_rem = tile_both.chunk(2, dim=-1)
        return self.forward_projected(encoded, view, tile_prim, tile_rem), view
