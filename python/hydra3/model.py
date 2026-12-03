"""Public policy contract: one rich-state encode and one candidate readout."""

import torch
from torch import Tensor, nn

from .layernorm import can_use_triton_cat2_layernorm, triton_bf16_cat2_layer_norm
from .model_config import SCORER_EDIT, ModelConfig
from .model_encoder import TokenEncoder, layer_norm
from .model_schema import (
    ACTION_ID,
    ACTION_WIDTH,
    MATCH_TOKEN,
    MAX_OWN_COUNT,
    OWN_COUNT,
    OWN_RED,
    SELF_SEAT_TOKEN,
    TILE_TOKENS,
    TOKEN_COUNT,
    TOKEN_WIDTH,
)
from .model_scorer import EditScorer, PlainScorer
from .readout_kernels import packed_scorer_inputs, readout_rows, select_token_rows
from .scorer_kernels import (
    can_use_fused_desc_edit, can_use_triton_linear_gelu, triton_bf16_linear_gelu,
)

__all__ = ["ModelConfig", "Policy"]


class _ScoreHead(nn.Module):
    """Shared nonlinear readout from one candidate representation to a logit."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def forward(self, representation: Tensor) -> Tensor:
        norm = self.net[0]
        assert isinstance(norm, nn.LayerNorm)
        x = layer_norm(norm, representation)
        first = self.net[1]
        if isinstance(first, nn.Linear) and can_use_triton_linear_gelu(x, first):
            return self.net[3](triton_bf16_linear_gelu(x, first)).squeeze(-1)
        x_2d = x.reshape(-1, x.shape[-1])
        return self.net[3](self.net[2](self.net[1](x_2d))).view(x.shape[:-1])


class _Critic(nn.Module):
    """Actor-only placement critic from the match and self-seat tokens."""

    def __init__(self, width: int) -> None:
        super().__init__()
        critic_width = 2 * width
        self.net = nn.Sequential(
            nn.LayerNorm(critic_width),
            nn.Linear(critic_width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def forward(self, context: Tensor) -> Tensor:
        norm = self.net[0]
        assert isinstance(norm, nn.LayerNorm)
        match_tok = context[:, MATCH_TOKEN - TILE_TOKENS]
        self_tok = context[:, SELF_SEAT_TOKEN - TILE_TOKENS]
        if (
            can_use_triton_cat2_layernorm(match_tok, self_tok, norm.weight, norm.bias)
            and norm.weight is not None
            and norm.bias is not None
        ):
            x = triton_bf16_cat2_layer_norm(match_tok, self_tok, norm.weight, norm.bias, norm.eps)
        else:
            x = layer_norm(norm, torch.cat((match_tok, self_tok), dim=-1))
        return self.net[3](self.net[2](self.net[1](x))).squeeze(-1)


class Policy(nn.Module):
    """Scores every legal candidate from one shared encoding of the table."""

    config: ModelConfig
    scorer: EditScorer | PlainScorer

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if not isinstance(config, ModelConfig):
            raise TypeError(f"config must be ModelConfig, got {type(config)!r}")
        self.config = config
        self.encoder = TokenEncoder(config.width, config.depth, config.heads, config.ff)
        if config.scorer == SCORER_EDIT:
            self.scorer = EditScorer(config.width)
        else:
            self.scorer = PlainScorer(config.width)
        self.score = _ScoreHead(config.width)
        self.critic = _Critic(config.width)

    def forward(
        self, tokens: Tensor, candidates: Tensor, *, _readout_capacity: int = 0
    ) -> tuple[Tensor, Tensor]:
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (TOKEN_COUNT, TOKEN_WIDTH):
            raise ValueError(
                f"tokens must be [B, {TOKEN_COUNT}, {TOKEN_WIDTH}], got {tuple(tokens.shape)}"
            )
        if candidates.ndim != 3 or candidates.shape[2] != ACTION_WIDTH:
            raise ValueError(
                f"candidates must be [B, K, {ACTION_WIDTH}], got {tuple(candidates.shape)}"
            )
        if tokens.shape[0] != candidates.shape[0]:
            raise ValueError("tokens and candidates must share a batch size")
        if not tokens.is_floating_point():
            raise TypeError("tokens must be floating point")
        if candidates.is_floating_point() or candidates.is_complex():
            raise TypeError("candidates must be integer")

        # Only the streamed learner supplies a bound from the native action encoder.
        # Other callers, including externally constructed batches, stay dense.
        readout = readout_rows(candidates, _readout_capacity) if _readout_capacity else None
        encoded = self.encoder(tokens, readout)
        scorer = self.scorer
        packed = readout is not None and encoded.shape[1] != TOKEN_COUNT
        if isinstance(scorer, EditScorer):
            own_counts = tokens[:, :TILE_TOKENS, OWN_COUNT].clamp(0, MAX_OWN_COUNT)
            own_reds = tokens[:, :TILE_TOKENS, OWN_RED].clamp(0, 1)
            if (packed and readout is not None and encoded.shape[1] <= TILE_TOKENS
                    and can_use_fused_desc_edit(encoded, candidates, own_counts, own_reds)):
                actions, counts, reds, context = packed_scorer_inputs(
                    encoded, candidates, own_counts, own_reds, *readout
                )
                representation = scorer(encoded, actions, counts, reds, context=context)
            else:
                if packed and readout is not None:
                    encoded = select_token_rows(encoded, readout[1], readout[0])
                context = encoded[:, TILE_TOKENS:]
                representation = scorer(encoded, candidates, own_counts, own_reds)
        else:
            if packed and readout is not None:
                encoded = select_token_rows(encoded, readout[1], readout[0])
            context = encoded[:, TILE_TOKENS:]
            representation = scorer(encoded, candidates)

        logits = self.score(representation)
        legal = candidates[..., ACTION_ID] >= 0
        logits = logits.masked_fill(~legal, float("-inf"))
        return logits, self.critic(context)
