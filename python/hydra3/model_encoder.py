"""Actor-visible rich-state encoder with fused scaled-dot-product attention."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import (
    can_use_selected_attention,
    can_use_short_attention,
    can_use_short_attention_input,
    selected_qkv_attention,
    short_qkv_attention,
)
from .layernorm import (
    can_use_triton_layernorm,
    can_use_triton_linear_add_layernorm,
    triton_bf16_add_layer_norm,
    triton_bf16_gelu_linear_add_layer_norm,
    triton_bf16_layer_norm,
    triton_bf16_linear_add_layer_norm,
)
from .model_schema import (
    HONOR_COUNT,
    RANK_COUNT,
    SEAT_TOKENS,
    SUIT_COUNT,
    TOKEN_WIDTH,
)
from .readout_kernels import select_token_rows
from .scorer_kernels import (
    can_use_triton_linear,
    can_use_triton_linear_gelu,
    triton_bf16_linear,
    triton_bf16_linear_gelu,
)


def layer_norm(norm: nn.LayerNorm, x: Tensor) -> Tensor:
    """Keep BF16 I/O under CUDA autocast while computing LayerNorm stats in FP32.

    Uses our single-pass vectorized Triton BF16 LayerNorm (fwd + single-pass bwd)
    in both eager and compiled CUDA execution, avoiding Inductor's two-pass bwd.
    """
    if x.dtype == torch.bfloat16 and x.is_cuda:
        if can_use_triton_layernorm(x, norm.weight, norm.bias):
            assert norm.weight is not None and norm.bias is not None
            return triton_bf16_layer_norm(x, norm.weight, norm.bias, norm.eps)
        with torch.amp.autocast("cuda", enabled=False):
            weight = norm.weight.to(x.dtype) if norm.weight is not None else None
            bias = norm.bias.to(x.dtype) if norm.bias is not None else None
            return F.layer_norm(x, norm.normalized_shape, weight, bias, norm.eps)
    return norm(x)


def add_layer_norm(norm: nn.LayerNorm, x: Tensor, delta: Tensor) -> tuple[Tensor, Tensor]:
    """Compute (x + delta, LN(x + delta)), fused in Triton for both inference and training."""
    if (
        x.dtype == torch.bfloat16
        and delta.dtype == torch.bfloat16
        and can_use_triton_layernorm(x, norm.weight, norm.bias)
    ):
        assert norm.weight is not None and norm.bias is not None
        return triton_bf16_add_layer_norm(x, delta, norm.weight, norm.bias, norm.eps)
    summed = x + delta
    return summed, layer_norm(norm, summed)


def _linear(layer: nn.Linear, x: Tensor) -> Tensor:
    if can_use_triton_linear(x, layer.weight):
        return triton_bf16_linear(x, layer.weight, layer.bias)
    return layer(x)


class _ResidualBlock(nn.Module):
    """Pre-norm attention and feed-forward residual block."""

    def __init__(self, width: int, heads: int, ff: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.norm_attention = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.norm_ff = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, ff),
            nn.GELU(),
            nn.Linear(ff, width),
        )

    def _run_ff(self, ff_in: Tensor) -> Tensor:
        first = self.ff[0]
        second = self.ff[2]
        if (
            isinstance(first, nn.Linear)
            and isinstance(second, nn.Linear)
            and can_use_triton_linear_gelu(ff_in, first)
        ):
            return _linear(second, triton_bf16_linear_gelu(ff_in, first))
        # Flatten 3D [B, T, D] -> 2D [B*T, D] so Inductor avoids _unsafe_view boundaries
        # and fuses addmm+GELU forward and mm+GELU-backward across every FFN block.
        orig_shape = ff_in.shape
        out_2d = self.ff(ff_in.reshape(-1, orig_shape[-1]))
        return out_2d.view(orig_shape)

    def _attend(self, qkv_in: Tensor, readout: tuple[Tensor, Tensor] | None = None) -> Tensor:
        batch, tokens, width = qkv_in.shape
        if can_use_short_attention_input(qkv_in, self.heads):
            # Fuse QKV bias addition into attention fwd and d_qkv_bias reduction into attention bwd,
            # eliminating 4 separate [B*T, 384] DRAM reduction passes (128 MB/step).
            if can_use_triton_linear(qkv_in, self.qkv.weight):
                qkv_raw = triton_bf16_linear(qkv_in, self.qkv.weight)
            else:
                qkv_raw = F.linear(qkv_in, self.qkv.weight)
            if readout is not None:
                selected, inverse = readout
                if can_use_selected_attention(qkv_raw, self.heads, selected, inverse):
                    # Every key and value stays in context; only gathered queries are computed.
                    return selected_qkv_attention(
                        qkv_raw, self.heads, selected, inverse, self.qkv.bias
                    )
            attended = short_qkv_attention(qkv_raw, self.heads, self.qkv.bias)
        else:
            qkv = _linear(self.qkv, qkv_in)
            if can_use_short_attention(qkv, self.heads):
                attended = short_qkv_attention(qkv, self.heads)
            else:
                qkv = qkv.view(batch, tokens, 3, self.heads, self.head_width)
                query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                attended = F.scaled_dot_product_attention(query, key, value, is_causal=False)
                attended = attended.transpose(1, 2).reshape(batch, tokens, width)
        if readout is not None:
            selected, inverse = readout
            attended = select_token_rows(attended, selected, inverse)
        return attended

    def forward(self, x: Tensor, normed_x: Tensor | None = None) -> Tensor:
        qkv_in = layer_norm(self.norm_attention, x) if normed_x is None else normed_x
        attended = self._attend(qkv_in)
        att_out = _linear(self.attention_out, attended)
        x, ff_in = add_layer_norm(self.norm_ff, x, att_out)
        return x + self._run_ff(ff_in)

    def forward_with_next_norm(
        self,
        x: Tensor,
        normed_x: Tensor,
        next_norm: nn.LayerNorm,
        readout: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Fuse att_out+add+norm_ff and ff[2]+add+next_norm into single-pass Triton epilogues."""
        attended = self._attend(normed_x, readout)
        if readout is not None:
            # Only the final block can discard output rows. Its attention still uses
            # every key and value, including tokens that no candidate mentions.
            selected, inverse = readout
            x = select_token_rows(x, selected, inverse)
        if can_use_triton_linear_add_layernorm(
            attended,
            self.attention_out.weight,
            self.attention_out.bias,
            x,
            self.norm_ff.weight,
            self.norm_ff.bias,
        ):
            assert (
                self.attention_out.bias is not None
                and self.norm_ff.weight is not None
                and self.norm_ff.bias is not None
            )
            x, ff_in = triton_bf16_linear_add_layer_norm(
                attended,
                self.attention_out.weight,
                self.attention_out.bias,
                x,
                self.norm_ff.weight,
                self.norm_ff.bias,
                self.norm_ff.eps,
            )
        else:
            att_out = _linear(self.attention_out, attended)
            x, ff_in = add_layer_norm(self.norm_ff, x, att_out)

        first = self.ff[0]
        second = self.ff[2]
        if isinstance(first, nn.Linear) and isinstance(second, nn.Linear):
            if can_use_triton_linear_gelu(ff_in, first):
                h = triton_bf16_linear_gelu(ff_in, first)
                if can_use_triton_linear_add_layernorm(
                    h,
                    second.weight,
                    second.bias,
                    x,
                    next_norm.weight,
                    next_norm.bias,
                ):
                    assert (
                        second.bias is not None
                        and next_norm.weight is not None
                        and next_norm.bias is not None
                    )
                    return triton_bf16_linear_add_layer_norm(
                        h,
                        second.weight,
                        second.bias,
                        x,
                        next_norm.weight,
                        next_norm.bias,
                        next_norm.eps,
                    )
                return add_layer_norm(next_norm, x, _linear(second, h))
            if (
                ff_in.is_cuda
                and ff_in.dtype == torch.bfloat16
                and second.bias is not None
                and next_norm.weight is not None
                and next_norm.bias is not None
                and second.out_features <= 256
                and second.in_features >= 32
                and second.in_features % 32 == 0
                and can_use_triton_layernorm(x, next_norm.weight, next_norm.bias)
            ):
                z_2d = first(ff_in.reshape(-1, ff_in.shape[-1]))
                return triton_bf16_gelu_linear_add_layer_norm(
                    z_2d,
                    second.weight,
                    second.bias,
                    x,
                    next_norm.weight,
                    next_norm.bias,
                    next_norm.eps,
                )
        return add_layer_norm(next_norm, x, self._run_ff(ff_in))


class _RoleBias(nn.Module):
    """Suit-rank tile positions plus distinct honor, seat and match roles."""

    suit_index: Tensor
    rank_index: Tensor
    honor_index: Tensor
    seat_index: Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
        self.suit = nn.Embedding(SUIT_COUNT, width)
        self.rank = nn.Embedding(RANK_COUNT, width)
        self.honor = nn.Embedding(HONOR_COUNT, width)
        self.seat = nn.Embedding(SEAT_TOKENS, width)
        self.match = nn.Parameter(torch.zeros(width))
        suit_index = torch.arange(SUIT_COUNT).repeat_interleave(RANK_COUNT)
        rank_index = torch.arange(RANK_COUNT).repeat(SUIT_COUNT)
        honor_index = torch.arange(HONOR_COUNT)
        seat_index = torch.arange(SEAT_TOKENS)
        self.register_buffer("suit_index", suit_index, persistent=False)
        self.register_buffer("rank_index", rank_index, persistent=False)
        self.register_buffer("honor_index", honor_index, persistent=False)
        self.register_buffer("seat_index", seat_index, persistent=False)

    def forward(self) -> Tensor:
        suited = self.suit(self.suit_index) + self.rank(self.rank_index)
        honors = self.honor(self.honor_index)
        seats = self.seat(self.seat_index)
        return torch.cat((suited, honors, seats, self.match.unsqueeze(0)), dim=0)


class TokenEncoder(nn.Module):
    """Encodes one rich 39-token state per acting seat."""

    def __init__(self, width: int, depth: int, heads: int, ff: int) -> None:
        super().__init__()
        self.features = nn.Linear(TOKEN_WIDTH, width)
        self.roles = _RoleBias(width)
        self.norm_in = nn.LayerNorm(width)
        self.blocks = nn.ModuleList([_ResidualBlock(width, heads, ff) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(width)

    def forward(self, tokens: Tensor, readout: tuple[Tensor, Tensor] | None = None) -> Tensor:
        projected = _linear(self.features, tokens)
        x = layer_norm(self.norm_in, projected + self.roles().to(projected.dtype))
        if x.dtype == torch.bfloat16 and x.is_cuda and len(self.blocks) > 0:
            first = self.blocks[0]
            assert isinstance(first, _ResidualBlock)
            normed = layer_norm(first.norm_attention, x)
            for idx, block in enumerate(self.blocks):
                assert isinstance(block, _ResidualBlock)
                if idx + 1 < len(self.blocks):
                    nxt = self.blocks[idx + 1]
                    assert isinstance(nxt, _ResidualBlock)
                    x, normed = block.forward_with_next_norm(x, normed, nxt.norm_attention)
                else:
                    _, out = block.forward_with_next_norm(x, normed, self.norm_out, readout)
                    return out
        for block in self.blocks:
            x = block(x)
        return layer_norm(self.norm_out, x)
