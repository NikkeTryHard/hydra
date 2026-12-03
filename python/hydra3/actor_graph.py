"""Bounded bucketed CUDA graph replay for one frozen eager actor rollout."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .learn_batch import score_policy
from .model import Policy

# Power-of-2 row buckets and fixed candidate ceiling cover >99% of turns with at
# most five CUDA graphs, avoiding exact-shape misses while preserving eager
# arithmetic. Wider legal sets or larger cohorts fall back to exact eager scoring.
_CANDIDATES = 16
_MIN_ROWS = 64
_MAX_ROWS = 1024


@dataclass(slots=True)
class _Bucket:
    tokens: Tensor
    actions: Tensor
    graph: torch.cuda.CUDAGraph
    outputs: tuple[Tensor, Tensor, Tensor]
    last_width: int

    def load(self, tokens: Tensor, actions: Tensor) -> None:
        rows, width = actions.shape[:2]
        self.tokens[:rows].copy_(tokens)
        self.actions[:rows, :width].copy_(actions)
        if width < self.last_width:
            self.actions[:, width : self.last_width].fill_(-1)
        self.last_width = width


def _make_bf16_shadow(model: nn.Module, device: torch.device) -> nn.Module | None:
    """Pre-cast a frozen Policy's weights to BF16 once per rollout (1.76 MiB).

    Eliminates 54 FP32->BF16 parameter cast kernels on every graph replay while
    running identical BF16 linear/attention/LayerNorm arithmetic.
    """
    if not isinstance(model, Policy):
        return None
    shadow = Policy(model.config).to(device=device, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for dst, src in zip(shadow.parameters(), model.parameters(), strict=True):
            dst.copy_(src)
    return shadow


def _score_bf16_shadow(
    shadow: nn.Module, tokens: Tensor, actions: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    logits, value = shadow(tokens, actions)
    logits = logits.float()
    value = value.float()
    mask = actions[:, :, 0] >= 0
    masked = logits.masked_fill(~mask, float("-inf"))
    return masked, value, mask


class ActorGraphs:
    """Capture power-of-2 bucketed eager shapes for one frozen rollout policy."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._pool = torch.cuda.graph_pool_handle()
        self._buckets: dict[int, _Bucket] = {}
        self._model: nn.Module | None = None
        self._shadow: nn.Module | None = None
        self.hits = 0

    def __call__(
        self, model: nn.Module, tokens: Tensor, actions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self._model is None:
            self._model = model
            self._shadow = _make_bf16_shadow(model, self._device)
        elif self._model is not model:
            raise ValueError("ActorGraphs cannot replay a different policy's weights")

        rows, width = actions.shape[:2]
        if rows > _MAX_ROWS or width > _CANDIDATES:
            return score_policy(model, tokens, actions)

        size = max(_MIN_ROWS, 1 << (rows - 1).bit_length())
        bucket = self._buckets.get(size)
        if bucket is None:
            bucket = self._capture(model, tokens, actions, size)
            self._buckets[size] = bucket

        bucket.load(tokens, actions)
        bucket.graph.replay()
        self.hits += 1
        logits, value, mask = bucket.outputs
        # Collection keeps values past the next replay, which overwrites graph outputs.
        return logits[:rows, :width], value[:rows].clone(), mask[:rows, :width]

    def _capture(self, model: nn.Module, tokens: Tensor, actions: Tensor, size: int) -> _Bucket:
        shadow = self._shadow
        tok_dtype = torch.bfloat16 if shadow is not None else tokens.dtype
        x = tokens.new_zeros((size, *tokens.shape[1:]), dtype=tok_dtype)
        y = actions.new_full((size, _CANDIDATES, actions.shape[-1]), -1)
        current = torch.cuda.current_stream(tokens.device)
        self._stream.wait_stream(current)

        def run() -> tuple[Tensor, Tensor, Tensor]:
            if shadow is not None:
                return _score_bf16_shadow(shadow, x, y)
            return score_policy(model, x, y)

        # Warm up kernels and allocators on the capture stream before recording.
        with (
            torch.no_grad(),
            torch.cuda.stream(self._stream),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=shadow is None, cache_enabled=False
            ),
        ):
            run()
        current.wait_stream(self._stream)
        graph = torch.cuda.CUDAGraph()
        # Only this thread submits actor work. XLA can manage independent device
        # buffers on its worker threads; a process-wide capture can be invalidated by them.
        with (
            torch.no_grad(),
            torch.cuda.graph(
                graph,
                pool=self._pool,
                stream=self._stream,
                capture_error_mode="thread_local",
            ),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=shadow is None, cache_enabled=False
            ),
        ):
            outputs = run()
        return _Bucket(x, y, graph, outputs, _CANDIDATES)
