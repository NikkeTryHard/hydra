"""CUDA minibatch preparation for the packed MJAI training stream."""

import math
from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

from .learn_batch import DecisionTensors
from .model_schema import ACTION_WIDTH, TOKEN_COUNT, TOKEN_WIDTH


@triton.jit
def _gather_bc_kernel(
    index_ptr,
    tokens_ptr,
    actions_ptr,
    offsets_ptr,
    legal_ptr,
    chosen_ptr,
    target_ptr,
    actor_ptr,
    out_tokens,
    out_actions,
    out_chosen,
    out_target,
    out_actor,
    out_count,
    step_ptr,
    lr_ptr,
    base_lr,
    min_lr,
    warmup_steps,
    decay_steps,
    index_stride,
    token_elems: tl.constexpr,
    action_width: tl.constexpr,
    action_elems: tl.constexpr,
    block_tokens: tl.constexpr,
    block_actions: tl.constexpr,
    block_count: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.num_programs(0) - 1
    if pid < rows:
        row = tl.load(index_ptr + pid * index_stride)
        dst = pid.to(tl.int64)
        t = tl.arange(0, block_tokens)
        tokens = tl.load(tokens_ptr + row * token_elems + t, mask=t < token_elems, other=0)
        tl.store(out_tokens + dst * token_elems + t, tokens, mask=t < token_elems)

        start = tl.load(offsets_ptr + row)
        legal = tl.load(legal_ptr + row)
        a = tl.arange(0, block_actions)
        actions = tl.load(
            actions_ptr + start * action_width + a,
            mask=(a < action_elems) & (a < legal * action_width),
            other=-1,
        )
        tl.store(out_actions + dst * action_elems + a, actions, mask=a < action_elems)
        tl.store(out_chosen + pid, tl.load(chosen_ptr + row))
        tl.store(out_target + pid, tl.load(target_ptr + row))
        tl.store(out_actor + pid, tl.load(actor_ptr + row))
    else:
        # Read the source mask, not out_actor: CUDA does not order blocks within a launch.
        # One block owns the count and schedule, so replay needs neither a memset nor atomics.
        lanes = tl.arange(0, block_count)
        counts = tl.full((block_count,), 0, tl.int32)
        for i in range(tl.cdiv(rows, block_count)):
            pos = i * block_count + lanes
            idx = tl.load(index_ptr + pos * index_stride, mask=pos < rows, other=0)
            active = tl.load(actor_ptr + idx, mask=pos < rows, other=0)
            counts += active.to(tl.int32)
        tl.store(out_count, tl.sum(counts, 0))

        if step_ptr is not None:
            step = tl.load(step_ptr)
            if step < warmup_steps:
                lr = base_lr * ((step + 1).to(tl.float32) / tl.maximum(warmup_steps, 1))
            else:
                progress = tl.minimum((step - warmup_steps).to(tl.float32) / decay_steps, 1.0)
                lr = min_lr + (base_lr - min_lr) * (0.5 * (1.0 + tl.cos(math.pi * progress)))
            tl.store(lr_ptr, lr)
            tl.store(step_ptr, step + 1)


_GATHER_BC: Any = _gather_bc_kernel


def gather_bc_batch(
    decisions: DecisionTensors,
    actor_mask: Tensor,
    indices: Tensor,
    widest: int,
    *,
    step: Tensor | None,
    lr_out: Tensor | None,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    decay_steps: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Gather from contiguous stream slabs, padding every unused descriptor field with -1.

    A captured optimizer supplies its device step and LR. Both are absent when the host
    schedules the optimizer. Outputs are allocated at capture, not on graph replay.
    """
    assert (step is None) == (lr_out is None)
    rows = indices.numel()
    tokens = decisions.tokens.new_empty((rows, TOKEN_COUNT, TOKEN_WIDTH))
    actions = decisions.actions.new_empty((rows, widest, ACTION_WIDTH))
    chosen = decisions.chosen_index.new_empty((rows,))
    target = decisions.target.new_empty((rows,))
    actor = actor_mask.new_empty((rows,))
    count = indices.new_empty((), dtype=torch.int64)
    token_elems = TOKEN_COUNT * TOKEN_WIDTH
    action_elems = widest * ACTION_WIDTH
    _GATHER_BC[(rows + 1,)](
        indices,
        decisions.tokens,
        decisions.actions,
        decisions.offsets,
        decisions.legal,
        decisions.chosen_index,
        decisions.target,
        actor_mask,
        tokens,
        actions,
        chosen,
        target,
        actor,
        count,
        step,
        lr_out,
        base_lr,
        min_lr,
        warmup_steps,
        decay_steps,
        indices.stride(0),
        token_elems,
        ACTION_WIDTH,
        action_elems,
        triton.next_power_of_2(token_elems),
        triton.next_power_of_2(action_elems),
        min(1024, triton.next_power_of_2(rows)),
        num_warps=4,
    )
    return tokens, actions, chosen, target, actor, count
