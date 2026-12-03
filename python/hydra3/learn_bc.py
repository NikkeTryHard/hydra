"""Masked behaviour cloning with terminal-placement value warm start.

Supports both in-memory ``.pt`` Hydra3 decision corpora (``update_bc``) and
multi-core deduplicated MJAI streaming directly into double-buffered pinned RAM
and fixed-address CUDA-graphed GPU super-batches (``train_bc_stream``).
"""

from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import torch
import torch.nn.functional as F

from . import _arena
from .bc_kernels import gather_bc_batch
from .cache import bc_manifest_cache_dir
from .checkpoint import save_checkpoint
from .learn_batch import (
    GRAD_CLIP_NORM,
    DecisionTensors,
    MetricValue,
    assert_finite_parameters,
    finite_metrics,
    flatten_games,
    minibatch_order,
    pad_candidates,
    pad_candidates_fixed,
    score_policy,
    step_optimizer,
)
from .learn_ppo import (
    _bucket_width,
    _enable_inductor_triton_gemm_templates,
    _is_fused_cuda_optimizer,
)
from .learn_schema import GameRecord
from .model import Policy
from .model_schema import ACTION_WIDTH, TOKEN_COUNT, TOKEN_WIDTH
from .runtime import derive_seed

BC_VALUE_COEF = 0.5
MINIBATCH_STREAM = "bc/minibatch"
DEFAULT_CHUNK_DECISIONS = 262_144
DEFAULT_ACTIONS_PER_DECISION = 12
ESTIMATED_DECISIONS_PER_GAME = 655
# Limit CUDA graph variants to one compact shape and the existing dense shape.
# A chunk exceeding this capacity uses the dense encoder; never truncate live rows.
_COMPACT_READOUT = 16
_MJAI_EXTENSIONS = (".mjai.json.zst", ".mjai.json.gz", ".mjai.json", ".jsonl")


@dataclass(slots=True)
class _BcGraph:
    """Captured full-step CUDA graph (gather + compiled fwd/bwd + clip + fused AdamW)."""

    graph: torch.cuda.CUDAGraph
    rows_index: torch.Tensor


@dataclass(slots=True)
class _HostChunkSlot:
    """Pinned host staging tensors for zero-copy Rust MjaiStream writes."""

    tokens: torch.Tensor
    actions: torch.Tensor
    offsets: torch.Tensor
    legal: torch.Tensor
    chosen_index: torch.Tensor
    targets: torch.Tensor
    forced: torch.Tensor
    byte_views: tuple[memoryview, ...]


@dataclass(slots=True)
class _GpuChunkSlot:
    """Fixed-address device super-batch buffers bound directly by captured CUDA graphs."""

    decisions: DecisionTensors
    forced_u8: torch.Tensor
    actor_mask: torch.Tensor


def _byte_view(tensor: torch.Tensor) -> memoryview:
    return memoryview(tensor.view(torch.uint8).numpy())


def _allocate_host_slot(
    chunk_decisions: int, max_action_rows: int, *, pin_memory: bool
) -> _HostChunkSlot:
    tokens = torch.empty(
        (chunk_decisions, TOKEN_COUNT, TOKEN_WIDTH), dtype=torch.bfloat16, pin_memory=pin_memory
    )
    actions = torch.empty((max_action_rows, ACTION_WIDTH), dtype=torch.int32, pin_memory=pin_memory)
    offsets = torch.empty((chunk_decisions,), dtype=torch.int64, pin_memory=pin_memory)
    legal = torch.empty((chunk_decisions,), dtype=torch.int64, pin_memory=pin_memory)
    chosen_index = torch.empty((chunk_decisions,), dtype=torch.int64, pin_memory=pin_memory)
    targets = torch.empty((chunk_decisions,), dtype=torch.float32, pin_memory=pin_memory)
    forced = torch.empty((chunk_decisions,), dtype=torch.uint8, pin_memory=pin_memory)
    views = (
        _byte_view(tokens),
        _byte_view(actions),
        _byte_view(offsets),
        _byte_view(legal),
        _byte_view(chosen_index),
        _byte_view(targets),
        _byte_view(forced),
    )
    return _HostChunkSlot(
        tokens=tokens,
        actions=actions,
        offsets=offsets,
        legal=legal,
        chosen_index=chosen_index,
        targets=targets,
        forced=forced,
        byte_views=views,
    )


def _allocate_gpu_slot(
    chunk_decisions: int, max_action_rows: int, device: torch.device
) -> _GpuChunkSlot:
    tokens = torch.empty(
        (chunk_decisions, TOKEN_COUNT, TOKEN_WIDTH), dtype=torch.bfloat16, device=device
    )
    actions = torch.empty((max_action_rows, ACTION_WIDTH), dtype=torch.int32, device=device)
    offsets = torch.empty((chunk_decisions,), dtype=torch.int64, device=device)
    legal = torch.empty((chunk_decisions,), dtype=torch.int64, device=device)
    chosen_index = torch.empty((chunk_decisions,), dtype=torch.int64, device=device)
    targets = torch.empty((chunk_decisions,), dtype=torch.float32, device=device)
    forced = torch.empty((chunk_decisions,), dtype=torch.bool, device=device)
    forced_u8 = torch.empty((chunk_decisions,), dtype=torch.uint8, device=device)
    seats = torch.empty((0,), dtype=torch.int64, device=device)
    actor_mask = torch.empty((chunk_decisions,), dtype=torch.bool, device=device)
    return _GpuChunkSlot(
        decisions=DecisionTensors(
            tokens=tokens,
            actions=actions,
            offsets=offsets,
            legal=legal,
            chosen_index=chosen_index,
            target=targets,
            forced=forced,
            seats=seats,
        ),
        forced_u8=forced_u8,
        actor_mask=actor_mask,
    )


def _copy_host_to_gpu_async(
    host: _HostChunkSlot, gpu: _GpuChunkSlot, n_dec: int, n_act: int
) -> None:
    dec = gpu.decisions
    dec.tokens[:n_dec].copy_(host.tokens[:n_dec], non_blocking=True)
    dec.actions[:n_act].copy_(host.actions[:n_act], non_blocking=True)
    dec.offsets[:n_dec].copy_(host.offsets[:n_dec], non_blocking=True)
    dec.legal[:n_dec].copy_(host.legal[:n_dec], non_blocking=True)
    dec.chosen_index[:n_dec].copy_(host.chosen_index[:n_dec], non_blocking=True)
    dec.target[:n_dec].copy_(host.targets[:n_dec], non_blocking=True)
    gpu.forced_u8[:n_dec].copy_(host.forced[:n_dec], non_blocking=True)
    torch.ne(gpu.forced_u8[:n_dec], 0, out=dec.forced[:n_dec])
    torch.eq(gpu.forced_u8[:n_dec], 0, out=gpu.actor_mask[:n_dec])


def _scheduled_lr(
    step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def _bc_objective(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    chosen: torch.Tensor,
    target: torch.Tensor,
    actor: torch.Tensor,
    rows: torch.Tensor | int | None,
    readout_capacity: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, value, _ = score_policy(model, tokens, actions, readout_capacity=readout_capacity)
    cross_entropy = F.cross_entropy(logits, chosen, reduction="none")
    policy_sum = (cross_entropy * actor).sum()
    per_value = 0.5 * ((value - target) ** 2)
    loss = BC_VALUE_COEF * per_value.mean()
    if isinstance(rows, torch.Tensor):
        safe_rows = rows.clamp_min(1)
        loss = torch.where(rows > 0, policy_sum / safe_rows, logits.new_zeros(())) + loss
    elif rows is not None and rows > 0:
        loss = policy_sum / rows + loss
    correct = ((logits.argmax(dim=1) == chosen) & actor).sum()
    return loss, policy_sum.detach(), per_value.detach().sum(), correct


@cache
def _compiled_bc_objective(*, autotune: bool = False):
    if autotune:
        _enable_inductor_triton_gemm_templates()
        return torch.compile(
            _bc_objective,
            fullgraph=True,
            dynamic=False,
            options={
                "triton.cudagraphs": False,
                "max_autotune": True,
                "epilogue_fusion": True,
                "autotune_cudagraph_benchmarking": True,
            },
        )
    return torch.compile(
        _bc_objective, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )


def _bind_graph_lr(optimizer: torch.optim.Optimizer, lr_tensor: torch.Tensor) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr_tensor


def _restore_scalar_lr(optimizer: torch.optim.Optimizer, lr_value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr_value)


def is_mjai_source(source: Path) -> bool:
    """Return True when ``source`` names an MJAI directory, manifest, or MJAI log file."""
    path = Path(source)
    if path.is_dir():
        return True
    name = path.name.lower()
    if name.endswith(".pt"):
        return False
    return name.endswith((".tsv", ".manifest", *_MJAI_EXTENSIONS))


def _default_manifest_path(root: Path, seed: int, val_games: int) -> Path | None:
    cache_dir = bc_manifest_cache_dir()
    if cache_dir is None:
        return None
    digest = hashlib.sha256(f"{root.resolve()}|{seed}|{val_games}".encode()).hexdigest()[:16]
    return cache_dir / f"mjai-{digest}.tsv"


def _corpus_fingerprint(train_paths: list[str], val_paths: list[str]) -> str:
    head = (
        f"{len(train_paths)}|{train_paths[0] if train_paths else ''}|"
        f"{train_paths[-1] if train_paths else ''}|"
        f"{len(val_paths)}|{val_paths[0] if val_paths else ''}|"
        f"{val_paths[-1] if val_paths else ''}"
    )
    return hashlib.sha256(head.encode()).hexdigest()[:16]


def resolve_mjai_corpus(
    source: Path, *, seed: int, val_games: int, manifest: Path | None = None
) -> tuple[list[str], list[str], dict[str, int]]:
    """Index (or reload and losslessly resplit) a deduplicated, shuffled MJAI corpus."""
    path = Path(source)
    if path.is_dir():
        mpath = manifest if manifest is not None else _default_manifest_path(path, seed, val_games)
        train_paths, val_paths, total_files, skipped_non_mjai, dupes_dropped = (
            _arena.index_mjai_corpus(
                str(path),
                seed,
                val_games,
                str(mpath) if mpath is not None else None,
            )
        )
        return (
            train_paths,
            val_paths,
            {
                "total_files": total_files,
                "skipped_non_mjai": skipped_non_mjai,
                "dupes_dropped": dupes_dropped,
                "unique_games": len(train_paths) + len(val_paths),
                "train_games": len(train_paths),
                "val_games": len(val_paths),
            },
        )
    if path.is_file() and path.name.lower().endswith((".tsv", ".manifest")):
        train_paths, val_paths, total_files, skipped_non_mjai, dupes_dropped = (
            _arena.index_mjai_corpus(str(path.parent), seed, val_games, str(path))
        )
        return (
            train_paths,
            val_paths,
            {
                "total_files": total_files,
                "skipped_non_mjai": skipped_non_mjai,
                "dupes_dropped": dupes_dropped,
                "unique_games": len(train_paths) + len(val_paths),
                "train_games": len(train_paths),
                "val_games": len(val_paths),
            },
        )
    if path.is_file():
        return (
            [str(path)],
            [],
            {
                "total_files": 1,
                "skipped_non_mjai": 0,
                "dupes_dropped": 0,
                "unique_games": 1,
                "train_games": 1,
                "val_games": 0,
            },
        )
    raise FileNotFoundError(f"MJAI source not found: {path}")


def update_bc(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    games: Iterable[GameRecord],
    *,
    device: torch.device,
    epochs: int,
    minibatch: int,
    seed: int,
    telemetry: dict[str, int] | None = None,
    compile_learner: bool = False,
) -> dict[str, MetricValue]:
    """Imitate legal labelled actions from an in-memory corpus; forced rows only train value."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if type(minibatch) is not int or minibatch < 1:
        raise ValueError("minibatch must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if compile_learner and device.type != "cuda":
        raise ValueError("compiled BC requires CUDA")

    ordered = tuple(games)
    decisions = flatten_games(ordered)
    count = decisions.tokens.shape[0]
    actor_mask = ~decisions.forced
    trainable = int(actor_mask.sum())
    if trainable == 0:
        raise ValueError("behaviour cloning requires at least one non-forced decision")

    generator = torch.Generator().manual_seed(derive_seed(seed, MINIBATCH_STREAM, 0))
    policy_sum = torch.zeros((), device=device)
    value_sum = torch.zeros((), device=device)
    correct_hits = torch.zeros((), device=device, dtype=torch.int64)
    nonfinite_grad = torch.zeros((), device=device, dtype=torch.bool)
    policy_rows = 0
    value_rows = 0
    updates = 0

    on_cuda = device.type == "cuda"
    if on_cuda:
        decisions = DecisionTensors(
            tokens=decisions.tokens.to(device=device, dtype=torch.bfloat16),
            actions=decisions.actions.to(device=device),
            offsets=decisions.offsets.to(device=device),
            legal=decisions.legal.to(device=device),
            chosen_index=decisions.chosen_index.to(device=device),
            target=decisions.target.to(device=device),
            forced=decisions.forced.to(device=device),
            seats=decisions.seats.to(device=device),
        )
        actor_mask = ~decisions.forced

    use_graphs = on_cuda and compile_learner and _is_fused_cuda_optimizer(optimizer)
    warmed_widths: set[int] = set()
    captured_graphs: dict[int, _BcGraph] = {}
    compute_stream = torch.cuda.Stream(device=device) if on_cuda else None
    graph_pool = torch.cuda.graph_pool_handle() if use_graphs else None
    autotune_learner = compile_learner and on_cuda and minibatch >= 256
    compiled_obj = _compiled_bc_objective(autotune=autotune_learner) if compile_learner else None
    compute_ns = 0

    def _run_compiled_step(
        rows_index: torch.Tensor, widest: int, *, zero_grad_to_none: bool
    ) -> None:
        tokens = decisions.tokens.index_select(0, rows_index)
        actions = pad_candidates_fixed(decisions, rows_index, widest)
        chosen = decisions.chosen_index.index_select(0, rows_index)
        target = decisions.target.index_select(0, rows_index)
        actor = actor_mask.index_select(0, rows_index)
        optimizer.zero_grad(set_to_none=zero_grad_to_none)
        assert compiled_obj is not None
        loss, policy, value_loss, correct = compiled_obj(
            model, tokens, actions, chosen, target, actor, actor.sum()
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        nonfinite_grad.bitwise_or_(~torch.isfinite(norm))
        optimizer.step()
        policy_sum.add_(policy)
        value_sum.add_(value_loss)
        correct_hits.add_(correct)

    for _ in range(epochs):
        if on_cuda:
            assert compute_stream is not None
            current = torch.cuda.current_stream(device)
            compute_stream.wait_stream(current)
            with torch.cuda.stream(compute_stream):
                order_gpu = torch.randperm(count, generator=generator).to(device)
                num_full = count // minibatch
                full_max_k: list[int] = []
                full_rows: list[int] = []
                if num_full > 0:
                    full_idx = order_gpu[: num_full * minibatch].view(num_full, minibatch)
                    flat_idx = full_idx.reshape(-1)
                    full_max_k = (
                        decisions.legal.index_select(0, flat_idx)
                        .view(num_full, minibatch)
                        .max(dim=1)
                        .values.cpu()
                        .tolist()
                    )
                    full_rows = (
                        actor_mask.index_select(0, flat_idx)
                        .view(num_full, minibatch)
                        .sum(dim=1)
                        .cpu()
                        .tolist()
                    )
                else:
                    full_idx = order_gpu[:0].view(0, minibatch)

                for batch_i in range(num_full):
                    rows_index = full_idx[batch_i]
                    rows = int(full_rows[batch_i])
                    start = perf_counter_ns() if telemetry is not None else 0
                    if compile_learner and rows > 0:
                        widest = _bucket_width(int(full_max_k[batch_i]))
                        if use_graphs:
                            entry = captured_graphs.get(widest)
                            if entry is None and widest in warmed_widths:
                                static_index = rows_index.clone()
                                graph = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(
                                    graph,
                                    pool=graph_pool,
                                    stream=compute_stream,
                                    capture_error_mode="thread_local",
                                ):
                                    _run_compiled_step(
                                        static_index, widest, zero_grad_to_none=False
                                    )
                                entry = _BcGraph(graph=graph, rows_index=static_index)
                                captured_graphs[widest] = entry
                            if entry is not None:
                                entry.rows_index.copy_(rows_index)
                                entry.graph.replay()
                            else:
                                _run_compiled_step(rows_index, widest, zero_grad_to_none=False)
                                warmed_widths.add(widest)
                        else:
                            _run_compiled_step(rows_index, widest, zero_grad_to_none=True)
                    else:
                        widest = int(full_max_k[batch_i])
                        tokens = decisions.tokens.index_select(0, rows_index)
                        actions = pad_candidates_fixed(decisions, rows_index, widest)
                        chosen = decisions.chosen_index.index_select(0, rows_index)
                        target = decisions.target.index_select(0, rows_index)
                        actor = actor_mask.index_select(0, rows_index)
                        optimizer.zero_grad(set_to_none=not use_graphs)
                        loss, policy, value_loss, correct = _bc_objective(
                            model, tokens, actions, chosen, target, actor, rows or None
                        )
                        loss.backward()
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                        nonfinite_grad.bitwise_or_(~torch.isfinite(norm))
                        optimizer.step()
                        policy_sum.add_(policy)
                        value_sum.add_(value_loss)
                        correct_hits.add_(correct)
                    if telemetry is not None:
                        compute_ns += perf_counter_ns() - start
                    policy_rows += rows
                    value_rows += minibatch
                    updates += 1

                tail_start = num_full * minibatch
                if tail_start < count:
                    rows_index = order_gpu[tail_start:]
                    actor = actor_mask.index_select(0, rows_index)
                    rows = int(actor.sum())
                    tokens = decisions.tokens.index_select(0, rows_index)
                    actions = pad_candidates(decisions, rows_index, bucket=False)
                    chosen = decisions.chosen_index.index_select(0, rows_index)
                    target = decisions.target.index_select(0, rows_index)
                    optimizer.zero_grad(set_to_none=not use_graphs)
                    loss, policy, value_loss, correct = _bc_objective(
                        model, tokens, actions, chosen, target, actor, rows or None
                    )
                    loss.backward()
                    step_optimizer(optimizer, model)
                    policy_sum.add_(policy)
                    value_sum.add_(value_loss)
                    correct_hits.add_(correct)
                    policy_rows += rows
                    value_rows += rows_index.numel()
                    updates += 1
            current.wait_stream(compute_stream)
            continue

        for index in minibatch_order(count, minibatch, generator):
            actor_cpu = actor_mask.index_select(0, index)
            rows = int(actor_cpu.sum())
            tokens = decisions.tokens.index_select(0, index).to(device)
            actions = pad_candidates(decisions, index).to(device)
            chosen = decisions.chosen_index.index_select(0, index).to(device)
            target = decisions.target.index_select(0, index).to(device)
            actor = actor_cpu.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss, policy, value_loss, correct = _bc_objective(
                model, tokens, actions, chosen, target, actor, rows or None
            )
            loss.backward()
            step_optimizer(optimizer, model)

            policy_sum.add_(policy)
            value_sum.add_(value_loss)
            correct_hits.add_(correct)
            policy_rows += rows
            value_rows += index.numel()
            updates += 1

    if telemetry is not None:
        telemetry["bc_compute_ns"] = compute_ns
    totals = torch.stack((policy_sum, value_sum)).cpu()
    correct_count = int(correct_hits.cpu())
    if bool(nonfinite_grad.cpu()):
        raise FloatingPointError("non-finite gradient norm before optimizer step")
    assert_finite_parameters(model)
    policy_total, value_total = totals.tolist()
    metrics: dict[str, MetricValue] = {
        "games": len(ordered),
        "decisions": count,
        "trainable_decisions": trainable,
        "updates": updates,
        "policy_loss": policy_total / policy_rows if policy_rows else 0.0,
        "value_loss": value_total / value_rows,
        "accuracy": correct_count / policy_rows if policy_rows else 0.0,
    }
    return finite_metrics(metrics)


@torch.inference_mode()
def evaluate_bc_validation(
    model: torch.nn.Module,
    val_paths: list[str],
    *,
    device: torch.device,
    minibatch: int,
    chunk_decisions: int,
    workers: int,
    host_slot: _HostChunkSlot,
    gpu_slot: _GpuChunkSlot | None,
) -> dict[str, float | int]:
    """Compute held-out policy cross-entropy, top-1 accuracy, and value MSE on disjoint games."""
    if not val_paths:
        return {}
    was_training = model.training
    model.eval()
    max_action_rows = host_slot.actions.shape[0]
    policy_sum = torch.zeros((), device=device)
    value_sum = torch.zeros((), device=device)
    correct_hits = torch.zeros((), device=device, dtype=torch.int64)
    policy_rows = 0
    value_rows = 0
    games_ok = 0

    stream = _arena.MjaiStream(val_paths, chunk_decisions, max_action_rows, workers, 0, None)
    try:
        while True:
            meta = stream.next_into(*host_slot.byte_views)
            if meta is None:
                break
            n_dec, n_act, g_ok, _g_skip, _cursor, _dec_off, _readout = meta
            games_ok += g_ok
            if n_dec == 0:
                continue
            if device.type == "cuda":
                assert gpu_slot is not None
                _copy_host_to_gpu_async(host_slot, gpu_slot, n_dec, n_act)
                dec = gpu_slot.decisions
                actor_mask = gpu_slot.actor_mask
            else:
                dec = DecisionTensors(
                    tokens=host_slot.tokens[:n_dec].float(),
                    actions=host_slot.actions[:n_act],
                    offsets=host_slot.offsets[:n_dec],
                    legal=host_slot.legal[:n_dec],
                    chosen_index=host_slot.chosen_index[:n_dec],
                    target=host_slot.targets[:n_dec],
                    forced=host_slot.forced[:n_dec].to(torch.bool),
                    seats=torch.empty((0,), dtype=torch.int64),
                )
                actor_mask = ~dec.forced

            # Precompute per-batch widths and actor counts once on host (zero per-batch CUDA syncs).
            legal_cpu = host_slot.legal[:n_dec]
            forced_cpu = host_slot.forced[:n_dec]
            num_full = n_dec // minibatch
            full_widths = (
                legal_cpu[: num_full * minibatch]
                .view(num_full, minibatch)
                .max(dim=1)
                .values.tolist()
                if num_full > 0
                else []
            )
            full_actors = (
                (forced_cpu[: num_full * minibatch] == 0)
                .view(num_full, minibatch)
                .sum(dim=1)
                .tolist()
                if num_full > 0
                else []
            )
            all_indices = torch.arange(n_dec, dtype=torch.int64, device=device)

            for bi in range(num_full):
                start = bi * minibatch
                rows_index = all_indices[start : start + minibatch]
                actor = actor_mask[start : start + minibatch]
                tokens = dec.tokens[start : start + minibatch]
                actions = pad_candidates_fixed(dec, rows_index, int(full_widths[bi]))
                chosen = dec.chosen_index[start : start + minibatch]
                target = dec.target[start : start + minibatch]
                logits, value, _ = score_policy(model, tokens, actions)
                ce = F.cross_entropy(logits, chosen, reduction="none")
                policy_sum.add_((ce * actor).sum())
                value_sum.add_((0.5 * ((value - target) ** 2)).sum())
                correct_hits.add_(((logits.argmax(dim=1) == chosen) & actor).sum())
                policy_rows += int(full_actors[bi])
                value_rows += minibatch

            tail_start = num_full * minibatch
            if tail_start < n_dec:
                rows_index = all_indices[tail_start:n_dec]
                actor = actor_mask[tail_start:n_dec]
                widest = int(legal_cpu[tail_start:n_dec].max())
                tokens = dec.tokens[tail_start:n_dec]
                actions = pad_candidates_fixed(dec, rows_index, widest)
                chosen = dec.chosen_index[tail_start:n_dec]
                target = dec.target[tail_start:n_dec]
                logits, value, _ = score_policy(model, tokens, actions)
                ce = F.cross_entropy(logits, chosen, reduction="none")
                policy_sum.add_((ce * actor).sum())
                value_sum.add_((0.5 * ((value - target) ** 2)).sum())
                correct_hits.add_(((logits.argmax(dim=1) == chosen) & actor).sum())
                policy_rows += int((forced_cpu[tail_start:n_dec] == 0).sum())
                value_rows += n_dec - tail_start
    finally:
        stream.close()
        if was_training:
            model.train()

    totals = torch.stack((policy_sum, value_sum)).cpu().tolist()
    hits = int(correct_hits.cpu())
    return {
        "val_games": len(val_paths),
        "val_games_evaluated": games_ok,
        "val_decisions": value_rows,
        "val_policy_loss": totals[0] / policy_rows if policy_rows else 0.0,
        "val_value_loss": totals[1] / value_rows if value_rows else 0.0,
        "val_accuracy": hits / policy_rows if policy_rows else 0.0,
    }


def train_bc_stream(
    model: Policy,
    optimizer: torch.optim.Optimizer,
    *,
    source: Path,
    device: torch.device,
    epochs: int,
    minibatch: int,
    seed: int,
    lr: float,
    min_lr: float = 3e-5,
    warmup_steps: int = 1000,
    val_games: int = 1024,
    chunk_decisions: int = DEFAULT_CHUNK_DECISIONS,
    workers: int = 0,
    manifest: Path | None = None,
    output: Path | None = None,
    save_every: int = 0,
    eval_every: int = 0,
    max_steps: int | None = None,
    resume_state: dict[str, Any] | None = None,
    telemetry: dict[str, int] | None = None,
    compile_learner: bool = False,
) -> dict[str, MetricValue]:
    """Stream deduplicated MJAI games through double-buffered CUDA-graphed BC training."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if type(minibatch) is not int or minibatch < 1:
        raise ValueError("minibatch must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(chunk_decisions) is not int or chunk_decisions < minibatch:
        raise ValueError("chunk_decisions must be an integer >= minibatch")
    if compile_learner and device.type != "cuda":
        raise ValueError("compiled BC requires CUDA")
    if min_lr < 0 or min_lr > lr:
        raise ValueError("min_lr must satisfy 0 <= min_lr <= lr")

    corpus_seed = int(resume_state["corpus_seed"]) if resume_state is not None else seed
    effective_val_games = (
        int(resume_state.get("val_games", val_games)) if resume_state is not None else val_games
    )
    t_index = perf_counter_ns()
    train_paths, val_paths, corpus_stats = resolve_mjai_corpus(
        source, seed=corpus_seed, val_games=effective_val_games, manifest=manifest
    )
    index_ns = perf_counter_ns() - t_index
    if not train_paths:
        raise ValueError(f"no trainable MJAI games found under {source}")
    corpus_fp = _corpus_fingerprint(train_paths, val_paths)

    start_epoch = 0
    start_game_cursor = 0
    start_decision_offset = 0
    global_step = 0
    if resume_state is not None:
        expected_games = int(resume_state.get("train_games", len(train_paths)))
        if expected_games != len(train_paths):
            raise ValueError(
                f"cannot resume: checkpoint expected {expected_games} train games, "
                f"corpus has {len(train_paths)}"
            )
        expected_fp = resume_state.get("corpus_fingerprint")
        if expected_fp is not None and str(expected_fp) != corpus_fp:
            raise ValueError(
                f"cannot resume: corpus split fingerprint mismatch "
                f"(checkpoint {expected_fp}, corpus {corpus_fp})"
            )
        start_epoch = int(resume_state.get("epoch", 0))
        start_game_cursor = int(resume_state.get("game_cursor", 0))
        start_decision_offset = int(resume_state.get("game_decision_offset", 0))
        global_step = int(resume_state.get("global_step", 0))
        total_steps = int(resume_state.get("total_steps", 0))
    else:
        total_steps = 0

    if total_steps <= 0:
        if max_steps is not None:
            total_steps = max_steps
        else:
            est_dec = len(train_paths) * ESTIMATED_DECISIONS_PER_GAME * epochs
            total_steps = max(1, est_dec // minibatch)

    on_cuda = device.type == "cuda"
    max_action_rows = chunk_decisions * DEFAULT_ACTIONS_PER_DECISION
    host_slots = (
        _allocate_host_slot(chunk_decisions, max_action_rows, pin_memory=on_cuda),
        _allocate_host_slot(chunk_decisions, max_action_rows, pin_memory=on_cuda),
    )
    gpu_slots = (
        (
            _allocate_gpu_slot(chunk_decisions, max_action_rows, device),
            _allocate_gpu_slot(chunk_decisions, max_action_rows, device),
        )
        if on_cuda
        else None
    )

    use_graphs = on_cuda and compile_learner and _is_fused_cuda_optimizer(optimizer)
    autotune_learner = compile_learner and on_cuda and minibatch >= 256
    compiled_obj = _compiled_bc_objective(autotune=autotune_learner) if compile_learner else None
    # Capture, warmup and eager tails use one stream. Each capture records backward and
    # AdamW together: gradients are overwritten inside that graph and do not need a
    # shared .grad buffer or an explicit zero-and-accumulate pass on replay.
    compute_stream = torch.cuda.Stream(device=device) if on_cuda else None
    copy_stream = torch.cuda.Stream(device=device) if on_cuda else None
    graph_pool = torch.cuda.graph_pool_handle() if use_graphs else None
    h2d_events = (torch.cuda.Event(), torch.cuda.Event()) if on_cuda else None
    compute_events = (torch.cuda.Event(), torch.cuda.Event()) if on_cuda else None
    warmed_keys: set[tuple[int, int, int]] = set()
    captured_graphs: dict[tuple[int, int, int], _BcGraph] = {}

    policy_sum = torch.zeros((), device=device)
    value_sum = torch.zeros((), device=device)
    correct_hits = torch.zeros((), device=device, dtype=torch.int64)
    policy_rows_gpu = torch.zeros((), device=device, dtype=torch.int64)
    nonfinite_grad = torch.zeros((), device=device, dtype=torch.bool)
    lr_gpu = torch.tensor(lr, device=device, dtype=torch.float32) if use_graphs else None
    step_gpu = (
        torch.tensor(global_step, device=device, dtype=torch.int64) if use_graphs else None
    )
    decay_steps = max(1, total_steps - warmup_steps)
    if lr_gpu is not None:
        _bind_graph_lr(optimizer, lr_gpu)

    def _run_compiled_slot(
        slot_id: int, rows_index: torch.Tensor, widest: int, readout_capacity: int
    ) -> None:
        assert gpu_slots is not None and compiled_obj is not None
        gslot = gpu_slots[slot_id]
        tokens, actions, chosen, target, actor, actor_sum = gather_bc_batch(
            gslot.decisions,
            gslot.actor_mask,
            rows_index,
            widest,
            step=step_gpu,
            lr_out=lr_gpu,
            base_lr=lr,
            min_lr=min_lr,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
        )
        optimizer.zero_grad(set_to_none=True)
        loss, policy, value_loss, correct = compiled_obj(
            model, tokens, actions, chosen, target, actor, actor_sum, readout_capacity
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        nonfinite_grad.bitwise_or_(~torch.isfinite(norm))
        optimizer.step()
        policy_sum.add_(policy)
        value_sum.add_(value_loss)
        correct_hits.add_(correct)
        policy_rows_gpu.add_(actor_sum)

    policy_rows: int = 0
    value_rows: int = 0
    games_trained: int = 0
    games_skipped: int = 0
    steps_this_run: int = 0
    wait_chunk_ns = 0
    h2d_not_ready_chunks = 0
    compute_ns = 0
    eval_ns = 0
    checkpoint_ns = 0
    last_eval: dict[str, float | int] = {}
    last_eval_step = -1
    eval_host_cache: _HostChunkSlot | None = None
    eval_gpu_cache: _GpuChunkSlot | None = None
    last_epoch = start_epoch
    last_cursor = start_game_cursor
    last_decision_offset = start_decision_offset
    last_lr = _scheduled_lr(global_step, total_steps, lr, min_lr, warmup_steps)
    next_save_step = global_step + save_every if save_every > 0 else 0
    next_eval_step = global_step + eval_every if eval_every > 0 else 0
    t_train_start = perf_counter_ns()

    def _build_bc_state(
        epoch_idx: int, cursor_pos: int, decision_offset: int
    ) -> dict[str, int | float | str]:
        return {
            "epoch": epoch_idx,
            "game_cursor": cursor_pos,
            "game_decision_offset": decision_offset,
            "global_step": global_step,
            "total_steps": total_steps,
            "corpus_seed": corpus_seed,
            "corpus_fingerprint": corpus_fp,
            "train_games": len(train_paths),
            "val_games": len(val_paths),
        }

    def _save_progress(epoch_idx: int, cursor_pos: int, decision_offset: int) -> None:
        nonlocal checkpoint_ns
        if output is None:
            return
        t0 = perf_counter_ns()
        if on_cuda:
            torch.cuda.synchronize(device)
        save_checkpoint(
            output,
            model,
            optimizer,
            updates=global_step,
            bc_state=_build_bc_state(epoch_idx, cursor_pos, decision_offset),
        )
        checkpoint_ns += perf_counter_ns() - t0

    stop_early = False
    model.train()
    try:
        for epoch_idx in range(start_epoch, epochs):
            if stop_early:
                break
            epoch_cursor = start_game_cursor if epoch_idx == start_epoch else 0
            epoch_decision_offset = start_decision_offset if epoch_idx == start_epoch else 0
            epoch_seed = derive_seed(corpus_seed, "bc/epoch", epoch_idx)
            stream = _arena.MjaiStream(
                train_paths,
                chunk_decisions,
                max_action_rows,
                workers,
                epoch_cursor,
                epoch_seed,
                epoch_decision_offset,
            )
            ready_q: queue.Queue[
                tuple[int, int, int, int, int, int, int, int, int, list[int] | None] | None
            ] = queue.Queue(maxsize=1)
            slot_free = (threading.Event(), threading.Event())
            slot_free[0].set()
            slot_free[1].set()
            stop_prefetch = threading.Event()
            prefetch_errors: list[BaseException] = []
            # Pinned host/GPU order slots used only on rare wide chunks (>16 legal moves)
            # to compute per-batch widths on CPU without any D2H CUDA sync.
            host_order_slots = (
                (
                    torch.empty((chunk_decisions,), dtype=torch.int64, pin_memory=True),
                    torch.empty((chunk_decisions,), dtype=torch.int64, pin_memory=True),
                )
                if on_cuda
                else None
            )
            gpu_order_slots = (
                (
                    torch.empty((chunk_decisions,), dtype=torch.int64, device=device),
                    torch.empty((chunk_decisions,), dtype=torch.int64, device=device),
                )
                if on_cuda
                else None
            )

            def _prefetch_worker(
                mjai_stream: _arena.MjaiStream,
                out_q: queue.Queue[
                    tuple[int, int, int, int, int, int, int, int, int, list[int] | None] | None
                ],
                free_events: tuple[threading.Event, threading.Event],
                stop_ev: threading.Event,
                err_box: list[BaseException],
                ep_seed: int,
            ) -> None:
                slot = 0
                slot_used = [False, False]
                pf_chunk_idx = 0
                try:
                    while not stop_ev.is_set():
                        while not free_events[slot].wait(timeout=0.05):
                            if stop_ev.is_set():
                                return
                        if stop_ev.is_set():
                            return
                        free_events[slot].clear()
                        if on_cuda and slot_used[slot]:
                            assert h2d_events is not None
                            # Ensure the prior H2D copy finished reading this pinned host slot
                            # before Rust overwrites it (typically already done >1s earlier).
                            h2d_events[slot].synchronize()
                        meta = mjai_stream.next_into(*host_slots[slot].byte_views)
                        if meta is None:
                            free_events[slot].set()
                            out_q.put(None)
                            return
                        n_dec, n_act, g_ok, g_skip, next_cur, next_dec_off, max_readout = meta
                        legal_cpu = host_slots[slot].legal[:n_dec]
                        chunk_max_k = int(legal_cpu.max()) if n_dec > 0 else 1
                        precomp_widths: list[int] | None = None
                        if on_cuda:
                            assert (
                                copy_stream is not None
                                and gpu_slots is not None
                                and h2d_events is not None
                                and compute_events is not None
                                and host_order_slots is not None
                                and gpu_order_slots is not None
                            )
                            if _bucket_width(chunk_max_k) > 16 and n_dec >= minibatch:
                                cpu_gen = torch.Generator().manual_seed(
                                    derive_seed(ep_seed, "bc/chunk", pf_chunk_idx)
                                )
                                torch.randperm(
                                    n_dec, generator=cpu_gen, out=host_order_slots[slot][:n_dec]
                                )
                                n_full = n_dec // minibatch
                                precomp_widths = (
                                    legal_cpu.index_select(
                                        0, host_order_slots[slot][: n_full * minibatch]
                                    )
                                    .view(n_full, minibatch)
                                    .max(dim=1)
                                    .values.tolist()
                                )
                            with torch.cuda.stream(copy_stream):
                                copy_stream.wait_event(compute_events[slot])
                                _copy_host_to_gpu_async(
                                    host_slots[slot], gpu_slots[slot], n_dec, n_act
                                )
                                if precomp_widths is not None:
                                    gpu_order_slots[slot][:n_dec].copy_(
                                        host_order_slots[slot][:n_dec], non_blocking=True
                                    )
                                h2d_events[slot].record(copy_stream)
                            slot_used[slot] = True
                        out_q.put(
                            (
                                slot,
                                n_dec,
                                n_act,
                                g_ok,
                                g_skip,
                                next_cur,
                                next_dec_off,
                                chunk_max_k,
                                max_readout,
                                precomp_widths,
                            )
                        )
                        pf_chunk_idx += 1
                        slot = 1 - slot
                except BaseException as exc:  # noqa: BLE001
                    err_box.append(exc)
                    out_q.put(None)

            prefetch_thread = threading.Thread(
                target=_prefetch_worker,
                args=(stream, ready_q, slot_free, stop_prefetch, prefetch_errors, epoch_seed),
                name="hydra3-bc-prefetch",
                daemon=True,
            )
            prefetch_thread.start()
            chunk_idx = 0
            try:
                while True:
                    t_wait = perf_counter_ns()
                    item = ready_q.get()
                    wait_chunk_ns += perf_counter_ns() - t_wait
                    if prefetch_errors:
                        raise prefetch_errors[0]
                    if item is None:
                        break
                    (
                        slot,
                        n_dec,
                        n_act,
                        g_ok,
                        g_skip,
                        next_cur,
                        next_dec_off,
                        chunk_max_k,
                        max_readout,
                        precomp_widths,
                    ) = item
                    last_epoch = epoch_idx
                    last_cursor = next_cur
                    last_decision_offset = next_dec_off
                    games_trained += g_ok
                    games_skipped += g_skip

                    t_comp = perf_counter_ns()
                    if on_cuda:
                        assert (
                            gpu_slots is not None
                            and gpu_order_slots is not None
                            and compute_stream is not None
                            and h2d_events is not None
                            and compute_events is not None
                        )
                        if chunk_idx > 0 and not h2d_events[slot].query():
                            h2d_not_ready_chunks += 1
                        compute_stream.wait_event(h2d_events[slot])
                        gslot = gpu_slots[slot]
                        dec = gslot.decisions
                        actor_mask = gslot.actor_mask

                        with torch.cuda.stream(compute_stream):
                            if precomp_widths is not None:
                                order_gpu = gpu_order_slots[slot][:n_dec]
                            else:
                                gpu_gen = torch.Generator(device=device).manual_seed(
                                    derive_seed(epoch_seed, "bc/chunk", chunk_idx)
                                )
                                order_gpu = torch.randperm(n_dec, generator=gpu_gen, device=device)
                            num_full = n_dec // minibatch
                            if max_steps is not None:
                                remaining = max(0, max_steps - steps_this_run)
                                num_full = min(num_full, remaining)

                            chunk_bucket = _bucket_width(chunk_max_k)
                            readout_capacity = (
                                _COMPACT_READOUT if max_readout <= _COMPACT_READOUT else 0
                            )
                            full_max_k: list[int] | None = precomp_widths
                            if num_full > 0:
                                full_idx = order_gpu[: num_full * minibatch].view(
                                    num_full, minibatch
                                )
                            else:
                                full_idx = order_gpu[:0].view(0, minibatch)

                            for batch_i in range(num_full):
                                rows_index = full_idx[batch_i]
                                last_lr = _scheduled_lr(
                                    global_step, total_steps, lr, min_lr, warmup_steps
                                )
                                if not use_graphs:
                                    _restore_scalar_lr(optimizer, last_lr)

                                if compile_learner:
                                    widest = (
                                        chunk_bucket
                                        if full_max_k is None
                                        else _bucket_width(int(full_max_k[batch_i]))
                                    )
                                    if use_graphs:
                                        gkey = (slot, widest, readout_capacity)
                                        entry = captured_graphs.get(gkey)
                                        if entry is None and gkey in warmed_keys:
                                            static_index = rows_index.clone()
                                            graph = torch.cuda.CUDAGraph()
                                            with torch.cuda.graph(
                                                graph,
                                                pool=graph_pool,
                                                stream=compute_stream,
                                                capture_error_mode="thread_local",
                                            ):
                                                _run_compiled_slot(
                                                    slot, static_index, widest, readout_capacity
                                                )
                                            entry = _BcGraph(graph=graph, rows_index=static_index)
                                            captured_graphs[gkey] = entry
                                        if entry is not None:
                                            entry.rows_index.copy_(rows_index)
                                            entry.graph.replay()
                                        else:
                                            _run_compiled_slot(
                                                slot, rows_index, widest, readout_capacity
                                            )
                                            warmed_keys.add(gkey)
                                    else:
                                        _run_compiled_slot(
                                            slot, rows_index, widest, readout_capacity
                                        )
                                else:
                                    widest = (
                                        chunk_bucket
                                        if full_max_k is None
                                        else int(full_max_k[batch_i])
                                    )
                                    tokens = dec.tokens.index_select(0, rows_index)
                                    actions = pad_candidates_fixed(dec, rows_index, widest)
                                    chosen = dec.chosen_index.index_select(0, rows_index)
                                    target = dec.target.index_select(0, rows_index)
                                    actor = actor_mask.index_select(0, rows_index)
                                    actor_sum = actor.sum()
                                    optimizer.zero_grad(set_to_none=not use_graphs)
                                    loss, policy, value_loss, correct = _bc_objective(
                                        model,
                                        tokens,
                                        actions,
                                        chosen,
                                        target,
                                        actor,
                                        actor_sum,
                                    )
                                    loss.backward()
                                    norm = torch.nn.utils.clip_grad_norm_(
                                        model.parameters(), GRAD_CLIP_NORM
                                    )
                                    nonfinite_grad.bitwise_or_(~torch.isfinite(norm))
                                    optimizer.step()
                                    policy_sum.add_(policy)
                                    value_sum.add_(value_loss)
                                    correct_hits.add_(correct)
                                    policy_rows_gpu.add_(actor_sum)

                                value_rows += minibatch
                                global_step += 1
                                steps_this_run += 1

                            # Optional tail minibatch (zero host sync on CUDA)
                            tail_start = (n_dec // minibatch) * minibatch
                            if tail_start < n_dec and (
                                max_steps is None or steps_this_run < max_steps
                            ):
                                rows_index = order_gpu[tail_start:]
                                last_lr = _scheduled_lr(
                                    global_step, total_steps, lr, min_lr, warmup_steps
                                )
                                if lr_gpu is not None and step_gpu is not None:
                                    lr_gpu.fill_(last_lr)
                                    step_gpu.add_(1)
                                else:
                                    _restore_scalar_lr(optimizer, last_lr)
                                actor = actor_mask.index_select(0, rows_index)
                                actor_sum = actor.sum()
                                tokens = dec.tokens.index_select(0, rows_index)
                                actions = pad_candidates_fixed(dec, rows_index, chunk_bucket)
                                chosen = dec.chosen_index.index_select(0, rows_index)
                                target = dec.target.index_select(0, rows_index)
                                optimizer.zero_grad(set_to_none=True)
                                loss, policy, value_loss, correct = _bc_objective(
                                    model, tokens, actions, chosen, target, actor, actor_sum
                                )
                                loss.backward()
                                norm = torch.nn.utils.clip_grad_norm_(
                                    model.parameters(), GRAD_CLIP_NORM
                                )
                                nonfinite_grad.bitwise_or_(~torch.isfinite(norm))
                                optimizer.step()
                                policy_sum.add_(policy)
                                value_sum.add_(value_loss)
                                correct_hits.add_(correct)
                                policy_rows_gpu.add_(actor_sum)
                                value_rows += rows_index.numel()
                                global_step += 1
                                steps_this_run += 1

                            compute_events[slot].record(compute_stream)
                    else:
                        hslot = host_slots[slot]
                        dec = DecisionTensors(
                            tokens=hslot.tokens[:n_dec].float(),
                            actions=hslot.actions[:n_act],
                            offsets=hslot.offsets[:n_dec],
                            legal=hslot.legal[:n_dec],
                            chosen_index=hslot.chosen_index[:n_dec],
                            target=hslot.targets[:n_dec],
                            forced=hslot.forced[:n_dec].to(torch.bool),
                            seats=torch.empty((0,), dtype=torch.int64),
                        )
                        actor_mask = ~dec.forced
                        cpu_gen = torch.Generator().manual_seed(
                            derive_seed(epoch_seed, "bc/chunk", chunk_idx)
                        )
                        for index in minibatch_order(n_dec, minibatch, cpu_gen):
                            if max_steps is not None and steps_this_run >= max_steps:
                                break
                            last_lr = _scheduled_lr(
                                global_step, total_steps, lr, min_lr, warmup_steps
                            )
                            _restore_scalar_lr(optimizer, last_lr)
                            actor = actor_mask.index_select(0, index)
                            rows = int(actor.sum())
                            tokens = dec.tokens.index_select(0, index)
                            actions = pad_candidates(dec, index)
                            chosen = dec.chosen_index.index_select(0, index)
                            target = dec.target.index_select(0, index)
                            optimizer.zero_grad(set_to_none=True)
                            loss, policy, value_loss, correct = _bc_objective(
                                model, tokens, actions, chosen, target, actor, rows or None
                            )
                            loss.backward()
                            step_optimizer(optimizer, model)
                            policy_sum.add_(policy)
                            value_sum.add_(value_loss)
                            correct_hits.add_(correct)
                            policy_rows += rows
                            value_rows += index.numel()
                            global_step += 1
                            steps_this_run += 1

                    slot_free[slot].set()
                    compute_ns += perf_counter_ns() - t_comp
                    chunk_idx += 1

                    if eval_every > 0 and global_step >= next_eval_step and val_paths:
                        t_ev = perf_counter_ns()
                        if on_cuda:
                            torch.cuda.synchronize(device)
                        eval_chunk = min(chunk_decisions, 65_536)
                        if eval_host_cache is None:
                            eval_host_cache = _allocate_host_slot(
                                eval_chunk,
                                eval_chunk * DEFAULT_ACTIONS_PER_DECISION,
                                pin_memory=on_cuda,
                            )
                            eval_gpu_cache = (
                                _allocate_gpu_slot(
                                    eval_chunk,
                                    eval_chunk * DEFAULT_ACTIONS_PER_DECISION,
                                    device,
                                )
                                if on_cuda
                                else None
                            )
                        last_eval = evaluate_bc_validation(
                            model,
                            val_paths,
                            device=device,
                            minibatch=minibatch,
                            chunk_decisions=eval_chunk,
                            workers=workers,
                            host_slot=eval_host_cache,
                            gpu_slot=eval_gpu_cache,
                        )
                        last_eval_step = global_step
                        eval_ns += perf_counter_ns() - t_ev
                        next_eval_step = global_step + eval_every
                        print(
                            json.dumps(
                                {
                                    "event": "bc_eval",
                                    "epoch": epoch_idx,
                                    "step": global_step,
                                    "game_cursor": next_cur,
                                    "lr": last_lr,
                                    **last_eval,
                                },
                                allow_nan=False,
                            ),
                            flush=True,
                        )

                    if save_every > 0 and global_step >= next_save_step:
                        _save_progress(epoch_idx, next_cur, next_dec_off)
                        next_save_step = global_step + save_every

                    if max_steps is not None and steps_this_run >= max_steps:
                        stop_early = True
                        break
            finally:
                stop_prefetch.set()
                slot_free[0].set()
                slot_free[1].set()
                stream.close()
                while True:
                    try:
                        ready_q.get_nowait()
                    except queue.Empty:
                        break
                prefetch_thread.join(timeout=10.0)

            if not stop_early:
                last_epoch = epoch_idx + 1
                last_cursor = 0
                last_decision_offset = 0

        if on_cuda:
            torch.cuda.synchronize(device)
        if bool(nonfinite_grad.cpu()):
            raise FloatingPointError("non-finite gradient norm before optimizer step")
        assert_finite_parameters(model)

        if val_paths and last_eval_step != global_step:
            t_ev = perf_counter_ns()
            last_eval = evaluate_bc_validation(
                model,
                val_paths,
                device=device,
                minibatch=minibatch,
                chunk_decisions=chunk_decisions,
                workers=workers,
                host_slot=host_slots[0],
                gpu_slot=gpu_slots[0] if gpu_slots is not None else None,
            )
            last_eval_step = global_step
            eval_ns += perf_counter_ns() - t_ev
    finally:
        if lr_gpu is not None:
            _restore_scalar_lr(optimizer, last_lr)
        model.eval()

    train_wall_ns = perf_counter_ns() - t_train_start
    totals = torch.stack((policy_sum, value_sum)).cpu()
    correct_count = int(correct_hits.cpu())
    if on_cuda:
        policy_rows = int(policy_rows_gpu.cpu())
    policy_total, value_total = totals.tolist()
    if telemetry is not None:
        telemetry.update(
            bc_index_ns=index_ns,
            bc_wait_chunk_ns=wait_chunk_ns,
            bc_h2d_not_ready_chunks=h2d_not_ready_chunks,
            bc_compute_ns=compute_ns,
            bc_eval_ns=eval_ns,
            bc_checkpoint_ns=checkpoint_ns,
            bc_wall_ns=train_wall_ns,
        )
        if on_cuda:
            telemetry["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)

    train_secs = max(1e-9, (train_wall_ns - eval_ns - checkpoint_ns) / 1e9)
    metrics: dict[str, MetricValue] = {
        "source_provenance": "mjai_stream",
        "corpus_files": corpus_stats["total_files"],
        "corpus_skipped_non_mjai": corpus_stats["skipped_non_mjai"],
        "corpus_dupes_dropped": corpus_stats["dupes_dropped"],
        "corpus_unique_games": corpus_stats["unique_games"],
        "corpus_train_games": corpus_stats["train_games"],
        "games": games_trained,
        "games_skipped": games_skipped,
        "decisions": value_rows,
        "trainable_decisions": policy_rows,
        "updates": steps_this_run,
        "global_step": global_step,
        "epoch": last_epoch,
        "game_cursor": last_cursor,
        "game_decision_offset": last_decision_offset,
        "lr": last_lr,
        "decisions_per_sec": value_rows / train_secs,
        "policy_loss": policy_total / policy_rows if policy_rows else 0.0,
        "value_loss": value_total / value_rows if value_rows else 0.0,
        "accuracy": correct_count / policy_rows if policy_rows else 0.0,
        **last_eval,
    }
    if output is not None:
        t0 = perf_counter_ns()
        save_checkpoint(
            output,
            model,
            optimizer,
            updates=global_step,
            bc_state=_build_bc_state(last_epoch, last_cursor, last_decision_offset),
        )
        if telemetry is not None:
            telemetry["checkpoint_ns"] = perf_counter_ns() - t0
    return finite_metrics(metrics)
