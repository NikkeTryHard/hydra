"""Clipped PPO over one generation of frozen-policy decisions."""

from dataclasses import dataclass
from functools import cache
from time import perf_counter_ns
from typing import Any, cast

import torch

from .learn_batch import (
    GRAD_CLIP_NORM,
    MetricValue,
    assert_finite_parameters,
    finite_metrics,
    gather_action_log_probs,
    masked_entropy,
    masked_log_probs,
    minibatch_order,
    pad_candidates,
    pad_candidates_fixed,
    score_policy,
    step_optimizer,
)
from .learn_collect import Rollout
from .runtime import derive_seed

PPO_CLIP = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
MAX_LOG_RATIO = 20.0
MINIBATCH_STREAM = "train/minibatch"


@dataclass(slots=True)
class _LearnerGraph:
    """Captured full-step CUDA graph (gather + compiled fwd/bwd + clip + fused AdamW)."""

    graph: torch.cuda.CUDAGraph
    rows_index: torch.Tensor


def _bucket_width(widest: int) -> int:
    return max(16, 1 << (widest - 1).bit_length())


def _is_fused_cuda_optimizer(optimizer: torch.optim.Optimizer) -> bool:
    if not optimizer.param_groups or not all(
        bool(group.get("fused", False)) for group in optimizer.param_groups
    ):
        return False
    # Fused CUDA AdamW keeps state['step'] on CUDA; mark capturable so CUDA graph capture passes.
    for group in optimizer.param_groups:
        if "capturable" in group and not group["capturable"]:
            group["capturable"] = True
    return True


def _objective(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    chosen: torch.Tensor,
    target: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    actor: torch.Tensor,
    rows: torch.Tensor | int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, value, mask = score_policy(model, tokens, actions)
    logp = gather_action_log_probs(masked_log_probs(logits), chosen)
    log_ratio = logp - old_lp
    ratio = torch.exp(torch.clamp(log_ratio, max=MAX_LOG_RATIO))
    clipped = torch.clamp(ratio, 1.0 - PPO_CLIP, 1.0 + PPO_CLIP)
    per_policy = -torch.minimum(ratio * adv, clipped * adv)
    per_entropy = masked_entropy(logits, mask)
    policy_sum = (per_policy * actor).sum()
    entropy_sum = (per_entropy * actor).sum()
    per_value = 0.5 * ((value - target) ** 2)
    loss = VALUE_COEF * per_value.mean()
    if rows is not None:
        loss = policy_sum / rows + loss - ENTROPY_COEF * (entropy_sum / rows)
    detached_ratio = ratio.detach() - 1.0
    return (
        loss,
        policy_sum.detach(),
        entropy_sum.detach(),
        per_value.detach().sum(),
        ((detached_ratio - log_ratio.detach()) * actor).sum(),
        ((detached_ratio.abs() > PPO_CLIP) & actor).sum(),
    )


def update_ppo(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    *,
    device: torch.device,
    epochs: int,
    minibatch: int,
    seed: int,
    telemetry: dict[str, int] | None = None,
    compile_learner: bool = False,
) -> dict[str, MetricValue]:
    """Update against stored behaviour probabilities and per-seat terminal credit."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if type(minibatch) is not int or minibatch < 1:
        raise ValueError("minibatch must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if compile_learner and device.type != "cuda":
        raise ValueError("compiled PPO requires CUDA")

    start = perf_counter_ns() if telemetry is not None else 0
    decisions = rollout.decisions
    count = decisions.tokens.shape[0]
    archive_device = decisions.tokens.device
    old_logp = rollout.old_logp.to(archive_device)
    old_value = rollout.old_value.to(archive_device)
    if tuple(old_logp.shape) != (count,) or tuple(old_value.shape) != (count,):
        raise ValueError("stored behaviour tensors do not match the collected decisions")
    if not bool(torch.isfinite(old_logp).all()) or not bool(torch.isfinite(old_value).all()):
        raise FloatingPointError("stored behaviour log probabilities or values are non-finite")

    advantages = decisions.target.to(archive_device) - old_value
    actor_mask = ~decisions.forced
    generator = torch.Generator().manual_seed(derive_seed(seed, MINIBATCH_STREAM, 0))

    policy_sum = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    value_sum = torch.zeros((), device=device)
    kl_sum = torch.zeros((), device=device)
    clip_hits = torch.zeros((), device=device, dtype=torch.int64)
    nonfinite_grad = torch.zeros((), device=device, dtype=torch.bool)
    policy_rows = 0
    value_rows = 0
    updates = 0
    if telemetry is not None:
        telemetry["learner_setup_ns"] = perf_counter_ns() - start
    input_ns = compute_ns = update_ns = 0

    same_cuda_device = (
        device.type == "cuda"
        and archive_device.type == "cuda"
        and (device.index is None or archive_device.index == device.index)
    )
    on_device_fast = same_cuda_device
    use_graphs = on_device_fast and compile_learner and _is_fused_cuda_optimizer(optimizer)
    # Graph capture needs persistent gradient buffers and initialized AdamW state.
    # Run each distinct bucket width eagerly once to compile and allocate state,
    # then capture one full-step CUDA graph for all subsequent minibatches of that width.
    warmed_widths: set[int] = set()
    captured_graphs: dict[int, _LearnerGraph] = {}
    capture_stream = torch.cuda.Stream(device=device) if use_graphs else None
    graph_pool = torch.cuda.graph_pool_handle() if use_graphs else None
    autotune_learner = compile_learner and device.type == "cuda" and minibatch >= 256
    compiled_obj = _compiled_objective(autotune=autotune_learner) if compile_learner else None

    def _run_compiled_step(
        rows_index: torch.Tensor, widest: int, *, zero_grad_to_none: bool
    ) -> None:
        nonlocal nonfinite_grad
        tokens = decisions.tokens.index_select(0, rows_index)
        actions = pad_candidates_fixed(decisions, rows_index, widest)
        chosen = decisions.chosen_index.index_select(0, rows_index)
        target = decisions.target.index_select(0, rows_index)
        old_lp = old_logp.index_select(0, rows_index)
        adv = advantages.index_select(0, rows_index)
        actor = actor_mask.index_select(0, rows_index)
        optimizer.zero_grad(set_to_none=zero_grad_to_none)
        assert compiled_obj is not None
        loss, policy, entropy, value, kl, hits = compiled_obj(
            model, tokens, actions, chosen, target, old_lp, adv, actor, actor.sum()
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        nonfinite_grad.bitwise_or_(~torch.isfinite(norm))
        optimizer.step()
        policy_sum.add_(policy)
        entropy_sum.add_(entropy)
        value_sum.add_(value)
        kl_sum.add_(kl)
        clip_hits.add_(hits)

    for _ in range(epochs):
        if on_device_fast:
            # Generate the exact same deterministic permutation once per epoch on CPU,
            # transfer once to GPU, and precompute per-minibatch widths and actor counts
            # in a single bulk D2H transfer instead of 2 syncs per minibatch.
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
                if compile_learner and rows > 0:
                    widest = _bucket_width(int(full_max_k[batch_i]))
                    start = perf_counter_ns() if telemetry is not None else 0
                    if use_graphs:
                        entry = captured_graphs.get(widest)
                        if entry is None and widest in warmed_widths:
                            assert capture_stream is not None
                            static_index = rows_index.clone()
                            current = torch.cuda.current_stream(device)
                            capture_stream.wait_stream(current)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(
                                graph,
                                pool=graph_pool,
                                stream=capture_stream,
                                capture_error_mode="thread_local",
                            ):
                                _run_compiled_step(static_index, widest, zero_grad_to_none=False)
                            current.wait_stream(capture_stream)
                            entry = _LearnerGraph(graph=graph, rows_index=static_index)
                            captured_graphs[widest] = entry
                        if entry is not None:
                            entry.rows_index.copy_(rows_index)
                            entry.graph.replay()
                        else:
                            # First minibatch for this width: compile + allocate persistent grads/Adam state
                            # on capture_stream so autograd nodes bind cleanly to the capture stream.
                            assert capture_stream is not None
                            current = torch.cuda.current_stream(device)
                            capture_stream.wait_stream(current)
                            with torch.cuda.stream(capture_stream):
                                _run_compiled_step(rows_index, widest, zero_grad_to_none=False)
                            current.wait_stream(capture_stream)
                            warmed_widths.add(widest)
                    else:
                        _run_compiled_step(rows_index, widest, zero_grad_to_none=True)
                    if telemetry is not None:
                        compute_ns += perf_counter_ns() - start
                    policy_rows += rows
                    value_rows += minibatch
                    updates += 1
                    continue

                # Eager / all-forced full minibatch fallback
                start = perf_counter_ns() if telemetry is not None else 0
                widest = int(full_max_k[batch_i])
                tokens = decisions.tokens.index_select(0, rows_index)
                actions = pad_candidates_fixed(decisions, rows_index, widest)
                chosen = decisions.chosen_index.index_select(0, rows_index)
                target = decisions.target.index_select(0, rows_index)
                old_lp = old_logp.index_select(0, rows_index)
                adv = advantages.index_select(0, rows_index)
                actor = actor_mask.index_select(0, rows_index)
                if telemetry is not None:
                    input_ns += perf_counter_ns() - start
                    start = perf_counter_ns()
                optimizer.zero_grad(set_to_none=True)
                loss, policy, entropy, value, kl, hits = _objective(
                    model, tokens, actions, chosen, target, old_lp, adv, actor, rows or None
                )
                loss.backward()
                if telemetry is not None:
                    compute_ns += perf_counter_ns() - start
                    start = perf_counter_ns()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                nonfinite_grad |= ~torch.isfinite(norm)
                optimizer.step()
                if telemetry is not None:
                    update_ns += perf_counter_ns() - start
                if rows:
                    policy_sum += policy
                    entropy_sum += entropy
                    kl_sum += kl
                    clip_hits += hits
                    policy_rows += rows
                value_sum += value
                value_rows += minibatch
                updates += 1

            # Handle optional tail minibatch (count % minibatch != 0)
            tail_start = num_full * minibatch
            if tail_start < count:
                rows_index = order_gpu[tail_start:]
                start = perf_counter_ns() if telemetry is not None else 0
                actor = actor_mask.index_select(0, rows_index)
                rows = int(actor.sum())
                tokens = decisions.tokens.index_select(0, rows_index)
                actions = pad_candidates(decisions, rows_index, bucket=False)
                chosen = decisions.chosen_index.index_select(0, rows_index)
                target = decisions.target.index_select(0, rows_index)
                old_lp = old_logp.index_select(0, rows_index)
                adv = advantages.index_select(0, rows_index)
                if telemetry is not None:
                    input_ns += perf_counter_ns() - start
                    start = perf_counter_ns()
                optimizer.zero_grad(set_to_none=True)
                loss, policy, entropy, value, kl, hits = _objective(
                    model, tokens, actions, chosen, target, old_lp, adv, actor, rows or None
                )
                loss.backward()
                if telemetry is not None:
                    compute_ns += perf_counter_ns() - start
                    start = perf_counter_ns()
                step_optimizer(optimizer, model)
                if telemetry is not None:
                    update_ns += perf_counter_ns() - start
                if rows:
                    policy_sum += policy
                    entropy_sum += entropy
                    kl_sum += kl
                    clip_hits += hits
                    policy_rows += rows
                value_sum += value
                value_rows += rows_index.numel()
                updates += 1
            continue

        for index in minibatch_order(count, minibatch, generator):
            start = perf_counter_ns() if telemetry is not None else 0
            rows_index = index.to(archive_device)
            actor_cpu = actor_mask.index_select(0, rows_index)
            rows = int(actor_cpu.sum())
            tokens = decisions.tokens.index_select(0, rows_index).to(device)
            compiled = compile_learner and index.numel() == minibatch and rows > 0
            actions = pad_candidates(decisions, rows_index, bucket=compiled).to(device)
            chosen = decisions.chosen_index.index_select(0, rows_index).to(device)
            target = decisions.target.index_select(0, rows_index).to(device)
            old_lp = old_logp.index_select(0, rows_index).to(device)
            adv = advantages.index_select(0, rows_index).to(device)
            actor = actor_cpu.to(device)
            if telemetry is not None:
                input_ns += perf_counter_ns() - start
                start = perf_counter_ns()

            optimizer.zero_grad(set_to_none=True)
            objective = _objective
            if compiled:
                assert compiled_obj is not None
                objective = compiled_obj
            denominator = actor.sum() if compiled else (rows or None)
            loss, policy, entropy, value, kl, hits = objective(
                model, tokens, actions, chosen, target, old_lp, adv, actor, denominator
            )
            loss.backward()
            if telemetry is not None:
                compute_ns += perf_counter_ns() - start
                start = perf_counter_ns()
            step_optimizer(optimizer, model)
            if telemetry is not None:
                update_ns += perf_counter_ns() - start

            if rows:
                policy_sum += policy
                entropy_sum += entropy
                kl_sum += kl
                clip_hits += hits
                policy_rows += rows
            value_sum += value
            value_rows += index.numel()
            updates += 1

    if telemetry is not None:
        telemetry.update(
            learner_input_ns=input_ns,
            learner_forward_backward_submit_ns=compute_ns,
            learner_clip_step_ns=update_ns,
        )

    totals = torch.stack((policy_sum, entropy_sum, value_sum, kl_sum)).cpu()
    clip_count = int(clip_hits.cpu())
    if bool(nonfinite_grad.cpu()):
        raise FloatingPointError("non-finite gradient norm before optimizer step")
    assert_finite_parameters(model)
    policy_total, entropy_total, value_total, kl_total = totals.tolist()
    metrics: dict[str, MetricValue] = {
        "games": len(rollout.seeds),
        "decisions": count,
        "trainable_decisions": policy_rows // epochs,
        "updates": updates,
        "policy_loss": policy_total / policy_rows if policy_rows else 0.0,
        "value_loss": value_total / value_rows,
        "entropy": entropy_total / policy_rows if policy_rows else 0.0,
        "approx_kl": kl_total / policy_rows if policy_rows else 0.0,
        "clip_fraction": clip_count / policy_rows if policy_rows else 0.0,
    }
    return finite_metrics(metrics)


def _enable_inductor_triton_gemm_templates() -> None:
    """Unlock Inductor Triton GEMM templates + fast autotune on <68-SM Blackwell GPUs.

    PyTorch 2.15's ``torch._inductor.utils.is_big_gpu`` hardcodes ``min_sms = 68``,
    silently disabling Triton matmul templates on the 48-SM RTX 5070 even though
    autotuned Triton BF16 GEMM + epilogue fusion beats cuBLAS by ~14% end-to-end.
    Trimming cold autotune benchmarking from 25 ms to 4 ms per candidate cuts cold
    compilation by ~26s while selecting the same kernels.
    """
    if not torch.cuda.is_available():
        return
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.major >= 8 and props.multi_processor_count >= 32:
        import torch._inductor.config as ind_config
        import torch._inductor.utils as ind_utils
        from torch._inductor.runtime.benchmarking import benchmarker

        cast(Any, ind_utils).is_big_gpu = lambda *_args, **_kwargs: True
        cast(Any, ind_config).autotune_num_choices_displayed = 0
        cast(Any, ind_config).max_autotune_report_choices_stats = False
        if not getattr(benchmarker, "_hydra3_fast_bench", False):
            orig_bench = benchmarker.benchmark_gpu

            def _fast_bench(_callable: Any, *args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("estimation_iters", 2)
                kwargs.setdefault("memory_warmup_iters", 10)
                kwargs.setdefault("benchmark_iters", 20)
                kwargs.setdefault("max_benchmark_duration", 4)
                return orig_bench(_callable, *args, **kwargs)

            cast(Any, benchmarker).benchmark_gpu = _fast_bench
            cast(Any, benchmarker)._hydra3_fast_bench = True


@cache
def _compiled_objective(*, autotune: bool = False):
    # Learner CUDA graphs are captured explicitly per bucket width in update_ppo
    # after compiling and warming Inductor kernels, avoiding Inductor graph-tree churn.
    if autotune:
        _enable_inductor_triton_gemm_templates()
        return torch.compile(
            _objective,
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
        _objective, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
