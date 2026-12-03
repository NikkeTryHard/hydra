"""Run isolated self-play, supervised learning or matched evaluation."""

import json
import math
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns

from .arguments import parser
from .cache import configure_runtime_caches
from .hardware_telemetry import sample_hardware

configure_runtime_caches()


def _record_path(path: Path, generation: int, generations: int) -> Path:
    if generations == 1:
        return path
    return path.with_name(f"{path.stem}.generation-{generation}{path.suffix}")


def main() -> None:
    args = parser().parse_args()
    import torch

    from .checkpoint import load_checkpoint, save_checkpoint
    from .model import ModelConfig, Policy
    from .runtime import derive_seed

    if args.command == "init":
        torch.manual_seed(derive_seed(args.seed, "model/init", 0))
        config = ModelConfig(
            width=args.width, depth=args.depth, heads=args.heads, ff=args.ff, scorer=args.scorer
        )
        model = Policy(config)
        save_checkpoint(args.output, model)
        print(
            json.dumps(
                {
                    "checkpoint": str(args.output),
                    "trainable_parameters": sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    ),
                    "trained": False,
                }
            )
        )
        return

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Pass --device cpu for an explicit CPU run.")
    torch.set_num_threads(args.torch_threads)
    if args.command == "eval":
        from .evaluate import evaluate

        candidate, _ = load_checkpoint(args.candidate, device)
        opponent, _ = load_checkpoint(args.opponent, device)
        result = evaluate(
            candidate,
            opponent,
            blocks=args.blocks,
            seed=args.seed,
            device=device,
            cohort=args.cohort,
        )
        print(json.dumps(result, allow_nan=False))
        return

    from .learn import bc, ppo
    from .learn_bc import is_mjai_source

    if not math.isfinite(args.lr) or args.lr <= 0:
        raise SystemExit("--lr must be positive and finite")
    model, state = load_checkpoint(args.initial, device)
    fused = getattr(args, "fused_adamw", False) if device.type == "cuda" else False
    compile_learner = getattr(args, "compile_learner", False) if device.type == "cuda" else False
    if device.type != "cuda" and (
        getattr(args, "graph_actor", False) or getattr(args, "compile_actor", False)
    ):
        raise SystemExit("CUDA actor scoring requires CUDA")
    weight_decay = float(getattr(args, "weight_decay", 0.01))
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise SystemExit("--weight-decay must be finite and non-negative")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=weight_decay,
        fused=fused,
        capturable=fused,
    )
    if state.get("optimizer") is not None:
        saved_optimizer = state["optimizer"]
        for group in saved_optimizer["param_groups"]:
            group["lr"] = args.lr
            group["weight_decay"] = weight_decay
            group["fused"] = fused
            if fused:
                group["foreach"] = False
                group["capturable"] = True
        optimizer.load_state_dict(saved_optimizer)
        del saved_optimizer
    resume_state = None
    if args.command == "bc" and getattr(args, "resume", False):
        resume_state = state.get("bc_state")
        if not isinstance(resume_state, dict):
            raise SystemExit("--resume requires an initial checkpoint with saved bc_state")
    start = state["updates"]
    del state
    verbose = args.command in ("ppo", "bc") and args.verbose
    gpu_uuid = (
        str(torch.cuda.get_device_properties(device).uuid)
        if verbose and device.type == "cuda"
        else None
    )
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from .attention import custom_attention

    backends = {
        "math": SDPBackend.MATH,
        "flash": SDPBackend.FLASH_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
    }
    for i in range(getattr(args, "generations", 1)):
        generation = start + i
        seed = derive_seed(args.seed, f"{args.command}/generation", generation)
        common = {
            "device": device,
            "epochs": args.epochs,
            "minibatch": args.minibatch,
            "seed": seed,
        }
        telemetry: dict[str, int] | None = (
            {} if verbose or getattr(args, "telemetry", False) else None
        )
        if telemetry is not None and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        attention = (
            custom_attention(True)
            if args.attention == "auto"
            else sdpa_kernel(backends[args.attention])
        )
        custom_guard = nullcontext() if args.attention == "auto" else custom_attention(False)
        hardware = sample_hardware(generation, gpu_uuid) if verbose else nullcontext()
        if args.command == "bc":
            streaming = is_mjai_source(args.source)
            with hardware, custom_guard, attention:
                result = bc(
                    model,
                    optimizer,
                    source=args.source,
                    telemetry=telemetry,
                    compile_learner=compile_learner,
                    lr=args.lr,
                    min_lr=args.min_lr,
                    warmup_steps=args.warmup_steps,
                    val_games=args.val_games,
                    chunk_decisions=args.chunk_decisions,
                    workers=args.workers,
                    manifest=args.manifest,
                    output=args.output if streaming else None,
                    save_every=args.save_every,
                    eval_every=args.eval_every,
                    max_steps=args.max_steps,
                    resume_state=resume_state,
                    **common,
                )
            if not streaming:
                start_save = perf_counter_ns() if telemetry is not None else 0
                save_checkpoint(args.output, model, optimizer, updates=generation + 1)
                if telemetry is not None:
                    telemetry["checkpoint_ns"] = perf_counter_ns() - start_save
        else:
            record = (
                _record_path(args.record, generation, args.generations) if args.record else None
            )
            with hardware, custom_guard, attention:
                result = ppo(
                    model,
                    optimizer,
                    games=args.games,
                    record=record,
                    telemetry=telemetry,
                    compile_learner=compile_learner,
                    graph_actor=args.graph_actor,
                    compile_actor=args.compile_actor,
                    **common,
                )
            start_save = perf_counter_ns() if telemetry is not None else 0
            save_checkpoint(args.output, model, optimizer, updates=generation + 1)
            if telemetry is not None:
                telemetry["checkpoint_ns"] = perf_counter_ns() - start_save
        print(
            json.dumps(
                {
                    "generation": generation,
                    "checkpoint": str(args.output),
                    **result,
                    **({"telemetry": telemetry} if telemetry is not None else {}),
                },
                allow_nan=False,
            ),
            flush=True,
        )
