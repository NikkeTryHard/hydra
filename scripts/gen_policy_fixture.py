#!/usr/bin/env python3
"""Generate llm.c-style pinned PyTorch reference fixtures in safetensors format.

Runs once while PyTorch is available so pure-C++/CUDA `hydra3_parity_test`
can verify layer-by-layer forward activations, backward gradients, PPO loss,
and 10 AdamW steps with zero PyTorch runtime dependency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hydra3.learn_batch import (
    GRAD_CLIP_NORM,
    gather_action_log_probs,
    masked_entropy,
    masked_log_probs,
)
from hydra3.learn_ppo import ENTROPY_COEF, MAX_LOG_RATIO, PPO_CLIP, VALUE_COEF
from hydra3.model import Policy
from hydra3.model_config import ModelConfig
from hydra3.model_schema import (
    ACTION_WIDTH,
    MAX_OWN_COUNT,
    OWN_COUNT,
    OWN_RED,
    TILE_TOKENS,
    TOKEN_COUNT,
    TOKEN_WIDTH,
    WIRE_VERSION,
)
from pt_to_safetensors import read_safetensors, write_safetensors_atomic


def _make_synthetic_batch(
    batch: int, max_k: int, seed: int
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build deterministic inputs exercising all 13 action kinds, ankan/pon dupes, forced rows."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randn((batch, TOKEN_COUNT, TOKEN_WIDTH), generator=gen, dtype=torch.float32) * 0.5
    # Set realistic tile counts [0..4] and red-five flags [0..1], col 47 = 0, seat col 13 = 0.
    own_counts = torch.randint(0, MAX_OWN_COUNT + 1, (batch, TILE_TOKENS), generator=gen).float()
    own_reds = (torch.rand((batch, TILE_TOKENS), generator=gen) < 0.25).float()
    own_reds = torch.where(own_counts > 0, own_reds, torch.zeros_like(own_reds))
    tokens[:, :TILE_TOKENS, OWN_COUNT] = own_counts
    tokens[:, :TILE_TOKENS, OWN_RED] = own_reds
    tokens[:, :, 47] = 0.0
    tokens[:, TILE_TOKENS : TILE_TOKENS + 4, 13] = 0.0

    actions = torch.full((batch, max_k, ACTION_WIDTH), -1, dtype=torch.int32)
    legal = torch.empty((batch,), dtype=torch.int32)
    chosen = torch.empty((batch,), dtype=torch.int32)

    for b in range(batch):
        # Ensure first 2 rows are forced (legal=1), remaining span 2..max_k.
        lc = 1 if b < 2 else int(torch.randint(2, max_k + 1, (1,), generator=gen).item())
        legal[b] = lc
        chosen[b] = int(torch.randint(0, lc, (1,), generator=gen).item())
        used_ids = torch.randperm(87, generator=gen)[:lc].sort().values
        for k in range(lc):
            aid = int(used_ids[k].item())
            kind = (b * 7 + k) % 13
            row = actions[b, k]
            row[0] = aid
            row[1] = kind
            # Source seat: absent (4) on self actions, 0..3 on claims
            row[2] = 4 if kind in (0, 1, 2, 3, 7, 8, 10, 11, 12) else ((b + k) % 4)
            # Primary face: absent (-1) on pass/abortive, else 0..33
            if kind in (0, 11, 12):
                row[3] = -1
                row[4] = 0
            else:
                row[3] = (b * 5 + k * 3) % 34
                row[4] = int((b + k) % 2)
            row[5] = 1 if kind == 2 else 0  # drawn discard
            row[6] = 1 if kind == 3 else 0  # declare riichi
            # Removal faces 7..10 and red bits 11..14
            row[7:11] = -1
            row[11:15] = 0
            if kind in (1, 2, 3):  # discard: 1 face
                f0 = int(row[3].item())
                row[7] = f0
                row[11] = int(row[4].item())
            elif kind == 4:  # chi: 2 distinct faces
                f0 = (b + k) % 25
                row[7] = f0
                row[8] = f0 + 1
                row[11] = int(k % 2)
            elif kind == 5:  # pon: 2 duplicate faces!
                f0 = (b + k) % 34
                row[7] = f0
                row[8] = f0
                row[11] = 1
                row[12] = 0
            elif kind == 6:  # daiminkan: 3 duplicate faces!
                f0 = (b + k) % 34
                row[7:10] = f0
                row[11] = 1
            elif kind == 7:  # ankan: 4 duplicate faces!
                f0 = (b + k) % 34
                row[7:11] = f0
                row[11] = 1
            elif kind == 8:  # kakan: 1 face
                row[7] = (b + k) % 34
            # kind 0, 9, 10, 11, 12: 0 removals (tests exact-zero edit invariance!)
            row[15] = 1 if kind in (4, 5, 6, 9) else 0  # claim intent

    # Pack ragged CSR int8 descriptors + offsets
    offsets = torch.zeros((batch + 1,), dtype=torch.int32)
    offsets[1:] = torch.cumsum(legal, dim=0)
    ragged_rows = [actions[b, : int(legal[b].item())] for b in range(batch)]
    actions_ragged_i8 = torch.cat(ragged_rows, dim=0).to(torch.int8)

    ranks = torch.randint(1, 5, (batch,), generator=gen).float()
    target = 2.5 - ranks
    old_logp = -torch.rand((batch,), generator=gen) * 2.0 - 0.1
    old_value = torch.randn((batch,), generator=gen) * 0.5
    actor = (legal > 1).to(torch.uint8)
    return (
        tokens,
        actions,
        actions_ragged_i8,
        offsets,
        legal,
        chosen,
        target,
        old_logp,
        old_value,
        actor,
    )


def _run_reference_pass(
    model: Policy,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    chosen: torch.Tensor,
    target: torch.Tensor,
    old_logp: torch.Tensor,
    old_value: torch.Tensor,
    actor_u8: torch.Tensor,
    *,
    use_bf16: bool,
    capture_layers: bool,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    device = next(model.parameters()).device
    model.zero_grad(set_to_none=True)
    actor = actor_u8.to(device=device, dtype=torch.bool)
    actor_f = actor.float()
    rows = int(actor.sum().item())

    out: dict[str, torch.Tensor] = {}

    def _forward_body() -> tuple[torch.Tensor, torch.Tensor]:
        if capture_layers:
            enc = model.encoder
            x = enc.norm_in(enc.features(tokens) + enc.roles())
            out["x_in"] = x.detach().float().cpu()
            for idx, blk in enumerate(enc.blocks):
                x = blk(x)
                out[f"block_{idx}_out"] = x.detach().float().cpu()
            encoded = enc.norm_out(x)
            out["encoded"] = encoded.detach().float().cpu()
            if model.config.scorer == "edit":
                own_counts = tokens[:, :TILE_TOKENS, OWN_COUNT].clamp(0, MAX_OWN_COUNT)
                own_reds = tokens[:, :TILE_TOKENS, OWN_RED].clamp(0, 1)
                public, view = model.scorer.descriptor(encoded, actions)  # type: ignore[union-attr]
                private = model.scorer.private_edit(encoded, view, own_counts, own_reds)  # type: ignore[union-attr]
                rep = model.scorer.fuse(torch.cat((private, public), dim=-1))  # type: ignore[union-attr]
                out["public"] = public.detach().float().cpu()
                out["private"] = private.detach().float().cpu()
                out["fused"] = rep.detach().float().cpu()
            else:
                rep = model.scorer(encoded, actions)
                out["public"] = rep.detach().float().cpu()
            logits = model.score(rep)
            legal_mask = actions[..., 0] >= 0
            logits = logits.masked_fill(~legal_mask, float("-inf"))
            value = model.critic(encoded)
            return logits, value
        return model(tokens, actions)

    if use_bf16:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, value = _forward_body()
    else:
        logits, value = _forward_body()

    logits_f = logits.float()
    value_f = value.float()
    mask = actions[:, :, 0] >= 0
    masked = logits_f.masked_fill(~mask, float("-inf"))
    logp = gather_action_log_probs(masked_log_probs(masked), chosen.long())
    log_ratio = logp - old_logp
    ratio = torch.exp(torch.clamp(log_ratio, max=MAX_LOG_RATIO))
    clipped = torch.clamp(ratio, 1.0 - PPO_CLIP, 1.0 + PPO_CLIP)
    adv = target - old_value
    per_policy = -torch.minimum(ratio * adv, clipped * adv)
    per_entropy = masked_entropy(masked, mask)
    policy_sum = (per_policy * actor_f).sum()
    entropy_sum = (per_entropy * actor_f).sum()
    per_value = 0.5 * ((value_f - target) ** 2)
    loss = VALUE_COEF * per_value.mean()
    if rows > 0:
        loss = policy_sum / rows + loss - ENTROPY_COEF * (entropy_sum / rows)

    detached_ratio = ratio.detach() - 1.0
    kl_sum = ((detached_ratio - log_ratio.detach()) * actor_f).sum()
    clip_hits = ((detached_ratio.abs() > PPO_CLIP) & actor).float().sum()

    loss.backward()
    out["logits"] = masked.detach().float().cpu()
    out["value"] = value_f.detach().float().cpu()
    out["loss_metrics"] = torch.tensor(
        [
            float(loss.detach().item()),
            float(policy_sum.detach().item()),
            float(entropy_sum.detach().item()),
            float(per_value.detach().sum().item()),
            float(kl_sum.item()),
            float(clip_hits.item()),
        ],
        dtype=torch.float32,
    )
    return out, loss


def generate_fixture(dst: Path, scorer: str, batch: int, max_k: int, seed: int) -> None:
    torch.manual_seed(seed)
    cfg = ModelConfig(width=128, depth=4, heads=4, ff=384, scorer=scorer)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Warm up 3 synthetic steps so weights/logits have realistic non-tiny scale.
    model = Policy(cfg).to(device)
    (
        tokens_cpu,
        actions_cpu,
        actions_ragged_i8,
        offsets_cpu,
        legal_cpu,
        chosen_cpu,
        target_cpu,
        old_logp_cpu,
        old_value_cpu,
        actor_cpu,
    ) = _make_synthetic_batch(batch, max_k, seed + 100)

    tokens = tokens_cpu.to(device)
    actions = actions_cpu.to(device)
    chosen = chosen_cpu.to(device)
    target = target_cpu.to(device)
    old_logp = old_logp_cpu.to(device)
    old_value = old_value_cpu.to(device)

    warm_opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(3):
        warm_opt.zero_grad(set_to_none=True)
        _, _ = _run_reference_pass(
            model,
            tokens,
            actions,
            chosen,
            target,
            old_logp,
            old_value,
            actor_cpu,
            use_bf16=False,
            capture_layers=False,
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        warm_opt.step()

    init_weights = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    # 1. Exact FP32 reference pass (all layers + all 88 grads)
    fp32_out, _ = _run_reference_pass(
        model,
        tokens,
        actions,
        chosen,
        target,
        old_logp,
        old_value,
        actor_cpu,
        use_bf16=False,
        capture_layers=True,
    )
    fp32_grads = {
        k: p.grad.detach().cpu().float().clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }

    # 2. BF16-autocast reference pass on CUDA
    bf16_out: dict[str, torch.Tensor] = {}
    bf16_grads: dict[str, torch.Tensor] = {}
    if device.type == "cuda":
        bf16_out, _ = _run_reference_pass(
            model,
            tokens,
            actions,
            chosen,
            target,
            old_logp,
            old_value,
            actor_cpu,
            use_bf16=True,
            capture_layers=False,
        )
        bf16_grads = {
            k: p.grad.detach().cpu().float().clone()
            for k, p in model.named_parameters()
            if p.grad is not None
        }

    # 3. 10 FP32 AdamW steps (lr=3e-4, betas=(0.9,0.999), eps=1e-8, wd=1e-2, grad_clip=1.0)
    model.load_state_dict(init_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    step10_losses = torch.zeros((10,), dtype=torch.float32)
    for step_idx in range(10):
        opt.zero_grad(set_to_none=True)
        _, step_loss = _run_reference_pass(
            model,
            tokens,
            actions,
            chosen,
            target,
            old_logp,
            old_value,
            actor_cpu,
            use_bf16=False,
            capture_layers=False,
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        opt.step()
        step10_losses[step_idx] = float(step_loss.detach().item())

    step10_weights = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    tensors: dict[str, torch.Tensor] = {
        "in.tokens": tokens_cpu,
        "in.tokens_bf16": tokens_cpu.to(torch.bfloat16),
        "in.actions": actions_cpu,
        "in.actions_ragged_i8": actions_ragged_i8,
        "in.offsets": offsets_cpu,
        "in.legal": legal_cpu,
        "in.chosen": chosen_cpu,
        "in.target": target_cpu,
        "in.old_logp": old_logp_cpu,
        "in.old_value": old_value_cpu,
        "in.actor": actor_cpu,
        "step10.losses": step10_losses,
    }
    for k, v in init_weights.items():
        tensors[f"w.{k}"] = v
    for k, v in fp32_out.items():
        tensors[f"ref_fp32.{k}"] = v
    for k, v in fp32_grads.items():
        tensors[f"grad_fp32.{k}"] = v
    for k, v in bf16_out.items():
        tensors[f"ref_bf16.{k}"] = v
    for k, v in bf16_grads.items():
        tensors[f"grad_bf16.{k}"] = v
    for k, v in step10_weights.items():
        tensors[f"step10_w.{k}"] = v

    metadata = {
        "format": "hydra3.parity_fixture.v1",
        "wire": str(WIRE_VERSION),
        "config": json.dumps(
            {
                "width": cfg.width,
                "depth": cfg.depth,
                "heads": cfg.heads,
                "ff": cfg.ff,
                "scorer": cfg.scorer,
            },
            separators=(",", ":"),
            sort_keys=True,
        ),
        "batch": str(batch),
        "max_k": str(max_k),
        "total_ragged_n": str(int(actions_ragged_i8.shape[0])),
        "seed": str(seed),
        "device": str(device),
        "torch_version": torch.__version__,
        "adamw": json.dumps(
            {"lr": 3e-4, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 1e-2, "grad_clip": 1.0, "steps": 10},
            separators=(",", ":"),
            sort_keys=True,
        ),
    }

    write_safetensors_atomic(dst, tensors, metadata)
    # Self-verify exact round-trip immediately
    rt_tensors, rt_meta = read_safetensors(dst)
    assert rt_meta == metadata
    for name, orig in tensors.items():
        assert torch.equal(rt_tensors[name], orig), f"round-trip mismatch on {name}"

    size_mb = dst.stat().st_size / (1024 * 1024)
    print(
        f"OK: wrote {dst} ({size_mb:.2f} MiB, {len(tensors)} tensors, "
        f"B={batch}, N_ragged={actions_ragged_i8.shape[0]}, "
        f"fp32_loss={fp32_out['loss_metrics'][0]:.6f}, step10_loss={step10_losses[-1]:.6f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "tests" / "fixtures" / "policy_v2_fixture.safetensors",
    )
    parser.add_argument("--scorer", choices=("edit", "plain"), default="edit")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    generate_fixture(args.out, args.scorer, args.batch, args.max_k, args.seed)


if __name__ == "__main__":
    main()
