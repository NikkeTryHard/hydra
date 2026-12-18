"""Pure-XLA Mega-Batch TPU v6e-1 Trainer for Wait-Conditioned 13-Step AR B-Net v7.3.

Trains B-Net v7.3 (~4.73M params) at B=2,048 mega-batches (~15-22 min for 180M states on v6e-1)
over live double-buffered MahCu rollouts from a frozen Actor (+ optional `--league-ckpts` diversity
and `--ood-eps 0.12` legal-action exploration), with periodic held-out Gate-2 validation probes
(`raw_riichi_tenpai_rate`, `b2_wait_ece`, `opp_shanten_emd`, `bnet_nll_per_tile`), atomic
safetensors checkpointing (full P1-25 `__metadata__`), and structured JSONL metrics logging.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import signal
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.bnet_tpu import (
    BNET_NOT_TENPAI,
    BNetV73Config,
    BNetV73TrainState,
    bnet_v73_loss,
    bnet_v73_sample_worlds,
    bnet_v73_train_step,
    bnet_v73_wait_log_probs,
    init_bnet_v73_train_state,
    load_bnet_v73_safetensors,
    sample_wait_targets_from_mask,
    save_bnet_v73_safetensors,
)
from hydra3_tpu.config import V72ModelConfig, detect_tpu_kernel_config
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import ParamsDict, forward_model
from hydra3_tpu.rl_loss import sample_gumbel_actions_dense_bk, unpack_b2_bits
from hydra3_tpu.safetensors_io import count_params, get_git_sha, load_safetensors_params
from jax import lax

_ORPHAN_FACES: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


@functools.lru_cache(maxsize=65536)
def _suit_dp_9(counts: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Exact minimum added tiles `(w0[0..4], w1[0..4])` for 0..4 melds + {0,1} pair in one suit."""
    dp: dict[tuple[int, int, int, int], int] = {(0, 0, 0, 0): 0}
    for i in range(9):
        ci = counts[i]
        nxt: dict[tuple[int, int, int, int], int] = {}
        max_seq_cap = 4 if i <= 6 else 0
        for (s_used, p_used, c1, c2), cost in dp.items():
            for ns in range(min(4 - s_used, max_seq_cap) + 1):
                for trip in (0, 1):
                    if s_used + ns + trip > 4:
                        continue
                    for pair in (0, 1):
                        if p_used + pair > 1:
                            continue
                        req = c1 + ns + 3 * trip + 2 * pair
                        if req > 4:
                            continue
                        ncost = cost + (req - ci if req > ci else 0)
                        key = (s_used + ns + trip, p_used + pair, c2 + ns, ns)
                        prev = nxt.get(key)
                        if prev is None or ncost < prev:
                            nxt[key] = ncost
        dp = nxt
    w0 = [99] * 5
    w1 = [99] * 5
    for (s_used, p_used, c1, c2), cost in dp.items():
        if c1 == 0 and c2 == 0:
            if p_used == 0 and cost < w0[s_used]:
                w0[s_used] = cost
            elif p_used == 1 and cost < w1[s_used]:
                w1[s_used] = cost
    return tuple(w0), tuple(w1)


def _merge_sh_dp(
    a0: tuple[int, ...], a1: tuple[int, ...], b0: tuple[int, ...], b1: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    o0, o1 = [99] * 5, [99] * 5
    for s in range(5):
        best0, best1 = 99, 99
        for k in range(s + 1):
            best0 = min(best0, a0[s - k] + b0[k])
            best1 = min(best1, a1[s - k] + b0[k], a0[s - k] + b1[k])
        o0[s], o1[s] = best0, best1
    return tuple(o0), tuple(o1)


def compute_hand_shanten_34(counts_34: np.ndarray | list[int], meld_count: int = 0) -> int:
    """Exact Riichi Mahjong shanten (`-1`=agari, `0`=tenpai, `1..6`) for a 34-face count vector."""
    c = [int(counts_34[i]) for i in range(34)]
    mc = max(0, min(4, int(meld_count)))
    t_sets = 4 - mc
    s0 = _suit_dp_9(tuple(c[0:9]))
    s1 = _suit_dp_9(tuple(c[9:18]))
    s2 = _suit_dp_9(tuple(c[18:27]))
    h0 = [0, 99, 99, 99, 99]
    h1 = [99, 99, 99, 99, 99]
    for f in range(27, 34):
        cf = c[f]
        nt = 3 - cf if cf < 3 else 0
        npair = 2 - cf if cf < 2 else 0
        nh0, nh1 = list(h0), list(h1)
        for s in range(5):
            if s + 1 <= 4:
                nh0[s + 1] = min(nh0[s + 1], h0[s] + nt)
                nh1[s + 1] = min(nh1[s + 1], h1[s] + nt)
            nh1[s] = min(nh1[s], h0[s] + npair)
        h0, h1 = nh0, nh1
    m01 = _merge_sh_dp(s0[0], s0[1], s1[0], s1[1])
    m23 = _merge_sh_dp(s2[0], s2[1], tuple(h0), tuple(h1))
    best = _merge_sh_dp(m01[0], m01[1], m23[0], m23[1])[1][t_sets] - 1
    if mc == 0:
        pairs = sum(1 for x in c if x >= 2)
        kinds = sum(1 for x in c if x > 0)
        sh_pairs = 6 - pairs + max(0, 7 - kinds)
        o_kinds = sum(1 for f in _ORPHAN_FACES if c[f] > 0)
        o_pair = 1 if any(c[f] >= 2 for f in _ORPHAN_FACES) else 0
        best = min(best, sh_pairs, 13 - o_kinds - o_pair)
    return max(-1, min(6, int(best)))


def fold_world37_to_hand34(world_37: np.ndarray) -> np.ndarray:
    """Fold red-5 counts `34, 35, 36` into standard faces `4, 13, 22` -> `[..., 34]` int32."""
    w = np.asarray(world_37, dtype=np.int32)
    h34 = w[..., :34].copy()
    h34[..., 4] += w[..., 34]
    h34[..., 13] += w[..., 35]
    h34[..., 22] += w[..., 36]
    return h34


def compute_gate2_metrics(
    *,
    sampled_worlds_4x37: np.ndarray,
    target_counts_4x37: np.ndarray,
    wait_probs_3x35: np.ndarray,
    b2_wait_mask_3x34: np.ndarray,
    opp_riichi_3: np.ndarray,
    opp_meld_counts_3: np.ndarray | None = None,
    nll_per_tile: float = 0.0,
    ece_bins: int = 10,
) -> dict[str, float]:
    """Compute Gate-2 held-out belief audit metrics (`raw_riichi_tenpai_rate`, `b2_wait_ece`, `opp_shanten_emd`)."""
    B = int(sampled_worlds_4x37.shape[0])
    s_h34 = fold_world37_to_hand34(sampled_worlds_4x37[:, :3, :])
    t_h34 = fold_world37_to_hand34(target_counts_4x37[:, :3, :])
    rii = np.asarray(opp_riichi_3, dtype=np.bool_)
    mc_arr = (
        np.zeros((B, 3), dtype=np.int32)
        if opp_meld_counts_3 is None
        else np.asarray(opp_meld_counts_3, dtype=np.int32)
    )
    hist_s = np.zeros((7,), dtype=np.float64)
    hist_t = np.zeros((7,), dtype=np.float64)
    rii_total, rii_tenpai = 0, 0
    for b in range(B):
        for z in range(3):
            mc = int(mc_arr[b, z])
            sh_s = max(0, min(6, compute_hand_shanten_34(s_h34[b, z], mc)))
            sh_t = max(0, min(6, compute_hand_shanten_34(t_h34[b, z], mc)))
            hist_s[sh_s] += 1.0
            hist_t[sh_t] += 1.0
            if bool(rii[b, z]):
                rii_total += 1
                if sh_s == 0:
                    rii_tenpai += 1

    raw_rii_tenpai = float(rii_tenpai / rii_total) if rii_total > 0 else float("nan")
    cdf_s = np.cumsum(hist_s / max(float(np.sum(hist_s)), 1.0))
    cdf_t = np.cumsum(hist_t / max(float(np.sum(hist_t)), 1.0))
    opp_shanten_emd = float(np.sum(np.abs(cdf_s - cdf_t)))

    # P1-11 FIX: evaluate ECE on top-1 predicted wait probability vs whether that face is an actual wait
    # (avoids irreducible single-label softmax vs multi-hot sum~2.2 calibration bias).
    wp_34 = np.clip(np.asarray(wait_probs_3x35[:, :, :34], dtype=np.float64), 0.0, 1.0)
    p_tenpai = np.clip(1.0 - np.asarray(wait_probs_3x35[:, :, 34], dtype=np.float64), 0.0, 1.0)
    top_f = np.argmax(wp_34, axis=-1)
    b_ar = np.arange(wp_34.shape[0])[:, None]
    z_ar = np.arange(wp_34.shape[1])[None, :]
    p_flat = np.concatenate([wp_34[b_ar, z_ar, top_f].reshape(-1), p_tenpai.reshape(-1)])
    y_hit = (np.asarray(b2_wait_mask_3x34, dtype=np.float64)[b_ar, z_ar, top_f] > 0.5).astype(
        np.float64
    )
    y_tenpai = (np.sum(np.asarray(b2_wait_mask_3x34, dtype=np.float64) > 0.5, axis=-1) > 0).astype(
        np.float64
    )
    y_flat = np.concatenate([y_hit.reshape(-1), y_tenpai.reshape(-1)])
    edges = np.linspace(0.0, 1.0, ece_bins + 1)
    ece, n_tot = 0.0, max(len(p_flat), 1)
    for bi in range(ece_bins):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = (p_flat >= lo) & (p_flat <= hi if bi == ece_bins - 1 else p_flat < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n_tot) * abs(
                float(np.mean(p_flat[in_bin])) - float(np.mean(y_flat[in_bin]))
            )

    row_err = int(np.max(np.abs(sampled_worlds_4x37.sum(axis=2) - target_counts_4x37.sum(axis=2))))
    col_err = int(np.max(np.abs(sampled_worlds_4x37.sum(axis=1) - target_counts_4x37.sum(axis=1))))
    return {
        "raw_riichi_tenpai_rate": raw_rii_tenpai,
        "b2_wait_ece": float(ece),
        "opp_shanten_emd": opp_shanten_emd,
        "bnet_nll_per_tile": float(nll_per_tile),
        "riichi_seats_evaluated": float(rii_total),
        "max_row_err": float(row_err),
        "max_col_err": float(col_err),
    }


def extract_bnet_public_masks(
    tok_pub_bf16: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Extract `(opp_riichi [B,3], genbutsu [B,3,34], exhausted [B,34], opp_melds [B,3])` from v7.2 wire."""
    tok_f = tok_pub_bf16.astype(jnp.float32)
    opp_riichi = tok_f[:, 35:38, 94] > 0.5
    gb_base = jnp.stack([tok_f[:, 0:34, 28], tok_f[:, 0:34, 34], tok_f[:, 0:34, 40]], axis=1) > 0.5
    gb_pass = jnp.swapaxes(tok_f[:, 0:34, 96:99], 1, 2) > 0.5
    genbutsu = gb_base | gb_pass
    exhausted = tok_f[:, 0:34, 12] > 0.5
    opp_melds = jnp.rint(tok_f[:, 35:38, 93] * 4.0).astype(jnp.int32)
    return opp_riichi, genbutsu, exhausted, opp_melds


def cosine_lr_schedule(
    step: int, *, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr`."""
    if 0 < step <= warmup_steps:
        return float(peak_lr) * (float(step) / float(warmup_steps))
    denom = max(1, int(total_steps) - int(warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def _append_jsonl(path: Path, record: dict[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def _import_mahcu_tpu_ext() -> Any:
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Compiled `_mahcu_tpu_ext` is required for live rollouts (`pixi run test-tpu-host`)."
        ) from exc
    return mext


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pure-XLA mega-batch TPU v6e-1 trainer for Wait-Conditioned 13-Step AR B-Net v7.3."
    )
    ap.add_argument("--actor-ckpt", required=True, help="Frozen deployment Actor safetensors ckpt.")
    ap.add_argument(
        "--actor-arch", default="14m", help="Actor V72ModelConfig preset (default: 14m)."
    )
    ap.add_argument(
        "--league-ckpts",
        default="",
        help="Optional comma-separated Actor checkpoints for rollout style diversity.",
    )
    ap.add_argument(
        "--ood-eps",
        type=float,
        default=0.12,
        help="Probability of uniform random legal action per decision during rollout (default: 0.12).",
    )
    ap.add_argument("--tables", "--tables-dir", dest="tables_dir", default="mahcu/assets")
    ap.add_argument(
        "--out-dir", required=True, help="Output directory for checkpoints and metrics.jsonl."
    )
    ap.add_argument(
        "--resume-ckpt", default="", help="Optional B-Net v7.3 safetensors to warm-start."
    )
    ap.add_argument("--batch-size", type=int, default=2048, help="Mega-batch size (default: 2048).")
    ap.add_argument(
        "--cohort-batch", type=int, default=512, help="Games per ping-pong cohort (512)."
    )
    ap.add_argument("--num-cohorts", type=int, default=2, help="Ping-pong cohorts (default: 2).")
    ap.add_argument("--num-threads", type=int, default=0, help="Host C++ worker threads (0=auto).")
    ap.add_argument(
        "--total-states", type=int, default=180_000_000, help="Total training states (180M)."
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional hard step cap (>0 overrides total-states).",
    )
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--min-lr", type=float, default=6.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=1.0e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--cond-dropout", type=float, default=0.20)
    ap.add_argument("--lambda-wait", type=float, default=0.25)
    ap.add_argument("--riichi-loss-weight", type=float, default=2.0)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--ffn-dim", type=int, default=768)
    ap.add_argument("--sf-rank", type=int, default=16)
    ap.add_argument("--rollout-temp", type=float, default=1.0)
    ap.add_argument(
        "--val-every", type=int, default=1000, help="Gate-2 validation cadence in steps."
    )
    ap.add_argument("--val-states", type=int, default=2048, help="Held-out validation states.")
    ap.add_argument("--val-seed", type=int, default=81000, help="Held-out validation pool seed.")
    ap.add_argument(
        "--save-every", type=int, default=2000, help="Periodic checkpoint cadence in steps."
    )
    ap.add_argument("--log-every", type=int, default=50, help="Metrics log cadence in steps.")
    ap.add_argument("--seed", type=int, default=73000)
    ap.add_argument("--kernel-backend", default="tier2", choices=("xla", "tier15", "tier2"))
    ap.add_argument(
        "--profile-xprof-dir",
        default="",
        help="Optional XProf trace directory (traces steps 10..28 for TPU SOL audit).",
    )
    return ap


def _make_rollout_and_eval_fns(
    actor_cfg: V72ModelConfig,
    bnet_cfg: BNetV73Config,
    kernel_ops: dict[str, Any],
    *,
    ood_eps: float,
    rollout_temp: float,
) -> tuple[Any, Any, Any, Any]:
    """Compile JIT functions for Actor encoding/stepping, B-Net training, and Gate-2 validation."""

    @jax.jit
    def encode_and_act_fn(
        target_actor_params: ParamsDict,
        behavior_actor_params: ParamsDict,
        tok_u16: jax.Array,
        ev_u32: jax.Array,
        ev_len: jax.Array,
        desc_bk: jax.Array,
        legal_counts: jax.Array,
        rng_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        b_sz = tok_bf.shape[0]
        enc_ops = {**kernel_ops, "use_tiled_enc_sb": False}
        out_tgt = forward_model(
            target_actor_params,
            actor_cfg,
            tok_bf,
            events_u32=ev_u32,
            event_lens=ev_len,
            desc_bk=desc_bk,
            legal_counts=legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=False,
            kernel_ops=enc_ops,
        )
        out_beh = forward_model(
            behavior_actor_params,
            actor_cfg,
            tok_bf,
            events_u32=ev_u32,
            event_lens=ev_len,
            desc_bk=desc_bk,
            legal_counts=legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=enc_ops,
        )
        assert out_beh.action_logits is not None and out_tgt.b2_wait_logits is not None
        enc_out = out_tgt.encoded
        if enc_out.shape[1] != 39:
            enc_out = enc_out[:, :117, :].reshape(-1, 39, enc_out.shape[-1])[:b_sz]
        k_act, k_eps, k_uni = jax.random.split(rng_key, 3)
        ch_pol, _, _, _ = sample_gumbel_actions_dense_bk(
            k_act, out_beh.action_logits, None, legal_counts, temperature=rollout_temp
        )
        if ood_eps > 0.0:
            lc = jnp.maximum(legal_counts.astype(jnp.int32), 1)
            ch_rand = jnp.floor(
                jax.random.uniform(k_uni, shape=lc.shape, dtype=jnp.float32)
                * lc.astype(jnp.float32)
            ).astype(jnp.int32)
            ch_rand = jnp.minimum(ch_rand, lc - 1)
            do_ood = jax.random.bernoulli(k_eps, p=float(ood_eps), shape=lc.shape)
            chosen_local = jnp.where(do_ood, ch_rand, ch_pol)
        else:
            chosen_local = ch_pol
        return enc_out, out_tgt.b2_wait_logits, chosen_local

    @functools.partial(jax.jit, static_argnames=("apply_ood",))
    def encode_only_fn(
        target_actor_params: ParamsDict,
        tok_u16: jax.Array,
        ev_u32: jax.Array,
        ev_len: jax.Array,
        desc_bk: jax.Array,
        legal_counts: jax.Array,
        rng_key: jax.Array,
        *,
        apply_ood: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        b_sz = tok_bf.shape[0]
        enc_ops = {**kernel_ops, "use_tiled_enc_sb": False}
        out_tgt = forward_model(
            target_actor_params,
            actor_cfg,
            tok_bf,
            events_u32=ev_u32,
            event_lens=ev_len,
            desc_bk=desc_bk,
            legal_counts=legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=False,
            kernel_ops=enc_ops,
        )
        assert out_tgt.action_logits is not None and out_tgt.b2_wait_logits is not None
        enc_out = out_tgt.encoded
        if enc_out.shape[1] != 39:
            enc_out = enc_out[:, :117, :].reshape(-1, 39, enc_out.shape[-1])[:b_sz]
        if apply_ood and ood_eps > 0.0:
            k_act, k_eps, k_uni = jax.random.split(rng_key, 3)
            ch_pol, _, _, _ = sample_gumbel_actions_dense_bk(
                k_act, out_tgt.action_logits, None, legal_counts, temperature=rollout_temp
            )
            lc = jnp.maximum(legal_counts.astype(jnp.int32), 1)
            ch_rand = jnp.floor(
                jax.random.uniform(k_uni, shape=lc.shape, dtype=jnp.float32)
                * lc.astype(jnp.float32)
            ).astype(jnp.int32)
            ch_rand = jnp.minimum(ch_rand, lc - 1)
            do_ood = jax.random.bernoulli(k_eps, p=float(ood_eps), shape=lc.shape)
            chosen_local = jnp.where(do_ood, ch_rand, ch_pol)
        else:
            chosen_local, _, _, _ = sample_gumbel_actions_dense_bk(
                rng_key, out_tgt.action_logits, None, legal_counts, temperature=rollout_temp
            )
        return enc_out, out_tgt.b2_wait_logits, chosen_local

    @jax.jit
    def train_step_jit(
        state: BNetV73TrainState,
        enc_final: jax.Array,
        b2_wait_logits: jax.Array,
        tok_u16: jax.Array,
        b1_u8: jax.Array,
        b2_wait_u32: jax.Array,
        rng_key: jax.Array,
        lr: jax.Array,
        weight_decay: float,
        grad_clip: float,
        ema_decay: float,
    ) -> tuple[BNetV73TrainState, dict[str, jax.Array]]:
        k_w, k_drop = jax.random.split(rng_key, 2)
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        opp_rii, gb, ex, _ = extract_bnet_public_masks(tok_bf)
        tgt_4x37 = b1_u8.astype(jnp.int32)
        row_s = jnp.sum(tgt_4x37, axis=-1)
        col_s = jnp.sum(tgt_4x37, axis=-2)
        b2_mask = unpack_b2_bits(b2_wait_u32)
        wait_tgt = sample_wait_targets_from_mask(k_w, b2_mask, col_sums_37=col_s)
        return bnet_v73_train_step(
            state,
            bnet_cfg,
            enc_final=enc_final,
            target_counts_4x37=tgt_4x37,
            wait_targets=wait_tgt,
            row_sums=row_s,
            col_sums=col_s,
            rng_key=k_drop,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_rii,
            genbutsu_mask=gb,
            exhausted_mask=ex,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            ema_decay=ema_decay,
        )

    @jax.jit
    def val_probe_jit(
        ema_params: ParamsDict,
        enc_final: jax.Array,
        b2_wait_logits: jax.Array,
        tok_u16: jax.Array,
        b1_u8: jax.Array,
        b2_wait_u32: jax.Array,
        rng_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        k_w, k_samp = jax.random.split(rng_key, 2)
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        opp_rii, gb, ex, opp_melds = extract_bnet_public_masks(tok_bf)
        tgt_4x37 = b1_u8.astype(jnp.int32)
        row_s = jnp.sum(tgt_4x37, axis=-1)
        col_s = jnp.sum(tgt_4x37, axis=-2)
        b2_mask = unpack_b2_bits(b2_wait_u32)
        wait_tgt = sample_wait_targets_from_mask(k_w, b2_mask, col_sums_37=col_s)
        _, aux = bnet_v73_loss(
            ema_params,
            bnet_cfg,
            enc_final,
            tgt_4x37,
            wait_tgt,
            row_s,
            col_s,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_rii,
            genbutsu_mask=gb,
            exhausted_mask=ex,
            rng_key=None,
            is_training=False,
        )
        samp = bnet_v73_sample_worlds(
            ema_params,
            bnet_cfg,
            k_samp,
            enc_final,
            row_s,
            col_s,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_rii,
            genbutsu_mask=gb,
            exhausted_mask=ex,
        )
        wait_lp, _ = bnet_v73_wait_log_probs(
            ema_params,
            bnet_cfg,
            enc_final.astype(jnp.bfloat16),
            samp.wait_u,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_rii,
            genbutsu_mask=gb,
            exhausted_mask=ex,
        )
        wait_probs = jnp.where(jnp.isfinite(wait_lp), jnp.exp(wait_lp), jnp.float32(0.0))
        return samp.worlds, wait_probs, b2_mask, opp_rii, opp_melds, aux["bnet_nll_per_tile"]

    return encode_and_act_fn, encode_only_fn, train_step_jit, val_probe_jit


def _collect_mega_batch(
    pool: Any,
    views: list[dict[str, Any]],
    *,
    num_cohorts: int,
    ticks_per_step: int,
    step_fn: Any,
    target_actor_params: ParamsDict,
    behavior_actor_params: ParamsDict | None,
    executor: ThreadPoolExecutor,
    pending: list[Future[Any] | None],
    rng_key: jax.Array,
    cohort_cursor: int,
    apply_ood: bool = False,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    jax.Array,
    int,
]:
    """Collect `ticks_per_step * cohort_batch` live states using double-buffered host stepping."""
    encs, b2s, toks, b1s, b2ws = [], [], [], [], []
    for _ in range(ticks_per_step):
        c = cohort_cursor % num_cohorts
        cohort_cursor += 1
        fut = pending[c]
        if fut is not None:
            fut.result()
            pending[c] = None
        v = views[c]
        tok_u16 = jnp.asarray(v["tok_pub_u16"])
        ev_u32 = jnp.asarray(v["events_u32"])
        ev_len = jnp.asarray(v["event_lens"])
        desc_bk = jnp.asarray(v["desc_bk"])
        lc = jnp.asarray(v["legal_counts"])
        b1_u8 = jnp.asarray(v["b1_cd1_u8"])
        b2_u32 = jnp.asarray(v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2))
        rng_key, k_step = jax.random.split(rng_key)
        if behavior_actor_params is None:
            enc, b2w_l, ch_local = step_fn(
                target_actor_params,
                tok_u16,
                ev_u32,
                ev_len,
                desc_bk,
                lc,
                k_step,
                apply_ood=apply_ood,
            )
        else:
            enc, b2w_l, ch_local = step_fn(
                target_actor_params,
                behavior_actor_params,
                tok_u16,
                ev_u32,
                ev_len,
                desc_bk,
                lc,
                k_step,
            )
        encs.append(enc)
        b2s.append(b2w_l)
        toks.append(tok_u16)
        b1s.append(b1_u8)
        b2ws.append(b2_u32)

        ch_host = np.asarray(jax.device_get(ch_local), dtype=np.int32)
        aid_bk = v["cand_action_id_bk"]
        acts = np.ascontiguousarray(aid_bk[np.arange(ch_host.shape[0]), ch_host], dtype=np.int32)
        pending[c] = executor.submit(pool.step_and_encode, c, acts, True, True, True, False, False)

    batch = (
        jnp.concatenate(encs, axis=0),
        jnp.concatenate(b2s, axis=0),
        jnp.concatenate(toks, axis=0),
        jnp.concatenate(b1s, axis=0),
        jnp.concatenate(b2ws, axis=0),
    )
    return batch, rng_key, cohort_cursor


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end pure-XLA B-Net v7.3 training loop with periodic Gate-2 probes."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    actor_cfg = V72ModelConfig.from_preset(args.actor_arch, is_priv_qcritic=False)
    bnet_cfg = BNetV73Config(
        enc_dim=actor_cfg.width,
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        ffn_dim=int(args.ffn_dim),
        sf_rank=int(args.sf_rank),
        cond_dropout=float(args.cond_dropout),
        lambda_wait=float(args.lambda_wait),
        riichi_loss_weight=float(args.riichi_loss_weight),
    )
    tpu_cfg = detect_tpu_kernel_config(backend=args.kernel_backend)
    _, kernel_ops = make_kernel_ops(tpu_cfg.backend)
    target_actor = load_safetensors_params(args.actor_ckpt, actor_cfg, strict=True)

    league_actors: list[ParamsDict] = [target_actor]
    if args.league_ckpts.strip():
        for raw_p in args.league_ckpts.split(","):
            p = raw_p.strip()
            if p:
                league_actors.append(load_safetensors_params(p, actor_cfg, strict=True))

    state = init_bnet_v73_train_state(bnet_cfg, seed=int(args.seed))
    if args.resume_ckpt.strip():
        loaded_p, _, _ = load_bnet_v73_safetensors(
            args.resume_ckpt.strip(), cfg=bnet_cfg, strict=True
        )
        state = BNetV73TrainState(
            params=loaded_p,
            ema_params=loaded_p,
            adam_m=state.adam_m,
            adam_v=state.adam_v,
            step=state.step,
        )

    cohort_batch = int(args.cohort_batch)
    batch_size = int(args.batch_size)
    ticks_per_step = max(1, (batch_size + cohort_batch - 1) // cohort_batch)
    eff_batch = ticks_per_step * cohort_batch
    total_steps = (
        int(args.max_steps)
        if int(args.max_steps) > 0
        else max(1, math.ceil(int(args.total_states) / eff_batch))
    )

    mext = _import_mahcu_tpu_ext()
    num_cohorts = max(1, int(args.num_cohorts))
    train_pool = mext.MahCuTpuPool(
        args.tables_dir, cohort_batch, num_cohorts, int(args.num_threads), int(args.seed), 0, 16
    )
    val_pool = mext.MahCuTpuPool(
        args.tables_dir, cohort_batch, 1, int(args.num_threads), int(args.val_seed), 0, 16
    )
    for c in range(num_cohorts):
        train_pool.reset_cohort(c, True, True)
    val_pool.reset_cohort(0, True, True)
    train_views = [train_pool.views(c) for c in range(num_cohorts)]
    val_views = [val_pool.views(0)]

    enc_act_fn, enc_only_fn, train_step_jit, val_probe_jit = _make_rollout_and_eval_fns(
        actor_cfg,
        bnet_cfg,
        kernel_ops,
        ood_eps=float(args.ood_eps),
        rollout_temp=float(args.rollout_temp),
    )

    preempt = {"requested": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        preempt["requested"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    rng_key = jax.random.PRNGKey(int(args.seed) ^ 0xB730001)
    best_nll = float("inf")
    last_gate2: dict[str, float] = {}
    cohort_cursor = 0
    val_cursor = 0
    t_start = time.perf_counter()
    pending_train: list[Future[Any] | None] = [None] * num_cohorts
    pending_val: list[Future[Any] | None] = [None]
    val_ticks = max(1, (int(args.val_states) + cohort_batch - 1) // cohort_batch)

    print(
        f"[bnet_v73] params={count_params(state.params):,} eff_batch={eff_batch} "
        f"total_steps={total_steps} league={len(league_actors)} ood_eps={args.ood_eps:.2f}",
        flush=True,
    )

    # WorkPool::parallel_for_dynamic is strictly non-reentrant across concurrent callers:
    # max_workers=1 serializes C++ host steps while still overlapping CPU cohort c with TPU cohort 1-c.
    xprof_dir = str(getattr(args, "profile_xprof_dir", "") or "").strip()
    xprof_active = False
    with ThreadPoolExecutor(max_workers=1) as pool_exec:
        # P1-11 FIX: staggered burn-in & fixed stationary validation bank so best_nll never drifts on turn depth
        for _bi in range(24):
            _, rng_key, val_cursor = _collect_mega_batch(
                val_pool,
                val_views,
                num_cohorts=1,
                ticks_per_step=1,
                step_fn=enc_only_fn,
                target_actor_params=target_actor,
                behavior_actor_params=None,
                executor=pool_exec,
                pending=pending_val,
                rng_key=rng_key,
                cohort_cursor=val_cursor,
            )
        val_bank, rng_key, val_cursor = _collect_mega_batch(
            val_pool,
            val_views,
            num_cohorts=1,
            ticks_per_step=val_ticks,
            step_fn=enc_only_fn,
            target_actor_params=target_actor,
            behavior_actor_params=None,
            executor=pool_exec,
            pending=pending_val,
            rng_key=rng_key,
            cohort_cursor=val_cursor,
        )
        for step in range(1, total_steps + 1):
            if xprof_dir and step == 10 and not xprof_active:
                jax.profiler.start_trace(xprof_dir)
                xprof_active = True
            beh_actor = league_actors[(step - 1) % len(league_actors)]
            # Single-pass Actor encode+act whenever behavior == target (even with ood_eps > 0).
            same_actor = beh_actor is target_actor
            batch, rng_key, cohort_cursor = _collect_mega_batch(
                train_pool,
                train_views,
                num_cohorts=num_cohorts,
                ticks_per_step=ticks_per_step,
                step_fn=enc_only_fn if same_actor else enc_act_fn,
                target_actor_params=target_actor,
                behavior_actor_params=None if same_actor else beh_actor,
                executor=pool_exec,
                pending=pending_train,
                rng_key=rng_key,
                cohort_cursor=cohort_cursor,
                apply_ood=bool(float(args.ood_eps) > 0.0),
            )
            lr_val = cosine_lr_schedule(
                step,
                total_steps=total_steps,
                warmup_steps=int(args.warmup_steps),
                peak_lr=float(args.lr),
                min_lr=float(args.min_lr),
            )
            rng_key, k_tr = jax.random.split(rng_key)
            state, aux = train_step_jit(
                state,
                batch[0],
                batch[1],
                batch[2],
                batch[3],
                batch[4],
                k_tr,
                jnp.float32(lr_val),
                float(args.weight_decay),
                float(args.grad_clip),
                float(args.ema_decay),
            )

            states_seen = step * eff_batch
            do_val = (int(args.val_every) > 0 and step % int(args.val_every) == 0) or (
                step == total_steps
            )
            do_log = (step % max(1, int(args.log_every)) == 0) or do_val or step == 1
            if do_log or do_val:
                aux_h = {k: float(v) for k, v in jax.device_get(aux).items()}
                elapsed = max(1.0e-6, time.perf_counter() - t_start)
                rec: dict[str, Any] = {
                    "step": step,
                    "states_seen": states_seen,
                    "states_per_sec": states_seen / elapsed,
                    "lr": lr_val,
                    **aux_h,
                }
                if do_val:
                    v_batch = val_bank
                    rng_key, k_val = jax.random.split(rng_key)
                    s_w, w_p, b2_m, o_rii, o_mc, val_nll = val_probe_jit(
                        state.ema_params,
                        v_batch[0],
                        v_batch[1],
                        v_batch[2],
                        v_batch[3],
                        v_batch[4],
                        k_val,
                    )
                    last_gate2 = compute_gate2_metrics(
                        sampled_worlds_4x37=np.asarray(jax.device_get(s_w), dtype=np.int32),
                        target_counts_4x37=np.asarray(jax.device_get(v_batch[3]), dtype=np.int32),
                        wait_probs_3x35=np.asarray(jax.device_get(w_p), dtype=np.float32),
                        b2_wait_mask_3x34=np.asarray(jax.device_get(b2_m), dtype=np.float32),
                        opp_riichi_3=np.asarray(jax.device_get(o_rii), dtype=np.bool_),
                        opp_meld_counts_3=np.asarray(jax.device_get(o_mc), dtype=np.int32),
                        nll_per_tile=float(jax.device_get(val_nll)),
                    )
                    rec["val"] = last_gate2
                    if last_gate2["bnet_nll_per_tile"] < best_nll:
                        best_nll = last_gate2["bnet_nll_per_tile"]
                        save_bnet_v73_safetensors(
                            out_dir / "bnet_v73_best.safetensors",
                            state.ema_params,
                            bnet_cfg,
                            raw_riichi_tenpai_rate=last_gate2["raw_riichi_tenpai_rate"],
                            b2_wait_ece=last_gate2["b2_wait_ece"],
                            opp_shanten_emd=last_gate2["opp_shanten_emd"],
                            bnet_nll_per_tile=last_gate2["bnet_nll_per_tile"],
                            extra_metadata={
                                "step": step,
                                "states_seen": states_seen,
                                "actor_ckpt": str(args.actor_ckpt),
                                "ood_eps": args.ood_eps,
                                "git_sha": get_git_sha(),
                            },
                        )
                _append_jsonl(metrics_path, rec, fsync=do_val)
                print(
                    f"[step {step}/{total_steps}] states={states_seen:,} "
                    f"rate={rec['states_per_sec']:,.0f}/s loss={rec['loss']:.4f} "
                    f"tile_nll={rec['bnet_nll_per_tile']:.4f} wait_ce={rec['loss_wait']:.4f}",
                    flush=True,
                )

            do_save = (
                (int(args.save_every) > 0 and step % int(args.save_every) == 0)
                or step == total_steps
                or preempt["requested"]
            )
            if do_save:
                meta_extra = {
                    "step": step,
                    "states_seen": states_seen,
                    "actor_ckpt": str(args.actor_ckpt),
                    "ood_eps": args.ood_eps,
                }
                save_bnet_v73_safetensors(
                    out_dir / "bnet_v73_latest.safetensors",
                    state.ema_params,
                    bnet_cfg,
                    raw_riichi_tenpai_rate=last_gate2.get("raw_riichi_tenpai_rate"),
                    b2_wait_ece=last_gate2.get("b2_wait_ece"),
                    opp_shanten_emd=last_gate2.get("opp_shanten_emd"),
                    bnet_nll_per_tile=last_gate2.get("bnet_nll_per_tile"),
                    extra_metadata=meta_extra,
                )
                if int(args.save_every) > 0 and step % int(args.save_every) == 0:
                    save_bnet_v73_safetensors(
                        out_dir / f"bnet_v73_step{step}.safetensors",
                        state.ema_params,
                        bnet_cfg,
                        raw_riichi_tenpai_rate=last_gate2.get("raw_riichi_tenpai_rate"),
                        b2_wait_ece=last_gate2.get("b2_wait_ece"),
                        opp_shanten_emd=last_gate2.get("opp_shanten_emd"),
                        bnet_nll_per_tile=last_gate2.get("bnet_nll_per_tile"),
                        extra_metadata=meta_extra,
                    )
            if xprof_active and (step == 28 or step == total_steps or preempt["requested"]):
                jax.block_until_ready(state.step)
                jax.profiler.stop_trace()
                xprof_active = False
            if preempt["requested"]:
                break

        if xprof_active:
            jax.block_until_ready(state.step)
            jax.profiler.stop_trace()
            xprof_active = False

        for fut in pending_train + pending_val:
            if fut is not None:
                fut.result()

    return {"best_nll": best_nll, "last_gate2": last_gate2, "not_tenpai_id": BNET_NOT_TENPAI}


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
