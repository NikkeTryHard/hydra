"""Train and verify the 25D Markov 24-Perm H3GRP2 V_GRP Model from Live MahCu Hanchans.

Collects real hanchan `(kyoku_start_state -> final_hanchan_24perm_rank)` trajectories from
`MahCuTpuPool` driven by a v7.2 Actor checkpoint (or random/actor exploration mix for full
East/South/West/Oorasu/tobi score-state coverage), splits strictly by `hanchan_id` (zero
leakage), trains `H3GRP2` via `h3grp2_train_step` (AdamW + cosine LR + EMA + best-val-NLL
checkpointing), benchmarks against the smooth Plackett-Luce baseline (NLL, Brier, ECE), and
saves & verifies the exact `91,772`-byte `H3GRP2` binary (`load_h3grp2_bin` + `H3GrpOracle`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig, detect_tpu_kernel_config, payoff_vector
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import forward_model
from hydra3_tpu.rl_loss import H3GrpOracle, sample_gumbel_actions_dense_bk
from hydra3_tpu.safetensors_io import load_safetensors_params
from hydra3_tpu.vgrp_h3grp2 import (
    H3GRP2_BIN_BYTES,
    H3GRP2_IN_DIM,
    H3GRP2_OUT_DIM,
    H3GRP2_PARAM_COUNT,
    H3Grp2Params,
    H3Grp2TrainState,
    h3grp2_featurize,
    h3grp2_logits,
    h3grp2_plackett_luce_probs24,
    h3grp2_predict,
    h3grp2_train_step,
    init_h3grp2_state,
    init_wind_from_dealer,
    load_h3grp2_bin,
    perms24_to_marginals4x4,
    ranks4_to_perm_index,
    save_h3grp2_bin,
    save_h3grp2_safetensors,
)
from jax import lax

SCORE_UNIT_PTS: float = 100.0


@dataclass(frozen=True)
class KyokuDataset:
    """Complete hanchan kyoku-start dataset with strict `hanchan_id` grouping."""

    x_cur: np.ndarray  # [N, 25] f32
    x_next: np.ndarray  # [N, 25] f32
    is_last_kyoku: np.ndarray  # [N] bool
    term_perm: np.ndarray  # [N] i32 in 0..23
    hanchan_id: np.ndarray  # [N] i32
    grand_kyoku: np.ndarray  # [N] i32
    honba: np.ndarray  # [N] i32
    kyotaku: np.ndarray  # [N] i32
    scores_pts: np.ndarray  # [N, 4] f32
    init_wind: np.ndarray  # [N, 4] i32
    n_hanchans: int
    n_west_hanchans: int
    n_oorasu_states: int
    n_low_score_states: int

    def subset(self, indices: np.ndarray) -> KyokuDataset:
        idx = np.asarray(indices, dtype=np.int64)
        h_ids = self.hanchan_id[idx]
        gk = self.grand_kyoku[idx]
        sc = self.scores_pts[idx]
        uniq_h = int(np.unique(h_ids).size)
        west_h = int(np.unique(h_ids[gk >= 8]).size) if idx.size > 0 else 0
        return KyokuDataset(
            x_cur=self.x_cur[idx],
            x_next=self.x_next[idx],
            is_last_kyoku=self.is_last_kyoku[idx],
            term_perm=self.term_perm[idx],
            hanchan_id=h_ids,
            grand_kyoku=gk,
            honba=self.honba[idx],
            kyotaku=self.kyotaku[idx],
            scores_pts=sc,
            init_wind=self.init_wind[idx],
            n_hanchans=uniq_h,
            n_west_hanchans=west_h,
            n_oorasu_states=int(np.sum(gk >= 7)),
            n_low_score_states=int(np.sum(np.min(sc, axis=-1) < 5000.0)) if idx.size > 0 else 0,
        )

    def save_npz(self, path: str | Path) -> None:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dst,
            x_cur=self.x_cur,
            x_next=self.x_next,
            is_last_kyoku=self.is_last_kyoku,
            term_perm=self.term_perm,
            hanchan_id=self.hanchan_id,
            grand_kyoku=self.grand_kyoku,
            honba=self.honba,
            kyotaku=self.kyotaku,
            scores_pts=self.scores_pts,
            init_wind=self.init_wind,
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> KyokuDataset:
        d = np.load(str(path))
        h_ids = np.asarray(d["hanchan_id"], dtype=np.int32)
        gk = np.asarray(d["grand_kyoku"], dtype=np.int32)
        sc = np.asarray(d["scores_pts"], dtype=np.float32)
        return cls(
            x_cur=np.asarray(d["x_cur"], dtype=np.float32),
            x_next=np.asarray(d["x_next"], dtype=np.float32),
            is_last_kyoku=np.asarray(d["is_last_kyoku"], dtype=np.bool_),
            term_perm=np.asarray(d["term_perm"], dtype=np.int32),
            hanchan_id=h_ids,
            grand_kyoku=gk,
            honba=np.asarray(d["honba"], dtype=np.int32),
            kyotaku=np.asarray(d["kyotaku"], dtype=np.int32),
            scores_pts=sc,
            init_wind=np.asarray(d["init_wind"], dtype=np.int32),
            n_hanchans=int(np.unique(h_ids).size),
            n_west_hanchans=int(np.unique(h_ids[gk >= 8]).size) if h_ids.size > 0 else 0,
            n_oorasu_states=int(np.sum(gk >= 7)),
            n_low_score_states=int(np.sum(np.min(sc, axis=-1) < 5000.0)) if sc.size > 0 else 0,
        )


def cosine_lr_schedule(
    step: int, *, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr`."""
    if 0 < step <= warmup_steps:
        return float(peak_lr) * (float(step) / float(warmup_steps))
    denom = max(1, int(total_steps) - int(warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def split_by_hanchan_id(
    ds: KyokuDataset, *, val_frac: float = 0.10, seed: int = 72000
) -> tuple[KyokuDataset, KyokuDataset]:
    """Split dataset strictly by `hanchan_id` with zero hanchan leakage."""
    uniq = np.unique(ds.hanchan_id)
    if uniq.size < 2:
        raise ValueError(f"Need at least 2 completed hanchans to split train/val, got {uniq.size}")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(uniq)
    n_val = max(1, min(int(uniq.size) - 1, round(float(uniq.size) * float(val_frac))))
    val_ids = {int(x) for x in perm[:n_val]}
    train_ids = {int(x) for x in perm[n_val:]}
    assert train_ids.isdisjoint(val_ids), "Train/val hanchan_id leakage detected!"
    is_val = np.isin(ds.hanchan_id, np.fromiter(val_ids, dtype=np.int32))
    return ds.subset(np.flatnonzero(~is_val)), ds.subset(np.flatnonzero(is_val))


def evaluate_probs24(
    probs24: np.ndarray,
    true_perm: np.ndarray,
    *,
    ece_bins: int = 10,
) -> dict[str, float]:
    """Compute proper scoring metrics (`nll_24perm`, `brier_marg`, `ece_marg`, `rank1/4_acc`)."""
    p24 = np.clip(np.asarray(probs24, dtype=np.float64), 1.0e-12, 1.0)
    p24 = p24 / np.sum(p24, axis=-1, keepdims=True)
    tp = np.asarray(true_perm, dtype=np.int64).reshape(-1)
    n = int(tp.shape[0])
    if n == 0:
        return {
            "nll_24perm": float("nan"),
            "brier_marg": float("nan"),
            "ece_marg": float("nan"),
            "rank1_acc": float("nan"),
            "rank4_acc": float("nan"),
        }
    ar = np.arange(n, dtype=np.int64)
    nll = float(-np.mean(np.log(p24[ar, tp])))

    pred_m = np.asarray(perms24_to_marginals4x4(jnp.asarray(p24, jnp.float32)), dtype=np.float64)
    true_oh = np.zeros((n, H3GRP2_OUT_DIM), dtype=np.float32)
    true_oh[ar, tp] = 1.0
    true_m = np.asarray(perms24_to_marginals4x4(jnp.asarray(true_oh)), dtype=np.float64)
    brier = float(np.mean(np.square(pred_m - true_m)))

    p_flat = pred_m.reshape(-1)
    y_flat = true_m.reshape(-1)
    edges = np.linspace(0.0, 1.0, int(ece_bins) + 1)
    ece = 0.0
    n_tot = max(1, int(p_flat.size))
    for bi in range(int(ece_bins)):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = (p_flat >= lo) & (p_flat <= hi if bi == int(ece_bins) - 1 else p_flat < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n_tot) * abs(
                float(np.mean(p_flat[in_bin])) - float(np.mean(y_flat[in_bin]))
            )

    rank1_acc = float(
        np.mean(np.argmax(pred_m[:, :, 0], axis=-1) == np.argmax(true_m[:, :, 0], axis=-1))
    )
    rank4_acc = float(
        np.mean(np.argmax(pred_m[:, :, 3], axis=-1) == np.argmax(true_m[:, :, 3], axis=-1))
    )
    return {
        "nll_24perm": nll,
        "brier_marg": brier,
        "ece_marg": float(ece),
        "rank1_acc": rank1_acc,
        "rank4_acc": rank4_acc,
    }


def _import_mahcu_tpu_ext() -> Any:
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Compiled `_mahcu_tpu_ext` is required for MahCuTpuPool collection (`pixi run test-tpu-host`)."
        ) from exc
    return mext


def _make_actor_step_fn(
    actor_cfg: V72ModelConfig,
    kernel_ops: dict[str, Any],
    *,
    ood_eps: float,
    rollout_temp: float,
) -> Any:
    @jax.jit
    def _act_fn(
        actor_inf: Any,
        tok_u16: jax.Array,
        ev_u32: jax.Array,
        ev_len: jax.Array,
        desc_bk: jax.Array,
        legal_counts: jax.Array,
        rng_key: jax.Array,
    ) -> jax.Array:
        out = forward_model(
            eval_infer_params_to_dict(actor_inf),
            actor_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            events_u32=ev_u32,
            event_lens=ev_len,
            desc_bk=desc_bk,
            legal_counts=legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=kernel_ops,
        )
        assert out.action_logits is not None
        k_pol, k_eps, k_uni = jax.random.split(rng_key, 3)
        if rollout_temp <= 1.0e-4:
            valid = jnp.arange(32, dtype=jnp.int32)[None, :] < legal_counts[:, None]
            ch_pol = jnp.argmax(
                jnp.where(valid, out.action_logits.astype(jnp.float32), -1.0e30), axis=-1
            ).astype(jnp.int32)
        else:
            ch_pol, _, _, _ = sample_gumbel_actions_dense_bk(
                k_pol, out.action_logits, None, legal_counts, temperature=float(rollout_temp)
            )
        if ood_eps > 0.0:
            lc = jnp.maximum(legal_counts.astype(jnp.int32), 1)
            ch_rand = jnp.minimum(
                jnp.floor(
                    jax.random.uniform(k_uni, shape=lc.shape, dtype=jnp.float32)
                    * lc.astype(jnp.float32)
                ).astype(jnp.int32),
                lc - 1,
            )
            do_ood = jax.random.bernoulli(k_eps, p=float(ood_eps), shape=lc.shape)
            return jnp.where(do_ood, ch_rand, ch_pol)
        return ch_pol

    return _act_fn


def _snapshot_kyoku_start(view: dict[str, Any], g: int) -> tuple[int, int, int, np.ndarray, int]:
    rk = int(view["round_key"][g])
    gk = rk >> 8
    hb = rk & 0xFF
    ky = int(view["kyotaku"][g])
    sc_pts = np.asarray(view["scores4"][g], dtype=np.float32) * SCORE_UNIT_PTS
    init_d = int(view["init_dealer"][g]) & 3
    return gk, hb, ky, sc_pts, init_d


def collect_hanchan_dataset(
    *,
    tables_dir: str,
    target_hanchans: int,
    cohort_batch: int,
    num_cohorts: int,
    num_threads: int,
    seed: int,
    actor_ckpts: list[str],
    actor_arch: str,
    ood_eps: float,
    rollout_temp: float,
    random_hanchan_frac: float,
    kernel_backend: str,
    max_ticks: int = 0,
) -> KyokuDataset:
    """Collect real hanchan kyoku-start trajectories from `MahCuTpuPool`."""
    mext = _import_mahcu_tpu_ext()
    n_c = max(1, int(num_cohorts))
    b_c = max(1, int(cohort_batch))
    n_thr = int(num_threads) if int(num_threads) > 0 else max(2, min(32, os.cpu_count() or 8))

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    tpu_cfg = detect_tpu_kernel_config("xla" if is_cpu else kernel_backend)  # type: ignore[arg-type]
    _, rkops = make_kernel_ops("xla" if is_cpu else tpu_cfg.backend)

    actor_infs: list[Any] = []
    act_step_fn: Any = None
    if actor_ckpts:
        actor_cfg = V72ModelConfig.from_preset(actor_arch, is_priv_qcritic=False)
        for ckpt in actor_ckpts:
            p = jax.device_put(load_safetensors_params(ckpt, actor_cfg, strict=True), sh)
            actor_infs.append(pack_eval_infer_params(p, actor_cfg, None))
        act_step_fn = _make_actor_step_fn(
            actor_cfg, rkops, ood_eps=float(ood_eps), rollout_temp=float(rollout_temp)
        )

    pool = mext.MahCuTpuPool(str(tables_dir), b_c, n_c, n_thr, int(seed), 0, 16)
    for c in range(n_c):
        pool.reset_cohort(c, False, True)
    views = [pool.views(c) for c in range(n_c)]

    lane_bufs: list[list[list[tuple[int, int, int, np.ndarray, int]]]] = [
        [[_snapshot_kyoku_start(views[c], g)] for g in range(b_c)] for c in range(n_c)
    ]

    gk_list: list[int] = []
    hb_list: list[int] = []
    ky_list: list[int] = []
    sc_list: list[np.ndarray] = []
    iw_list: list[np.ndarray] = []
    next_gk_list: list[int] = []
    next_hb_list: list[int] = []
    next_ky_list: list[int] = []
    next_sc_list: list[np.ndarray] = []
    last_list: list[bool] = []
    perm_list: list[int] = []
    hid_list: list[int] = []

    hanchans_done = 0
    west_hanchans = 0
    tick = 0
    eff_max_ticks = int(max_ticks) if int(max_ticks) > 0 else max(2000, int(target_hanchans) * 60)
    rng_np = np.random.default_rng(int(seed) ^ 0x48334752)
    rng_key = jax.random.PRNGKey(int(seed) ^ 0x52503201)
    pending: list[Future[Any] | None] = [None] * n_c
    t0 = time.perf_counter()

    # P0-01: default random_hanchan_frac=0.0 executes strictly zero random lanes when an Actor is loaded.
    rand_frac = max(0.0, min(1.0, float(random_hanchan_frac)))
    rand_target = round(float(target_hanchans) * rand_frac) if rand_frac > 0.0 else 0
    use_actor_now = bool(actor_infs)
    random_ticks = 0

    # Single worker serializes C++ MahCuTpuPool WorkPool::parallel_for_dynamic while overlapping
    # cohort c stepping on CPU with cohort (1-c) inference on TPU.
    with ThreadPoolExecutor(max_workers=1) as ex:
        while hanchans_done < int(target_hanchans) and tick < eff_max_ticks:
            c = tick % n_c
            tick += 1
            fut = pending[c]
            if fut is not None:
                fut.result()
                pending[c] = None

                v = views[c]
                td_arr = np.asarray(v["term_done"], dtype=np.uint8)
                kd_arr = np.asarray(v["kyoku_done"], dtype=np.uint8)
                tr_arr = np.asarray(v["term_rank4"], dtype=np.int8)

                for g in np.flatnonzero((td_arr != 0) | (kd_arr != 0)):
                    gi = int(g)
                    if td_arr[gi] != 0:
                        traj = lane_bufs[c][gi]
                        if traj and hanchans_done < int(target_hanchans):
                            init_d = traj[0][4]
                            iw_np = np.asarray(init_wind_from_dealer(init_d), dtype=np.int32)
                            perm_idx = int(
                                ranks4_to_perm_index(tr_arr[gi].astype(np.int32), init_wind=iw_np)
                            )
                            hid = hanchans_done
                            hanchans_done += 1
                            if any(st[0] >= 8 for st in traj):
                                west_hanchans += 1
                            n_k = len(traj)
                            for ki, (gk_i, hb_i, ky_i, sc_i, _) in enumerate(traj):
                                nxt = traj[ki + 1] if ki + 1 < n_k else traj[ki]
                                gk_list.append(gk_i)
                                hb_list.append(hb_i)
                                ky_list.append(ky_i)
                                sc_list.append(sc_i)
                                iw_list.append(iw_np)
                                next_gk_list.append(nxt[0])
                                next_hb_list.append(nxt[1])
                                next_ky_list.append(nxt[2])
                                next_sc_list.append(nxt[3])
                                last_list.append(ki == n_k - 1)
                                perm_list.append(perm_idx)
                                hid_list.append(hid)
                        lane_bufs[c][gi] = [_snapshot_kyoku_start(v, gi)]
                    else:
                        lane_bufs[c][gi].append(_snapshot_kyoku_start(v, gi))

                if hanchans_done >= int(target_hanchans):
                    break

            v = views[c]
            lc_np = np.maximum(np.asarray(v["legal_counts"], dtype=np.int32), 1)
            aid_bk = np.asarray(v["cand_action_id_bk"], dtype=np.int32)
            force_rand = (not use_actor_now) or (rand_target > 0 and hanchans_done < rand_target)
            if force_rand:
                random_ticks += 1
                ch_local = (rng_np.random(b_c) * lc_np).astype(np.int32)
                ch_local = np.minimum(ch_local, lc_np - 1)
            else:
                actor_inf = actor_infs[(tick - 1) % len(actor_infs)]
                rng_key, k_step = jax.random.split(rng_key)
                ch_dev = act_step_fn(
                    actor_inf,
                    jax.device_put(np.asarray(v["tok_pub_u16"]), sh),
                    jax.device_put(np.asarray(v["events_u32"]), sh),
                    jax.device_put(np.asarray(v["event_lens"], dtype=np.int32), sh),
                    jax.device_put(np.asarray(v["desc_bk"]), sh),
                    jax.device_put(lc_np, sh),
                    k_step,
                )
                ch_local = np.asarray(jax.device_get(ch_dev), dtype=np.int32)
            acts = np.ascontiguousarray(aid_bk[np.arange(b_c), ch_local], dtype=np.int32)
            pending[c] = ex.submit(pool.step_and_encode, c, acts, False, True, True, False, False)

        for fut in pending:
            if fut is not None:
                fut.result()

    if use_actor_now and rand_frac == 0.0 and random_ticks != 0:
        raise RuntimeError(
            f"P0-01 invariant violated: random_hanchan_frac=0.0 executed {random_ticks} random ticks."
        )

    if not gk_list:
        raise RuntimeError(
            f"Collected 0 completed hanchans in {tick} ticks (increase --max-ticks or --cohort-batch)."
        )

    gk_arr = np.asarray(gk_list, dtype=np.int32)
    hb_arr = np.asarray(hb_list, dtype=np.int32)
    ky_arr = np.asarray(ky_list, dtype=np.int32)
    sc_arr = np.stack(sc_list, axis=0).astype(np.float32)
    iw_arr = np.stack(iw_list, axis=0).astype(np.int32)
    ngk_arr = np.asarray(next_gk_list, dtype=np.int32)
    nhb_arr = np.asarray(next_hb_list, dtype=np.int32)
    nky_arr = np.asarray(next_ky_list, dtype=np.int32)
    nsc_arr = np.stack(next_sc_list, axis=0).astype(np.float32)

    x_cur = np.asarray(
        h3grp2_featurize(gk_arr, hb_arr, ky_arr, sc_arr, init_wind=iw_arr), dtype=np.float32
    )
    x_next = np.asarray(
        h3grp2_featurize(ngk_arr, nhb_arr, nky_arr, nsc_arr, init_wind=iw_arr), dtype=np.float32
    )
    elapsed = max(1.0e-6, time.perf_counter() - t0)
    print(
        f"[train_h3grp2] collected hanchans={hanchans_done} kyoku_states={gk_arr.shape[0]} "
        f"west_hanchans={west_hanchans} oorasu_states={int(np.sum(gk_arr >= 7))} "
        f"low_sc_states={int(np.sum(np.min(sc_arr, axis=-1) < 5000.0))} "
        f"({hanchans_done / elapsed:.1f} hanchan/s)",
        flush=True,
    )
    return KyokuDataset(
        x_cur=x_cur,
        x_next=x_next,
        is_last_kyoku=np.asarray(last_list, dtype=np.bool_),
        term_perm=np.asarray(perm_list, dtype=np.int32),
        hanchan_id=np.asarray(hid_list, dtype=np.int32),
        grand_kyoku=gk_arr,
        honba=hb_arr,
        kyotaku=ky_arr,
        scores_pts=sc_arr,
        init_wind=iw_arr,
        n_hanchans=hanchans_done,
        n_west_hanchans=west_hanchans,
        n_oorasu_states=int(np.sum(gk_arr >= 7)),
        n_low_score_states=int(np.sum(np.min(sc_arr, axis=-1) < 5000.0)),
    )


@jax.jit
def _h3grp2_probs24_jit(p: H3Grp2Params, xb: jax.Array) -> jax.Array:
    return jax.nn.softmax(h3grp2_logits(p, xb), axis=-1)


def _predict_probs24_batched(
    params: H3Grp2Params, x25: np.ndarray, batch_size: int = 8192
) -> np.ndarray:
    out_chunks: list[np.ndarray] = []
    n = int(x25.shape[0])
    for off in range(0, n, batch_size):
        out_chunks.append(
            np.asarray(
                jax.device_get(
                    _h3grp2_probs24_jit(params, jnp.asarray(x25[off : off + batch_size]))
                )
            )
        )
    return (
        np.concatenate(out_chunks, axis=0)
        if out_chunks
        else np.zeros((0, H3GRP2_OUT_DIM), dtype=np.float32)
    )


def train_h3grp2_model(
    train_ds: KyokuDataset,
    val_ds: KyokuDataset,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    min_lr: float,
    warmup_frac: float,
    weight_decay: float,
    ema_decay: float,
    grad_clip: float,
    loss_mode: str,
    td_weight: float,
    term_weight: float,
    eval_every: int,
    seed: int,
) -> tuple[H3Grp2Params, dict[str, Any]]:
    """Train H3GRP2 via `h3grp2_train_step` with AdamW + cosine LR and best-val-NLL selection."""
    state: H3Grp2TrainState = init_h3grp2_state(seed=int(seed))
    n_tr = int(train_ds.x_cur.shape[0])
    bsz = max(1, min(int(batch_size), n_tr))
    steps_per_epoch = max(1, (n_tr + bsz - 1) // bsz)
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = round(float(warmup_frac) * total_steps)

    pl_val_p24 = np.asarray(
        h3grp2_plackett_luce_probs24(
            val_ds.grand_kyoku, val_ds.scores_pts, init_wind=val_ds.init_wind
        ),
        dtype=np.float32,
    )
    pl_metrics = evaluate_probs24(pl_val_p24, val_ds.term_perm)
    print(
        "[train_h3grp2] baseline Plackett-Luce val: "
        f"nll={pl_metrics['nll_24perm']:.5f} brier={pl_metrics['brier_marg']:.5f} "
        f"ece={pl_metrics['ece_marg']:.5f} r1={100.0 * pl_metrics['rank1_acc']:.1f}% "
        f"r4={100.0 * pl_metrics['rank4_acc']:.1f}%",
        flush=True,
    )

    @jax.jit
    def _step_jit(
        st: H3Grp2TrainState,
        x_cur: jax.Array,
        x_next: jax.Array,
        is_term: jax.Array,
        term_perm: jax.Array,
        valid_mask: jax.Array,
        lr_val: jax.Array,
    ) -> tuple[H3Grp2TrainState, dict[str, jax.Array]]:
        return h3grp2_train_step(
            st,
            x_cur=x_cur,
            x_next=x_next,
            is_terminal=is_term,
            term_perm_idx=term_perm,
            valid_mask=valid_mask,
            lr=lr_val,  # type: ignore[arg-type]
            weight_decay=float(weight_decay),
            ema_decay=float(ema_decay),
            td_weight=float(td_weight),
            term_weight=float(term_weight),
            grad_clip=float(grad_clip),
        )

    rng = np.random.default_rng(int(seed) ^ 0x9933AA11)
    best_val_nll = float("inf")
    best_params: H3Grp2Params = state.ema_params
    best_metrics: dict[str, float] = {}
    best_epoch = 0
    best_source = "ema"
    g_step = 0

    for ep in range(1, int(epochs) + 1):
        perm = rng.permutation(n_tr)
        ep_loss_sum = 0.0
        ep_steps = 0
        for off in range(0, n_tr, bsz):
            sl = perm[off : off + bsz]
            take = int(sl.size)
            if take == bsz:
                xc_b = train_ds.x_cur[sl]
                xn_b = train_ds.x_next[sl]
                lk_b = train_ds.is_last_kyoku[sl]
                tp_b = train_ds.term_perm[sl]
                vm_b = np.ones((bsz,), dtype=np.bool_)
            else:
                xc_b = np.zeros((bsz, H3GRP2_IN_DIM), dtype=np.float32)
                xn_b = np.zeros((bsz, H3GRP2_IN_DIM), dtype=np.float32)
                lk_b = np.zeros((bsz,), dtype=np.bool_)
                tp_b = np.zeros((bsz,), dtype=np.int32)
                vm_b = np.zeros((bsz,), dtype=np.bool_)
                xc_b[:take] = train_ds.x_cur[sl]
                xn_b[:take] = train_ds.x_next[sl]
                lk_b[:take] = train_ds.is_last_kyoku[sl]
                tp_b[:take] = train_ds.term_perm[sl]
                vm_b[:take] = True

            if loss_mode == "mc":
                it_b = np.ones((bsz,), dtype=np.bool_)
            elif loss_mode == "td0":
                it_b = lk_b
            else:
                # hybrid: half MC terminal targets, half 1-step Markov Bellman TD(0) targets.
                it_b = lk_b | (rng.random(bsz) < 0.5)

            g_step += 1
            lr_val = cosine_lr_schedule(
                g_step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                peak_lr=float(lr),
                min_lr=float(min_lr),
            )
            state, aux = _step_jit(
                state,
                jnp.asarray(xc_b),
                jnp.asarray(xn_b),
                jnp.asarray(it_b),
                jnp.asarray(tp_b),
                jnp.asarray(vm_b),
                jnp.float32(lr_val),
            )
            ep_loss_sum += float(jax.device_get(aux["loss"]))
            ep_steps += 1

        do_eval = (ep % max(1, int(eval_every)) == 0) or (ep in (1, int(epochs)))
        if do_eval:
            raw_m = evaluate_probs24(
                _predict_probs24_batched(state.params, val_ds.x_cur), val_ds.term_perm
            )
            ema_m = evaluate_probs24(
                _predict_probs24_batched(state.ema_params, val_ds.x_cur), val_ds.term_perm
            )
            cand_m, cand_p, cand_src = (
                (ema_m, state.ema_params, "ema")
                if ema_m["nll_24perm"] <= raw_m["nll_24perm"]
                else (raw_m, state.params, "raw")
            )
            improved = cand_m["nll_24perm"] < best_val_nll
            if improved:
                best_val_nll = cand_m["nll_24perm"]
                best_params = jax.tree.map(lambda a: jnp.array(a, copy=True), cand_p)
                best_metrics = dict(cand_m)
                best_epoch = ep
                best_source = cand_src
            print(
                f"[train_h3grp2] ep={ep:03d}/{epochs} train_loss={ep_loss_sum / max(1, ep_steps):.5f} "
                f"val_nll({cand_src})={cand_m['nll_24perm']:.5f} (vs PL {cand_m['nll_24perm'] - pl_metrics['nll_24perm']:+.5f}) "
                f"brier={cand_m['brier_marg']:.5f} ece={cand_m['ece_marg']:.5f}"
                + (" *BEST*" if improved else ""),
                flush=True,
            )

    report = {
        "best_epoch": int(best_epoch),
        "best_source": best_source,
        "train_hanchans": int(train_ds.n_hanchans),
        "train_states": int(train_ds.x_cur.shape[0]),
        "val_hanchans": int(val_ds.n_hanchans),
        "val_states": int(val_ds.x_cur.shape[0]),
        "val_h3grp2": best_metrics,
        "val_plackett_luce": pl_metrics,
        "delta_nll_vs_pl": float(best_metrics["nll_24perm"] - pl_metrics["nll_24perm"]),
        "delta_brier_vs_pl": float(best_metrics["brier_marg"] - pl_metrics["brier_marg"]),
        "delta_ece_vs_pl": float(best_metrics["ece_marg"] - pl_metrics["ece_marg"]),
        "param_count": int(H3GRP2_PARAM_COUNT),
        "binary_bytes": int(H3GRP2_BIN_BYTES),
    }
    return best_params, report


def verify_saved_h3grp2(
    out_path: Path,
    expected_params: H3Grp2Params,
    val_ds: KyokuDataset,
    *,
    enforce_physics_gate: bool = True,
) -> dict[str, Any]:
    """Verify exact 91,772B reload via `load_h3grp2_bin`, C++ `H3Grp2Mlp`, `H3GrpOracle`, and physics gate."""
    reloaded = load_h3grp2_bin(out_path)
    for name, a, b in zip(H3Grp2Params._fields, expected_params, reloaded):
        if not np.array_equal(np.asarray(a), np.asarray(b)):
            raise AssertionError(f"H3GRP2 reload mismatch on tensor {name!r} in {out_path}")

    n_probe = min(16, int(val_ds.x_cur.shape[0]))
    p24_j, marg_j, util_j = h3grp2_predict(
        reloaded,
        val_ds.grand_kyoku[:n_probe],
        val_ds.honba[:n_probe],
        val_ds.kyotaku[:n_probe],
        val_ds.scores_pts[:n_probe],
        init_wind=val_ds.init_wind[:n_probe],
    )
    p24_np = np.asarray(p24_j, dtype=np.float32)
    marg_np = np.asarray(marg_j, dtype=np.float32)
    util_np = np.asarray(util_j, dtype=np.float32)
    assert (
        np.all(np.isfinite(p24_np))
        and np.all(np.isfinite(marg_np))
        and np.all(np.isfinite(util_np))
    )
    assert float(np.max(np.abs(marg_np.sum(axis=-1) - 1.0))) < 1.0e-5
    assert float(np.max(np.abs(marg_np.sum(axis=-2) - 1.0))) < 1.0e-5

    # Verify Layer-0 deterministic tobi handling in Python h3grp2_predict.
    _, tobi_m, _ = h3grp2_predict(
        reloaded,
        4,
        0,
        0,
        np.array([42000.0, 31000.0, 29000.0, -2000.0], dtype=np.float32),
        init_wind=np.array([0, 1, 2, 3], dtype=np.int32),
    )
    assert np.allclose(np.asarray(tobi_m), np.eye(4, dtype=np.float32), atol=1.0e-6)

    cpp_max_diff: float | None = None
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

        if hasattr(mext, "H3Grp2Mlp"):
            cpp_m = mext.H3Grp2Mlp()
            cpp_m.load_file(str(out_path))
            assert bool(cpp_m.is_loaded), "C++ H3Grp2Mlp failed to load binary"
            max_d = 0.0
            for i in range(n_probe):
                res = cpp_m.eval_mlp_only(
                    np.rint(val_ds.scores_pts[i]).astype(np.int32),
                    val_ds.init_wind[i].astype(np.uint8),
                    int(val_ds.grand_kyoku[i]),
                    int(val_ds.honba[i]),
                    int(val_ds.kyotaku[i]),
                )
                cpp_p = np.asarray(res["probs"], dtype=np.float32)
                max_d = max(max_d, float(np.max(np.abs(cpp_p - marg_np[i]))))
            if max_d >= 1.0e-4:
                raise AssertionError(f"C++ vs JAX H3GRP2 max marginal diff {max_d:.3e} >= 1e-4")
            cpp_max_diff = max_d
    except ImportError:
        pass

    oracle = H3GrpOracle(out_path)
    if not oracle.has_neural_model:
        raise AssertionError(f"H3GrpOracle({out_path}) reported has_neural_model=False")
    init_dealers = np.argmin(val_ds.init_wind[:n_probe], axis=-1).astype(np.int32)
    oracle_m = oracle.predict_marginals_batch(
        val_ds.scores_pts[:n_probe],
        val_ds.grand_kyoku[:n_probe],
        val_ds.honba[:n_probe],
        val_ds.kyotaku[:n_probe],
        init_dealers,
    )
    oracle_max_diff = float(np.max(np.abs(np.asarray(oracle_m, dtype=np.float32) - marg_np)))
    if oracle_max_diff >= 1.0e-4:
        raise AssertionError(
            f"H3GrpOracle vs h3grp2_predict max marginal diff {oracle_max_diff:.3e} >= 1e-4"
        )

    # P0-01 Physics Sanity Gate: catch S4/W4 dealer inversion or kamicha tie-break poisoning.
    # With init_dealer=0 (init_wind=[0,1,2,3]), current dealer is (0 + gk) % 4:
    # seat 0 in East-1 (gk=0) and seat 3 in South-4 (gk=7) & West-4 (gk=11).
    probe_scores = np.array(
        [
            [25000.0, 25000.0, 25000.0, 25000.0],
            [25000.0, 25000.0, 25000.0, 25000.0],
            [25000.0, 25000.0, 25000.0, 25000.0],
            [20000.0, 20000.0, 25000.0, 35000.0],
        ],
        dtype=np.float32,
    )
    probe_gks = np.array([0, 7, 11, 7], dtype=np.int32)
    probe_zeros = np.zeros(4, dtype=np.int32)
    probe_m = np.asarray(
        oracle.predict_marginals_batch(
            probe_scores, probe_gks, probe_zeros, probe_zeros, probe_zeros
        ),
        dtype=np.float64,
    )
    u_arena_vec = np.asarray(payoff_vector("arena"), dtype=np.float64)
    probe_u = probe_m @ u_arena_vec

    e1_max_p1_err = float(np.max(np.abs(probe_m[0, :, 0] - 0.25)))
    e1_max_p4_err = float(np.max(np.abs(probe_m[0, :, 3] - 0.25)))
    chk_e1 = (e1_max_p1_err < 0.03) and (e1_max_p4_err < 0.03)

    s4_p1_d, s4_p1_s1 = float(probe_m[1, 3, 0]), float(probe_m[1, 1, 0])
    s4_u_d, s4_u_s1 = float(probe_u[1, 3]), float(probe_u[1, 1])
    chk_s4_eq = (s4_p1_d > s4_p1_s1) and (s4_u_d > s4_u_s1)

    w4_p1_d = float(probe_m[2, 3, 0])
    w4_u_d, w4_u_s1 = float(probe_u[2, 3]), float(probe_u[2, 1])
    chk_w4_eq = (w4_p1_d > 0.35) and (w4_u_d > w4_u_s1)

    s4_tie_u0, s4_tie_u1 = float(probe_u[3, 0]), float(probe_u[3, 1])
    chk_s4_tie = s4_tie_u0 > s4_tie_u1

    physics_lines = [
        (
            f"[train_h3grp2][physics] (a) East-1 25k all (gk=0, d=0): "
            f"{'PASS' if chk_e1 else 'FAIL'} | "
            f"max|P(1st)-0.25|={e1_max_p1_err:.4f} (<0.03), "
            f"max|P(4th)-0.25|={e1_max_p4_err:.4f} (<0.03)"
        ),
        (
            f"[train_h3grp2][physics] (b) South-4 25k all (gk=7, d=3): "
            f"{'PASS' if chk_s4_eq else 'FAIL'} | "
            f"P1[3]={s4_p1_d:.4f} > P1[1]={s4_p1_s1:.4f}, "
            f"U_arena[3]={s4_u_d:+.4f} > U_arena[1]={s4_u_s1:+.4f}"
        ),
        (
            f"[train_h3grp2][physics] (c) West-4 25k all (gk=11, d=3): "
            f"{'PASS' if chk_w4_eq else 'FAIL'} | "
            f"P1[3]={w4_p1_d:.4f} (>0.35), "
            f"U_arena[3]={w4_u_d:+.4f} > U_arena[1]={w4_u_s1:+.4f}"
        ),
        (
            f"[train_h3grp2][physics] (d) South-4 [20k,20k,25k,35k] (gk=7, d=3): "
            f"{'PASS' if chk_s4_tie else 'FAIL'} | "
            f"U_arena[0]={s4_tie_u0:+.4f} > U_arena[1]={s4_tie_u1:+.4f} (kamicha tie-break)"
        ),
    ]
    for line in physics_lines:
        print(line, flush=True)

    failed_checks: list[str] = []
    if not chk_e1:
        failed_checks.append(
            f"East-1 25k symmetry (max_p1_err={e1_max_p1_err:.4f}, max_p4_err={e1_max_p4_err:.4f})"
        )
    if not chk_s4_eq:
        failed_checks.append(
            f"South-4 25k dealer advantage (P1[3]={s4_p1_d:.4f} vs P1[1]={s4_p1_s1:.4f}, "
            f"U[3]={s4_u_d:+.4f} vs U[1]={s4_u_s1:+.4f})"
        )
    if not chk_w4_eq:
        failed_checks.append(
            f"West-4 25k dealer advantage (P1[3]={w4_p1_d:.4f}, "
            f"U[3]={w4_u_d:+.4f} vs U[1]={w4_u_s1:+.4f})"
        )
    if not chk_s4_tie:
        failed_checks.append(
            f"South-4 kamicha tie-break (U[0]={s4_tie_u0:+.4f} vs U[1]={s4_tie_u1:+.4f})"
        )
    physics_passed = len(failed_checks) == 0
    if not physics_passed:
        if enforce_physics_gate:
            raise RuntimeError("H3GRP2 Physics Sanity Gate FAILED: " + "; ".join(failed_checks))
        print(
            "[train_h3grp2][physics] WARN: bypassed failed physics checks via "
            "--allow-skip-physics-gate: " + "; ".join(failed_checks),
            flush=True,
        )

    return {
        "verified_bytes": int(out_path.stat().st_size),
        "cpp_max_marg_diff": cpp_max_diff,
        "oracle_max_marg_diff": oracle_max_diff,
        "oracle_has_neural_model": bool(oracle.has_neural_model),
        "physics_gate": {
            "passed": physics_passed,
            "enforced": bool(enforce_physics_gate),
            "e1_max_p1_err": e1_max_p1_err,
            "e1_max_p4_err": e1_max_p4_err,
            "e1_ok": chk_e1,
            "s4_eq_p1_dealer": s4_p1_d,
            "s4_eq_p1_seat1": s4_p1_s1,
            "s4_eq_u_dealer": s4_u_d,
            "s4_eq_u_seat1": s4_u_s1,
            "s4_eq_ok": chk_s4_eq,
            "w4_eq_p1_dealer": w4_p1_d,
            "w4_eq_u_dealer": w4_u_d,
            "w4_eq_u_seat1": w4_u_s1,
            "w4_eq_ok": chk_w4_eq,
            "s4_tie_u_seat0": s4_tie_u0,
            "s4_tie_u_seat1": s4_tie_u1,
            "s4_tie_ok": chk_s4_tie,
            "failed_checks": failed_checks,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train and verify 25D Markov 24-Perm H3GRP2 V_GRP from live MahCu hanchans."
    )
    ap.add_argument("--tables", "--tables-dir", dest="tables_dir", default="mahcu/assets")
    ap.add_argument(
        "--out",
        default="v7/v7.2/assets/vgrp_h3grp2.bin",
        help="Destination 91,772-byte H3GRP2 binary path.",
    )
    ap.add_argument(
        "--safetensors-out", default="", help="Optional companion F32 safetensors output path."
    )
    ap.add_argument("--metrics-json", default="", help="Optional summary metrics JSON output path.")
    ap.add_argument(
        "--actor-ckpt",
        default="",
        help="Optional v7.2 Actor safetensors ckpt driving MahCuTpuPool (empty = fast random rollouts).",
    )
    ap.add_argument(
        "--actor-arch", default="14m", help="Actor V72ModelConfig preset (default: 14m)."
    )
    ap.add_argument(
        "--league-ckpts",
        default="",
        help="Optional comma-separated extra Actor checkpoints for rollout diversity.",
    )
    ap.add_argument(
        "--ood-eps",
        type=float,
        default=0.03,
        help="Random legal-action exploration rate when driving with Actor (default: 0.03).",
    )
    ap.add_argument(
        "--rollout-temp",
        type=float,
        default=1.05,
        help="Actor rollout sampling temperature for realistic score diversity (default: 1.05).",
    )
    ap.add_argument(
        "--random-hanchan-frac",
        type=float,
        default=0.0,
        help=(
            "Fraction of hanchans collected under random legal play (default: 0.0; P0-01: "
            "non-zero random bots poison S4/W4 dealer and kamicha tie-break values)."
        ),
    )
    ap.add_argument(
        "--hanchans", type=int, default=4096, help="Total completed hanchans to collect."
    )
    ap.add_argument("--cohort-batch", type=int, default=256, help="Games per MahCuTpuPool cohort.")
    ap.add_argument("--num-cohorts", type=int, default=2, help="Ping-pong cohorts (default: 2).")
    ap.add_argument("--num-threads", type=int, default=0, help="Host C++ worker threads (0=auto).")
    ap.add_argument(
        "--max-ticks", type=int, default=0, help="Optional collection tick cap (0=auto)."
    )
    ap.add_argument("--save-dataset", default="", help="Optional .npz cache path to save dataset.")
    ap.add_argument(
        "--load-dataset", default="", help="Optional .npz dataset to train from directly."
    )
    ap.add_argument("--val-frac", type=float, default=0.10, help="Held-out val hanchan fraction.")
    ap.add_argument("--epochs", type=int, default=40, help="Training epochs (default: 40).")
    ap.add_argument("--batch-size", type=int, default=1024, help="Minibatch size (default: 1024).")
    ap.add_argument("--lr", type=float, default=2.0e-3, help="Peak AdamW learning rate.")
    ap.add_argument("--min-lr", type=float, default=1.0e-4, help="Minimum cosine learning rate.")
    ap.add_argument("--warmup-frac", type=float, default=0.05, help="Linear warmup step fraction.")
    ap.add_argument("--weight-decay", type=float, default=1.0e-4, help="AdamW weight decay.")
    ap.add_argument("--ema-decay", type=float, default=0.99, help="EMA weight decay.")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Global grad L2 clip norm.")
    ap.add_argument(
        "--loss-mode",
        default="mc",
        choices=("mc", "td0", "hybrid"),
        help="Training target mode: mc (realized hanchan perm CE), td0, or hybrid.",
    )
    ap.add_argument("--td-weight", type=float, default=1.0, help="TD(0) transition weight.")
    ap.add_argument("--term-weight", type=float, default=1.0, help="Terminal CE weight.")
    ap.add_argument("--eval-every", type=int, default=5, help="Validation cadence in epochs.")
    ap.add_argument("--seed", type=int, default=72000, help="RNG seed.")
    ap.add_argument("--kernel-backend", default="tier2", choices=("xla", "tier15", "tier2"))
    ap.add_argument(
        "--allow-skip-physics-gate",
        action="store_true",
        default=False,
        help="Bypass Physics Sanity Gate failure strictly for tiny unit tests (< 500 hanchans).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.load_dataset.strip():
        ds = KyokuDataset.load_npz(args.load_dataset.strip())
        print(
            f"[train_h3grp2] loaded dataset {args.load_dataset}: "
            f"hanchans={ds.n_hanchans} states={ds.x_cur.shape[0]}",
            flush=True,
        )
    else:
        actor_ckpts: list[str] = []
        if args.actor_ckpt.strip():
            actor_ckpts.append(args.actor_ckpt.strip())
        if args.league_ckpts.strip():
            actor_ckpts.extend(p.strip() for p in args.league_ckpts.split(",") if p.strip())
        ds = collect_hanchan_dataset(
            tables_dir=str(args.tables_dir),
            target_hanchans=int(args.hanchans),
            cohort_batch=int(args.cohort_batch),
            num_cohorts=int(args.num_cohorts),
            num_threads=int(args.num_threads),
            seed=int(args.seed),
            actor_ckpts=actor_ckpts,
            actor_arch=str(args.actor_arch),
            ood_eps=float(args.ood_eps),
            rollout_temp=float(args.rollout_temp),
            random_hanchan_frac=float(args.random_hanchan_frac),
            kernel_backend=str(args.kernel_backend),
            max_ticks=int(args.max_ticks),
        )
        if args.save_dataset.strip():
            ds.save_npz(args.save_dataset.strip())
            print(f"[train_h3grp2] saved dataset cache -> {args.save_dataset}", flush=True)

    train_ds, val_ds = split_by_hanchan_id(ds, val_frac=float(args.val_frac), seed=int(args.seed))
    best_params, report = train_h3grp2_model(
        train_ds,
        val_ds,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        min_lr=float(args.min_lr),
        warmup_frac=float(args.warmup_frac),
        weight_decay=float(args.weight_decay),
        ema_decay=float(args.ema_decay),
        grad_clip=float(args.grad_clip),
        loss_mode=str(args.loss_mode),
        td_weight=float(args.td_weight),
        term_weight=float(args.term_weight),
        eval_every=int(args.eval_every),
        seed=int(args.seed),
    )

    out_path = Path(args.out)
    n_bytes = save_h3grp2_bin(out_path, best_params)
    if n_bytes != H3GRP2_BIN_BYTES:
        raise RuntimeError(f"Expected {H3GRP2_BIN_BYTES}B H3GRP2 binary, wrote {n_bytes}B")
    if args.safetensors_out.strip():
        save_h3grp2_safetensors(
            args.safetensors_out.strip(),
            best_params,
            metadata={
                "val_nll_24perm": f"{report['val_h3grp2']['nll_24perm']:.6f}",
                "val_brier_marg": f"{report['val_h3grp2']['brier_marg']:.6f}",
                "val_ece_marg": f"{report['val_h3grp2']['ece_marg']:.6f}",
                "train_hanchans": str(report["train_hanchans"]),
                "val_hanchans": str(report["val_hanchans"]),
            },
        )

    if args.allow_skip_physics_gate and ds.n_hanchans >= 500:
        raise ValueError(
            f"--allow-skip-physics-gate is strictly restricted to tiny unit tests with < 500 "
            f"hanchans (got {ds.n_hanchans})."
        )
    ver = verify_saved_h3grp2(
        out_path,
        best_params,
        val_ds,
        enforce_physics_gate=not bool(args.allow_skip_physics_gate),
    )
    full_report = {
        "out_bin": str(out_path),
        "dataset": {
            "total_hanchans": int(ds.n_hanchans),
            "total_states": int(ds.x_cur.shape[0]),
            "west_hanchans": int(ds.n_west_hanchans),
            "oorasu_states": int(ds.n_oorasu_states),
            "low_score_states": int(ds.n_low_score_states),
        },
        **report,
        "verification": ver,
    }
    print(
        f"[train_h3grp2] SAVED {out_path} ({n_bytes}B) | "
        f"val NLL={report['val_h3grp2']['nll_24perm']:.5f} "
        f"(PL={report['val_plackett_luce']['nll_24perm']:.5f}, delta={report['delta_nll_vs_pl']:+.5f}) | "
        f"Brier={report['val_h3grp2']['brier_marg']:.5f} (PL={report['val_plackett_luce']['brier_marg']:.5f}) | "
        f"ECE={report['val_h3grp2']['ece_marg']:.5f} (PL={report['val_plackett_luce']['ece_marg']:.5f}) | "
        f"verify_cpp_diff={ver['cpp_max_marg_diff']} oracle_diff={ver['oracle_max_marg_diff']:.2e}",
        flush=True,
    )
    if args.metrics_json.strip():
        mpath = Path(args.metrics_json.strip())
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(full_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
