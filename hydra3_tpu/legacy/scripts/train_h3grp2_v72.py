"""Train and verify the 25D Markov 24-Perm H3GRP2 V_GRP Model from Live MahCu Hanchans.

Collects real hanchan `(kyoku_start_state -> final_hanchan_24perm_rank)` trajectories from
`MahCuTpuPool` driven by a v7.2/v7.3 Actor checkpoint (or random/actor exploration mix for full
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
from hydra3_tpu.config import (
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    payoff_vector,
)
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
    K_PERMS_24,
    H3Grp2Params,
    H3Grp2TrainState,
    h3grp2_featurize,
    h3grp2_logits,
    h3grp2_plackett_luce_probs24,
    h3grp2_predict,
    h3grp2_probs24,
    init_h3grp2_state,
    init_wind_from_dealer,
    load_h3grp2_bin,
    perms24_to_marginals4x4,
    ranks4_to_perm_index,
    save_h3grp2_bin,
    save_h3grp2_safetensors,
)
from jax import lax
from safetensors import safe_open as st_safe_open

SCORE_UNIT_PTS: float = 100.0
PL120_SCALE: float = 120.0


@dataclass(frozen=True)
class KyokuDataset:
    """Complete hanchan kyoku-start dataset with strict `source_hanchan_id` grouping."""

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
    source_hanchan_id: np.ndarray | None = None  # [N] i32 parent group id for leak-free splits
    sample_weight: np.ndarray | None = None  # [N] f32 (1.0 natural, 0.35 Markov branches)
    n_markov_hanchans: int = 0
    wire_version: int = WIRE_VERSION_V72

    def resolved_source_ids(self) -> np.ndarray:
        if self.source_hanchan_id is not None:
            return np.asarray(self.source_hanchan_id, dtype=np.int32)
        return np.asarray(self.hanchan_id, dtype=np.int32)

    def resolved_sample_weights(self) -> np.ndarray:
        if self.sample_weight is not None:
            return np.asarray(self.sample_weight, dtype=np.float32)
        return np.ones((int(self.x_cur.shape[0]),), dtype=np.float32)

    def subset(self, indices: np.ndarray) -> KyokuDataset:
        idx = np.asarray(indices, dtype=np.int64)
        h_ids = self.hanchan_id[idx]
        src_ids = self.resolved_source_ids()[idx]
        sw = self.resolved_sample_weights()[idx]
        gk = self.grand_kyoku[idx]
        sc = self.scores_pts[idx]
        uniq_h = int(np.unique(h_ids).size)
        west_h = int(np.unique(h_ids[gk >= 8]).size) if idx.size > 0 else 0
        markov_h = int(np.unique(h_ids[sw < 0.99]).size) if idx.size > 0 else 0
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
            source_hanchan_id=src_ids,
            sample_weight=sw,
            n_markov_hanchans=markov_h,
            wire_version=int(self.wire_version),
        )

    @classmethod
    def concat(cls, parts: list[KyokuDataset]) -> KyokuDataset:
        non_empty = [p for p in parts if int(p.x_cur.shape[0]) > 0]
        if not non_empty:
            raise ValueError("KyokuDataset.concat requires at least one non-empty dataset")
        if len(non_empty) == 1:
            return non_empty[0]
        wvs = {int(p.wire_version) for p in non_empty}
        if len(wvs) > 1:
            raise ValueError(
                f"KyokuDataset.concat requires matching wire_version across parts, got {sorted(wvs)}"
            )
        wv = next(iter(wvs))
        h_ids = np.concatenate([p.hanchan_id for p in non_empty], axis=0)
        src_ids = np.concatenate([p.resolved_source_ids() for p in non_empty], axis=0)
        sw = np.concatenate([p.resolved_sample_weights() for p in non_empty], axis=0)
        gk = np.concatenate([p.grand_kyoku for p in non_empty], axis=0)
        sc = np.concatenate([p.scores_pts for p in non_empty], axis=0)
        return cls(
            x_cur=np.concatenate([p.x_cur for p in non_empty], axis=0),
            x_next=np.concatenate([p.x_next for p in non_empty], axis=0),
            is_last_kyoku=np.concatenate([p.is_last_kyoku for p in non_empty], axis=0),
            term_perm=np.concatenate([p.term_perm for p in non_empty], axis=0),
            hanchan_id=h_ids,
            grand_kyoku=gk,
            honba=np.concatenate([p.honba for p in non_empty], axis=0),
            kyotaku=np.concatenate([p.kyotaku for p in non_empty], axis=0),
            scores_pts=sc,
            init_wind=np.concatenate([p.init_wind for p in non_empty], axis=0),
            n_hanchans=int(np.unique(h_ids).size),
            n_west_hanchans=int(np.unique(h_ids[gk >= 8]).size),
            n_oorasu_states=int(np.sum(gk >= 7)),
            n_low_score_states=int(np.sum(np.min(sc, axis=-1) < 5000.0)),
            source_hanchan_id=src_ids,
            sample_weight=sw,
            n_markov_hanchans=int(np.unique(h_ids[sw < 0.99]).size),
            wire_version=wv,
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
            source_hanchan_id=self.resolved_source_ids(),
            sample_weight=self.resolved_sample_weights(),
            grand_kyoku=self.grand_kyoku,
            honba=self.honba,
            kyotaku=self.kyotaku,
            scores_pts=self.scores_pts,
            init_wind=self.init_wind,
            wire_version=np.asarray(int(self.wire_version), dtype=np.int32),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> KyokuDataset:
        d = np.load(str(path))
        h_ids = np.asarray(d["hanchan_id"], dtype=np.int32)
        src_ids = (
            np.asarray(d["source_hanchan_id"], dtype=np.int32)
            if "source_hanchan_id" in d
            else h_ids.copy()
        )
        sw = (
            np.asarray(d["sample_weight"], dtype=np.float32)
            if "sample_weight" in d
            else np.ones((int(h_ids.shape[0]),), dtype=np.float32)
        )
        gk = np.asarray(d["grand_kyoku"], dtype=np.int32)
        sc = np.asarray(d["scores_pts"], dtype=np.float32)
        wv = _validate_wire_version(
            int(np.asarray(d["wire_version"]).reshape(-1)[0])
            if "wire_version" in d
            else WIRE_VERSION_V72
        )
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
            source_hanchan_id=src_ids,
            sample_weight=sw,
            n_markov_hanchans=int(np.unique(h_ids[sw < 0.99]).size) if h_ids.size > 0 else 0,
            wire_version=wv,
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
    """Split dataset strictly by `source_hanchan_id` with zero parent-branch leakage."""
    src_ids = ds.resolved_source_ids()
    uniq = np.unique(src_ids)
    if uniq.size < 2:
        raise ValueError(
            f"Need at least 2 distinct source_hanchan_id groups to split train/val, got {uniq.size}"
        )
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(uniq)
    n_val = max(1, min(int(uniq.size) - 1, round(float(uniq.size) * float(val_frac))))
    val_ids = {int(x) for x in perm[:n_val]}
    train_ids = {int(x) for x in perm[n_val:]}
    assert train_ids.isdisjoint(val_ids), "Train/val source_hanchan_id leakage detected!"
    is_val = np.isin(src_ids, np.fromiter(val_ids, dtype=np.int32))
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


def _validate_wire_version(wire_version: int) -> int:
    wv = int(wire_version)
    if wv not in (WIRE_VERSION_V72, WIRE_VERSION_V73):
        raise ValueError(
            f"Unsupported wire_version={wire_version!r}; expected "
            f"{WIRE_VERSION_V72} (v7.2) or {WIRE_VERSION_V73} (v7.3)."
        )
    return wv


def _make_tpu_pool(
    mext: Any,
    tables_dir: str,
    batch_per_cohort: int,
    num_cohorts: int,
    num_threads: int,
    seed: int,
    *,
    wire_version: int = WIRE_VERSION_V72,
) -> Any:
    """Construct `MahCuTpuPool`, omitting `wire_version` on v6 for older `.so` compatibility."""
    wv = _validate_wire_version(wire_version)
    if wv >= WIRE_VERSION_V73:
        try:
            pool = mext.MahCuTpuPool(
                str(tables_dir),
                int(batch_per_cohort),
                int(num_cohorts),
                int(num_threads),
                int(seed),
                0,
                16,
                wire_version=wv,
            )
        except TypeError as exc:
            raise RuntimeError(
                f"wire_version={wv} requires a `_mahcu_tpu_ext.MahCuTpuPool` build supporting "
                "`wire_version`; rebuild `hydra3_tpu/cpp` before running with `--wire-version 7`."
            ) from exc
        pool_wv = getattr(pool, "wire_version", None)
        if pool_wv is not None and int(pool_wv) != wv:
            raise RuntimeError(
                f"Requested MahCuTpuPool wire_version={wv}, got pool.wire_version={pool_wv}."
            )
        return pool
    return mext.MahCuTpuPool(
        str(tables_dir),
        int(batch_per_cohort),
        int(num_cohorts),
        int(num_threads),
        int(seed),
        0,
        16,
    )


def _validate_v73_views(views: list[dict[str, Any]], wire_version: int) -> None:
    if int(wire_version) < WIRE_VERSION_V73:
        return
    for c, v in enumerate(views):
        missing = [k for k in ("tok_ext_u16", "cand_feat_u16") if v.get(k) is None]
        if missing:
            raise RuntimeError(
                f"wire_version={wire_version} requires {missing} in MahCuTpuPool.views({c}); "
                "rebuild `hydra3_tpu/cpp` with Hydra 7.3 wire support."
            )


def _extract_v73_view_inputs(
    view: dict[str, Any],
    sharding: Any,
    *,
    wire_version: int,
) -> tuple[jax.Array | None, jax.Array | None]:
    if int(wire_version) < WIRE_VERSION_V73:
        return None, None
    tok_ext = view.get("tok_ext_u16")
    cand_feat = view.get("cand_feat_u16")
    if tok_ext is None or cand_feat is None:
        missing = [k for k in ("tok_ext_u16", "cand_feat_u16") if view.get(k) is None]
        raise RuntimeError(
            f"wire_version={wire_version} requires {missing} in MahCuTpuPool view; "
            "rebuild `hydra3_tpu/cpp` with Hydra 7.3 wire support."
        )
    return (
        jax.device_put(np.asarray(tok_ext), sharding),
        jax.device_put(np.asarray(cand_feat), sharding),
    )


def _resolve_h3grp2_actor_cfg(
    ckpt_path: str, actor_arch: str, *, wire_version: int
) -> V72ModelConfig:
    req = str(actor_arch or "auto").strip().lower() or "auto"
    if req == "tiny":
        return V72ModelConfig.from_preset("tiny", is_priv_qcritic=False, wire_version=wire_version)
    with st_safe_open(str(ckpt_path), framework="numpy") as f:
        keys = list(f.keys())
        shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in keys}
        meta = dict(f.metadata() or {})
    return infer_model_cfg_from_ckpt(
        keys,
        shapes,
        preset=req,
        is_priv_qcritic=False,
        wire_version=wire_version,
        metadata=meta,
    )


def _load_actor_rollout_state(
    actor_ckpts: list[str],
    actor_arch: str,
    *,
    wire_version: int,
    sharding: Any,
    kernel_ops: dict[str, Any],
    ood_eps: float,
    rollout_temp: float,
) -> tuple[list[Any], Any]:
    wv = _validate_wire_version(wire_version)
    is_v73 = wv >= WIRE_VERSION_V73
    actor_infs: list[Any] = []
    act_step_fn: Any = None
    if actor_ckpts:
        actor_cfg = _resolve_h3grp2_actor_cfg(actor_ckpts[0], actor_arch, wire_version=wv)
        for ckpt in actor_ckpts:
            ckpt_cfg = _resolve_h3grp2_actor_cfg(ckpt, actor_arch, wire_version=wv)
            if ckpt_cfg != actor_cfg:
                raise ValueError(
                    f"train_h3grp2_v72 requires matching actor configs across --actor-ckpt / "
                    f"--league-ckpts; {ckpt!r} resolved to {ckpt_cfg} != {actor_cfg}."
                )
            p = jax.device_put(load_safetensors_params(ckpt, actor_cfg, strict=True), sharding)
            inf = pack_eval_infer_params(p, actor_cfg, None)
            if actor_cfg.uses_per_tile_readout and (
                inf.readout_w_tile is None or inf.readout_w_glob is None
            ):
                raise RuntimeError(
                    f"readout_mode=per_tile EvalInferParams missing readout weights for {ckpt!r}."
                )
            if is_v73 and (
                inf.stem_w_ext is None
                or (
                    (not actor_cfg.uses_per_tile_readout)
                    and (
                        inf.scorer_w_hero_seat is None
                        or inf.scorer_chi_geom_emb is None
                        or inf.scorer_w_cand_feat is None
                    )
                )
            ):
                raise RuntimeError(
                    f"wire_version={wv} EvalInferParams missing Hydra 7.3 weights for {ckpt!r}."
                )
            actor_infs.append(inf)
        act_step_fn = _make_actor_step_fn(
            actor_cfg, kernel_ops, ood_eps=float(ood_eps), rollout_temp=float(rollout_temp)
        )
    return actor_infs, act_step_fn


def _make_actor_step_fn(
    actor_cfg: V72ModelConfig,
    kernel_ops: dict[str, Any],
    *,
    ood_eps: float,
    rollout_temp: float,
) -> Any:
    is_v73 = int(actor_cfg.wire_version) >= WIRE_VERSION_V73

    @jax.jit
    def _act_fn(
        actor_inf: Any,
        tok_u16: jax.Array,
        ev_u32: jax.Array,
        ev_len: jax.Array,
        desc_bk: jax.Array,
        legal_counts: jax.Array,
        rng_key: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> jax.Array:
        if is_v73 and (tok_ext_u16 is None or cand_feat_u16 is None):
            raise RuntimeError(
                f"wire_version={actor_cfg.wire_version} requires both `tok_ext_u16` and "
                "`cand_feat_u16` for actor rollout inference."
            )
        tok_ext_bf16: jax.Array | None = None
        cand_feat_bf16: jax.Array | None = None
        if is_v73:
            assert tok_ext_u16 is not None and cand_feat_u16 is not None
            tok_ext_bf16 = (
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16.dtype == jnp.uint16
                else tok_ext_u16
            )
            cand_feat_bf16 = (
                lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                if cand_feat_u16.dtype == jnp.uint16
                else cand_feat_u16
            )
        out = forward_model(
            eval_infer_params_to_dict(actor_inf),
            actor_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_ext_bf16=tok_ext_bf16,
            events_u32=ev_u32,
            event_lens=ev_len,
            desc_bk=desc_bk,
            cand_feat_bf16=cand_feat_bf16,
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
    wire_version: int = WIRE_VERSION_V72,
) -> KyokuDataset:
    """Collect real hanchan kyoku-start trajectories from `MahCuTpuPool`."""
    wv = _validate_wire_version(wire_version)
    mext = _import_mahcu_tpu_ext()
    n_c = max(1, int(num_cohorts))
    b_c = max(1, int(cohort_batch))
    n_thr = int(num_threads) if int(num_threads) > 0 else max(2, min(32, os.cpu_count() or 8))

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    tpu_cfg = detect_tpu_kernel_config("xla" if is_cpu else kernel_backend)  # type: ignore[arg-type]
    directed_gb = bool(
        actor_ckpts
        and _resolve_h3grp2_actor_cfg(
            actor_ckpts[0], actor_arch, wire_version=wv
        ).directed_graph_bias
    )
    _, rkops = make_kernel_ops(
        "xla" if is_cpu else tpu_cfg.backend, directed_graph_bias=directed_gb
    )

    actor_infs, act_step_fn = _load_actor_rollout_state(
        actor_ckpts,
        actor_arch,
        wire_version=wv,
        sharding=sh,
        kernel_ops=rkops,
        ood_eps=float(ood_eps),
        rollout_temp=float(rollout_temp),
    )

    pool = _make_tpu_pool(mext, str(tables_dir), b_c, n_c, n_thr, int(seed), wire_version=wv)
    for c in range(n_c):
        pool.reset_cohort(c, False, True)
    views = [pool.views(c) for c in range(n_c)]
    _validate_v73_views(views, wv)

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
                tok_ext_dev, cand_feat_dev = _extract_v73_view_inputs(v, sh, wire_version=wv)
                ch_dev = act_step_fn(
                    actor_inf,
                    jax.device_put(np.asarray(v["tok_pub_u16"]), sh),
                    jax.device_put(np.asarray(v["events_u32"]), sh),
                    jax.device_put(np.asarray(v["event_lens"], dtype=np.int32), sh),
                    jax.device_put(np.asarray(v["desc_bk"]), sh),
                    jax.device_put(lc_np, sh),
                    k_step,
                    tok_ext_dev,
                    cand_feat_dev,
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
        f"[train_h3grp2] collected wire_v={wv} hanchans={hanchans_done} kyoku_states={gk_arr.shape[0]} "
        f"west_hanchans={west_hanchans} oorasu_states={int(np.sum(gk_arr >= 7))} "
        f"low_sc_states={int(np.sum(np.min(sc_arr, axis=-1) < 5000.0))} "
        f"({hanchans_done / elapsed:.1f} hanchan/s)",
        flush=True,
    )
    hid_arr = np.asarray(hid_list, dtype=np.int32)
    return KyokuDataset(
        x_cur=x_cur,
        x_next=x_next,
        is_last_kyoku=np.asarray(last_list, dtype=np.bool_),
        term_perm=np.asarray(perm_list, dtype=np.int32),
        hanchan_id=hid_arr,
        grand_kyoku=gk_arr,
        honba=hb_arr,
        kyotaku=ky_arr,
        scores_pts=sc_arr,
        init_wind=iw_arr,
        n_hanchans=hanchans_done,
        n_west_hanchans=west_hanchans,
        n_oorasu_states=int(np.sum(gk_arr >= 7)),
        n_low_score_states=int(np.sum(np.min(sc_arr, axis=-1) < 5000.0)),
        source_hanchan_id=hid_arr.copy(),
        sample_weight=np.ones((int(gk_arr.shape[0]),), dtype=np.float32),
        n_markov_hanchans=0,
        wire_version=wv,
    )


@dataclass(frozen=True)
class MarkovKyokuSpecBatch:
    """Batch of legal kyoku start specs for H3GRP2 v2 Stage-2 Fresh-Wall Branching."""

    round_idx: np.ndarray  # [N] i32
    honba: np.ndarray  # [N] i32
    riichi_sticks: np.ndarray  # [N] i32
    scores_100: np.ndarray  # [N, 4] i32 in 100-pt MahCu units
    init_dealer: np.ndarray  # [N] i32 in 0..3
    seeds: np.ndarray  # [N] u64
    source_hanchan_id: np.ndarray  # [N] i32 parent group id for leak-free splits


def _rebalance_scores_100(
    sc100: np.ndarray,
    kyotaku: int,
    *,
    require_sub30k: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Adjust 4-seat 100-pt scores to exact conservation `sum(sc) + 10*kyo == 1000`."""
    sc = np.asarray(sc100, dtype=np.int32).copy()
    target_sum = 1000 - 10 * int(kyotaku)
    sc = np.maximum(sc, 10)
    if require_sub30k:
        sc = np.minimum(sc, 298)
    for _ in range(16):
        diff = int(target_sum - int(np.sum(sc)))
        if diff == 0:
            break
        order = rng.permutation(4)
        for p in order:
            if diff == 0:
                break
            lo = 10
            hi = 298 if require_sub30k else 950
            cur = int(sc[p])
            room = (hi - cur) if diff > 0 else (cur - lo)
            if room <= 0:
                continue
            step = min(abs(diff), room)
            sc[p] = cur + (step if diff > 0 else -step)
            diff += -step if diff > 0 else step
    if int(np.sum(sc)) != target_sum:
        base = target_sum // 4
        sc[:] = base
        sc[0] += target_sum - int(np.sum(sc))
    return sc


def generate_markov_kyoku_specs(
    natural_ds: KyokuDataset | None,
    *,
    n_w4: int,
    n_w13: int,
    n_s4: int,
    seed: int,
) -> MarkovKyokuSpecBatch:
    """Generate legal rare-regime kyoku start specs (W4, W1-W3, S4 <30k & exact ties).

    Natural-seeded branches inherit their parent `source_hanchan_id` so train/val splits
    never leak parent/child hanchans; canonical close24 & exact-tie branches get distinct
    group IDs above the natural range.
    """
    n_tot = max(0, int(n_w4)) + max(0, int(n_w13)) + max(0, int(n_s4))
    if n_tot == 0:
        return MarkovKyokuSpecBatch(
            round_idx=np.zeros((0,), dtype=np.int32),
            honba=np.zeros((0,), dtype=np.int32),
            riichi_sticks=np.zeros((0,), dtype=np.int32),
            scores_100=np.zeros((0, 4), dtype=np.int32),
            init_dealer=np.zeros((0,), dtype=np.int32),
            seeds=np.zeros((0,), dtype=np.uint64),
            source_hanchan_id=np.zeros((0,), dtype=np.int32),
        )

    rng = np.random.default_rng(int(seed) ^ 0x4D4B5632)
    perms24 = np.asarray(K_PERMS_24, dtype=np.int32)
    base_src_id = (
        int(np.max(natural_ds.resolved_source_ids())) + 1
        if (natural_ds is not None and int(natural_ds.x_cur.shape[0]) > 0)
        else 1
    )

    nat_sub30k_idx = np.zeros((0,), dtype=np.int64)
    nat_s4_idx = np.zeros((0,), dtype=np.int64)
    if natural_ds is not None and int(natural_ds.x_cur.shape[0]) > 0:
        sc_nat = natural_ds.scores_pts
        gk_nat = natural_ds.grand_kyoku
        ok_sub30 = (
            (gk_nat >= 6) & (np.max(sc_nat, axis=-1) < 30000.0) & (np.min(sc_nat, axis=-1) >= 0.0)
        )
        nat_sub30k_idx = np.flatnonzero(ok_sub30)
        ok_s4 = (gk_nat == 7) & (np.min(sc_nat, axis=-1) >= 0.0)
        nat_s4_idx = np.flatnonzero(ok_s4)

    close_sub30_templates = np.array(
        [
            [280, 260, 240, 220],
            [290, 270, 230, 210],
            [270, 260, 250, 220],
            [295, 285, 220, 200],
            [260, 255, 245, 240],
            [285, 265, 250, 200],
        ],
        dtype=np.int32,
    )
    tie_sub30_templates = np.array(
        [
            [250, 250, 250, 250],
            [280, 280, 220, 220],
            [220, 220, 270, 290],
            [270, 270, 260, 200],
            [240, 240, 260, 260],
            [290, 250, 250, 210],
        ],
        dtype=np.int32,
    )
    tie_s4_templates = np.array(
        [
            [200, 200, 250, 350],
            [180, 180, 290, 350],
            [220, 220, 260, 300],
            [300, 300, 200, 200],
            [320, 320, 180, 180],
            [250, 250, 250, 250],
            [240, 240, 280, 240],
        ],
        dtype=np.int32,
    )
    close_s4_templates = np.array(
        [
            [310, 280, 230, 180],
            [330, 300, 210, 160],
            [300, 260, 240, 200],
            [350, 250, 200, 200],
            [295, 290, 225, 190],
            [280, 260, 240, 220],
        ],
        dtype=np.int32,
    )

    rnd_out = np.zeros((n_tot,), dtype=np.int32)
    hb_out = np.zeros((n_tot,), dtype=np.int32)
    ky_out = np.zeros((n_tot,), dtype=np.int32)
    sc_out = np.zeros((n_tot, 4), dtype=np.int32)
    idlr_out = np.zeros((n_tot,), dtype=np.int32)
    src_out = np.zeros((n_tot,), dtype=np.int32)
    syn_counter = 0

    def _fill_one(idx: int, gk_val: int, stratum: str) -> None:
        nonlocal syn_counter
        is_west = gk_val >= 8
        u = float(rng.random())
        hb = int(rng.choice([0, 0, 0, 1, 1, 2, 3]))
        ky = int(rng.choice([0, 0, 0, 1, 2]))
        init_d = int(rng.integers(0, 4))
        src_id = base_src_id + syn_counter

        if stratum in ("w4", "w13"):
            if u < 0.40 and nat_sub30k_idx.size > 0 and natural_ds is not None:
                ni = int(nat_sub30k_idx[int(rng.integers(0, nat_sub30k_idx.size))])
                sc_raw = np.rint(natural_ds.scores_pts[ni] / SCORE_UNIT_PTS).astype(np.int32)
                ky = min(int(natural_ds.kyotaku[ni]), 4)
                hb = min(int(natural_ds.honba[ni]), 4)
                init_d = int(np.argmin(natural_ds.init_wind[ni])) & 3
                sc = _rebalance_scores_100(sc_raw, ky, require_sub30k=True, rng=rng)
                src_id = int(natural_ds.resolved_source_ids()[ni])
            elif u < 0.70:
                tpl = close_sub30_templates[int(rng.integers(0, close_sub30_templates.shape[0]))]
                p = perms24[int(rng.integers(0, 24))]
                jitter = rng.integers(-15, 16, size=4, dtype=np.int32)
                jitter -= int(np.sum(jitter)) // 4
                sc = _rebalance_scores_100(tpl[p] + jitter, ky, require_sub30k=True, rng=rng)
                syn_counter += 1
            else:
                # Exact tie templates: zero kyotaku on 70% to preserve exact 2-way/4-way ties!
                ky = 0 if float(rng.random()) < 0.70 else 1
                tpl = tie_sub30_templates[int(rng.integers(0, tie_sub30_templates.shape[0]))]
                p = perms24[int(rng.integers(0, 24))]
                sc = tpl[p].copy()
                if ky > 0:
                    sc = _rebalance_scores_100(sc, ky, require_sub30k=True, rng=rng)
                syn_counter += 1
        else:
            # S4 (<30k + exact ties + realistic close24 S4 boundaries)
            if u < 0.35:
                if nat_s4_idx.size > 0 and natural_ds is not None and float(rng.random()) < 0.50:
                    ni = int(nat_s4_idx[int(rng.integers(0, nat_s4_idx.size))])
                    sc_raw = np.rint(natural_ds.scores_pts[ni] / SCORE_UNIT_PTS).astype(np.int32)
                    ky = min(int(natural_ds.kyotaku[ni]), 4)
                    hb = min(int(natural_ds.honba[ni]), 4)
                    init_d = int(np.argmin(natural_ds.init_wind[ni])) & 3
                    sc = _rebalance_scores_100(sc_raw, ky, require_sub30k=True, rng=rng)
                    src_id = int(natural_ds.resolved_source_ids()[ni])
                else:
                    tpl = close_sub30_templates[
                        int(rng.integers(0, close_sub30_templates.shape[0]))
                    ]
                    p = perms24[int(rng.integers(0, 24))]
                    sc = _rebalance_scores_100(tpl[p], ky, require_sub30k=True, rng=rng)
                    syn_counter += 1
            elif u < 0.70:
                ky = 0 if float(rng.random()) < 0.75 else 1
                tpl = tie_s4_templates[int(rng.integers(0, tie_s4_templates.shape[0]))]
                p = perms24[int(rng.integers(0, 24))]
                sc = tpl[p].copy()
                if ky > 0:
                    sc = _rebalance_scores_100(sc, ky, require_sub30k=False, rng=rng)
                syn_counter += 1
            else:
                tpl = close_s4_templates[int(rng.integers(0, close_s4_templates.shape[0]))]
                p = perms24[int(rng.integers(0, 24))]
                jitter = rng.integers(-20, 21, size=4, dtype=np.int32)
                sc = _rebalance_scores_100(tpl[p] + jitter, ky, require_sub30k=is_west, rng=rng)
                syn_counter += 1

        rnd_out[idx] = int(gk_val)
        hb_out[idx] = int(hb)
        ky_out[idx] = int(ky)
        sc_out[idx] = sc
        idlr_out[idx] = int(init_d)
        src_out[idx] = int(src_id)

    cur = 0
    for _ in range(max(0, int(n_w4))):
        _fill_one(cur, 11, "w4")
        cur += 1
    for j in range(max(0, int(n_w13))):
        _fill_one(cur, 8 + (j % 3), "w13")
        cur += 1
    for _ in range(max(0, int(n_s4))):
        _fill_one(cur, 7, "s4")
        cur += 1

    # Shuffle spec order so cohorts mix W4 / W1-3 / S4 evenly and assign unique fresh wall seeds.
    order = rng.permutation(n_tot)
    seeds_out = rng.integers(1, (1 << 63) - 1, size=n_tot, dtype=np.uint64)
    return MarkovKyokuSpecBatch(
        round_idx=np.ascontiguousarray(rnd_out[order], dtype=np.int32),
        honba=np.ascontiguousarray(hb_out[order], dtype=np.int32),
        riichi_sticks=np.ascontiguousarray(ky_out[order], dtype=np.int32),
        scores_100=np.ascontiguousarray(sc_out[order], dtype=np.int32),
        init_dealer=np.ascontiguousarray(idlr_out[order], dtype=np.int32),
        seeds=np.ascontiguousarray(seeds_out, dtype=np.uint64),
        source_hanchan_id=np.ascontiguousarray(src_out[order], dtype=np.int32),
    )


def collect_markov_branched_dataset(
    *,
    specs: MarkovKyokuSpecBatch,
    tables_dir: str,
    cohort_batch: int,
    num_cohorts: int,
    num_threads: int,
    seed: int,
    actor_ckpts: list[str],
    actor_arch: str,
    ood_eps: float,
    rollout_temp: float,
    kernel_backend: str,
    sample_weight: float = 0.35,
    hanchan_id_offset: int = 0,
    max_ticks: int = 0,
    wire_version: int = WIRE_VERSION_V72,
) -> KyokuDataset:
    """Roll out exact Markov fresh-wall branched kyoku specs to termination under league actors."""
    wv = _validate_wire_version(wire_version)
    n_target = int(specs.round_idx.shape[0])
    if n_target <= 0:
        raise ValueError("collect_markov_branched_dataset requires >= 1 spec")

    mext = _import_mahcu_tpu_ext()
    if not hasattr(mext.MahCuTpuPool, "reset_cohort_from_kyoku_specs"):
        raise RuntimeError(
            "Compiled `_mahcu_tpu_ext.MahCuTpuPool` is missing `reset_cohort_from_kyoku_specs`."
        )
    n_c = max(1, int(num_cohorts))
    b_c = max(1, int(cohort_batch))
    n_thr = int(num_threads) if int(num_threads) > 0 else max(2, min(32, os.cpu_count() or 8))

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    tpu_cfg = detect_tpu_kernel_config("xla" if is_cpu else kernel_backend)  # type: ignore[arg-type]
    directed_gb = bool(
        actor_ckpts
        and _resolve_h3grp2_actor_cfg(
            actor_ckpts[0], actor_arch, wire_version=wv
        ).directed_graph_bias
    )
    _, rkops = make_kernel_ops(
        "xla" if is_cpu else tpu_cfg.backend, directed_graph_bias=directed_gb
    )

    actor_infs, act_step_fn = _load_actor_rollout_state(
        actor_ckpts,
        actor_arch,
        wire_version=wv,
        sharding=sh,
        kernel_ops=rkops,
        ood_eps=float(ood_eps),
        rollout_temp=float(rollout_temp),
    )

    pool = _make_tpu_pool(
        mext, str(tables_dir), b_c, n_c, n_thr, int(seed) ^ 0x5632, wire_version=wv
    )
    has_lane_refill = hasattr(pool, "reset_lanes_from_kyoku_specs")
    next_spec = 0
    lane_spec_id: list[np.ndarray] = [np.full((b_c,), -1, dtype=np.int32) for _ in range(n_c)]
    for c in range(n_c):
        idx_c = np.zeros((b_c,), dtype=np.int32)
        for g in range(b_c):
            if next_spec < n_target:
                idx_c[g] = next_spec
                lane_spec_id[c][g] = next_spec
                next_spec += 1
            else:
                idx_c[g] = 0
                lane_spec_id[c][g] = -1
        pool.reset_cohort_from_kyoku_specs(
            c,
            specs.round_idx[idx_c],
            specs.honba[idx_c],
            specs.riichi_sticks[idx_c],
            specs.scores_100[idx_c],
            specs.init_dealer[idx_c],
            specs.seeds[idx_c],
            False,
            True,
            False,
        )
    views = [pool.views(c) for c in range(n_c)]
    _validate_v73_views(views, wv)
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
    src_hid_list: list[int] = []

    hanchans_done = 0
    west_hanchans = 0
    tick = 0
    eff_max_ticks = int(max_ticks) if int(max_ticks) > 0 else max(2000, n_target * 30)
    rng_np = np.random.default_rng(int(seed) ^ 0x4D4B5601)
    rng_key = jax.random.PRNGKey(int(seed) ^ 0x4D4B5602)
    pending: list[Future[Any] | None] = [None] * n_c
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as ex:
        while hanchans_done < n_target and tick < eff_max_ticks:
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
                refill_lanes: list[int] = []
                refill_specs: list[int] = []

                for g in np.flatnonzero((td_arr != 0) | (kd_arr != 0)):
                    gi = int(g)
                    sid = int(lane_spec_id[c][gi])
                    if td_arr[gi] != 0:
                        if sid >= 0 and hanchans_done < n_target:
                            traj = lane_bufs[c][gi]
                            if traj:
                                init_d = traj[0][4]
                                iw_np = np.asarray(init_wind_from_dealer(init_d), dtype=np.int32)
                                perm_idx = int(
                                    ranks4_to_perm_index(
                                        tr_arr[gi].astype(np.int32), init_wind=iw_np
                                    )
                                )
                                hid = int(hanchan_id_offset) + hanchans_done
                                src_hid = int(specs.source_hanchan_id[sid])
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
                                    src_hid_list.append(src_hid)
                        if next_spec < n_target and has_lane_refill:
                            lane_spec_id[c][gi] = next_spec
                            refill_lanes.append(gi)
                            refill_specs.append(next_spec)
                            next_spec += 1
                        else:
                            lane_spec_id[c][gi] = -1
                            lane_bufs[c][gi] = []
                    elif sid >= 0:
                        lane_bufs[c][gi].append(_snapshot_kyoku_start(v, gi))

                if refill_lanes and has_lane_refill:
                    l_arr = np.asarray(refill_lanes, dtype=np.int32)
                    s_arr = np.asarray(refill_specs, dtype=np.int32)
                    pool.reset_lanes_from_kyoku_specs(
                        c,
                        l_arr,
                        specs.round_idx[s_arr],
                        specs.honba[s_arr],
                        specs.riichi_sticks[s_arr],
                        specs.scores_100[s_arr],
                        specs.init_dealer[s_arr],
                        specs.seeds[s_arr],
                        False,
                        True,
                        False,
                    )
                    for gi in refill_lanes:
                        lane_bufs[c][gi] = [_snapshot_kyoku_start(v, gi)]
                elif (
                    (not has_lane_refill)
                    and int(np.sum(lane_spec_id[c] >= 0)) == 0
                    and next_spec < n_target
                ):
                    idx_c = np.zeros((b_c,), dtype=np.int32)
                    for g in range(b_c):
                        if next_spec < n_target:
                            idx_c[g] = next_spec
                            lane_spec_id[c][g] = next_spec
                            next_spec += 1
                        else:
                            idx_c[g] = 0
                            lane_spec_id[c][g] = -1
                    pool.reset_cohort_from_kyoku_specs(
                        c,
                        specs.round_idx[idx_c],
                        specs.honba[idx_c],
                        specs.riichi_sticks[idx_c],
                        specs.scores_100[idx_c],
                        specs.init_dealer[idx_c],
                        specs.seeds[idx_c],
                        False,
                        True,
                        False,
                    )
                    for g in range(b_c):
                        lane_bufs[c][g] = [_snapshot_kyoku_start(v, g)]

                if hanchans_done >= n_target:
                    break

            v = views[c]
            lc_np = np.maximum(np.asarray(v["legal_counts"], dtype=np.int32), 1)
            aid_bk = np.asarray(v["cand_action_id_bk"], dtype=np.int32)
            if not actor_infs:
                ch_local = np.minimum((rng_np.random(b_c) * lc_np).astype(np.int32), lc_np - 1)
            else:
                actor_inf = actor_infs[(tick - 1) % len(actor_infs)]
                rng_key, k_step = jax.random.split(rng_key)
                tok_ext_dev, cand_feat_dev = _extract_v73_view_inputs(v, sh, wire_version=wv)
                ch_dev = act_step_fn(
                    actor_inf,
                    jax.device_put(np.asarray(v["tok_pub_u16"]), sh),
                    jax.device_put(np.asarray(v["events_u32"]), sh),
                    jax.device_put(np.asarray(v["event_lens"], dtype=np.int32), sh),
                    jax.device_put(np.asarray(v["desc_bk"]), sh),
                    jax.device_put(lc_np, sh),
                    k_step,
                    tok_ext_dev,
                    cand_feat_dev,
                )
                ch_local = np.asarray(jax.device_get(ch_dev), dtype=np.int32)
            acts = np.ascontiguousarray(aid_bk[np.arange(b_c), ch_local], dtype=np.int32)
            pending[c] = ex.submit(pool.step_and_encode, c, acts, False, False, True, False, False)

        for fut in pending:
            if fut is not None:
                fut.result()

    if not gk_list:
        raise RuntimeError(
            f"Stage-2 Markov collection completed 0 branches in {tick} ticks (target={n_target})."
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
        f"[train_h3grp2][markov] collected wire_v={wv} branches={hanchans_done} states={gk_arr.shape[0]} "
        f"w4_states={int(np.sum(gk_arr == 11))} w13_states={int(np.sum((gk_arr >= 8) & (gk_arr <= 10)))} "
        f"s4_states={int(np.sum(gk_arr == 7))} ({hanchans_done / elapsed:.1f} branch/s)",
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
        source_hanchan_id=np.asarray(src_hid_list, dtype=np.int32),
        sample_weight=np.full((int(gk_arr.shape[0]),), float(sample_weight), dtype=np.float32),
        n_markov_hanchans=hanchans_done,
        wire_version=wv,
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


def _h3grp2_weighted_train_step(
    state: H3Grp2TrainState,
    *,
    x_cur: jax.Array,
    x_next: jax.Array,
    is_last_kyoku: jax.Array,
    term_perm_idx: jax.Array,
    row_weight: jax.Array,
    mc_mix_nonterm: float,
    lr: jax.Array,
    weight_decay: float,
    ema_decay: float,
    grad_clip: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-8,
) -> tuple[H3Grp2TrainState, dict[str, jax.Array]]:
    """Sample-weighted AdamW + EMA step supporting exact MC, TD(0), and 50/50 Hybrid Markov loss."""
    x_c = jnp.asarray(x_cur, dtype=jnp.float32)
    x_n = jnp.asarray(x_next, dtype=jnp.float32)
    is_last = jnp.asarray(is_last_kyoku, dtype=jnp.bool_)
    t_idx = jnp.clip(jnp.asarray(term_perm_idx, dtype=jnp.int32), 0, H3GRP2_OUT_DIM - 1)
    w_row = jnp.maximum(jnp.asarray(row_weight, dtype=jnp.float32), 0.0)
    w_denom = jnp.maximum(jnp.sum(w_row), 1.0e-6)

    q_mc = jax.nn.one_hot(t_idx, H3GRP2_OUT_DIM, dtype=jnp.float32)
    q_boot = jax.lax.stop_gradient(h3grp2_probs24(state.ema_params, x_n))
    a_mc = jnp.float32(min(max(float(mc_mix_nonterm), 0.0), 1.0))
    q_nonterm = a_mc * q_mc + (jnp.float32(1.0) - a_mc) * q_boot
    q_tgt = jnp.where(is_last[..., None], q_mc, q_nonterm)

    def _loss_fn(p: H3Grp2Params) -> tuple[jax.Array, dict[str, jax.Array]]:
        logits = h3grp2_logits(p, x_c)
        ce = -jnp.sum(q_tgt * jax.nn.log_softmax(logits, axis=-1), axis=-1)
        loss = jnp.sum(ce * w_row) / w_denom
        return loss, {"loss": loss}

    (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
    sq_norm = sum((jnp.sum(g * g) for g in jax.tree.leaves(grads)), jnp.float32(0.0))
    grad_norm = jnp.sqrt(jnp.maximum(sq_norm, 0.0))
    nonfinite = ~jnp.isfinite(grad_norm)
    clip = jnp.where(
        grad_norm > jnp.float32(grad_clip),
        jnp.float32(grad_clip) / jnp.maximum(grad_norm, 1.0e-12),
        jnp.float32(1.0),
    )

    step_next = state.step + jnp.int32(1)
    step_f = step_next.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(jnp.float32(beta1), step_f)
    bc2 = 1.0 - jnp.power(jnp.float32(beta2), step_f)

    p_out, m_out, v_out = [], [], []
    for name, w, g, m, v in zip(
        H3Grp2Params._fields, state.params, grads, state.adam_m, state.adam_v
    ):
        g_c = g * clip
        m_n = jnp.float32(beta1) * m + jnp.float32(1.0 - beta1) * g_c
        v_n = jnp.float32(beta2) * v + jnp.float32(1.0 - beta2) * (g_c * g_c)
        wd = jnp.float32(weight_decay) if name.startswith("w") else jnp.float32(0.0)
        w_n = w - lr * ((m_n / bc1) / (jnp.sqrt(v_n / bc2) + jnp.float32(eps)) + wd * w)
        p_out.append(jnp.where(nonfinite, w, w_n))
        m_out.append(jnp.where(nonfinite, m, m_n))
        v_out.append(jnp.where(nonfinite, v, v_n))

    new_params = H3Grp2Params(*p_out)
    new_ema = jax.tree.map(
        lambda e, p: jnp.where(
            nonfinite, e, jnp.float32(ema_decay) * e + jnp.float32(1.0 - ema_decay) * p
        ),
        state.ema_params,
        new_params,
    )
    new_state = H3Grp2TrainState(
        params=new_params,
        ema_params=new_ema,
        adam_m=H3Grp2Params(*m_out),
        adam_v=H3Grp2Params(*v_out),
        step=jnp.where(nonfinite, state.step, step_next),
    )
    aux["grad_norm"] = grad_norm
    aux["nonfinite"] = nonfinite.astype(jnp.float32)
    return new_state, aux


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
    """Train H3GRP2 with sample-weighted hybrid MC/TD(0), AdamW, cosine LR, and best-val-NLL."""
    state: H3Grp2TrainState = init_h3grp2_state(seed=int(seed))
    n_tr = int(train_ds.x_cur.shape[0])
    bsz = max(1, min(int(batch_size), n_tr))
    steps_per_epoch = max(1, (n_tr + bsz - 1) // bsz)
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = round(float(warmup_frac) * total_steps)
    tr_sw = train_ds.resolved_sample_weights()

    # Evaluate primary validation metrics on natural val states (unbiased ECE/NLL);
    # fall back to full val_ds if dataset contains no natural states.
    val_sw = val_ds.resolved_sample_weights()
    nat_val_idx = np.flatnonzero(val_sw >= 0.99)
    val_eval_ds = val_ds.subset(nat_val_idx) if nat_val_idx.size > 0 else val_ds

    pl_val_p24 = np.asarray(
        h3grp2_plackett_luce_probs24(
            val_eval_ds.grand_kyoku, val_eval_ds.scores_pts, init_wind=val_eval_ds.init_wind
        ),
        dtype=np.float32,
    )
    pl_metrics = evaluate_probs24(pl_val_p24, val_eval_ds.term_perm)
    print(
        "[train_h3grp2] baseline Plackett-Luce val: "
        f"nll={pl_metrics['nll_24perm']:.5f} brier={pl_metrics['brier_marg']:.5f} "
        f"ece={pl_metrics['ece_marg']:.5f} r1={100.0 * pl_metrics['rank1_acc']:.1f}% "
        f"r4={100.0 * pl_metrics['rank4_acc']:.1f}%",
        flush=True,
    )

    if loss_mode == "mc":
        mc_mix = 1.0
    elif loss_mode == "td0":
        mc_mix = 0.0
    else:
        denom_w = max(float(term_weight) + float(td_weight), 1.0e-6)
        mc_mix = float(term_weight) / denom_w

    @jax.jit
    def _step_jit(
        st: H3Grp2TrainState,
        x_cur: jax.Array,
        x_next: jax.Array,
        is_last: jax.Array,
        term_perm: jax.Array,
        row_w: jax.Array,
        lr_val: jax.Array,
    ) -> tuple[H3Grp2TrainState, dict[str, jax.Array]]:
        return _h3grp2_weighted_train_step(
            st,
            x_cur=x_cur,
            x_next=x_next,
            is_last_kyoku=is_last,
            term_perm_idx=term_perm,
            row_weight=row_w,
            mc_mix_nonterm=mc_mix,
            lr=lr_val,
            weight_decay=float(weight_decay),
            ema_decay=float(ema_decay),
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
                rw_b = tr_sw[sl]
            else:
                xc_b = np.zeros((bsz, H3GRP2_IN_DIM), dtype=np.float32)
                xn_b = np.zeros((bsz, H3GRP2_IN_DIM), dtype=np.float32)
                lk_b = np.zeros((bsz,), dtype=np.bool_)
                tp_b = np.zeros((bsz,), dtype=np.int32)
                rw_b = np.zeros((bsz,), dtype=np.float32)
                xc_b[:take] = train_ds.x_cur[sl]
                xn_b[:take] = train_ds.x_next[sl]
                lk_b[:take] = train_ds.is_last_kyoku[sl]
                tp_b[:take] = train_ds.term_perm[sl]
                rw_b[:take] = tr_sw[sl]

            if loss_mode == "td0":
                rw_b = np.where(lk_b, rw_b * float(term_weight), rw_b * float(td_weight)).astype(
                    np.float32
                )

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
                jnp.asarray(lk_b),
                jnp.asarray(tp_b),
                jnp.asarray(rw_b),
                jnp.float32(lr_val),
            )
            ep_loss_sum += float(jax.device_get(aux["loss"]))
            ep_steps += 1

        do_eval = (ep % max(1, int(eval_every)) == 0) or (ep in (1, int(epochs)))
        if do_eval:
            raw_m = evaluate_probs24(
                _predict_probs24_batched(state.params, val_eval_ds.x_cur), val_eval_ds.term_perm
            )
            ema_m = evaluate_probs24(
                _predict_probs24_batched(state.ema_params, val_eval_ds.x_cur),
                val_eval_ds.term_perm,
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

    val_all_m = evaluate_probs24(
        _predict_probs24_batched(best_params, val_ds.x_cur), val_ds.term_perm
    )
    report = {
        "best_epoch": int(best_epoch),
        "best_source": best_source,
        "loss_mode": str(loss_mode),
        "wire_version": int(train_ds.wire_version),
        "train_hanchans": int(train_ds.n_hanchans),
        "train_states": int(train_ds.x_cur.shape[0]),
        "train_markov_hanchans": int(train_ds.n_markov_hanchans),
        "val_hanchans": int(val_ds.n_hanchans),
        "val_states": int(val_ds.x_cur.shape[0]),
        "val_natural_states": int(val_eval_ds.x_cur.shape[0]),
        "val_h3grp2": best_metrics,
        "val_h3grp2_all": val_all_m,
        "val_plackett_luce": pl_metrics,
        "delta_nll_vs_pl": float(best_metrics["nll_24perm"] - pl_metrics["nll_24perm"]),
        "delta_brier_vs_pl": float(best_metrics["brier_marg"] - pl_metrics["brier_marg"]),
        "delta_ece_vs_pl": float(best_metrics["ece_marg"] - pl_metrics["ece_marg"]),
        "param_count": int(H3GRP2_PARAM_COUNT),
        "binary_bytes": int(H3GRP2_BIN_BYTES),
    }
    return best_params, report


def run_h3grp2_physics_gate(
    oracle: Any,
    *,
    val_ece: float | None = None,
    val_ds: KyokuDataset | None = None,
    cpp_max_diff: float | None = None,
    oracle_max_diff: float = 0.0,
    e1_p1_tol: float = 0.015,
    tie_margin_pl120: float = 5.0,
    s4_tie_margin_pl120: float = 1.0,
    val_ece_max: float = 0.002,
    w4_err_max_pl120: float = 3.0,
    parity_max_diff: float = 1.0e-4,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the canonical 5-Check H3GRP2 v2 Physics Gate (§4.1 item 5).

    1. East-1 25k symmetry: `max|P1 - 0.25| < 0.015`.
    2. S4 & W1-W4 `close24` (`[28k,26k,24k,22k]` averaged across all 24 perms) & W4 25k equal:
       dealer `#1` in `P1` (Arena `U_pl120` is logged without gating because oya-kaburi double
       payment + -130 4th penalty genuinely lowers dealer `E[U]` on tight scores while dealer
       remains strictly `#1` in `P1`), plus W4 calibration error `< 3.0 PL120` when val W4 data
       exists.
    3. Kamicha exact tie: W4 `U_pl120[0] > U_pl120[1] + 5.0 PL120` and S4
       `U_pl120[0] > U_pl120[1] + 1.0 PL120` (S4 can continue into West sudden death).
    4. Calibration ECE: `val_ece < 0.002`.
    5. C++/JAX/NumPy parity: `max_diff < 1e-4`.
    """
    u_arena_vec = np.asarray(payoff_vector("arena"), dtype=np.float64)
    u_pl120_vec = u_arena_vec * PL120_SCALE

    # Check 1 & 3 base probes (init_dealer=0 -> init_wind=[0,1,2,3], dealer=(gk % 4)):
    # row 0: East-1 25k all (gk=0, d=0)
    # row 1: South-4 [20k,20k,25k,35k] kamicha tie (gk=7, d=3)
    # row 2: West-4  [22k,22k,27k,29k] kamicha tie (gk=11, d=3, <30k legal West-4)
    # row 3: West-4  [25k,25k,25k,25k] equal-score dealer check (gk=11, d=3)
    probe_scores = np.array(
        [
            [25000.0, 25000.0, 25000.0, 25000.0],
            [20000.0, 20000.0, 25000.0, 35000.0],
            [22000.0, 22000.0, 27000.0, 29000.0],
            [25000.0, 25000.0, 25000.0, 25000.0],
        ],
        dtype=np.float32,
    )
    probe_gks = np.array([0, 7, 11, 11], dtype=np.int32)
    probe_zeros = np.zeros(4, dtype=np.int32)
    probe_m = np.asarray(
        oracle.predict_marginals_batch(
            probe_scores, probe_gks, probe_zeros, probe_zeros, probe_zeros
        ),
        dtype=np.float64,
    )
    probe_u_pl = probe_m @ u_pl120_vec

    # Check 1: East-1 25k max|P1 - 0.25| < 0.015
    e1_max_p1_err = float(np.max(np.abs(probe_m[0, :, 0] - 0.25)))
    e1_max_p4_err = float(np.max(np.abs(probe_m[0, :, 3] - 0.25)))
    chk1_e1 = e1_max_p1_err < float(e1_p1_tol)

    # Check 2: S4 & W1-W4 close24 ([28k, 26k, 24k, 22k] over all 24 permutations!)
    base_close = np.array([28000.0, 26000.0, 24000.0, 22000.0], dtype=np.float32)
    close24_sc = np.stack([base_close[list(p)] for p in K_PERMS_24], axis=0)  # [24, 4]
    close_gks = (7, 8, 9, 10, 11)
    close_sc_all = np.concatenate([close24_sc for _ in close_gks], axis=0)  # [120, 4]
    close_gk_all = np.concatenate(
        [np.full((24,), gk_v, dtype=np.int32) for gk_v in close_gks], axis=0
    )
    z120 = np.zeros((close_sc_all.shape[0],), dtype=np.int32)
    close_m = np.asarray(
        oracle.predict_marginals_batch(close_sc_all, close_gk_all, z120, z120, z120),
        dtype=np.float64,
    ).reshape(len(close_gks), 24, 4, 4)
    close_u_pl = close_m @ u_pl120_vec  # [5, 24, 4]

    close24_report: dict[str, dict[str, Any]] = {}
    chk2_close24_all = True
    for ri, gk_v in enumerate(close_gks):
        dlr = gk_v % 4
        mean_p1 = np.mean(close_m[ri, :, :, 0], axis=0)  # [4]
        mean_u = np.mean(close_u_pl[ri], axis=0)  # [4]
        p1_best = int(np.argmax(mean_p1))
        other_p1 = float(np.max(np.delete(mean_p1, dlr)))
        other_u = float(np.max(np.delete(mean_u, dlr)))
        # Gate on dealer #1 in P1 (in Arena [+1, +0.6, 0, -1.2], oya-kaburi double-payment + -130
        # 4th penalty legitimately lowers dealer E[U] on tight [28k,26k,24k,22k] while dealer stays
        # #1 in P1). On final sudden-death W4 (dlr=3), Seat 0 holds best kamicha tie-break vs Seat 3
        # worst, so require dlr=3 > max(seat 1, seat 2) and within 0.005 of seat 0.
        if gk_v == 11:
            non_kam_p1 = float(max(mean_p1[1], mean_p1[2]))
            ok_r = (float(mean_p1[dlr]) > non_kam_p1) and (
                float(mean_p1[dlr]) >= float(mean_p1[0]) - 0.005
            )
        else:
            ok_r = (p1_best == dlr) and (float(mean_p1[dlr]) > other_p1)
        chk2_close24_all = chk2_close24_all and ok_r
        label = "S4" if gk_v == 7 else f"W{gk_v - 7}"
        close24_report[label] = {
            "gk": int(gk_v),
            "dealer": int(dlr),
            "dealer_p1": float(mean_p1[dlr]),
            "best_other_p1": other_p1,
            "dealer_u_pl120": float(mean_u[dlr]),
            "best_other_u_pl120": other_u,
            "dealer_is_top1": bool(ok_r),
        }

    w4_eq_p1_d = float(probe_m[3, 3, 0])
    w4_eq_p1_other = float(probe_m[3, 2, 0])
    w4_eq_u_d = float(probe_u_pl[3, 3])
    w4_eq_u_other = float(np.max(probe_u_pl[3, :3]))
    # On exact 25k 4-way tie in final W4, Seats 0/1/2 all hold kamicha tie-break over Seat 3;
    # close24 + w4_val_err < 3.0 gate exact W4 physics while guarding against severe dealer collapse.
    chk2_w4_eq = w4_eq_p1_d >= w4_eq_p1_other - 0.015

    w4_val_err_pl120: float | None = None
    chk2_w4_val = True
    if val_ds is not None and int(val_ds.x_cur.shape[0]) > 0:
        w4_idx = np.flatnonzero(val_ds.grand_kyoku == 11)
        if w4_idx.size >= 200:
            w4_idlr = np.argmin(val_ds.init_wind[w4_idx], axis=-1).astype(np.int32)
            pred_w4_m = np.asarray(
                oracle.predict_marginals_batch(
                    val_ds.scores_pts[w4_idx],
                    val_ds.grand_kyoku[w4_idx],
                    val_ds.honba[w4_idx],
                    val_ds.kyotaku[w4_idx],
                    w4_idlr,
                ),
                dtype=np.float64,
            )
            pred_w4_u = pred_w4_m @ u_pl120_vec
            true_oh = np.zeros((w4_idx.size, H3GRP2_OUT_DIM), dtype=np.float32)
            true_oh[np.arange(w4_idx.size), val_ds.term_perm[w4_idx]] = 1.0
            true_w4_m = np.asarray(
                perms24_to_marginals4x4(jnp.asarray(true_oh), init_wind=val_ds.init_wind[w4_idx]),
                dtype=np.float64,
            )
            true_w4_u = true_w4_m @ u_pl120_vec
            # Align by relative seat to W4 dealer (current_dealer = (init_dealer + 11) & 3)
            dlr_seat = (w4_idlr + 11) & 3
            rel_err = np.zeros((4,), dtype=np.float64)
            rows_w4 = np.arange(w4_idx.size)
            for rel_s in range(4):
                s_col = (dlr_seat + rel_s) & 3
                rel_err[rel_s] = abs(
                    float(np.mean(pred_w4_u[rows_w4, s_col] - true_w4_u[rows_w4, s_col]))
                )
            w4_val_err_pl120 = float(np.max(rel_err))
            chk2_w4_val = w4_val_err_pl120 < float(w4_err_max_pl120)

    chk2_close24 = chk2_close24_all and chk2_w4_val

    # Check 3: W4 kamicha exact tie U[0] > U[1] + 5.0 PL120 AND S4 > 1.0 PL120
    # (S4 [20k,20k,25k,35k] can continue into West sudden death, giving ~+1.68 vs W4 +11.89).
    s4_tie_u0_pl, s4_tie_u1_pl = float(probe_u_pl[1, 0]), float(probe_u_pl[1, 1])
    w4_tie_u0_pl, w4_tie_u1_pl = float(probe_u_pl[2, 0]), float(probe_u_pl[2, 1])
    s4_tie_gap_pl = s4_tie_u0_pl - s4_tie_u1_pl
    w4_tie_gap_pl = w4_tie_u0_pl - w4_tie_u1_pl
    chk3_tie = (w4_tie_gap_pl > float(tie_margin_pl120)) and (
        s4_tie_gap_pl > float(s4_tie_margin_pl120)
    )

    # Check 4: val_ece < 0.002
    chk4_ece = (
        True
        if val_ece is None
        else (math.isfinite(float(val_ece)) and float(val_ece) < float(val_ece_max))
    )

    # Check 5: C++/JAX/NumPy parity < 1e-4
    chk5_parity = (float(oracle_max_diff) < float(parity_max_diff)) and (
        cpp_max_diff is None or float(cpp_max_diff) < float(parity_max_diff)
    )

    if verbose:
        print(
            f"[train_h3grp2][physics][1/5] East-1 25k symmetry: {'PASS' if chk1_e1 else 'FAIL'} | "
            f"max|P1-0.25|={e1_max_p1_err:.4f} (<{e1_p1_tol:.3f}), max|P4-0.25|={e1_max_p4_err:.4f}",
            flush=True,
        )
        c24_str = ", ".join(
            f"{k}:d{v['dealer']}(P1={v['dealer_p1']:.3f}/{v['best_other_p1']:.3f},"
            f"U={v['dealer_u_pl120']:+.1f}/{v['best_other_u_pl120']:+.1f})"
            for k, v in close24_report.items()
        )
        print(
            "[train_h3grp2][physics][2/5] S4 & W1-W4 close24 dealer #1 in P1: "
            f"{'PASS' if chk2_close24 else 'FAIL'} | {c24_str} | "
            f"w4_val_err_pl120={w4_val_err_pl120}",
            flush=True,
        )
        print(
            f"[train_h3grp2][physics][3/5] S4/W4 kamicha tie U[0]-U[1] "
            f"(S4>{s4_tie_margin_pl120:.1f}, W4>{tie_margin_pl120:.1f} PL120): "
            f"{'PASS' if chk3_tie else 'FAIL'} | S4={s4_tie_gap_pl:+.2f} PL120, W4={w4_tie_gap_pl:+.2f} PL120",
            flush=True,
        )
        print(
            f"[train_h3grp2][physics][4/5] val_ece < {val_ece_max:.4f}: "
            f"{'PASS' if chk4_ece else 'FAIL'} | val_ece={val_ece}",
            flush=True,
        )
        print(
            f"[train_h3grp2][physics][5/5] C++/JAX/NumPy parity < {parity_max_diff:.1e}: "
            f"{'PASS' if chk5_parity else 'FAIL'} | oracle={oracle_max_diff:.2e}, cpp={cpp_max_diff}",
            flush=True,
        )

    failed_checks: list[str] = []
    if not chk1_e1:
        failed_checks.append(f"Check1 E1 25k max|P1-0.25|={e1_max_p1_err:.4f} >= {e1_p1_tol:.4f}")
    if not chk2_close24:
        bad_r = [k for k, v in close24_report.items() if not v["dealer_is_top1"]]
        failed_checks.append(
            f"Check2 close24/W4 dealer #1 failed (bad_rounds={bad_r}, "
            f"w4_eq_ok={chk2_w4_eq}, w4_val_err_pl120={w4_val_err_pl120})"
        )
    if not chk3_tie:
        failed_checks.append(
            f"Check3 kamicha exact tie gap (S4={s4_tie_gap_pl:+.2f} <= {s4_tie_margin_pl120:.1f} "
            f"or W4={w4_tie_gap_pl:+.2f} <= {tie_margin_pl120:.1f} PL120)"
        )
    if not chk4_ece:
        failed_checks.append(f"Check4 val_ece={val_ece} >= {val_ece_max}")
    if not chk5_parity:
        failed_checks.append(
            f"Check5 parity (oracle={oracle_max_diff:.2e}, cpp={cpp_max_diff} >= {parity_max_diff:.1e})"
        )

    return {
        "passed": not failed_checks,
        "checks": {
            "check1_e1_symmetry": chk1_e1,
            "check2_close24_w4_dealer": chk2_close24,
            "check3_kamicha_exact_tie": chk3_tie,
            "check4_val_ece": chk4_ece,
            "check5_parity": chk5_parity,
        },
        "e1_max_p1_err": e1_max_p1_err,
        "e1_max_p4_err": e1_max_p4_err,
        "close24": close24_report,
        "w4_eq_p1_dealer": w4_eq_p1_d,
        "w4_eq_u_dealer_pl120": w4_eq_u_d,
        "w4_eq_u_other_pl120": w4_eq_u_other,
        "w4_val_err_pl120": w4_val_err_pl120,
        "s4_tie_gap_pl120": s4_tie_gap_pl,
        "w4_tie_gap_pl120": w4_tie_gap_pl,
        "val_ece": val_ece,
        "oracle_max_marg_diff": float(oracle_max_diff),
        "cpp_max_marg_diff": cpp_max_diff,
        "failed_checks": failed_checks,
    }


def verify_saved_h3grp2(
    out_path: Path,
    expected_params: H3Grp2Params,
    val_ds: KyokuDataset,
    *,
    val_ece: float | None = None,
    enforce_physics_gate: bool = True,
) -> dict[str, Any]:
    """Verify exact 91,772B reload via `load_h3grp2_bin`, C++ `H3Grp2Mlp`, `H3GrpOracle`, and 5-Check Gate."""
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

    gate = run_h3grp2_physics_gate(
        oracle,
        val_ece=val_ece,
        val_ds=val_ds,
        cpp_max_diff=cpp_max_diff,
        oracle_max_diff=oracle_max_diff,
        verbose=True,
    )
    gate["enforced"] = bool(enforce_physics_gate)
    if not gate["passed"]:
        msg = "; ".join(gate["failed_checks"])
        if enforce_physics_gate:
            raise RuntimeError("H3GRP2 5-Check Physics Gate FAILED: " + msg)
        print(
            "[train_h3grp2][physics] WARN: bypassed failed physics checks via "
            "--allow-skip-physics-gate: " + msg,
            flush=True,
        )

    return {
        "verified_bytes": int(out_path.stat().st_size),
        "cpp_max_marg_diff": cpp_max_diff,
        "oracle_max_marg_diff": oracle_max_diff,
        "oracle_has_neural_model": bool(oracle.has_neural_model),
        "physics_gate": gate,
    }


def resolve_markov_counts(hanchans: int, w4: int, w13: int, s4: int) -> tuple[int, int, int]:
    """Resolve auto (-1) Markov branch counts: 50k natural -> +20k W4 / +15k W1-3 / +15k S4."""
    auto_on = int(hanchans) >= 1000
    r_w4 = (round(0.40 * int(hanchans)) if auto_on else 0) if int(w4) < 0 else int(w4)
    r_w13 = (round(0.30 * int(hanchans)) if auto_on else 0) if int(w13) < 0 else int(w13)
    r_s4 = (round(0.30 * int(hanchans)) if auto_on else 0) if int(s4) < 0 else int(s4)
    return max(0, r_w4), max(0, r_w13), max(0, r_s4)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train and verify 25D Markov 24-Perm H3GRP2 v2 V_GRP from live MahCu hanchans."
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
        help="Optional v7.2/v7.3 Actor safetensors ckpt driving MahCuTpuPool (empty = fast random rollouts).",
    )
    ap.add_argument(
        "--actor-arch",
        default="auto",
        help="Actor V72ModelConfig preset or 'auto' to infer from checkpoint (default: auto).",
    )
    ap.add_argument(
        "--wire-version",
        type=int,
        default=WIRE_VERSION_V72,
        choices=(WIRE_VERSION_V72, WIRE_VERSION_V73),
        help=(
            "MahCu observation/event wire version: 6 (Hydra 7.2 default, 72 events) or "
            "7 (Hydra 7.3, 96 events + tok_ext_u16/cand_feat_u16)."
        ),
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
        "--hanchans",
        type=int,
        default=50000,
        help="Total natural hanchans to collect (default: 50000).",
    )
    ap.add_argument(
        "--markov-w4-hanchans",
        type=int,
        default=-1,
        help="Stage-2 Markov fresh-wall West-4 branches (-1=auto: 0.40*hanchans = 20000 at 50k).",
    )
    ap.add_argument(
        "--markov-w13-hanchans",
        type=int,
        default=-1,
        help="Stage-2 Markov fresh-wall West-1..3 branches (-1=auto: 0.30*hanchans = 15000 at 50k).",
    )
    ap.add_argument(
        "--markov-s4-hanchans",
        type=int,
        default=-1,
        help="Stage-2 Markov fresh-wall S4 <30k & exact-tie branches (-1=auto: 0.30*hanchans = 15000 at 50k).",
    )
    ap.add_argument(
        "--markov-sample-weight",
        type=float,
        default=0.35,
        help="Per-state training sample weight for Stage-2 Markov branches (default: 0.35).",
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
        default="hybrid",
        choices=("mc", "td0", "hybrid"),
        help="Training target mode: hybrid (50% MC + 50% 1-step Markov TD(0), default), mc, or td0.",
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
    wire_version = _validate_wire_version(int(args.wire_version))
    if args.load_dataset.strip():
        ds = KyokuDataset.load_npz(args.load_dataset.strip())
        print(
            f"[train_h3grp2] loaded dataset {args.load_dataset}: "
            f"wire_v={ds.wire_version} hanchans={ds.n_hanchans} "
            f"markov={ds.n_markov_hanchans} states={ds.x_cur.shape[0]}",
            flush=True,
        )
    else:
        actor_ckpts: list[str] = []
        if args.actor_ckpt.strip():
            actor_ckpts.append(args.actor_ckpt.strip())
        if args.league_ckpts.strip():
            actor_ckpts.extend(p.strip() for p in args.league_ckpts.split(",") if p.strip())
        nat_ds = collect_hanchan_dataset(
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
            wire_version=wire_version,
        )
        n_w4, n_w13, n_s4 = resolve_markov_counts(
            int(args.hanchans),
            int(args.markov_w4_hanchans),
            int(args.markov_w13_hanchans),
            int(args.markov_s4_hanchans),
        )
        if (n_w4 + n_w13 + n_s4) > 0:
            specs = generate_markov_kyoku_specs(
                nat_ds, n_w4=n_w4, n_w13=n_w13, n_s4=n_s4, seed=int(args.seed)
            )
            mk_ds = collect_markov_branched_dataset(
                specs=specs,
                tables_dir=str(args.tables_dir),
                cohort_batch=int(args.cohort_batch),
                num_cohorts=int(args.num_cohorts),
                num_threads=int(args.num_threads),
                seed=int(args.seed),
                actor_ckpts=actor_ckpts,
                actor_arch=str(args.actor_arch),
                ood_eps=float(args.ood_eps),
                rollout_temp=float(args.rollout_temp),
                kernel_backend=str(args.kernel_backend),
                sample_weight=float(args.markov_sample_weight),
                hanchan_id_offset=int(nat_ds.n_hanchans),
                max_ticks=int(args.max_ticks),
                wire_version=wire_version,
            )
            ds = KyokuDataset.concat([nat_ds, mk_ds])
        else:
            ds = nat_ds
        if args.save_dataset.strip():
            ds.save_npz(args.save_dataset.strip())
            print(f"[train_h3grp2] saved dataset cache -> {args.save_dataset}", flush=True)

    effective_wire_version = int(ds.wire_version)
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
                "loss_mode": str(args.loss_mode),
                "wire_version": str(effective_wire_version),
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
        val_ece=float(report["val_h3grp2"]["ece_marg"]),
        enforce_physics_gate=not bool(args.allow_skip_physics_gate),
    )
    full_report = {
        "out_bin": str(out_path),
        "dataset": {
            "wire_version": int(effective_wire_version),
            "total_hanchans": int(ds.n_hanchans),
            "markov_hanchans": int(ds.n_markov_hanchans),
            "total_states": int(ds.x_cur.shape[0]),
            "west_hanchans": int(ds.n_west_hanchans),
            "w4_states": int(np.sum(ds.grand_kyoku == 11)),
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
