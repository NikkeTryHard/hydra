"""Report #9 Wave B search-to-actor distillation TPU trainer."""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from hydra3_v8.distill.wave_b.targets import (
    _DATA_KEYS,
    DISTILL_MODES,
    _mean_fkl_top1,
    is_trainable_param,
    masked_categorical_fkl_loss,
    validate_wave_b_seed,
)


@dataclass(frozen=True)
class DistillConfig:
    """Hyperparameters for Wave B B1 soft-target FKL + `g5120` anchor distillation."""

    mode: str = "full_actor"
    lr: float = 5.0e-6
    b1: float = 0.9
    b2: float = 0.95
    weight_decay: float = 0.0
    max_grad_norm: float = 0.5
    lambda_anc: float = 1.0
    batch_size: int = 128
    epochs: int = 2
    anchor_kl_stop: float = 0.015
    eval_every_steps: int = 16
    seed: int = 759001


@dataclass(frozen=True)
class DistillRunResult:
    """Output bundle from one Wave B distillation run (`full_actor` or `scorer_only`)."""

    params: dict[str, Any]
    mode: str
    steps_run: int
    early_stopped: bool
    stop_reason: str
    final_ov_kl: float
    final_anchor_kl: float
    best_anchor_kl: float
    history: tuple[dict[str, float], ...]


def make_stratified_batches(
    ov_data: Mapping[str, np.ndarray],
    anc_data: Mapping[str, np.ndarray],
    *,
    batch_size: int,
    epochs: int,
    lambda_anc: float,
    seed: int,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield static-shape 50/50 stratified minibatches (overrides `w_i`, anchors `lambda_anc`)."""
    validate_wave_b_seed(seed, label="distill_seed")
    n_ov, n_anc = int(ov_data["tok_pub"].shape[0]), int(anc_data["tok_pub"].shape[0])
    if batch_size < 2 or batch_size % 2 != 0 or epochs < 1 or n_ov < 1 or n_anc < 1:
        raise ValueError(f"Invalid batching: B={batch_size}, ep={epochs}, {n_ov}, {n_anc}")
    b_h, rng = batch_size // 2, np.random.default_rng(seed)
    opt = [k for k in ("tok_ext", "cand_feat") if k in ov_data and k in anc_data]
    ks, is_ov = (*_DATA_KEYS, "target_q", *opt), np.arange(batch_size) < b_h
    aw, ap, apos = np.full((b_h,), float(lambda_anc), np.float32), rng.permutation(n_anc), 0
    for _ in range(epochs):
        op, opos = rng.permutation(n_ov), 0
        for _ in range(max(1, math.ceil(n_ov / b_h))):
            while op.size - opos < b_h:
                op, opos = np.concatenate([op[opos:], rng.permutation(n_ov)]), 0
            while ap.size - apos < b_h:
                ap, apos = np.concatenate([ap[apos:], rng.permutation(n_anc)]), 0
            oi, ai = op[opos : opos + b_h], ap[apos : apos + b_h]
            opos, apos = opos + b_h, apos + b_h
            mb = {
                k: np.ascontiguousarray(np.concatenate([ov_data[k][oi], anc_data[k][ai]]))
                for k in ks
            }
            ow = np.asarray(ov_data["weights"][oi], np.float32)
            mb["weights"], mb["is_override"] = np.ascontiguousarray(np.concatenate([ow, aw])), is_ov
            yield mb


def _make_adamw_tx(cfg: DistillConfig) -> tuple[Any, Any]:
    try:
        optax = importlib.import_module("optax")
        aw = optax.adamw(cfg.lr, cfg.b1, cfg.b2, weight_decay=cfg.weight_decay)
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), aw)
        return tx.init, tx.update
    except ImportError:
        import jax
        import jax.numpy as jnp

        f32 = jnp.float32

        def _init(p: dict[str, Any]) -> Any:
            return jnp.int32(0), jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p)

        def _upd(g: dict[str, Any], st: Any, p: dict[str, Any]) -> tuple[Any, Any]:
            t, b1, b2 = st[0] + jnp.int32(1), f32(cfg.b1), f32(cfg.b2)
            lr, wd = f32(cfg.lr), f32(cfg.weight_decay)
            sq = sum((jnp.sum(x.astype(f32) ** 2) for x in jax.tree.leaves(g)), f32(0.0))
            cs = jnp.minimum(
                f32(1.0), f32(cfg.max_grad_norm) / jnp.maximum(jnp.sqrt(sq), f32(1e-12))
            )
            bc1, bc2 = f32(1.0) - b1 ** t.astype(f32), f32(1.0) - b2 ** t.astype(f32)
            gc = jax.tree.map(lambda x: x.astype(f32) * cs, g)
            mn = jax.tree.map(lambda m, x: b1 * m + (f32(1.0) - b1) * x, st[1], gc)
            vn = jax.tree.map(lambda v, x: b2 * v + (f32(1.0) - b2) * (x * x), st[2], gc)
            u = jax.tree.map(
                lambda m, v, pk: (
                    -lr * ((m / bc1) / (jnp.sqrt(v / bc2) + f32(1e-8)) + wd * pk.astype(f32))
                ).astype(pk.dtype),
                mn,
                vn,
                p,
            )
            return u, (t, mn, vn)

        return _init, _upd


def _fwd_logits(params: dict[str, Any], cfg: Any, mb: Mapping[str, Any], kops: Any) -> Any:
    import jax.numpy as jnp
    from hydra3_tpu.model import forward_model
    from jax import lax

    def _bf(x: Any) -> Any:
        return (
            None
            if x is None
            else (
                lax.bitcast_convert_type(x, jnp.bfloat16)
                if x.dtype == jnp.uint16
                else x.astype(jnp.bfloat16)
            )
        )

    ev, el = (mb["events_u32"], mb["event_lens"]) if cfg.enable_event_gru else (None, None)
    te = _bf(mb.get("tok_ext")) if getattr(cfg, "has_tok_ext", False) else None
    cf = _bf(mb.get("cand_feat")) if getattr(cfg, "has_cand_feat", False) else None
    lc = jnp.maximum(mb["legal_counts"].astype(jnp.int32), jnp.int32(1))
    kw: dict[str, Any] = {
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": mb["desc_bk"],
        "legal_counts": lc,
    }
    kw.update(tokens_ext_bf16=te, cand_feat_bf16=cf, return_dense_bk=True, skip_value_head=True)
    kw.update(skip_belief_heads=True, skip_q_pub_head=True, kernel_ops=kops)
    out = forward_model(params, cfg, _bf(mb["tok_pub"]), **kw)
    assert out.action_logits is not None
    return out.action_logits.astype(jnp.float32)


def predict_actor_logits_batched(
    params: Mapping[str, Any],
    cfg: Any,
    data: Mapping[str, np.ndarray],
    *,
    batch_size: int = 128,
    kernel_ops: dict[str, Any] | None = None,
    sharding: Any = None,
) -> np.ndarray:
    """Run static-batch actor forward pass returning FP32 action logits `[N, 32]`."""
    import jax

    @jax.jit
    def _fwd(p: dict[str, Any], b: Mapping[str, Any]) -> jax.Array:
        return _fwd_logits(p, cfg, b, kernel_ops)

    n_tot = int(data["tok_pub"].shape[0])
    keys = [k for k in (*_DATA_KEYS, "tok_ext", "cand_feat") if k in data]
    p_clean, parts = {k: v for k, v in params.items() if not k.startswith("_")}, []
    for off in range(0, n_tot, batch_size):
        end = min(n_tot, off + batch_size)
        m, mb = end - off, {}
        for k in keys:
            a = data[k]
            if m == batch_size:
                mb[k] = np.ascontiguousarray(a[off:end])
            else:
                mb[k] = np.full(
                    (batch_size, *a.shape[1:]),
                    -1 if k == "desc_bk" else int(k == "legal_counts"),
                    a.dtype,
                )
                mb[k][:m] = a[off:end]
        lg = _fwd(p_clean, jax.device_put(mb, sharding) if sharding is not None else mb)
        parts.append(np.asarray(jax.device_get(lg), dtype=np.float32)[:m])
    return np.concatenate(parts, axis=0)


def predict_actor_probs_batched(
    params: Mapping[str, Any],
    cfg: Any,
    data: Mapping[str, np.ndarray],
    *,
    batch_size: int = 128,
    kernel_ops: dict[str, Any] | None = None,
    sharding: Any = None,
) -> np.ndarray:
    """Run static-batch masked actor forward pass returning exact FP32 probs `[N, 32]`."""
    lg = predict_actor_logits_batched(
        params, cfg, data, batch_size=batch_size, kernel_ops=kernel_ops, sharding=sharding
    ).astype(np.float64)
    lc = np.asarray(data["legal_counts"], dtype=np.int32).reshape(-1)
    valid = np.arange(lg.shape[-1], dtype=np.int32)[None, :] < lc[:, None]
    mlg = np.where(valid, lg, -1.0e30)
    mx = np.max(mlg, axis=-1, keepdims=True)
    ex = np.where(valid, np.exp(np.where(valid, lg - mx, -1.0e9)), 0.0)
    return (ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1.0e-30)).astype(np.float32)


def distill_actor_tpu(
    params: Mapping[str, Any],
    cfg: Any,
    ov_data: Mapping[str, np.ndarray],
    anc_data: Mapping[str, np.ndarray],
    distill_cfg: DistillConfig,
    *,
    eval_anc_data: Mapping[str, np.ndarray] | None = None,
    kernel_ops: dict[str, Any] | None = None,
    sharding: Any = None,
) -> DistillRunResult:
    """Run stratified 50/50 soft-target FKL + `g5120` anchor distillation on TPU or CPU."""
    import jax
    import jax.numpy as jnp

    if (mode := str(distill_cfg.mode)) not in DISTILL_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {DISTILL_MODES}")
    clean = {k: jnp.asarray(v) for k, v in params.items() if not k.startswith("_")}
    train_p = {k: v for k, v in clean.items() if is_trainable_param(k, mode)}
    frozen_p = {k: v for k, v in clean.items() if not is_trainable_param(k, mode)}
    if not train_p:
        raise ValueError(f"No trainable parameters matched mode={mode!r}")
    init_opt, upd_opt = _make_adamw_tx(distill_cfg)
    opt_state = init_opt(train_p)
    if sharding is not None:
        train_p, frozen_p, opt_state = jax.device_put((train_p, frozen_p, opt_state), sharding)

    @jax.jit
    def _step(tp: dict[str, Any], fp: dict[str, Any], st: Any, mb: Mapping[str, Any]) -> Any:
        def _loss(tc: dict[str, Any]) -> tuple[jax.Array, dict[str, jax.Array]]:
            lg = _fwd_logits({**fp, **tc}, cfg, mb, kernel_ops)
            loss, kr = masked_categorical_fkl_loss(
                lg, mb["target_q"], mb["legal_counts"], mb["weights"]
            )
            ov_m, f32 = mb["is_override"], jnp.float32
            wo = jnp.where(ov_m, mb["weights"], f32(0.0))
            okl = jnp.sum(wo * kr) / jnp.maximum(jnp.sum(wo), f32(1e-30))
            akl = jnp.sum(jnp.where(~ov_m, kr, f32(0.0))) / jnp.maximum(
                jnp.sum((~ov_m).astype(f32)), f32(1.0)
            )
            return loss, {"loss": loss, "ov_kl": okl, "anc_kl": akl}

        (_, met), grads = jax.value_and_grad(_loss, has_aux=True)(tp)
        upd, st_n = upd_opt(grads, st, tp)
        return {k: tp[k] + upd[k] for k in tp}, st_n, met

    ev_anc, bs = (anc_data if eval_anc_data is None else eval_anc_data), distill_cfg.batch_size
    k_ev, kl_stop = max(1, int(distill_cfg.eval_every_steps)), float(distill_cfg.anchor_kl_stop)
    tot_s = distill_cfg.epochs * max(1, math.ceil(int(ov_data["tok_pub"].shape[0]) / (bs // 2)))
    pkw = {"batch_size": bs, "kernel_ops": kernel_ops, "sharding": sharding}
    hist: list[dict[str, float]] = []
    # Snapshot initial p0 trainable weights (anchor_kl == 0.0) so early-stop on eval 1 rolls back safely.
    best_tp: dict[str, Any] = dict(train_p)
    best_akl = final_okl = final_akl = 0.0
    early, stop_r, steps = False, "completed", 0
    bkw = {"batch_size": bs, "epochs": distill_cfg.epochs, "lambda_anc": distill_cfg.lambda_anc}
    for mb in make_stratified_batches(ov_data, anc_data, seed=distill_cfg.seed, **bkw):
        mb_d = jax.device_put(mb, sharding) if sharding is not None else mb
        train_p, opt_state, met = _step(train_p, frozen_p, opt_state, mb_d)
        steps, final_okl = steps + 1, float(met["ov_kl"])
        rec = {
            "step": float(steps),
            "loss": float(met["loss"]),
            "ov_kl": final_okl,
            "batch_anc_kl": float(met["anc_kl"]),
        }
        if steps % k_ev == 0 or steps == tot_s:
            ps = predict_actor_probs_batched({**frozen_p, **train_p}, cfg, ev_anc, **pkw)
            final_akl = rec["eval_anc_kl"] = _mean_fkl_top1(ev_anc["target_q"], ps)[0]
            if final_akl > kl_stop:
                early, stop_r = True, "anchor_kl_exceeded"
                hist.append(rec)
                break
            best_tp, best_akl = dict(train_p), final_akl
        hist.append(rec)
    chosen = best_tp if early else train_p
    r = ({**frozen_p, **chosen}, mode, steps, early, stop_r, final_okl, final_akl, best_akl)
    return DistillRunResult(*r, tuple(hist))
