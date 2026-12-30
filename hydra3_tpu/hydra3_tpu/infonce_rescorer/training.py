from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as st_load_numpy

from ..config import (
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    default_max_events_for_wire,
)
from ..safetensors_io import (
    ParamsDict,
    count_params,
    get_git_sha,
    load_safetensors_metadata,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from .config import (
    RESCORER_VERSION,
    InfoNCERescorerConfig,
    expected_infonce_rescorer_specs,
    infonce_param_allows_wd,
)
from .scoring import detect_duplicate_negatives, score_worlds


def infonce_loss_and_metrics(
    scores: jax.Array,  # [G, 1 + K_neg] f32 (index 0 = w_true)
    *,
    score_offset: jax.Array | None = None,  # [G, 1 + K_neg] f32 (e.g. log_w_mis / log_w_base)
    world_valid: jax.Array | None = None,  # [G, 1 + K_neg] bool/u8
    dup_neg_mask: jax.Array | None = None,  # [G, K_neg] bool (True => duplicate of w_true)
    label_smoothing: float = 0.02,
    center_residual: bool = False,
    exclude_dup_neg: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Masked InfoNCE cross-entropy (`target=0`) with duplicate multiplicity preservation & stats.

    Default `exclude_dup_neg=False` preserves exact duplicate-of-positive multiplicity in the
    denominator (Report #6 §9.5, Lean Theorem #109) while still reporting `dup_neg_frac`
    telemetry; pass `exclude_dup_neg=True` only for legacy duplicate-exclusion ablations.

    When `score_offset` is provided, optimizes `s_total = stop_gradient(score_offset) + scores`
    so residual scoring trains with zero gradient flowing through the external offset. Requires
    pure cross-entropy (`label_smoothing == 0.0`) so residual scoring cannot shrink against the
    offset; set `center_residual=True` to zero-mean center `scores` over `cand_ok` (Theorem #11).
    """
    sc_res = scores.astype(jnp.float32)
    off: jax.Array | None = None
    if score_offset is not None:
        off = jax.lax.stop_gradient(score_offset.astype(jnp.float32))
        if off.shape != sc_res.shape:
            raise ValueError(
                f"score_offset shape {off.shape} must match scores shape {sc_res.shape}"
            )
        if float(label_smoothing) > 0.0:
            raise ValueError(
                "Residual InfoNCE with score_offset requires label_smoothing == 0.0 "
                f"(got {float(label_smoothing)!r}); non-zero smoothing shrinks the residual "
                "against the calibrated offset."
            )
    G, K_all = sc_res.shape
    if K_all < 2:
        raise ValueError(f"InfoNCE requires at least 2 candidates (1 true + >=1 neg), got {K_all}")
    K_neg = K_all - 1

    if world_valid is None:
        valid_cand = jnp.ones((G, K_all), dtype=jnp.bool_)
    else:
        valid_cand = world_valid.astype(jnp.bool_)

    dup_b: jax.Array | None = dup_neg_mask.astype(jnp.bool_) if dup_neg_mask is not None else None
    if dup_b is not None and bool(exclude_dup_neg):
        neg_ok = valid_cand[:, 1:] & (~dup_b)
    else:
        neg_ok = valid_cand[:, 1:]

    true_ok = valid_cand[:, 0]
    n_valid_neg = jnp.sum(neg_ok.astype(jnp.int32), axis=-1)  # [G]
    row_active = true_ok & (n_valid_neg >= jnp.int32(1))
    row_f = row_active.astype(jnp.float32)
    n_act = jnp.maximum(jnp.sum(row_f), jnp.float32(1.0))
    if dup_b is not None:
        dup_frac = jnp.sum(dup_b.astype(jnp.float32) * row_f[:, None]) / jnp.maximum(
            jnp.sum(row_f) * jnp.float32(dup_b.shape[1]), jnp.float32(1.0)
        )
    else:
        dup_frac = jnp.float32(0.0)
    cand_ok = jnp.concatenate([jnp.ones((G, 1), dtype=jnp.bool_), neg_ok], axis=1)
    cand_eff = cand_ok & row_active[:, None]
    neg_eff = neg_ok & row_active[:, None]
    n_cand_f = jnp.maximum(jnp.sum(cand_ok.astype(jnp.float32), axis=-1, keepdims=True), 1.0)

    if center_residual:
        r_mean = (
            jnp.sum(jnp.where(cand_eff, sc_res, jnp.float32(0.0)), axis=-1, keepdims=True)
            / n_cand_f
        )
        sc_res = jnp.where(cand_eff, sc_res - r_mean, jnp.float32(0.0))

    sc_raw = sc_res + off if off is not None else sc_res
    sc = jnp.where(cand_eff, sc_raw, jnp.float32(0.0))

    masked_sc = jnp.where(cand_ok, sc, jnp.float32(-1.0e30))
    mx = jnp.max(masked_sc, axis=-1, keepdims=True)
    shifted = jnp.where(cand_ok, sc - mx, jnp.float32(-1.0e30))
    ex = jnp.where(cand_ok, jnp.exp(jnp.maximum(shifted, jnp.float32(-80.0))), jnp.float32(0.0))
    sum_ex = jnp.maximum(jnp.sum(ex, axis=-1, keepdims=True), jnp.float32(1.0e-30))
    log_p = jnp.where(cand_ok, sc - (mx + jnp.log(sum_ex)), jnp.float32(0.0))
    probs = jnp.where(cand_ok, ex / sum_ex, jnp.float32(0.0))

    eps_ls = jnp.float32(max(0.0, min(0.5, float(label_smoothing))))
    is_pos = jax.nn.one_hot(jnp.zeros((G,), dtype=jnp.int32), K_all, dtype=jnp.float32)
    tgt = jnp.where(
        cand_ok,
        (jnp.float32(1.0) - eps_ls) * is_pos + eps_ls / n_cand_f,
        jnp.float32(0.0),
    )
    row_loss = -jnp.sum(tgt * log_p, axis=-1)  # [G]
    loss = jnp.sum(jnp.where(row_active, row_loss, jnp.float32(0.0))) / n_act

    # Exact 1-indexed rank of w_true among active candidates (ties broken conservatively)
    sc_true = sc[:, 0:1]
    n_ge = jnp.sum((neg_ok & (sc[:, 1:] >= sc_true)).astype(jnp.int32), axis=-1)
    true_rank = jnp.float32(1.0) + n_ge.astype(jnp.float32)
    top1 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(1.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    top5 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(5.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    top16 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(16.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    mean_rank = jnp.sum(jnp.where(row_active, true_rank, jnp.float32(0.0))) / n_act

    # Kish ESS / N_valid over the softmax posterior across valid candidates
    ess = jnp.float32(1.0) / jnp.maximum(jnp.sum(probs * probs, axis=-1), jnp.float32(1.0e-30))
    ess_frac_row = ess / n_cand_f[:, 0]
    ess_frac = jnp.sum(jnp.where(row_active, ess_frac_row, jnp.float32(0.0))) / n_act

    sc_neg_mean = jnp.sum(jnp.where(neg_eff, sc[:, 1:], jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(neg_eff.astype(jnp.float32)), jnp.float32(1.0)
    )
    sc_true_mean = jnp.sum(jnp.where(row_active, sc[:, 0], jnp.float32(0.0))) / n_act
    sc_mean_all = jnp.sum(jnp.where(cand_eff, sc, jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(cand_eff.astype(jnp.float32)), jnp.float32(1.0)
    )
    sc_var = jnp.sum(jnp.where(cand_eff, (sc - sc_mean_all) ** 2, jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(cand_eff.astype(jnp.float32)), jnp.float32(1.0)
    )

    metrics = {
        "nce_loss": loss,
        "top1": top1,
        "top5": top5,
        "top16": top16,
        "mean_true_rank": mean_rank,
        "ess_frac": ess_frac,
        "dup_neg_frac": dup_frac,
        "valid_neg_mean": jnp.mean(n_valid_neg.astype(jnp.float32)),
        "active_rows": jnp.sum(row_f),
        "score_true_mean": sc_true_mean,
        "score_neg_mean": sc_neg_mean,
        "score_std": jnp.sqrt(jnp.maximum(sc_var, jnp.float32(0.0))),
        "k_neg": jnp.float32(K_neg),
    }
    return loss, metrics


class InfoNCEOptState(NamedTuple):
    """AdamW optimizer state for the Path C1 InfoNCE world rescorer."""

    step: jax.Array
    adam_m: ParamsDict
    adam_v: ParamsDict


def init_infonce_opt_state(params: ParamsDict) -> InfoNCEOptState:
    """Initialize zero FP32 AdamW first and second moment buffers."""
    return InfoNCEOptState(
        step=jnp.int32(0),
        adam_m={k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()},
        adam_v={k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()},
    )


def infonce_train_step(
    params: ParamsDict,
    opt_state: InfoNCEOptState,
    cfg: InfoNCERescorerConfig,
    encoded_hero: jax.Array,
    worlds_all: jax.Array,
    world_phys_u32: jax.Array | None = None,
    *,
    score_offset: jax.Array | None = None,
    world_valid: jax.Array | None = None,
    lr: jax.Array,
    rng: jax.Array | None = None,
    dropout_rate: float | None = None,
    label_smoothing: float = 0.02,
    center_residual: bool = False,
    exclude_dup_neg: bool = False,
    wd: float = 0.01,
    max_grad_norm: float = 1.0,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1.0e-8,
) -> tuple[ParamsDict, InfoNCEOptState, dict[str, jax.Array]]:
    """Run one masked InfoNCE AdamW step with duplicate multiplicity preservation & NaN skip."""
    dr = float(cfg.dropout if dropout_rate is None else dropout_rate)
    dup_neg = detect_duplicate_negatives(worlds_all)

    def _loss_fn(p: ParamsDict) -> tuple[jax.Array, dict[str, jax.Array]]:
        sc = score_worlds(
            p,
            cfg,
            encoded_hero,
            worlds_all,
            world_phys_u32=world_phys_u32,
            dropout_rate=dr,
            rng=rng,
        )
        return infonce_loss_and_metrics(
            sc,
            score_offset=score_offset,
            world_valid=world_valid,
            dup_neg_mask=dup_neg,
            label_smoothing=label_smoothing,
            center_residual=center_residual,
            exclude_dup_neg=exclude_dup_neg,
        )

    (_, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)

    sum_sq = jnp.float32(0.0)
    has_nf = jnp.bool_(False)
    for g in grads.values():
        gf = g.astype(jnp.float32)
        has_nf = has_nf | (~jnp.all(jnp.isfinite(gf)))
        sum_sq = sum_sq + jnp.sum(gf * gf)
    has_nf = has_nf | (~jnp.isfinite(sum_sq))
    grad_norm = jnp.sqrt(jnp.maximum(sum_sq, jnp.float32(0.0)))

    max_gn = float(max_grad_norm)
    clip = jnp.where(
        has_nf,
        jnp.float32(0.0),
        jnp.where(
            (max_gn > 0.0) & (grad_norm > max_gn) & (grad_norm > 1.0e-12),
            jnp.float32(max_gn) / jnp.maximum(grad_norm, jnp.float32(1.0e-12)),
            jnp.float32(1.0),
        ),
    )

    step_next = opt_state.step + jnp.int32(1)
    step_out = jnp.where(has_nf, opt_state.step, step_next)
    t_f = jnp.maximum(step_next, jnp.int32(1)).astype(jnp.float32)
    bc1_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta1) ** t_f))
    bc2_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta2) ** t_f))
    lr_f = jnp.asarray(lr, dtype=jnp.float32)
    b1 = jnp.float32(beta1)
    b2 = jnp.float32(beta2)
    eps_f = jnp.float32(eps)

    new_params: ParamsDict = {}
    new_m: ParamsDict = {}
    new_v: ParamsDict = {}
    for k, w in params.items():
        wf = w.astype(jnp.float32)
        g = jnp.where(has_nf, jnp.float32(0.0), grads[k].astype(jnp.float32)) * clip
        m_n = b1 * opt_state.adam_m[k] + (jnp.float32(1.0) - b1) * g
        v_n = b2 * opt_state.adam_v[k] + (jnp.float32(1.0) - b2) * (g * g)
        wd_k = jnp.float32(wd) if infonce_param_allows_wd(k) else jnp.float32(0.0)
        upd = (m_n * bc1_inv) / (jnp.sqrt(v_n * bc2_inv) + eps_f) + wd_k * wf
        w_n = wf - lr_f * upd
        new_params[k] = jnp.where(has_nf, w, w_n.astype(w.dtype))
        new_m[k] = jnp.where(has_nf, opt_state.adam_m[k], m_n)
        new_v[k] = jnp.where(has_nf, opt_state.adam_v[k], v_n)

    metrics["grad_norm"] = grad_norm
    metrics["nonfinite"] = has_nf.astype(jnp.float32)
    return new_params, InfoNCEOptState(step=step_out, adam_m=new_m, adam_v=new_v), metrics


def _parse_bool_meta(val: str) -> bool:
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no", ""):
        return False
    raise ValueError(f"Invalid boolean metadata value: {val!r}")


def save_infonce_rescorer(
    path: str | Path,
    params: dict[str, jax.Array],
    cfg: InfoNCERescorerConfig,
    meta: dict[str, str] | None = None,
    wire_version: int | None = None,
    *,
    constructive_tenpai: bool | None = None,
    safebayes_residual_eta: float | None = None,
    exclude_dup_neg: bool | None = None,
    score_offset_mode: str | None = None,
) -> None:
    """Atomically write FP32 InfoNCE rescorer safetensors with full config metadata."""
    specs = expected_infonce_rescorer_specs(cfg)
    missing = [k for k in specs if k not in params]
    extra = [k for k in params if (not k.startswith("_")) and (k not in specs)]
    if missing or extra:
        raise KeyError(
            f"InfoNCE rescorer param key mismatch on save: missing={missing[:6]}, extra={extra[:6]}"
        )
    meta_in = meta or {}
    wv = (
        int(wire_version)
        if wire_version is not None
        else int(meta_in.get("wire_version", WIRE_VERSION_V72))
    )
    if wv not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
        raise ValueError(
            f"Unsupported wire_version={wv!r} on InfoNCE rescorer save "
            f"(expected {WIRE_VERSION_V72}, {WIRE_VERSION_V73}, or {WIRE_VERSION_V8})"
        )
    ct_bool = (
        bool(constructive_tenpai)
        if constructive_tenpai is not None
        else (
            _parse_bool_meta(meta_in["constructive_tenpai"])
            if "constructive_tenpai" in meta_in
            else False
        )
    )
    ex_dup_bool = (
        bool(exclude_dup_neg)
        if exclude_dup_neg is not None
        else (
            _parse_bool_meta(meta_in["exclude_dup_neg"]) if "exclude_dup_neg" in meta_in else False
        )
    )
    som_val = (
        str(score_offset_mode).strip()
        if score_offset_mode is not None
        else str(meta_in.get("score_offset_mode", "none")).strip()
    ) or "none"
    if som_val not in ("none", "log_w_mis_exact", "log_w_base_exact"):
        raise ValueError(
            f"Unsupported score_offset_mode={som_val!r} on InfoNCE rescorer save "
            "(expected 'none', 'log_w_mis_exact', or 'log_w_base_exact')"
        )
    eta_val = (
        float(safebayes_residual_eta)
        if safebayes_residual_eta is not None
        else float(meta_in.get("safebayes_residual_eta", "0.0"))
    )
    if not math.isfinite(eta_val):
        raise ValueError(
            f"safebayes_residual_eta must be finite on InfoNCE rescorer save, got {eta_val!r}"
        )
    if eta_val == 0.0:
        eta_val = 0.0

    np_dict = params_to_numpy_f32(params)
    for k, shape in specs.items():
        if tuple(np_dict[k].shape) != shape:
            raise ValueError(
                f"InfoNCE rescorer shape mismatch on save for {k!r}: {np_dict[k].shape} != {shape}"
            )

    full_meta: dict[str, str] = {
        "rescorer_version": RESCORER_VERSION,
        "actor_width": str(cfg.actor_width),
        "width": str(cfg.width),
        "depth": str(cfg.depth),
        "heads": str(cfg.heads),
        "ff_dim": str(cfg.ff_dim),
        "dropout": f"{float(cfg.dropout):.6f}",
        "rms_eps": f"{float(cfg.rms_eps):.12g}",
        "use_physics_feats": "1" if cfg.use_physics_feats else "0",
        "constructive_tenpai": "true" if ct_bool else "false",
        "exclude_dup_neg": "true" if ex_dup_bool else "false",
        "score_offset_mode": som_val,
        "safebayes_residual_eta": str(eta_val),
        "param_count": str(count_params(np_dict)),
        "git_sha": get_git_sha(),
    }
    if meta:
        full_meta.update({str(k): str(v) for k, v in meta.items()})
    full_meta["use_physics_feats"] = "1" if cfg.use_physics_feats else "0"
    full_meta["constructive_tenpai"] = "true" if ct_bool else "false"
    full_meta["exclude_dup_neg"] = "true" if ex_dup_bool else "false"
    full_meta["score_offset_mode"] = som_val
    full_meta["safebayes_residual_eta"] = str(eta_val)
    full_meta["wire_version"] = str(wv)
    full_meta["max_events"] = str(default_max_events_for_wire(wv))
    save_safetensors_numpy(path, np_dict, metadata=full_meta)


def load_infonce_rescorer(
    path: str | Path,
) -> tuple[dict[str, jax.Array], InfoNCERescorerConfig, dict[str, str]]:
    """Load InfoNCE rescorer parameters, reconstructed `InfoNCERescorerConfig`, and metadata."""
    meta = load_safetensors_metadata(path)
    if "rescorer_version" in meta and meta["rescorer_version"] != RESCORER_VERSION:
        raise ValueError(
            f"Unsupported rescorer_version={meta['rescorer_version']!r} in {path} "
            f"(expected {RESCORER_VERSION!r})"
        )
    cfg = InfoNCERescorerConfig(
        actor_width=int(meta.get("actor_width", 512)),
        width=int(meta.get("width", 256)),
        depth=int(meta.get("depth", 2)),
        heads=int(meta.get("heads", 4)),
        ff_dim=int(meta.get("ff_dim", 768)),
        dropout=float(meta.get("dropout", 0.2)),
        rms_eps=float(meta.get("rms_eps", 1.0e-6)),
        use_physics_feats=bool(int(meta.get("use_physics_feats", "0"))),
    )
    raw = st_load_numpy(str(path))
    specs = expected_infonce_rescorer_specs(cfg)
    missing = [k for k in specs if k not in raw]
    extra = [k for k in raw if k not in specs]
    if missing or extra:
        raise KeyError(
            f"InfoNCE rescorer key mismatch in {path}: missing={missing[:6]}, extra={extra[:6]}"
        )
    params: dict[str, jax.Array] = {}
    for k, shape in specs.items():
        arr = raw[k]
        if arr.dtype != np.float32 or tuple(arr.shape) != shape:
            raise ValueError(
                f"InfoNCE tensor {k!r} mismatch in {path}: ({arr.shape}, {arr.dtype}) != "
                f"({shape}, float32)"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in InfoNCE tensor {k!r} ({path})")
        params[k] = jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32)
    return params, cfg, meta
