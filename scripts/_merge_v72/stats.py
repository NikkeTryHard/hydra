"""Task-vector diagnostics, calibration statistics, and RegMean++ sequencing (MRG-3)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from make_soup_v72 import SIMBAV2_RMS_EPS

from .io import project_s3_equiv_numpy
from .merge_ops import (
    DEFAULT_REGMEAN_ALPHA,
    REGMEAN_ALPHA_MAX,
    REGMEAN_ALPHA_MIN,
    RegMeanLayerSpec,
    _layer_group,
    _to_out_in_f64,
    build_regmean_layer_plan,
    merge_slerp_tensors,
    regmean_merge_linear_f64,
    regmean_merge_s3_red5_f64,
)


def compute_task_vector_diagnostics(
    anchor_tensors: Mapping[str, np.ndarray],
    branch_tensors_list: Sequence[Mapping[str, np.ndarray]],
    branch_names: Sequence[str],
) -> dict[str, Any]:
    """Compute per-group and global FP64 task-vector norms and pairwise cosines."""
    keys = sorted(anchor_tensors)
    n_branches = len(branch_tensors_list)
    deltas: list[dict[str, np.ndarray]] = [
        {
            k: bt[k].astype(np.float64, copy=False)
            - anchor_tensors[k].astype(np.float64, copy=False)
            for k in keys
        }
        for bt in branch_tensors_list
    ]

    anchor_norm_sq = sum(float(np.sum(anchor_tensors[k].astype(np.float64) ** 2)) for k in keys)
    anchor_norm = math.sqrt(max(anchor_norm_sq, 1.0e-30))
    branch_norms = [
        math.sqrt(max(sum(float(np.sum(d[k] * d[k])) for k in keys), 0.0)) for d in deltas
    ]

    pairs: list[dict[str, Any]] = []
    for i in range(n_branches):
        for j in range(i + 1, n_branches):
            dot = sum(float(np.sum(deltas[i][k] * deltas[j][k])) for k in keys)
            denom = max(branch_norms[i] * branch_norms[j], 1.0e-30)
            cos_v = max(-1.0, min(1.0, dot / denom))
            pairs.append(
                {
                    "branch_a": branch_names[i],
                    "branch_b": branch_names[j],
                    "task_vec_cos": cos_v,
                    "angle_deg": math.degrees(math.acos(cos_v)),
                }
            )

    groups = sorted({_layer_group(k) for k in keys})
    group_cos: dict[str, float] = {}
    for grp in groups:
        g_keys = [k for k in keys if _layer_group(k) == grp]
        vals: list[float] = []
        for i in range(n_branches):
            for j in range(i + 1, n_branches):
                ni = math.sqrt(max(sum(float(np.sum(deltas[i][k] ** 2)) for k in g_keys), 0.0))
                nj = math.sqrt(max(sum(float(np.sum(deltas[j][k] ** 2)) for k in g_keys), 0.0))
                if ni <= 1.0e-30 or nj <= 1.0e-30:
                    continue
                dot = sum(float(np.sum(deltas[i][k] * deltas[j][k])) for k in g_keys)
                vals.append(max(-1.0, min(1.0, dot / (ni * nj))))
        if vals:
            group_cos[grp] = float(sum(vals) / len(vals))

    return {
        "anchor_l2": anchor_norm,
        "branch_task_l2": dict(zip(branch_names, branch_norms)),
        "branch_rel_l2": {
            name: norm / anchor_norm for name, norm in zip(branch_names, branch_norms)
        },
        "pairs": pairs,
        "group_mean_cos": group_cos,
    }


def _rmsnorm_np(x: np.ndarray, gamma: np.ndarray, eps: float = 1.0e-5) -> np.ndarray:
    rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * rstd * gamma


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_np(x)


def _gram_and_mean_from_acts(acts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(acts, dtype=np.float64).reshape(-1, acts.shape[-1])
    n = max(x.shape[0], 1)
    gram = (x.T @ x) / float(n)
    mean = np.mean(x, axis=0)
    return gram, mean


def _block_attnres_np(
    sources: Sequence[np.ndarray], q: np.ndarray, eps: float = 1.0e-5
) -> np.ndarray:
    if len(sources) == 1:
        return sources[0]
    xs = np.stack(sources, axis=0)  # [M, B, S, W]
    rstd = 1.0 / np.sqrt(np.mean(xs * xs, axis=-1) + eps)
    logits = np.sum(xs * q, axis=-1) * rstd
    alpha = _softmax_np(logits, axis=0)
    return np.sum(alpha[..., None] * xs, axis=0)


def _attnres_source_slots(sub: int) -> list[int]:
    block = sub // 4
    slots = [0] + [4 * b for b in range(1, block + 1)]
    if sub not in slots:
        slots.append(sub)
    return slots


def _build_cal_prefix_stats_fn(
    cal_batches: Sequence[Mapping[str, np.ndarray]],
) -> Callable[
    [Mapping[str, np.ndarray], RegMeanLayerSpec],
    tuple[list[np.ndarray], list[np.ndarray] | None] | None,
]:
    """Sequential pure-NumPy prefix activation collector for RegMean++ on ``--cal-npz`` states."""

    def _run_prefix_to_layer(
        params: Mapping[str, np.ndarray],
        batch: Mapping[str, np.ndarray],
        target_key: str,
    ) -> tuple[np.ndarray, np.ndarray | None] | None:
        if "tok_pub" not in batch:
            return None
        tok_pub = np.asarray(batch["tok_pub"], dtype=np.float64)
        if tok_pub.ndim != 3:
            raise ValueError(f"cal_npz tok_pub must be 3D [B, 39, C], got {tok_pub.shape}")
        B, S, _C = tok_pub.shape
        if target_key == "stem.w":
            return _gram_and_mean_from_acts(tok_pub)
        if target_key == "stem.w_ext":
            if "tok_ext" not in batch:
                return None
            return _gram_and_mean_from_acts(np.asarray(batch["tok_ext"], dtype=np.float64))

        res = tok_pub @ params["stem.w"].astype(np.float64).T
        if "stem.w_ext" in params and "tok_ext" in batch:
            res = (
                res
                + np.asarray(batch["tok_ext"], dtype=np.float64)
                @ params["stem.w_ext"].astype(np.float64).T
            )
        if "stem.pos_emb" in params:
            res = res + params["stem.pos_emb"].astype(np.float64)[None, :S, :]
        if "stem.gamma" in params:
            res = _rmsnorm_np(res, params["stem.gamma"].astype(np.float64))

        W = res.shape[-1]
        has_ar = "attnres.q.0" in params
        res_hist: list[np.ndarray] = [res]

        layer_ids = sorted(
            int(k.split(".")[1])
            for k in params
            if k.startswith("layers.") and k.endswith(".w_qgkv") and k.split(".")[1].isdigit()
        )
        for l_idx in layer_ids:
            sub_a = 2 * l_idx
            sub_f = 2 * l_idx + 1
            attn_in = (
                _block_attnres_np(
                    [res_hist[s] for s in _attnres_source_slots(sub_a)],
                    params[f"attnres.q.{sub_a}"].astype(np.float64),
                )
                if (has_ar and f"attnres.q.{sub_a}" in params)
                else res_hist[-1]
            )
            ln_attn = (
                _rmsnorm_np(attn_in, params[f"layers.{l_idx}.gamma_pre_attn"].astype(np.float64))
                if f"layers.{l_idx}.gamma_pre_attn" in params
                else attn_in
            )
            if target_key == f"layers.{l_idx}.w_qgkv":
                return _gram_and_mean_from_acts(ln_attn)

            qgkv = ln_attn @ params[f"layers.{l_idx}.w_qgkv"].astype(np.float64).T
            head_dim = 64 if (W % 64 == 0 and W >= 64) else W
            n_heads = W // head_dim
            q_raw = qgkv[:, :, 0:W].reshape(B, S, n_heads, head_dim)
            g_gate = qgkv[:, :, W : 2 * W].reshape(B, S, n_heads, head_dim)
            k_raw = qgkv[:, :, 2 * W : 3 * W].reshape(B, S, n_heads, head_dim)
            v_val = qgkv[:, :, 3 * W : 4 * W].reshape(B, S, n_heads, head_dim)
            if f"layers.{l_idx}.gamma_q" in params:
                q_raw = _rmsnorm_np(
                    q_raw,
                    params[f"layers.{l_idx}.gamma_q"].astype(np.float64).reshape(n_heads, head_dim),
                )
            if f"layers.{l_idx}.gamma_k" in params:
                k_raw = _rmsnorm_np(
                    k_raw,
                    params[f"layers.{l_idx}.gamma_k"].astype(np.float64).reshape(n_heads, head_dim),
                )
            scores = np.einsum("brhd,bchd->bhrc", q_raw, k_raw) / math.sqrt(float(head_dim))
            probs = _softmax_np(scores, axis=-1)
            o_raw = np.einsum("bhrc,bchd->brhd", probs, v_val)
            attn_gated = (o_raw * _sigmoid_np(g_gate)).reshape(B, S, W)
            if target_key == f"layers.{l_idx}.w_o":
                return _gram_and_mean_from_acts(attn_gated)

            delta_attn = attn_gated @ params[f"layers.{l_idx}.w_o"].astype(np.float64).T
            res_next_a = (
                delta_attn if (has_ar and (sub_a % 4 == 0)) else (res_hist[-1] + delta_attn)
            )
            res_hist.append(res_next_a)

            ffn_in = (
                _block_attnres_np(
                    [res_hist[s] for s in _attnres_source_slots(sub_f)],
                    params[f"attnres.q.{sub_f}"].astype(np.float64),
                )
                if (has_ar and f"attnres.q.{sub_f}" in params)
                else res_hist[-1]
            )
            ln_ffn = (
                _rmsnorm_np(ffn_in, params[f"layers.{l_idx}.gamma_pre_ffn"].astype(np.float64))
                if f"layers.{l_idx}.gamma_pre_ffn" in params
                else ffn_in
            )
            if target_key == f"layers.{l_idx}.w_gate_up":
                return _gram_and_mean_from_acts(ln_ffn)

            ffn_gu = ln_ffn @ params[f"layers.{l_idx}.w_gate_up"].astype(np.float64).T
            f_dim = ffn_gu.shape[-1] // 2
            ffn_act = _silu_np(ffn_gu[:, :, :f_dim]) * ffn_gu[:, :, f_dim:]
            if target_key == f"layers.{l_idx}.w_down":
                return _gram_and_mean_from_acts(ffn_act)

            delta_ffn = ffn_act @ params[f"layers.{l_idx}.w_down"].astype(np.float64).T
            res_hist.append(res_hist[-1] + delta_ffn)

        enc = (
            _rmsnorm_np(res_hist[-1], params["final_norm.gamma"].astype(np.float64))
            if "final_norm.gamma" in params
            else res_hist[-1]
        )
        if target_key in (
            "belief.w_b1_tile",
            "belief.w_b2_wait",
            "belief.w_b2_danger",
            "reading.w_tile_dpts",
        ):
            return _gram_and_mean_from_acts(enc[:, 0 : min(34, S), :])
        if target_key == "belief.w_b1_seat" and S >= 39:
            return _gram_and_mean_from_acts(enc[:, 35:39, :])
        if target_key == "reading.w_opp_seat" and S >= 38:
            return _gram_and_mean_from_acts(enc[:, 35:38, :])
        if target_key == "belief.w_b1_red5" and S >= 23:
            suit_grams = np.stack(
                [_gram_and_mean_from_acts(enc[:, face, :])[0] for face in (4, 13, 22)],
                axis=0,
            )
            return suit_grams, None
        if target_key in (
            "critic.w_in",
            "critic.w_sb1",
            "critic.w_sb2",
            "critic.w_rank4",
            "critic.w_hlgauss",
        ):
            if "critic.pma_seeds" not in params:
                return None
            seeds = params["critic.pma_seeds"].astype(np.float64)  # [4, W]
            pma_logits = np.einsum("kw,bsw->bks", seeds, enc) / math.sqrt(float(W))
            pma_w = _softmax_np(pma_logits, axis=-1)
            pooled = np.einsum("bks,bsw->bkw", pma_w, enc).reshape(B, -1)
            if target_key == "critic.w_in":
                return _gram_and_mean_from_acts(pooled)
            h = pooled @ params["critic.w_in"].astype(np.float64).T + params["critic.b_in"].astype(
                np.float64
            )
            h = h / np.sqrt(np.sum(h * h, axis=-1, keepdims=True) + SIMBAV2_RMS_EPS)
            if target_key == "critic.w_sb1":
                return _gram_and_mean_from_acts(h)
            if "critic.w_sb1" in params and "critic.alpha_sb1" in params:
                z1 = _silu_np(h @ params["critic.w_sb1"].astype(np.float64).T)
                a1 = float(np.ravel(params["critic.alpha_sb1"])[0])
                h = h + a1 * z1
                h = h / np.sqrt(np.sum(h * h, axis=-1, keepdims=True) + SIMBAV2_RMS_EPS)
            if target_key == "critic.w_sb2":
                return _gram_and_mean_from_acts(h)
            if "critic.w_sb2" in params and "critic.alpha_sb2" in params:
                z2 = _silu_np(h @ params["critic.w_sb2"].astype(np.float64).T)
                a2 = float(np.ravel(params["critic.alpha_sb2"])[0])
                h = h + a2 * z2
                h = h / np.sqrt(np.sum(h * h, axis=-1, keepdims=True) + SIMBAV2_RMS_EPS)
            if target_key in ("critic.w_rank4", "critic.w_hlgauss"):
                return _gram_and_mean_from_acts(h)
        return None

    def _stats_fn(
        merged_params: Mapping[str, np.ndarray],
        spec: RegMeanLayerSpec,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None] | None:
        grams: list[np.ndarray] = []
        means: list[np.ndarray] = []
        have_all_means = True
        for batch in cal_batches:
            res = _run_prefix_to_layer(merged_params, batch, spec.weight_key)
            if res is None:
                return None
            g, mu = res
            grams.append(g)
            if mu is None:
                have_all_means = False
            else:
                means.append(mu)
        return grams, (means if have_all_means else None)

    return _stats_fn


def _build_npz_gram_stats_fn(
    gram_dicts: Sequence[Mapping[str, np.ndarray]],
) -> Callable[
    [Mapping[str, np.ndarray], RegMeanLayerSpec],
    tuple[list[np.ndarray], list[np.ndarray] | None] | None,
]:
    """Lookup precomputed per-branch Grams and activation means from ``--gram-npz`` archives."""

    def _stats_fn(
        _merged_params: Mapping[str, np.ndarray],
        spec: RegMeanLayerSpec,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None] | None:
        k = spec.weight_key
        grams: list[np.ndarray] = []
        means: list[np.ndarray] = []
        have_all_means = True
        for gd in gram_dicts:
            if spec.s3_red5 and f"{k}__gram_suits" in gd:
                grams.append(np.asarray(gd[f"{k}__gram_suits"], dtype=np.float64))
            elif f"{k}__gram" in gd:
                grams.append(np.asarray(gd[f"{k}__gram"], dtype=np.float64))
            elif k in gd:
                grams.append(np.asarray(gd[k], dtype=np.float64))
            else:
                return None
            if f"{k}__mean" in gd:
                means.append(np.asarray(gd[f"{k}__mean"], dtype=np.float64))
            else:
                have_all_means = False
        return grams, (means if have_all_means else None)

    return _stats_fn


def merge_regmean_tensors(
    anchor_tensors: Mapping[str, np.ndarray],
    branch_tensors_list: Sequence[Mapping[str, np.ndarray]],
    prefix_stats_fn: Callable[
        [Mapping[str, np.ndarray], RegMeanLayerSpec],
        tuple[list[np.ndarray], list[np.ndarray] | None] | None,
    ],
    *,
    weights: Sequence[float] | None = None,
    alpha: float = DEFAULT_REGMEAN_ALPHA,
    project_s3: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run sequential topological RegMean++ merge with exact bias alignment & S3 symmetrization."""
    if not (REGMEAN_ALPHA_MIN <= float(alpha) <= REGMEAN_ALPHA_MAX):
        raise ValueError(
            f"RegMean++ alpha must be in [{REGMEAN_ALPHA_MIN}, {REGMEAN_ALPHA_MAX}], got {alpha}"
        )
    n = len(branch_tensors_list)
    if weights is None:
        w_arr = np.full((n,), 1.0 / float(n), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / float(np.sum(w_arr))

    # Initialize all tensors (including non-linear norms, embeddings, non-Gram layers) via SLERP.
    merged = merge_slerp_tensors(anchor_tensors, branch_tensors_list, weights=w_arr, liti_alpha=1.0)
    if project_s3:
        merged = project_s3_equiv_numpy(merged)

    plan = build_regmean_layer_plan(sorted(anchor_tensors))
    merged_layers: list[str] = []
    bias_aligned_keys: list[str] = []
    skipped_layers: list[str] = []
    shared_bias_shifts: dict[str, np.ndarray] = {}

    for spec in plan:
        stats = prefix_stats_fn(merged, spec)
        if stats is None:
            skipped_layers.append(spec.weight_key)
            continue
        grams_list, means_list = stats
        w_list = [bt[spec.weight_key] for bt in branch_tensors_list]

        if spec.s3_red5:
            merged[spec.weight_key] = regmean_merge_s3_red5_f64(
                w_list, grams_list, w_arr, alpha=alpha
            )
            merged_layers.append(spec.weight_key)
        else:
            b_list = (
                [bt[spec.bias_key] for bt in branch_tensors_list]
                if spec.bias_key is not None
                else None
            )
            w_m, b_m = regmean_merge_linear_f64(
                w_list,
                grams_list,
                w_arr,
                alpha=alpha,
                layout=spec.layout,
                biases_list=b_list,
                means_list=means_list,
            )
            merged[spec.weight_key] = w_m
            merged_layers.append(spec.weight_key)
            if spec.bias_key is not None and b_m is not None:
                merged[spec.bias_key] = b_m
                if means_list is not None:
                    bias_aligned_keys.append(spec.bias_key)
            if spec.shared_bias_group is not None and means_list is not None:
                bg = spec.shared_bias_group
                w_m_oi = _to_out_in_f64(w_m, spec.layout)
                shift = np.zeros(merged[bg].shape, dtype=np.float64)
                for i in range(n):
                    w_i_oi = _to_out_in_f64(w_list[i], spec.layout)
                    mu_i = np.asarray(means_list[i], dtype=np.float64).reshape(-1)
                    shift += float(w_arr[i]) * ((w_i_oi - w_m_oi) @ mu_i).reshape(shift.shape)
                if bg not in shared_bias_shifts:
                    shared_bias_shifts[bg] = shift
                else:
                    shared_bias_shifts[bg] += shift

        if project_s3:
            merged = project_s3_equiv_numpy(merged)

    for bg, total_shift in shared_bias_shifts.items():
        b_avg = sum(
            float(w_arr[i]) * branch_tensors_list[i][bg].astype(np.float64, copy=False)
            for i in range(n)
        )
        merged[bg] = b_avg + total_shift
        bias_aligned_keys.append(bg)

    if project_s3:
        merged = project_s3_equiv_numpy(merged)

    diag = {
        "alpha": float(alpha),
        "merged_linear_layers": merged_layers,
        "bias_aligned_keys": sorted(set(bias_aligned_keys)),
        "skipped_layers": skipped_layers,
    }
    return merged, diag
