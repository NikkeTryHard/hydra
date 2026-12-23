"""15-Min Split-Batch TPU Gradient SNR (`eSNR/s`) & 4-MB Paired Zero-Bias t-Test Harness.

Mirrors CUDA `run_v72_grad_snr_bench` (`hydra3_cpp/cuda/v72/runtime/v72_rl_trainer.cu:2732-4085`)
and implements the Wave-2/Wave-3 VR-3 certification gate:
- Frozen `(actor, privq)` checkpoint (no permanent parameter mutation across arms).
- Warmup lagged VR estimator (`W_warm=8` waves) strictly outside scoring.
- Paired split-batch measurement (`K=24` waves): two strictly independent half-batches `A` and `B`
  per wave (`seed_a = base + 2*k`, `seed_b = base + 2*k + 1`), evaluated on BOTH `vr2_base` and
  each candidate VR-3 arm (`a6a`, `a6b`, `a6c`, `a6a_otb`, `hbspo`) on IDENTICAL rollouts.
- Reports FP64 pooled cosine `rho`, `SNR_B = 2*rho/(1-rho)`, `eSNR/s = SNR_B / wave_sec`,
  wall-time ratio, AND paired mean-gradient zero-bias t-test (`max |z_j| < 2.8`,
  `chi2_ratio < 1.5`) across BOTH `mb=1` (`rho=1`) AND `mb=4` (realistic off-policy PPO clipping).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.config import (  # noqa: E402
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    VR2_AIVAT_CHANNELS,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
    payoff_vector,
)
from hydra3_tpu.model import ParamsDict, forward_model  # noqa: E402
from hydra3_tpu.rl_loss import (  # noqa: E402
    actor_minibatch_loss,
    build_otb_phi_state_11,
    compute_draw_cv37_trace,
    compute_semimdp_gae,
    compute_vr2_trace_and_gram,
    sample_gumbel_actions_dense_bk,
    split_draw_cv37_own_opp,
)
from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_params  # noqa: E402
from hydra3_tpu.tpu_buffers import (  # noqa: E402
    VR3_AIVAT_V28_CHANNELS,
    VR3_OTB_STATE_DIM,
    Vr2AivatEstimator,
)


@dataclass(frozen=True)
class ArmSpec:
    """Configuration for a single VR-3 / D2 benchmark arm."""

    name: str
    aivat_v28: bool = False
    imag_deal_m: int = 4
    imag_deal_anti: bool = False
    aivat_oos_shrink: bool = False
    vr3_opp_cv_4cat: bool = False
    vr3_otb_baseline: bool = False
    draw_cv37_weight: float = 0.0
    use_hbspo: bool = False
    hbspo_eps_mult: float = 1.4
    hbspo_r_max: float = 2.0
    min_esnr_ratio: float = 1.0

    @property
    def aivat_cols(self) -> int:
        return VR3_AIVAT_V28_CHANNELS if self.aivat_v28 else VR2_AIVAT_CHANNELS


ARM_PRESETS: dict[str, ArmSpec] = {
    "vr2_base": ArmSpec(name="vr2_base", min_esnr_ratio=1.0),
    "a6a": ArmSpec(
        name="a6a",
        aivat_v28=True,
        imag_deal_m=8,
        imag_deal_anti=True,
        aivat_oos_shrink=True,
        min_esnr_ratio=1.15,
    ),
    "a6a_otb": ArmSpec(
        name="a6a_otb",
        aivat_v28=True,
        imag_deal_m=8,
        imag_deal_anti=True,
        aivat_oos_shrink=True,
        vr3_otb_baseline=True,
        min_esnr_ratio=1.15,
    ),
    "a6b": ArmSpec(
        name="a6b",
        aivat_v28=True,
        imag_deal_m=8,
        imag_deal_anti=True,
        aivat_oos_shrink=True,
        vr3_opp_cv_4cat=True,
        min_esnr_ratio=1.25,
    ),
    "a6c": ArmSpec(
        name="a6c",
        aivat_v28=True,
        imag_deal_m=8,
        imag_deal_anti=True,
        aivat_oos_shrink=True,
        vr3_opp_cv_4cat=True,
        draw_cv37_weight=0.25,
        min_esnr_ratio=1.30,
    ),
    "hbspo": ArmSpec(
        name="hbspo",
        use_hbspo=True,
        hbspo_eps_mult=1.4,
        hbspo_r_max=2.0,
        min_esnr_ratio=1.0,
    ),
}


def flatten_params_f64(
    tree: Mapping[str, Any],
    keys: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, slice]]:
    """Flatten a parameter/gradient dict deterministically to 1D FP64 with per-key slices."""
    ordered = list(keys) if keys is not None else sorted(tree)
    parts: list[np.ndarray] = []
    slices: dict[str, slice] = {}
    off = 0
    for k in ordered:
        arr = np.asarray(tree[k], dtype=np.float64).reshape(-1)
        n = int(arr.size)
        slices[k] = slice(off, off + n)
        parts.append(arr)
        off += n
    if not parts:
        return np.zeros((0,), dtype=np.float64), ordered, slices
    return np.concatenate(parts, axis=0), ordered, slices


def compute_split_batch_snr(
    grads_a: Sequence[np.ndarray],
    grads_b: Sequence[np.ndarray],
    wave_secs: Sequence[float],
) -> dict[str, float]:
    """Compute exact FP64 split-batch cosine `rho`, `SNR_B`, and `eSNR/s` over K waves."""
    k_cnt = len(grads_a)
    if k_cnt == 0 or len(grads_b) != k_cnt or len(wave_secs) != k_cnt:
        raise ValueError(
            f"Expected matching non-empty sequences, got {k_cnt}, {len(grads_b)}, {len(wave_secs)}"
        )
    dots = np.empty((k_cnt,), dtype=np.float64)
    n2_a = np.empty((k_cnt,), dtype=np.float64)
    n2_b = np.empty((k_cnt,), dtype=np.float64)
    for i in range(k_cnt):
        ga = np.asarray(grads_a[i], dtype=np.float64).reshape(-1)
        gb = np.asarray(grads_b[i], dtype=np.float64).reshape(-1)
        dots[i] = float(np.dot(ga, gb))
        n2_a[i] = float(np.dot(ga, ga))
        n2_b[i] = float(np.dot(gb, gb))

    num = float(np.mean(dots))
    den = 0.5 * float(np.mean(n2_a + n2_b))
    rho = num / max(den, 1.0e-30)
    rho_clip = min(max(rho, -0.999999), 0.999999)
    snr_b = (2.0 * rho_clip) / max(1.0 - rho_clip, 1.0e-12) if rho_clip > 0.0 else 0.0

    # Leave-one-wave-out jackknife SE of pooled rho
    if k_cnt >= 2:
        jk_rhos = np.empty((k_cnt,), dtype=np.float64)
        tot_num = float(np.sum(dots))
        tot_den = 0.5 * float(np.sum(n2_a + n2_b))
        for i in range(k_cnt):
            ni = (tot_num - dots[i]) / float(k_cnt - 1)
            di = (tot_den - 0.5 * (n2_a[i] + n2_b[i])) / float(k_cnt - 1)
            jk_rhos[i] = ni / max(di, 1.0e-30)
        jk_mean = float(np.mean(jk_rhos))
        rho_se = math.sqrt(((k_cnt - 1.0) / float(k_cnt)) * float(np.sum((jk_rhos - jk_mean) ** 2)))
    else:
        rho_se = 0.0

    ws = np.asarray(wave_secs, dtype=np.float64)
    wave_sec_mean = max(float(np.mean(ws)), 1.0e-9)
    wave_sec_p50 = max(float(np.median(ws)), 1.0e-9)
    esnr_per_s = snr_b / wave_sec_mean
    return {
        "k_waves": float(k_cnt),
        "rho": float(rho),
        "rho_se": float(rho_se),
        "snr_b": float(snr_b),
        "wave_ms_mean": float(wave_sec_mean * 1000.0),
        "wave_ms_p50": float(wave_sec_p50 * 1000.0),
        "esnr_per_s": float(esnr_per_s),
        "mean_grad_norm2": float(den),
    }


def compute_paired_zero_bias_test(
    delta_g_waves: Sequence[np.ndarray],
    base_mean_vec: np.ndarray,
    scorer_w_out_slice: slice | None = None,
    *,
    n_rademacher: int = 10,
    seed: int = 2026,
    z_threshold: float = 2.8,
    chi2_threshold: float = 1.5,
) -> dict[str, Any]:
    """Exact paired mean-gradient zero-bias t-test & global chi2-ratio test across K waves.

    Given `Delta_g^(k) = g_wave_cand^(k) - g_wave_base^(k)` on IDENTICAL rollouts, under exact
    zero bias `E[Delta_g^(k)] == 0`. Projects onto:
      (a) pooled baseline signal direction `u_sig`,
      (b) `scorer.w_out` direction (when slice provided),
      (c) `n_rademacher` deterministic unit-norm Rademacher directions.
    Passes iff `max_j |z_j| < z_threshold` (2.8) AND `chi2_ratio < chi2_threshold` (1.5).
    """
    k_cnt = len(delta_g_waves)
    if k_cnt < 2:
        raise ValueError(f"Paired zero-bias test requires K >= 2 waves, got {k_cnt}")
    mat = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in delta_g_waves], axis=0)
    dim = int(mat.shape[1])
    mean_dg = np.mean(mat, axis=0)
    centered = mat - mean_dg[None, :]
    mean_norm2 = float(np.dot(mean_dg, mean_dg))
    cov_trace_over_k = float(np.sum(centered * centered)) / float(k_cnt * (k_cnt - 1))
    if cov_trace_over_k <= 1.0e-30:
        chi2_ratio = 0.0 if mean_norm2 <= 1.0e-30 else float("inf")
    else:
        chi2_ratio = mean_norm2 / cov_trace_over_k

    directions: list[tuple[str, np.ndarray]] = []
    bm = np.asarray(base_mean_vec, dtype=np.float64).reshape(dim)
    bm_norm = float(np.linalg.norm(bm))
    if bm_norm > 1.0e-30:
        directions.append(("u_sig", bm / bm_norm))
    else:
        u0 = np.zeros((dim,), dtype=np.float64)
        u0[0] = 1.0
        directions.append(("u_sig", u0))

    if scorer_w_out_slice is not None:
        w_vec = np.zeros((dim,), dtype=np.float64)
        sub = bm[scorer_w_out_slice]
        sub_norm = float(np.linalg.norm(sub))
        if sub_norm > 1.0e-30:
            w_vec[scorer_w_out_slice] = sub / sub_norm
        else:
            n_sub = int(w_vec[scorer_w_out_slice].size)
            if n_sub > 0:
                w_vec[scorer_w_out_slice] = 1.0 / math.sqrt(float(n_sub))
        if float(np.linalg.norm(w_vec)) > 0.0:
            directions.append(("scorer_w_out", w_vec))

    rng = np.random.default_rng(int(seed))
    inv_sqrt_d = 1.0 / math.sqrt(float(max(dim, 1)))
    for r_idx in range(int(n_rademacher)):
        rad = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(dim,)) * inv_sqrt_d
        directions.append((f"rad_{r_idx}", rad))

    per_dir_z: dict[str, float] = {}
    max_abs_z = 0.0
    for d_name, u_dir in directions:
        proj = mat @ u_dir  # [K]
        m_j = float(np.mean(proj))
        sd_j = float(np.std(proj, ddof=1))
        se_j = sd_j / math.sqrt(float(k_cnt))
        if se_j <= 1.0e-30:
            z_j = 0.0 if abs(m_j) <= 1.0e-15 else float("inf")
        else:
            z_j = m_j / se_j
        per_dir_z[d_name] = float(z_j)
        max_abs_z = max(max_abs_z, abs(z_j))

    passed = bool((max_abs_z < float(z_threshold)) and (chi2_ratio < float(chi2_threshold)))
    return {
        "k_waves": int(k_cnt),
        "max_abs_z": float(max_abs_z),
        "chi2_ratio": float(chi2_ratio),
        "mean_delta_norm2": float(mean_norm2),
        "cov_trace_over_k": float(cov_trace_over_k),
        "per_dir_z": per_dir_z,
        "z_threshold": float(z_threshold),
        "chi2_threshold": float(chi2_threshold),
        "passed": passed,
    }


def _build_rl_cfg_for_arm(base_rl: V72RlConfig, arm: ArmSpec) -> V72RlConfig:
    return dataclasses.replace(
        base_rl,
        aivat_in_rl=True,
        aivat_v28=arm.aivat_v28,
        imag_deal_m=arm.imag_deal_m,
        imag_deal_anti=arm.imag_deal_anti,
        aivat_oos_shrink=arm.aivat_oos_shrink,
        vr3_opp_cv_4cat=arm.vr3_opp_cv_4cat,
        vr3_otb_baseline=arm.vr3_otb_baseline,
        draw_cv37_weight=arm.draw_cv37_weight,
        use_hbspo=arm.use_hbspo,
        hbspo_eps_mult=arm.hbspo_eps_mult,
        hbspo_r_max=arm.hbspo_r_max,
    )


def _make_estimator_for_arm(arm: ArmSpec, base_rl: V72RlConfig) -> Vr2AivatEstimator:
    return Vr2AivatEstimator(
        imag_deal_m=arm.imag_deal_m,
        corr_ridge=base_rl.aivat_ridge,
        ema_beta=base_rl.aivat_ema_beta,
        max_abs_w=base_rl.aivat_max_abs_w,
        aivat_cols=arm.aivat_cols,
        opp_cv4_cat=arm.vr3_opp_cv_4cat,
        draw_cv37_cols=(2 if arm.draw_cv37_weight > 0.0 else 0),
        otb_state_dim=(VR3_OTB_STATE_DIM if arm.vr3_otb_baseline else 0),
        aivat_oos_shrink=arm.aivat_oos_shrink,
    )


def _generate_synthetic_half_batch(
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    privq_params: ParamsDict,
    privq_cfg: V72ModelConfig,
    u4: jax.Array,
    *,
    horizon: int,
    batch_half: int,
    seed: int,
) -> dict[str, jax.Array]:
    """Generate a deterministic self-consistent synthetic half-batch for CPU smoke validation."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    T, B = int(horizon), int(batch_half)
    tok_pub = rng.normal(0.0, 0.25, size=(T, B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    priv_ex = rng.normal(0.0, 0.25, size=(T, B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)
    events = np.zeros((T, B, actor_cfg.max_events), dtype=np.uint32)
    ev_lens = np.ones((T, B), dtype=np.int32)
    desc_bk = np.zeros((T, B, 32, 16), dtype=np.int8)
    lc = np.full((T, B), 4, dtype=np.int32)
    for k in range(4):
        desc_bk[:, :, k, 0] = k
        desc_bk[:, :, k, 1] = 1
    # Mix some riichi (kind=3) and meld (kind=5) states for realistic category coverage
    desc_bk[:, 0::4, 3, 1] = 3
    desc_bk[:, 1::4, 2, 1] = 5

    actor_seat = ((np.arange(T)[:, None] + np.arange(B)[None, :]) & 3).astype(np.int32)
    term_done = np.zeros((T, B), dtype=np.bool_)
    term_done[T - 1, ::2] = True
    kyoku_done = term_done.copy()
    if T >= 2:
        kyoku_done[T // 2, :] = True
    term_rank4 = np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (T, B, 1))
    ds4_pts = rng.normal(0.0, 500.0, size=(T, B, 4)).astype(np.float32)

    # Synthetic zero-mean chance factors correlated with rewards
    aivat20 = rng.normal(0.0, 0.2, size=(T, B, 4, VR2_AIVAT_CHANNELS)).astype(np.float32)
    aivat28 = np.concatenate(
        [aivat20, rng.normal(0.0, 0.2, size=(T, B, 4, 8)).astype(np.float32)], axis=-1
    )
    imag_m4 = (
        rng.normal(0.0, 0.25, size=(T, B, 4, 1)).astype(np.float32) * kyoku_done[:, :, None, None]
    )
    imag_m8 = 0.85 * imag_m4 + 0.15 * rng.normal(0.0, 0.1, size=(T, B, 4, 1)).astype(np.float32)
    imag_m8 = imag_m8 * kyoku_done[:, :, None, None]

    # Exact 37-tile draw luck sample with uniform U_k
    u37 = np.full((T, B, 37), 2, dtype=np.uint8)
    obs37 = rng.integers(0, 37, size=(T, B), dtype=np.int8)
    draw_is_new = (~term_done & ~kyoku_done).astype(np.uint8)
    draw_seat = actor_seat.astype(np.uint8)
    d_hat_true = rng.normal(0.0, 0.15, size=(T, B, 37, 4)).astype(np.float32)
    draw_delta4 = np.asarray(
        compute_draw_cv37_trace(
            jnp.asarray(d_hat_true),
            jnp.asarray(obs37),
            jnp.asarray(u37),
            jnp.asarray(draw_seat),
            jnp.asarray(draw_is_new),
            actor_seat_b=jnp.asarray(actor_seat),
        ),
        dtype=np.float32,
    )

    rewards4 = (
        rng.normal(0.0, 0.15, size=(T, B, 4)).astype(np.float32)
        - 0.35 * aivat28[:, :, :, 0]
        - 0.25 * aivat28[:, :, :, 20]
        - 0.30 * draw_delta4
    )

    tok_pub_j = jnp.asarray(tok_pub, dtype=jnp.bfloat16)
    priv_ex_j = jnp.asarray(priv_ex, dtype=jnp.bfloat16)
    ev_j = jnp.asarray(events)
    evl_j = jnp.asarray(ev_lens)
    dbk_j = jnp.asarray(desc_bk)
    lc_j = jnp.asarray(lc)

    # Evaluate actor behavior policy & privq_ema on flattened [T*B, ...]
    tb = T * B
    a_out = forward_model(
        actor_params,
        actor_cfg,
        tok_pub_j.reshape(tb, SEQ_LEN, PUBLIC_WIRE_WIDTH),
        events_u32=ev_j.reshape(tb, actor_cfg.max_events),
        event_lens=evl_j.reshape(tb),
        desc_bk=dbk_j.reshape(tb, 32, 16),
        legal_counts=lc_j.reshape(tb),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert a_out.action_logits is not None
    ch_local, _, old_lp_bk, _ = sample_gumbel_actions_dense_bk(
        jax.random.PRNGKey(int(seed) & 0xFFFFFFFF),
        a_out.action_logits,
        None,
        lc_j.reshape(tb),
    )

    q_out = forward_model(
        privq_params,
        privq_cfg,
        tok_pub_j.reshape(tb, SEQ_LEN, PUBLIC_WIRE_WIDTH),
        tokens_priv_extra_bf16=priv_ex_j.reshape(tb, SEQ_LEN, PRIV_EXTRA_COLS),
        events_u32=ev_j.reshape(tb, privq_cfg.max_events),
        event_lens=evl_j.reshape(tb),
        desc_bk=dbk_j.reshape(tb, 32, 16),
        legal_counts=lc_j.reshape(tb),
        return_dense_bk=True,
        u4=u4,
        skip_value_head=False,
        skip_belief_heads=True,
    )
    assert q_out.action_logits is not None and q_out.rank4_logits is not None
    q_priv_tb = q_out.action_logits.reshape(T, B, 32)
    old_lp_tb = old_lp_bk.reshape(T, B, 32)
    ch_local_tb = ch_local.reshape(T, B)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, None, :]
    valid_bk = slot_k < lc_j[:, :, None]
    p_old_tb = jnp.where(valid_bk, jnp.exp(old_lp_tb), 0.0)
    p_old_tb = p_old_tb / jnp.maximum(jnp.sum(p_old_tb, axis=-1, keepdims=True), 1.0e-30)
    v_exp_tb = jnp.sum(jnp.where(valid_bk, p_old_tb * q_priv_tb, 0.0), axis=-1)
    ch_mask = slot_k == ch_local_tb[:, :, None]
    q_ch_tb = jnp.sum(jnp.where(ch_mask, q_priv_tb, 0.0), axis=-1)
    v_state_tb = jnp.sum(
        jax.nn.softmax(q_out.rank4_logits[:, 0, :].astype(jnp.float32), axis=-1) * u4[None, :],
        axis=-1,
    ).reshape(T, B)

    # Zero-mean synthetic 4-seat opponent CV deltas
    opp_abs = jnp.asarray(rng.normal(0.0, 0.2, size=(T, B, 4)).astype(np.float32))
    non_act = jnp.arange(4, dtype=jnp.int32)[None, None, :] != jnp.asarray(actor_seat)[:, :, None]
    opp_abs = jnp.where(non_act, opp_abs, 0.0)
    opp_abs = opp_abs - jnp.mean(opp_abs, axis=1, keepdims=True)

    boot_rp = jnp.full((B, 4, 4), 0.25, dtype=jnp.float32)
    gae = compute_semimdp_gae(
        actor_seat=jnp.asarray(actor_seat),
        rewards4=jnp.asarray(rewards4),
        ds4_pts=jnp.asarray(ds4_pts),
        term_done=jnp.asarray(term_done),
        kyoku_done=jnp.asarray(kyoku_done),
        term_rank4_abs=jnp.asarray(term_rank4),
        v_exp=v_exp_tb,
        q_chosen=q_ch_tb,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.95,
    )
    b1_tgt = jnp.zeros((T, B, 4, 37), dtype=jnp.uint8).at[:, :, :, 0].set(1)
    b2_zero = jnp.zeros((T, B, 3, 2), dtype=jnp.uint32)
    return {
        "tok_pub_bf16": tok_pub_j,
        "events_u32": ev_j,
        "event_lens": evl_j,
        "desc_bk": dbk_j,
        "legal_counts": lc_j,
        "chosen_local": ch_local_tb,
        "old_logp": old_lp_tb,
        "ema_logp": old_lp_tb,
        "q_priv": q_priv_tb,
        "v_state": v_state_tb,
        "adv_raw_tb": gae.adv_td,
        "rank4_soft_tgt": gae.rank4_soft_tgt,
        "hlgauss_tgt": gae.hlgauss_tgt,
        "hlgauss_mask": gae.hlgauss_mask,
        "b1_target_u8": b1_tgt,
        "b2_wait_u64": b2_zero,
        "b2_danger_u64": b2_zero,
        "actor_seat_tb": jnp.asarray(actor_seat),
        "term_done_tb": jnp.asarray(term_done),
        "kyoku_done_tb": jnp.asarray(kyoku_done),
        "hero_tb": jnp.ones((T, B), dtype=jnp.bool_),
        "delta21_m4": jnp.concatenate([jnp.asarray(aivat20), jnp.asarray(imag_m4)], axis=-1),
        "delta29_m8": jnp.concatenate([jnp.asarray(aivat28), jnp.asarray(imag_m8)], axis=-1),
        "opp_cv4_abs_tb": opp_abs,
        "draw_cv37_own_opp_tb": split_draw_cv37_own_opp(
            jnp.asarray(draw_delta4), jnp.asarray(draw_seat)
        ),
    }


def _apply_arm_vr(
    hb: Mapping[str, jax.Array],
    arm: ArmSpec,
    est: Vr2AivatEstimator,
    base_rl: V72RlConfig,
    *,
    update_est: bool,
) -> tuple[jax.Array, float]:
    """Run VR-2/VR-3 advantage trace for `arm` using strictly lagged `est` weights."""
    t0 = time.perf_counter()
    delta_ch = hb["delta29_m8"] if arm.aivat_v28 else hb["delta21_m4"]
    opp_tb = hb["opp_cv4_abs_tb"] if arm.vr3_opp_cv_4cat else None
    draw_tb = hb["draw_cv37_own_opp_tb"] if arm.draw_cv37_weight > 0.0 else None
    otb_phi = (
        build_otb_phi_state_11(
            desc_bk_tb=hb["desc_bk"],
            legal_counts_tb=hb["legal_counts"],
            old_lp_tb=hb["old_logp"],
            q_priv_tb=hb["q_priv"],
            v_state_tb=hb["v_state"],
            alpha_q=base_rl.alpha_q_end,
        )
        if arm.vr3_otb_baseline
        else None
    )
    adv_vr, g_xtx, g_xty, g_cnt, _vr_fac, vr3_aux = compute_vr2_trace_and_gram(
        adv_raw_tb=hb["adv_raw_tb"],
        actor_seat_tb=hb["actor_seat_tb"],
        term_done_tb=hb["term_done_tb"],
        kyoku_done_tb=hb["kyoku_done_tb"],
        delta_ch_tb=delta_ch,
        w_lag=jnp.asarray(est.w_lag, dtype=jnp.float32),
        hero_tb=hb["hero_tb"],
        legal_counts_tb=hb["legal_counts"],
        desc_bk_tb=hb["desc_bk"],
        old_lp_tb=hb["old_logp"],
        q_priv_tb=hb["q_priv"],
        ch_local_tb=hb["chosen_local"],
        gamma=base_rl.gamma,
        gae_lambda=base_rl.gae_lambda,
        dr_control_variate=base_rl.dr_control_variate,
        adaptive_dr_cstar=False,
        adv_clip=base_rl.adv_clip,
        alpha_q=base_rl.alpha_q_end,
        opp_cv4_cat_tb=opp_tb,
        draw_cv37_tb=draw_tb,
        otb_phi_state_tb=otb_phi,
        aivat_oos_shrink=arm.aivat_oos_shrink,
        lagged_w_state=(
            jnp.asarray(est.w_state_lag, dtype=jnp.float32) if est.w_state_lag is not None else None
        ),
        gamma_chance_lag=est.gamma_chance_lag if arm.aivat_oos_shrink else None,
        gamma_state_lag=est.gamma_state_lag if arm.aivat_oos_shrink else None,
        return_vr3_aux=True,
    )
    jax.block_until_ready(adv_vr)
    elapsed_s = time.perf_counter() - t0
    if update_est:
        est.update_from_gram(np.asarray(g_xtx), np.asarray(g_xty), float(g_cnt))
        if arm.vr3_otb_baseline and "state_xtx" in vr3_aux:
            est.update_state_from_gram(
                np.asarray(vr3_aux["state_xtx"]),
                np.asarray(vr3_aux["state_xty"]),
                float(vr3_aux["state_cnt"]),
            )
        if arm.aivat_oos_shrink:
            est.update_oos_shrinkage(
                float(vr3_aux["cov_oos_chance"]),
                float(vr3_aux["var_oos_chance"]),
                float(vr3_aux["cov_oos_state"]),
                float(vr3_aux["var_oos_state"]),
            )
    return adv_vr, elapsed_s


def _make_actor_grad_fn(
    actor_cfg: V72ModelConfig,
    arm_rl: V72RlConfig,
):
    """Build a single JIT-compiled chunked actor policy gradient function (< 3 GiB TPU HBM)."""
    has_v73 = bool(actor_cfg.is_v73_wire)

    @jax.jit
    def _grad_fn(
        actor_params: ParamsDict,
        tok: jax.Array,
        tok_ext: jax.Array | None,
        ev: jax.Array,
        evl: jax.Array,
        dbk: jax.Array,
        cf: jax.Array | None,
        lc: jax.Array,
        ch_loc: jax.Array,
        old_lp: jax.Array,
        ema_lp: jax.Array,
        q_priv: jax.Array,
        adv: jax.Array,
        hero: jax.Array,
        rk4: jax.Array,
        hlg_t: jax.Array,
        hlg_m: jax.Array,
        b1: jax.Array,
        b2w: jax.Array,
        b2d: jax.Array,
    ) -> ParamsDict:
        T_sl = int(tok.shape[0])
        B_sl = int(tok.shape[1])
        chunk_t = 4 if (T_sl >= 4 and (T_sl % 4) == 0) else 1
        n_chunks = T_sl // chunk_t
        N_c = chunk_t * B_sl

        def _chunk_grad(c_idx: jax.Array) -> ParamsDict:
            t0 = c_idx * chunk_t
            tok_c = jax.lax.dynamic_slice_in_dim(tok, t0, chunk_t, axis=0)
            ext_c = (
                jax.lax.dynamic_slice_in_dim(tok_ext, t0, chunk_t, axis=0)
                if (has_v73 and tok_ext is not None)
                else None
            )
            ev_c = jax.lax.dynamic_slice_in_dim(ev, t0, chunk_t, axis=0)
            evl_c = jax.lax.dynamic_slice_in_dim(evl, t0, chunk_t, axis=0)
            dbk_c = jax.lax.dynamic_slice_in_dim(dbk, t0, chunk_t, axis=0)
            cf_c = (
                jax.lax.dynamic_slice_in_dim(cf, t0, chunk_t, axis=0)
                if (has_v73 and cf is not None)
                else None
            )
            lc_c = jax.lax.dynamic_slice_in_dim(lc, t0, chunk_t, axis=0)
            ch_c = jax.lax.dynamic_slice_in_dim(ch_loc, t0, chunk_t, axis=0)
            olp_c = jax.lax.dynamic_slice_in_dim(old_lp, t0, chunk_t, axis=0)
            elp_c = jax.lax.dynamic_slice_in_dim(ema_lp, t0, chunk_t, axis=0)
            qp_c = jax.lax.dynamic_slice_in_dim(q_priv, t0, chunk_t, axis=0)
            adv_c = jax.lax.dynamic_slice_in_dim(adv, t0, chunk_t, axis=0)
            hero_c = jax.lax.dynamic_slice_in_dim(hero, t0, chunk_t, axis=0)
            rk4_c = jax.lax.dynamic_slice_in_dim(rk4, t0, chunk_t, axis=0)
            hlg_t_c = jax.lax.dynamic_slice_in_dim(hlg_t, t0, chunk_t, axis=0)
            hlg_m_c = jax.lax.dynamic_slice_in_dim(hlg_m, t0, chunk_t, axis=0)
            b1_c = jax.lax.dynamic_slice_in_dim(b1, t0, chunk_t, axis=0)
            b2w_c = jax.lax.dynamic_slice_in_dim(b2w, t0, chunk_t, axis=0)
            b2d_c = jax.lax.dynamic_slice_in_dim(b2d, t0, chunk_t, axis=0)

            def _loss_fn(p: ParamsDict) -> jax.Array:
                loss, _ = actor_minibatch_loss(
                    p,
                    actor_cfg,
                    arm_rl,
                    tokens_bf16=tok_c.reshape(N_c, SEQ_LEN, PUBLIC_WIRE_WIDTH),
                    tokens_ext_bf16=(
                        ext_c.reshape(N_c, SEQ_LEN, 16) if ext_c is not None else None
                    ),
                    events_u32=ev_c.reshape(N_c, actor_cfg.max_events),
                    event_lens=evl_c.reshape(N_c),
                    desc_bk=dbk_c.reshape(N_c, 32, 16),
                    cand_feat_bf16=(cf_c.reshape(N_c, 32, 16) if cf_c is not None else None),
                    legal_counts=lc_c.reshape(N_c),
                    chosen_local=ch_c.reshape(N_c),
                    old_logp=olp_c.reshape(N_c, 32),
                    ema_logp=elp_c.reshape(N_c, 32),
                    q_priv=qp_c.reshape(N_c, 32),
                    adv_td=adv_c.reshape(N_c),
                    hero_mask=hero_c.reshape(N_c),
                    rank4_soft_tgt=rk4_c.reshape(N_c, 4, 4),
                    hlgauss_tgt=hlg_t_c.reshape(N_c),
                    hlgauss_mask=hlg_m_c.reshape(N_c),
                    b1_target_u8=b1_c.reshape(N_c, 4, 37),
                    b2_wait_u64=b2w_c.reshape(N_c, 3, 2),
                    b2_danger_u64=b2d_c.reshape(N_c, 3, 2),
                    alpha_q=jnp.float32(arm_rl.alpha_q_end),
                    ent_scale=jnp.float32(0.0),
                    skip_actor_value_head=True,
                )
                return loss

            return jax.grad(_loss_fn)(actor_params)

        g_init = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x), actor_params)

        def _body(acc: ParamsDict, c_idx: jax.Array) -> tuple[ParamsDict, None]:
            gc = _chunk_grad(c_idx)
            return jax.tree_util.tree_map(lambda a, b: a + b, acc, gc), None

        g_sum, _ = jax.lax.scan(_body, g_init, jnp.arange(n_chunks, dtype=jnp.int32))
        inv_n = jnp.float32(1.0 / float(n_chunks))
        return jax.tree_util.tree_map(lambda g: g * inv_n.astype(g.dtype), g_sum)

    return _grad_fn


def _compute_actor_grad_slice(
    grad_fn: Any,
    actor_params: ParamsDict,
    hb: Mapping[str, jax.Array],
    adv_tb: jax.Array,
    t_slice: slice,
) -> ParamsDict:
    """Evaluate JIT-compiled FP32 actor policy gradient on time slice `t_slice`."""
    tok_ext = hb.get("tok_ext_bf16")
    cf = hb.get("cand_feat_bf16")
    return grad_fn(
        actor_params,
        hb["tok_pub_bf16"][t_slice],
        tok_ext[t_slice] if tok_ext is not None else None,
        hb["events_u32"][t_slice],
        hb["event_lens"][t_slice],
        hb["desc_bk"][t_slice],
        cf[t_slice] if cf is not None else None,
        hb["legal_counts"][t_slice],
        hb["chosen_local"][t_slice],
        hb["old_logp"][t_slice],
        hb["ema_logp"][t_slice],
        hb["q_priv"][t_slice],
        adv_tb[t_slice],
        hb["hero_tb"][t_slice],
        hb["rank4_soft_tgt"][t_slice],
        hb["hlgauss_tgt"][t_slice],
        hb["hlgauss_mask"][t_slice],
        hb["b1_target_u8"][t_slice],
        hb["b2_wait_u64"][t_slice],
        hb["b2_danger_u64"][t_slice],
    )


def _step_params_sgd(params: ParamsDict, grads: ParamsDict, step_lr: float) -> ParamsDict:
    """Apply small norm-clipped gradient step to synthesize realistic MB 1..3 off-policy iterates."""
    g_sq = sum(float(jnp.sum(jnp.square(g.astype(jnp.float32)))) for g in grads.values())
    g_norm = math.sqrt(max(g_sq, 0.0))
    scale = float(step_lr) / max(g_norm, 1.0)
    return {k: (params[k] - jnp.asarray(scale, dtype=params[k].dtype) * grads[k]) for k in params}


def _make_live_roll_helpers(
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    privq_params: ParamsDict,
    privq_cfg: V72ModelConfig,
    u4: jax.Array,
) -> dict[str, Any]:
    """Compile rollout step, PrivQ sweep, bootstrap, and ImagDeal evaluators once per bench run."""
    has_v73 = bool(actor_cfg.is_v73_wire)

    @jax.jit
    def _roll_step(tok_u16, ext_u16, ev, evl, dbk, cf_u16, lc, key):
        tok_bf16 = jax.lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        ext_bf16 = (
            jax.lax.bitcast_convert_type(ext_u16, jnp.bfloat16)
            if (has_v73 and ext_u16 is not None)
            else None
        )
        cf_bf16 = (
            jax.lax.bitcast_convert_type(cf_u16, jnp.bfloat16)
            if (has_v73 and cf_u16 is not None)
            else None
        )
        out = forward_model(
            actor_params,
            actor_cfg,
            tok_bf16,
            tokens_ext_bf16=ext_bf16,
            events_u32=ev,
            event_lens=evl,
            desc_bk=dbk,
            cand_feat_bf16=cf_bf16,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        assert out.action_logits is not None
        ch_loc, _, lp_bk, _ = sample_gumbel_actions_dense_bk(key, out.action_logits, None, lc)
        return ch_loc, lp_bk

    @jax.jit
    def _imag_val_chunk(tok_u16, priv_u16, ev, evl, seat, ext_u16):
        tok_bf16 = jax.lax.bitcast_convert_type(tok_u16, jnp.bfloat16)[:, :, :PUBLIC_WIRE_WIDTH]
        priv_bf16 = jax.lax.bitcast_convert_type(priv_u16, jnp.bfloat16)
        ext_bf16 = (
            jax.lax.bitcast_convert_type(ext_u16, jnp.bfloat16)
            if (has_v73 and ext_u16 is not None)
            else None
        )
        out = forward_model(
            privq_params,
            privq_cfg,
            tok_bf16,
            tokens_priv_extra_bf16=priv_bf16,
            tokens_ext_bf16=ext_bf16,
            events_u32=ev,
            event_lens=evl,
            skip_value_head=False,
            skip_belief_heads=True,
        )
        assert out.rank4_logits is not None
        rp_rel = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        v_rel = jnp.sum(rp_rel * u4[None, None, :], axis=-1)  # [N, 4]
        rel_for_abs = (jnp.arange(4, dtype=jnp.int32)[None, :] - (seat[:, None] & 3)) & 3
        return jnp.take_along_axis(v_rel, rel_for_abs, axis=-1)

    has_draw_cv37 = "draw_cv37.w_out" in privq_params

    @jax.jit
    def _privq_chunk(tok_u16, priv_u16, ext_u16, ev, evl, dbk, cf_u16, lc, ch_loc, old_lp):
        tok_bf16 = jax.lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        priv_bf16 = jax.lax.bitcast_convert_type(priv_u16, jnp.bfloat16)
        ext_bf16 = (
            jax.lax.bitcast_convert_type(ext_u16, jnp.bfloat16)
            if (has_v73 and ext_u16 is not None)
            else None
        )
        cf_bf16 = (
            jax.lax.bitcast_convert_type(cf_u16, jnp.bfloat16)
            if (has_v73 and cf_u16 is not None)
            else None
        )
        q_out = forward_model(
            privq_params,
            privq_cfg,
            tok_bf16,
            tokens_priv_extra_bf16=priv_bf16,
            tokens_ext_bf16=ext_bf16,
            events_u32=ev,
            event_lens=evl,
            desc_bk=dbk,
            cand_feat_bf16=cf_bf16,
            legal_counts=lc,
            return_dense_bk=True,
            u4=u4,
            skip_value_head=False,
            skip_belief_heads=True,
        )
        assert q_out.action_logits is not None and q_out.rank4_logits is not None
        q_priv = q_out.action_logits
        v_state = jnp.sum(
            jax.nn.softmax(q_out.rank4_logits[:, 0, :].astype(jnp.float32), axis=-1) * u4[None, :],
            axis=-1,
        )
        n_rows = int(lc.shape[0])
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        valid_bk = slot_k < lc[:, None]
        p_old = jnp.where(valid_bk, jnp.exp(old_lp), 0.0)
        p_old = p_old / jnp.maximum(jnp.sum(p_old, axis=-1, keepdims=True), 1.0e-30)
        opp_rel = jnp.zeros((n_rows, 4), dtype=jnp.float32)
        if q_out.q_rank4_logits is not None and q_out.q_opp_rank4_logits is not None:
            from hydra3_tpu.model import reprice_q4_rel_from_rank4

            q4_rel = reprice_q4_rel_from_rank4(
                q_out.q_rank4_logits, q_out.q_opp_rank4_logits, u4, valid_mask=valid_bk
            )
            v_exp4 = jnp.sum(jnp.where(valid_bk[..., None], p_old[..., None] * q4_rel, 0.0), axis=1)
            ch_mask = slot_k == ch_loc[:, None]
            q_ch4 = jnp.sum(jnp.where(ch_mask[..., None], q4_rel, 0.0), axis=1)
            opp_rel = (v_exp4 - q_ch4) * jnp.asarray((0.0, 1.0, 1.0, 1.0), dtype=jnp.float32)[
                None, :
            ]
        d_hat37 = jnp.zeros((n_rows, 37, 4), dtype=jnp.float32)
        if has_draw_cv37:
            from hydra3_tpu import model as model_mod

            if hasattr(model_mod, "draw_cv37_forward") and hasattr(
                model_mod, "extract_chosen_sc_mid_act"
            ):
                b_ar = jnp.arange(n_rows, dtype=jnp.int32)
                ch_desc = dbk[b_ar, ch_loc]
                ch_cf = cf_bf16[b_ar, ch_loc] if cf_bf16 is not None else None
                sc_mid = model_mod.extract_chosen_sc_mid_act(
                    privq_params, privq_cfg, q_out.encoded, ch_desc, ch_cf
                )
                d_hat37 = model_mod.draw_cv37_forward(privq_params, q_out.encoded, sc_mid)
        return q_priv, v_state, opp_rel, d_hat37

    @jax.jit
    def _boot_step(tok_u16, priv_u16, ext_u16, ev, evl, seat):
        boot_out = forward_model(
            privq_params,
            privq_cfg,
            jax.lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_priv_extra_bf16=jax.lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                jax.lax.bitcast_convert_type(ext_u16, jnp.bfloat16)
                if (has_v73 and ext_u16 is not None)
                else None
            ),
            events_u32=ev,
            event_lens=evl,
            skip_value_head=False,
            skip_belief_heads=True,
        )
        assert boot_out.rank4_logits is not None
        boot_rp_rel = jax.nn.softmax(boot_out.rank4_logits.astype(jnp.float32), axis=-1)
        rel_for_abs = (jnp.arange(4, dtype=jnp.int32)[None, :] - (seat[:, None] & 3)) & 3
        return boot_rp_rel[jnp.arange(int(seat.shape[0]))[:, None], rel_for_abs]

    return {
        "roll_step": _roll_step,
        "imag_val_chunk": _imag_val_chunk,
        "privq_chunk": _privq_chunk,
        "boot_step": _boot_step,
    }


def _eval_captured_imag_deals(
    pool: Any,
    imag_val_fn: Any,
    *,
    horizon: int,
    batch_half: int,
    imag_deal_m: int,
    seed: int,
    anti: bool,
    has_v73: bool,
    gamma: float = 1.0,
) -> np.ndarray:
    """Materialize captured kyoku starts and return `[T, B, 4, 1]` ImagDeal channel-20 delta."""
    out = np.zeros((horizon, batch_half, 4, 1), dtype=np.float32)
    if not hasattr(pool, "materialize_captured_imag_deals") or imag_deal_m <= 0:
        return out
    if hasattr(pool, "set_imag_deal_anti"):
        pool.set_imag_deal_anti(bool(anti))
    imag_dict = pool.materialize_captured_imag_deals(
        imag_deal_m=int(imag_deal_m),
        seed=int(seed) & ((1 << 64) - 1),
        include_real=True,
    )
    n_imag = int(imag_dict.get("n_imag", 0))
    if n_imag <= 0:
        return out
    tok_im = imag_dict["tok_pub_pad128_u16"]
    priv_im = imag_dict["priv_extra_u16"]
    ev_im = imag_dict["events_u32"]
    el_im = np.asarray(imag_dict["event_lens"], dtype=np.int32)
    seat_im = np.asarray(imag_dict["seat_ids"], dtype=np.int32)
    ext_im = imag_dict["tok_ext_u16"] if (has_v73 and "tok_ext_u16" in imag_dict) else None
    t_im = np.asarray(imag_dict["tick_ids"], dtype=np.int32)
    g_im = np.asarray(imag_dict["game_ids"], dtype=np.int32)
    d_im = np.asarray(imag_dict["draw_idx"], dtype=np.int32)
    w_real = np.float32(-float(gamma))
    w_imag = np.float32(float(gamma) / float(imag_deal_m))
    row_w = np.where(d_im == 0, w_real, w_imag).astype(np.float32)

    cb = 512
    v_all = np.empty((n_imag, 4), dtype=np.float32)
    for off in range(0, n_imag, cb):
        take = min(cb, n_imag - off)
        if take == cb:
            t_c = tok_im[off : off + cb]
            p_c = priv_im[off : off + cb]
            e_c = ev_im[off : off + cb]
            el_c = el_im[off : off + cb]
            s_c = seat_im[off : off + cb]
            ex_c = ext_im[off : off + cb] if ext_im is not None else None
        else:
            t_c = np.zeros((cb,) + tok_im.shape[1:], dtype=tok_im.dtype)
            p_c = np.zeros((cb,) + priv_im.shape[1:], dtype=priv_im.dtype)
            e_c = np.zeros((cb,) + ev_im.shape[1:], dtype=ev_im.dtype)
            el_c = np.zeros((cb,), dtype=np.int32)
            s_c = np.zeros((cb,), dtype=np.int32)
            t_c[:take] = tok_im[off : off + take]
            p_c[:take] = priv_im[off : off + take]
            e_c[:take] = ev_im[off : off + take]
            el_c[:take] = el_im[off : off + take]
            s_c[:take] = seat_im[off : off + take]
            if ext_im is not None:
                ex_c = np.zeros((cb,) + ext_im.shape[1:], dtype=ext_im.dtype)
                ex_c[:take] = ext_im[off : off + take]
            else:
                ex_c = None
        v_c = np.asarray(
            imag_val_fn(
                jnp.asarray(t_c),
                jnp.asarray(p_c),
                jnp.asarray(e_c),
                jnp.asarray(el_c),
                jnp.asarray(s_c),
                jnp.asarray(ex_c) if ex_c is not None else None,
            ),
            dtype=np.float32,
        )
        v_all[off : off + take] = v_c[:take]

    valid = (t_im >= 0) & (t_im < horizon) & (g_im >= 0) & (g_im < batch_half)
    np.add.at(out[:, :, :, 0], (t_im[valid], g_im[valid]), v_all[valid] * row_w[valid, None])
    return out


def _collect_live_half_batch(
    pool: Any,
    helpers: Mapping[str, Any],
    actor_cfg: V72ModelConfig,
    privq_params: ParamsDict,
    privq_cfg: V72ModelConfig,
    u4: jax.Array,
    *,
    horizon: int,
    batch_half: int,
    seed: int,
    need_aivat28: bool,
    need_draw_cv37: bool,
    need_imag_m8: bool,
) -> dict[str, jax.Array]:
    """Collect one real Mahjong half-batch `[T, B_half]` from `_mahcu_tpu_ext.MahCuTpuPool`."""
    T, B = int(horizon), int(batch_half)
    max_ev = actor_cfg.max_events
    has_v73 = actor_cfg.is_v73_wire
    u4_np = np.asarray(u4, dtype=np.float32)

    if hasattr(pool, "clear_imag_deals"):
        pool.clear_imag_deals()
    pool.reset_cohort(0, True)

    tok_pub_h = np.empty((T, B, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
    priv_ex_h = np.empty((T, B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
    tok_ext_h = np.zeros((T, B, SEQ_LEN, 16), dtype=np.uint16) if has_v73 else None
    cf_h = np.zeros((T, B, 32, 16), dtype=np.uint16) if has_v73 else None
    ev_h = np.empty((T, B, max_ev), dtype=np.uint32)
    evl_h = np.empty((T, B), dtype=np.int32)
    dbk_h = np.empty((T, B, 32, 16), dtype=np.int8)
    lc_h = np.empty((T, B), dtype=np.int32)
    ch_local_h = np.empty((T, B), dtype=np.int32)
    old_lp_h = np.empty((T, B, 32), dtype=np.float32)
    seat_h = np.empty((T, B), dtype=np.int32)
    td_h = np.empty((T, B), dtype=np.bool_)
    kd_h = np.empty((T, B), dtype=np.bool_)
    rk4_h = np.empty((T, B, 4), dtype=np.int32)
    ds4_h = np.empty((T, B, 4), dtype=np.float32)
    b1_h = np.empty((T, B, 4, 37), dtype=np.uint8)
    b2w_h = np.empty((T, B, 3, 2), dtype=np.uint32)
    b2d_h = np.empty((T, B, 3, 2), dtype=np.uint32)
    aivat20_h = np.zeros((T, B, 4, VR2_AIVAT_CHANNELS), dtype=np.float32)
    aivat28_h = np.zeros((T, B, 4, VR3_AIVAT_V28_CHANNELS), dtype=np.float32)
    draw_u37_h = np.zeros((T, B, 37), dtype=np.uint8) if need_draw_cv37 else None
    draw_obs_h = np.full((T, B), -1, dtype=np.int8) if need_draw_cv37 else None
    draw_new_h = np.zeros((T, B), dtype=np.uint8) if need_draw_cv37 else None
    draw_seat_h = np.zeros((T, B), dtype=np.uint8) if need_draw_cv37 else None

    _roll_step = helpers["roll_step"]
    rng_key = jax.random.PRNGKey(int(seed) & 0xFFFFFFFF)
    for t in range(T):
        v = pool.views(0)
        tok_pub_h[t] = v["tok_pub_u16"]
        priv_ex_h[t] = v["priv_extra_u16"]
        if tok_ext_h is not None and "tok_ext_u16" in v:
            tok_ext_h[t] = v["tok_ext_u16"]
        if cf_h is not None and "cand_feat_u16" in v:
            cf_h[t] = v["cand_feat_u16"]
        ev_h[t] = v["events_u32"]
        evl_h[t] = v["event_lens"]
        dbk_h[t] = v["desc_bk"]
        lc_h[t] = v["legal_counts"]
        seat_h[t] = v["actor_seat"]
        b1_h[t] = v["b1_cd1_u8"]
        b2w_h[t] = np.asarray(v["b2_wait_u64"]).view(np.uint32).reshape(B, 3, 2)
        b2d_h[t] = np.asarray(v["b2_danger_u64"]).view(np.uint32).reshape(B, 3, 2)

        rng_key, step_key = jax.random.split(rng_key)
        ch_loc_j, lp_bk_j = _roll_step(
            jnp.asarray(tok_pub_h[t]),
            jnp.asarray(tok_ext_h[t]) if tok_ext_h is not None else None,
            jnp.asarray(ev_h[t]),
            jnp.asarray(evl_h[t]),
            jnp.asarray(dbk_h[t]),
            jnp.asarray(cf_h[t]) if cf_h is not None else None,
            jnp.asarray(lc_h[t]),
            step_key,
        )
        ch_loc_np = np.asarray(ch_loc_j, dtype=np.int32)
        ch_local_h[t] = ch_loc_np
        old_lp_h[t] = np.asarray(lp_bk_j, dtype=np.float32)
        act_ids = v["cand_action_id_bk"][np.arange(B), ch_loc_np]
        pool.step_and_encode(0, act_ids, True, True, True, False, True)
        vn = pool.views(0)
        td_h[t] = vn["term_done"].astype(np.bool_)
        kd_h[t] = vn["kyoku_done"].astype(np.bool_)
        rk4_h[t] = vn["term_rank4"].astype(np.int32)
        ds4_h[t] = vn["ds4_pts"].astype(np.float32)
        if "aivat_step_delta" in vn:
            aivat20_h[t] = vn["aivat_step_delta"]
        if need_aivat28 and "aivat_delta28" in vn:
            aivat28_h[t] = vn["aivat_delta28"]
        elif "aivat_step_delta" in vn:
            aivat28_h[t, :, :, :VR2_AIVAT_CHANNELS] = vn["aivat_step_delta"]
        if (
            draw_u37_h is not None
            and draw_obs_h is not None
            and draw_new_h is not None
            and draw_seat_h is not None
            and "draw_u37_u8" in vn
        ):
            draw_u37_h[t] = vn["draw_u37_u8"]
            draw_obs_h[t] = vn["draw_obs_tile37"]
            draw_new_h[t] = vn["draw_is_new"]
            draw_seat_h[t] = vn["draw_seat"]
        if hasattr(pool, "capture_imag_deals"):
            pool.capture_imag_deals(0, t)

    # Terminal rewards from final hanchan rank
    rewards4_h = np.where(
        td_h[:, :, None],
        u4_np[np.clip(rk4_h, 0, 3)],
        np.float32(0.0),
    )

    # Chunked PrivQ sweep (chunk_t=4 -> <=2048 rows/call -> <1.5 GiB peak TPU HBM!)
    privq_chunk_fn = helpers["privq_chunk"]
    chunk_t = 4 if (T >= 4 and (T % 4) == 0) else 1
    q_priv_h = np.empty((T, B, 32), dtype=np.float32)
    v_state_h = np.empty((T, B), dtype=np.float32)
    opp_rel_h = np.zeros((T, B, 4), dtype=np.float32)
    has_draw_head = "draw_cv37.w_out" in privq_params
    d_hat37_h = (
        np.zeros((T, B, 37, 4), dtype=np.float32) if (need_draw_cv37 and has_draw_head) else None
    )
    for t0 in range(0, T, chunk_t):
        t1 = t0 + chunk_t
        nc = chunk_t * B
        qp_c, vs_c, or_c, dh_c = privq_chunk_fn(
            jnp.asarray(tok_pub_h[t0:t1].reshape(nc, SEQ_LEN, PUBLIC_WIRE_WIDTH)),
            jnp.asarray(priv_ex_h[t0:t1].reshape(nc, SEQ_LEN, PRIV_EXTRA_COLS)),
            jnp.asarray(tok_ext_h[t0:t1].reshape(nc, SEQ_LEN, 16))
            if tok_ext_h is not None
            else None,
            jnp.asarray(ev_h[t0:t1].reshape(nc, max_ev)),
            jnp.asarray(evl_h[t0:t1].reshape(nc)),
            jnp.asarray(dbk_h[t0:t1].reshape(nc, 32, 16)),
            jnp.asarray(cf_h[t0:t1].reshape(nc, 32, 16)) if cf_h is not None else None,
            jnp.asarray(lc_h[t0:t1].reshape(nc)),
            jnp.asarray(ch_local_h[t0:t1].reshape(nc)),
            jnp.asarray(old_lp_h[t0:t1].reshape(nc, 32)),
        )
        q_priv_h[t0:t1] = np.asarray(qp_c, dtype=np.float32).reshape(chunk_t, B, 32)
        v_state_h[t0:t1] = np.asarray(vs_c, dtype=np.float32).reshape(chunk_t, B)
        opp_rel_h[t0:t1] = np.asarray(or_c, dtype=np.float32).reshape(chunk_t, B, 4)
        if d_hat37_h is not None:
            d_hat37_h[t0:t1] = np.asarray(dh_c, dtype=np.float32).reshape(chunk_t, B, 37, 4)

    tok_pub_bf16 = jax.lax.bitcast_convert_type(jnp.asarray(tok_pub_h), jnp.bfloat16)
    tok_ext_bf16 = (
        jax.lax.bitcast_convert_type(jnp.asarray(tok_ext_h), jnp.bfloat16)
        if tok_ext_h is not None
        else None
    )
    cf_bf16 = (
        jax.lax.bitcast_convert_type(jnp.asarray(cf_h), jnp.bfloat16) if cf_h is not None else None
    )
    ev_j = jnp.asarray(ev_h)
    evl_j = jnp.asarray(evl_h)
    dbk_j = jnp.asarray(dbk_h)
    lc_j = jnp.asarray(lc_h)
    q_priv_tb = jnp.asarray(q_priv_h)
    v_state_tb = jnp.asarray(v_state_h)
    old_lp_tb = jnp.asarray(old_lp_h)
    ch_local_tb = jnp.asarray(ch_local_h)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, None, :]
    valid_bk = slot_k < lc_j[:, :, None]
    p_old_tb = jnp.where(valid_bk, jnp.exp(old_lp_tb), 0.0)
    p_old_tb = p_old_tb / jnp.maximum(jnp.sum(p_old_tb, axis=-1, keepdims=True), 1.0e-30)
    v_exp_tb = jnp.sum(jnp.where(valid_bk, p_old_tb * q_priv_tb, 0.0), axis=-1)
    ch_mask = slot_k == ch_local_tb[:, :, None]
    q_ch_tb = jnp.sum(jnp.where(ch_mask, q_priv_tb, 0.0), axis=-1)

    # Bootstrap post-horizon state from current pool view
    vb = pool.views(0)
    boot_rp_abs = helpers["boot_step"](
        jnp.asarray(vb["tok_pub_u16"]),
        jnp.asarray(vb["priv_extra_u16"]),
        jnp.asarray(vb["tok_ext_u16"]) if (has_v73 and "tok_ext_u16" in vb) else None,
        jnp.asarray(vb["events_u32"]),
        jnp.asarray(vb["event_lens"]),
        jnp.asarray(vb["actor_seat"], dtype=jnp.int32),
    )

    gae = compute_semimdp_gae(
        actor_seat=jnp.asarray(seat_h),
        rewards4=jnp.asarray(rewards4_h),
        ds4_pts=jnp.asarray(ds4_h),
        term_done=jnp.asarray(td_h),
        kyoku_done=jnp.asarray(kd_h),
        term_rank4_abs=jnp.asarray(rk4_h),
        v_exp=v_exp_tb,
        q_chosen=q_ch_tb,
        boot_rp_abs=boot_rp_abs,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.95,
    )

    # Opponent 4-seat action CV delta (computed inside chunked PrivQ sweep above)
    r_for_a = (
        jnp.arange(4, dtype=jnp.int32)[None, None, :] - (jnp.asarray(seat_h) & 3)[:, :, None]
    ) & 3
    opp_abs = jnp.take_along_axis(jnp.asarray(opp_rel_h), r_for_a, axis=-1)

    imag_val_fn = helpers["imag_val_chunk"]
    imag_m4 = _eval_captured_imag_deals(
        pool,
        imag_val_fn,
        horizon=T,
        batch_half=B,
        imag_deal_m=4,
        seed=(int(seed) ^ 0x1A6DEA1),
        anti=False,
        has_v73=has_v73,
    )
    imag_m8 = (
        _eval_captured_imag_deals(
            pool,
            imag_val_fn,
            horizon=T,
            batch_half=B,
            imag_deal_m=8,
            seed=(int(seed) ^ 0xA171C0DE),
            anti=True,
            has_v73=has_v73,
        )
        if need_imag_m8
        else imag_m4
    )
    draw_own_opp = jnp.zeros((T, B, 4, 2), dtype=jnp.float32)
    if (
        d_hat37_h is not None
        and draw_u37_h is not None
        and draw_obs_h is not None
        and draw_new_h is not None
        and draw_seat_h is not None
    ):
        draw_v_tb = (~jnp.asarray(td_h)) & (~jnp.asarray(kd_h)) & (jnp.asarray(draw_new_h) > 0)
        draw_d4 = compute_draw_cv37_trace(
            jnp.asarray(d_hat37_h),
            jnp.asarray(draw_obs_h),
            jnp.asarray(draw_u37_h),
            jnp.asarray(draw_seat_h),
            draw_v_tb,
            actor_seat_b=jnp.asarray(seat_h),
        )
        draw_own_opp = split_draw_cv37_own_opp(draw_d4, jnp.asarray(draw_seat_h))

    ret: dict[str, jax.Array] = {
        "tok_pub_bf16": tok_pub_bf16,
        "events_u32": ev_j,
        "event_lens": evl_j,
        "desc_bk": dbk_j,
        "legal_counts": lc_j,
        "chosen_local": ch_local_tb,
        "old_logp": old_lp_tb,
        "ema_logp": old_lp_tb,
        "q_priv": q_priv_tb,
        "v_state": v_state_tb,
        "adv_raw_tb": gae.adv_td,
        "rank4_soft_tgt": gae.rank4_soft_tgt,
        "hlgauss_tgt": gae.hlgauss_tgt,
        "hlgauss_mask": gae.hlgauss_mask,
        "b1_target_u8": jnp.asarray(b1_h),
        "b2_wait_u64": jnp.asarray(b2w_h),
        "b2_danger_u64": jnp.asarray(b2d_h),
        "actor_seat_tb": jnp.asarray(seat_h),
        "term_done_tb": jnp.asarray(td_h),
        "kyoku_done_tb": jnp.asarray(kd_h),
        "hero_tb": jnp.ones((T, B), dtype=jnp.bool_),
        "delta21_m4": jnp.concatenate([jnp.asarray(aivat20_h), jnp.asarray(imag_m4)], axis=-1),
        "delta29_m8": jnp.concatenate([jnp.asarray(aivat28_h), jnp.asarray(imag_m8)], axis=-1),
        "opp_cv4_abs_tb": opp_abs,
        "draw_cv37_own_opp_tb": draw_own_opp,
    }
    if tok_ext_bf16 is not None:
        ret["tok_ext_bf16"] = tok_ext_bf16
    if cf_bf16 is not None:
        ret["cand_feat_bf16"] = cf_bf16
    return ret


def run_benchmark(
    *,
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    privq_params: ParamsDict,
    privq_cfg: V72ModelConfig,
    base_rl: V72RlConfig,
    arms: Sequence[ArmSpec],
    k_waves: int = 24,
    warmup_waves: int = 8,
    batch_half: int = 512,
    horizon: int = 64,
    seed: int = 20261222,
    mb4_step_lr: float = 1.0e-3,
    tables_dir: str = "",
    cpu_threads: int = 16,
    synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Run paired Split-Batch eSNR/s + mb=1 & mb=4 Zero-Bias t-Test across `arms`."""
    u4 = jnp.asarray(payoff_vector(base_rl.utility_mode, base_rl.lambda_4th), dtype=jnp.float32)
    need_aivat28 = any(a.aivat_v28 for a in arms)
    need_draw_cv37 = any(a.draw_cv37_weight > 0.0 for a in arms)
    need_imag_m8 = any(a.imag_deal_m > 4 or a.imag_deal_anti for a in arms)
    pool_a: Any = None
    pool_b: Any = None
    live_helpers: dict[str, Any] = {}
    if not synthetic_smoke:
        try:
            import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Live TPU SNR bench requires compiled `_mahcu_tpu_ext`; "
                "pass `--synthetic-smoke` for CPU smoke validation."
            ) from exc
        tdir = tables_dir or str(_REPO_ROOT / "mahcu" / "assets")
        pool_kw: dict[str, Any] = {
            "privq_factorization_a": True,
            "crn_group": 1,
            "enable_aivat_vr2": True,
            "wire_version": int(actor_cfg.wire_version),
        }
        pool_a = mext.MahCuTpuPool(
            tdir, int(batch_half), 1, int(cpu_threads), int(seed), 0, 16, **pool_kw
        )
        pool_b = mext.MahCuTpuPool(
            tdir, int(batch_half), 1, int(cpu_threads), int(seed) + 104729, 1, 16, **pool_kw
        )
        for p_obj in (pool_a, pool_b):
            if need_aivat28 and hasattr(p_obj, "set_aivat_v28"):
                p_obj.set_aivat_v28(True, base_rl.aivat_vgrp_ckpt)
            if need_draw_cv37 and hasattr(p_obj, "set_emit_draw_cv37"):
                p_obj.set_emit_draw_cv37(True)
        live_helpers = _make_live_roll_helpers(actor_params, actor_cfg, privq_params, privq_cfg, u4)

    estimators = {arm.name: _make_estimator_for_arm(arm, base_rl) for arm in arms}
    arm_rls = {arm.name: _build_rl_cfg_for_arm(base_rl, arm) for arm in arms}
    # Share compiled grad functions across arms with identical actor_minibatch_loss surrogate
    grad_fn_cache: dict[tuple[bool, float, float], Any] = {}
    arm_grad_fns: dict[str, Any] = {}
    for arm in arms:
        gkey = (arm.use_hbspo, arm.hbspo_eps_mult, arm.hbspo_r_max)
        if gkey not in grad_fn_cache:
            grad_fn_cache[gkey] = _make_actor_grad_fn(actor_cfg, arm_rls[arm.name])
        arm_grad_fns[arm.name] = grad_fn_cache[gkey]
    param_keys = sorted(actor_params)
    _, _, param_slices = flatten_params_f64(actor_params, param_keys)
    w_out_slice = param_slices.get("scorer.w_out")

    def _get_half_batch(pool_obj: Any, hb_seed: int) -> dict[str, jax.Array]:
        if synthetic_smoke:
            return _generate_synthetic_half_batch(
                actor_params,
                actor_cfg,
                privq_params,
                privq_cfg,
                u4,
                horizon=horizon,
                batch_half=batch_half,
                seed=hb_seed,
            )
        return _collect_live_half_batch(
            pool_obj,
            live_helpers,
            actor_cfg,
            privq_params,
            privq_cfg,
            u4,
            horizon=horizon,
            batch_half=batch_half,
            seed=hb_seed,
            need_aivat28=need_aivat28,
            need_draw_cv37=need_draw_cv37,
            need_imag_m8=need_imag_m8,
        )

    # Phase 1: Warmup lagged VR state strictly outside scoring
    for w_idx in range(int(warmup_waves)):
        hb_w = _get_half_batch(pool_a, seed + 100000 + w_idx)
        for arm in arms:
            _apply_arm_vr(hb_w, arm, estimators[arm.name], base_rl, update_est=True)

    # Phase 2: Paired Split-Batch K-wave measurement (both mb=1 and mb=4)
    grads_a_mb1: dict[str, list[np.ndarray]] = {arm.name: [] for arm in arms}
    grads_b_mb1: dict[str, list[np.ndarray]] = {arm.name: [] for arm in arms}
    grads_a_mb4: dict[str, list[np.ndarray]] = {arm.name: [] for arm in arms}
    grads_b_mb4: dict[str, list[np.ndarray]] = {arm.name: [] for arm in arms}
    wave_secs: dict[str, list[float]] = {arm.name: [] for arm in arms}

    mb_step = max(1, int(horizon) // 4)
    mb_slices = [slice(m * mb_step, min((m + 1) * mb_step, int(horizon))) for m in range(4)]
    mb_slices = [sl for sl in mb_slices if sl.start < sl.stop]
    base_name = arms[0].name

    for k in range(int(k_waves)):
        t_roll0 = time.perf_counter()
        hb_a = _get_half_batch(pool_a, seed + 2 * k)
        hb_b = _get_half_batch(pool_b, seed + 2 * k + 1)
        roll_s = time.perf_counter() - t_roll0

        # Build shared realistic off-policy 4-MB trajectory iterates from baseline arm
        adv_a_by_arm: dict[str, jax.Array] = {}
        adv_b_by_arm: dict[str, jax.Array] = {}
        vr_s_by_arm: dict[str, float] = {}
        for arm in arms:
            adv_a, dt_a = _apply_arm_vr(hb_a, arm, estimators[arm.name], base_rl, update_est=False)
            adv_b, dt_b = _apply_arm_vr(hb_b, arm, estimators[arm.name], base_rl, update_est=False)
            adv_a_by_arm[arm.name] = adv_a
            adv_b_by_arm[arm.name] = adv_b
            vr_s_by_arm[arm.name] = dt_a + dt_b

        thetas_a: list[ParamsDict] = [actor_params]
        thetas_b: list[ParamsDict] = [actor_params]
        for m_idx in range(len(mb_slices) - 1):
            g_ma = _compute_actor_grad_slice(
                arm_grad_fns[base_name],
                thetas_a[-1],
                hb_a,
                adv_a_by_arm[base_name],
                mb_slices[m_idx],
            )
            g_mb = _compute_actor_grad_slice(
                arm_grad_fns[base_name],
                thetas_b[-1],
                hb_b,
                adv_b_by_arm[base_name],
                mb_slices[m_idx],
            )
            thetas_a.append(_step_params_sgd(thetas_a[-1], g_ma, mb4_step_lr))
            thetas_b.append(_step_params_sgd(thetas_b[-1], g_mb, mb4_step_lr))

        for arm in arms:
            t_g0 = time.perf_counter()
            ga1 = _compute_actor_grad_slice(
                arm_grad_fns[arm.name],
                actor_params,
                hb_a,
                adv_a_by_arm[arm.name],
                slice(0, int(horizon)),
            )
            gb1 = _compute_actor_grad_slice(
                arm_grad_fns[arm.name],
                actor_params,
                hb_b,
                adv_b_by_arm[arm.name],
                slice(0, int(horizon)),
            )
            jax.block_until_ready(ga1)
            jax.block_until_ready(gb1)
            grad_s = time.perf_counter() - t_g0

            va1, _, _ = flatten_params_f64(ga1, param_keys)
            vb1, _, _ = flatten_params_f64(gb1, param_keys)
            grads_a_mb1[arm.name].append(va1)
            grads_b_mb1[arm.name].append(vb1)
            wave_secs[arm.name].append(roll_s + vr_s_by_arm[arm.name] + grad_s)

            # 4-MB paired gradient sum at shared off-policy iterates theta_0..3
            va4 = np.zeros_like(va1)
            vb4 = np.zeros_like(vb1)
            inv_m = 1.0 / float(len(mb_slices))
            for m_idx, sl_m in enumerate(mb_slices):
                gma = _compute_actor_grad_slice(
                    arm_grad_fns[arm.name],
                    thetas_a[m_idx],
                    hb_a,
                    adv_a_by_arm[arm.name],
                    sl_m,
                )
                gmb = _compute_actor_grad_slice(
                    arm_grad_fns[arm.name],
                    thetas_b[m_idx],
                    hb_b,
                    adv_b_by_arm[arm.name],
                    sl_m,
                )
                vma, _, _ = flatten_params_f64(gma, param_keys)
                vmb, _, _ = flatten_params_f64(gmb, param_keys)
                va4 += inv_m * vma
                vb4 += inv_m * vmb
            grads_a_mb4[arm.name].append(va4)
            grads_b_mb4[arm.name].append(vb4)

    # Phase 3: Aggregate SNR, wall-time ratio, and mb=1 + mb=4 paired zero-bias t-tests
    base_snr = compute_split_batch_snr(
        grads_a_mb1[base_name], grads_b_mb1[base_name], wave_secs[base_name]
    )
    base_wave_means_mb1 = [
        0.5 * (grads_a_mb1[base_name][k] + grads_b_mb1[base_name][k]) for k in range(int(k_waves))
    ]
    base_wave_means_mb4 = [
        0.5 * (grads_a_mb4[base_name][k] + grads_b_mb4[base_name][k]) for k in range(int(k_waves))
    ]
    base_mean_mb1 = np.mean(np.stack(base_wave_means_mb1, axis=0), axis=0)
    base_mean_mb4 = np.mean(np.stack(base_wave_means_mb4, axis=0), axis=0)

    results: dict[str, Any] = {}
    for arm in arms:
        snr_m = compute_split_batch_snr(
            grads_a_mb1[arm.name], grads_b_mb1[arm.name], wave_secs[arm.name]
        )
        esnr_ratio = (
            snr_m["esnr_per_s"] / max(base_snr["esnr_per_s"], 1.0e-12)
            if base_snr["esnr_per_s"] > 0.0
            else 1.0
        )
        wall_ratio = snr_m["wave_ms_mean"] / max(base_snr["wave_ms_mean"], 1.0e-12)
        if arm.name == base_name:
            zb_mb1: dict[str, Any] = {"max_abs_z": 0.0, "chi2_ratio": 0.0, "passed": True}
            zb_mb4: dict[str, Any] = {"max_abs_z": 0.0, "chi2_ratio": 0.0, "passed": True}
        else:
            dg_mb1 = [
                0.5 * (grads_a_mb1[arm.name][k] + grads_b_mb1[arm.name][k]) - base_wave_means_mb1[k]
                for k in range(int(k_waves))
            ]
            dg_mb4 = [
                0.5 * (grads_a_mb4[arm.name][k] + grads_b_mb4[arm.name][k]) - base_wave_means_mb4[k]
                for k in range(int(k_waves))
            ]
            zb_mb1 = compute_paired_zero_bias_test(
                dg_mb1, base_mean_mb1, w_out_slice, seed=seed + 1
            )
            zb_mb4 = compute_paired_zero_bias_test(
                dg_mb4, base_mean_mb4, w_out_slice, seed=seed + 2
            )
        promo = bool((esnr_ratio >= arm.min_esnr_ratio) and zb_mb1["passed"] and zb_mb4["passed"])
        results[arm.name] = {
            **snr_m,
            "esnr_ratio": float(esnr_ratio),
            "wall_ratio": float(wall_ratio),
            "mb1_zero_bias": zb_mb1,
            "mb4_zero_bias": zb_mb4,
            "min_esnr_ratio": float(arm.min_esnr_ratio),
            "promotion_pass": promo,
        }
    return {
        "base_arm": base_name,
        "k_waves": int(k_waves),
        "warmup_waves": int(warmup_waves),
        "batch_half": int(batch_half),
        "horizon": int(horizon),
        "arms": results,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="15-Min Split-Batch TPU Gradient SNR (eSNR/s) & 4-MB Zero-Bias Harness"
    )
    p.add_argument("--actor-ckpt", type=str, default="", help="Frozen actor safetensors path")
    p.add_argument("--privq-ckpt", type=str, default="", help="Frozen privq_ema safetensors path")
    p.add_argument(
        "--preset", type=str, default="auto", help="Model preset or 'auto' (default: auto)"
    )
    p.add_argument(
        "--aivat-vgrp-ckpt",
        type=str,
        default=str(_REPO_ROOT / "v7" / "v7.2" / "assets" / "vgrp_h3grp2_v2_21m_s1.bin"),
        help="Path to H3GRP2 v2 V_grp table for AIVAT-28 Jacobian",
    )
    p.add_argument(
        "--arms",
        type=str,
        default="vr2_base,a6a,a6b,a6c",
        help=f"Comma-separated arms from {sorted(ARM_PRESETS)}",
    )
    p.add_argument("--waves", type=int, default=24, help="Paired split-batch waves K (default 24)")
    p.add_argument("--warmup-waves", type=int, default=8, help="Lagged VR warmup waves (default 8)")
    p.add_argument("--batch-half", type=int, default=512, help="Games per half-batch (default 512)")
    p.add_argument("--horizon", type=int, default=64, help="Rollout horizon T (default 64)")
    p.add_argument("--seed", type=int, default=20261222, help="Base Philox seed")
    p.add_argument("--tables-dir", type=str, default="", help="Path to mahcu/assets tables dir")
    p.add_argument("--cpu-threads", type=int, default=16, help="Host CPU threads for MahCuTpuPool")
    p.add_argument("--mb4-step-lr", type=float, default=1.0e-3, help="Synthetic 4-MB off-policy LR")
    p.add_argument("--json-out", type=str, default="", help="Optional JSON report output path")
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run fast synthetic CPU smoke test without native C++ pool",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    arm_names = [tok.strip() for tok in str(args.arms).split(",") if tok.strip()]
    if not arm_names:
        raise ValueError("At least one arm must be provided via --arms")
    for nm in arm_names:
        if nm not in ARM_PRESETS:
            raise ValueError(f"Unknown arm {nm!r}; valid={sorted(ARM_PRESETS)}")
    arms = [ARM_PRESETS[nm] for nm in arm_names]

    if args.synthetic_smoke:
        actor_cfg = V72ModelConfig(
            preset="tiny_snr",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=False,
            enable_event_gru=False,
            enable_attn_res=False,
        )
        privq_cfg = V72ModelConfig(
            preset="tiny_snr",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=True,
            enable_event_gru=False,
            enable_attn_res=False,
        )
        actor_params = init_model_params(actor_cfg, seed=args.seed)
        privq_params = init_model_params(privq_cfg, seed=args.seed + 1)
    else:
        if not args.actor_ckpt or not args.privq_ckpt:
            raise ValueError("--actor-ckpt and --privq-ckpt are required unless --synthetic-smoke")
        from safetensors import safe_open as st_safe_open

        def _infer_cfg(ckpt_p: str, *, is_priv: bool) -> V72ModelConfig:
            with st_safe_open(ckpt_p, framework="numpy") as sf:
                keys = list(sf.keys())
                shapes = {k: tuple(sf.get_slice(k).get_shape()) for k in keys}
                meta = dict(sf.metadata() or {})
            return infer_model_cfg_from_ckpt(
                keys,
                shapes,
                preset=str(args.preset),
                is_priv_qcritic=is_priv,
                metadata=meta,
            )

        actor_cfg = _infer_cfg(args.actor_ckpt, is_priv=False)
        privq_cfg = _infer_cfg(args.privq_ckpt, is_priv=True)
        actor_params = load_safetensors_params(args.actor_ckpt, actor_cfg)
        privq_params = load_safetensors_params(args.privq_ckpt, privq_cfg)

    vgrp_ckpt = str(args.aivat_vgrp_ckpt or "")
    if vgrp_ckpt and not Path(vgrp_ckpt).is_file():
        vgrp_ckpt = ""
    base_rl = V72RlConfig(
        gens=1,
        batch_per_cohort=args.batch_half,
        num_cohorts=1,
        horizon=args.horizon,
        alpha_q_end=0.5,
        dr_control_variate=True,
        aivat_vgrp_ckpt=vgrp_ckpt,
    )
    report = run_benchmark(
        actor_params=actor_params,
        actor_cfg=actor_cfg,
        privq_params=privq_params,
        privq_cfg=privq_cfg,
        base_rl=base_rl,
        arms=arms,
        k_waves=args.waves,
        warmup_waves=args.warmup_waves,
        batch_half=args.batch_half,
        horizon=args.horizon,
        seed=args.seed,
        mb4_step_lr=args.mb4_step_lr,
        tables_dir=args.tables_dir,
        cpu_threads=args.cpu_threads,
        synthetic_smoke=bool(args.synthetic_smoke),
    )

    print(
        f"{'arm':<10} {'rho':>8} {'SNR_B':>8} {'eSNR/s':>10} {'ratio':>7} "
        f"{'wall_r':>7} {'z_mb1':>7} {'z_mb4':>7} {'PASS':>6}",
        flush=True,
    )
    for nm in arm_names:
        r = report["arms"][nm]
        print(
            f"{nm:<10} {r['rho']:>8.4f} {r['snr_b']:>8.3f} {r['esnr_per_s']:>10.3f} "
            f"{r['esnr_ratio']:>7.3f} {r['wall_ratio']:>7.3f} "
            f"{r['mb1_zero_bias']['max_abs_z']:>7.2f} {r['mb4_zero_bias']['max_abs_z']:>7.2f} "
            f"{'YES' if r['promotion_pass'] else 'NO':>6}",
            flush=True,
        )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
