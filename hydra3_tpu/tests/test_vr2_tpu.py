"""Fast CPU verification suite for TPU VR-2 21x21 AIVAT + imag_deal_m + Per-Seat Fork wiring.

Also validates Gap Auditor fixes:
- Scale-invariant 21x21 Correlation-Cholesky ridge vs naive isotropic ridge on 1000x scale ratios
- Zero-bias martingale property & out-of-sample variance reduction
- Strategy Fusion Theorem G6/CF1 guard rejecting hidden-world adv_spread_filter_q > 0
- Clean --wave9-vr-pack (no broken kuba_baseline / fork_triangle_k3 / fork_asi_ppi)
- 1/3 CE scale on q_rank4_opp and live regret_logits supervision in privq_minibatch_loss
- End-to-end 3-gen CPU smoke test, resume_bundle exact round-trip, and zero XLA recompiles
"""

from __future__ import annotations

# ruff: noqa: E402  # Pin JAX_PLATFORMS=cpu & CUDA_VISIBLE_DEVICES="" before importing jax
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "scripts"
_BUILD_W112 = Path("/home/cachybtw/tmp/build_mahcu_tpu_w112")
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")

for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _BUILD_W112.is_dir() and str(_BUILD_W112) not in sys.path:
    sys.path.append(str(_BUILD_W112))

import jax
import jax.numpy as jnp
import numpy as np
import train_tpu_v72  # type: ignore[import-not-found]
from hydra3_tpu.config import (
    MULTI_UTILITY_PROFILES,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    VR2_AIVAT_CHANNELS,
    VR2_RIDGE_DIM,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.model import reprice_q4_rel_from_rank4, reprice_q_rank4_st
from hydra3_tpu.rl_loss import (
    actor_minibatch_loss,
    compute_vr2_trace_and_gram,
    privq_minibatch_loss,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import Vr2AivatEstimator, solve_vr2_ridge_corr
from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state


def _try_load_native_mext() -> Any | None:
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

        if hasattr(mext.MahCuTpuPool, "enable_aivat_vr2"):
            return mext
    except ImportError:
        return None
    return None


def _tiny_model_cfg(
    *,
    is_priv_qcritic: bool = False,
    enable_qboost_4seat: bool = False,
    depth: int = 2,
    enable_event_gru: bool = True,
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_test",
        width=64,
        depth=depth,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=is_priv_qcritic,
        enable_event_gru=enable_event_gru,
        enable_attn_res=True,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=enable_qboost_4seat,
    )


class _SyntheticVr2Pool:
    """Faithful CPU fallback pool exposing exact MahCuTpuPool VR-2 & imag-deal views."""

    def __init__(
        self,
        batch_per_cohort: int,
        num_cohorts: int,
        *,
        seed: int = 123,
        fork_per_seat_draw_queues: bool = True,
        enable_aivat_vr2: bool = True,
    ) -> None:
        self.batch_per_cohort = int(batch_per_cohort)
        self.num_cohorts = int(num_cohorts)
        self.fork_per_seat_draw_queues = bool(fork_per_seat_draw_queues)
        self.enable_aivat_vr2 = bool(enable_aivat_vr2)
        self._rng = np.random.default_rng(seed)
        self._step_i = 0
        self._views: list[dict[str, Any]] = []
        self._imag_snaps: list[tuple[int, int, int, int]] = []
        for c in range(self.num_cohorts):
            self._views.append(self._make_views())
            self.reset_cohort(c, True)

    def _make_views(self) -> dict[str, Any]:
        B = self.batch_per_cohort
        M = B * 8
        d: dict[str, Any] = {
            "tok_pub_u16": np.zeros((B, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
            "tok_pub_pad128_u16": np.zeros((B, SEQ_LEN, 128), dtype=np.uint16),
            "priv_extra_u16": np.zeros((B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
            "events_u32": np.zeros((B, 72), dtype=np.uint32),
            "event_lens": np.ones((B,), dtype=np.int32),
            "desc_compact": np.zeros((M, 16), dtype=np.int8),
            "desc_bk": np.zeros((B, 32, 16), dtype=np.int8),
            "cand_action_id_bk": np.zeros((B, 32), dtype=np.int32),
            "cand_game_id": np.full((M,), B, dtype=np.int32),
            "cand_action_id": np.zeros((M,), dtype=np.int32),
            "cand_offsets": (np.arange(B, dtype=np.int32) * 8),
            "legal_counts": np.full((B,), 4, dtype=np.int32),
            "b1_cd1_u8": np.zeros((B, 4, 37), dtype=np.uint8),
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_done": np.zeros((B,), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1)),
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250.0, dtype=np.float32),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }
        if self.enable_aivat_vr2:
            d["aivat_step_delta"] = np.zeros((B, 4, VR2_AIVAT_CHANNELS), dtype=np.float32)
            d["aivat_kyoku_ch20"] = np.zeros((B, 4, VR2_AIVAT_CHANNELS), dtype=np.float32)
        return d

    def _populate_obs(self, c: int) -> None:
        v = self._views[c]
        B = self.batch_per_cohort
        bf16_dt = np.dtype(jnp.bfloat16)
        pub_f = self._rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(bf16_dt)
        priv_f = self._rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(bf16_dt)
        v["tok_pub_u16"][:] = pub_f.view(np.uint16)
        v["tok_pub_pad128_u16"].fill(0)
        v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH] = v["tok_pub_u16"]
        v["priv_extra_u16"][:] = priv_f.view(np.uint16)
        v["desc_bk"].fill(0)
        for k in range(4):
            v["desc_bk"][:, k, 0] = k
            v["desc_bk"][:, k, 1] = 1
            v["cand_action_id_bk"][:, k] = k
        v["legal_counts"].fill(4)
        v["actor_seat"][:] = (np.arange(B, dtype=np.int32) + self._step_i) & 3
        v["b1_cd1_u8"].fill(0)
        v["b1_cd1_u8"][:, :, 0] = 1

    def reset_cohort(self, cohort: int, encode_priv: bool = True) -> None:
        del encode_priv
        self._populate_obs(cohort)

    def views(self, cohort: int) -> dict[str, Any]:
        return self._views[cohort]

    def step_and_encode(
        self,
        cohort: int,
        actions: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        skip_compact: bool = False,
        stop_at_kyoku: bool = False,
        compute_aivat: bool = True,
    ) -> None:
        del actions, encode_priv, auto_reset, skip_compact, stop_at_kyoku
        self._step_i += 1
        v = self._views[cohort]
        B = self.batch_per_cohort
        self._populate_obs(cohort)
        kd = np.zeros((B,), dtype=np.uint8)
        td = np.zeros((B,), dtype=np.uint8)
        if (self._step_i % 2) == 0:
            kd[0] = 1
        if (self._step_i % 4) == 0:
            td[B - 1] = 1
            kd[B - 1] = 1
        v["kyoku_done"][:] = kd
        v["term_done"][:] = td
        v["ds4_pts"][:] = self._rng.normal(0.0, 5.0, size=(B, 4)).astype(np.float32)
        st = v["step_stats_u32"]
        st.fill(0)
        st[8] = int(np.sum(kd))
        st[9] = int(np.sum(td))
        if self.enable_aivat_vr2 and compute_aivat:
            v["aivat_step_delta"][:] = self._rng.normal(
                0.0, 0.25, size=(B, 4, VR2_AIVAT_CHANNELS)
            ).astype(np.float32)

    def clear_imag_deals(self) -> None:
        self._imag_snaps.clear()

    def capture_imag_deals(self, cohort: int, tick_meta: int = -1) -> int:
        v = self._views[cohort]
        added = 0
        for g in range(self.batch_per_cohort):
            if v["kyoku_done"][g] != 0 and v["term_done"][g] == 0:
                self._imag_snaps.append((cohort, g, int(tick_meta), g & 3))
                added += 1
        return added

    def materialize_captured_imag_deals(
        self,
        imag_deal_m: int = 4,
        seed: int = 1,
        include_real: bool = True,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed & 0xFFFFFFFF)
        n_k = len(self._imag_snaps)
        stride = imag_deal_m + (1 if include_real else 0)
        n_imag = n_k * stride
        bf16_dt = np.dtype(jnp.bfloat16)
        pub_f = rng.normal(0.0, 0.2, size=(n_imag, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(bf16_dt)
        priv_f = rng.normal(0.0, 0.2, size=(n_imag, SEQ_LEN, PRIV_EXTRA_COLS)).astype(bf16_dt)
        tok_pad = np.zeros((n_imag, SEQ_LEN, 128), dtype=np.uint16)
        tok_pad[:, :, :PUBLIC_WIRE_WIDTH] = pub_f.view(np.uint16)
        c_ids = np.zeros((n_imag,), dtype=np.int32)
        t_ids = np.zeros((n_imag,), dtype=np.int32)
        g_ids = np.zeros((n_imag,), dtype=np.int32)
        s_ids = np.zeros((n_imag,), dtype=np.int32)
        d_idx = np.zeros((n_imag,), dtype=np.int32)
        for k, (sc, sg, st_i, dlr) in enumerate(self._imag_snaps):
            for d in range(stride):
                row = k * stride + d
                c_ids[row] = sc
                t_ids[row] = st_i
                g_ids[row] = sg
                s_ids[row] = dlr
                d_idx[row] = d if include_real else (d + 1)
        return {
            "n_imag": n_imag,
            "n_kyoku": n_k,
            "imag_deal_m": imag_deal_m,
            "include_real": include_real,
            "cohort_ids": c_ids,
            "tick_ids": t_ids,
            "game_ids": g_ids,
            "seat_ids": s_ids,
            "draw_idx": d_idx,
            "tok_pub_u16": pub_f.view(np.uint16),
            "tok_pub_pad128_u16": tok_pad,
            "priv_extra_u16": priv_f.view(np.uint16),
            "events_u32": np.zeros((n_imag, 72), dtype=np.uint32),
            "event_lens": np.ones((n_imag,), dtype=np.int32),
        }


def test_vr2_correlation_cholesky_heterogeneous_scale() -> None:
    """Correlation-Cholesky ridge recovers exact OLS across 1000x channel scale ratio."""
    rng = np.random.default_rng(2026)
    n_samples = 4096
    scales = np.ones((VR2_RIDGE_DIM,), dtype=np.float64)
    scales[0] = 1000.0  # 1000x larger than ch 1
    scales[1] = 1.0
    scales[2] = 10.0
    scales[5] = 0.0  # inactive channel must stay exact 0.0
    scales[20] = 0.5  # ch 20 opening-deal residual

    x_base = rng.normal(0.0, 1.0, size=(n_samples, VR2_RIDGE_DIM))
    # Inject strong off-diagonal correlation between ch 0 and ch 1
    x_base[:, 1] = 0.6 * x_base[:, 0] + 0.8 * x_base[:, 1]
    x = x_base * scales[None, :]

    w_true = np.zeros((VR2_RIDGE_DIM,), dtype=np.float64)
    w_true[0] = 1.0e-3  # O(1) variance contribution (1e-3 * 1000 = 1.0)
    w_true[1] = -1.50  # O(1) variance contribution (-1.5 * 1.0 = -1.5)
    w_true[2] = 0.08  # O(1) variance contribution (0.08 * 10.0 = 0.8)
    w_true[20] = 0.80

    # Target convention matches CUDA: adv + w^T x has minimal variance => xty = X^T (-adv)
    adv = -(x @ w_true) + rng.normal(0.0, 1.0e-3, size=(n_samples,))
    xtx = x.T @ x
    xty = x.T @ (-adv)

    w_corr, w_l2, active_ch = solve_vr2_ridge_corr(
        xtx, xty, float(n_samples), max_abs_w=4.0, corr_ridge=0.002
    )
    assert active_ch == VR2_RIDGE_DIM - 1
    assert w_corr[5] == 0.0
    assert np.isfinite(w_l2) and w_l2 > 0.0
    assert abs(float(w_corr[0]) - w_true[0]) < 1.0e-4
    assert abs(float(w_corr[1]) - w_true[1]) < 2.0e-2
    assert abs(float(w_corr[2]) - w_true[2]) < 5.0e-3
    assert abs(float(w_corr[20]) - w_true[20]) < 2.0e-2

    # Prove naive trace-scaled isotropic ridge crushes the 1000x smaller channel (ch 1)
    ridge_iso = 0.002 * (float(np.trace(xtx)) / float(VR2_RIDGE_DIM))
    w_iso = np.linalg.solve(xtx + ridge_iso * np.eye(VR2_RIDGE_DIM), xty)
    assert abs(float(w_iso[1])) < 0.05 * abs(w_true[1]), (
        f"Expected isotropic ridge to crush ch 1, got {w_iso[1]} vs {w_true[1]}"
    )

    # Guard checks: insufficient samples (< 16) returns zero vector, clamp respects max_abs_w
    w_small, l2_small, act_small = solve_vr2_ridge_corr(xtx, xty, 8.0)
    assert act_small == 0 and l2_small == 0.0 and np.all(w_small == 0.0)
    w_clamp, _, _ = solve_vr2_ridge_corr(
        xtx, xty * 100.0, float(n_samples), max_abs_w=1.25, corr_ridge=0.002
    )
    assert float(np.max(np.abs(w_clamp))) <= 1.25 + 1.0e-6


def test_vr2_martingale_zero_bias_and_variance_drop() -> None:
    """Zero-mean chance deltas yield unbiased control variate and strictly >1.0 out-of-sample VR."""
    rng = np.random.default_rng(77)
    T, B = 16, 64
    gamma, lam = 1.0, 0.95
    w_secret = np.zeros((VR2_RIDGE_DIM,), dtype=np.float32)
    w_secret[0] = 0.9
    w_secret[3] = -0.6
    w_secret[20] = 0.8

    def _make_batch(seed_i: int):
        r = np.random.default_rng(seed_i)
        seat = (np.arange(T)[:, None] + np.arange(B)[None, :]) & 3
        term = np.zeros((T, B), dtype=np.bool_)
        term[T // 2, ::4] = True
        kyoku = term.copy()
        delta = r.normal(0.0, 0.4, size=(T, B, 4, VR2_RIDGE_DIM)).astype(np.float32)
        # Exact backward trace of delta with w_secret produces correlated zero-mean chance noise
        _, _, _, _, _ = compute_vr2_trace_and_gram(
            adv_raw_tb=jnp.zeros((T, B), dtype=jnp.float32),
            actor_seat_tb=jnp.asarray(seat, dtype=jnp.int32),
            term_done_tb=jnp.asarray(term),
            kyoku_done_tb=jnp.asarray(kyoku),
            delta_ch_tb=jnp.asarray(delta),
            w_lag=jnp.asarray(w_secret),
            hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
            legal_counts_tb=jnp.full((T, B), 4, dtype=jnp.int32),
            desc_bk_tb=jnp.zeros((T, B, 32, 16), dtype=jnp.int8),
            old_lp_tb=jnp.full((T, B, 32), np.log(0.25), dtype=jnp.float32),
            q_priv_tb=jnp.zeros((T, B, 32), dtype=jnp.float32),
            ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
            gamma=gamma,
            gae_lambda=lam,
            dr_control_variate=False,
        )
        # Obtain exact trace `c_noise = dot(w_secret, X)` by passing adv_raw = 0
        c_noise, _, _, _, _ = compute_vr2_trace_and_gram(
            adv_raw_tb=jnp.zeros((T, B), dtype=jnp.float32),
            actor_seat_tb=jnp.asarray(seat, dtype=jnp.int32),
            term_done_tb=jnp.asarray(term),
            kyoku_done_tb=jnp.asarray(kyoku),
            delta_ch_tb=jnp.asarray(delta),
            w_lag=jnp.asarray(w_secret),
            hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
            legal_counts_tb=jnp.full((T, B), 4, dtype=jnp.int32),
            desc_bk_tb=jnp.zeros((T, B, 32, 16), dtype=jnp.int8),
            old_lp_tb=jnp.full((T, B, 32), np.log(0.25), dtype=jnp.float32),
            q_priv_tb=jnp.zeros((T, B, 32), dtype=jnp.float32),
            ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
            gamma=gamma,
            gae_lambda=lam,
            dr_control_variate=False,
        )
        # True advantage has -c_noise luck plus small independent signal
        indep = r.normal(0.0, 0.2, size=(T, B)).astype(np.float32)
        adv_raw = -np.asarray(c_noise, dtype=np.float32) + indep
        return seat, term, kyoku, delta, adv_raw

    est = Vr2AivatEstimator(imag_deal_m=4, corr_ridge=0.002, ema_beta=0.85, max_abs_w=4.0)
    # Gen 1: fit estimator on batch 1
    s1, td1, kd1, d1, adv1 = _make_batch(101)
    _, g_xtx1, g_xty1, g_cnt1, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv1),
        actor_seat_tb=jnp.asarray(s1, dtype=jnp.int32),
        term_done_tb=jnp.asarray(td1),
        kyoku_done_tb=jnp.asarray(kd1),
        delta_ch_tb=jnp.asarray(d1),
        w_lag=jnp.asarray(est.w_lag),
        hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
        legal_counts_tb=jnp.full((T, B), 4, dtype=jnp.int32),
        desc_bk_tb=jnp.zeros((T, B, 32, 16), dtype=jnp.int8),
        old_lp_tb=jnp.full((T, B, 32), np.log(0.25), dtype=jnp.float32),
        q_priv_tb=jnp.zeros((T, B, 32), dtype=jnp.float32),
        ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
        gamma=gamma,
        gae_lambda=lam,
        dr_control_variate=False,
    )
    w_l2, active_ch = est.update_from_gram(np.asarray(g_xtx1), np.asarray(g_xty1), float(g_cnt1))
    assert w_l2 > 0.5 and active_ch == VR2_RIDGE_DIM

    # Gen 2: evaluate STRICTLY OUT-OF-SAMPLE lagged w_lag on fresh batch 2
    s2, td2, kd2, d2, adv2 = _make_batch(202)
    adv2_vr2, _, _, _, vr_fac2 = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv2),
        actor_seat_tb=jnp.asarray(s2, dtype=jnp.int32),
        term_done_tb=jnp.asarray(td2),
        kyoku_done_tb=jnp.asarray(kd2),
        delta_ch_tb=jnp.asarray(d2),
        w_lag=jnp.asarray(est.w_lag),
        hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
        legal_counts_tb=jnp.full((T, B), 4, dtype=jnp.int32),
        desc_bk_tb=jnp.zeros((T, B, 32, 16), dtype=jnp.int8),
        old_lp_tb=jnp.full((T, B, 32), np.log(0.25), dtype=jnp.float32),
        q_priv_tb=jnp.zeros((T, B, 32), dtype=jnp.float32),
        ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
        gamma=gamma,
        gae_lambda=lam,
        dr_control_variate=False,
    )
    ctrl = np.asarray(adv2_vr2, dtype=np.float32) - adv2
    assert abs(float(np.mean(ctrl))) < 0.15, f"Control variate mean drifted: {np.mean(ctrl)}"
    assert float(vr_fac2) > 5.0, f"Expected strong out-of-sample VR, got {float(vr_fac2)}"
    assert float(np.var(np.asarray(adv2_vr2))) < 0.25 * float(np.var(adv2))

    # Estimator JSON persistence bit-exact check
    blob = json.loads(json.dumps(est.export_state()))
    est2 = Vr2AivatEstimator(imag_deal_m=4)
    est2.restore_state(blob)
    np.testing.assert_allclose(est2.G, est.G, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(est2.b, est.b, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(est2.w_lag, est.w_lag, rtol=0.0, atol=0.0)
    assert est2.n == est.n and est2.has_gram == est.has_gram
    del rng


def test_gap_auditor_guards_and_heads() -> None:
    """Verify Strategy Fusion adv_spread_filter_q guard, --wave9-vr-pack cleanup, q_rank4_opp 1/3 CE, and regret_logits."""
    a_cfg = _tiny_model_cfg(is_priv_qcritic=False, depth=1, enable_event_gru=False)
    q_cfg = _tiny_model_cfg(
        is_priv_qcritic=True, enable_qboost_4seat=True, depth=1, enable_event_gru=False
    )
    ap = init_model_params(a_cfg, seed=11)
    qp = init_model_params(q_cfg, seed=12)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    # 1. Fail-fast guard on hidden-world adv_spread_filter_q > 0 (Theorem G6/CF1)
    bad_rl = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        num_minibatches=1,
        adv_spread_filter_q=0.5,
    )
    B = 4
    tok = jnp.zeros((B, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16)
    priv = jnp.zeros((B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    dbk = jnp.zeros((B, 32, 16), dtype=jnp.int8)
    lc = jnp.full((B,), 4, dtype=jnp.int32)
    ch = jnp.zeros((B,), dtype=jnp.int32)
    lp = jnp.full((B, 32), np.log(0.25), dtype=jnp.float32)
    rk4 = jnp.broadcast_to(jnp.array([0.25, 0.25, 0.25, 0.25], dtype=jnp.float32), (B, 4, 4))
    z_b = jnp.zeros((B,), dtype=jnp.float32)

    try:
        actor_minibatch_loss(
            ap,
            a_cfg,
            bad_rl,
            tokens_bf16=tok,
            events_u32=ev,
            event_lens=el,
            desc_bk=dbk,
            legal_counts=lc,
            chosen_local=ch,
            old_logp=lp,
            ema_logp=lp,
            q_priv=jnp.zeros((B, 32), dtype=jnp.float32),
            adv_td=z_b,
            hero_mask=jnp.ones((B,), dtype=jnp.bool_),
            rank4_soft_tgt=rk4,
            hlgauss_tgt=z_b,
            hlgauss_mask=z_b,
            b1_target_u8=jnp.ones((B, 4, 37), dtype=jnp.uint8),
            b2_wait_u64=jnp.zeros((B, 3, 2), dtype=jnp.uint32),
            b2_danger_u64=jnp.zeros((B, 3, 2), dtype=jnp.uint32),
            alpha_q=jnp.float32(1.0),
            ent_scale=jnp.float32(1.0),
        )
        raise AssertionError(
            "Expected ValueError for adv_spread_filter_q > 0 in actor_minibatch_loss"
        )
    except ValueError as exc:
        assert "Strategy Fusion" in str(exc) or "adv_spread_filter_q" in str(exc)

    try:
        Hydra3TpuTrainer(a_cfg, q_cfg, bad_rl, pack_steps=2, auto_warmup_compile=False)
        raise AssertionError("Expected ValueError for adv_spread_filter_q > 0 in Hydra3TpuTrainer")
    except ValueError as exc:
        assert "Strategy Fusion" in str(exc) or "adv_spread_filter_q" in str(exc)

    # 2. --wave9-vr-pack selects proven unbiased VR-2 and excludes Kuba / K=3 / ASI-PPI
    old_argv = sys.argv
    try:
        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            _TABLES_DIR,
            "--out-dir",
            "/home/cachybtw/tmp/unused_vr2_cli_check",
            "--wave9-vr-pack",
        ]
        parsed = train_tpu_v72.parse_args()
        assert parsed.aivat_in_rl is True
        assert parsed.imag_deal_m == 4
        assert parsed.fork_per_seat_draw_queues is True
        assert parsed.kuba_baseline is False
        assert parsed.fork_triangle_k3 is False
        assert parsed.fork_asi_ppi is False

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            _TABLES_DIR,
            "--out-dir",
            "/home/cachybtw/tmp/unused_vr2_cli_check",
            "--adv-spread-filter-q",
            "0.5",
        ]
        try:
            train_tpu_v72.parse_args()
            raise AssertionError("Expected ValueError for --adv-spread-filter-q 0.5")
        except ValueError as exc:
            assert "Strategy Fusion" in str(exc)
    finally:
        sys.argv = old_argv

    # 3. q_rank4_opp 1/3 CE scale + live regret_logits supervision in privq_minibatch_loss
    ch_desc = jnp.zeros((B, 16), dtype=jnp.int8)
    rk4_oh = jnp.zeros((B, 4, 4), dtype=jnp.float32).at[:, 0, 0].set(1.0)
    rk4_oh = rk4_oh.at[:, 1, 1].set(1.0).at[:, 2, 2].set(1.0).at[:, 3, 3].set(1.0)
    ret = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)

    rl_reg_on = V72RlConfig(regret_head=True, regret_weight=1.0, regret_gauge_weight=0.05)
    rl_reg_off = V72RlConfig(regret_head=False)

    (_, aux_on), g_on = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_reg_on,
            tokens_priv_bf16=tok,
            tokens_priv_extra_bf16=priv,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=ret,
            rank4_soft_tgt=rk4_oh,
            hlgauss_tgt=z_b,
            hlgauss_mask=z_b,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    # Zero-initialized w_q_rank4_opp / b_q_rank4_opp => uniform softmax => exact log(4) per seat;
    # scaled by 1/3 across 3 opp seats => exact log(4)!
    assert "q_opp_rk4_ce" in aux_on
    assert abs(float(aux_on["q_opp_rk4_ce"]) - float(np.log(4.0))) < 1.0e-5
    assert float(jnp.linalg.norm(g_on["scorer.b_q_rank4_opp"])) > 1.0e-4
    assert "regret_loss" in aux_on and float(aux_on["regret_loss"]) > 0.0
    assert float(jnp.linalg.norm(g_on["scorer.b_out"])) > 1.0e-5

    (_, aux_off), g_off = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_reg_off,
            tokens_priv_bf16=tok,
            tokens_priv_extra_bf16=priv,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=ret,
            rank4_soft_tgt=rk4_oh,
            hlgauss_tgt=z_b,
            hlgauss_mask=z_b,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    assert "regret_loss" not in aux_off
    assert float(jnp.linalg.norm(g_off["scorer.b_out"])) == 0.0


def test_pool_compat_old_and_new_so() -> None:
    """Graceful fallback for old .so when aivat_in_rl=False; fail-fast when aivat_in_rl=True."""

    class _OldPool:
        def __init__(
            self,
            tables_dir: str,
            b: int,
            c: int,
            t: int,
            s: int,
            r: int,
            tc: int,
            *,
            privq_factorization_a: bool = False,
            crn_group: int = 1,
        ) -> None:
            self.kwargs = (tables_dir, b, c, t, s, r, tc, privq_factorization_a, crn_group)

    class _NewPool:
        fork_per_seat_draw_queues = True
        enable_aivat_vr2 = False

        def __init__(
            self,
            tables_dir: str,
            b: int,
            c: int,
            t: int,
            s: int,
            r: int,
            tc: int,
            *,
            privq_factorization_a: bool = False,
            crn_group: int = 1,
            fork_per_seat_draw_queues: bool = True,
            enable_aivat_vr2: bool = False,
        ) -> None:
            self.psq = fork_per_seat_draw_queues
            self.vr2 = enable_aivat_vr2

    p_old = train_tpu_v72.create_mahcu_tpu_pool(
        _OldPool, _TABLES_DIR, 8, 2, 2, 1, 0, 16, enable_aivat_vr2=False
    )
    assert p_old.kwargs[1] == 8

    try:
        train_tpu_v72.create_mahcu_tpu_pool(
            _OldPool, _TABLES_DIR, 8, 2, 2, 1, 0, 16, enable_aivat_vr2=True
        )
        raise AssertionError("Expected RuntimeError for aivat_in_rl=True on old pool class")
    except RuntimeError as exc:
        assert "enable_aivat_vr2" in str(exc)

    p_new = train_tpu_v72.create_mahcu_tpu_pool(
        _NewPool,
        _TABLES_DIR,
        8,
        2,
        2,
        1,
        0,
        16,
        fork_per_seat_draw_queues=False,
        enable_aivat_vr2=True,
    )
    assert p_new.psq is False and p_new.vr2 is True


def test_vr2_disabled_zero_overhead_invariants() -> None:
    """When aivat_in_rl=False, zero VR-2 buffers/JITs/resume keys are created."""
    a_cfg = _tiny_model_cfg(is_priv_qcritic=False)
    q_cfg = _tiny_model_cfg(is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=3,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        aivat_in_rl=False,
    )
    trainer = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, auto_warmup_compile=False)
    try:
        assert trainer._vr2_estimator is None
        assert trainer._vr2_apply_and_gram is None
        assert trainer._imag_deal_val_chunk is None
        assert "aivat_G" not in trainer.export_trainer_state()
    finally:
        trainer.close()


def test_vr2_end_to_end_3gen_smoke_and_zero_recompiles() -> None:
    """3-gen CPU smoke test with aivat_in_rl=True, imag_deal_m=2, fork_per_seat_draw_queues=True."""
    a_cfg = _tiny_model_cfg(is_priv_qcritic=False)
    q_cfg = _tiny_model_cfg(is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=3,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_replay_passes=0,
        tv_critic_slots=0,
        fork_max_count=0,
        aivat_in_rl=True,
        imag_deal_m=2,
        aivat_ridge=0.002,
        aivat_ema_beta=0.85,
        fork_per_seat_draw_queues=True,
    )
    ap = init_model_params(a_cfg, seed=101)
    qp = init_model_params(q_cfg, seed=102)
    dev = jax.devices()[0]
    state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=303, device=dev)
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=303, auto_warmup_compile=False
    )

    mext = _try_load_native_mext()
    if mext is not None:
        pool = train_tpu_v72.create_mahcu_tpu_pool(
            mext.MahCuTpuPool,
            _TABLES_DIR,
            rl_cfg.batch_per_cohort,
            rl_cfg.num_cohorts,
            2,
            777,
            0,
            16,
            privq_factorization_a=False,
            crn_group=1,
            fork_per_seat_draw_queues=rl_cfg.fork_per_seat_draw_queues,
            enable_aivat_vr2=rl_cfg.aivat_in_rl,
        )
        assert pool.enable_aivat_vr2 is True
        assert pool.fork_per_seat_draw_queues is True
        for c in range(rl_cfg.num_cohorts):
            pool.reset_cohort(c, True)
    else:
        pool = _SyntheticVr2Pool(
            rl_cfg.batch_per_cohort,
            rl_cfg.num_cohorts,
            seed=777,
            fork_per_seat_draw_queues=rl_cfg.fork_per_seat_draw_queues,
            enable_aivat_vr2=rl_cfg.aivat_in_rl,
        )

    def _cache_counts() -> dict[str, int]:
        out: dict[str, int] = {}
        for nm in (
            "_vr2_apply_and_gram",
            "_imag_deal_val_chunk",
            "_sweep_and_gae_full",
            "_actor_mb_step",
            "_critic_mb_step",
        ):
            fn = getattr(trainer, nm, None)
            if fn is not None and hasattr(fn, "_cache_size"):
                out[nm] = int(fn._cache_size())
        return out

    try:
        # Exercise fixed-shape imag_deal_val_chunk directly on real opening deals (2 varying counts)
        if mext is not None and trainer._imag_deal_val_chunk is not None:
            boot_inf = trainer._with_privq_boot_infer(state.privq_ema)
            cb = trainer._imag_chunk_b
            for m_test in (1, 2):
                im = pool.materialize_imag_deals(
                    0,
                    imag_deal_m=m_test,
                    seed=99 + m_test,
                    include_real=True,
                    only_kyoku_done=False,
                )
                assert int(im["n_imag"]) > 0
                take = min(cb, int(im["n_imag"]))
                pb_tok, pb_priv, pb_ev, pb_el, pb_seat = trainer._get_imag_pad_bufs()
                pb_tok[:take] = im["tok_pub_pad128_u16"][:take]
                pb_tok[take:] = 0
                pb_priv[:take] = im["priv_extra_u16"][:take]
                pb_priv[take:] = 0
                pb_ev[:take] = im["events_u32"][:take]
                pb_ev[take:] = 0
                pb_el[:take] = np.asarray(im["event_lens"][:take], dtype=np.int32)
                pb_el[take:] = 0
                pb_seat[:take] = np.asarray(im["seat_ids"][:take], dtype=np.int32)
                pb_seat[take:] = 0
                v_out = np.asarray(
                    trainer._imag_deal_val_chunk(
                        boot_inf,
                        jnp.asarray(pb_tok),
                        jnp.asarray(pb_priv),
                        jnp.asarray(pb_ev),
                        jnp.asarray(pb_el),
                        jnp.asarray(pb_seat),
                    ),
                    dtype=np.float32,
                )
                assert v_out.shape == (cb, 4) and bool(np.all(np.isfinite(v_out[:take])))

        caches_after_gen2: dict[str, int] = {}
        last_m: dict[str, float] = {}
        for gen in (1, 2, 3):
            state, m = trainer.run_generation(state, pool, gen=gen)
            last_m = m
            assert m["nonfinite"] == 0.0
            assert np.isfinite(m["actor/loss_total"])
            assert np.isfinite(m["critic/loss_critic"])
            assert np.isfinite(m["aivat_w_l2"]) and m["aivat_w_l2"] > 0.0
            assert m["aivat_n_imag_kyoku"] >= 0.0
            assert np.isfinite(m["aivat_ch20_std"]) and m["aivat_ch20_std"] >= 0.0
            assert np.isfinite(m["aivat_vr_factor"]) and m["aivat_vr_factor"] > 0.0
            assert np.isfinite(m["aivat_ms"]) and m["aivat_ms"] >= 0.0
            assert m["aivat_active_ch"] > 0.0
            if gen == 2:
                caches_after_gen2 = _cache_counts()
            elif gen == 3:
                caches_after_gen3 = _cache_counts()
                assert caches_after_gen3 == caches_after_gen2, (
                    "Unexpected XLA recompile between gen 2 and gen 3: "
                    f"{caches_after_gen2} -> {caches_after_gen3}"
                )

        assert last_m["aivat_w_l2"] > 0.0

        # Resume-bundle persistence exact round-trip check
        exported = json.loads(json.dumps(trainer.export_trainer_state()))
        for key in ("aivat_G", "aivat_b", "aivat_w", "aivat_n"):
            assert key in exported
        assert len(exported["aivat_G"]) == VR2_RIDGE_DIM
        assert len(exported["aivat_G"][0]) == VR2_RIDGE_DIM
        assert len(exported["aivat_b"]) == VR2_RIDGE_DIM
        assert len(exported["aivat_w"]) == VR2_RIDGE_DIM

        trainer2 = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=303, auto_warmup_compile=False
        )
        try:
            trainer2.restore_trainer_state(exported)
            assert trainer._vr2_estimator is not None and trainer2._vr2_estimator is not None
            np.testing.assert_allclose(
                trainer2._vr2_estimator.G, trainer._vr2_estimator.G, rtol=0.0, atol=0.0
            )
            np.testing.assert_allclose(
                trainer2._vr2_estimator.b, trainer._vr2_estimator.b, rtol=0.0, atol=0.0
            )
            np.testing.assert_allclose(
                trainer2._vr2_estimator.w_lag, trainer._vr2_estimator.w_lag, rtol=0.0, atol=0.0
            )
            assert trainer2._vr2_estimator.n == trainer._vr2_estimator.n
        finally:
            trainer2.close()
    finally:
        trainer.close()


def test_reprice_q_rank4_and_q4_rel_multi_utility_parity() -> None:
    """Verify per-sample 2D/3D `reprice_q_rank4_st` and per-relative-seat `reprice_q4_rel_from_rank4`."""
    rng = np.random.default_rng(202612)
    B, K_act = 8, 6
    profs = np.asarray(list(MULTI_UTILITY_PROFILES.values()), dtype=np.float32)  # [4, 4]
    u4_b4 = profs[np.arange(B) % len(profs)]  # [B, 4]
    q_b4 = rng.normal(0.0, 1.5, size=(B, 4)).astype(np.float32)
    # Force sample 0 saturated at top vertex and sample 1 saturated at bottom vertex to test per-sample clamp
    q_b4[0] = np.array([20.0, -20.0, -20.0, -20.0], dtype=np.float32)
    q_b4[1] = np.array([-20.0, -20.0, -20.0, 20.0], dtype=np.float32)
    dq_b = np.array([-1.0, 1.0, 0.5, -0.5, 0.3, -0.7, 0.2, -0.4], dtype=np.float32)

    q_b4_j = jnp.asarray(q_b4)
    u4_b4_j = jnp.asarray(u4_b4)
    dq_b_j = jnp.asarray(dq_b)

    out_2d = reprice_q_rank4_st(q_b4_j, u4_b4_j, eta=0.25)
    g_2d = jax.grad(lambda q: jnp.sum(reprice_q_rank4_st(q, u4_b4_j, eta=0.25) * dq_b_j))(q_b4_j)
    for i in range(B):
        u_i = u4_b4_j[i]
        dq_i = dq_b_j[i]
        ref_v = reprice_q_rank4_st(q_b4_j[i], u_i, eta=0.25)
        ref_g = jax.grad(lambda q, _u=u_i, _d=dq_i: reprice_q_rank4_st(q, _u, eta=0.25) * _d)(
            q_b4_j[i]
        )
        np.testing.assert_allclose(np.asarray(out_2d[i]), np.asarray(ref_v), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(np.asarray(g_2d[i]), np.asarray(ref_g), rtol=0.0, atol=1e-6)

    # 3D [B, K_act, 4] repriced with [B, 4] broadcast
    q_bk4 = jnp.asarray(rng.normal(0.0, 1.2, size=(B, K_act, 4)).astype(np.float32))
    dq_bk = jnp.asarray(rng.normal(0.0, 1.0, size=(B, K_act)).astype(np.float32))
    out_3d = reprice_q_rank4_st(q_bk4, u4_b4_j, eta=0.25)
    g_3d = jax.grad(lambda q: jnp.sum(reprice_q_rank4_st(q, u4_b4_j, eta=0.25) * dq_bk))(q_bk4)
    for i in range(B):
        u_i = u4_b4_j[i]
        dq_k_i = dq_bk[i]
        ref_v3 = reprice_q_rank4_st(q_bk4[i], u_i, eta=0.25)
        ref_g3 = jax.grad(
            lambda q, _u=u_i, _d=dq_k_i: jnp.sum(reprice_q_rank4_st(q, _u, eta=0.25) * _d)
        )(q_bk4[i])
        np.testing.assert_allclose(np.asarray(out_3d[i]), np.asarray(ref_v3), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(np.asarray(g_3d[i]), np.asarray(ref_g3), rtol=0.0, atol=1e-6)

    # reprice_q4_rel_from_rank4 with per-relative-seat u4 [B, 4_rel, 4_rank] on both [B, 4] and [B, K_act, 4]
    u4_rel4 = jnp.asarray(
        np.stack([profs[(np.arange(B) + r) % len(profs)] for r in range(4)], axis=1)
    )  # [B, 4_rel, 4_rank]
    q_opp_b34 = jnp.asarray(rng.normal(0.0, 1.0, size=(B, 3, 4)).astype(np.float32))
    q4_b = reprice_q4_rel_from_rank4(q_b4_j, q_opp_b34, u4_rel4)
    q4_b_flat = reprice_q4_rel_from_rank4(q_b4_j, q_opp_b34.reshape(B, 12), u4_rel4)
    np.testing.assert_allclose(np.asarray(q4_b), np.asarray(q4_b_flat), rtol=0.0, atol=1e-6)
    p0 = jax.nn.softmax(q_b4_j, axis=-1)
    p_opp = jax.nn.softmax(q_opp_b34, axis=-1)
    np.testing.assert_allclose(
        np.asarray(q4_b[:, 0]),
        np.asarray(jnp.sum(p0 * u4_rel4[:, 0, :], axis=-1)),
        rtol=0.0,
        atol=1e-6,
    )
    for r in range(1, 4):
        np.testing.assert_allclose(
            np.asarray(q4_b[:, r]),
            np.asarray(jnp.sum(p_opp[:, r - 1, :] * u4_rel4[:, r, :], axis=-1)),
            rtol=0.0,
            atol=1e-6,
        )

    q_opp_bk34 = jnp.asarray(rng.normal(0.0, 1.0, size=(B, K_act, 3, 4)).astype(np.float32))
    vmask = jnp.asarray(np.arange(K_act)[None, :] < (np.arange(B) % K_act + 1)[:, None])
    q4_bk = reprice_q4_rel_from_rank4(q_bk4, q_opp_bk34, u4_rel4, valid_mask=vmask)
    for i in range(B):
        for k in range(K_act):
            if bool(vmask[i, k]):
                ref_r0 = jnp.sum(jax.nn.softmax(q_bk4[i, k]) * u4_rel4[i, 0])
                np.testing.assert_allclose(
                    float(q4_bk[i, k, 0]), float(ref_r0), rtol=0.0, atol=1e-6
                )
                for r in range(1, 4):
                    ref_rr = jnp.sum(jax.nn.softmax(q_opp_bk34[i, k, r - 1]) * u4_rel4[i, r])
                    np.testing.assert_allclose(
                        float(q4_bk[i, k, r]), float(ref_rr), rtol=0.0, atol=1e-6
                    )
            else:
                np.testing.assert_allclose(
                    np.asarray(q4_bk[i, k]), np.zeros((4,), dtype=np.float32), rtol=0.0, atol=0.0
                )


if __name__ == "__main__":
    import time

    _t0 = time.perf_counter()
    for _fn in (
        test_vr2_correlation_cholesky_heterogeneous_scale,
        test_vr2_martingale_zero_bias_and_variance_drop,
        test_gap_auditor_guards_and_heads,
        test_pool_compat_old_and_new_so,
        test_vr2_disabled_zero_overhead_invariants,
        test_vr2_end_to_end_3gen_smoke_and_zero_recompiles,
        test_reprice_q_rank4_and_q4_rel_multi_utility_parity,
    ):
        _ts = time.perf_counter()
        _fn()
        print(f"[PASS] {_fn.__name__} ({time.perf_counter() - _ts:.2f}s)", flush=True)
    _mode = "NATIVE _mahcu_tpu_ext" if _try_load_native_mext() is not None else "SYNTHETIC fallback"
    print(f"ALL 7 VR-2 TPU TESTS PASSED ({_mode}) in {time.perf_counter() - _t0:.2f}s!", flush=True)
