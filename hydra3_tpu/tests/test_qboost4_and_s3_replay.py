"""Standalone CPU unit tests for Frontier Wave 2 TPU unlocks:
1. `enable_qboost_4seat` Part 2: 4-seat Turn-by-Turn Expected-SARSA(lambda) GAE parity,
   Monte Carlo zero-bias + strict variance reduction, `RolloutInferParams` preservation,
   and `Hydra3TpuTrainer` rollout sweep + CLI unlock.
2. `Option S3-B` (`--s3-privq-replay`): Multi-view online S_3 suit symmetry on PrivQ
   training & replay passes across `wire_version=7` (`tok_ext_u16`, `chosen_cand_feat_bf16`).
"""

from __future__ import annotations

# ruff: noqa: E402  # Pin CPU platform and persistent XLA cache before importing jax
import importlib.util
import os
import sys
import time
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
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.rl_loss import compute_semimdp_gae
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _as_params_dict,
    make_initial_train_state,
    pack_rollout_infer_params,
    rollout_infer_params_to_dict,
)


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def _ref_cuda_gae_4seat(
    *,
    actor_seat: np.ndarray,
    rewards4: np.ndarray,
    ds4_pts: np.ndarray,
    term_done: np.ndarray,
    kyoku_done: np.ndarray,
    term_rank4_abs: np.ndarray,
    v_exp: np.ndarray,
    q_chosen: np.ndarray,
    boot_rp_abs: np.ndarray,
    u4: np.ndarray,
    v_exp4_rel: np.ndarray,
    q_chosen4_rel: np.ndarray,
    opp_cv_scale: float = 1.0,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: float | None = None,
    use_q_boost: bool = True,
    kyoku_vgrp_rp_abs: np.ndarray | None = None,
    vgrp_blend: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Direct scalar reference loop matching CUDA `v72_gae_4seat_semimdp_kernel` (v72_rl_ops.cu:1157-1183)."""
    T, B = actor_seat.shape
    u4_f = u4.astype(np.float32)
    use_vgrp = (kyoku_vgrp_rp_abs is not None) and (float(vgrp_blend) > 0.0)
    vgrp_b = float(min(max(vgrp_blend, 0.0), 1.0))
    c_inter = (
        float(gae_lam_inter) / max(float(gae_lambda), 1.0e-6)
        if ((not use_vgrp) and (gae_lam_inter is not None))
        else None
    )

    adv_out = np.zeros((T, B), dtype=np.float32)
    ret_out = np.zeros((T, B), dtype=np.float32)
    rk4_out = np.zeros((T, B, 4, 4), dtype=np.float32)
    hlg_out = np.zeros((T, B), dtype=np.float32)
    hlgm_out = np.zeros((T, B), dtype=np.float32)

    for b in range(B):
        gae_a = np.zeros(4, dtype=np.float32)
        gae_c = np.zeros(4, dtype=np.float32)
        opp_ar = np.zeros(4, dtype=np.float32)
        opp_gae = np.zeros(4, dtype=np.float32)
        rp = boot_rp_abs[b].astype(np.float32).copy()
        nv = np.sum(rp * u4_f[None, :], axis=-1).astype(np.float32)
        ar = np.zeros(4, dtype=np.float32)
        kp = np.zeros(4, dtype=np.float32)
        kres = np.zeros(4, dtype=np.bool_)

        for t in range(T - 1, -1, -1):
            is_term = bool(term_done[t, b])
            is_kyoku = is_term or bool(kyoku_done[t, b])
            if is_term:
                gae_a[:] = 0.0
                gae_c[:] = 0.0
                opp_ar[:] = 0.0
                opp_gae[:] = 0.0
                nv[:] = 0.0
                ar[:] = 0.0
                rp[:] = 0.0
                for s_i in range(4):
                    rk = int(np.clip(term_rank4_abs[t, b, s_i], 0, 3))
                    rp[s_i, rk] = 1.0
            if is_kyoku:
                kp[:] = 0.0
                kres[:] = True
            if use_vgrp and bool(kyoku_done[t, b]) and (not is_term):
                assert kyoku_vgrp_rp_abs is not None
                vrp = kyoku_vgrp_rp_abs[t, b].astype(np.float32)
                if float(np.sum(vrp)) > 0.5:
                    vu = np.sum(vrp * u4_f[None, :], axis=-1).astype(np.float32)
                    gae_a = (1.0 - vgrp_b) * gae_a
                    gae_c = (1.0 - vgrp_b) * gae_c
                    opp_ar = (1.0 - vgrp_b) * opp_ar
                    opp_gae = (1.0 - vgrp_b) * opp_gae
                    nv = (1.0 - vgrp_b) * nv + vgrp_b * vu
                    ar = (1.0 - vgrp_b) * ar
                    rp = (1.0 - vgrp_b) * rp + vgrp_b * vrp
            elif (c_inter is not None) and bool(kyoku_done[t, b]) and (not is_term):
                gae_a = np.float32(c_inter) * gae_a
                opp_gae = np.float32(c_inter) * opp_gae

            ar = ar + rewards4[t, b].astype(np.float32)
            kp = kp + ds4_pts[t, b].astype(np.float32)

            s_raw = int(actor_seat[t, b])
            act = s_raw & 3
            vt = float(v_exp[t, b])
            qt = float(q_chosen[t, b])
            opp_tr = float(opp_ar[act]) + (gamma * gae_lambda) * float(opp_gae[act])
            if use_q_boost:
                delta_plus = float(ar[act]) + gamma * float(nv[act]) - qt
                tr_a = delta_plus + (gamma * gae_lambda) * float(gae_a[act])
                tr_c = delta_plus + (gamma * gae_lambda_critic) * float(gae_c[act])
                adv_out[t, b] = np.float32((qt - vt) + tr_a + opp_tr)
                ret_out[t, b] = np.float32(qt + tr_c)
            else:
                delta = float(ar[act]) + gamma * float(nv[act]) - vt
                tr_a = delta + (gamma * gae_lambda) * float(gae_a[act])
                tr_c = delta + (gamma * gae_lambda_critic) * float(gae_c[act])
                adv_out[t, b] = np.float32(tr_a + opp_tr)
                ret_out[t, b] = np.float32(tr_c + vt)

            gae_a[act] = np.float32(tr_a)
            gae_c[act] = np.float32(tr_c)
            opp_gae[act] = np.float32(opp_tr)
            opp_ar[act] = np.float32(0.0)
            ar[act] = np.float32(0.0)
            nv[act] = np.float32(vt)

            if 0 <= s_raw < 4:
                d1 = opp_cv_scale * float(q_chosen4_rel[t, b, 1] - v_exp4_rel[t, b, 1])
                d2 = opp_cv_scale * float(q_chosen4_rel[t, b, 2] - v_exp4_rel[t, b, 2])
                d3 = opp_cv_scale * float(q_chosen4_rel[t, b, 3] - v_exp4_rel[t, b, 3])
                if act == 0:
                    opp_ar[1] -= np.float32(d1)
                    opp_ar[2] -= np.float32(d2)
                    opp_ar[3] -= np.float32(d3)
                elif act == 1:
                    opp_ar[2] -= np.float32(d1)
                    opp_ar[3] -= np.float32(d2)
                    opp_ar[0] -= np.float32(d3)
                elif act == 2:
                    opp_ar[3] -= np.float32(d1)
                    opp_ar[0] -= np.float32(d2)
                    opp_ar[1] -= np.float32(d3)
                else:
                    opp_ar[0] -= np.float32(d1)
                    opp_ar[1] -= np.float32(d2)
                    opp_ar[2] -= np.float32(d3)

            for rel in range(4):
                rk4_out[t, b, rel] = rp[(act + rel) & 3]
            hlg_out[t, b] = kp[act]
            hlgm_out[t, b] = np.float32(1.0 if kres[act] else 0.0)

    return adv_out, ret_out, rk4_out, hlg_out, hlgm_out


def test_compute_semimdp_gae_cuda_parity() -> None:
    """Verify exact 0.0 no-op invariants and <1e-6 CUDA parity across resets, V_GRP, and truncation."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260420)
    T, B = 14, 6
    u4_np = payoff_vector("arena")

    # Non-cyclic seat sequence (simulating Pon/Chi jumps), kyoku resets, terminal resets,
    # and an untruncated horizon tail at t = T - 1.
    actor_seat_np = rng.integers(0, 4, size=(T, B), dtype=np.int32)
    term_done_np = np.zeros((T, B), dtype=np.bool_)
    kyoku_done_np = np.zeros((T, B), dtype=np.bool_)
    kyoku_done_np[3, :] = True
    kyoku_done_np[7, ::2] = True
    term_done_np[7, 1::2] = True
    kyoku_done_np[10, :] = True
    # Leave t = T - 1 non-terminal on half the lanes and terminal on the other half
    term_done_np[T - 1, : B // 2] = False
    term_done_np[T - 1, B // 2 :] = True

    term_rk4_np = np.zeros((T, B, 4), dtype=np.int32)
    for t in range(T):
        for b in range(B):
            term_rk4_np[t, b] = rng.permutation(4).astype(np.int32)
    ds4_np = rng.normal(0.0, 2500.0, size=(T, B, 4)).astype(np.float32)
    term_u_np = u4_np[term_rk4_np]
    rewards4_np = np.where(term_done_np[..., None], term_u_np, np.zeros((T, B, 4), np.float32))

    v_exp_np = rng.normal(0.05, 0.35, size=(T, B)).astype(np.float32)
    q_ch_np = v_exp_np + rng.normal(0.0, 0.20, size=(T, B)).astype(np.float32)
    v_exp4_np = rng.normal(0.0, 0.35, size=(T, B, 4)).astype(np.float32)
    q_ch4_np = v_exp4_np + rng.normal(0.0, 0.25, size=(T, B, 4)).astype(np.float32)
    v_exp4_np[:, :, 0] = v_exp_np
    q_ch4_np[:, :, 0] = q_ch_np

    boot_raw = rng.uniform(0.1, 1.0, size=(B, 4, 4)).astype(np.float32)
    boot_rp_np = boot_raw / np.sum(boot_raw, axis=-1, keepdims=True)
    vgrp_raw = rng.uniform(0.1, 1.0, size=(T, B, 4, 4)).astype(np.float32)
    vgrp_rp_np = np.where(
        (kyoku_done_np & (~term_done_np))[..., None, None],
        vgrp_raw / np.sum(vgrp_raw, axis=-1, keepdims=True),
        np.float32(0.0),
    )

    kw_base: dict[str, Any] = {
        "actor_seat": jnp.asarray(actor_seat_np),
        "rewards4": jnp.asarray(rewards4_np),
        "ds4_pts": jnp.asarray(ds4_np),
        "term_done": jnp.asarray(term_done_np),
        "kyoku_done": jnp.asarray(kyoku_done_np),
        "term_rank4_abs": jnp.asarray(term_rk4_np),
        "v_exp": jnp.asarray(v_exp_np),
        "q_chosen": jnp.asarray(q_ch_np),
        "boot_rp_abs": jnp.asarray(boot_rp_np),
        "u4": jnp.asarray(u4_np),
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "gae_lambda_critic": 1.0,
        "use_q_boost": True,
    }
    out_base = compute_semimdp_gae(**kw_base)

    # 1. Exact 0.0 no-op invariants
    out_none_v = compute_semimdp_gae(
        **kw_base, v_exp4_rel=None, q_chosen4_rel=jnp.asarray(q_ch4_np)
    )
    out_none_q = compute_semimdp_gae(
        **kw_base, v_exp4_rel=jnp.asarray(v_exp4_np), q_chosen4_rel=None
    )
    out_scale0 = compute_semimdp_gae(
        **kw_base,
        v_exp4_rel=jnp.asarray(v_exp4_np),
        q_chosen4_rel=jnp.asarray(q_ch4_np),
        opp_cv_scale=0.0,
    )
    out_eq = compute_semimdp_gae(
        **kw_base,
        v_exp4_rel=jnp.asarray(v_exp4_np),
        q_chosen4_rel=jnp.asarray(v_exp4_np),
        opp_cv_scale=1.0,
    )
    q_only_r0 = v_exp4_np.copy()
    q_only_r0[:, :, 0] += 5.0
    out_r0_only = compute_semimdp_gae(
        **kw_base,
        v_exp4_rel=jnp.asarray(v_exp4_np),
        q_chosen4_rel=jnp.asarray(q_only_r0),
        opp_cv_scale=1.0,
    )
    for label, cand in (
        ("v_exp4_rel=None", out_none_v),
        ("q_chosen4_rel=None", out_none_q),
        ("opp_cv_scale=0.0", out_scale0),
        ("q_chosen4==v_exp4", out_eq),
        ("rel0_only_diff", out_r0_only),
    ):
        for a, b_arr in zip(out_base, cand):
            diff = float(jnp.max(jnp.abs(a - b_arr)))
            assert diff == 0.0, f"{label} produced non-zero diff={diff}"

    # 2. Exact CUDA reference parity across standard, scaled, Decoupled-GAE, and V_GRP modes
    for mode_name, extra_kw in (
        ("standard_scale1", {"opp_cv_scale": 1.0}),
        ("standard_scale065", {"opp_cv_scale": 0.65}),
        ("decoupled_gae_inter", {"opp_cv_scale": 1.0, "gae_lam_inter": 0.50}),
        (
            "vgrp_full",
            {"opp_cv_scale": 1.0, "kyoku_vgrp_rp_abs": jnp.asarray(vgrp_rp_np), "vgrp_blend": 1.0},
        ),
        (
            "vgrp_half",
            {
                "opp_cv_scale": 0.75,
                "kyoku_vgrp_rp_abs": jnp.asarray(vgrp_rp_np),
                "vgrp_blend": 0.5,
            },
        ),
    ):
        got = compute_semimdp_gae(
            **kw_base,
            v_exp4_rel=jnp.asarray(v_exp4_np),
            q_chosen4_rel=jnp.asarray(q_ch4_np),
            **extra_kw,
        )
        ref_extra = dict(extra_kw)
        if "kyoku_vgrp_rp_abs" in ref_extra:
            ref_extra["kyoku_vgrp_rp_abs"] = vgrp_rp_np
        ref = _ref_cuda_gae_4seat(
            actor_seat=actor_seat_np,
            rewards4=rewards4_np,
            ds4_pts=ds4_np,
            term_done=term_done_np,
            kyoku_done=kyoku_done_np,
            term_rank4_abs=term_rk4_np,
            v_exp=v_exp_np,
            q_chosen=q_ch_np,
            boot_rp_abs=boot_rp_np,
            u4=u4_np,
            v_exp4_rel=v_exp4_np,
            q_chosen4_rel=q_ch4_np,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_critic=1.0,
            use_q_boost=True,
            **ref_extra,
        )
        for field_name, g_arr, r_arr in zip(
            ("adv_td", "returns", "rank4_soft_tgt", "hlgauss_tgt", "hlgauss_mask"),
            got,
            ref,
        ):
            max_abs = float(np.max(np.abs(np.asarray(g_arr) - r_arr)))
            assert max_abs < 1.0e-6, f"{mode_name}.{field_name} mismatch: max_abs={max_abs}"

        # Horizon-truncation safety guard: final step t=T-1 must match baseline identically
        # (non-acting CV at t=T-1 is applied AFTER seat s_{T-1} reads ar & boot_rp_abs).
        if mode_name == "standard_scale1":
            assert float(jnp.max(jnp.abs(got.adv_td[T - 1] - out_base.adv_td[T - 1]))) == 0.0
            assert float(jnp.max(jnp.abs(got.returns[T - 1] - out_base.returns[T - 1]))) == 0.0
            # Earlier hero turns MUST differ once opponent CVs cancel non-zero opponent swings
            assert float(jnp.max(jnp.abs(got.adv_td[: T - 1] - out_base.adv_td[: T - 1]))) > 1.0e-2

    print(
        f"[PASS] test_compute_semimdp_gae_cuda_parity [{time.perf_counter() - t0:.2f}s]",
        flush=True,
    )


def test_monte_carlo_zero_bias_and_variance_reduction() -> None:
    """Prove unbiasedness (|E[A_qb4] - E[A_base]| < 3*SE) and >2x variance reduction on 4,000 games."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260421)
    N = 4000
    T = 4
    u4_np = payoff_vector("arena")

    # Non-uniform behavior policies across all 4 seats; opponent actions strongly shift hero return.
    p0 = np.array([0.70, 0.30], dtype=np.float64)
    e0 = np.array([+0.20, -0.20], dtype=np.float64)
    p1 = np.array([0.20, 0.50, 0.30], dtype=np.float64)
    e1 = np.array([+1.50, -0.30, -0.50], dtype=np.float64)
    p2 = np.array([0.15, 0.25, 0.60], dtype=np.float64)
    e2 = np.array([-1.80, +1.20, -0.05], dtype=np.float64)
    p3 = np.array([0.35, 0.65], dtype=np.float64)
    e3 = np.array([+1.30, -0.70], dtype=np.float64)

    a0 = rng.choice(2, size=N, p=p0)
    a1 = rng.choice(3, size=N, p=p1)
    a2 = rng.choice(3, size=N, p=p2)
    a3 = rng.choice(2, size=N, p=p3)
    eps_chance = rng.normal(0.0, 0.20, size=N)

    eff0 = e0[a0]
    eff1 = e1[a1]
    eff2 = e2[a2]
    eff3 = e3[a3]
    hero_return = eff0 + eff1 + eff2 + eff3 + eps_chance

    actor_seat = np.broadcast_to(np.arange(4, dtype=np.int32)[:, None], (T, N)).copy()
    rewards4 = np.zeros((T, N, 4), dtype=np.float32)
    rewards4[3, :, 0] = hero_return.astype(np.float32)
    ds4_pts = np.zeros((T, N, 4), dtype=np.float32)
    term_done = np.zeros((T, N), dtype=np.bool_)
    term_done[3, :] = True
    kyoku_done = term_done.copy()
    term_rk4 = np.broadcast_to(np.arange(4, dtype=np.int32)[None, None, :], (T, N, 4)).copy()
    boot_rp = np.full((N, 4, 4), 0.25, dtype=np.float32)

    v_exp = np.zeros((T, N), dtype=np.float32)
    q_ch = np.zeros((T, N), dtype=np.float32)
    v_exp[0, :] = np.float32(np.dot(p0, e0))
    q_ch[0, :] = eff0.astype(np.float32)

    # Imperfect (biased & scaled 0.85x + 0.35 offset) opponent critic to prove zero bias holds
    # for ANY critic as long as V_exp^(p) = E_{A ~ p_beh}[Q^(p)(A)] under exact behavior p_beh!
    c_scale = 0.85
    c_bias = 0.35
    v_exp4_rel = np.zeros((T, N, 4), dtype=np.float32)
    q_ch4_rel = np.zeros((T, N, 4), dtype=np.float32)

    # t=1, acting=1 -> hero (abs 0) is relative seat (0 - 1) & 3 = 3
    q1_all = c_scale * (eff0[:, None] + e1[None, :]) + c_bias
    v_exp4_rel[1, :, 3] = np.sum(q1_all * p1[None, :], axis=-1).astype(np.float32)
    q_ch4_rel[1, :, 3] = q1_all[np.arange(N), a1].astype(np.float32)

    # t=2, acting=2 -> hero (abs 0) is relative seat (0 - 2) & 3 = 2
    q2_all = c_scale * ((eff0 + eff1)[:, None] + e2[None, :]) + c_bias
    v_exp4_rel[2, :, 2] = np.sum(q2_all * p2[None, :], axis=-1).astype(np.float32)
    q_ch4_rel[2, :, 2] = q2_all[np.arange(N), a2].astype(np.float32)

    # t=3, acting=3 -> hero (abs 0) is relative seat (0 - 3) & 3 = 1
    q3_all = c_scale * ((eff0 + eff1 + eff2)[:, None] + e3[None, :]) + c_bias
    v_exp4_rel[3, :, 1] = np.sum(q3_all * p3[None, :], axis=-1).astype(np.float32)
    q_ch4_rel[3, :, 1] = q3_all[np.arange(N), a3].astype(np.float32)

    common_kw: dict[str, Any] = {
        "actor_seat": jnp.asarray(actor_seat),
        "rewards4": jnp.asarray(rewards4),
        "ds4_pts": jnp.asarray(ds4_pts),
        "term_done": jnp.asarray(term_done),
        "kyoku_done": jnp.asarray(kyoku_done),
        "term_rank4_abs": jnp.asarray(term_rk4),
        "v_exp": jnp.asarray(v_exp),
        "q_chosen": jnp.asarray(q_ch),
        "boot_rp_abs": jnp.asarray(boot_rp),
        "u4": jnp.asarray(u4_np),
        "gamma": 1.0,
        "gae_lambda": 0.95,
        "use_q_boost": True,
    }
    a_base = np.asarray(compute_semimdp_gae(**common_kw).adv_td[0], dtype=np.float64)
    a_qb4 = np.asarray(
        compute_semimdp_gae(
            **common_kw,
            v_exp4_rel=jnp.asarray(v_exp4_rel),
            q_chosen4_rel=jnp.asarray(q_ch4_rel),
            opp_cv_scale=1.0,
        ).adv_td[0],
        dtype=np.float64,
    )

    mean_diff = abs(float(np.mean(a_qb4) - np.mean(a_base)))
    se_base = float(np.std(a_base, ddof=1) / np.sqrt(N))
    var_base = float(np.var(a_base, ddof=1))
    var_qb4 = float(np.var(a_qb4, ddof=1))
    assert mean_diff < 3.0 * se_base, (
        f"Biased 4-seat QBoost estimator: |E[A_qb4]-E[A_base]|={mean_diff:.5f} >= 3*SE={3 * se_base:.5f}"
    )
    assert var_qb4 < 0.5 * var_base, (
        f"Insufficient variance reduction: Var(A_qb4)={var_qb4:.5f} vs 0.5*Var(A_base)={0.5 * var_base:.5f}"
    )
    # Check per-action conditional unbiasedness too (hero policy gradient zero-bias invariant)
    for act_val in (0, 1):
        mask = a0 == act_val
        c_diff = abs(float(np.mean(a_qb4[mask]) - np.mean(a_base[mask])))
        c_se = float(np.std(a_base[mask], ddof=1) / np.sqrt(int(np.sum(mask))))
        assert c_diff < 3.0 * c_se, (
            f"Conditional bias on a0={act_val}: {c_diff:.5f} >= {3 * c_se:.5f}"
        )

    print(
        "[PASS] test_monte_carlo_zero_bias_and_variance_reduction "
        f"(var_ratio={var_qb4 / var_base:.4f}, mean_diff={mean_diff:.5f}, 3*SE={3 * se_base:.5f}) "
        f"[{time.perf_counter() - t0:.2f}s]",
        flush=True,
    )


class _TinyV73MockPool:
    """Self-contained wire_version=7 CPU mock pool with valid suited descriptors & 96-slot events."""

    def __init__(self, num_cohorts: int, batch: int, seed: int = 2026) -> None:
        self.num_cohorts = int(num_cohorts)
        self.batch = int(batch)
        self._rng = np.random.default_rng(seed)
        self._step_i = 0
        self._views_by_c = [self._make_view(c) for c in range(self.num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B = self.batch
        rng = self._rng
        tok = _f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
        priv = _f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)))
        tok_ext = _f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)))
        cand_feat = _f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(B, 32, CAND_FEAT_COLS_V73)))

        ev = np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32)
        el = np.full((B,), 80, dtype=np.int32)
        for b in range(B):
            for t in range(80):
                rel_s = t & 3
                kind = 1 + (t % 7)
                tile37 = int(rng.integers(0, 34))
                meld_lo = int(rng.integers(0, 25)) if (3 <= kind <= 7) else 0
                word = (
                    (rel_s & 3)
                    | ((kind & 0xF) << 2)
                    | ((tile37 & 0x3F) << 6)
                    | ((meld_lo & 0x3F) << 16)
                )
                ev[b, t] = np.uint32(word)

        desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
        aids_bk = np.zeros((B, 32), dtype=np.int32)
        lc = np.full((B,), 4, dtype=np.int32)
        # 4 valid legal actions with suited faces so S_3 permutations actively remap tiles
        for k, (kind_k, face_k) in enumerate(((1, 2), (1, 12), (4, 21), (3, 5))):
            desc_bk[:, k, 0] = np.int8(face_k)
            desc_bk[:, k, 1] = np.int8(kind_k)
            desc_bk[:, k, 2] = np.int8(3 if kind_k == 4 else -1)
            desc_bk[:, k, 3] = np.int8(face_k)
            desc_bk[:, k, 6] = np.int8(1 if kind_k == 3 else 0)
            desc_bk[:, k, 7] = np.int8(face_k + 1 if kind_k == 4 else face_k)
            desc_bk[:, k, 8] = np.int8(face_k + 2 if kind_k == 4 else -1)
            desc_bk[:, k, 9:11] = np.int8(-1)
            aids_bk[:, k] = face_k

        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0] = 1
        ranks = np.array([[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]], dtype=np.int32)
        term_rk = np.tile(ranks, ((B + 3) // 4, 1))[:B].copy()
        return {
            "tok_pub_u16": tok,
            "tok_pub_pad128_u16": tok,
            "priv_extra_u16": priv,
            "tok_ext_u16": tok_ext,
            "cand_feat_u16": cand_feat,
            "events_u32": ev,
            "event_lens": el,
            "desc_bk": desc_bk,
            "cand_action_id_bk": aids_bk,
            "cand_offsets": (np.arange(B, dtype=np.int32) * 4),
            "cand_action_id": aids_bk[:, :4].reshape(-1),
            "legal_counts": lc,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": np.full((B,), c % 4, dtype=np.int32),
            "term_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_open_mask": np.zeros((B,), dtype=np.uint8),
            "kyoku_dama_win_mask": np.zeros((B, 4), dtype=np.uint8),
            "kyoku_open_win_mask": np.zeros((B, 4), dtype=np.uint8),
            "term_rank4": term_rk,
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "step_call_opp": np.zeros((B,), dtype=np.uint8),
            "step_call_chosen": np.zeros((B,), dtype=np.uint8),
            "step_riichi_opp": np.zeros((B,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((B,), dtype=np.uint8),
            "step_win_legal": np.zeros((B,), dtype=np.uint8),
            "step_win_chosen": np.zeros((B,), dtype=np.uint8),
            "step_ron": np.zeros((B,), dtype=np.uint8),
            "step_tsumo": np.zeros((B,), dtype=np.uint8),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views_by_c[c]

    def step_and_encode(self, c: int, actions: np.ndarray, *_args: Any, **_kwargs: Any) -> None:
        del actions
        self._step_i += 1
        v = self._views_by_c[c]
        B = self.batch
        v["actor_seat"][:] = (v["actor_seat"] + 1) & 3
        is_k = (self._step_i % 2) == 0
        is_t = (self._step_i % 4) == 0
        v["kyoku_done"][:] = 1 if is_k else 0
        v["term_done"][:] = 1 if is_t else 0
        v["ds4_pts"].fill(0.0)
        if is_k:
            v["ds4_pts"][:, 0] = 60.0
            v["ds4_pts"][:, 1] = -60.0
            v["step_stats_u32"][:] = np.array(
                [B, 0, B, 0, B, B, B, 0, B, B if is_t else 0], dtype=np.uint32
            )
        else:
            v["step_stats_u32"].fill(0)


def test_trainer_qboost4_and_s3_replay_wire_v7() -> None:
    """End-to-end 2-gen CPU Hydra3TpuTrainer smoke test for --qboost-4seat + --s3-privq-replay on v7.3."""
    t0 = time.perf_counter()

    # 1. Verify CLI flags in train_tpu_v72.py (default-OFF + unlocked --qboost-4seat & --s3-privq-replay)
    tmod = _load_script_module(
        "train_tpu_v72_qb4_s3", _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
    )
    orig_argv = list(sys.argv)
    try:
        sys.argv = ["train_tpu_v72.py", "--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
        args_default = tmod.parse_args()
        assert args_default.qboost_4seat is False
        assert args_default.s3_privq_replay is False

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--qboost-4seat",
            "--s3-privq-replay",
        ]
        args_on = tmod.parse_args()
        assert args_on.qboost_4seat is True
        assert args_on.s3_privq_replay is True
    finally:
        sys.argv = orig_argv

    # 2. Verify RolloutInferParams preserves scorer.w_q_rank4_opp/b_q_rank4_opp iff enable_qboost_4seat
    actor_cfg = V72ModelConfig(
        preset="tiny_qb4_s3",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=False,
        enable_event_gru=True,
        enable_attn_res=True,
        enable_graph_bias=True,
        wire_version=WIRE_VERSION_V73,
    )
    privq_cfg_on = V72ModelConfig(
        preset="tiny_qb4_s3",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=True,
        enable_event_gru=True,
        enable_attn_res=True,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=True,
        wire_version=WIRE_VERSION_V73,
    )
    privq_cfg_off = V72ModelConfig(
        preset="tiny_qb4_s3",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=True,
        enable_event_gru=True,
        enable_attn_res=True,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=False,
        wire_version=WIRE_VERSION_V73,
    )

    ap = init_model_params(actor_cfg, seed=101, zero_init_v73=False)
    qp_on = init_model_params(privq_cfg_on, seed=102, zero_init_v73=False)
    qp_off = init_model_params(privq_cfg_off, seed=102, zero_init_v73=False)

    inf_on = pack_rollout_infer_params(qp_on, privq_cfg_on)
    assert inf_on.scorer_w_q_rank4_opp is not None and inf_on.scorer_b_q_rank4_opp is not None
    dict_on = rollout_infer_params_to_dict(inf_on)
    assert "scorer.w_q_rank4_opp" in dict_on and "scorer.b_q_rank4_opp" in dict_on
    assert "scorer.w_q_rank4_opp" in _as_params_dict(inf_on)

    inf_off = pack_rollout_infer_params(qp_off, privq_cfg_off)
    assert inf_off.scorer_w_q_rank4_opp is None and inf_off.scorer_b_q_rank4_opp is None
    dict_off = rollout_infer_params_to_dict(inf_off)
    assert "scorer.w_q_rank4_opp" not in dict_off and "scorer.b_q_rank4_opp" not in dict_off

    # 3. 2-generation tiny end-to-end Hydra3TpuTrainer run with enable_qboost_4seat=True,
    #    s3_privq_replay=True, critic_replay_gens=2, critic_replay_passes=1, wire_version=7.
    rl_on = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        lr_warmup_gens=1,
        alpha_q_start=0.5,
        alpha_q_end=1.0,
        alpha_q_warmup_gens=1,
        use_muon=False,
        opt_mode="adamw",
        critic_replay_gens=2,
        critic_replay_passes=1,
        s3_privq_replay=True,
        tv_critic_slots=0,
        fork_max_count=0,
        wire_version=WIRE_VERSION_V73,
    )
    rl_no_s3 = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        lr_warmup_gens=1,
        alpha_q_start=0.5,
        alpha_q_end=1.0,
        alpha_q_warmup_gens=1,
        use_muon=False,
        opt_mode="adamw",
        critic_replay_gens=2,
        critic_replay_passes=1,
        s3_privq_replay=False,
        tv_critic_slots=0,
        fork_max_count=0,
        wire_version=WIRE_VERSION_V73,
    )

    state0 = make_initial_train_state(ap, qp_on, actor_cfg, privq_cfg_on, seed=303, use_muon=False)
    w_opp_init = np.array(jax.device_get(state0.privq["scorer.w_q_rank4_opp"]), copy=True)
    b_opp_init = np.array(jax.device_get(state0.privq["scorer.b_q_rank4_opp"]), copy=True)
    assert float(np.max(np.abs(w_opp_init))) == 0.0
    assert float(np.max(np.abs(b_opp_init))) == 0.0

    trainer = Hydra3TpuTrainer(
        actor_cfg, privq_cfg_on, rl_on, pack_steps=2, seed=404, auto_warmup_compile=False
    )
    pool = _TinyV73MockPool(num_cohorts=1, batch=4, seed=505)
    try:
        wt_on = trainer.warmup_compile(state0, max_workers=1, force_on_cpu=True)
        assert "compile_sweep_and_gae_full_s" in wt_on and "compile_critic_mb_step_s" in wt_on

        state1, m1 = trainer.run_generation(state0, pool, gen=1)
        stem_w_gen1_s3 = np.array(jax.device_get(state1.privq["stem.w"]), copy=True)
        state2, m2 = trainer.run_generation(state1, pool, gen=2)

        assert trainer._replay_ring.slab is not None
        assert trainer._replay_ring.slab.tok_ext_bf16 is not None
        assert trainer._replay_ring.slab.chosen_cand_feat_bf16 is not None
        assert trainer._replay_ring.slab.events_u32.shape[-1] == MAX_EVENTS_V73
        assert trainer.critic_opt_steps == 3, (
            f"Expected 3 critic steps (gen1 + gen2 + gen2 replay), got {trainer.critic_opt_steps}"
        )
    finally:
        trainer.close()

    for g_idx, m in ((1, m1), (2, m2)):
        assert m["nonfinite"] == 0.0, f"Gen {g_idx} produced non-finite gradients!"
        assert "critic/q_opp_rk4_ce" in m and "q_opp_rk4_ce" in m
        assert np.isfinite(m["q_opp_rk4_ce"]) and m["q_opp_rk4_ce"] > 0.0, (
            f"Gen {g_idx} invalid q_opp_rk4_ce={m['q_opp_rk4_ce']}"
        )
        assert np.isfinite(m["critic/loss_critic"]) and np.isfinite(m["actor/loss_total"])
    assert m2["replay_gens_fill"] == 2.0

    w_opp_after = np.asarray(jax.device_get(state2.privq["scorer.w_q_rank4_opp"]), dtype=np.float32)
    b_opp_after = np.asarray(jax.device_get(state2.privq["scorer.b_q_rank4_opp"]), dtype=np.float32)
    assert np.all(np.isfinite(w_opp_after)) and np.all(np.isfinite(b_opp_after))
    w_opp_delta = float(np.linalg.norm(w_opp_after - w_opp_init))
    b_opp_delta = float(np.linalg.norm(b_opp_after - b_opp_init))
    assert w_opp_delta > 0.0, "Zero gradient flow into scorer.w_q_rank4_opp!"
    assert b_opp_delta > 0.0, "Zero gradient flow into scorer.b_q_rank4_opp!"

    # 4. Prove s3_privq_replay=True actively permutes PrivQ inputs vs s3_privq_replay=False
    #    (non-S3-symmetric random init -> distinct PrivQ parameter updates) and warmup_compile
    #    stays clean for default-OFF (enable_qboost_4seat=False, s3_privq_replay=False).
    state0_nos3 = make_initial_train_state(
        ap, qp_on, actor_cfg, privq_cfg_on, seed=303, use_muon=False
    )
    trainer_nos3 = Hydra3TpuTrainer(
        actor_cfg, privq_cfg_on, rl_no_s3, pack_steps=2, seed=404, auto_warmup_compile=False
    )
    pool_nos3 = _TinyV73MockPool(num_cohorts=1, batch=4, seed=505)
    try:
        state1_nos3, m1_nos3 = trainer_nos3.run_generation(state0_nos3, pool_nos3, gen=1)
    finally:
        trainer_nos3.close()
    assert m1_nos3["nonfinite"] == 0.0
    stem_w_gen1_nos3 = np.asarray(jax.device_get(state1_nos3.privq["stem.w"]), dtype=np.float32)
    s3_stem_diff = float(np.max(np.abs(stem_w_gen1_s3 - stem_w_gen1_nos3)))
    assert s3_stem_diff > 0.0, "s3_privq_replay=True had zero effect on PrivQ stem.w update!"

    state0_off = make_initial_train_state(
        ap, qp_off, actor_cfg, privq_cfg_off, seed=303, use_muon=False
    )
    trainer_off = Hydra3TpuTrainer(
        actor_cfg, privq_cfg_off, rl_no_s3, pack_steps=2, seed=404, auto_warmup_compile=False
    )
    try:
        wt_off = trainer_off.warmup_compile(state0_off, max_workers=1, force_on_cpu=True)
        assert "compile_sweep_and_gae_full_s" in wt_off and "compile_critic_mb_step_s" in wt_off
    finally:
        trainer_off.close()

    print(
        "[PASS] test_trainer_qboost4_and_s3_replay_wire_v7 "
        f"(q_opp_ce={m1['q_opp_rk4_ce']:.4f}->{m2['q_opp_rk4_ce']:.4f}, "
        f"||dw_opp||={w_opp_delta:.5f}, s3_stem_diff={s3_stem_diff:.6f}) "
        f"[{time.perf_counter() - t0:.2f}s]",
        flush=True,
    )


def main() -> int:
    test_compute_semimdp_gae_cuda_parity()
    test_monte_carlo_zero_bias_and_variance_reduction()
    test_trainer_qboost4_and_s3_replay_wire_v7()
    print("ALL 3/3 qboost4 + s3_privq_replay tests PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
