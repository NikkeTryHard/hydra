"""Comprehensive CPU verification suite for Clean Pure Zero-RL v7.2-Clean TPU Engine.

Run strictly with JAX_PLATFORMS=cpu (no GPU/remote calls, < 30s total):
1. Exact B1 / max(N_unseen, 1) VJP + PG-vs-RL gradient cosine alignment (> 0.85).
2. Event-GRU kPubEvChi == 3 (both XLA & time-major + vmem source), 100x scratch init parity,
   scorer.w_out scale, --qboost-4seat compat, and enable_graph_bias=False guard.
3. 2C safe_clamped_st: bounded extreme-target logits + 100% inward saddle escape.
4. Optimizer: use_muon=False full Cautious-AdamW (bit-exact + SimBaV2 L2), Per-Head Pion(2,3)
   (w_qgkv row-sliced + w_o COLUMN-sliced) + Whole-Matrix Pion(3,2), Hyperball radius conservation,
   Region-B permanent NaN poisoning guard (0.0 diff on ALL params/moments/step), decoupled region_b_wd.
5. RL Math: Forward-KL EMAgnet exact (pi - p_ema) grad, dual_clip-matched DR exact 0.0 bias,
   kuba_baseline auto-disabled under DR, adv_spread_filter_q / float(B) norm, crn_group=4 exact LOO,
   H3GrpOracle loading real v7/v7.1/assets/grp_v71.bin.
6. 1/8 held-out TV leak zeroed in Online TD & Critic Replay, Flat-Pool Stratified Bernoulli G1-TV
   (0.00% leakage, horizon-independent length scaling), hanchan-boundary-only league seat stability
   (0 mid-hanchan scrambles, >= 25% 1v3), fork hero_mask + held-out exclusion, actor_accum_gens=2,
   decoupled eval_ema, TETHER EB cstar non-collapse, VRPO two-timescale LR & decay_clip.
7. eval_tpu.py timeout -1 guard, exact unbiased rank_rates, VR-1A indep_dir_seeds, start_gen pool salting.
8. Atomic safetensors __metadata__ + canary_logit_hash + opt_state + tv_ring_state.npz round-trip.
9. Offline TPU v6e 14m tier2 StableHLO hygiene (0 [2048,39,384], 0 scatter) for pion & adamw!
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import math
import sys
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.eval_tpu import evaluate_h2h_tpu
from hydra3_tpu.model import (
    _b1_sinkhorn_fwd_impl,
    b1_cd1_fused_kl_loss,
    forward_model,
    reprice_q_rank4_st,
)
from hydra3_tpu.optim import (
    _cautious_adamw_tensor,
    _ns_wide,
    generation_schedule,
    init_opt_state,
    optimizer_step,
    param_allows_wd,
    resolve_opt_mode,
)
from hydra3_tpu.rl_loss import (
    H3GrpOracle,
    actor_minibatch_loss,
    apply_crn_group_loo,
    privq_minibatch_loss,
)
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    init_model_params,
    load_opt_state_safetensors,
    load_safetensors_metadata,
    load_safetensors_params,
    opt_state_to_numpy,
    params_to_numpy_f32,
    save_opt_state_safetensors,
    save_safetensors_numpy,
    save_safetensors_params,
)
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing
from hydra3_tpu.trainer import Hydra3TpuTrainer, StepOutcome, make_initial_train_state

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "hydra3_tpu" / "scripts"))


def _make_dummy_actor_batch(B: int = 8, seed: int = 7) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok = jnp.asarray(
        rng.normal(0, 0.3, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = np.zeros((B, 72), dtype=np.uint32)
    el = np.ones((B,), dtype=np.int32)
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    lcs = np.full((B,), 6, dtype=np.int32)
    for b in range(B):
        for k in range(6):
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = k
    old_lp = np.full((B, 32), -1e30, dtype=np.float32)
    old_lp[:, :6] = np.log(1.0 / 6.0)
    ema_lp = old_lp.copy()
    q_priv = np.zeros((B, 32), dtype=np.float32)
    q_priv[:, :6] = rng.normal(0.0, 0.3, (B, 6)).astype(np.float32)
    b1 = np.zeros((B, 4, 37), dtype=np.uint8)
    for b in range(B):
        for j in range(28):
            for _ in range(3):
                b1[b, int(rng.integers(0, 4)), j] += 1
        for j in range(34, 37):
            b1[b, int(rng.integers(0, 4)), j] += 1
    return {
        "tokens_bf16": tok,
        "events_u32": jnp.asarray(ev),
        "event_lens": jnp.asarray(el),
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lcs),
        "chosen_local": jnp.asarray(rng.integers(0, 6, size=B), dtype=jnp.int32),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(ema_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(rng.normal(0.0, 0.5, size=B).astype(np.float32)),
        "hero_mask": jnp.ones((B,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)),
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.asarray(b1),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
    }


def test_1_b1_unseen_norm_and_pg_alignment() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(1234)
    # Mix early kyoku (N_unseen=105) and late kyoku (N_unseen=24) in one batch!
    B = 4
    logits = jnp.asarray(rng.normal(0, 0.6, (B, 4, 37)).astype(np.float32))
    T = np.zeros((B, 4, 37), dtype=np.float32)
    counts = [105, 84, 48, 24]
    for b, cnt in enumerate(counts):
        for _ in range(cnt):
            T[b, int(rng.integers(0, 4)), int(rng.integers(0, 37))] += 1.0
    T_j = jnp.asarray(T)
    r_j = jnp.sum(T_j, axis=-1)
    u_j = jnp.sum(T_j, axis=-2)

    loss_val = float(b1_cd1_fused_kl_loss(logits, T_j, r_j, u_j))
    assert 0.1 < loss_val < 2.5, f"Normalized B1 KL out of expected O(0.5-1.5) range: {loss_val}"
    g_schur = jax.grad(lambda z: b1_cd1_fused_kl_loss(z, T_j, r_j, u_j))(logits)

    def _unrolled(z):
        P = _b1_sinkhorn_fwd_impl(z, r_j, u_j, max_iters=60)
        pos = T_j > 0.0
        ts = jnp.where(pos, T_j, 1.0)
        kl = jnp.where(pos, ts * (jnp.log(ts) - jnp.log(jnp.maximum(P, 1.0e-30))), 0.0) - T_j + P
        n_unseen = jnp.maximum(jnp.sum(r_j, axis=-1), 1.0)
        return jnp.mean(jnp.sum(kl, axis=(-2, -1)) / n_unseen)

    g_unr = jax.grad(_unrolled)(logits)
    rel = float(jnp.linalg.norm(g_schur - g_unr) / jnp.linalg.norm(g_unr))
    assert rel < 1e-6, f"Exact per-N_unseen B1 Schur VJP mismatch: rel={rel}"

    # Verify PG vs (PG + 0.10*B1) backbone gradient cosine alignment > 0.85!
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=17)
    batch = _make_dummy_actor_batch(B=8, seed=19)
    rl_pg = V72RlConfig(
        b1_weight=0.0,
        b2_weight=0.0,
        rank4_weight=0.0,
        hlgauss_weight=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        ent_scale_start=0.0,
        ent_scale_end=0.0,
    )
    rl_b1 = V72RlConfig(
        b1_weight=0.10,
        b2_weight=0.0,
        rank4_weight=0.0,
        hlgauss_weight=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        ent_scale_start=0.0,
        ent_scale_end=0.0,
    )

    (_, aux_b1), g_with_b1 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p, cfg, rl_b1, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(0.0), **batch
        ),
        has_aux=True,
    )(params)
    (_, _), g_pg_only = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p, cfg, rl_pg, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(0.0), **batch
        ),
        has_aux=True,
    )(params)
    bb_keys = [k for k in params if k.startswith("layers.")]
    v_pg = np.concatenate([np.asarray(g_pg_only[k]).reshape(-1) for k in bb_keys])
    v_tot = np.concatenate([np.asarray(g_with_b1[k]).reshape(-1) for k in bb_keys])
    cos_align = float(np.dot(v_pg, v_tot) / (np.linalg.norm(v_pg) * np.linalg.norm(v_tot) + 1e-12))
    loss_b1 = float(aux_b1["loss_b1"])
    assert loss_b1 < 2.5, f"actor/loss_b1 still unnormalized: {loss_b1}"
    assert cos_align > 0.85, f"PG-vs-(PG+B1) backbone cosine too low: {cos_align}"
    print(
        f"[PASS] 1. B1 / max(N_unseen,1): loss_b1={loss_b1:.3f}, VJP_rel={rel:.2e}, cos(G_RL,G_PG)={cos_align:.4f} [{time.perf_counter() - t0:.2f}s]"
    )


def test_2_event_gru_chi_init_qboost_graph_bias() -> None:
    t0 = time.perf_counter()
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=21)

    # 2a. Event-GRU Causal-Dirac scratch init (N(0,0.08) + sqrt(2) on newest tap k=4) & scorer.w_out parity
    for dw_k in ("event_gru.dw1_w", "event_gru.dw2_w"):
        dw_arr = np.asarray(params[dw_k], dtype=np.float32)
        assert bool(np.all(np.isfinite(dw_arr))), f"{dw_k} has non-finite init!"
        assert dw_arr.shape == (5, 128)
        early_mean = float(np.mean(dw_arr[:4]))
        early_std = float(np.std(dw_arr[:4]))
        tap4_mean = float(np.mean(dw_arr[4]))
        tap4_std = float(np.std(dw_arr[4]))
        assert abs(early_mean) < 0.04 and abs(early_std - 0.08) < 0.03, (
            f"{dw_k}[:4] Causal-Dirac stats wrong: mean={early_mean}, std={early_std}"
        )
        assert abs(tap4_mean - math.sqrt(2.0)) < 0.04 and abs(tap4_std - 0.08) < 0.03, (
            f"{dw_k}[4] Causal-Dirac stats wrong: mean={tap4_mean}, std={tap4_std}"
        )
    std_wx = float(jnp.std(params["event_gru.gru_wx"]))
    std_wout = float(jnp.std(params["scorer.w_out"]))
    assert abs(std_wx - 1.0 / np.sqrt(128.0)) < 0.015, f"gru_wx std wrong: {std_wx}"
    assert abs(std_wout - 0.02) < 0.008, f"scorer.w_out std wrong: {std_wout}"

    # 2b. Event-GRU Pon-vs-Chi (kind == 3 is kPubEvChi -> emb_table[62 + chi_geom]!)
    # PublicEventV72 bit layout: bits 0..1=rel_seat, 2..5=kind, 6..11=tile37, 16..21=meld_lo
    # face=5, meld_lo=3 => diff=2 => chi_geom=3 => emb_table[62 + 3 = 65]
    ev_chi = np.zeros((2, 72), dtype=np.uint32)
    ev_chi[:, 0] = np.uint32(1 | (3 << 2) | (5 << 6) | (3 << 16))  # kPubEvChi=3 => idx 65
    ev_pon = np.zeros((2, 72), dtype=np.uint32)
    ev_pon[:, 0] = np.uint32(1 | (4 << 2) | (5 << 6) | (3 << 16))  # kPubEvPon=4 => NOT idx 65!
    tok = jnp.zeros((2, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16)
    el = jnp.ones((2,), dtype=jnp.int32)

    for tm in (False, True):

        def _loss_ev(emb_tab, ev_arr, _tm: bool = tm):
            p2 = {**params, "event_gru.emb_table": emb_tab}
            o = forward_model(
                p2,
                cfg,
                tok,
                events_u32=jnp.asarray(ev_arr),
                event_lens=el,
                skip_belief_heads=True,
                kernel_ops={"use_event_gru_time_major": _tm},
            )
            assert o.rank4_logits is not None
            return jnp.sum(o.rank4_logits)

        g_chi = np.asarray(jax.grad(_loss_ev)(params["event_gru.emb_table"], ev_chi))
        g_pon = np.asarray(jax.grad(_loss_ev)(params["event_gru.emb_table"], ev_pon))
        n_chi_65 = float(np.linalg.norm(g_chi[65]))
        n_pon_65 = float(np.linalg.norm(g_pon[65]))
        assert n_chi_65 > 1e-6, (
            f"kPubEvChi=3 failed to route grad to emb_table[65] (tm={tm}): {n_chi_65}"
        )
        assert n_pon_65 == 0.0, (
            f"kPubEvPon=4 leaked grad into chi slot emb_table[65] (tm={tm}): {n_pon_65}"
        )

    # Verify event_gru_vmem.py kernel also fixed kind == 3 (not kind == 4)
    vmem_src = (
        _REPO_ROOT / "hydra3_tpu" / "hydra3_tpu" / "kernels" / "event_gru_vmem.py"
    ).read_text()
    assert "kind == 3" in vmem_src and "kind == 4" not in vmem_src

    # 2c. --qboost-4seat init/save/load compatibility
    q4_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True, enable_qboost_4seat=True)
    q1_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True, enable_qboost_4seat=False)
    q4_p = init_model_params(q4_cfg, seed=23)
    assert (
        "scorer.w_q_rank4_opp" in q4_p
        and float(jnp.max(jnp.abs(q4_p["scorer.w_q_rank4_opp"]))) == 0.0
    )
    with tempfile.TemporaryDirectory() as td:
        p_q4 = Path(td) / "q4.safetensors"
        save_safetensors_params(p_q4, q4_p)
        q4_rt = load_safetensors_params(p_q4, q4_cfg, strict=True)
        q1_rt = load_safetensors_params(p_q4, q1_cfg, strict=True)
        assert "scorer.w_q_rank4_opp" in q4_rt and "scorer.w_q_rank4_opp" not in q1_rt

    # 2d. [TPU-P0-04] enable_graph_bias=False guard
    ng_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False, enable_graph_bias=False)
    ng_p = init_model_params(ng_cfg, seed=25)
    out_ng = forward_model(
        ng_p, ng_cfg, tok, events_u32=jnp.asarray(ev_chi), event_lens=el, skip_belief_heads=True
    )
    assert out_ng.rank4_logits is not None and bool(jnp.all(jnp.isfinite(out_ng.rank4_logits)))
    print(
        f"[PASS] 2. Event-GRU Chi=3 + init parity + qboost-4seat + enable_graph_bias=False [{time.perf_counter() - t0:.2f}s]"
    )


def test_3_safe_clamped_st_2c() -> None:
    t0 = time.perf_counter()
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)  # [1.0, 0.6, 0.0, -1.2]
    # Saturated at 1st place (p ~ [1,0,0,0], q ~ +1.0)
    z_sat_hi = jnp.array([[20.0, -20.0, -20.0, -20.0]], dtype=jnp.float32)
    # Pushing ABOVE u_max (+1.30): loss = 0.5*(q - 1.30)^2 => dq = q - 1.30 < 0 => pushing UP past u_max!
    g_outward = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 1.30) ** 2))(z_sat_hi)
    # Pulling INWARD toward 0.0: loss = 0.5*(q - 0.0)^2 => dq = +1.0 > 0 => pulling DOWN from u_max!
    g_inward = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 0.0) ** 2))(z_sat_hi)
    assert float(jnp.max(jnp.abs(g_outward))) < 1e-6, (
        f"Outward saturated grad did not gate to 0: {g_outward}"
    )
    assert float(jnp.linalg.norm(g_inward)) > 0.05, (
        f"Inward saddle escape grad vanished: {g_inward}"
    )

    # Saturated at 4th place (p ~ [0,0,0,1], q ~ -1.2)
    z_sat_lo = jnp.array([[-20.0, -20.0, -20.0, 20.0]], dtype=jnp.float32)
    g_lo_out = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - (-1.50)) ** 2))(
        z_sat_lo
    )
    g_lo_in = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 0.0) ** 2))(z_sat_lo)
    assert float(jnp.max(jnp.abs(g_lo_out))) < 1e-6, (
        f"Lower outward saturated grad did not gate to 0: {g_lo_out}"
    )
    assert float(jnp.linalg.norm(g_lo_in)) > 0.05, (
        f"Lower inward saddle escape grad vanished: {g_lo_in}"
    )
    print(
        f"[PASS] 3. 2C safe_clamped_st: outward=0.0, inward escape={float(jnp.linalg.norm(g_inward)):.3f} [{time.perf_counter() - t0:.2f}s]"
    )


def test_4_optimizer_adamw_pion_hyperball_nan_guard_wd() -> None:
    t0 = time.perf_counter()
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=31)
    rng = np.random.default_rng(32)
    grads = {
        k: jnp.asarray(rng.normal(0, 0.05, v.shape).astype(np.float32)) for k, v in params.items()
    }

    # 4a. True full-network Cautious-AdamW (use_muon=False) bit-exact to per-tensor reference + SimBaV2 L2
    rl_adamw = V72RlConfig(use_muon=False, opt_mode="adamw", region_b_wd=0.04)
    opt_aw = init_opt_state(params, cfg, use_muon=False)
    assert not opt_aw.muon_m and len(opt_aw.adam_m) == len(params)
    p_aw, opt_aw2, om_aw = optimizer_step(
        params, grads, opt_aw, cfg, lr=jnp.float32(1e-3), region_b_wd=0.04, rl_cfg=rl_adamw
    )
    assert not bool(om_aw.nonfinite) and int(opt_aw2.step) == 1
    clip_s = jnp.minimum(
        jnp.float32(1.0),
        jnp.float32(rl_adamw.max_grad_norm)
        / jnp.maximum(om_aw.grad_norm_total, jnp.float32(1e-12)),
    )
    bc1_inv = jnp.float32(1.0) / (jnp.float32(1.0) - jnp.float32(rl_adamw.adam_beta1))
    bc2_inv = jnp.float32(1.0) / (jnp.float32(1.0) - jnp.float32(rl_adamw.adam_beta2))
    max_aw_diff = 0.0
    for k, w in params.items():
        if k in ("critic.w_sb1", "critic.w_sb2"):
            rn = np.asarray(jnp.linalg.norm(p_aw[k], axis=-1))
            assert np.max(np.abs(rn - 1.0)) < 1e-4
            continue
        lr_k = (
            jnp.float32(1e-3 * rl_adamw.event_gru_dw_lr_mult)
            if k in ("event_gru.dw1_w", "event_gru.dw2_w")
            else jnp.float32(1e-3)
        )
        w_ref, m_ref, v_ref = _cautious_adamw_tensor(
            w,
            grads[k] * clip_s,
            opt_aw.adam_m[k],
            opt_aw.adam_v[k],
            lr=lr_k,
            wd=0.04 if param_allows_wd(k) else 0.0,
            beta1=rl_adamw.adam_beta1,
            beta2=rl_adamw.adam_beta2,
            eps=rl_adamw.adam_eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
        )
        max_aw_diff = max(
            max_aw_diff,
            float(jnp.max(jnp.abs(p_aw[k] - w_ref))),
            float(jnp.max(jnp.abs(opt_aw2.adam_m[k] - m_ref))),
            float(jnp.max(jnp.abs(opt_aw2.adam_v[k] - v_ref))),
        )
    assert max_aw_diff < 1e-6, f"Full-network Cautious-AdamW mismatch: {max_aw_diff}"

    # Verify zero WD on gammas/biases/attnres.q.* even with huge region_b_wd=0.5!
    assert not param_allows_wd("layers.0.gamma_pre_attn")
    assert not param_allows_wd("final_norm.gamma")
    assert not param_allows_wd("attnres.q.0")
    assert not param_allows_wd("scorer.b_out")
    assert not param_allows_wd("critic.alpha_sb1")
    assert param_allows_wd("stem.w") and param_allows_wd("scorer.w_out")

    # 4b. Per-Head Pion(2,3) (w_qgkv row-sliced + w_o COLUMN-sliced) + Whole-Matrix Pion(3,2)
    # Add realistic rank-2 per-head spike on w_o columns so Pion(2,3) passes top modes cleanly!
    W = cfg.width
    H = cfg.heads
    spiked_grads = dict(grads)
    u_sp = jnp.asarray(rng.normal(0, 1.0, (W, H, 1)).astype(np.float32))
    v_sp = jnp.asarray(rng.normal(0, 1.0, (1, H, 64)).astype(np.float32))
    spiked_grads["layers.0.w_o"] = grads["layers.0.w_o"] + (u_sp * v_sp).reshape(W, W) * 0.5
    rl_pion = V72RlConfig(use_muon=True, opt_mode="pion", muon_bf16_ns=False)
    opt_pi = init_opt_state(params, cfg, use_muon=True)
    p_pi, _opt_pi2, om_pi = optimizer_step(
        params, spiked_grads, opt_pi, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_pion
    )
    assert not bool(om_pi.nonfinite) and all(bool(jnp.all(jnp.isfinite(v))) for v in p_pi.values())
    # Explicitly prove optim.py column-slices w_o (not row-slices)!
    wo_g = spiked_grads["layers.0.w_o"]
    wo_col_heads = jnp.transpose(wo_g.reshape(W, H, 64), (1, 0, 2))
    wo_col = jnp.transpose(
        jax.vmap(
            lambda x: _ns_wide(
                x / (jnp.linalg.norm(x) * 1.01 + 1e-7), ns_mode="pion", pion_kp=2, pion_ks=3
            )
        )(jnp.swapaxes(wo_col_heads, -1, -2)),
        (2, 0, 1),
    ).reshape(W, W)
    wo_row = jax.vmap(
        lambda x: _ns_wide(
            x / (jnp.linalg.norm(x) * 1.01 + 1e-7), ns_mode="pion", pion_kp=2, pion_ks=3
        )
    )(wo_g.reshape(H, 64, W)).reshape(W, W)
    rel_col_vs_row = float(
        jnp.linalg.norm(wo_col - wo_row) / jnp.maximum(jnp.linalg.norm(wo_col), 1e-8)
    )
    assert rel_col_vs_row > 0.5, f"w_o column vs row Pion rel diff too small: {rel_col_vs_row}"
    # Verify actual optimizer_step update on layers.0.w_o aligns > 0.99 with column-sliced Pion(2,3)!
    dw_wo = (params["layers.0.w_o"] - p_pi["layers.0.w_o"]).reshape(-1)
    cos_col = float(
        jnp.dot(dw_wo, wo_col.reshape(-1))
        / (jnp.linalg.norm(dw_wo) * jnp.linalg.norm(wo_col) + 1e-12)
    )
    cos_row = float(
        jnp.dot(dw_wo, wo_row.reshape(-1))
        / (jnp.linalg.norm(dw_wo) * jnp.linalg.norm(wo_row) + 1e-12)
    )
    assert cos_col > 0.9999 and (1.0 - cos_row) > 100.0 * (1.0 - cos_col), (
        f"w_o did not use column-sliced Pion: cos_col={cos_col}, cos_row={cos_row}"
    )
    # Check no Pion vanishing cliff on FFN whole-matrix Pion(3,2)
    dw_ffn = float(jnp.linalg.norm(p_pi["layers.0.w_down"] - params["layers.0.w_down"]))
    assert dw_ffn > 1e-4, f"Pion(3,2) collapsed on FFN: {dw_ffn}"

    # 4c. Hyperball radius conservation on 2D matrices
    rl_hb = V72RlConfig(use_muon=True, opt_mode="pion", muon_bf16_ns=False, enable_hyperball=True)
    p_hb, _, om_hb = optimizer_step(
        params, grads, opt_pi, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_hb
    )
    assert not bool(om_hb.nonfinite)
    for k_hb in ("layers.0.w_qgkv", "layers.0.w_o", "layers.0.w_down"):
        r_old = float(jnp.linalg.norm(params[k_hb]))
        r_new = float(jnp.linalg.norm(p_hb[k_hb]))
        assert abs(r_new - r_old) / max(r_old, 1e-8) < 1e-5, (
            f"Hyperball radius drift on {k_hb}: {r_old} -> {r_new}"
        )

    # 4d. Region-B Permanent NaN Poisoning Guard (BOTH pion AND adamw modes!)
    for mode_name, rl_m, opt_m in (("pion", rl_pion, opt_pi), ("adamw", rl_adamw, opt_aw)):
        bad_grads = dict(grads)
        bad_grads["layers.0.gamma_pre_attn"] = jnp.full_like(
            params["layers.0.gamma_pre_attn"], jnp.nan
        )
        p_bad, opt_bad, om_bad = optimizer_step(
            params, bad_grads, opt_m, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_m
        )
        assert bool(om_bad.nonfinite), f"NaN not detected in {mode_name}"
        assert int(opt_bad.step) == int(opt_m.step), f"step incremented on NaN in {mode_name}"
        for k in params:
            assert float(jnp.max(jnp.abs(p_bad[k] - params[k]))) == 0.0, (
                f"Param {k} poisoned in {mode_name}"
            )
        for k in opt_m.adam_m:
            assert float(jnp.max(jnp.abs(opt_bad.adam_m[k] - opt_m.adam_m[k]))) == 0.0, (
                f"adam_m[{k}] poisoned in {mode_name}"
            )
            assert float(jnp.max(jnp.abs(opt_bad.adam_v[k] - opt_m.adam_v[k]))) == 0.0, (
                f"adam_v[{k}] poisoned in {mode_name}"
            )
        for k in opt_m.muon_m:
            assert float(jnp.max(jnp.abs(opt_bad.muon_m[k] - opt_m.muon_m[k]))) == 0.0, (
                f"muon_m[{k}] poisoned in {mode_name}"
            )

    print(
        f"[PASS] 4. Optimizer (AdamW diff={max_aw_diff:.1e}, Pion w_o-col, Hyperball, NaN guard=0.0) [{time.perf_counter() - t0:.2f}s]"
    )


def test_5_rl_math_fwd_kl_dual_clip_dr_kuba_crn_vgrp() -> None:
    t0 = time.perf_counter()
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=41)
    batch = _make_dummy_actor_batch(B=8, seed=42)

    # 5a. Forward-KL EMAgnet exact (pi - p_ema) gradient check
    rng = np.random.default_rng(43)
    z = jnp.asarray(rng.normal(0, 0.8, (6,)).astype(np.float32))
    ema_lp = jax.nn.log_softmax(jnp.asarray(rng.normal(0, 0.8, (6,)).astype(np.float32)))
    p_ema = jnp.exp(ema_lp)
    g_fwd = np.asarray(jax.grad(lambda zz: jnp.sum(p_ema * (ema_lp - jax.nn.log_softmax(zz))))(z))
    pi = np.asarray(jax.nn.softmax(z))
    assert float(np.max(np.abs(g_fwd - (pi - np.asarray(p_ema))))) < 1e-6

    # 5b. dual_clip-matched DR exact 0.0 CV bias even under heavy negative adv & clipping!
    B, L = 4, 5
    z_bk = jnp.asarray(rng.normal(0, 1.3, (B, L)).astype(np.float32))
    old_bk = jax.nn.log_softmax(jnp.asarray(rng.normal(0, 1.3, (B, L)).astype(np.float32)), axis=-1)
    p_old_bk = jnp.exp(old_bk)
    q_bk = jnp.asarray(rng.normal(0, 1.5, (B, L)).astype(np.float32))
    from hydra3_tpu.rl_loss import _eval_ppo_surr

    def _cv_loss_for_k(zz, k_idx):
        lp = jax.nn.log_softmax(zz, axis=-1)
        v_exp = jnp.sum(p_old_bk * q_bk, axis=-1, keepdims=True)
        a_q = jnp.clip(q_bk - v_exp, -5.0, 5.0)
        ratio = jnp.exp(jnp.clip(lp - old_bk, -20.0, 20.0))
        ratio_c = jnp.clip(ratio, 0.96, 1.06)
        h_q, _ = _eval_ppo_surr(ratio, ratio_c, a_q, dual_clip=2.0)
        ch_hq = h_q[:, k_idx]
        sum_hq = jnp.sum(p_old_bk * h_q, axis=-1)
        return jnp.mean(ch_hq - sum_hq)

    exp_g = np.zeros((B, L), dtype=np.float64)
    for k_i in range(L):
        gk = np.asarray(jax.grad(lambda zz, _k=k_i: _cv_loss_for_k(zz, _k))(z_bk))
        exp_g += np.asarray(p_old_bk[:, k_i : k_i + 1]) * gk
    cv_bias = float(np.max(np.abs(exp_g)))
    assert cv_bias < 1e-5, f"dual_clip-matched DR CV bias non-zero: {cv_bias}"

    # 5c. kuba_baseline auto-disabled unconditionally under DR=True
    rl_dr_nokuba = V72RlConfig(dr_control_variate=True, kuba_baseline=False, kl_ema_forward=True)
    rl_dr_kuba = V72RlConfig(dr_control_variate=True, kuba_baseline=True, kl_ema_forward=True)
    l0, aux0 = actor_minibatch_loss(
        params, cfg, rl_dr_nokuba, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(1.0), **batch
    )
    l1, _aux1 = actor_minibatch_loss(
        params, cfg, rl_dr_kuba, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(1.0), **batch
    )
    assert abs(float(l0) - float(l1)) == 0.0, (
        f"kuba_baseline leaked under DR=True: {float(l0)} vs {float(l1)}"
    )
    assert (
        "ent_disc" in aux0 and "ent_riichi" in aux0 and "ent_meld" in aux0 and "ent_other" in aux0
    )

    # 5d. Hidden-world adv_spread_filter_q > 0 must fail fast (Strategy Fusion Theorem G6/CF1).
    rl_sf = V72RlConfig(
        adv_spread_filter_q=0.8,
        adv_spread_filter_floor=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        rank4_weight=0.0,
        hlgauss_weight=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        ent_scale_start=0.0,
        ent_scale_end=0.0,
    )
    sf_rejected = False
    try:
        actor_minibatch_loss(
            params,
            cfg,
            rl_sf,
            alpha_q=jnp.float32(1.0),
            ent_scale=jnp.float32(0.0),
            adv_spread_thr=jnp.float32(0.45),
            **batch,
        )
    except ValueError:
        sf_rejected = True
    assert sf_rejected, "adv_spread_filter_q > 0 must raise ValueError (Strategy Fusion guard)"

    # 5e. crn_group=4 exact wall-luck LOO variance reduction + zero bias
    # 4 rounds x 4 ticks/round: wall_luck is shared within each (round, quad), matching real Mahjong!
    n_rounds, ticks_per_r, n_quads = 4, 4, 64
    T_s = n_rounds * ticks_per_r
    B_crn = n_quads * 4
    wall_luck_r = rng.normal(0.0, 2.0, (n_rounds, 1, n_quads, 1)).astype(np.float32)
    wall_luck = np.broadcast_to(wall_luck_r, (n_rounds, ticks_per_r, n_quads, 1)).reshape(
        T_s, n_quads, 1
    )
    skill = rng.normal(0.15, 0.4, (T_s, n_quads, 4)).astype(np.float32)
    adv_raw = jnp.asarray((wall_luck + skill).reshape(T_s, B_crn))
    ckey = jnp.broadcast_to(
        (jnp.arange(T_s, dtype=jnp.int32) // ticks_per_r)[:, None] + 1,
        (T_s, B_crn),
    )
    valid_m = jnp.ones((T_s, B_crn), dtype=jnp.bool_)
    adv_loo, beta_d, match_d = apply_crn_group_loo(adv_raw, ckey, valid_m, crn_group=4, shrink=True)
    var_before = float(jnp.var(adv_raw))
    var_after = float(jnp.var(adv_loo))
    assert float(match_d) == 1.0 and float(beta_d) > 0.8
    assert var_after < var_before / 5.0, (
        f"CRN LOO variance reduction too weak: {var_before:.3f} -> {var_after:.3f}"
    )

    # 5f. H3GrpOracle loading real v7/v7.1/assets/grp_v71.bin
    grp_bin = _REPO_ROOT / "v7" / "v7.1" / "assets" / "grp_v71.bin"
    oracle = H3GrpOracle(grp_bin if grp_bin.exists() else None)
    scores = np.array(
        [[40000, 25000, 20000, 15000], [10000, 20000, 30000, 40000]], dtype=np.float32
    )
    rp = oracle.predict_marginals_batch(
        scores,
        round_ids=np.array([4, 7], dtype=np.int32),
        honbas=np.array([0, 1], dtype=np.int32),
        kyotakus=np.array([0, 1], dtype=np.int32),
        init_dealers=np.array([0, 0], dtype=np.int32),
    )
    assert rp.shape == (2, 4, 4) and np.all(np.isfinite(rp))
    assert float(np.max(np.abs(np.sum(rp, axis=-1) - 1.0))) < 1e-5
    assert rp[0, 0, 0] > rp[0, 3, 0] and rp[1, 3, 0] > rp[1, 0, 0]
    print(
        f"[PASS] 5. RL Math (Fwd-KL, dual_clip-DR bias={cv_bias:.2e}, Kuba off, CRN VR={var_before / var_after:.1f}x, V_GRP={oracle.has_neural_model}) [{time.perf_counter() - t0:.2f}s]"
    )


class _MockZeroRlPool:
    """Deterministic mock supporting selective termination, fork capture audit, timeout eval, & indep seeds."""

    def __init__(
        self,
        batch: int = 16,
        num_cohorts: int = 3,
        *,
        term_lanes: np.ndarray | None = None,
        timeout_lane0: bool = False,
    ) -> None:
        self.batch_per_cohort = batch
        self.num_cohorts = num_cohorts
        self.M = batch * 16
        self._step = [0] * num_cohorts
        self._term_lanes = (
            term_lanes if term_lanes is not None else np.ones((batch,), dtype=np.bool_)
        )
        self._timeout_lane0 = timeout_lane0
        self.saved_fork_snaps: list[tuple[int, np.ndarray]] = []
        self.eval_seed_calls: list[tuple[int, int, bool, bool]] = []
        self._views = [self._make_view(c) for c in range(num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B, M = self.batch_per_cohort, self.M
        rng = np.random.default_rng(500 + c * 31 + self._step[c])
        lcs = np.full((B,), 4, dtype=np.int32)
        offs = np.arange(B, dtype=np.int32) * 4
        gid = np.full((M,), B, dtype=np.int32)
        desc = np.full((M, 16), -1, dtype=np.int8)
        desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
        aids = np.zeros((M,), dtype=np.uint8)
        aids_bk = np.full((B, 32), -1, dtype=np.int32)
        for b in range(B):
            for k in range(4):
                idx = b * 4 + k
                gid[idx] = b
                desc[idx, 1] = 1
                desc[idx, 3] = k
                desc_bk[b, k, 1] = 1
                desc_bk[b, k, 3] = k
                aids[idx] = k
                aids_bk[b, k] = k
        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0:8] = 1
        term = np.zeros((B,), dtype=np.uint8)
        if self._step[c] > 0 and (self._step[c] % 2 == 0):
            term[self._term_lanes] = 1
        if self._timeout_lane0:
            term[:4] = 0
        rk4 = np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1))
        if self._timeout_lane0:
            rk4[:4, :] = -1
        tok_pub = rng.integers(0x3C00, 0x3E00, size=(B, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        return {
            "tok_pub_u16": tok_pub,
            "tok_pub_pad128_u16": tok_pub.copy(),
            "priv_extra_u16": rng.integers(0x3C00, 0x3E00, size=(B, 39, 16), dtype=np.uint16),
            "events_u32": np.zeros((B, 72), dtype=np.uint32),
            "event_lens": np.ones((B,), dtype=np.int32),
            "desc_compact": desc,
            "desc_bk": desc_bk,
            "cand_action_id_bk": aids_bk,
            "cand_game_id": gid,
            "cand_action_id": aids,
            "cand_offsets": offs,
            "legal_counts": lcs,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": (np.arange(B, dtype=np.int32) + self._step[c]) & 3,
            "prev_actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": term,
            "kyoku_done": term,
            "term_rank4": rk4,
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250, dtype=np.int32),
            "quad_gen": np.ones((B,), dtype=np.int32),
            "round_key": np.zeros((B,), dtype=np.int32),
            "init_dealer": np.zeros((B,), dtype=np.int32),
            "kyotaku": np.zeros((B,), dtype=np.int32),
            "step_call_opp": np.ones((B,), dtype=np.uint8),
            "step_call_chosen": np.zeros((B,), dtype=np.uint8),
            "step_riichi_opp": np.ones((B,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((B,), dtype=np.uint8),
            "step_win_legal": np.zeros((B,), dtype=np.uint8),
            "step_win_chosen": np.zeros((B,), dtype=np.uint8),
            "step_ron": np.zeros((B,), dtype=np.uint8),
            "step_tsumo": np.zeros((B,), dtype=np.uint8),
            "is_terminated": np.zeros((B,), dtype=np.uint8),
        }

    def reset_cohort(self, c: int, encode_priv: bool = True) -> None:
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def reset_eval_quads(
        self,
        c: int,
        seed: int,
        qoff: int,
        encode_priv: bool = False,
        skip_compact: bool = False,
        swap_seats: bool = False,
        indep_dir_seeds: bool = True,
    ) -> None:
        self.eval_seed_calls.append((seed, qoff, swap_seats, indep_dir_seeds))
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def step_and_encode(
        self,
        c: int,
        acts: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        skip_compact: bool = False,
    ) -> int:
        self._step[c] += 1
        self._views[c] = self._make_view(c)
        return self.batch_per_cohort * 4

    def encode_priv_only(self, c: int) -> None:
        pass

    def save_fork_snaps(self, src_c: int, src_idx: np.ndarray, dst_off: int) -> None:
        self.saved_fork_snaps.append((src_c, np.asarray(src_idx, dtype=np.int32).copy()))

    def materialize_crn_forks(
        self, dst_c: int, num_pairs: int, pair_seed: int, encode_priv: bool = True
    ) -> None:
        self._step[dst_c] = 0
        self._views[dst_c] = self._make_view(dst_c)

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]


def test_6_tv_leak_bernoulli_league_forks_accum_vrpo() -> None:
    t0 = time.perf_counter()
    # 6a. 1/8 held-out TV leak zeroed in privq_minibatch_loss (exact 0.0 grad diff!)
    q_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True)
    rl_q = V72RlConfig(tv_critic_slots=4)
    qp = init_model_params(q_cfg, seed=51)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    rng = np.random.default_rng(52)
    B = 8
    tok_p = jnp.asarray(
        rng.normal(0, 0.2, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    priv_e = jnp.asarray(rng.normal(0, 0.2, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    ch_d = jnp.zeros((B, 16), dtype=jnp.int8).at[:, 1].set(1)
    ret_a = jnp.asarray(rng.normal(0, 0.5, (B,)).astype(np.float32))
    rk4_a = (
        jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)).at[0].set(0.0)
    )  # lane 0 held out!
    hlg_a = jnp.asarray(rng.normal(0, 3000.0, (B,)).astype(np.float32))
    hlgm_a = jnp.ones((B,), dtype=jnp.float32).at[0].set(0.0)
    # Perturb held-out lane 0 return & hlg wildly -> must have EXACT 0.0 effect on loss & grad!
    ret_b = ret_a.at[0].set(999.0)
    hlg_b = hlg_a.at[0].set(-99999.0)
    (la, aux_a), ga = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_q,
            tokens_priv_bf16=tok_p,
            tokens_priv_extra_bf16=priv_e,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_d,
            returns=ret_a,
            rank4_soft_tgt=rk4_a,
            hlgauss_tgt=hlg_a,
            hlgauss_mask=hlgm_a,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    (lb, _), gb = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_q,
            tokens_priv_bf16=tok_p,
            tokens_priv_extra_bf16=priv_e,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_d,
            returns=ret_b,
            rank4_soft_tgt=rk4_a,
            hlgauss_tgt=hlg_b,
            hlgauss_mask=hlgm_a,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    g_diff = max(float(jnp.max(jnp.abs(ga[k] - gb[k]))) for k in qp)
    assert abs(float(la) - float(lb)) == 0.0 and g_diff == 0.0, (
        f"Held-out lane leaked into critic grad: {g_diff}"
    )
    assert "critic_ev" in aux_a and "critic_bias" in aux_a

    # 6b. Flat-Pool Horizon-Independent Stratified Bernoulli G1-TV: 0% leakage & linear length scaling!
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    ring = TerminalVerifiedRing(
        1, 16, u4_np, capacity=4096, unif_eval_cap=4096, seed=61, p_calib=0.10, c_tv=0.05
    )
    z_tok = np.zeros((16, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
    z_pe = np.zeros((16, 39, 16), dtype=np.uint16)
    z_ev = np.zeros((16, 72), dtype=np.uint32)
    z_el = np.ones((16,), dtype=np.int32)
    z_cd = np.zeros((16, 16), dtype=np.int8)
    z_st = np.zeros((16,), dtype=np.int32)
    z_lc = np.full((16,), 4, dtype=np.int32)
    z_co = np.zeros((16,), dtype=np.uint8)
    z_ro = np.zeros((16,), dtype=np.uint8)
    td_short = np.zeros((16,), dtype=np.bool_)
    td_short[[0, 1, 2, 3]] = True  # lane 0 heldout, lanes 1..3 train (short 40-tick hanchans)
    td_long = np.zeros((16,), dtype=np.bool_)
    td_long[[8, 9, 10, 11]] = True  # lane 8 heldout, lanes 9..11 train (long 160-tick hanchans)
    rk4_id = np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (16, 1))
    short_u = short_v = long_u = long_v = 0
    n_short_ep = n_long_ep = 0
    for _ in range(4):
        for tk in range(160):
            ring.capture_step(0, z_tok, z_pe, z_ev, z_el, z_cd, z_st, z_lc, z_co, z_ro)
            if (tk % 40) == 39:
                u0, v0 = ring.u_committed_total, ring.v_committed_total
                ring.commit_terminals(0, td_short, rk4_id)
                short_u += ring.u_committed_total - u0
                short_v += ring.v_committed_total - v0
                n_short_ep += 1
        u0, v0 = ring.u_committed_total, ring.v_committed_total
        ring.commit_terminals(0, td_long, rk4_id)
        long_u += ring.u_committed_total - u0
        long_v += ring.v_committed_total - v0
        n_long_ep += 1
    # Per-hanchan mean committed samples: 160-tick hanchan commits ~4x as many as 40-tick hanchan!
    mean_short_v = short_v / float(n_short_ep)
    mean_long_v = long_v / float(n_long_ep)
    mean_short_u = short_u / float(n_short_ep)
    mean_long_u = long_u / float(n_long_ep)
    ratio_v = mean_long_v / max(mean_short_v, 1e-6)
    assert 2.5 < ratio_v < 6.0, (
        f"Bernoulli TV failed linear length scaling: short/ep={mean_short_v:.2f}, long/ep={mean_long_v:.2f}"
    )
    assert mean_long_u > 2.0 * mean_short_u, (
        f"Held-out Bernoulli TV failed length scaling: short_u/ep={mean_short_u:.2f}, long_u/ep={mean_long_u:.2f}"
    )

    # 6c. Persistent hanchan-scoped league + fork hero_mask/held-out exclusion + actor_accum_gens=2 + eval_ema
    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    rl_acc = V72RlConfig(
        gens=100,
        batch_per_cohort=16,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        actor_accum_gens=2,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.375,
        league_table_mix=(0.25, 0.25, 0.25, 0.25),
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=16,
        tv_min_fill=16,
        tv_p_calib=1.0,
        tv_c_train=1.0,
        eval_ema_beta=0.996,
        ema_beta=0.9606,
        adaptive_dr_cstar=True,
        crn_group=4,
        use_vgrp=True,
        critic_lr_exp=0.5,
        decay_clip=True,
    )
    ap = init_model_params(a_cfg, seed=71)
    qp2 = init_model_params(q_cfg, seed=72)
    opp_a = init_model_params(a_cfg, seed=73)
    opp_b = init_model_params(a_cfg, seed=74)
    # Lanes 0..7 NEVER terminate; lanes 8..15 terminate -> lanes 0..7 must keep EXACT seat_hero_mask!
    term_mask = np.array([False] * 8 + [True] * 8, dtype=np.bool_)
    pool = _MockZeroRlPool(batch=16, num_cohorts=3, term_lanes=term_mask)
    st = make_initial_train_state(ap, qp2, a_cfg, q_cfg, seed=75)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_acc, pack_steps=2, seed=76)

    st, m1 = tr.run_generation(
        st, pool, gen=1, league_pool=[opp_a, opp_b], league_opp_weights=np.array([0.4, 0.6])
    )
    assert tr._seat_hero_mask is not None
    hm_g1_ongoing = [hm[:8].copy() for hm in tr._seat_hero_mask]
    assert m1["actor_stepped"] == 0.0 and m1["actor_opt_steps"] == 0.0, (
        "actor_accum_gens=2 stepped early on gen 1!"
    )

    st, m2 = tr.run_generation(
        st, pool, gen=2, league_pool=[opp_a, opp_b], league_opp_weights=np.array([0.4, 0.6])
    )
    assert m2["actor_stepped"] == 1.0 and m2["actor_opt_steps"] == 1.0, (
        "actor_accum_gens=2 failed to step on gen 2!"
    )
    assert m2["league_mid_hanchan_scrambles"] == 0.0
    for c_i in range(2):
        assert np.array_equal(tr._seat_hero_mask[c_i][:8], hm_g1_ongoing[c_i]), (
            "Mid-hanchan seat mask scrambled!"
        )
    # Verify NO held-out quad (((c*16 + lane) >> 2) & 7 == 0 under crn_group=4) was ever snapshotted for forks!
    for sc, sidx in pool.saved_fork_snaps:
        for lane in sidx.tolist():
            assert (((sc * 16 + lane) >> 2) & 7) != 0, (
                f"Held-out TV quad lane {lane} leaked into fork snap!"
            )
    # Verify decoupled eval_ema != actor_ema after actor step
    ev_p = tr.get_eval_actor(st)
    ema_diff = max(float(jnp.max(jnp.abs(ev_p[k] - st.actor_ema[k]))) for k in ev_p)
    assert ema_diff > 0.0, "Decoupled eval_ema did not diverge from faster actor_ema!"
    # Verify rich telemetry keys
    for tk in (
        "critic_ev",
        "critic_bias",
        "actor_ema_rel_diff",
        "event_gru_norm",
        "ent_disc",
        "cstar_cat_0",
        "cstar_cat_3",
        "crn_loo_beta",
        "league_1v3_frac",
    ):
        assert tk in m2 and np.isfinite(m2[tk]), f"Missing telemetry {tk}"
    # Verify VRPO v2 two-timescale LR + decay_clip
    s_early = generation_schedule(50, rl_acc)
    s_late = generation_schedule(100, rl_acc)
    assert s_late["critic_lr"] / rl_acc.critic_lr > s_late["actor_lr"] / rl_acc.actor_lr
    assert s_late["clip_lo"] < s_early["clip_lo"]
    print(
        f"[PASS] 6. 1/8 TV leak=0, Bernoulli ratio={ratio_v:.2f}x, 0 mid-hanchan scrambles, accum=2, eval_ema, VRPO [{time.perf_counter() - t0:.2f}s]"
    )


def test_7_eval_tpu_timeout_rank_rates_indep_seeds() -> None:
    t0 = time.perf_counter()
    import train_tpu_v72  # type: ignore[import-not-found]

    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    ap = init_model_params(a_cfg, seed=81)
    opp = init_model_params(a_cfg, seed=82)
    # 16 lanes = 4 quads; lane 0..3 time out (rank == -1), quads 1..3 finish cleanly!
    pool_to = _MockZeroRlPool(batch=16, num_cohorts=2, timeout_lane0=True)
    ev = evaluate_h2h_tpu(
        ap,
        opp,
        a_cfg,
        pool_to,
        cohort=0,
        eval_seed=81000,
        num_quads_per_dir=4,
        indep_dir_seeds=True,
        max_steps=10,
    )
    assert ev["games_timed_out"] == 8, (
        f"Expected 8 timed-out games (4 per dir), got {ev['games_timed_out']}"
    )
    assert ev["games_completed"] == 24, f"Expected 24 completed games, got {ev['games_completed']}"
    assert np.isfinite(ev["arena_pl120"]) and abs(sum(ev["rank_rates"]) - 1.0) < 1e-5
    # Verify VR-1A indep_dir_seeds passed swap_seats=False then swap_seats=True
    assert any(not c[2] and c[3] for c in pool_to.eval_seed_calls)
    assert any(c[2] and c[3] for c in pool_to.eval_seed_calls)
    # Verify start_gen pool seed salting prevents gen-1 wall replay on resume
    s1 = train_tpu_v72.derive_pool_seed(92500, 1)
    s2 = train_tpu_v72.derive_pool_seed(92500, 161)
    assert s1 == 92500 and s2 != s1 and s2 > 0
    print(
        f"[PASS] 7. eval_tpu timeout guard (to={ev['games_timed_out']}, comp={ev['games_completed']}), rank_rates, indep_dir_seeds [{time.perf_counter() - t0:.2f}s]"
    )


def test_8_atomic_safetensors_opt_state_tv_roundtrip() -> None:
    t0 = time.perf_counter()
    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    ap = init_model_params(a_cfg, seed=91)
    canary = compute_canary_logit_hash(ap, a_cfg)
    assert len(canary) == 16

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_m = td_p / "actor.ema.safetensors"
        meta_in = {
            "git_sha": "deadbeef",
            "arch": "fast12m",
            "is_ema": "true",
            "b1_norm_unseen": "true",
            "canary_logit_hash": canary,
        }
        save_safetensors_params(p_m, ap, metadata=meta_in)
        assert not list(td_p.glob("*.tmp.*")), "Atomic save left stray .tmp file!"
        meta_out = load_safetensors_metadata(p_m)
        for k, v in meta_in.items():
            assert meta_out.get(k) == v, f"Metadata mismatch for {k}: {meta_out.get(k)}"
        ap_rt = load_safetensors_params(p_m, a_cfg, strict=True)
        assert compute_canary_logit_hash(ap_rt, a_cfg) == canary

        # Round-trip opt_state for BOTH use_muon=True and use_muon=False!
        for um in (True, False):
            opt0 = init_opt_state(ap, a_cfg, use_muon=um)
            opt0 = opt0._replace(step=jnp.int32(42))
            p_o = td_p / f"opt_{um}.safetensors"
            save_opt_state_safetensors(p_o, opt0, metadata={"use_muon": str(um)})
            opt1 = load_opt_state_safetensors(p_o, ap, a_cfg, use_muon=um)
            assert int(opt1.step) == 42
            assert set(opt1.muon_m) == set(opt0.muon_m)
            assert set(opt1.adam_m) == set(opt0.adam_m)

        # Round-trip TV ring state
        u4 = np.asarray(payoff_vector("arena"), dtype=np.float32)
        r0 = TerminalVerifiedRing(
            1, 8, u4, capacity=32, unif_eval_cap=32, seed=92, p_calib=1.0, c_tv=1.0
        )
        r0.capture_step(
            0,
            np.zeros((8, 39, PUBLIC_WIRE_WIDTH), np.uint16),
            np.zeros((8, 39, 16), np.uint16),
            np.zeros((8, 72), np.uint32),
            np.ones((8,), np.int32),
            np.zeros((8, 16), np.int8),
            np.zeros((8,), np.int32),
            np.full((8,), 4, np.int32),
            np.zeros((8,), np.uint8),
            np.zeros((8,), np.uint8),
        )
        r0.commit_terminals(
            0, np.ones((8,), dtype=np.bool_), np.tile(np.array([0, 1, 2, 3], np.int32), (8, 1))
        )
        tv_npz = td_p / "tv_ring_state.npz"
        r0.save_state_npz(tv_npz)
        r1 = TerminalVerifiedRing(
            1, 8, u4, capacity=32, unif_eval_cap=32, seed=92, p_calib=1.0, c_tv=1.0
        )
        r1.load_state_npz(tv_npz)
        assert (
            r1.v_fill == r0.v_fill
            and r1.u_fill == r0.u_fill
            and r1.verified_total == r0.verified_total
        )
    print(
        f"[PASS] 8. Atomic safetensors + __metadata__ + canary={canary} + opt_state + tv_ring round-trip [{time.perf_counter() - t0:.2f}s]"
    )


def test_9_offline_tpu_v6e_14m_tier2_hlo_hygiene() -> None:
    t0 = time.perf_counter()
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.trainer import BootRawPacket, PackedRolloutGroup
    from jax import export as jax_export
    from jax._src import mesh as jax_mesh

    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    tr_ops, ro_ops = make_kernel_ops("tier2")

    def _s(shape, dtype):
        return jax.ShapeDtypeStruct(shape, jnp.dtype(dtype))

    def _ts(tree):
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    ap = init_model_params(a_cfg, seed=101)
    qp = init_model_params(q_cfg, seed=102)
    s_i32 = _s((), jnp.int32)
    s_f32 = _s((), jnp.float32)
    s_bool = _s((), jnp.bool_)
    B_m = 2048
    n_grp = 32  # 2 cohorts * 64 horizon / 4 pack_steps

    pkts_sds = PackedRolloutGroup(
        tok_pub_bf16=_s((n_grp, B_m, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((n_grp, B_m, 39, 16), jnp.bfloat16),
        events_u32=_s((n_grp, B_m, 72), jnp.uint32),
        event_lens=_s((n_grp, B_m), jnp.int32),
        desc_bk=_s((n_grp, B_m, 32, 16), jnp.int8),
        legal_counts=_s((n_grp, B_m), jnp.int32),
        b1_cd1_u8=_s((n_grp, B_m, 4, 37), jnp.uint8),
        b2_wait_u32=_s((n_grp, B_m, 3, 2), jnp.uint32),
        b2_danger_u32=_s((n_grp, B_m, 3, 2), jnp.uint32),
        actor_seat=_s((n_grp, B_m), jnp.int32),
    )
    ch_sds = _s((n_grp, B_m), jnp.int32)
    old_sds = _s((n_grp, B_m, 32), jnp.float32)
    hero_sds = _s((n_grp, B_m), jnp.bool_)

    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    mega = ro_ops["rollout_mega_6l"]
    a_sw = jax.eval_shape(lambda p: mega.pack_weights(p, a_cfg), ap)
    q_sw = jax.eval_shape(lambda p: mega.pack_weights(p, q_cfg), qp)

    for opt_mode, use_muon in (("pion", True), ("adamw", False)):
        rl_c = V72RlConfig(
            gens=2560,
            batch_per_cohort=512,
            num_cohorts=2,
            horizon=64,
            ppo_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            use_muon=use_muon,
            opt_mode=opt_mode,
            muon_bf16_ns=False,
            kl_ema_forward=True,
            crn_group=4,
        )
        tr = Hydra3TpuTrainer(
            a_cfg,
            q_cfg,
            rl_c,
            pack_steps=4,
            kernel_ops=tr_ops,
            rollout_kernel_ops=ro_ops,
            auto_warmup_compile=False,
        )
        opt_a = init_opt_state(ap, a_cfg, use_muon=use_muon)
        with jax.sharding.use_abstract_mesh(mesh):
            exp = jax_export.export(tr._actor_mb_step, platforms=("tpu",))(
                _ts(ap),
                _ts(opt_a),
                pkts_sds,
                ch_sds,
                old_sds,
                old_sds,
                old_sds,
                hero_sds,
                _s((n_grp, B_m), jnp.float32),
                _s((n_grp, B_m, 4, 4), jnp.float32),
                _s((n_grp, B_m), jnp.float32),
                _s((n_grp, B_m), jnp.float32),
                s_i32,
                s_f32,
                s_f32,
                s_f32,
                s_f32,
            )
            hlo = exp.mlir_module()
        assert '"stablehlo.scatter"' not in hlo, (
            f"{opt_mode} actor_mb_step emitted stablehlo.scatter!"
        )
        assert "stablehlo.case" not in hlo, f"{opt_mode} actor_mb_step emitted stablehlo.case!"

        if opt_mode == "pion":
            boot_s = BootRawPacket(
                tok_pub_pad128_u16=_s((512, 39, 128), jnp.uint16),
                priv_extra_u16=_s((512, 39, 16), jnp.uint16),
                events_u32=_s((512, 72), jnp.uint32),
                event_lens=_s((512,), jnp.int32),
                actor_seat=_s((512,), jnp.int32),
            )
            out_s = StepOutcome(
                term_done=_s((128, 512), jnp.bool_),
                kyoku_done=_s((128, 512), jnp.bool_),
                term_rank4=_s((128, 512, 4), jnp.int32),
                ds4_pts=_s((128, 512, 4), jnp.float32),
                crn_key=_s((128, 512), jnp.int32),
            )
            ap_ro_s = {**_ts(ap), "_stacked_rollout_w": _ts(a_sw)}
            qp_ro_s = {**_ts(qp), "_stacked_rollout_w": _ts(q_sw)}
            with jax.sharding.use_abstract_mesh(mesh):
                exp_sw = jax_export.export(tr._sweep_and_gae_full, platforms=("tpu",))(
                    ap_ro_s,
                    qp_ro_s,
                    pkts_sds,
                    ch_sds,
                    old_sds,
                    hero_sds,
                    out_s,
                    (boot_s, boot_s),
                    s_bool,
                )
                sw_hlo = exp_sw.mlir_module()
            assert "2048x39x384" not in sw_hlo, "sweep_and_gae materialized [2048,39,384]!"
            assert '"stablehlo.scatter"' not in sw_hlo, "sweep_and_gae emitted stablehlo.scatter!"
            assert "stablehlo.case" not in sw_hlo, "sweep_and_gae emitted stablehlo.case!"

            # Also verify PrivQ critic_mb_step at [39, 128] + [39, 16] = [39, 144] lowers with 0 scatter & 0 [2048,39,384]
            from hydra3_tpu.tpu_buffers import CriticReplayGroup

            opt_q = init_opt_state(qp, q_cfg, use_muon=True)
            c_slab_s = CriticReplayGroup(
                tok_pub_bf16=_s((n_grp, B_m, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
                priv_extra_bf16=_s((n_grp, B_m, 39, 16), jnp.bfloat16),
                events_u32=_s((n_grp, B_m, 72), jnp.uint32),
                event_lens=_s((n_grp, B_m), jnp.int32),
                chosen_desc_i8=_s((n_grp, B_m, 16), jnp.int8),
                returns=_s((n_grp, B_m), jnp.float32),
                rank4_soft_tgt=_s((n_grp, B_m, 4, 4), jnp.float32),
                hlgauss_tgt=_s((n_grp, B_m), jnp.float32),
                hlgauss_mask=_s((n_grp, B_m), jnp.float32),
            )
            rk_s = jax.eval_shape(jax.random.key, 0)
            with jax.sharding.use_abstract_mesh(mesh):
                exp_c = jax_export.export(tr._critic_mb_step, platforms=("tpu",))(
                    _ts(qp),
                    _ts(opt_q),
                    c_slab_s,
                    _s((n_grp,), jnp.int32),
                    s_f32,
                    None,
                    s_i32,
                    s_bool,
                    rk_s,
                    s_i32,
                    s_f32,
                    None,
                    s_bool,
                )
                c_hlo = exp_c.mlir_module()
            assert "2048x39x384" not in c_hlo, "critic_mb_step materialized [2048,39,384]!"
            assert '"stablehlo.scatter"' not in c_hlo, "critic_mb_step emitted stablehlo.scatter!"
            assert "stablehlo.case" not in c_hlo, "critic_mb_step emitted stablehlo.case!"

    print(
        f"[PASS] 9. Offline TPU v6e 14m tier2 StableHLO hygiene ([39,128]/[39,144], pion + adamw + critic + crn_group=4): 0 [2048,39,384], 0 scatter [{time.perf_counter() - t0:.2f}s]"
    )


def test_10_wire128_zero_init_compat_and_init_privq_from_actor() -> None:
    t0 = time.perf_counter()
    from hydra3_tpu.safetensors_io import (
        init_privq_from_actor,
        opt_state_to_numpy,
        params_to_numpy_f32,
        save_opt_state_numpy,
        save_safetensors_numpy,
    )

    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    W = a_cfg.width
    ap_new = init_model_params(a_cfg, seed=1120)
    qp_new = init_model_params(q_cfg, seed=1280)

    rng = np.random.default_rng(112128)
    # Construct genuine v5 ([W, 112] Actor, [W, 128] PrivQ) AND v4 ([W, 96] Actor, [W, 104] PrivQ)
    ap_v5_np = params_to_numpy_f32(ap_new)
    ap_v5_np["stem.w"] = np.ascontiguousarray(ap_v5_np["stem.w"][:, :112], dtype=np.float32)
    qp_v5_np = params_to_numpy_f32(qp_new)
    qp_v5_np["stem.w"] = np.ascontiguousarray(
        np.concatenate([qp_v5_np["stem.w"][:, :112], qp_v5_np["stem.w"][:, 128:144]], axis=1),
        dtype=np.float32,
    )

    ap_v4_np = params_to_numpy_f32(ap_new)
    ap_v4_np["stem.w"] = np.ascontiguousarray(ap_v4_np["stem.w"][:, :96], dtype=np.float32)
    qp_v4_np = params_to_numpy_f32(qp_new)
    qp_v4_np["stem.w"] = np.ascontiguousarray(
        np.concatenate([qp_v4_np["stem.w"][:, :96], qp_v4_np["stem.w"][:, 128:136]], axis=1),
        dtype=np.float32,
    )

    ap_v5_jax = {k: jnp.asarray(v) for k, v in ap_v5_np.items()}
    qp_v5_jax = {k: jnp.asarray(v) for k, v in qp_v5_np.items()}
    ap_v4_jax = {k: jnp.asarray(v) for k, v in ap_v4_np.items()}
    qp_v4_jax = {k: jnp.asarray(v) for k, v in qp_v4_np.items()}

    B = 4
    tok96 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 96)).astype(np.float32), dtype=jnp.bfloat16)
    pub_96_112 = jnp.asarray(
        rng.normal(0.0, 0.4, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16
    )
    tok112 = jnp.concatenate([tok96, pub_96_112], axis=-1)
    priv8 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 8)).astype(np.float32), dtype=jnp.bfloat16)
    priv_8_16 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 8)).astype(np.float32), dtype=jnp.bfloat16)
    priv16 = jnp.concatenate([priv8, priv_8_16], axis=-1)
    tok104 = jnp.concatenate([tok96, priv8], axis=-1)
    tok128_v5_cat = jnp.concatenate([tok112, priv16], axis=-1)

    # Wild non-zero values in newly added Stage-2B cols 112..127 (plus zeroed cols 112..127)
    extra_s2b = jnp.asarray(
        rng.normal(0.0, 25.0, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16
    )
    zeros_16 = jnp.zeros((B, 39, 16), dtype=jnp.bfloat16)
    tok128_wild = jnp.concatenate([tok112, extra_s2b], axis=-1)
    tok128_zero = jnp.concatenate([tok112, zeros_16], axis=-1)
    tok144_wild_cat = jnp.concatenate([tok128_wild, priv16], axis=-1)
    tok144_zero_cat = jnp.concatenate([tok128_zero, priv16], axis=-1)

    ev = jnp.asarray(rng.integers(0, 1 << 20, size=(B, 72), dtype=np.uint32))
    el = jnp.asarray([0, 4, 15, 32], dtype=jnp.int32)
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(5):
            desc_bk[b, k, 0] = k
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = (b * 3 + k) % 34
    desc_bk_j = jnp.asarray(desc_bk)
    lcs_j = jnp.full((B,), 5, dtype=jnp.int32)

    with tempfile.TemporaryDirectory() as td:
        # 1. v5 (112 -> 128 Actor, 128 -> 144 PrivQ with 112..127 -> 128..143 shift!)
        p_a5 = Path(td) / "actor_v5_112.safetensors"
        p_q5 = Path(td) / "privq_v5_128.safetensors"
        save_safetensors_numpy(p_a5, ap_v5_np)
        save_safetensors_numpy(p_q5, qp_v5_np)

        ap_v5_loaded = load_safetensors_params(p_a5, a_cfg, strict=True)
        qp_v5_loaded = load_safetensors_params(p_q5, q_cfg, strict=True)

        assert ap_v5_loaded["stem.w"].shape == (W, 128)
        assert qp_v5_loaded["stem.w"].shape == (W, 144)
        assert np.array_equal(np.asarray(ap_v5_loaded["stem.w"][:, :112]), ap_v5_np["stem.w"])
        assert float(jnp.max(jnp.abs(ap_v5_loaded["stem.w"][:, 112:]))) == 0.0
        assert np.array_equal(
            np.asarray(qp_v5_loaded["stem.w"][:, :112]), qp_v5_np["stem.w"][:, :112]
        )
        assert float(jnp.max(jnp.abs(qp_v5_loaded["stem.w"][:, 112:128]))) == 0.0
        assert np.array_equal(
            np.asarray(qp_v5_loaded["stem.w"][:, 128:144]), qp_v5_np["stem.w"][:, 112:128]
        )

        # Step-0 Actor v5->v6 parity: exact 0.0 max|dL| (both zeroed & wild cols 112..127)
        out_a5_ref = forward_model(
            ap_v5_jax,
            a_cfg,
            tok112,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_a6_wild = forward_model(
            ap_v5_loaded,
            a_cfg,
            tok128_wild,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_a6_zero = forward_model(
            ap_v5_loaded,
            a_cfg,
            tok128_zero,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        for field in (
            "encoded",
            "action_logits",
            "rank4_logits",
            "hlgauss_logits",
            "b1_logits",
            "b2_wait_logits",
            "b2_danger_logits",
        ):
            v_ref = getattr(out_a5_ref, field)
            v_w = getattr(out_a6_wild, field)
            v_z = getattr(out_a6_zero, field)
            assert v_ref is not None and v_w is not None and v_z is not None
            dw = float(jnp.max(jnp.abs(v_ref.astype(jnp.float32) - v_w.astype(jnp.float32))))
            dz = float(jnp.max(jnp.abs(v_ref.astype(jnp.float32) - v_z.astype(jnp.float32))))
            assert dw == 0.0 and dz == 0.0, (
                f"Actor v5 112->128 step-0 mismatch on {field}: dw={dw}, dz={dz}"
            )

        # Step-0 PrivQ v5->v6 parity (concat 144 AND split 128+16): exact 0.0 max|dQ|!
        out_q5_cat = forward_model(
            qp_v5_jax,
            q_cfg,
            tok128_v5_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q6_wild_cat = forward_model(
            qp_v5_loaded,
            q_cfg,
            tok144_wild_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q6_zero_cat = forward_model(
            qp_v5_loaded,
            q_cfg,
            tok144_zero_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q5_spl = forward_model(
            qp_v5_jax,
            q_cfg,
            tok112,
            tokens_priv_extra_bf16=priv16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q6_wild_spl = forward_model(
            qp_v5_loaded,
            q_cfg,
            tok128_wild,
            tokens_priv_extra_bf16=priv16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q6_zero_spl = forward_model(
            qp_v5_loaded,
            q_cfg,
            tok128_zero,
            tokens_priv_extra_bf16=priv16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        for field in (
            "encoded",
            "action_logits",
            "q_rank4_logits",
            "rank4_logits",
            "hlgauss_logits",
        ):
            dcw = float(
                jnp.max(
                    jnp.abs(
                        getattr(out_q5_cat, field).astype(jnp.float32)
                        - getattr(out_q6_wild_cat, field).astype(jnp.float32)
                    )
                )
            )
            dcz = float(
                jnp.max(
                    jnp.abs(
                        getattr(out_q5_cat, field).astype(jnp.float32)
                        - getattr(out_q6_zero_cat, field).astype(jnp.float32)
                    )
                )
            )
            dsw = float(
                jnp.max(
                    jnp.abs(
                        getattr(out_q5_spl, field).astype(jnp.float32)
                        - getattr(out_q6_wild_spl, field).astype(jnp.float32)
                    )
                )
            )
            dsz = float(
                jnp.max(
                    jnp.abs(
                        getattr(out_q5_spl, field).astype(jnp.float32)
                        - getattr(out_q6_zero_spl, field).astype(jnp.float32)
                    )
                )
            )
            assert dcw == 0.0 and dcz == 0.0 and dsw == 0.0 and dsz == 0.0, (
                f"PrivQ v5 128->144 step-0 mismatch on {field}: "
                f"dcw={dcw}, dcz={dcz}, dsw={dsw}, dsz={dsz}"
            )

        # 2. v5 opt_state zero-init expansion ([W,112]->[W,128] Actor AND [W,128]->[W,144] PrivQ!)
        opt_a_new = init_opt_state(ap_new, a_cfg, use_muon=True)
        opt_a_np = opt_state_to_numpy(opt_a_new)
        m_a5 = np.arange(W * 112, dtype=np.float32).reshape(W, 112) + 1.0
        v_a5 = np.arange(W * 112, dtype=np.float32).reshape(W, 112) * 0.5 + 2.0
        opt_a_np["adam_m.stem.w"] = m_a5
        opt_a_np["adam_v.stem.w"] = v_a5
        p_oa5 = Path(td) / "actor_opt_v5_112.safetensors"
        save_opt_state_numpy(p_oa5, opt_a_np)
        opt_a5_rt = load_opt_state_safetensors(p_oa5, ap_v5_loaded, a_cfg, use_muon=True)
        assert opt_a5_rt.adam_m["stem.w"].shape == (W, 128)
        assert np.array_equal(np.asarray(opt_a5_rt.adam_m["stem.w"][:, :112]), m_a5)
        assert float(jnp.max(jnp.abs(opt_a5_rt.adam_m["stem.w"][:, 112:]))) == 0.0
        assert np.array_equal(np.asarray(opt_a5_rt.adam_v["stem.w"][:, :112]), v_a5)
        assert float(jnp.max(jnp.abs(opt_a5_rt.adam_v["stem.w"][:, 112:]))) == 0.0

        opt_q_new = init_opt_state(qp_new, q_cfg, use_muon=True)
        opt_q_np = opt_state_to_numpy(opt_q_new)
        m_q5 = np.arange(W * 128, dtype=np.float32).reshape(W, 128) + 3.0
        v_q5 = np.arange(W * 128, dtype=np.float32).reshape(W, 128) * 0.25 + 5.0
        opt_q_np["adam_m.stem.w"] = m_q5
        opt_q_np["adam_v.stem.w"] = v_q5
        p_oq5 = Path(td) / "privq_opt_v5_128.safetensors"
        save_opt_state_numpy(p_oq5, opt_q_np)
        opt_q5_rt = load_opt_state_safetensors(p_oq5, qp_v5_loaded, q_cfg, use_muon=True)
        assert opt_q5_rt.adam_m["stem.w"].shape == (W, 144)
        assert np.array_equal(np.asarray(opt_q5_rt.adam_m["stem.w"][:, :112]), m_q5[:, :112])
        assert float(jnp.max(jnp.abs(opt_q5_rt.adam_m["stem.w"][:, 112:128]))) == 0.0
        assert np.array_equal(np.asarray(opt_q5_rt.adam_m["stem.w"][:, 128:144]), m_q5[:, 112:128])
        assert np.array_equal(np.asarray(opt_q5_rt.adam_v["stem.w"][:, :112]), v_q5[:, :112])
        assert float(jnp.max(jnp.abs(opt_q5_rt.adam_v["stem.w"][:, 112:128]))) == 0.0
        assert np.array_equal(np.asarray(opt_q5_rt.adam_v["stem.w"][:, 128:144]), v_q5[:, 112:128])

        # 3. v4 (96 -> 128 Actor, 104 -> 144 PrivQ with 96..103 -> 128..135 shift!)
        p_a4 = Path(td) / "actor_v4_96.safetensors"
        p_q4 = Path(td) / "privq_v4_104.safetensors"
        save_safetensors_numpy(p_a4, ap_v4_np)
        save_safetensors_numpy(p_q4, qp_v4_np)
        ap_v4_loaded = load_safetensors_params(p_a4, a_cfg, strict=True)
        qp_v4_loaded = load_safetensors_params(p_q4, q_cfg, strict=True)
        assert ap_v4_loaded["stem.w"].shape == (W, 128)
        assert np.array_equal(np.asarray(ap_v4_loaded["stem.w"][:, :96]), ap_v4_np["stem.w"])
        assert float(jnp.max(jnp.abs(ap_v4_loaded["stem.w"][:, 96:]))) == 0.0
        assert qp_v4_loaded["stem.w"].shape == (W, 144)
        assert np.array_equal(
            np.asarray(qp_v4_loaded["stem.w"][:, :96]), qp_v4_np["stem.w"][:, :96]
        )
        assert float(jnp.max(jnp.abs(qp_v4_loaded["stem.w"][:, 96:128]))) == 0.0
        assert np.array_equal(
            np.asarray(qp_v4_loaded["stem.w"][:, 128:136]), qp_v4_np["stem.w"][:, 96:104]
        )
        assert float(jnp.max(jnp.abs(qp_v4_loaded["stem.w"][:, 136:144]))) == 0.0

        out_a4_ref = forward_model(
            ap_v4_jax,
            a_cfg,
            tok96,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_a4_exp = forward_model(
            ap_v4_loaded,
            a_cfg,
            tok128_wild,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        out_a4_ref.action_logits.astype(jnp.float32)
                        - out_a4_exp.action_logits.astype(jnp.float32)
                    )
                )
            )
            == 0.0
        )

        out_q4_ref = forward_model(
            qp_v4_jax,
            q_cfg,
            tok104,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q4_exp = forward_model(
            qp_v4_loaded,
            q_cfg,
            tok144_wild_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        out_q4_ref.action_logits.astype(jnp.float32)
                        - out_q4_exp.action_logits.astype(jnp.float32)
                    )
                )
            )
            == 0.0
        )

    # init_privq_from_actor: Actor 0..127 -> PrivQ 0..127, 128..143 zeroed, exact 0.0 public value parity!
    qp_from_a = init_privq_from_actor(ap_new, q_cfg, seed=77)
    assert qp_from_a["stem.w"].shape == (W, 144)
    assert float(jnp.max(jnp.abs(qp_from_a["stem.w"][:, :128] - ap_new["stem.w"]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["stem.w"][:, 128:]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["scorer.w_q_rank4"]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["scorer.w_out"]))) == 0.0

    out_a_ref = forward_model(
        ap_new,
        a_cfg,
        tok128_wild,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk_j,
        legal_counts=lcs_j,
        return_dense_bk=True,
        skip_belief_heads=True,
    )
    out_q_fa = forward_model(
        qp_from_a,
        q_cfg,
        tok128_wild,
        tokens_priv_extra_bf16=priv16,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk_j,
        legal_counts=lcs_j,
        return_dense_bk=True,
    )
    for field in ("encoded", "rank4_logits", "hlgauss_logits"):
        diff = float(
            jnp.max(
                jnp.abs(
                    getattr(out_a_ref, field).astype(jnp.float32)
                    - getattr(out_q_fa, field).astype(jnp.float32)
                )
            )
        )
        assert diff == 0.0, f"init_privq_from_actor mismatch on {field}: {diff}"

    print(
        f"[PASS] 10. Legacy v5 [W,112]->[W,128]/[W,128]->[W,144] & v4 [W,96]/[W,104] zero-init 0.0 delta + opt_state + init_privq_from_actor [{time.perf_counter() - t0:.2f}s]"
    )


def test_11_perfmax_crit78_vgrp_prng_ema_compact_and_hlo() -> None:
    t0 = time.perf_counter()
    import json

    from hydra3_tpu.eval_tpu import _flat_total_words
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.tpu_buffers import CriticReplayGroup
    from hydra3_tpu.trainer import (
        BootRawPacket,
        PackedRolloutGroup,
        _build_batched_vgrp_rp,
        _build_ema_compact_indices,
        _flat_raw_k_split_bounds,
    )
    from jax import export as jax_export
    from jax._src import mesh as jax_mesh

    # 11a. Static 7/8 crit_slab compaction (exact (c*Bc + lane) & 7 == 0 exclusion for BOTH cohorts!)
    a_tiny = V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
    )
    q_tiny = V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
    )
    C, T, Bc, K = 2, 8, 16, 2
    B_micro = K * Bc  # 32
    n_steps = C * T  # 16
    n_grp = n_steps // K  # 8 -> 7 compacted groups!
    rl_cmp = V72RlConfig(
        gens=8,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        kl_ema_beta=0.04,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=32,
        tv_min_fill=32,
        tv_critic_weight=0.25,
    )
    rl_uncomp = V72RlConfig(
        gens=8,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        kl_ema_beta=0.04,
        tv_critic_slots=0,
    )
    tr_cmp = Hydra3TpuTrainer(
        a_tiny, q_tiny, rl_cmp, pack_steps=K, seed=1101, auto_warmup_compile=False
    )
    tr_unc = Hydra3TpuTrainer(
        a_tiny, q_tiny, rl_uncomp, pack_steps=K, seed=1101, auto_warmup_compile=False
    )
    assert (
        tr_cmp._can_compact_crit_78 and tr_cmp._crit_n_grp_total == 7 and tr_cmp._crit_n_grp_mb == 7
    )
    assert tr_cmp._replay_ring.groups_per_gen == 7
    assert (not tr_unc._can_compact_crit_78) and tr_unc._crit_n_grp_total == 8

    ap_t = init_model_params(a_tiny, seed=1111)
    qp_t = init_model_params(q_tiny, seed=1112)
    rng = np.random.default_rng(1113)

    tok_pub_np = rng.normal(0.0, 0.3, (n_grp, B_micro, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    priv_ex_np = rng.normal(0.0, 0.3, (n_grp, B_micro, 39, 16)).astype(np.float32)
    ev_np = np.zeros((n_grp, B_micro, 72), dtype=np.uint32)
    el_np = np.ones((n_grp, B_micro), dtype=np.int32)
    desc_np = np.full((n_grp, B_micro, 32, 16), -1, dtype=np.int8)
    lc_np = rng.integers(1, 7, size=(n_grp, B_micro), dtype=np.int32)
    for g in range(n_grp):
        for b in range(B_micro):
            for k in range(int(lc_np[g, b])):
                desc_np[g, b, k, 0] = k
                desc_np[g, b, k, 1] = 1
                desc_np[g, b, k, 3] = (g + b + k) % 34
    ch_np = np.minimum(rng.integers(0, 6, size=(n_grp, B_micro), dtype=np.int32), lc_np - 1)
    old_np = np.full((n_grp, B_micro, 32), -1.0e30, dtype=np.float32)
    for g in range(n_grp):
        for b in range(B_micro):
            l_i = int(lc_np[g, b])
            z = rng.normal(0.0, 0.5, (l_i,)).astype(np.float32)
            z -= float(np.max(z))
            old_np[g, b, :l_i] = z - float(np.log(np.sum(np.exp(z))))
    # ~68% hero for 11d 6/8 active-hero EMA compaction; all-hero for 11a pure 7/8 TV compaction parity.
    hero_np = rng.random((n_grp, B_micro)) < 0.68
    hero_all_np = np.ones((n_grp, B_micro), dtype=np.bool_)
    seat_np = (np.arange(n_grp * B_micro, dtype=np.int32) & 3).reshape(n_grp, B_micro)

    pkts_a = PackedRolloutGroup(
        tok_pub_bf16=jnp.asarray(tok_pub_np, dtype=jnp.bfloat16),
        priv_extra_bf16=jnp.asarray(priv_ex_np, dtype=jnp.bfloat16),
        events_u32=jnp.asarray(ev_np),
        event_lens=jnp.asarray(el_np),
        desc_bk=jnp.asarray(desc_np),
        legal_counts=jnp.asarray(lc_np),
        b1_cd1_u8=jnp.zeros((n_grp, B_micro, 4, 37), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((n_grp, B_micro, 3, 2), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((n_grp, B_micro, 3, 2), dtype=jnp.uint32),
        actor_seat=jnp.asarray(seat_np),
    )
    # Mark every tick kyoku_done so hlgauss_mask == 1.0 uniformly across all active rows
    td_np = np.zeros((n_steps, Bc), dtype=np.bool_)
    td_np[T - 1 :: T, :] = True
    kd_np = np.ones((n_steps, Bc), dtype=np.bool_)
    rk4_np = np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (n_steps, Bc, 1))
    ds4_np = rng.normal(0.0, 2000.0, (n_steps, Bc, 4)).astype(np.float32)
    outcomes = StepOutcome(
        term_done=jnp.asarray(td_np),
        kyoku_done=jnp.asarray(kd_np),
        term_rank4=jnp.asarray(rk4_np),
        ds4_pts=jnp.asarray(ds4_np),
    )
    boot_pkts = tuple(
        BootRawPacket(
            tok_pub_pad128_u16=jnp.zeros((Bc, 39, 128), dtype=jnp.uint16),
            priv_extra_u16=jnp.zeros((Bc, 39, 16), dtype=jnp.uint16),
            events_u32=jnp.zeros((Bc, 72), dtype=jnp.uint32),
            event_lens=jnp.ones((Bc,), dtype=jnp.int32),
            actor_seat=jnp.arange(Bc, dtype=jnp.int32) & 3,
        )
        for _ in range(C)
    )

    sw_cmp = tr_cmp._sweep_and_gae_full(
        ap_t,
        qp_t,
        pkts_a,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_all_np),
        outcomes,
        boot_pkts,
        jnp.bool_(True),
    )
    sw_unc = tr_unc._sweep_and_gae_full(
        ap_t,
        qp_t,
        pkts_a,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_all_np),
        outcomes,
        boot_pkts,
        jnp.bool_(True),
    )
    crit_cmp: CriticReplayGroup = sw_cmp[6]
    crit_unc: CriticReplayGroup = sw_unc[6]
    assert crit_cmp.tok_pub_bf16.shape == (7, B_micro, 39, PUBLIC_WIRE_WIDTH)
    assert crit_unc.tok_pub_bf16.shape == (8, B_micro, 39, PUBLIC_WIRE_WIDTH)

    # Wildly perturb held-out lanes (lanes 0, 8 in BOTH cohort 0 and cohort 1) -> EXACT 0.0 diff on crit_cmp!
    tok_pert = tok_pub_np.reshape(C, T, Bc, 39, PUBLIC_WIRE_WIDTH).copy()
    tok_pert[:, :, 0::8, :, :] = 99.0
    ds4_pert = ds4_np.reshape(C, T, Bc, 4).copy()
    ds4_pert[:, :, 0::8, :] = -50000.0
    pkts_pert = pkts_a._replace(
        tok_pub_bf16=jnp.asarray(
            tok_pert.reshape(n_grp, B_micro, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16
        )
    )
    outcomes_pert = outcomes._replace(ds4_pts=jnp.asarray(ds4_pert.reshape(n_steps, Bc, 4)))
    sw_cmp_pert = tr_cmp._sweep_and_gae_full(
        ap_t,
        qp_t,
        pkts_pert,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_all_np),
        outcomes_pert,
        boot_pkts,
        jnp.bool_(True),
    )
    for f_name in CriticReplayGroup._fields:
        v_a = getattr(crit_cmp, f_name)
        v_b = getattr(sw_cmp_pert[6], f_name)
        if v_a is None and v_b is None:
            continue
        assert v_a is not None and v_b is not None, f"None mismatch on crit_slab.{f_name}"
        d_ho = float(jnp.max(jnp.abs(v_a.astype(jnp.float32) - v_b.astype(jnp.float32))))
        assert d_ho == 0.0, f"Held-out lane leaked into compacted crit_slab.{f_name}: {d_ho}"

    # Compare 7-chunk compacted critic loss & gradients vs 8-chunk masked uncompacted reference!
    lanes_cb = jnp.arange(C * Bc, dtype=jnp.int32).reshape(C, Bc)
    keep_mask = jnp.broadcast_to(((lanes_cb & 7) != 0)[:, None, :], (C, T, Bc)).reshape(
        n_grp, B_micro
    )
    crit_masked8 = crit_unc._replace(
        returns=jnp.where(keep_mask, crit_unc.returns, jnp.float32(0.0)),
        rank4_soft_tgt=jnp.where(
            keep_mask[..., None, None], crit_unc.rank4_soft_tgt, jnp.float32(0.0)
        ),
        hlgauss_tgt=jnp.where(keep_mask, crit_unc.hlgauss_tgt, jnp.float32(0.0)),
        hlgauss_mask=jnp.where(keep_mask, crit_unc.hlgauss_mask, jnp.float32(0.0)),
    )

    def _mean_crit_loss(p_in, slab_in, n_g: int, rl_in: V72RlConfig):
        def _one(g_i):
            cg = jax.tree.map(lambda x: x[g_i], slab_in)
            return privq_minibatch_loss(
                p_in,
                q_tiny,
                rl_in,
                tokens_priv_bf16=cg.tok_pub_bf16,
                tokens_priv_extra_bf16=cg.priv_extra_bf16,
                events_u32=cg.events_u32,
                event_lens=cg.event_lens,
                chosen_desc_i8=cg.chosen_desc_i8,
                returns=cg.returns,
                rank4_soft_tgt=cg.rank4_soft_tgt,
                hlgauss_tgt=cg.hlgauss_tgt,
                hlgauss_mask=cg.hlgauss_mask,
                u4=tr_cmp.u4,
            )

        losses, auxes = jax.vmap(_one)(jnp.arange(n_g, dtype=jnp.int32))
        return jnp.mean(losses), jax.tree.map(lambda x: jnp.mean(x, axis=0), auxes)

    (_, aux7), g7 = jax.value_and_grad(
        lambda p: _mean_crit_loss(p, crit_cmp, 7, rl_cmp), has_aux=True
    )(qp_t)
    (_, aux8), _ = jax.value_and_grad(
        lambda p: _mean_crit_loss(p, crit_masked8, 8, rl_cmp), has_aux=True
    )(qp_t)
    for k_eq in ("q_act_rk4_ce", "q_mse", "v_hlg_ce", "critic_bias"):
        d_m = abs(float(aux7[k_eq]) - float(aux8[k_eq]))
        assert d_m < 1e-5, (
            f"Compacted vs masked {k_eq} mismatch: {float(aux7[k_eq])} vs {float(aux8[k_eq])}"
        )
    assert abs(float(aux7["critic_ev"]) - float(aux8["critic_ev"])) < 5e-3
    # P0-06 fixed: rank4_soft_ce_loss divides by exact active count on BOTH compacted and masked 8-chunk!
    assert abs(float(aux7["v_rk4_ce"]) - float(aux8["v_rk4_ce"])) < 1e-5

    # Verify exact gradient parity on the active-normalized terms (q_rk4 + q_mse + hlg) vs masked 8-chunk!
    def _active_terms_loss(p_in, slab_in, n_g: int):
        _, ax = _mean_crit_loss(p_in, slab_in, n_g, rl_cmp)
        return (
            rl_cmp.q_rk4_weight * ax["q_act_rk4_ce"]
            + rl_cmp.q_mse_weight * ax["q_mse"]
            + rl_cmp.hlgauss_weight * ax["v_hlg_ce"]
        )

    g7_act = jax.grad(lambda p: _active_terms_loss(p, crit_cmp, 7))(qp_t)
    g8_act = jax.grad(lambda p: _active_terms_loss(p, crit_masked8, 8))(qp_t)
    g_act_diff = max(float(jnp.max(jnp.abs(g7_act[k] - g8_act[k]))) for k in qp_t)
    assert g_act_diff < 1e-5, f"Compacted vs masked active-term grad mismatch: {g_act_diff}"

    # Verify full privq_minibatch_loss gradient (including v_rk4) matches single unchunked 224-row active ref!
    flat_active = jax.tree.map(lambda x: x.reshape((7 * B_micro,) + x.shape[2:]), crit_cmp)
    (_, aux_all224), g_all224 = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_tiny,
            rl_cmp,
            tokens_priv_bf16=flat_active.tok_pub_bf16,
            tokens_priv_extra_bf16=flat_active.priv_extra_bf16,
            events_u32=flat_active.events_u32,
            event_lens=flat_active.event_lens,
            chosen_desc_i8=flat_active.chosen_desc_i8,
            returns=flat_active.returns,
            rank4_soft_tgt=flat_active.rank4_soft_tgt,
            hlgauss_tgt=flat_active.hlgauss_tgt,
            hlgauss_mask=flat_active.hlgauss_mask,
            u4=tr_cmp.u4,
        ),
        has_aux=True,
    )(qp_t)
    g_full_diff = max(float(jnp.max(jnp.abs(g7[k] - g_all224[k]))) for k in qp_t)
    assert abs(float(aux7["loss_critic"]) - float(aux_all224["loss_critic"])) < 1e-5
    assert g_full_diff < 2.5e-5, (
        f"Compacted 7-chunk full grad vs all-224-active ref mismatch: {g_full_diff}"
    )

    # Verify ContiguousCriticReplayRing stores compacted 7-chunk slabs (saving exact 12.5% HBM!)
    tr_cmp._replay_ring.push_generation_slab(crit_cmp, tr_cmp.device)
    tr_unc._replay_ring.push_generation_slab(crit_unc, tr_unc.device)
    assert tr_cmp._replay_ring.allocated_bytes * 8 == tr_unc._replay_ring.allocated_bytes * 7
    tr_cmp.close()
    tr_unc.close()

    # 11b. Deferred batched vgrp matches synchronous per-tick predict_marginals_batch!
    grp_bin = _REPO_ROOT / "v7" / "v7.1" / "assets" / "grp_v71.bin"
    oracle = H3GrpOracle(grp_bin if grp_bin.exists() else None)
    C_v, T_v, Bc_v = 2, 16, 32
    rng_v = np.random.default_rng(1122)
    vgrp_ref_c: list[list[np.ndarray]] = [[] for _ in range(C_v)]
    vgrp_req_c: list[
        list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ] = [[] for _ in range(C_v)]
    for c_i in range(C_v):
        for t_i in range(T_v):
            kd_v = rng_v.random(Bc_v) < (0.0 if t_i == 3 else 0.18)
            td_v = kd_v & (rng_v.random(Bc_v) < 0.25)
            sc_v = rng_v.integers(50, 500, size=(Bc_v, 4), dtype=np.int32)
            rk_v = (rng_v.integers(0, 8, size=(Bc_v,), dtype=np.int32) << 8) | rng_v.integers(
                0, 4, size=(Bc_v,), dtype=np.int32
            )
            kyo_v = rng_v.integers(0, 4, size=(Bc_v,), dtype=np.int32)
            idlr_v = rng_v.integers(0, 4, size=(Bc_v,), dtype=np.int32)
            k_mask = kd_v & (~td_v)
            rp_sync = np.zeros((Bc_v, 4, 4), dtype=np.float32)
            if k_mask.any():
                k_idx = np.flatnonzero(k_mask).astype(np.int32)
                sc_pts = sc_v[k_idx].astype(np.float32) * 100.0
                rp_sync[k_idx] = oracle.predict_marginals_batch(
                    sc_pts, rk_v[k_idx] >> 8, rk_v[k_idx] & 0xFF, kyo_v[k_idx], idlr_v[k_idx]
                )
                vgrp_req_c[c_i].append(
                    (t_i, k_idx, sc_pts, rk_v[k_idx], kyo_v[k_idx], idlr_v[k_idx])
                )
            vgrp_ref_c[c_i].append(rp_sync)
    vgrp_ref_all = np.stack([x for c_i in range(C_v) for x in vgrp_ref_c[c_i]], axis=0)
    vgrp_batched = _build_batched_vgrp_rp(oracle, vgrp_req_c, C_v, T_v, Bc_v)
    vgrp_diff = float(np.max(np.abs(vgrp_batched - vgrp_ref_all)))
    assert vgrp_diff <= 1e-6, f"Deferred batched vgrp diverged from per-tick oracle: {vgrp_diff}"

    # 11c. Typed JAX PRNGKey save/restore (`key_data` / `wrap_key_data`) bit-exact round-trip!
    k0 = jax.random.key(20261216)
    k1, _ = jax.random.split(k0)
    k2, _ = jax.random.split(k1)
    assert jax.dtypes.issubdtype(k2.dtype, jax.dtypes.prng_key)
    raw_u32 = [
        int(x)
        for x in np.asarray(jax.device_get(jax.random.key_data(k2)), dtype=np.uint32)
        .reshape(-1)
        .tolist()
    ]
    raw_u32_rt = json.loads(json.dumps(raw_u32))
    assert len(raw_u32_rt) == 2
    k2_rt = jax.random.wrap_key_data(jnp.asarray(raw_u32_rt, dtype=jnp.uint32))
    assert k2_rt.dtype == k2.dtype
    assert np.array_equal(
        np.asarray(jax.random.key_data(k2_rt)), np.asarray(jax.random.key_data(k2))
    )
    u_orig = np.asarray(jax.random.uniform(k2, (128,), dtype=jnp.float32))
    u_rt = np.asarray(jax.random.uniform(k2_rt, (128,), dtype=jnp.float32))
    assert np.array_equal(u_orig, u_rt), (
        "PRNGKey wrap_key_data round-trip did not reproduce bit-exact draws!"
    )
    sk_a, sk_b = jax.random.split(k2)
    sk_a_rt, sk_b_rt = jax.random.split(k2_rt)
    assert np.array_equal(
        np.asarray(jax.random.key_data(sk_a)), np.asarray(jax.random.key_data(sk_a_rt))
    )
    assert np.array_equal(
        np.asarray(jax.random.key_data(sk_b)), np.asarray(jax.random.key_data(sk_b_rt))
    )

    # 11d. Active-hero actor_ema sweep compaction (static 6/8 bucket vs full 8/8) bit-exact on all active rows!
    tr_ema = Hydra3TpuTrainer(
        a_tiny, q_tiny, rl_cmp, pack_steps=K, seed=1102, auto_warmup_compile=False
    )
    assert (
        tr_ema._can_compact_ema
        and tr_ema._ema_compact_groups == 6
        and tr_ema._sweep_and_gae_ema_compact is not None
    )
    pair_idx = _build_ema_compact_indices(
        lc_np, hero_np, n_grp, tr_ema._ema_compact_groups, B_micro
    )
    assert pair_idx is not None, "Expected ~68% hero rows to fit 6/8 compact bucket!"
    g_idx_d, inv_idx_d = jnp.asarray(pair_idx[0]), jnp.asarray(pair_idx[1])
    sw_ema_c = tr_ema._sweep_and_gae_ema_compact(
        ap_t,
        qp_t,
        pkts_a,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_np),
        outcomes,
        boot_pkts,
        g_idx_d,
        inv_idx_d,
    )
    sw_ema_f = tr_ema._sweep_and_gae_full(
        ap_t,
        qp_t,
        pkts_a,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_np),
        outcomes,
        boot_pkts,
        jnp.bool_(True),
    )
    ema_c_np = np.asarray(sw_ema_c[0], dtype=np.float32)
    ema_f_np = np.asarray(sw_ema_f[0], dtype=np.float32)
    act_mask = (lc_np >= 2) & hero_np
    ema_act_diff = float(np.max(np.abs(ema_c_np[act_mask] - ema_f_np[act_mask])))
    ema_inact_max = float(np.max(np.abs(ema_c_np[~act_mask])))
    assert ema_act_diff == 0.0, f"Compacted actor_ema diverged on active hero rows: {ema_act_diff}"
    assert ema_inact_max == 0.0, f"Compacted actor_ema non-zero on inactive rows: {ema_inact_max}"
    for out_i in (1, 2, 3, 4, 5, 7, 8):
        d_o = float(
            jnp.max(
                jnp.abs(sw_ema_c[out_i].astype(jnp.float32) - sw_ema_f[out_i].astype(jnp.float32))
            )
        )
        assert d_o == 0.0, f"Compacted sweep output {out_i} differed from full: {d_o}"
    # Verify safe overflow fallback returns None when active count exceeds bucket capacity
    ovf_pair = _build_ema_compact_indices(
        np.full((n_grp, B_micro), 4, dtype=np.int32),
        np.ones((n_grp, B_micro), dtype=np.bool_),
        n_grp,
        tr_ema._ema_compact_groups,
        B_micro,
    )
    assert ovf_pair is None, "Overflow active count must fall back cleanly to None!"
    tr_ema.close()

    # 11e. Offline TPU v6e 14m tier2 StableHLO proof: 28-iter critic, 24-iter EMA, 0 u32->u16/bf16 bitcasts, {3,2,1,0} layout!
    a_14 = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_14 = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    rl_14 = V72RlConfig(
        gens=2560,
        batch_per_cohort=512,
        num_cohorts=2,
        horizon=64,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=4,
        critic_replay_passes=3,
        frozen_league_frac=0.25,
        tv_critic_slots=4,
        tv_critic_cap=16384,
        tv_batch_size=2048,
        tv_min_fill=2048,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
        kl_ema_beta=0.04,
        kl_ema_forward=True,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2")
    tr_14 = Hydra3TpuTrainer(
        a_14,
        q_14,
        rl_14,
        pack_steps=4,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        auto_warmup_compile=False,
    )
    assert (
        tr_14._can_compact_crit_78 and tr_14._crit_n_grp_total == 28 and tr_14._crit_n_grp_mb == 28
    )
    assert tr_14._replay_ring.groups_per_gen == 28 and tr_14._ema_compact_groups == 24

    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )

    def _s(sh: tuple[int, ...], dt: object) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(sh, jnp.dtype(dt))

    def _ts(tree: object) -> object:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    M_p = 2048

    def _align128(n: int) -> int:
        return ((n + 127) // 128) * 128

    cur_w = 0
    raw_slices: dict[str, tuple[int, int] | int] = {}
    for k_nm, n_w in (
        ("tok_pub_pad128_u16", M_p * 39 * 64),
        ("priv_extra_u16", M_p * 39 * 8),
        ("events_u32", M_p * 72),
        ("event_lens", M_p),
        ("desc_bk", M_p * 32 * 4),
        ("legal_counts", M_p),
        ("b1_cd1_u8", M_p * 37),
        ("b2_wait_u32", M_p * 6),
        ("b2_danger_u32", M_p * 6),
        ("actor_seat", M_p),
    ):
        raw_slices[k_nm] = (cur_w, cur_w + _align128(n_w))
        cur_w += _align128(n_w)
    raw_slices["total_words"] = cur_w

    can_sp, _, _, _, _, s_tail = _flat_raw_k_split_bounds(raw_slices, M_p)
    assert can_sp
    pack_flat_fn = tr_14._get_stack_and_pack_raw_groups_flat_fn(
        raw_slices, use_both_lp=True, split_bf16=True
    )
    with jax.sharding.use_abstract_mesh(mesh):
        hlo_pk = jax_export.export(pack_flat_fn, platforms=("tpu",))(
            tuple(_s((s_tail * 2,), jnp.bfloat16) for _ in range(32)),
            tuple(_s((_flat_total_words(raw_slices) - s_tail,), jnp.uint32) for _ in range(32)),
            _s((32, M_p), jnp.int32),
            tuple(_s((tr_14._b_hero + tr_14._b_opp, 32), jnp.float32) for _ in range(128)),
            _s((128, 512), jnp.int32),
            _s((32, M_p), jnp.bool_),
        ).mlir_module()
    bc_lines = [ln for ln in hlo_pk.splitlines() if "bitcast_convert" in ln]
    assert not any("ui16" in ln or "bf16" in ln for ln in bc_lines), (
        "u32->u16/bf16 bitcast remained in flat pack!"
    )
    pk_hdr = next(ln for ln in hlo_pk.splitlines() if "func.func public @main" in ln)
    assert 'mhlo.layout_mode = "{3,2,1,0:T(8,128)(2,1)}"' in pk_hdr

    qp_14 = init_model_params(q_14, seed=1142)
    opt_q14 = init_opt_state(qp_14, q_14)
    crit_112_s = CriticReplayGroup(
        tok_pub_bf16=_s((4 * 28, M_p, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((4 * 28, M_p, 39, 16), jnp.bfloat16),
        events_u32=_s((4 * 28, M_p, 72), jnp.uint32),
        event_lens=_s((4 * 28, M_p), jnp.int32),
        chosen_desc_i8=_s((4 * 28, M_p, 16), jnp.int8),
        returns=_s((4 * 28, M_p), jnp.float32),
        rank4_soft_tgt=_s((4 * 28, M_p, 4, 4), jnp.float32),
        hlgauss_tgt=_s((4 * 28, M_p), jnp.float32),
        hlgauss_mask=_s((4 * 28, M_p), jnp.float32),
    )
    tv_14_s = (
        _s((16384, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        _s((16384, 39, 16), jnp.bfloat16),
        _s((16384, 72), jnp.uint32),
        _s((16384,), jnp.int32),
        _s((16384, 16), jnp.int8),
        _s((16384,), jnp.float32),
        _s((16384, 4, 4), jnp.float32),
    )
    rk_s = jax.eval_shape(jax.random.key, 0)
    with jax.sharding.use_abstract_mesh(mesh):
        hlo_cr = jax_export.export(tr_14._critic_mb_step, platforms=("tpu",))(
            _ts(qp_14),
            _ts(opt_q14),
            crit_112_s,
            _s((28,), jnp.int32),
            _s((), jnp.float32),
            tv_14_s,
            _s((), jnp.int32),
            _s((), jnp.bool_),
            rk_s,
            _s((), jnp.int32),
            _s((), jnp.float32),
            None,
            _s((), jnp.bool_),
        ).mlir_module()
    assert (
        "dense<28> : tensor<i32>" in hlo_cr
        and f"tensor<112x2048x39x{PUBLIC_WIRE_WIDTH}xbf16>" in hlo_cr
    )
    assert '"stablehlo.scatter"' not in hlo_cr
    tr_14.close()

    print(
        f"[PASS] 11. TPU Perfmax Hits #2/#5/#6/#7: 7/8 crit_slab (grad_diff={g_act_diff:.2e}, full={g_full_diff:.2e}, 0.0 leak), "
        f"batched vgrp (diff={vgrp_diff:.2e}), typed PRNGKey bit-exact, 24-chunk EMA (diff={ema_act_diff:.2e}), "
        f"14m TPU HLO (28-iter critic, 0 u32->u16 bitcast, {{3,2,1,0}}) [{time.perf_counter() - t0:.2f}s]"
    )


def test_12_prelaunch_resume_wd_crn_alerts_and_cli() -> None:
    """Fast CPU unit tests for P0-05/06/09/11/14 & P1-01/12/13/16b/17/29 pre-launch fixes."""
    import importlib.util
    import json
    import tempfile

    t0 = time.perf_counter()
    script_path = _REPO_ROOT / "hydra3_tpu" / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_unit", str(script_path))
    assert spec is not None and spec.loader is not None
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)

    # 1. P1-12: param_allows_wd 4-key CUDA parity exemption + scratch init row-L2 w_sb1/2 + eff_depth
    for exempt_k in (
        "critic.pma_seeds",
        "scorer.null_prim",
        "scorer.null_seat",
        "scorer.edit_red_emb",
    ):
        assert param_allows_wd(exempt_k) is False, f"{exempt_k} must be WD-exempt!"
    assert param_allows_wd("scorer.w_out") is True
    assert param_allows_wd("layers.0.w_qgkv") is True

    cfg_14 = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    p14 = init_model_params(cfg_14, seed=701)
    for sb_k in ("critic.w_sb1", "critic.w_sb2"):
        row_norms = np.linalg.norm(np.asarray(p14[sb_k], dtype=np.float64), axis=-1)
        assert float(np.max(np.abs(row_norms - 1.0))) < 1e-4, (
            f"{sb_k} not row-L2 normalized at init!"
        )
    cfg_rec = V72ModelConfig.from_preset("14m_rec", is_priv_qcritic=False)
    p_rec = init_model_params(cfg_rec, seed=702)
    # 14m_rec has depth=6, eff_depth=9 -> w_o std = 1 / sqrt(2 * 9 * 384) ~= 0.01203 (vs depth=6 0.01473)
    wo_std = float(np.std(np.asarray(p_rec["layers.0.w_o"], dtype=np.float64)))
    exp_std = 1.0 / math.sqrt(2.0 * cfg_rec.eff_depth * cfg_rec.width)
    assert abs(wo_std - exp_std) / exp_std < 0.05, (
        f"14m_rec w_o std={wo_std} vs eff_depth {exp_std}"
    )

    # 2. P0-06: rank4_soft_ce_loss exact active-mask normalization (100% vs 7/8 vs 1/4)
    from hydra3_tpu.rl_loss import rank4_soft_ce_loss

    logits_r = jnp.tile(jnp.array([[[0.5, -0.2, 0.1, -0.4]]] * 4, dtype=jnp.float32), (8, 1, 1))
    tgt_r = jnp.tile(jnp.array([[[1.0, 0.0, 0.0, 0.0]]] * 4, dtype=jnp.float32), (8, 1, 1))
    loss_full = float(rank4_soft_ce_loss(logits_r, tgt_r))
    tgt_78 = tgt_r.at[0].set(0.0)
    tgt_14 = tgt_r.at[2:].set(0.0)
    assert abs(float(rank4_soft_ce_loss(logits_r, tgt_78)) - loss_full) < 1e-6
    assert abs(float(rank4_soft_ce_loss(logits_r, tgt_14)) - loss_full) < 1e-6
    assert float(rank4_soft_ce_loss(logits_r, jnp.zeros_like(tgt_r))) == 0.0

    # 3. P0-05 & P1-13/P1-15: CLI VR-1 individual boolean flags + alpha_q_warmup_gens=40 + clean_adamw
    assert V72RlConfig().alpha_q_warmup_gens == 40
    cfg_ca = V72RlConfig(opt_mode="clean_adamw")
    assert cfg_ca.opt_mode == "adamw" and cfg_ca.use_muon is False
    assert cfg_ca.cautious_adam_mask is False and cfg_ca.cautious_wd is False
    assert resolve_opt_mode(cfg_ca) == "adamw"
    cfg_caut = V72RlConfig(opt_mode="cautious_adamw")
    assert (
        cfg_caut.use_muon is False
        and cfg_caut.cautious_adam_mask is True
        and cfg_caut.cautious_wd is True
    )
    cfg_caut_no_wd = V72RlConfig(opt_mode="cautious_adamw", cautious_wd=False)
    assert (
        cfg_caut_no_wd.use_muon is False
        and cfg_caut_no_wd.cautious_adam_mask is True
        and cfg_caut_no_wd.cautious_wd is False
    )

    old_argv = sys.argv
    try:
        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/unused_tables",
            "--out-dir",
            "/tmp/unused_out",
            "--opt-mode",
            "clean_adamw",
            "--live-vpi",
            "--no-unify-trunc-head",
            "--adaptive-dr-cstar",
            "--no-fix-qmse-jacobian",
        ]
        pa = tmod.parse_args()
        assert pa.opt_mode == "adamw" and pa.alpha_q_warmup_gens == 40
        assert pa.live_vpi is True and pa.unify_trunc_head is False
        assert pa.adaptive_dr_cstar is True and pa.fix_qmse_jacobian is False
        assert pa.tv_c_train == 0.0012
        # Override one flag OFF inside --wave9-vr-pack
        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/unused_tables",
            "--out-dir",
            "/tmp/unused_out",
            "--wave9-vr-pack",
            "--no-live-vpi",
        ]
        pa2 = tmod.parse_args()
        assert (
            pa2.live_vpi is False
            and pa2.adaptive_dr_cstar is True
            and pa2.fix_qmse_jacobian is True
        )
    finally:
        sys.argv = old_argv

    # 4. P0-09: _check_alerts() calibration (no false RED on approx_kl=0.06, 1-gen gn=60, scratch hlgauss, tv_unif_n<128)
    m_ok = {
        "gen": 60.0,
        "from_scratch": True,
        "actor_stepped": 1.0,
        "actor/entropy": 1.4,
        "actor/approx_kl": 0.06,
        "kl_ema": 0.12,
        "actor_grad_norm": 60.0,
        "critic_grad_norm": 5.0,
        "adv_std": 0.15,
        "critic/v_hlg_ce": 1.2431,
        "tv_unif/tv_q_rk4_ce": 1.60,
        "tv_unif_n": 32.0,
        "dealin_per_kyoku": 0.60,
        "kyokus_done": 100.0,
    }
    al_ok = tmod._check_alerts(m_ok, [])
    red_rules = [a["rule"] for a in al_ok if a["level"] == "RED"]
    assert not red_rules, f"Unexpected false RED alerts: {al_ok}"
    # 2 consecutive gens with grad_norm > 50 triggers RED; approx_kl > 0.50 triggers RED
    al_2 = tmod._check_alerts({**m_ok, "gen": 61.0, "actor/approx_kl": 0.55}, [m_ok])
    red2 = {a["rule"] for a in al_2 if a["level"] == "RED"}
    assert "grad_norm_explode" in red2 and "approx_kl_explode" in red2
    # adv_std=0 when actor_stepped=0 must NOT fire RED
    al_wu = tmod._check_alerts(
        {"gen": 35.0, "actor_stepped": 0.0, "adv_std": 0.0},
        [
            {"gen": 33.0, "actor_stepped": 0.0, "adv_std": 0.0},
            {"gen": 34.0, "actor_stepped": 0.0, "adv_std": 0.0},
        ],
    )
    assert not any(a["rule"] == "adv_std_collapse_or_explode" for a in al_wu)

    # 5. P0-11, P0-14, P1-17: Atomic resume_bundle staging, immutable eval_ref, fail-closed SHA-256
    tiny_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=1, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    ap0 = init_model_params(tiny_cfg, seed=801)
    ap1 = init_model_params(tiny_cfg, seed=802)
    aopt0 = init_opt_state(ap0, tiny_cfg, use_muon=False)
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    tv_r = TerminalVerifiedRing(1, 8, u4_np, capacity=16, unif_eval_cap=16, seed=803)
    with tempfile.TemporaryDirectory(prefix="hydra3_resume_unit_") as td:
        out_d = Path(td)
        b_d = out_d / "resume_bundle"
        b_d.mkdir(parents=True, exist_ok=True)
        # Persist Gen-0 immutable eval_ref.safetensors
        ref_p = b_d / "eval_ref.safetensors"
        save_safetensors_numpy(
            ref_p,
            params_to_numpy_f32(ap0),
            metadata={"ema_kind": "eval_ref", "gen": "0"},
            privq_factorization_a=True,
        )
        assert load_safetensors_metadata(ref_p)["privq_factorization_a"] == "true"

        st_tv = out_d / "tv_tmp.npz"
        tv_r.save_state_npz(st_tv)
        hashes = tmod.save_resume_bundle_atomic(
            out_dir=out_d,
            bundle_dir=b_d,
            model_blobs=[
                (
                    "actor.latest.safetensors",
                    params_to_numpy_f32(ap1),
                    {"gen": "320", "privq_factorization_a": "true"},
                ),
                (
                    "actor.ema.safetensors",
                    params_to_numpy_f32(ap1),
                    {"gen": "320", "privq_factorization_a": "true"},
                ),
            ],
            opt_blobs=[("actor_opt.safetensors", opt_state_to_numpy(aopt0), {"gen": "320"})],
            ts_dict={"gen": 320, "from_scratch": True, "best_s1_pl120": 42.0},
            meta_dict={"gen": 320, "from_scratch": True, "privq_factorization_a": True},
            tv_ring_staged_path=st_tv,
            eval_ref_src=ref_p,
        )
        assert not (out_d / "resume_bundle.tmp").exists()
        assert (b_d / "CURRENT").read_text(encoding="utf-8").strip() == "320"
        assert "eval_ref.safetensors" in hashes and "tv_ring_state.npz" in hashes
        assert "actor_opt.safetensors" in hashes

        # Verify immutable eval_ref matches Gen-0 ap0 (NOT trained ap1!)
        loaded_info = tmod.load_and_verify_resume_bundle(out_d)
        assert loaded_info["gen"] == 320 and loaded_info["from_scratch"] is True
        ref_loaded = load_safetensors_params(
            loaded_info["verified_paths"]["eval_ref.safetensors"], tiny_cfg
        )
        for k in ap0:
            assert float(jnp.max(jnp.abs(ref_loaded[k] - ap0[k]))) == 0.0

        # Fail-closed P0-14: missing ANY manifest file MUST raise FileNotFoundError
        (b_d / "actor_opt.safetensors").unlink()
        try:
            tmod.load_and_verify_resume_bundle(out_d)
            raise AssertionError("Expected FileNotFoundError on missing actor_opt.safetensors!")
        except FileNotFoundError:
            pass

        # Re-save cleanly, then test corrupted SHA-256 -> RuntimeError
        tmod.save_resume_bundle_atomic(
            out_dir=out_d,
            bundle_dir=b_d,
            model_blobs=[("actor.latest.safetensors", params_to_numpy_f32(ap1), {"gen": "321"})],
            opt_blobs=[("actor_opt.safetensors", opt_state_to_numpy(aopt0), {"gen": "321"})],
            ts_dict={"gen": 321, "from_scratch": True},
            meta_dict={"gen": 321, "from_scratch": True},
            tv_ring_staged_path=st_tv,
            eval_ref_src=b_d / "eval_ref.safetensors",
        )
        bad_bytes = bytearray((b_d / "tv_ring_state.npz").read_bytes())
        bad_bytes[0] ^= 0xFF
        (b_d / "tv_ring_state.npz").write_bytes(bytes(bad_bytes))
        try:
            tmod.load_and_verify_resume_bundle(out_d)
            raise AssertionError("Expected RuntimeError on corrupted tv_ring_state.npz SHA-256!")
        except RuntimeError:
            pass

        # Mismatched trainer_state["gen"] != checkpoint_meta["gen"] MUST raise RuntimeError
        ts_p = b_d / "trainer_state.json"
        ts_obj = json.loads(ts_p.read_text(encoding="utf-8"))
        ts_obj["gen"] = 999
        ts_p.write_text(json.dumps(ts_obj), encoding="utf-8")
        try:
            tmod.load_and_verify_resume_bundle(out_d)
            raise AssertionError("Expected RuntimeError on trainer_state/meta gen mismatch!")
        except RuntimeError:
            pass

    # 6. P1-01: crn_group=1 no-op & crn_key=-1 (1v3 quad) disable
    adv_t = jnp.ones((4, 8), dtype=jnp.float32)
    ck_neg = jnp.full((4, 8), -1, dtype=jnp.int32)
    act_t = jnp.ones((4, 8), dtype=jnp.bool_)
    adv_1, b1, m1 = apply_crn_group_loo(adv_t, ck_neg, act_t, crn_group=1)
    assert float(jnp.max(jnp.abs(adv_1 - adv_t))) == 0.0 and float(b1) == 0.0 and float(m1) == 0.0
    adv_neg, _, m_neg = apply_crn_group_loo(adv_t, ck_neg, act_t, crn_group=4)
    assert float(jnp.max(jnp.abs(adv_neg - adv_t))) == 0.0 and float(m_neg) == 0.0

    print(
        f"[PASS] 12. Pre-Launch Gate Unit Tests (WD 4-key, row-L2 init, eff_depth, rank4 active-norm, "
        f"CLI VR-1/clean_adamw, alerts, atomic resume/fail-closed SHA/eval_ref, CRN-1v3) [{time.perf_counter() - t0:.2f}s]"
    )


def test_13_v721_bucket1_tpu_core() -> None:
    """Fast unit tests for Hydra 7.2.1 Bucket-1 TPU Core locks."""
    import importlib.util

    from hydra3_tpu.kernels.backbone_vert_train import _allow_dual_512, _resolve_tiling
    from hydra3_tpu.kernels.event_gru_vmem import _choose_fused_bt
    from hydra3_tpu.rl_loss import (
        _conditional_riichi_dama_fkl_dense,
        _conditional_riichi_dama_fkl_ragged,
        bce_with_logits_mean,
        compute_semimdp_gae,
        compute_vr2_trace_and_gram,
    )
    from hydra3_tpu.vgrp_h3grp2 import h3grp2_plackett_luce_probs24

    t0 = time.perf_counter()

    # 13a. 21m (W=512) Pallas VMEM unlocks
    assert _choose_fused_bt(256, 512, fp32_matmul=False) == (256, 256)
    assert _choose_fused_bt(192, 512, fp32_matmul=False) == (256, 256)
    assert _choose_fused_bt(256, 640, fp32_matmul=False) == (128, 256)
    old_libtpu = os.environ.get("LIBTPU_INIT_ARGS")
    try:
        os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=98304"
        assert _allow_dual_512(384) and _allow_dual_512(512) and (not _allow_dual_512(640))
        assert _resolve_tiling(16, W=512)[0] is True
        os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=73728"
        assert _allow_dual_512(384) and (not _allow_dual_512(512))
        assert _resolve_tiling(16, W=512)[0] is False
    finally:
        if old_libtpu is None:
            os.environ.pop("LIBTPU_INIT_ARGS", None)
        else:
            os.environ["LIBTPU_INIT_ARGS"] = old_libtpu

    # 13b. VC-PPO Decoupled-GAE (gae_c untruncated lam_critic=1.0, exact Ch20=1.0, exact VR-2 cancellation)
    T_g, B_g = 6, 2
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    seat = jnp.zeros((T_g, B_g), dtype=jnp.int32)
    # Kyoku 0: t=0,1,2 (kyoku_done at t=2); Kyoku 1: t=3,4,5 (term_done at t=5)
    td = jnp.zeros((T_g, B_g), dtype=jnp.bool_).at[5, :].set(True)
    kd = jnp.zeros((T_g, B_g), dtype=jnp.bool_).at[2, :].set(True).at[5, :].set(True)
    trk = jnp.broadcast_to(jnp.array([0, 1, 2, 3], dtype=jnp.int32), (T_g, B_g, 4))
    rew = jnp.zeros((T_g, B_g, 4), dtype=jnp.float32).at[5, :, 0].set(1.0)
    ds = jnp.zeros((T_g, B_g, 4), dtype=jnp.float32)
    v_exp = jnp.array([[0.1, 0.2], [0.15, 0.25], [0.2, 0.3], [0.35, 0.4], [0.5, 0.6], [0.7, 0.8]])
    q_ch = v_exp + 0.05
    boot_rp = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B_g, 4, 4))

    gae_none = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew,
        ds4_pts=ds,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=None,
    )
    gae_c1 = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew,
        ds4_pts=ds,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=jnp.float32(0.98),
    )
    gae_c50 = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew,
        ds4_pts=ds,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=jnp.float32(0.50),
    )
    # c_inter=1.0 matches legacy bit-for-bit; critic returns & rp are 100% invariant to gae_lam_inter!
    assert float(jnp.max(jnp.abs(gae_none.adv_td - gae_c1.adv_td))) < 1e-6
    assert float(jnp.max(jnp.abs(gae_none.returns - gae_c50.returns))) == 0.0
    assert float(jnp.max(jnp.abs(gae_none.rank4_soft_tgt - gae_c50.rank4_soft_tgt))) == 0.0
    # Kyoku 1 (t=3..5) actor adv is unchanged; Kyoku 0 (t=0..2) is shrunk across the t=2 boundary!
    assert float(jnp.max(jnp.abs(gae_none.adv_td[3:] - gae_c50.adv_td[3:]))) == 0.0
    assert float(jnp.max(jnp.abs(gae_none.adv_td[:3] - gae_c50.adv_td[:3]))) > 1e-3

    # Exact VR-2 Ch-20 == 1.0 AND exact cancellation of a +eps future-kyoku shock under c_inter = 0.50/0.98!
    eps_shock = jnp.float32(0.40)
    rew_shock = rew.at[4, 0, 0].add(eps_shock)
    gae_shock = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew_shock,
        ds4_pts=ds,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=jnp.float32(0.50),
    )
    delta_ch = jnp.zeros((T_g, B_g, 4, 21), dtype=jnp.float32)
    delta_ch = delta_ch.at[4, 0, 0, 0].set(-eps_shock)  # cancels shock at t=4 across t=2 boundary
    delta_ch = delta_ch.at[2, 1, 0, 20].set(0.75)  # Ch 20 opening-deal CV stamped at kd_only (t=2)
    w_lag = jnp.zeros((21,), dtype=jnp.float32).at[0].set(1.0).at[20].set(1.0)
    lc_g = jnp.full((T_g, B_g), 2, dtype=jnp.int32)
    desc_g = jnp.zeros((T_g, B_g, 32, 16), dtype=jnp.int8)
    old_g = jnp.full((T_g, B_g, 32), -1e30, dtype=jnp.float32).at[:, :, :2].set(math.log(0.5))
    q_g = jnp.zeros((T_g, B_g, 32), dtype=jnp.float32)
    ch_g = jnp.zeros((T_g, B_g), dtype=jnp.int32)
    adv_vr2_shock, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=gae_shock.adv_td,
        actor_seat_tb=seat,
        term_done_tb=td,
        kyoku_done_tb=kd,
        delta_ch_tb=delta_ch,
        w_lag=w_lag,
        hero_tb=jnp.ones((T_g, B_g), dtype=jnp.bool_),
        legal_counts_tb=lc_g,
        desc_bk_tb=desc_g,
        old_lp_tb=old_g,
        q_priv_tb=q_g,
        ch_local_tb=ch_g,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=jnp.float32(0.50),
        dr_control_variate=False,
    )
    # Lane 0: shock at t=4 is canceled to < 1e-6 at EVERY step t=0..4 (across the kd_only boundary)!
    cancel_err = float(jnp.max(jnp.abs(adv_vr2_shock[:5, 0] - gae_c50.adv_td[:5, 0])))
    assert cancel_err < 1e-6, f"Decoupled-GAE VR-2 cancellation error: {cancel_err}"
    # Lane 1: Ch 20 stamped at t=2 enters t=2 at exact 1.0 (+0.75, NOT c_inter * 0.75)!
    ch20_t2 = float(adv_vr2_shock[2, 1] - gae_c50.adv_td[2, 1])
    assert abs(ch20_t2 - 0.75) < 1e-6, f"VR-2 Ch 20 attenuated at kd_only: {ch20_t2}"

    # 13c. Conditional log-space binary Tenpai-Dama-vs-Riichi FKL (exact 0.0 grad on junk folds & wins)
    desc_rd = np.full((4, 32, 16), -1, dtype=np.int8)
    lc_rd = np.array([4, 5, 3, 2], dtype=np.int32)
    # State 0 (active): slot 0 Riichi(face=5), slot 1 Dama(face=5), slot 2 JunkFold(face=12), slot 3 Ankan
    desc_rd[0, 0, [1, 3, 6]] = [3, 5, 1]
    desc_rd[0, 1, [1, 3, 6]] = [1, 5, 0]
    desc_rd[0, 2, [1, 3, 6]] = [1, 12, 0]
    desc_rd[0, 3, [1, 3, 6]] = [7, 20, 0]
    # State 1 (has_win=True): same + Tsumo at slot 4
    desc_rd[1, :4] = desc_rd[0, :4]
    desc_rd[1, 4, [1, 3, 6]] = [10, 5, 0]
    # State 2 (no Riichi): discards only
    desc_rd[2, 0, [1, 3, 6]] = [1, 5, 0]
    desc_rd[2, 1, [1, 3, 6]] = [2, 6, 0]
    desc_rd[2, 2, [1, 3, 6]] = [1, 12, 0]
    # State 3 (Riichi on face=5, discard only on face=12 => S_D empty)
    desc_rd[3, 0, [1, 3, 6]] = [3, 5, 1]
    desc_rd[3, 1, [1, 3, 6]] = [1, 12, 0]

    z_rd = (
        jnp.zeros((4, 32), dtype=jnp.float32).at[0, 0].set(3.0).at[0, 1].set(-1.0).at[0, 2].set(0.5)
    )
    valid_rd = jnp.arange(32, dtype=jnp.int32)[None, :] < jnp.asarray(lc_rd)[:, None]
    desc_rd_j = jnp.asarray(desc_rd)
    kind_rd = desc_rd_j[:, :, 1].astype(jnp.int32)
    face_rd = desc_rd_j[:, :, 3].astype(jnp.int32)
    decl_rd = desc_rd_j[:, :, 6].astype(jnp.int32)
    has_win_rd = jnp.any(valid_rd & ((kind_rd == 9) | (kind_rd == 10)), axis=-1)

    def _rd_sum(z_in):
        loss_b, _ = _conditional_riichi_dama_fkl_dense(
            z_in, valid_rd, kind_rd, face_rd, decl_rd, has_win_rd, 0.25
        )
        return jnp.sum(loss_b)

    loss_rd_b, act_rd_b = _conditional_riichi_dama_fkl_dense(
        z_rd, valid_rd, kind_rd, face_rd, decl_rd, has_win_rd, 0.25
    )
    g_rd = jax.grad(_rd_sum)(z_rd)
    assert bool(act_rd_b[0]) and (not bool(jnp.any(act_rd_b[1:])))
    assert float(loss_rd_b[0]) > 0.0 and float(jnp.max(jnp.abs(loss_rd_b[1:]))) == 0.0
    assert float(g_rd[0, 1]) < 0.0 and float(g_rd[0, 0]) > 0.0
    assert abs(float(g_rd[0, 0] + g_rd[0, 1])) < 1e-6
    assert float(g_rd[0, 2]) == 0.0 and float(g_rd[0, 3]) == 0.0  # junk fold & Ankan exact 0.0!
    assert float(jnp.max(jnp.abs(g_rd[1:]))) == 0.0  # has_win / empty S_R / empty S_D exact 0.0!

    # Dense vs ragged parity
    g_rag_list, desc_rag_list, z_rag_list = [], [], []
    for bi in range(4):
        for ki in range(int(lc_rd[bi])):
            g_rag_list.append(bi)
            desc_rag_list.append(desc_rd[bi, ki])
            z_rag_list.append(float(z_rd[bi, ki]))
    g_rag = jnp.asarray(g_rag_list, dtype=jnp.int32)
    loss_rag_b, act_rag_b = _conditional_riichi_dama_fkl_ragged(
        jnp.asarray(z_rag_list, dtype=jnp.float32),
        jnp.ones((len(g_rag_list),), dtype=jnp.bool_),
        g_rag,
        g_rag,
        jnp.asarray(np.stack(desc_rag_list, axis=0), dtype=jnp.int8),
        has_win_rd,
        4,
        0.25,
    )
    assert bool(jnp.array_equal(act_rd_b, act_rag_b))
    assert float(jnp.max(jnp.abs(loss_rd_b - loss_rag_b))) < 1e-6

    # 13d. b2_pos_weight (exact 4.0x positive grad, 1.0x negative grad, extreme-logit finite)
    x_b2 = jnp.array([[[0.5, -0.5, 50.0, -50.0]]], dtype=jnp.float32)
    y_b2 = jnp.array([[[1.0, 0.0, 1.0, 0.0]]], dtype=jnp.float32)
    g_b2_1 = jax.grad(lambda z: bce_with_logits_mean(z, y_b2, pos_weight=1.0))(x_b2)
    g_b2_4 = jax.grad(lambda z: bce_with_logits_mean(z, y_b2, pos_weight=4.0))(x_b2)
    assert bool(jnp.all(jnp.isfinite(g_b2_4)))
    assert abs(float(g_b2_4[0, 0, 0]) - 4.0 * float(g_b2_1[0, 0, 0])) < 1e-6
    assert abs(float(g_b2_4[0, 0, 1]) - float(g_b2_1[0, 0, 1])) < 1e-6

    # 13e. pion_start_gen handoff (Clean AdamW -> zeroed muon_m + 20g ramp) & event_gru_dw_lr_mult=5.0
    tiny_a = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=1, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    p0 = init_model_params(tiny_a, seed=901)
    rng = np.random.default_rng(902)
    g0 = {k: jnp.asarray(rng.normal(0.0, 0.02, v.shape).astype(np.float32)) for k, v in p0.items()}
    rl_pw = V72RlConfig(
        opt_mode="pion",
        pion_start_gen=256,
        event_gru_dw_lr_mult=5.0,
        muon_bf16_ns=False,
        muon_wd=0.0,
        region_b_wd=0.0,
    )
    opt_pw = init_opt_state(p0, tiny_a, use_muon=True, opt_mode="pion", pion_warmup_adam=True)
    # Seed non-zero muon_m to verify gen == pion_start_gen + 1 cleanly zeroes it!
    opt_pw = opt_pw._replace(muon_m={k: jnp.full_like(v, 9.0) for k, v in opt_pw.muon_m.items()})
    p_w10, opt_w10, om_w10 = optimizer_step(
        p0, g0, opt_pw, tiny_a, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_pw, gen=10
    )
    assert not bool(om_w10.nonfinite)
    # During warmup (gen <= 256): muon_m untouched, event_gru.dw1_w moved ~5x vs 1x reference
    assert float(jnp.max(jnp.abs(opt_w10.muon_m["layers.0.w_down"] - 9.0))) == 0.0
    rl_pw_1x = V72RlConfig(
        opt_mode="pion",
        pion_start_gen=256,
        event_gru_dw_lr_mult=1.0,
        muon_bf16_ns=False,
        muon_wd=0.0,
        region_b_wd=0.0,
    )
    p_w10_1x, _, _ = optimizer_step(
        p0, g0, opt_pw, tiny_a, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_pw_1x, gen=10
    )
    dw_ratio = float(
        jnp.linalg.norm(p_w10["event_gru.dw1_w"] - p0["event_gru.dw1_w"])
        / jnp.maximum(jnp.linalg.norm(p_w10_1x["event_gru.dw1_w"] - p0["event_gru.dw1_w"]), 1e-12)
    )
    assert abs(dw_ratio - 5.0) < 1e-5, f"event_gru.dw1_w LR mult expected 5.0, got {dw_ratio}"
    # At gen=257 (handoff): muon_m zeroed before update (not 0.95*9.0!) and Region-A uses 1/20 ramp
    p_257, opt_257, _ = optimizer_step(
        p0, g0, opt_w10, tiny_a, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_pw, gen=257
    )
    assert float(jnp.max(jnp.abs(opt_257.muon_m["layers.0.w_down"]))) < 0.5, (
        "muon_m was not zeroed at gen == pion_start_gen + 1!"
    )
    opt_zero_m = opt_w10._replace(muon_m={k: jnp.zeros_like(v) for k, v in opt_w10.muon_m.items()})
    p_276, _, _ = optimizer_step(
        p0, g0, opt_zero_m, tiny_a, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_pw, gen=276
    )
    ramp_ratio = float(
        jnp.linalg.norm(p_257["layers.0.w_down"] - p0["layers.0.w_down"])
        / jnp.maximum(jnp.linalg.norm(p_276["layers.0.w_down"] - p0["layers.0.w_down"]), 1e-12)
    )
    assert abs(ramp_ratio - (1.0 / 20.0)) < 1e-4, f"20-gen Pion ramp mismatch: {ramp_ratio}"

    # 13f. Soft-Hyperball snapshotted R_l non-drift + hyperball_start_gen + opt_state round-trip
    rl_hb = V72RlConfig(
        opt_mode="pion",
        enable_hyperball=True,
        hyperball_start_gen=2,
        hyperball_muon_lr_ratio=4.2,
        muon_wd=0.20,
        muon_bf16_ns=False,
    )
    opt_hb = init_opt_state(p0, tiny_a, use_muon=True, enable_hyperball=True, opt_mode="pion")
    assert opt_hb.hyperball_r is not None
    # Before hyperball_start_gen (gen=1,2): hyperball_r remains 0.0 (never locks Gen-0 radii!)
    p_hb, opt_hb, _ = optimizer_step(
        p0, g0, opt_hb, tiny_a, lr=jnp.float32(5e-3), region_b_wd=0.01, rl_cfg=rl_hb, gen=2
    )
    assert opt_hb.hyperball_r is not None
    assert float(jnp.max(jnp.abs(opt_hb.hyperball_r["layers.0.w_down"]))) == 0.0
    # First active Hyperball gen (gen=3): captures exact post-gen-2 radius R_snap and locks forever!
    r_pre_snap = float(jnp.linalg.norm(p_hb["layers.0.w_down"]))
    p_hb, opt_hb, _ = optimizer_step(
        p_hb, g0, opt_hb, tiny_a, lr=jnp.float32(5e-3), region_b_wd=0.01, rl_cfg=rl_hb, gen=3
    )
    assert opt_hb.hyperball_r is not None
    r_snap = float(opt_hb.hyperball_r["layers.0.w_down"][0])
    assert abs(r_snap - r_pre_snap) < 1e-5
    for g_step in range(4, 14):
        p_hb, opt_hb, _ = optimizer_step(
            p_hb,
            g0,
            opt_hb,
            tiny_a,
            lr=jnp.float32(5e-3),
            region_b_wd=0.01,
            rl_cfg=rl_hb,
            gen=g_step,
        )
    assert opt_hb.hyperball_r is not None
    assert float(opt_hb.hyperball_r["layers.0.w_down"][0]) == r_snap, "Snapshotted R_l drifted!"
    r_after = float(jnp.linalg.norm(p_hb["layers.0.w_down"]))
    assert abs(r_after - r_snap) / max(r_snap, 1e-8) < 1e-5, (
        f"Weight norm drifted: {r_after} vs {r_snap}"
    )
    with tempfile.TemporaryDirectory() as td:
        p_ohb = Path(td) / "opt_hb.safetensors"
        save_opt_state_safetensors(p_ohb, opt_hb)
        opt_hb_rt = load_opt_state_safetensors(
            p_ohb, p_hb, tiny_a, use_muon=True, enable_hyperball=True, opt_mode="pion"
        )
        assert opt_hb_rt.hyperball_r is not None
        assert float(opt_hb_rt.hyperball_r["layers.0.w_down"][0]) == r_snap

    # 13g. Stage-Relative WSD clock (P2-08) + lam_inter / kl_ema anneal + West Plackett-Luce + cb TV + CLI
    rl_wsd = V72RlConfig(
        gens=3840,
        stage_start_gen=2560,
        stage_target_gens=1280,
        schedule_mode="wsd",
        wsd_stable_frac=0.82,
        critic_warmup_gens=0,
        lr_warmup_gens=20,
        actor_lr=1.0e-4,
        lr_min_ratio=0.10,
        gae_lambda=0.98,
        gae_lam_inter_start=0.98,
        gae_lam_inter_end=0.50,
        gae_lam_inter_anneal_gens=320,
        kl_ema_beta=0.02,
        kl_ema_end=0.005,
    )
    sw1 = generation_schedule(2561, rl_wsd)
    sw20 = generation_schedule(2580, rl_wsd)
    sw_st = generation_schedule(2560 + 20 + round(0.82 * 1260), rl_wsd)
    sw_end = generation_schedule(3840, rl_wsd)
    assert abs(float(sw1["actor_lr"]) - 1.0e-4 / 20.0) < 1e-10
    assert abs(float(sw20["actor_lr"]) - 1.0e-4) < 1e-10
    assert abs(float(sw_st["actor_lr"]) - 1.0e-4) < 1e-10
    assert abs(float(sw_end["actor_lr"]) - 1.0e-5) < 1e-10
    assert abs(float(sw1["gae_lam_inter"]) - 0.98) < 1e-6
    assert abs(float(generation_schedule(2560 + 320, rl_wsd)["gae_lam_inter"]) - 0.50) < 1e-6
    assert abs(float(sw1["kl_ema_beta"]) - 0.02) < 1e-6
    assert abs(float(sw_end["kl_ema_beta"]) - 0.005) < 1e-6

    # West rounds (gk=8 vs gk=11) must NOT collapse to identical temperatures in Plackett-Luce fallback
    sc_w = np.array([[28000.0, 26000.0, 24000.0, 22000.0]], dtype=np.float32)
    p_w1 = np.asarray(h3grp2_plackett_luce_probs24(np.array([8]), sc_w))
    p_w4 = np.asarray(h3grp2_plackett_luce_probs24(np.array([11]), sc_w))
    assert float(np.max(np.abs(p_w1 - p_w4))) > 0.01, (
        "West rounds gk=8..11 collapsed to identical PL!"
    )
    ora_pl = H3GrpOracle(None)
    m_w1 = ora_pl.predict_marginals_batch(
        sc_w, np.array([8]), np.array([0]), np.array([0]), np.array([0])
    )
    m_w4 = ora_pl.predict_marginals_batch(
        sc_w, np.array([11]), np.array([0]), np.array([0]), np.array([0])
    )
    assert float(np.max(np.abs(m_w1 - m_w4))) > 0.01

    # TerminalVerifiedRing fallback cb_or_still4th carve-out preserves w_t >= 6.0 on win_legal=True
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    ring_cb = TerminalVerifiedRing(
        1, 4, u4_np, capacity=16, unif_eval_cap=16, seed=903, p_calib=0.0, c_tv=0.17
    )
    # p_train = min(1, 0.17 * 6) = 1.0 on cb_or_still4th=True vs 0.17 * 1 = 0.17 on normal win_legal
    cb_hits = 0
    for _ in range(32):
        idx_cb = ring_cb.select_capture_indices(
            0,
            np.full((4,), 3, dtype=np.int32),
            np.zeros((4,), dtype=np.uint8),
            np.zeros((4,), dtype=np.uint8),
            win_legal=np.ones((4,), dtype=np.bool_),
            cb_or_still4th=np.array([False, True, False, False], dtype=np.bool_),
        )
        if 1 in idx_cb.tolist():
            cb_hits += 1
    assert cb_hits == 32, f"cb_or_still4th fallback carve-out failed: hits={cb_hits}/32"

    # CLI safe v7.2.1 defaults & locked new flags
    script_path = _REPO_ROOT / "hydra3_tpu" / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_v721", str(script_path))
    assert spec is not None and spec.loader is not None
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)
    old_argv = sys.argv
    try:
        sys.argv = ["train_tpu_v72.py", "--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
        pa = tmod.parse_args()
        assert pa.kl_unif_beta == 0.0 and pa.kl_unif_end == 0.0 and pa.kl_old_beta == 0.0
        assert pa.critic_lr_exp == 1.0 and pa.critic_muon_wd == 0.03
        assert pa.critic_replay_passes == 1 and pa.kl_ema_beta == 0.005
        assert pa.schedule_mode == "wsd" and pa.alpha_q_end == 1.0
        assert pa.pion_start_gen == 0 and pa.hyperball_start_gen == 0
        assert abs(pa.hyperball_muon_lr_ratio - 4.2) < 1e-9 and abs(pa.muon_wd - 0.01) < 1e-9
        assert abs(pa.b2_pos_weight - 4.0) < 1e-9 and pa.kl_riichi_dama_beta == 0.0
        assert abs(pa.p_dama_target - 0.25) < 1e-9 and abs(pa.event_gru_dw_lr_mult - 5.0) < 1e-9
        assert abs(pa.wsd_stable_frac - 0.82) < 1e-9 and pa.new_stage is False
    finally:
        sys.argv = old_argv

    print(
        f"[PASS] 13. Hydra 7.2.1 Bucket-1 TPU Core (21m VMEM, Decoupled-GAE VR-2 err={cancel_err:.2e}, "
        f"Riichi-Dama FKL, b2_pos_weight, pion_start_gen, Soft-HB R_l, Stage-WSD, West PL, cb TV, CLI) "
        f"[{time.perf_counter() - t0:.2f}s]"
    )


def test_14_wave3_p0_l2init_huber_shor_multiutil_soup() -> None:
    """Verify Wave-3 P0 fixes: NaP width-invariance, L2-Init, qboost4 zero-corrupt, Huber, SHOR-PSRO, Multi-U4, Soup S3."""
    import importlib.util

    from hydra3_tpu.config import MULTI_UTILITY_PROFILES, parse_multi_utility_mix
    from hydra3_tpu.optim import is_simbav2_row_unit
    from hydra3_tpu.rl_loss import (
        compute_semimdp_gae,
        estimate_opp_cv_cstar,
        privq_tv_loss,
        solve_vr2_ridge_by_profile,
    )
    from hydra3_tpu.tpu_buffers import (
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        solve_vr2_ridge_corr,
    )

    t0 = time.perf_counter()

    # 14a. [P0-3] Width-invariant nap_w_out_cap (width=256 5m is NOT choked at 0.5307)
    for preset_nm, w_dim, h_cnt, ff_d in (("5m_w256", 256, 4, 512), ("14m_w384", 384, 6, 1024)):
        a_cfg_nap = V72ModelConfig(
            preset=preset_nm,
            width=w_dim,
            depth=1,
            heads=h_cnt,
            ff_dim=ff_d,
            is_priv_qcritic=False,
            enable_attn_res=False,
            enable_event_gru=False,
        )
        p_nap = init_model_params(a_cfg_nap, seed=1401)
        g_zero = {k: jnp.zeros_like(v) for k, v in p_nap.items()}
        rl_nap = V72RlConfig(
            use_muon=False,
            opt_mode="adamw",
            region_b_wd=0.0,
            nap_w_out_cap=0.65,
        )
        opt_nap = init_opt_state(p_nap, a_cfg_nap, use_muon=False)
        w0 = p_nap["scorer.w_out"]
        w0_unit = w0 / jnp.linalg.norm(w0)
        # Norm 0.60 (> old broken 0.5307 for 5m, < 0.65): MUST stay 0.60!
        p_mid = {**p_nap, "scorer.w_out": w0_unit * jnp.float32(0.60)}
        p_mid_out, _, _ = optimizer_step(
            p_mid, g_zero, opt_nap, a_cfg_nap, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_nap
        )
        n_mid = float(jnp.linalg.norm(p_mid_out["scorer.w_out"]))
        assert abs(n_mid - 0.60) < 1e-5, f"{preset_nm} w_out norm 0.60 was choked to {n_mid}"
        # Norm 1.20 (> 0.65): MUST cap to exact 0.65 regardless of width!
        p_hi = {**p_nap, "scorer.w_out": w0_unit * jnp.float32(1.20)}
        p_hi_out, _, _ = optimizer_step(
            p_hi, g_zero, opt_nap, a_cfg_nap, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_nap
        )
        n_hi = float(jnp.linalg.norm(p_hi_out["scorer.w_out"]))
        assert abs(n_hi - 0.65) < 1e-5, f"{preset_nm} w_out cap expected 0.65, got {n_hi}"

    # 14b. [P0-6] L2-Init in optimizer_step (Pion Region-A+B & full-AdamW; SimBaV2 w_sb1/2 & norms/biases exempt!)
    tiny_q = V72ModelConfig(
        preset="tiny_q", width=64, depth=1, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    q_init = init_model_params(tiny_q, seed=1402)
    rng = np.random.default_rng(1403)
    q_cur: dict[str, jax.Array] = {}
    for k, v in q_init.items():
        shifted = v + jnp.asarray(rng.normal(0.0, 0.25, v.shape).astype(np.float32))
        if is_simbav2_row_unit(k):
            shifted = shifted / jnp.sqrt(jnp.sum(shifted * shifted, axis=-1, keepdims=True) + 1e-6)
        q_cur[k] = shifted
    g_zero_q = {k: jnp.zeros_like(v) for k, v in q_cur.items()}

    for mode_nm, use_m, lr_ra_mult in (("pion", True, 3.0), ("adamw", False, 1.0)):
        rl_l2 = V72RlConfig(
            use_muon=use_m,
            opt_mode=mode_nm,
            muon_lr_ratio=3.0,
            muon_wd=0.0,
            region_b_wd=0.0,
            event_gru_dw_lr_mult=5.0,
            muon_bf16_ns=False,
        )
        opt_l2 = init_opt_state(q_cur, tiny_q, use_muon=use_m, opt_mode=mode_nm)
        lr_base = jnp.float32(1.0e-2)
        l2_wd = 0.05
        q_out, _, om_l2 = optimizer_step(
            q_cur,
            g_zero_q,
            opt_l2,
            tiny_q,
            lr=lr_base,
            region_b_wd=0.0,
            muon_wd=0.0,
            rl_cfg=rl_l2,
            l2_init_params=q_init,
            l2_init_wd=l2_wd,
        )
        assert not bool(om_l2.nonfinite)
        # Region-A matrix layers.0.w_down decays by lr_eff * l2_wd * (w_cur - w_init)
        exp_ra = q_cur["layers.0.w_down"] - (float(lr_base) * lr_ra_mult * l2_wd) * (
            q_cur["layers.0.w_down"] - q_init["layers.0.w_down"]
        )
        assert float(jnp.max(jnp.abs(q_out["layers.0.w_down"] - exp_ra))) < 1e-6
        # Region-B matrix stem.w decays by lr_base * l2_wd * (w_cur - w_init)
        exp_rb = q_cur["stem.w"] - (float(lr_base) * l2_wd) * (q_cur["stem.w"] - q_init["stem.w"])
        assert float(jnp.max(jnp.abs(q_out["stem.w"] - exp_rb))) < 1e-6
        # Region-B event_gru.dw1_w uses event_gru_dw_lr_mult = 5.0
        exp_dw = q_cur["event_gru.dw1_w"] - (float(lr_base) * 5.0 * l2_wd) * (
            q_cur["event_gru.dw1_w"] - q_init["event_gru.dw1_w"]
        )
        assert float(jnp.max(jnp.abs(q_out["event_gru.dw1_w"] - exp_dw))) < 1e-6
        # Strictly exempt: SimBaV2 w_sb1/2, norms, biases, AttnRes queries!
        for ex_k in (
            "critic.w_sb1",
            "critic.w_sb2",
            "layers.0.gamma_pre_attn",
            "final_norm.gamma",
            "attnres.q.0",
            "scorer.b_mid",
        ):
            diff_ex = float(jnp.max(jnp.abs(q_out[ex_k] - q_cur[ex_k])))
            assert diff_ex < 1e-5, f"L2-Init leaked onto exempt key {ex_k} ({mode_nm}): {diff_ex}"
        # Zero diff when w_cur == w_init
        q_same, _, _ = optimizer_step(
            q_init,
            g_zero_q,
            opt_l2,
            tiny_q,
            lr=lr_base,
            region_b_wd=0.0,
            muon_wd=0.0,
            rl_cfg=rl_l2,
            l2_init_params=q_init,
            l2_init_wd=l2_wd,
        )
        assert float(jnp.max(jnp.abs(q_same["layers.0.w_down"] - q_init["layers.0.w_down"]))) == 0.0
        # NaN grad guard keeps exact 0.0 diff even when l2_init_wd > 0
        g_nan = {**g_zero_q, "stem.w": jnp.full_like(q_cur["stem.w"], jnp.nan)}
        q_nan, _, om_nan = optimizer_step(
            q_cur,
            g_nan,
            opt_l2,
            tiny_q,
            lr=lr_base,
            region_b_wd=0.0,
            muon_wd=0.0,
            rl_cfg=rl_l2,
            l2_init_params=q_init,
            l2_init_wd=l2_wd,
        )
        assert bool(om_nan.nonfinite)
        assert float(jnp.max(jnp.abs(q_nan["layers.0.w_down"] - q_cur["layers.0.w_down"]))) == 0.0

    # 14c. [P0-4] qboost-4seat zero critic-return corruption + return_opp_cv_trace + cstar_opp
    T_q, B_q = 12, 16
    u4_arena = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    seat_q = jnp.asarray(rng.integers(0, 4, size=(T_q, B_q), dtype=np.int32))
    td_q = jnp.zeros((T_q, B_q), dtype=jnp.bool_).at[T_q - 1, :].set(True)
    kd_q = jnp.zeros((T_q, B_q), dtype=jnp.bool_).at[5, :].set(True).at[T_q - 1, :].set(True)
    trk_q = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, None, :], (T_q, B_q, 4))
    rew_q = jnp.asarray(rng.normal(0.0, 0.3, (T_q, B_q, 4)).astype(np.float32))
    ds_q = jnp.asarray(rng.normal(0.0, 1000.0, (T_q, B_q, 4)).astype(np.float32))
    ve_q = jnp.asarray(rng.normal(0.0, 0.25, (T_q, B_q)).astype(np.float32))
    qc_q = ve_q + jnp.asarray(rng.normal(0.0, 0.2, (T_q, B_q)).astype(np.float32))
    ve4_q = jnp.asarray(rng.normal(0.0, 0.3, (T_q, B_q, 4)).astype(np.float32))
    qc4_q = ve4_q + jnp.asarray(rng.normal(0.0, 0.5, (T_q, B_q, 4)).astype(np.float32))
    boot_rp_q = jnp.full((B_q, 4, 4), 0.25, dtype=jnp.float32)
    vgrp_rp_q = jnp.where(
        (kd_q & (~td_q))[:, :, None, None],
        jnp.full((T_q, B_q, 4, 4), 0.25, dtype=jnp.float32),
        0.0,
    )
    is_rat_q = jnp.full((T_q, B_q), 0.85, dtype=jnp.float32)

    for mode_kw in (
        {},
        {"gae_lam_inter": jnp.float32(0.50)},
        {"kyoku_vgrp_rp_abs": vgrp_rp_q, "vgrp_blend": 0.5},
        {"q_beh_is_ratio": is_rat_q},
    ):
        base_g = compute_semimdp_gae(
            actor_seat=seat_q,
            rewards4=rew_q,
            ds4_pts=ds_q,
            term_done=td_q,
            kyoku_done=kd_q,
            term_rank4_abs=trk_q,
            v_exp=ve_q,
            q_chosen=qc_q,
            boot_rp_abs=boot_rp_q,
            u4=u4_arena,
            gamma=0.99,
            gae_lambda=0.95,
            **mode_kw,
        )
        qb4_g, opp_unit = compute_semimdp_gae(
            actor_seat=seat_q,
            rewards4=rew_q,
            ds4_pts=ds_q,
            term_done=td_q,
            kyoku_done=kd_q,
            term_rank4_abs=trk_q,
            v_exp=ve_q,
            q_chosen=qc_q,
            boot_rp_abs=boot_rp_q,
            u4=u4_arena,
            gamma=0.99,
            gae_lambda=0.95,
            v_exp4_rel=ve4_q,
            q_chosen4_rel=qc4_q,
            opp_cv_scale=0.75,
            return_opp_cv_trace=True,
            **mode_kw,
        )
        # Critic returns & rank4 targets MUST have EXACT 0.0 corruption!
        assert float(jnp.max(jnp.abs(qb4_g.returns - base_g.returns))) == 0.0
        assert float(jnp.max(jnp.abs(qb4_g.rank4_soft_tgt - base_g.rank4_soft_tgt))) == 0.0
        # Actor adv_td == base_g.adv_td + 0.75 * opp_unit and strictly non-zero shift
        assert float(jnp.max(jnp.abs((qb4_g.adv_td - base_g.adv_td) - 0.75 * opp_unit))) < 1e-5
        assert float(jnp.max(jnp.abs(opp_unit))) > 1e-2

    # Verify estimate_opp_cv_cstar recovers cstar_opp ~ 1.0 when opponent swing drives hero return
    n_mc = 512
    opp_swing = jnp.asarray(rng.normal(0.0, 1.0, (n_mc,)).astype(np.float32))
    eps_mc = jnp.asarray(rng.normal(0.0, 0.05, (n_mc,)).astype(np.float32))
    cstar_est = float(estimate_opp_cv_cstar(opp_swing + eps_mc, -opp_swing))
    assert 0.90 <= cstar_est <= 1.0, f"Unexpected cstar_opp={cstar_est}"

    # 14d. Tier-A Huber(delta) on privq_minibatch_loss & privq_tv_loss + Multi-Utility buffers & ridge
    B_h = 8
    tok_h = jnp.asarray(
        rng.normal(0.0, 0.2, (B_h, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    priv_h = jnp.asarray(rng.normal(0.0, 0.2, (B_h, 39, 16)).astype(np.float32), dtype=jnp.bfloat16)
    ev_h = jnp.zeros((B_h, 72), dtype=jnp.uint32)
    el_h = jnp.ones((B_h,), dtype=jnp.int32)
    ch_d_h = jnp.zeros((B_h, 16), dtype=jnp.int8).at[:, 1].set(1)
    # Outlier return targets far outside delta=0.5
    ret_h = jnp.full((B_h,), 4.0, dtype=jnp.float32)
    rk4_h = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B_h, 4, 4))
    hlg_h = jnp.zeros((B_h,), dtype=jnp.float32)
    hlgm_h = jnp.ones((B_h,), dtype=jnp.float32)
    rl_mse = V72RlConfig(q_huber_delta=0.0, fix_qmse_jacobian=False)
    rl_hub = V72RlConfig(q_huber_delta=0.5, fix_qmse_jacobian=False)
    _, aux_mb_mse = privq_minibatch_loss(
        q_init,
        tiny_q,
        rl_mse,
        tokens_priv_bf16=tok_h,
        tokens_priv_extra_bf16=priv_h,
        events_u32=ev_h,
        event_lens=el_h,
        chosen_desc_i8=ch_d_h,
        returns=ret_h,
        rank4_soft_tgt=rk4_h,
        hlgauss_tgt=hlg_h,
        hlgauss_mask=hlgm_h,
        u4=u4_arena,
    )
    _, aux_mb_hub = privq_minibatch_loss(
        q_init,
        tiny_q,
        rl_hub,
        tokens_priv_bf16=tok_h,
        tokens_priv_extra_bf16=priv_h,
        events_u32=ev_h,
        event_lens=el_h,
        chosen_desc_i8=ch_d_h,
        returns=ret_h,
        rank4_soft_tgt=rk4_h,
        hlgauss_tgt=hlg_h,
        hlgauss_mask=hlgm_h,
        u4=u4_arena,
    )
    assert float(aux_mb_hub["q_mse"]) < 0.5 * float(aux_mb_mse["q_mse"]), (
        f"Huber(0.5) did not damp large outlier in privq_minibatch_loss: {aux_mb_hub['q_mse']} vs {aux_mb_mse['q_mse']}"
    )
    _, aux_tv_mse = privq_tv_loss(
        q_init,
        tiny_q,
        rl_mse,
        tokens_priv_bf16=tok_h,
        tokens_priv_extra_bf16=priv_h,
        events_u32=ev_h,
        event_lens=el_h,
        chosen_desc_i8=ch_d_h,
        term_returns=ret_h,
        term_rank4_onehot=rk4_h,
        u4=u4_arena,
    )
    _, aux_tv_hub = privq_tv_loss(
        q_init,
        tiny_q,
        rl_hub,
        tokens_priv_bf16=tok_h,
        tokens_priv_extra_bf16=priv_h,
        events_u32=ev_h,
        event_lens=el_h,
        chosen_desc_i8=ch_d_h,
        term_returns=ret_h,
        term_rank4_onehot=rk4_h,
        u4=u4_arena,
    )
    assert float(aux_tv_hub["tv_q_mse"]) < 0.5 * float(aux_tv_mse["tv_q_mse"])

    # parse_multi_utility_mix exact mean=+0.10, std=0.83066239 across all 4 profiles
    assert parse_multi_utility_mix("")[0] == []
    mu_names, mu_probs, mu_u4 = parse_multi_utility_mix(
        "arena:0.5,miai_a:0.2,miai_b:0.15,avoid4:0.15"
    )
    assert mu_names == ["arena", "miai_a", "miai_b", "avoid4"]
    assert abs(float(np.sum(mu_probs)) - 1.0) < 1e-12 and mu_u4.shape == (4, 4)
    for prof_nm, vec in MULTI_UTILITY_PROFILES.items():
        v_np = np.asarray(vec, dtype=np.float64)
        assert abs(float(np.mean(v_np)) - 0.10) < 1e-5, f"{prof_nm} mean={np.mean(v_np)}"
        assert abs(float(np.std(v_np)) - 0.83066239) < 1e-4, f"{prof_nm} std={np.std(v_np)}"
    for bad_spec in ("unknown:1.0", "arena:0.5,miai_a:0.3", "arena:-0.5,miai_a:1.5"):
        bad_ok = False
        try:
            parse_multi_utility_mix(bad_spec)
        except ValueError:
            bad_ok = True
        assert bad_ok, f"parse_multi_utility_mix accepted invalid spec {bad_spec!r}"

    # Per-seat u4_seat_b44 in compute_semimdp_gae
    u4_b44 = jnp.zeros((2, 4, 4), dtype=jnp.float32)
    u4_b44 = u4_b44.at[0].set(jnp.asarray(MULTI_UTILITY_PROFILES["miai_a"], dtype=jnp.float32))
    u4_b44 = u4_b44.at[1].set(jnp.asarray(MULTI_UTILITY_PROFILES["avoid4"], dtype=jnp.float32))
    gae_mu = compute_semimdp_gae(
        actor_seat=jnp.zeros((1, 2), dtype=jnp.int32),
        rewards4=jnp.zeros((1, 2, 4), dtype=jnp.float32),
        ds4_pts=jnp.zeros((1, 2, 4), dtype=jnp.float32),
        term_done=jnp.zeros((1, 2), dtype=jnp.bool_),
        kyoku_done=jnp.zeros((1, 2), dtype=jnp.bool_),
        term_rank4_abs=jnp.zeros((1, 2, 4), dtype=jnp.int32),
        v_exp=jnp.zeros((1, 2), dtype=jnp.float32),
        q_chosen=jnp.zeros((1, 2), dtype=jnp.float32),
        boot_rp_abs=jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (2, 4, 4)),
        u4=u4_arena,
        u4_seat_b44=u4_b44,
    )
    assert abs(float(gae_mu.returns[0, 0]) - 1.432023) < 1e-5
    assert abs(float(gae_mu.returns[0, 1]) - 0.579565) < 1e-5

    # Multi-utility TerminalVerifiedRing save/load preserves per-entry u4_act without global overwrite
    u4_arena_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    tv_mu = TerminalVerifiedRing(
        1,
        8,
        u4_arena_np,
        capacity=256,
        unif_eval_cap=256,
        seed=1404,
        p_calib=1.0,
        c_tv=1.0,
        multi_utility=True,
    )
    u4_rows = np.tile(np.asarray(MULTI_UTILITY_PROFILES["miai_a"], dtype=np.float32), (8, 1))
    u4_rows[1::2] = np.asarray(MULTI_UTILITY_PROFILES["avoid4"], dtype=np.float32)
    tv_mu.capture_step(
        0,
        np.zeros((8, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
        np.zeros((8, 39, 16), dtype=np.uint16),
        np.zeros((8, 72), dtype=np.uint32),
        np.ones((8,), dtype=np.int32),
        np.zeros((8, 16), dtype=np.int8),
        np.zeros((8,), dtype=np.int32),
        np.full((8,), 4, dtype=np.int32),
        np.ones((8,), dtype=np.uint8),
        np.ones((8,), dtype=np.uint8),
        u4_act=u4_rows,
    )
    # Seat 0 finishes rank 0 (1st) in every lane -> miai_a gets 1.432023, avoid4 gets 0.579565!
    rk4_term = np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (8, 1))
    tv_mu.commit_terminals(0, np.ones((8,), dtype=np.uint8), rk4_term)
    assert tv_mu.v_fill == 7 and tv_mu.u_fill == 1
    assert tv_mu.v_u4_act is not None and tv_mu.u_u4_act is not None
    dev = jax.devices()[0]
    dev_ring = tv_mu.sync_verified_to_device(dev)
    assert len(dev_ring) == 8 and dev_ring[7].shape == (256, 4)
    with tempfile.TemporaryDirectory() as td:
        tv_p = Path(td) / "tv_mu.npz"
        tv_mu.save_state_npz(tv_p)
        # Reload into a ring whose global self.u4 is DIFFERENT ("arena") — MUST keep per-entry u4_act!
        tv_mu2 = TerminalVerifiedRing(1, 8, u4_arena_np, capacity=256, unif_eval_cap=256, seed=1405)
        assert tv_mu2.load_state_npz(tv_p)
        assert tv_mu2.has_multi_utility and tv_mu2.v_u4_act is not None
        np.testing.assert_allclose(
            tv_mu2.v_ret[: tv_mu2.v_fill], tv_mu.v_ret[: tv_mu.v_fill], atol=1e-6
        )
        np.testing.assert_allclose(
            tv_mu2.v_u4_act[: tv_mu2.v_fill], tv_mu.v_u4_act[: tv_mu.v_fill], atol=1e-6
        )
        np.testing.assert_allclose(
            tv_mu2.u_ret[: tv_mu2.u_fill], tv_mu.u_ret[: tv_mu.u_fill], atol=1e-6
        )

    # ContiguousCriticReplayRing with optional u4_act
    c_ring = ContiguousCriticReplayRing(max_gens=2, groups_per_gen=2)
    gen_sl = CriticReplayGroup(
        tok_pub_bf16=jnp.zeros((2, 4, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16),
        priv_extra_bf16=jnp.zeros((2, 4, 39, 16), dtype=jnp.bfloat16),
        events_u32=jnp.zeros((2, 4, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((2, 4), dtype=jnp.int32),
        chosen_desc_i8=jnp.zeros((2, 4, 16), dtype=jnp.int8),
        returns=jnp.zeros((2, 4), dtype=jnp.float32),
        rank4_soft_tgt=jnp.full((2, 4, 4, 4), 0.25, dtype=jnp.float32),
        hlgauss_tgt=jnp.zeros((2, 4), dtype=jnp.float32),
        hlgauss_mask=jnp.ones((2, 4), dtype=jnp.float32),
        u4_act=jnp.broadcast_to(u4_arena[None, None, :], (2, 4, 4)),
    )
    c_ring.push_generation_slab(gen_sl, dev)
    assert c_ring.slab is not None and c_ring.slab.u4_act is not None
    assert c_ring.slab.u4_act.shape == (4, 4, 4)

    # solve_vr2_ridge_by_profile matches per-profile solve_vr2_ridge_corr bit-for-bit
    gram_k = np.zeros((3, 21, 21), dtype=np.float64)
    rhs_k = np.zeros((3, 21), dtype=np.float64)
    for k_i in range(3):
        m_rand = rng.normal(0.0, 1.0, (64, 21))
        gram_k[k_i] = m_rand.T @ m_rand
        rhs_k[k_i] = rng.normal(0.0, 10.0, (21,))
    w_k, l2_k, act_k = solve_vr2_ridge_by_profile(gram_k, rhs_k, [200.0, 300.0, 400.0])
    for k_i, cnt_i in enumerate((200.0, 300.0, 400.0)):
        w_ref, l2_ref, act_ref = solve_vr2_ridge_corr(gram_k[k_i], rhs_k[k_i], cnt_i)
        np.testing.assert_array_equal(w_k[k_i], w_ref)
        assert abs(float(l2_k[k_i]) - l2_ref) < 1e-12 and int(act_k[k_i]) == act_ref

    # 14e. [P0-5] SHOR-PSRO L1 + L2 + L3 + Live-SP fallback + L2-Init resume_bundle persistence
    script_path = _REPO_ROOT / "hydra3_tpu" / "scripts" / "train_tpu_v72.py"
    spec_t = importlib.util.spec_from_file_location("train_tpu_v72_wave3", str(script_path))
    assert spec_t is not None and spec_t.loader is not None
    tmod = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(tmod)

    # L1: maturity gate + --from-scratch default --league-min-gen=1280 + SHOR defaults
    assert not tmod._is_league_mature(
        from_scratch=True,
        has_external_anchor=False,
        gen=1280,
        league_min_gen=1280,
        metrics={"win_take_ratio": 0.92, "hero_call_rate": 0.62, "hero_riichi_rate": 0.20},
    )
    assert not tmod._is_league_mature(
        from_scratch=True,
        has_external_anchor=False,
        gen=1280,
        league_min_gen=1280,
        metrics={"win_take_ratio": 0.92, "hero_call_rate": 0.30, "hero_riichi_rate": 0.10},
    )
    assert tmod._is_league_mature(
        from_scratch=True,
        has_external_anchor=False,
        gen=1280,
        league_min_gen=1280,
        metrics={"win_take_ratio": 0.92, "hero_call_rate": 0.30, "hero_riichi_rate": 0.20},
    )
    pa_fs = tmod.parse_args(["--tables-dir", "/tmp/t", "--out-dir", "/tmp/o", "--from-scratch"])
    assert pa_fs.league_min_gen == 1280
    assert abs(pa_fs.league_pfsp_lam_shor_start - 0.75) < 1e-9
    assert abs(pa_fs.league_pfsp_lam_shor_end - 0.95) < 1e-9
    assert pa_fs.league_min_dynamic_weight == 0.0
    pa_fs_exp = tmod.parse_args(
        [
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--from-scratch",
            "--league-min-gen",
            "640",
            "--critic-l2-init-wd",
            "0.01",
            "--actor-l2-init-wd",
            "0.005",
            "--q-huber-delta",
            "0.5",
            "--multi-utility-mix",
            "arena:0.6,avoid4:0.4",
            "--no-ctde-priv-u4",
        ]
    )
    assert pa_fs_exp.league_min_gen == 640
    assert abs(pa_fs_exp.critic_l2_init_wd - 0.01) < 1e-9
    assert abs(pa_fs_exp.actor_l2_init_wd - 0.005) < 1e-9
    assert abs(pa_fs_exp.q_huber_delta - 0.5) < 1e-9
    assert pa_fs_exp.multi_utility_mix == "arena:0.6,avoid4:0.4"
    assert pa_fs_exp.ctde_priv_u4 is False

    # L2: dominance-first eviction BEFORE 4D style + proactive purge
    st4 = [
        [0.35, 0.18, 0.02, 0.13],  # slot 0 pinned anchor
        [0.25, 0.20, 0.02, 0.13],  # slot 1 dynamic (clone of newest, NOT dominated)
        [0.10, 0.30, 0.15, 0.08],  # slot 2 dynamic (unique style, BUT dominated pl_hat=+22!)
        [0.251, 0.201, 0.020, 0.130],  # slot 3 newest (excluded)
    ]
    # eff_n=50, prior=50 => denom=100; slot 2 sum=2200 => pl_hat=+22 > +15!
    assert (
        tmod._select_league_evict_idx(
            [5000.0, 0.0, 2200.0, 0.0],
            [100.0, 50.0, 50.0, 0.0],
            st4,
            n_pinned_anchors=1,
            eb_prior_n=50.0,
        )
        == 2
    )
    # Without dominance, falls back to 4D style distance (evicts clone slot 1)
    assert (
        tmod._select_league_evict_idx(
            [5000.0, 0.0, 500.0, 0.0],
            [100.0, 50.0, 50.0, 0.0],
            st4,
            n_pinned_anchors=1,
            eb_prior_n=50.0,
        )
        == 1
    )
    # Proactive purge: eff_n >= 80 & pl_hat > +25 (denom=150, sum=4500 => +30)
    assert tmod._find_proactive_purge_idx([5000.0, 4500.0], [100.0, 100.0], n_pinned_anchors=1) == 1
    assert tmod._find_proactive_purge_idx([4500.0], [100.0], n_pinned_anchors=0) is None

    # L3: zero-sum tier returns exact zeros (Live-SP fallback, NEVER 1/m uniform!)
    z_tier = tmod._normalize_pfsp_tier(np.array([0.0, 0.0, 0.0]), 1.0, 0.0)
    assert float(np.max(np.abs(z_tier))) == 0.0
    w_all_dom = tmod._compute_pfsp_weights(
        3,
        has_anchor=False,
        n_anchors=0,
        slot_pl_sum=[5000.0, 6000.0, 7000.0],
        slot_games=[100.0, 100.0, 100.0],
        mode="adaptive",
    )
    assert bool(np.all(np.isfinite(w_all_dom))) and float(np.sum(w_all_dom)) == 0.0
    w_anc_domdyn = tmod._compute_pfsp_weights(
        3,
        anchor_weight=0.50,
        has_anchor=True,
        n_anchors=1,
        slot_pl_sum=[0.0, 6000.0, 7000.0],
        slot_games=[100.0, 100.0, 100.0],
        mode="adaptive",
    )
    assert abs(float(w_anc_domdyn[0]) - 0.50) < 1e-9
    assert float(w_anc_domdyn[1]) == 0.0 and float(w_anc_domdyn[2]) == 0.0

    # L2-Init resume_bundle atomic save + SHA-256 verified reload
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        q_np = params_to_numpy_f32(q_init)
        b_dir = td_p / "resume_bundle"
        tmod.save_resume_bundle_atomic(
            out_dir=td_p,
            bundle_dir=b_dir,
            model_blobs=[("privq.latest.safetensors", q_np, {"arch": "tiny_q"})],
            opt_blobs=[],
            ts_dict={"gen": 10},
            meta_dict={"gen": 10, "arch": "tiny_q"},
            bundle_only_model_blobs=[
                ("privq_init.safetensors", q_np, {"arch": "tiny_q", "ema_kind": "privq_init"}),
                ("actor_init.safetensors", q_np, {"arch": "tiny_q", "ema_kind": "actor_init"}),
            ],
        )
        v_bundle = tmod.load_and_verify_resume_bundle(td_p)
        assert "privq_init.safetensors" in v_bundle["verified_paths"]
        assert "actor_init.safetensors" in v_bundle["verified_paths"]

    # 14f. [P0-2] make_soup_v72.py & make_edm2_v72.py S3/v73 metadata preservation & mismatch rejection
    scripts_dir = _REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import make_edm2_v72 as edm2_mod
    import make_soup_v72 as soup_mod

    s3_meta_keys = (
        "max_events",
        "enable_event_gru",
        "enable_s3_equiv",
        "directed_graph_bias",
        "enable_boardmix",
        "enable_cand_direct",
    )
    for mk in s3_meta_keys:
        assert mk in soup_mod.COMPAT_META_KEYS and mk in soup_mod.PRESERVE_META_KEYS

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_meta = {
            "arch": "21m",
            "backend": "tier2",
            "b1_norm_unseen": "true",
            "b1_norm_90": "exact_n_unseen",
            "git_sha": "c2234317",
            "opt_mode": "pion",
            "privq_factorization_a": "true",
            "use_muon": "true",
            "wire_version": "7",
            "wire_features_v2": "true",
            "max_events": "96",
            "enable_event_gru": "1",
            "enable_s3_equiv": "1",
            "directed_graph_bias": "1",
            "enable_boardmix": "1",
            "enable_cand_direct": "1",
            "ema_kind": "latest",
            "is_ema": "false",
            "gen": "100",
            "total_decisions": "6553600",
        }
        c1 = td_p / "c1.safetensors"
        c2 = td_p / "c2.safetensors"
        c_bad = td_p / "c_bad.safetensors"
        save_safetensors_numpy(
            c1, {"w": np.array([1.0, 2.0], dtype=np.float32)}, metadata=base_meta
        )
        save_safetensors_numpy(
            c2,
            {"w": np.array([3.0, 4.0], dtype=np.float32)},
            metadata={**base_meta, "gen": "120"},
        )
        save_safetensors_numpy(
            c_bad,
            {"w": np.array([3.0, 4.0], dtype=np.float32)},
            metadata={**base_meta, "enable_s3_equiv": "0"},
        )
        # Soup preserves all 6 S3/v73 metadata keys
        out_soup = td_p / "soup.safetensors"
        soup_mod.average_v72_checkpoints([c1, c2], out_soup)
        out_m = load_safetensors_metadata(out_soup)
        for mk in s3_meta_keys:
            exp_v = soup_mod._norm_meta_val(mk, base_meta[mk])
            assert out_m.get(mk) == exp_v, (
                f"Soup dropped/changed {mk}: {out_m.get(mk)!r} != {exp_v!r}"
            )
        # Mixing S3=1 and S3=0 MUST fail!
        mixed_rejected = False
        try:
            soup_mod.validate_v72_candidates([c1, c_bad])
        except ValueError:
            mixed_rejected = True
        assert mixed_rejected, "make_soup_v72 failed to reject enable_s3_equiv mismatch!"
        # EDM2 synthesis inherits both validation & metadata preservation
        e1 = td_p / "actor.edm2_005.safetensors"
        e2 = td_p / "actor.edm2_010.safetensors"
        save_safetensors_numpy(
            e1,
            {"w": np.array([1.0, 2.0], dtype=np.float32)},
            metadata={
                **base_meta,
                "ema_kind": "edm2_005",
                "is_ema": "true",
                "edm2_sigma_rel": "0.05",
            },
        )
        save_safetensors_numpy(
            e2,
            {"w": np.array([3.0, 4.0], dtype=np.float32)},
            metadata={
                **base_meta,
                "ema_kind": "edm2_010",
                "is_ema": "true",
                "edm2_sigma_rel": "0.10",
            },
        )
        out_edm2 = td_p / "actor.edm2_posthoc_0075.safetensors"
        edm2_mod.synthesize_edm2_v72([e1, e2], [0.075], out_path=out_edm2)
        edm2_m = load_safetensors_metadata(out_edm2)
        for mk in s3_meta_keys:
            exp_v = soup_mod._norm_meta_val(mk, base_meta[mk])
            assert edm2_m.get(mk) == exp_v, (
                f"EDM2 dropped/changed {mk}: {edm2_m.get(mk)!r} != {exp_v!r}"
            )

    print(
        f"[PASS] 14. Wave-3 P0 (NaP width-inv, L2-Init, qboost4 zero-corrupt, Huber, SHOR-PSRO, Multi-U4, Soup S3) "
        f"[{time.perf_counter() - t0:.2f}s]"
    )


if __name__ == "__main__":
    test_1_b1_unseen_norm_and_pg_alignment()
    test_2_event_gru_chi_init_qboost_graph_bias()
    test_3_safe_clamped_st_2c()
    test_4_optimizer_adamw_pion_hyperball_nan_guard_wd()
    test_5_rl_math_fwd_kl_dual_clip_dr_kuba_crn_vgrp()
    test_6_tv_leak_bernoulli_league_forks_accum_vrpo()
    test_7_eval_tpu_timeout_rank_rates_indep_seeds()
    test_8_atomic_safetensors_opt_state_tv_roundtrip()
    test_9_offline_tpu_v6e_14m_tier2_hlo_hygiene()
    test_10_wire128_zero_init_compat_and_init_privq_from_actor()
    test_11_perfmax_crit78_vgrp_prng_ema_compact_and_hlo()
    test_12_prelaunch_resume_wd_crn_alerts_and_cli()
    test_13_v721_bucket1_tpu_core()
    test_14_wave3_p0_l2init_huber_shor_multiutil_soup()
    print("ALL P0 CLEAN PURE ZERO-RL V7.2-CLEAN TPU TESTS PASSED!")
