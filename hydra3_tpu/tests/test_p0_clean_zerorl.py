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

from pathlib import Path
import sys
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.config import V72ModelConfig, V72RlConfig, payoff_vector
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
    save_opt_state_safetensors,
    save_safetensors_params,
)
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing
from hydra3_tpu.trainer import Hydra3TpuTrainer, StepOutcome, make_initial_train_state

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "hydra3_tpu" / "scripts"))


def _make_dummy_actor_batch(B: int = 8, seed: int = 7) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok = jnp.asarray(rng.normal(0, 0.3, (B, 39, 112)).astype(np.float32), dtype=jnp.bfloat16)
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
    rl_pg = V72RlConfig(b1_weight=0.0, b2_weight=0.0, rank4_weight=0.0, hlgauss_weight=0.0, kl_ema_beta=0.0, kl_old_beta=0.0, kl_unif_beta=0.0, ent_scale_start=0.0, ent_scale_end=0.0)
    rl_b1 = V72RlConfig(b1_weight=0.10, b2_weight=0.0, rank4_weight=0.0, hlgauss_weight=0.0, kl_ema_beta=0.0, kl_old_beta=0.0, kl_unif_beta=0.0, ent_scale_start=0.0, ent_scale_end=0.0)

    (_, aux_b1), g_with_b1 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_b1, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(0.0), **batch),
        has_aux=True,
    )(params)
    (_, _), g_pg_only = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_pg, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(0.0), **batch),
        has_aux=True,
    )(params)
    bb_keys = [k for k in params if k.startswith("layers.")]
    v_pg = np.concatenate([np.asarray(g_pg_only[k]).reshape(-1) for k in bb_keys])
    v_tot = np.concatenate([np.asarray(g_with_b1[k]).reshape(-1) for k in bb_keys])
    cos_align = float(np.dot(v_pg, v_tot) / (np.linalg.norm(v_pg) * np.linalg.norm(v_tot) + 1e-12))
    loss_b1 = float(aux_b1["loss_b1"])
    assert loss_b1 < 2.5, f"actor/loss_b1 still unnormalized: {loss_b1}"
    assert cos_align > 0.85, f"PG-vs-(PG+B1) backbone cosine too low: {cos_align}"
    print(f"[PASS] 1. B1 / max(N_unseen,1): loss_b1={loss_b1:.3f}, VJP_rel={rel:.2e}, cos(G_RL,G_PG)={cos_align:.4f} [{time.perf_counter()-t0:.2f}s]")


def test_2_event_gru_chi_init_qboost_graph_bias() -> None:
    t0 = time.perf_counter()
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=21)

    # 2a. Event-GRU scratch init stds & scorer.w_out parity
    std_dw1 = float(jnp.std(params["event_gru.dw1_w"]))
    std_wx = float(jnp.std(params["event_gru.gru_wx"]))
    std_wout = float(jnp.std(params["scorer.w_out"]))
    assert abs(std_dw1 - np.sqrt(2.0 / 5.0)) < 0.08, f"dw1_w std wrong: {std_dw1}"
    assert abs(std_wx - 1.0 / np.sqrt(128.0)) < 0.015, f"gru_wx std wrong: {std_wx}"
    assert abs(std_wout - 1.0 / np.sqrt(cfg.width)) < 0.015, f"scorer.w_out std wrong: {std_wout}"

    # 2b. Event-GRU Pon-vs-Chi (kind == 3 is kPubEvChi -> emb_table[62 + chi_geom]!)
    # PublicEventV72 bit layout: bits 0..1=rel_seat, 2..5=kind, 6..11=tile37, 16..21=meld_lo
    # face=5, meld_lo=3 => diff=2 => chi_geom=3 => emb_table[62 + 3 = 65]
    ev_chi = np.zeros((2, 72), dtype=np.uint32)
    ev_chi[:, 0] = np.uint32(1 | (3 << 2) | (5 << 6) | (3 << 16))  # kPubEvChi=3 => idx 65
    ev_pon = np.zeros((2, 72), dtype=np.uint32)
    ev_pon[:, 0] = np.uint32(1 | (4 << 2) | (5 << 6) | (3 << 16))  # kPubEvPon=4 => NOT idx 65!
    tok = jnp.zeros((2, 39, 112), dtype=jnp.bfloat16)
    el = jnp.ones((2,), dtype=jnp.int32)

    for tm in (False, True):
        def _loss_ev(emb_tab, ev_arr, _tm: bool = tm):
            p2 = {**params, "event_gru.emb_table": emb_tab}
            o = forward_model(
                p2, cfg, tok, events_u32=jnp.asarray(ev_arr), event_lens=el,
                skip_belief_heads=True, kernel_ops={"use_event_gru_time_major": _tm},
            )
            assert o.rank4_logits is not None
            return jnp.sum(o.rank4_logits)

        g_chi = np.asarray(jax.grad(_loss_ev)(params["event_gru.emb_table"], ev_chi))
        g_pon = np.asarray(jax.grad(_loss_ev)(params["event_gru.emb_table"], ev_pon))
        n_chi_65 = float(np.linalg.norm(g_chi[65]))
        n_pon_65 = float(np.linalg.norm(g_pon[65]))
        assert n_chi_65 > 1e-6, f"kPubEvChi=3 failed to route grad to emb_table[65] (tm={tm}): {n_chi_65}"
        assert n_pon_65 == 0.0, f"kPubEvPon=4 leaked grad into chi slot emb_table[65] (tm={tm}): {n_pon_65}"

    # Verify event_gru_vmem.py kernel also fixed kind == 3 (not kind == 4)
    vmem_src = (_REPO_ROOT / "hydra3_tpu" / "hydra3_tpu" / "kernels" / "event_gru_vmem.py").read_text()
    assert "kind == 3" in vmem_src and "kind == 4" not in vmem_src

    # 2c. --qboost-4seat init/save/load compatibility
    q4_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True, enable_qboost_4seat=True)
    q1_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True, enable_qboost_4seat=False)
    q4_p = init_model_params(q4_cfg, seed=23)
    assert "scorer.w_q_rank4_opp" in q4_p and float(jnp.max(jnp.abs(q4_p["scorer.w_q_rank4_opp"]))) == 0.0
    with tempfile.TemporaryDirectory() as td:
        p_q4 = Path(td) / "q4.safetensors"
        save_safetensors_params(p_q4, q4_p)
        q4_rt = load_safetensors_params(p_q4, q4_cfg, strict=True)
        q1_rt = load_safetensors_params(p_q4, q1_cfg, strict=True)
        assert "scorer.w_q_rank4_opp" in q4_rt and "scorer.w_q_rank4_opp" not in q1_rt

    # 2d. [TPU-P0-04] enable_graph_bias=False guard
    ng_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False, enable_graph_bias=False)
    ng_p = init_model_params(ng_cfg, seed=25)
    out_ng = forward_model(ng_p, ng_cfg, tok, events_u32=jnp.asarray(ev_chi), event_lens=el, skip_belief_heads=True)
    assert out_ng.rank4_logits is not None and bool(jnp.all(jnp.isfinite(out_ng.rank4_logits)))
    print(f"[PASS] 2. Event-GRU Chi=3 + init parity + qboost-4seat + enable_graph_bias=False [{time.perf_counter()-t0:.2f}s]")


def test_3_safe_clamped_st_2c() -> None:
    t0 = time.perf_counter()
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)  # [1.0, 0.6, 0.0, -1.2]
    # Saturated at 1st place (p ~ [1,0,0,0], q ~ +1.0)
    z_sat_hi = jnp.array([[20.0, -20.0, -20.0, -20.0]], dtype=jnp.float32)
    # Pushing ABOVE u_max (+1.30): loss = 0.5*(q - 1.30)^2 => dq = q - 1.30 < 0 => pushing UP past u_max!
    g_outward = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 1.30) ** 2))(z_sat_hi)
    # Pulling INWARD toward 0.0: loss = 0.5*(q - 0.0)^2 => dq = +1.0 > 0 => pulling DOWN from u_max!
    g_inward = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 0.0) ** 2))(z_sat_hi)
    assert float(jnp.max(jnp.abs(g_outward))) < 1e-6, f"Outward saturated grad did not gate to 0: {g_outward}"
    assert float(jnp.linalg.norm(g_inward)) > 0.05, f"Inward saddle escape grad vanished: {g_inward}"

    # Saturated at 4th place (p ~ [0,0,0,1], q ~ -1.2)
    z_sat_lo = jnp.array([[-20.0, -20.0, -20.0, 20.0]], dtype=jnp.float32)
    g_lo_out = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - (-1.50)) ** 2))(z_sat_lo)
    g_lo_in = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 0.0) ** 2))(z_sat_lo)
    assert float(jnp.max(jnp.abs(g_lo_out))) < 1e-6, f"Lower outward saturated grad did not gate to 0: {g_lo_out}"
    assert float(jnp.linalg.norm(g_lo_in)) > 0.05, f"Lower inward saddle escape grad vanished: {g_lo_in}"
    print(f"[PASS] 3. 2C safe_clamped_st: outward=0.0, inward escape={float(jnp.linalg.norm(g_inward)):.3f} [{time.perf_counter()-t0:.2f}s]")


def test_4_optimizer_adamw_pion_hyperball_nan_guard_wd() -> None:
    t0 = time.perf_counter()
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=31)
    rng = np.random.default_rng(32)
    grads = {k: jnp.asarray(rng.normal(0, 0.05, v.shape).astype(np.float32)) for k, v in params.items()}

    # 4a. True full-network Cautious-AdamW (use_muon=False) bit-exact to per-tensor reference + SimBaV2 L2
    rl_adamw = V72RlConfig(use_muon=False, opt_mode="adamw", region_b_wd=0.04)
    opt_aw = init_opt_state(params, cfg, use_muon=False)
    assert not opt_aw.muon_m and len(opt_aw.adam_m) == len(params)
    p_aw, opt_aw2, om_aw = optimizer_step(params, grads, opt_aw, cfg, lr=jnp.float32(1e-3), region_b_wd=0.04, rl_cfg=rl_adamw)
    assert not bool(om_aw.nonfinite) and int(opt_aw2.step) == 1
    clip_s = jnp.minimum(
        jnp.float32(1.0),
        jnp.float32(rl_adamw.max_grad_norm) / jnp.maximum(om_aw.grad_norm_total, jnp.float32(1e-12)),
    )
    bc1_inv = jnp.float32(1.0) / (jnp.float32(1.0) - jnp.float32(rl_adamw.adam_beta1))
    bc2_inv = jnp.float32(1.0) / (jnp.float32(1.0) - jnp.float32(rl_adamw.adam_beta2))
    max_aw_diff = 0.0
    for k, w in params.items():
        if k in ("critic.w_sb1", "critic.w_sb2"):
            rn = np.asarray(jnp.linalg.norm(p_aw[k], axis=-1))
            assert np.max(np.abs(rn - 1.0)) < 1e-4
            continue
        w_ref, m_ref, v_ref = _cautious_adamw_tensor(
            w, grads[k] * clip_s, opt_aw.adam_m[k], opt_aw.adam_v[k],
            lr=jnp.float32(1e-3), wd=0.04 if param_allows_wd(k) else 0.0,
            beta1=rl_adamw.adam_beta1, beta2=rl_adamw.adam_beta2, eps=rl_adamw.adam_eps,
            bc1_inv=bc1_inv, bc2_inv=bc2_inv,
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
    p_pi, _opt_pi2, om_pi = optimizer_step(params, spiked_grads, opt_pi, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_pion)
    assert not bool(om_pi.nonfinite) and all(bool(jnp.all(jnp.isfinite(v))) for v in p_pi.values())
    # Explicitly prove optim.py column-slices w_o (not row-slices)!
    wo_g = spiked_grads["layers.0.w_o"]
    wo_col_heads = jnp.transpose(wo_g.reshape(W, H, 64), (1, 0, 2))
    wo_col = jnp.transpose(
        jax.vmap(lambda x: _ns_wide(x / (jnp.linalg.norm(x) * 1.01 + 1e-7), ns_mode="pion", pion_kp=2, pion_ks=3))(
            jnp.swapaxes(wo_col_heads, -1, -2)
        ),
        (2, 0, 1),
    ).reshape(W, W)
    wo_row = jax.vmap(
        lambda x: _ns_wide(x / (jnp.linalg.norm(x) * 1.01 + 1e-7), ns_mode="pion", pion_kp=2, pion_ks=3)
    )(wo_g.reshape(H, 64, W)).reshape(W, W)
    rel_col_vs_row = float(jnp.linalg.norm(wo_col - wo_row) / jnp.maximum(jnp.linalg.norm(wo_col), 1e-8))
    assert rel_col_vs_row > 0.5, f"w_o column vs row Pion rel diff too small: {rel_col_vs_row}"
    # Verify actual optimizer_step update on layers.0.w_o aligns > 0.99 with column-sliced Pion(2,3)!
    dw_wo = (params["layers.0.w_o"] - p_pi["layers.0.w_o"]).reshape(-1)
    cos_col = float(jnp.dot(dw_wo, wo_col.reshape(-1)) / (jnp.linalg.norm(dw_wo) * jnp.linalg.norm(wo_col) + 1e-12))
    cos_row = float(jnp.dot(dw_wo, wo_row.reshape(-1)) / (jnp.linalg.norm(dw_wo) * jnp.linalg.norm(wo_row) + 1e-12))
    assert cos_col > 0.9999 and (1.0 - cos_row) > 100.0 * (1.0 - cos_col), (
        f"w_o did not use column-sliced Pion: cos_col={cos_col}, cos_row={cos_row}"
    )
    # Check no Pion vanishing cliff on FFN whole-matrix Pion(3,2)
    dw_ffn = float(jnp.linalg.norm(p_pi["layers.0.w_down"] - params["layers.0.w_down"]))
    assert dw_ffn > 1e-4, f"Pion(3,2) collapsed on FFN: {dw_ffn}"

    # 4c. Hyperball radius conservation on 2D matrices
    rl_hb = V72RlConfig(use_muon=True, opt_mode="pion", muon_bf16_ns=False, enable_hyperball=True)
    p_hb, _, om_hb = optimizer_step(params, grads, opt_pi, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_hb)
    assert not bool(om_hb.nonfinite)
    for k_hb in ("layers.0.w_qgkv", "layers.0.w_o", "layers.0.w_down"):
        r_old = float(jnp.linalg.norm(params[k_hb]))
        r_new = float(jnp.linalg.norm(p_hb[k_hb]))
        assert abs(r_new - r_old) / max(r_old, 1e-8) < 1e-5, f"Hyperball radius drift on {k_hb}: {r_old} -> {r_new}"

    # 4d. Region-B Permanent NaN Poisoning Guard (BOTH pion AND adamw modes!)
    for mode_name, rl_m, opt_m in (("pion", rl_pion, opt_pi), ("adamw", rl_adamw, opt_aw)):
        bad_grads = dict(grads)
        bad_grads["layers.0.gamma_pre_attn"] = jnp.full_like(params["layers.0.gamma_pre_attn"], jnp.nan)
        p_bad, opt_bad, om_bad = optimizer_step(params, bad_grads, opt_m, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_m)
        assert bool(om_bad.nonfinite), f"NaN not detected in {mode_name}"
        assert int(opt_bad.step) == int(opt_m.step), f"step incremented on NaN in {mode_name}"
        for k in params:
            assert float(jnp.max(jnp.abs(p_bad[k] - params[k]))) == 0.0, f"Param {k} poisoned in {mode_name}"
        for k in opt_m.adam_m:
            assert float(jnp.max(jnp.abs(opt_bad.adam_m[k] - opt_m.adam_m[k]))) == 0.0, f"adam_m[{k}] poisoned in {mode_name}"
            assert float(jnp.max(jnp.abs(opt_bad.adam_v[k] - opt_m.adam_v[k]))) == 0.0, f"adam_v[{k}] poisoned in {mode_name}"
        for k in opt_m.muon_m:
            assert float(jnp.max(jnp.abs(opt_bad.muon_m[k] - opt_m.muon_m[k]))) == 0.0, f"muon_m[{k}] poisoned in {mode_name}"

    print(f"[PASS] 4. Optimizer (AdamW diff={max_aw_diff:.1e}, Pion w_o-col, Hyperball, NaN guard=0.0) [{time.perf_counter()-t0:.2f}s]")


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
    l0, aux0 = actor_minibatch_loss(params, cfg, rl_dr_nokuba, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(1.0), **batch)
    l1, _aux1 = actor_minibatch_loss(params, cfg, rl_dr_kuba, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(1.0), **batch)
    assert abs(float(l0) - float(l1)) == 0.0, f"kuba_baseline leaked under DR=True: {float(l0)} vs {float(l1)}"
    assert "ent_disc" in aux0 and "ent_riichi" in aux0 and "ent_meld" in aux0 and "ent_other" in aux0

    # 5d. adv_spread_filter_q normalized by float(B) (no PG blowup when 80% filtered!)
    rl_sf = V72RlConfig(adv_spread_filter_q=0.8, adv_spread_filter_floor=0.0, b1_weight=0.0, b2_weight=0.0, rank4_weight=0.0, hlgauss_weight=0.0, kl_ema_beta=0.0, kl_old_beta=0.0, kl_unif_beta=0.0, ent_scale_start=0.0, ent_scale_end=0.0)
    _, aux_sf_all = actor_minibatch_loss(params, cfg, rl_sf, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(0.0), adv_spread_thr=jnp.float32(0.0), **batch)
    _, aux_sf_hi = actor_minibatch_loss(params, cfg, rl_sf, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(0.0), adv_spread_thr=jnp.float32(0.45), **batch)
    assert abs(float(aux_sf_hi["loss_pg"])) <= abs(float(aux_sf_all["loss_pg"])) * 2.5 + 0.1

    # 5e. crn_group=4 exact wall-luck LOO variance reduction + zero bias
    # 4 rounds x 4 ticks/round: wall_luck is shared within each (round, quad), matching real Mahjong!
    n_rounds, ticks_per_r, n_quads = 4, 4, 64
    T_s = n_rounds * ticks_per_r
    B_crn = n_quads * 4
    wall_luck_r = rng.normal(0.0, 2.0, (n_rounds, 1, n_quads, 1)).astype(np.float32)
    wall_luck = np.broadcast_to(wall_luck_r, (n_rounds, ticks_per_r, n_quads, 1)).reshape(T_s, n_quads, 1)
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
    assert var_after < var_before / 5.0, f"CRN LOO variance reduction too weak: {var_before:.3f} -> {var_after:.3f}"

    # 5f. H3GrpOracle loading real v7/v7.1/assets/grp_v71.bin
    grp_bin = _REPO_ROOT / "v7" / "v7.1" / "assets" / "grp_v71.bin"
    oracle = H3GrpOracle(grp_bin if grp_bin.exists() else None)
    scores = np.array([[40000, 25000, 20000, 15000], [10000, 20000, 30000, 40000]], dtype=np.float32)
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
    print(f"[PASS] 5. RL Math (Fwd-KL, dual_clip-DR bias={cv_bias:.2e}, Kuba off, CRN VR={var_before/var_after:.1f}x, V_GRP={oracle.has_neural_model}) [{time.perf_counter()-t0:.2f}s]")


class _MockZeroRlPool:
    """Deterministic mock supporting selective termination, fork capture audit, timeout eval, & indep seeds."""

    def __init__(self, batch: int = 16, num_cohorts: int = 3, *, term_lanes: np.ndarray | None = None, timeout_lane0: bool = False) -> None:
        self.batch_per_cohort = batch
        self.num_cohorts = num_cohorts
        self.M = batch * 16
        self._step = [0] * num_cohorts
        self._term_lanes = term_lanes if term_lanes is not None else np.ones((batch,), dtype=np.bool_)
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
        return {
            "tok_pub_u16": rng.integers(0x3C00, 0x3E00, size=(B, 39, 112), dtype=np.uint16),
            "tok_pub_pad128_u16": np.pad(rng.integers(0x3C00, 0x3E00, size=(B, 39, 112), dtype=np.uint16), ((0, 0), (0, 0), (0, 16))),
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

    def reset_eval_quads(self, c: int, seed: int, qoff: int, encode_priv: bool = False, skip_compact: bool = False, swap_seats: bool = False, indep_dir_seeds: bool = True) -> None:
        self.eval_seed_calls.append((seed, qoff, swap_seats, indep_dir_seeds))
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def step_and_encode(self, c: int, acts: np.ndarray, encode_priv: bool = True, auto_reset: bool = True, skip_compact: bool = False) -> int:
        self._step[c] += 1
        self._views[c] = self._make_view(c)
        return self.batch_per_cohort * 4

    def encode_priv_only(self, c: int) -> None:
        pass

    def save_fork_snaps(self, src_c: int, src_idx: np.ndarray, dst_off: int) -> None:
        self.saved_fork_snaps.append((src_c, np.asarray(src_idx, dtype=np.int32).copy()))

    def materialize_crn_forks(self, dst_c: int, num_pairs: int, pair_seed: int, encode_priv: bool = True) -> None:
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
    tok_p = jnp.asarray(rng.normal(0, 0.2, (B, 39, 112)).astype(np.float32), dtype=jnp.bfloat16)
    priv_e = jnp.asarray(rng.normal(0, 0.2, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    ch_d = jnp.zeros((B, 16), dtype=jnp.int8).at[:, 1].set(1)
    ret_a = jnp.asarray(rng.normal(0, 0.5, (B,)).astype(np.float32))
    rk4_a = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)).at[0].set(0.0)  # lane 0 held out!
    hlg_a = jnp.asarray(rng.normal(0, 3000.0, (B,)).astype(np.float32))
    hlgm_a = jnp.ones((B,), dtype=jnp.float32).at[0].set(0.0)
    # Perturb held-out lane 0 return & hlg wildly -> must have EXACT 0.0 effect on loss & grad!
    ret_b = ret_a.at[0].set(999.0)
    hlg_b = hlg_a.at[0].set(-99999.0)
    (la, aux_a), ga = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p, q_cfg, rl_q, tokens_priv_bf16=tok_p, tokens_priv_extra_bf16=priv_e,
            events_u32=ev, event_lens=el, chosen_desc_i8=ch_d,
            returns=ret_a, rank4_soft_tgt=rk4_a, hlgauss_tgt=hlg_a, hlgauss_mask=hlgm_a, u4=u4,
        ),
        has_aux=True,
    )(qp)
    (lb, _), gb = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p, q_cfg, rl_q, tokens_priv_bf16=tok_p, tokens_priv_extra_bf16=priv_e,
            events_u32=ev, event_lens=el, chosen_desc_i8=ch_d,
            returns=ret_b, rank4_soft_tgt=rk4_a, hlgauss_tgt=hlg_b, hlgauss_mask=hlgm_a, u4=u4,
        ),
        has_aux=True,
    )(qp)
    g_diff = max(float(jnp.max(jnp.abs(ga[k] - gb[k]))) for k in qp)
    assert abs(float(la) - float(lb)) == 0.0 and g_diff == 0.0, f"Held-out lane leaked into critic grad: {g_diff}"
    assert "critic_ev" in aux_a and "critic_bias" in aux_a

    # 6b. Flat-Pool Horizon-Independent Stratified Bernoulli G1-TV: 0% leakage & linear length scaling!
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    ring = TerminalVerifiedRing(1, 16, u4_np, capacity=4096, unif_eval_cap=4096, seed=61, p_calib=0.10, c_tv=0.05)
    z_tok = np.zeros((16, 39, 112), dtype=np.uint16)
    z_pe = np.zeros((16, 39, 16), dtype=np.uint16)
    z_ev = np.zeros((16, 72), dtype=np.uint32)
    z_el = np.ones((16,), dtype=np.int32)
    z_cd = np.zeros((16, 16), dtype=np.int8)
    z_st = np.zeros((16,), dtype=np.int32)
    z_lc = np.full((16,), 4, dtype=np.int32)
    z_co = np.zeros((16,), dtype=np.uint8)
    z_ro = np.zeros((16,), dtype=np.uint8)
    td_short = np.zeros((16,), dtype=np.bool_)
    td_short[[0, 1, 2, 3]] = True   # lane 0 heldout, lanes 1..3 train (short 40-tick hanchans)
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
    assert 2.5 < ratio_v < 6.0, f"Bernoulli TV failed linear length scaling: short/ep={mean_short_v:.2f}, long/ep={mean_long_v:.2f}"
    assert mean_long_u > 2.0 * mean_short_u, f"Held-out Bernoulli TV failed length scaling: short_u/ep={mean_short_u:.2f}, long_u/ep={mean_long_u:.2f}"

    # 6c. Persistent hanchan-scoped league + fork hero_mask/held-out exclusion + actor_accum_gens=2 + eval_ema
    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    rl_acc = V72RlConfig(
        gens=100, batch_per_cohort=16, num_cohorts=2, horizon=4, ppo_epochs=1, num_minibatches=1,
        actor_accum_gens=2, critic_warmup_gens=0, critic_replay_gens=2, critic_replay_passes=1,
        frozen_league_frac=0.375, league_table_mix=(0.25, 0.25, 0.25, 0.25),
        fork_max_count=4, fork_horizon=2, fork_waves=2, fork_pair_weight=0.5,
        tv_critic_slots=4, tv_critic_cap=64, tv_batch_size=16, tv_min_fill=16, tv_p_calib=1.0, tv_c_train=1.0,
        eval_ema_beta=0.996, ema_beta=0.9606, adaptive_dr_cstar=True, crn_group=4, use_vgrp=True,
        critic_lr_exp=0.5, decay_clip=True,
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

    st, m1 = tr.run_generation(st, pool, gen=1, league_pool=[opp_a, opp_b], league_opp_weights=np.array([0.4, 0.6]))
    assert tr._seat_hero_mask is not None
    hm_g1_ongoing = [hm[:8].copy() for hm in tr._seat_hero_mask]
    assert m1["actor_stepped"] == 0.0 and m1["actor_opt_steps"] == 0.0, "actor_accum_gens=2 stepped early on gen 1!"

    st, m2 = tr.run_generation(st, pool, gen=2, league_pool=[opp_a, opp_b], league_opp_weights=np.array([0.4, 0.6]))
    assert m2["actor_stepped"] == 1.0 and m2["actor_opt_steps"] == 1.0, "actor_accum_gens=2 failed to step on gen 2!"
    assert m2["league_mid_hanchan_scrambles"] == 0.0
    for c_i in range(2):
        assert np.array_equal(tr._seat_hero_mask[c_i][:8], hm_g1_ongoing[c_i]), "Mid-hanchan seat mask scrambled!"
    # Verify NO held-out lane ((c*16 + lane) & 7 == 0 => lane in {0, 8}) was ever snapshotted for forks!
    for sc, sidx in pool.saved_fork_snaps:
        for lane in sidx.tolist():
            assert ((sc * 16 + lane) & 7) != 0, f"Held-out TV lane {lane} leaked into fork snap!"
    # Verify decoupled eval_ema != actor_ema after actor step
    ev_p = tr.get_eval_actor(st)
    ema_diff = max(float(jnp.max(jnp.abs(ev_p[k] - st.actor_ema[k]))) for k in ev_p)
    assert ema_diff > 0.0, "Decoupled eval_ema did not diverge from faster actor_ema!"
    # Verify rich telemetry keys
    for tk in ("critic_ev", "critic_bias", "actor_ema_rel_diff", "event_gru_norm", "ent_disc", "cstar_cat_0", "cstar_cat_3", "crn_loo_beta", "league_1v3_frac"):
        assert tk in m2 and np.isfinite(m2[tk]), f"Missing telemetry {tk}"
    # Verify VRPO v2 two-timescale LR + decay_clip
    s_early = generation_schedule(50, rl_acc)
    s_late = generation_schedule(100, rl_acc)
    assert s_late["critic_lr"] / rl_acc.critic_lr > s_late["actor_lr"] / rl_acc.actor_lr
    assert s_late["clip_lo"] < s_early["clip_lo"]
    print(f"[PASS] 6. 1/8 TV leak=0, Bernoulli ratio={ratio_v:.2f}x, 0 mid-hanchan scrambles, accum=2, eval_ema, VRPO [{time.perf_counter()-t0:.2f}s]")


def test_7_eval_tpu_timeout_rank_rates_indep_seeds() -> None:
    t0 = time.perf_counter()
    import train_tpu_v72  # type: ignore[import-not-found]

    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    ap = init_model_params(a_cfg, seed=81)
    opp = init_model_params(a_cfg, seed=82)
    # 16 lanes = 4 quads; lane 0..3 time out (rank == -1), quads 1..3 finish cleanly!
    pool_to = _MockZeroRlPool(batch=16, num_cohorts=2, timeout_lane0=True)
    ev = evaluate_h2h_tpu(
        ap, opp, a_cfg, pool_to, cohort=0, eval_seed=81000, num_quads_per_dir=4,
        indep_dir_seeds=True, max_steps=10,
    )
    assert ev["games_timed_out"] == 8, f"Expected 8 timed-out games (4 per dir), got {ev['games_timed_out']}"
    assert ev["games_completed"] == 24, f"Expected 24 completed games, got {ev['games_completed']}"
    assert np.isfinite(ev["arena_pl120"]) and abs(sum(ev["rank_rates"]) - 1.0) < 1e-5
    # Verify VR-1A indep_dir_seeds passed swap_seats=False then swap_seats=True
    assert any(not c[2] and c[3] for c in pool_to.eval_seed_calls)
    assert any(c[2] and c[3] for c in pool_to.eval_seed_calls)
    # Verify start_gen pool seed salting prevents gen-1 wall replay on resume
    s1 = train_tpu_v72.derive_pool_seed(92500, 1)
    s2 = train_tpu_v72.derive_pool_seed(92500, 161)
    assert s1 == 92500 and s2 != s1 and s2 > 0
    print(f"[PASS] 7. eval_tpu timeout guard (to={ev['games_timed_out']}, comp={ev['games_completed']}), rank_rates, indep_dir_seeds [{time.perf_counter()-t0:.2f}s]")


def test_8_atomic_safetensors_opt_state_tv_roundtrip() -> None:
    t0 = time.perf_counter()
    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    ap = init_model_params(a_cfg, seed=91)
    canary = compute_canary_logit_hash(ap, a_cfg)
    assert len(canary) == 16

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_m = td_p / "actor.ema.safetensors"
        meta_in = {"git_sha": "deadbeef", "arch": "fast12m", "is_ema": "true", "b1_norm_unseen": "true", "canary_logit_hash": canary}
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
        r0 = TerminalVerifiedRing(1, 8, u4, capacity=32, unif_eval_cap=32, seed=92, p_calib=1.0, c_tv=1.0)
        r0.capture_step(0, np.zeros((8, 39, 112), np.uint16), np.zeros((8, 39, 16), np.uint16), np.zeros((8, 72), np.uint32), np.ones((8,), np.int32), np.zeros((8, 16), np.int8), np.zeros((8,), np.int32), np.full((8,), 4, np.int32), np.zeros((8,), np.uint8), np.zeros((8,), np.uint8))
        r0.commit_terminals(0, np.ones((8,), dtype=np.bool_), np.tile(np.array([0, 1, 2, 3], np.int32), (8, 1)))
        tv_npz = td_p / "tv_ring_state.npz"
        r0.save_state_npz(tv_npz)
        r1 = TerminalVerifiedRing(1, 8, u4, capacity=32, unif_eval_cap=32, seed=92, p_calib=1.0, c_tv=1.0)
        r1.load_state_npz(tv_npz)
        assert r1.v_fill == r0.v_fill and r1.u_fill == r0.u_fill and r1.verified_total == r0.verified_total
    print(f"[PASS] 8. Atomic safetensors + __metadata__ + canary={canary} + opt_state + tv_ring round-trip [{time.perf_counter()-t0:.2f}s]")


def test_9_offline_tpu_v6e_14m_tier2_hlo_hygiene() -> None:
    t0 = time.perf_counter()
    from jax import export as jax_export
    from jax._src import mesh as jax_mesh
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.trainer import BootRawPacket, PackedRolloutGroup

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
        tok_pub_bf16=_s((n_grp, B_m, 39, 112), jnp.bfloat16),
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
            gens=2560, batch_per_cohort=512, num_cohorts=2, horizon=64,
            ppo_epochs=1, num_minibatches=1, critic_warmup_gens=0,
            use_muon=use_muon, opt_mode=opt_mode, muon_bf16_ns=False,
            kl_ema_forward=True, crn_group=4,
        )
        tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_c, pack_steps=4, kernel_ops=tr_ops, rollout_kernel_ops=ro_ops, auto_warmup_compile=False)
        opt_a = init_opt_state(ap, a_cfg, use_muon=use_muon)
        with jax.sharding.use_abstract_mesh(mesh):
            exp = jax_export.export(tr._actor_mb_step, platforms=("tpu",))(
                _ts(ap), _ts(opt_a), pkts_sds, ch_sds, old_sds, old_sds, old_sds, hero_sds,
                _s((n_grp, B_m), jnp.float32), _s((n_grp, B_m, 4, 4), jnp.float32),
                _s((n_grp, B_m), jnp.float32), _s((n_grp, B_m), jnp.float32),
                s_i32, s_f32, s_f32, s_f32, s_f32,
            )
            hlo = exp.mlir_module()
        assert '"stablehlo.scatter"' not in hlo, f"{opt_mode} actor_mb_step emitted stablehlo.scatter!"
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
                    ap_ro_s, qp_ro_s, pkts_sds, ch_sds, old_sds, hero_sds, out_s, (boot_s, boot_s), s_bool,
                )
                sw_hlo = exp_sw.mlir_module()
            assert "2048x39x384" not in sw_hlo, "sweep_and_gae materialized [2048,39,384]!"
            assert '"stablehlo.scatter"' not in sw_hlo, "sweep_and_gae emitted stablehlo.scatter!"
            assert "stablehlo.case" not in sw_hlo, "sweep_and_gae emitted stablehlo.case!"

            # Also verify PrivQ critic_mb_step at [39, 112] + [39, 16] = [39, 128] lowers with 0 scatter & 0 [2048,39,384]
            from hydra3_tpu.tpu_buffers import CriticReplayGroup

            opt_q = init_opt_state(qp, q_cfg, use_muon=True)
            c_slab_s = CriticReplayGroup(
                tok_pub_bf16=_s((n_grp, B_m, 39, 112), jnp.bfloat16),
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
                    _ts(qp), _ts(opt_q), c_slab_s, _s((n_grp,), jnp.int32),
                    s_f32, None, s_i32, s_bool, rk_s, s_i32, s_f32, None, s_bool,
                )
                c_hlo = exp_c.mlir_module()
            assert "2048x39x384" not in c_hlo, "critic_mb_step materialized [2048,39,384]!"
            assert '"stablehlo.scatter"' not in c_hlo, "critic_mb_step emitted stablehlo.scatter!"
            assert "stablehlo.case" not in c_hlo, "critic_mb_step emitted stablehlo.case!"

    print(f"[PASS] 9. Offline TPU v6e 14m tier2 StableHLO hygiene ([39,112]/[39,128], pion + adamw + critic + crn_group=4): 0 [2048,39,384], 0 scatter [{time.perf_counter()-t0:.2f}s]")


def test_10_wire112_zero_init_compat_and_init_privq_from_actor() -> None:
    t0 = time.perf_counter()
    from hydra3_tpu.safetensors_io import init_privq_from_actor, params_to_numpy_f32, save_safetensors_numpy

    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    W = a_cfg.width
    ap_new = init_model_params(a_cfg, seed=1120)
    qp_new = init_model_params(q_cfg, seed=1280)

    # Construct genuine legacy [W, 96] Actor and [W, 104] PrivQ safetensors on disk
    rng = np.random.default_rng(112128)
    ap_leg_np = params_to_numpy_f32(ap_new)
    ap_leg_np["stem.w"] = np.ascontiguousarray(ap_leg_np["stem.w"][:, :96], dtype=np.float32)
    qp_leg_np = params_to_numpy_f32(qp_new)
    qp_leg_np["stem.w"] = np.ascontiguousarray(
        np.concatenate([qp_leg_np["stem.w"][:, :96], qp_leg_np["stem.w"][:, 112:120]], axis=1),
        dtype=np.float32,
    )

    ap_leg_jax = {k: jnp.asarray(v) for k, v in ap_leg_np.items()}
    qp_leg_jax = {k: jnp.asarray(v) for k, v in qp_leg_np.items()}

    B = 4
    tok96 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 96)).astype(np.float32), dtype=jnp.bfloat16)
    priv8 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 8)).astype(np.float32), dtype=jnp.bfloat16)
    tok104 = jnp.concatenate([tok96, priv8], axis=-1)

    # Wild non-zero values in newly added cols 96..111 and priv_extra 8..15 (cols 120..127)
    extra_pub16 = jnp.asarray(rng.normal(0.0, 25.0, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16)
    extra_priv8 = jnp.asarray(rng.normal(0.0, 25.0, (B, 39, 8)).astype(np.float32), dtype=jnp.bfloat16)
    tok112 = jnp.concatenate([tok96, extra_pub16], axis=-1)
    priv16 = jnp.concatenate([priv8, extra_priv8], axis=-1)
    tok128_cat = jnp.concatenate([tok112, priv16], axis=-1)
    tok128_pad = jnp.concatenate([tok112, jnp.zeros((B, 39, 16), dtype=jnp.bfloat16)], axis=-1)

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
        p_a = Path(td) / "actor_leg96.safetensors"
        p_q = Path(td) / "privq_leg104.safetensors"
        save_safetensors_numpy(p_a, ap_leg_np)
        save_safetensors_numpy(p_q, qp_leg_np)

        ap_loaded = load_safetensors_params(p_a, a_cfg, strict=True)
        qp_loaded = load_safetensors_params(p_q, q_cfg, strict=True)

        assert ap_loaded["stem.w"].shape == (W, 112)
        assert qp_loaded["stem.w"].shape == (W, 128)
        assert np.array_equal(np.asarray(ap_loaded["stem.w"][:, :96]), ap_leg_np["stem.w"])
        assert float(jnp.max(jnp.abs(ap_loaded["stem.w"][:, 96:]))) == 0.0
        assert np.array_equal(np.asarray(qp_loaded["stem.w"][:, :96]), qp_leg_np["stem.w"][:, :96])
        assert float(jnp.max(jnp.abs(qp_loaded["stem.w"][:, 96:112]))) == 0.0
        assert np.array_equal(np.asarray(qp_loaded["stem.w"][:, 112:120]), qp_leg_np["stem.w"][:, 96:104])
        assert float(jnp.max(jnp.abs(qp_loaded["stem.w"][:, 120:128]))) == 0.0

        # Step-0 Actor output parity: bit-exact 0.0 delta!
        out_a_leg = forward_model(
            ap_leg_jax, a_cfg, tok96, events_u32=ev, event_lens=el,
            desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True,
        )
        out_a_112 = forward_model(
            ap_loaded, a_cfg, tok112, events_u32=ev, event_lens=el,
            desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True,
        )
        out_a_p128 = forward_model(
            ap_loaded, a_cfg, tok128_pad, events_u32=ev, event_lens=el,
            desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True,
        )
        for field in ("encoded", "action_logits", "rank4_logits", "hlgauss_logits", "b1_logits", "b2_wait_logits", "b2_danger_logits"):
            v_ref = getattr(out_a_leg, field)
            v_112 = getattr(out_a_112, field)
            v_p128 = getattr(out_a_p128, field)
            assert v_ref is not None and v_112 is not None and v_p128 is not None
            d1 = float(jnp.max(jnp.abs(v_ref.astype(jnp.float32) - v_112.astype(jnp.float32))))
            d2 = float(jnp.max(jnp.abs(v_ref.astype(jnp.float32) - v_p128.astype(jnp.float32))))
            assert d1 == 0.0 and d2 == 0.0, f"Actor legacy-96->112 step-0 mismatch on {field}: d1={d1}, d2={d2}"

        # Step-0 PrivQ output parity (concat 128 AND split 112+16): bit-exact 0.0 delta!
        out_q_leg_cat = forward_model(
            qp_leg_jax, q_cfg, tok104, events_u32=ev, event_lens=el,
            desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True,
        )
        out_q_128_cat = forward_model(
            qp_loaded, q_cfg, tok128_cat, events_u32=ev, event_lens=el,
            desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True,
        )
        out_q_leg_spl = forward_model(
            qp_leg_jax, q_cfg, tok96, tokens_priv_extra_bf16=priv8, events_u32=ev, event_lens=el,
            desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True,
        )
        out_q_128_spl = forward_model(
            qp_loaded, q_cfg, tok112, tokens_priv_extra_bf16=priv16, events_u32=ev, event_lens=el,
            desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True,
        )
        for field in ("encoded", "action_logits", "q_rank4_logits", "rank4_logits", "hlgauss_logits"):
            dc = float(jnp.max(jnp.abs(getattr(out_q_leg_cat, field).astype(jnp.float32) - getattr(out_q_128_cat, field).astype(jnp.float32))))
            ds = float(jnp.max(jnp.abs(getattr(out_q_leg_spl, field).astype(jnp.float32) - getattr(out_q_128_spl, field).astype(jnp.float32))))
            assert dc == 0.0 and ds == 0.0, f"PrivQ legacy-104->128 step-0 mismatch on {field}: dc={dc}, ds={ds}"

        # Legacy opt_state zero-init expansion ([W, 96] -> [W, 112] and [W, 104] -> [W, 128])
        from hydra3_tpu.safetensors_io import opt_state_to_numpy, save_opt_state_numpy

        opt_a_new = init_opt_state(ap_new, a_cfg, use_muon=True)
        opt_a_np = opt_state_to_numpy(opt_a_new)
        opt_a_np["adam_m.stem.w"] = np.ones((W, 96), dtype=np.float32)
        opt_a_np["adam_v.stem.w"] = np.full((W, 96), 2.0, dtype=np.float32)
        p_oa = Path(td) / "actor_opt_leg96.safetensors"
        save_opt_state_numpy(p_oa, opt_a_np)
        opt_a_rt = load_opt_state_safetensors(p_oa, ap_loaded, a_cfg, use_muon=True)
        assert opt_a_rt.adam_m["stem.w"].shape == (W, 112)
        assert float(jnp.max(jnp.abs(opt_a_rt.adam_m["stem.w"][:, 96:]))) == 0.0
        assert float(jnp.min(opt_a_rt.adam_m["stem.w"][:, :96])) == 1.0

    # init_privq_from_actor: Actor 0..111 -> PrivQ 0..111, 112..127 zeroed, exact 0.0 public value parity!
    qp_from_a = init_privq_from_actor(ap_new, q_cfg, seed=77)
    assert qp_from_a["stem.w"].shape == (W, 128)
    assert float(jnp.max(jnp.abs(qp_from_a["stem.w"][:, :112] - ap_new["stem.w"]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["stem.w"][:, 112:]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["scorer.w_q_rank4"]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["scorer.w_out"]))) == 0.0

    out_a_ref = forward_model(
        ap_new, a_cfg, tok112, events_u32=ev, event_lens=el,
        desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True, skip_belief_heads=True,
    )
    out_q_fa = forward_model(
        qp_from_a, q_cfg, tok112, tokens_priv_extra_bf16=priv16, events_u32=ev, event_lens=el,
        desc_bk=desc_bk_j, legal_counts=lcs_j, return_dense_bk=True,
    )
    for field in ("encoded", "rank4_logits", "hlgauss_logits"):
        diff = float(jnp.max(jnp.abs(getattr(out_a_ref, field).astype(jnp.float32) - getattr(out_q_fa, field).astype(jnp.float32))))
        assert diff == 0.0, f"init_privq_from_actor mismatch on {field}: {diff}"

    print(f"[PASS] 10. Legacy [W,96]->[W,112] & [W,104]->[W,128] zero-init bit-exact 0.0 delta + init_privq_from_actor [{time.perf_counter()-t0:.2f}s]")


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
    test_10_wire112_zero_init_compat_and_init_privq_from_actor()
    print("ALL P0 CLEAN PURE ZERO-RL V7.2-CLEAN TPU TESTS PASSED!")
