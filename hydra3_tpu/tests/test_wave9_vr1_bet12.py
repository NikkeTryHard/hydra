"""Fast Wave-9 VR-1 / Bet #1 (4D Δp + K=3 + Kyoku-Stop) / Bet #2 (ASI/PPI) Verification Suite.

Runs strictly on local CPU (`JAX_PLATFORMS=cpu`, < 20s, zero GPU):
1. Madow Systematic PPS unbiasedness (5,000 draws on M=512, P=128): exact fixed size 128,
   strict distinctness, empirical inclusion probabilities within 3 SE, HT IPW mean unbiased (< 0.5%).
2. Full tiny end-to-end `Hydra3TpuTrainer` 3-gen smoke with ALL Wave-9 flags ON on real C++
   `MahCuTpuPool(..., privq_factorization_a=True)` + Default Wave-8.5C OFF comparison + CLI parse.
3. Offline TPU v6e (`AbstractMesh("TPU v6 lite")`) StableHLO hygiene audit of production `14m`
   `tier2` `fork_grad_fn` (K=3, P=168, B_f=256, zero-copy `enc_sb`, 0 `[168,39,384]`, 0 scatter,
   1 shared backbone + 3 `edit_scorer_chosen_sb_vmem`) + HLO scatter-free verification on
   `sweep_and_gae_full` (VR-1C `unify_trunc_head` + `S_spread`) and `actor_mb_step_fn`
   (VR-1A/B/D + `S_spread`). Pass `--full-tpu-export` to also export `sweep_and_gae_full` &
   `actor_mb_step_fn` via TPU v6e Mosaic (~35s total).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
if str(_TPU_PKG_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT / "scripts"))

import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.optim import init_opt_state
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    BootRawPacket,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    StepOutcome,
    madow_systematic_pps,
    make_initial_train_state,
)
from jax import export
from jax._src import mesh as jax_mesh


def _reference_pps_pi(
    scores: np.ndarray, costs: np.ndarray, target_n: int, unif_frac: float
) -> np.ndarray:
    """Independent reference solver for target marginal inclusion probabilities pi_i."""
    M = scores.shape[0]
    P = float(target_n)
    tau = float(unif_frac)
    u = np.maximum(scores.astype(np.float64), 0.0)
    eps_u = max(1.0e-8 * float(np.mean(u)), 1.0e-12)
    a = (u + eps_u) / np.sqrt(np.maximum(costs.astype(np.float64), 1.0e-6))
    lo = P / float(np.sum(a))
    hi = lo
    while float(np.sum(np.minimum(hi * a, 1.0))) < P:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.minimum(mid * a, 1.0))) < P:
            lo = mid
        else:
            hi = mid
    eta = 0.5 * (lo + hi)
    return (1.0 - tau) * np.clip(eta * a, 0.0, 1.0) + tau * (P / float(M))


def test_1_madow_systematic_pps_unbiasedness() -> None:
    t0 = time.perf_counter()
    rng_data = np.random.default_rng(20260901)
    M, P, tau = 512, 128, 0.25
    n_draws = 5000

    # Skewed heterogeneous uncertainty scores (including exact zeros) & live-wall costs
    scores = rng_data.exponential(scale=0.35, size=M)
    scores[:32] = 0.0
    scores[-16:] *= 8.0  # force upper saturation at clip=1.0
    live_walls = rng_data.integers(0, 70, size=M)
    costs = np.maximum(4.0, 0.55 * live_walls + 4.0)

    pi_true = _reference_pps_pi(scores, costs, P, tau)
    assert abs(float(np.sum(pi_true)) - float(P)) < 1.0e-10

    y_corr = 2.0 + 3.5 * scores - 0.05 * costs + rng_data.normal(0.0, 0.5, size=M)
    y_cost = 1.5 + 0.08 * costs + rng_data.normal(0.0, 0.3, size=M)
    y_osc = 1.0 + np.sin(np.arange(M, dtype=np.float64) * 0.13)
    true_means = (float(np.mean(y_corr)), float(np.mean(y_cost)), float(np.mean(y_osc)))

    counts = np.zeros((M,), dtype=np.int64)
    ht_sums = np.zeros((3,), dtype=np.float64)
    max_ipw_seen = 0.0

    rng = np.random.default_rng(20260902)
    t_loop0 = time.perf_counter()
    for _ in range(n_draws):
        sel, ipw = madow_systematic_pps(scores, costs, P, tau, rng)
        assert sel.shape == (P,) and ipw.shape == (P,)
        assert np.unique(sel).size == P, "Madow systematic PPS returned duplicate index!"
        max_w = float(np.max(ipw))
        max_ipw_seen = max(max_ipw_seen, max_w)
        counts[sel] += 1
        ipw64 = ipw.astype(np.float64)
        ht_sums[0] += float(np.dot(ipw64, y_corr[sel])) / float(P)
        ht_sums[1] += float(np.dot(ipw64, y_cost[sel])) / float(P)
        ht_sums[2] += float(np.dot(ipw64, y_osc[sel])) / float(P)
    ms_per_draw = (time.perf_counter() - t_loop0) * 1000.0 / float(n_draws)

    assert max_ipw_seen <= (1.0 / tau) + 1.0e-5, f"IPW exceeded 1/tau bound: {max_ipw_seen}"

    emp_pi = counts.astype(np.float64) / float(n_draws)
    se_pi = np.sqrt(np.maximum(pi_true * (1.0 - pi_true) / float(n_draws), 1.0e-12))
    z_scores = np.abs(emp_pi - pi_true) / se_pi
    frac_within_3se = float(np.mean(z_scores <= 3.0))
    max_z = float(np.max(z_scores))
    assert frac_within_3se >= 0.985, (
        f"Too many bins > 3 SE: frac={frac_within_3se:.4f}, max_z={max_z:.2f}"
    )
    assert max_z < 4.5, f"Outlier empirical inclusion prob z={max_z:.2f}"

    ht_means = ht_sums / float(n_draws)
    rel_errs = [
        abs(ht_means[i] - true_means[i]) / max(abs(true_means[i]), 1.0e-6) for i in range(3)
    ]
    for name, re_i in zip(("corr", "cost", "osc"), rel_errs):
        assert re_i < 0.005, f"HT IPW mean bias on {name}: rel_err={re_i:.4%}"

    print(
        f"[PASS] 1. Madow Systematic PPS ({n_draws} draws, M={M}, P={P}, {ms_per_draw:.3f} ms/draw): "
        f"within_3SE={frac_within_3se:.2%}, max_z={max_z:.2f}, max_ipw={max_ipw_seen:.3f}, "
        f"HT_rel_err=({rel_errs[0]:.3%}, {rel_errs[1]:.3%}, {rel_errs[2]:.3%}) [{time.perf_counter() - t0:.2f}s]"
    )


def test_2_tiny_end_to_end_wave9_and_cli() -> None:
    t0 = time.perf_counter()
    # Tiny config matching HEAD_DIM=64 (W=64, D=2, H=1, F=64, tier1 XLA) for fast < 10s CPU smoke
    a_cfg = V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=2,
        heads=1,
        ff_dim=64,
        is_priv_qcritic=False,
        enable_event_gru=False,
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=2,
        heads=1,
        ff_dim=64,
        is_priv_qcritic=True,
        enable_event_gru=False,
    )

    rl_w9 = V72RlConfig(
        gens=12,
        batch_per_cohort=32,
        num_cohorts=2,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        lr_warmup_gens=2,
        actor_lr=1.0e-4,
        critic_lr=1.0e-4,
        alpha_q_start=0.5,
        alpha_q_end=1.0,
        alpha_q_warmup_gens=2,
        kl_ema_beta=0.02,
        kl_unif_beta=0.0003,
        kl_unif_end=0.00015,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        fork_max_count=16,
        fork_horizon=6,
        fork_waves=4,
        fork_pair_weight=0.5,
        # ALL Wave-9 flags ON:
        privq_factorization_a=True,
        live_vpi=True,
        kuba_baseline=True,
        adaptive_dr_cstar=True,
        fix_qmse_jacobian=True,
        unify_trunc_head=True,
        fork_delta_p=True,
        fork_delta_p_weight=1.0,
        fork_delta_u_weight=0.5,
        fork_triangle_k3=True,
        fork_stop_at_kyoku=True,
        vgrp_for_forks=True,
        fork_asi_ppi=True,
        fork_asi_cand_cap=128,
        fork_asi_unif_frac=0.25,
        schedule_mode="powerlaw",
        lr_power=0.5,
        kl_unif_power=0.3,
        adv_spread_filter_q=0.0,
        adv_spread_filter_floor=0.0,
        adv_spread_min=0.0,
    )

    pool = mext.MahCuTpuPool(_TABLES_DIR, 32, 4, 4, 9001, 0, 16, privq_factorization_a=True)
    assert pool.privq_factorization_a is True
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)

    ap = init_model_params(a_cfg, seed=101)
    qp = init_model_params(q_cfg, seed=102)
    opp = init_model_params(a_cfg, seed=103)
    state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=104)
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_w9, pack_steps=2, seed=105, auto_warmup_compile=False
    )

    last_m: dict[str, float] = {}
    cstar_hist: list[list[float]] = []
    for gen in range(1, 5):
        state, m = trainer.run_generation(state, pool, gen=gen, league_opp=opp)
        last_m = m
        assert m["nonfinite"] == 0.0, f"Gen {gen} nonfinite!"
        assert np.isfinite(m["actor/loss_total"]) and np.isfinite(m["critic/loss_critic"])
        assert np.isfinite(m["fork_loss"])
        assert m["ep0_init_kl"] < 1.0e-4, f"Gen {gen} ep0_init_kl={m['ep0_init_kl']}"
        assert m["fork_dp_l1"] > 0.0 and np.isfinite(m["fork_dp_l1"]), (
            f"Gen {gen} fork_dp_l1={m['fork_dp_l1']}"
        )
        assert m["fork_asi_ess"] > 0.0 and np.isfinite(m["fork_asi_ess"])
        keep_f = m["adv_spread_keep_frac"]
        assert abs(keep_f - 1.0) < 1e-6, f"Gen {gen} adv_spread_keep_frac={keep_f} != 1.0"
        assert np.isfinite(m["adv_spread_thr"]) and m["adv_spread_thr"] >= 0.0
        cats = [m[f"cstar_cat_{k}"] for k in range(4)]
        assert all(0.0 <= c <= 1.0 and np.isfinite(c) for c in cats), f"Invalid cstar_cat: {cats}"
        cstar_hist.append(cats)

    assert any(abs(c - 1.0) > 1.0e-5 for row in cstar_hist for c in row), (
        f"cstar_cat never updated: {cstar_hist}"
    )

    # Verify Default Wave-8.5C OFF invariants (exact 9-tuple sweep, 17-arg actor, 9-tuple fork, privq_fac_a=False)
    rl_def = V72RlConfig(
        gens=12,
        batch_per_cohort=32,
        num_cohorts=2,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        frozen_league_frac=0.25,
        fork_max_count=16,
        fork_horizon=4,
        fork_waves=4,
        fork_pair_weight=0.5,
    )
    assert not any(
        getattr(rl_def, f)
        for f in (
            "privq_factorization_a",
            "live_vpi",
            "kuba_baseline",
            "adaptive_dr_cstar",
            "fix_qmse_jacobian",
            "unify_trunc_head",
            "fork_delta_p",
            "fork_triangle_k3",
            "fork_stop_at_kyoku",
            "fork_asi_ppi",
        )
    )
    assert rl_def.schedule_mode == "cosine" and rl_def.adv_spread_filter_q == 0.0
    tr_def = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_def, pack_steps=2, seed=105, auto_warmup_compile=False
    )
    assert tr_def._fork_shapes(use_2c=True) == (16, 16, 2) and tr_def._asi_cand_cap == 0

    # Verify Wave-9 sweep_and_gae_full HLO is scatter-free & case-free even on tiny CPU XLA lowering
    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    ng_t, Bm_t, Bc_t = 8, 64, 32
    pkts_t = PackedRolloutGroup(
        tok_pub_bf16=_s((ng_t, Bm_t, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((ng_t, Bm_t, 39, 16), jnp.bfloat16),
        events_u32=_s((ng_t, Bm_t, 72), jnp.uint32),
        event_lens=_s((ng_t, Bm_t), jnp.int32),
        desc_bk=_s((ng_t, Bm_t, 32, 16), jnp.int8),
        legal_counts=_s((ng_t, Bm_t), jnp.int32),
        b1_cd1_u8=_s((ng_t, Bm_t, 4, 37), jnp.uint8),
        b2_wait_u32=_s((ng_t, Bm_t, 3, 2), jnp.uint32),
        b2_danger_u32=_s((ng_t, Bm_t, 3, 2), jnp.uint32),
        actor_seat=_s((ng_t, Bm_t), jnp.int32),
    )
    out_t = StepOutcome(
        term_done=_s((16, Bc_t), jnp.bool_),
        kyoku_done=_s((16, Bc_t), jnp.bool_),
        term_rank4=_s((16, Bc_t, 4), jnp.int32),
        ds4_pts=_s((16, Bc_t, 4), jnp.float32),
    )
    boot_t = tuple(
        BootRawPacket(
            tok_pub_pad128_u16=_s((Bc_t, 39, 128), jnp.uint16),
            priv_extra_u16=_s((Bc_t, 39, 16), jnp.uint16),
            events_u32=_s((Bc_t, 72), jnp.uint32),
            event_lens=_s((Bc_t,), jnp.int32),
            actor_seat=_s((Bc_t,), jnp.int32),
            desc_bk=_s((Bc_t, 32, 16), jnp.int8),
            legal_counts=_s((Bc_t,), jnp.int32),
            boot_beh_lp=_s((Bc_t, 32), jnp.float32),
        )
        for _ in range(2)
    )
    sw_hlo = trainer._sweep_and_gae_full.lower(
        _tsds(state.actor_ema),
        _tsds(state.privq_ema),
        pkts_t,
        _s((ng_t, Bm_t), jnp.int32),
        _s((ng_t, Bm_t, 32), jnp.float32),
        _s((ng_t, Bm_t), jnp.bool_),
        out_t,
        boot_t,
        _s((), jnp.bool_),
    ).as_text("stablehlo")
    assert sw_hlo.count('"stablehlo.scatter"') == 0, "Wave-9 sweep_and_gae emitted scatter!"
    assert sw_hlo.count("stablehlo.case") == 0

    # CLI flag parsing check (--wave9-vr-pack + individual flags)
    import train_tpu_v72  # type: ignore[import-not-found]

    old_argv = sys.argv
    try:
        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            _TABLES_DIR,
            "--out-dir",
            "/tmp/unused_w9_cli_check",
            "--wave9-vr-pack",
            "--privq-factorization-a",
            "--fork-stop-at-kyoku",
            "--vgrp-for-forks",
            "--schedule-mode",
            "powerlaw",
        ]
        parsed = train_tpu_v72.parse_args()
        for flag in (
            "live_vpi",
            "adaptive_dr_cstar",
            "fix_qmse_jacobian",
            "unify_trunc_head",
            "fork_delta_p",
            "aivat_in_rl",
            "fork_per_seat_draw_queues",
            "privq_factorization_a",
            "fork_stop_at_kyoku",
        ):
            assert getattr(parsed, flag) is True, f"CLI flag {flag} not enabled!"
        for disabled_flag in ("kuba_baseline", "fork_triangle_k3", "fork_asi_ppi"):
            assert getattr(parsed, disabled_flag) is False, (
                f"Legacy regressive flag {disabled_flag} should stay False in --wave9-vr-pack!"
            )
        assert parsed.schedule_mode == "powerlaw" and parsed.adv_spread_filter_q == 0.0
    finally:
        sys.argv = old_argv

    print(
        f"[PASS] 2. Tiny 3-gen Wave-9 ALL-ON + Default OFF + sweep HLO + CLI parse: "
        f"ep0_kl={last_m['ep0_init_kl']:.2e}, dp_l1={last_m['fork_dp_l1']:.3f}, "
        f"asi_ess={last_m['fork_asi_ess']:.1f}, keep={last_m['adv_spread_keep_frac']:.3f}, "
        f"cstar={[round(x, 3) for x in cstar_hist[-1]]} [{time.perf_counter() - t0:.2f}s]"
    )


def test_3_offline_tpu_v6e_hlo_hygiene(*, full_export: bool = False) -> None:
    t0 = time.perf_counter()
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=2560,
        batch_per_cohort=512,
        num_cohorts=2,
        horizon=64,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        critic_replay_gens=4,
        critic_replay_passes=3,
        frozen_league_frac=0.25,
        fork_max_count=256,
        fork_horizon=16,
        fork_waves=8,
        fork_pair_weight=1.0,
        live_vpi=True,
        kuba_baseline=True,
        adaptive_dr_cstar=True,
        fix_qmse_jacobian=True,
        unify_trunc_head=True,
        fork_delta_p=True,
        fork_triangle_k3=True,
        fork_stop_at_kyoku=True,
        vgrp_for_forks=True,
        fork_asi_ppi=True,
        adv_spread_filter_q=0.0,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=False)
    tr = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=4,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        seed=91000,
        auto_warmup_compile=False,
    )
    P, B_f, k_br = tr._fork_shapes(use_2c=True)
    assert (P, B_f, k_br) == (168, 256, 3), (
        f"Expected (168, 256, 3) for 14m K=3, got {(P, B_f, k_br)}"
    )

    qp = init_model_params(q_cfg, seed=2)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    qp_s = _tsds(qp)
    sf32 = _s((), jnp.float32)

    fork_b_s = (
        _s((P, 39, 128), jnp.uint16),
        _s((P, 39, 16), jnp.uint16),
        _s((P, 72), jnp.uint32),
        _s((P,), jnp.int32),
        _s((P, 16), jnp.int8),
        _s((P, 16), jnp.int8),
        _s((P,), jnp.float32),
        _s((P,), jnp.bool_),
        _s((P,), jnp.bool_),
        _s((P, 4), jnp.float32),
        _s((P,), jnp.float32),
        _s((P, 16), jnp.int8),
        _s((P, 4), jnp.float32),
        _s((P, 4), jnp.float32),
        _s((P,), jnp.float32),
        _s((P,), jnp.float32),
        _s((P,), jnp.bool_),
    )

    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    with jax.sharding.use_abstract_mesh(mesh):
        mlir_fk = export.export(tr._fork_grad_fn, platforms=("tpu",))(
            qp_s, fork_b_s, sf32
        ).mlir_module()

    # fork_grad_fn (Bet #1 4D Δp + K=3 + Zero-Copy enc_sb + Bet #2 IPW):
    # zero [168,39,384], zero scatter, 1 shared backbone, 3 edit_scorer_chosen_sb_vmem fwd+bwd!
    assert "168x39x384" not in mlir_fk, (
        "fork_grad_fn materialized [168, 39, 384] instead of zero-copy enc_sb!"
    )
    assert mlir_fk.count('"stablehlo.scatter"') == 0, "fork_grad_fn emitted scatter!"
    cc_fk = "\n".join(
        ln for ln in mlir_fk.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
    )
    assert cc_fk.count("hydra_stem_pack_3g_fwd") == 1
    assert (
        cc_fk.count("hydra_bvt_s0_fwd") == 1
        and cc_fk.count("hydra_bvt_s1_fwd") == 1
        and cc_fk.count("hydra_bvt_s2_fwd") == 1
    )
    assert cc_fk.count("edit_scorer_chosen_sb_vmem_fwd") == 3
    assert cc_fk.count("edit_scorer_chosen_sb_vmem_bwd") == 3

    extra_msg = ""
    if full_export:
        ap = init_model_params(a_cfg, seed=1)
        a_opt = init_opt_state(ap, a_cfg)
        mega = ro_ops["rollout_mega_6l"]
        a_sw = jax.eval_shape(lambda p: mega.pack_weights(p, a_cfg), ap)
        q_sw = jax.eval_shape(lambda p: mega.pack_weights(p, q_cfg), qp)
        ap_s, aopt_s = _tsds(ap), _tsds(a_opt)
        aro_s = {**ap_s, "_stacked_rollout_w": _tsds(a_sw)}
        qro_s = {**qp_s, "_stacked_rollout_w": _tsds(q_sw)}
        si32, sbool = _s((), jnp.int32), _s((), jnp.bool_)
        ng, Bm, Bc = 32, 2048, 512
        pkts_all_s = PackedRolloutGroup(
            tok_pub_bf16=_s((ng, Bm, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
            priv_extra_bf16=_s((ng, Bm, 39, 16), jnp.bfloat16),
            events_u32=_s((ng, Bm, 72), jnp.uint32),
            event_lens=_s((ng, Bm), jnp.int32),
            desc_bk=_s((ng, Bm, 32, 16), jnp.int8),
            legal_counts=_s((ng, Bm), jnp.int32),
            b1_cd1_u8=_s((ng, Bm, 4, 37), jnp.uint8),
            b2_wait_u32=_s((ng, Bm, 3, 2), jnp.uint32),
            b2_danger_u32=_s((ng, Bm, 3, 2), jnp.uint32),
            actor_seat=_s((ng, Bm), jnp.int32),
        )
        outcomes_s = StepOutcome(
            term_done=_s((128, Bc), jnp.bool_),
            kyoku_done=_s((128, Bc), jnp.bool_),
            term_rank4=_s((128, Bc, 4), jnp.int32),
            ds4_pts=_s((128, Bc, 4), jnp.float32),
        )
        boot_s = tuple(
            BootRawPacket(
                tok_pub_pad128_u16=_s((Bc, 39, 128), jnp.uint16),
                priv_extra_u16=_s((Bc, 39, 16), jnp.uint16),
                events_u32=_s((Bc, 72), jnp.uint32),
                event_lens=_s((Bc,), jnp.int32),
                actor_seat=_s((Bc,), jnp.int32),
                desc_bk=_s((Bc, 32, 16), jnp.int8),
                legal_counts=_s((Bc,), jnp.int32),
                boot_beh_lp=_s((Bc, 32), jnp.float32),
            )
            for _ in range(2)
        )
        with jax.sharding.use_abstract_mesh(mesh):
            mlir_sw = export.export(tr._sweep_and_gae_full, platforms=("tpu",))(
                aro_s,
                qro_s,
                pkts_all_s,
                _s((ng, Bm), jnp.int32),
                _s((ng, Bm, 32), jnp.float32),
                _s((ng, Bm), jnp.bool_),
                outcomes_s,
                boot_s,
                sbool,
            ).mlir_module()
            mlir_act = export.export(tr._actor_mb_step, platforms=("tpu",))(
                ap_s,
                aopt_s,
                pkts_all_s,
                _s((ng, Bm), jnp.int32),
                _s((ng, Bm, 32), jnp.float32),
                _s((ng, Bm, 32), jnp.float32),
                _s((ng, Bm, 32), jnp.float32),
                _s((ng, Bm), jnp.bool_),
                _s((ng, Bm), jnp.float32),
                _s((ng, Bm, 4, 4), jnp.float32),
                _s((ng, Bm), jnp.float32),
                _s((ng, Bm), jnp.float32),
                si32,
                sf32,
                sf32,
                sf32,
                sf32,
                _s((4,), jnp.float32),
                sf32,
            ).mlir_module()
        assert (
            "2048x39x384" not in mlir_sw
            and "1024x39x384" not in mlir_sw
            and "1536x39x" not in mlir_sw
        )
        assert mlir_sw.count("stablehlo.case") == 0 and mlir_sw.count('"stablehlo.scatter"') == 0
        cc_sw = "\n".join(
            ln for ln in mlir_sw.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
        )
        assert (
            cc_sw.count("hydra_rollout_s0_2l") == 3
            and cc_sw.count("hydra_rollout_s1_2l") == 3
            and cc_sw.count("hydra_rollout_s2_2l") == 3
        )
        assert cc_sw.count("edit_scorer_all_k_sb_vmem_fwd") == 3
        assert mlir_act.count('"stablehlo.scatter"') == 0 and mlir_act.count("stablehlo.case") == 0
        extra_msg = " + sweep_and_gae(3x enc_sb, 0 2048x39x384) + actor_mb_step(0 scatter)"

    print(
        "[PASS] 3. Offline TPU v6e 14m tier2 StableHLO audit (fork K=3 P=168 B_f=256: "
        f"0 [168,39,384], 0 scatter, 1 shared bvt + 3 chosen_sb{extra_msg}) [{time.perf_counter() - t0:.2f}s]"
    )


if __name__ == "__main__":
    full_flag = "--full-tpu-export" in sys.argv
    t_all = time.perf_counter()
    test_1_madow_systematic_pps_unbiasedness()
    test_2_tiny_end_to_end_wave9_and_cli()
    test_3_offline_tpu_v6e_hlo_hygiene(full_export=full_flag)
    print(f"\nALL WAVE-9 VR-1 / BET #1 & #2 TESTS PASSED in {time.perf_counter() - t_all:.2f}s!")
