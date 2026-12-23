"""Fast CPU unit tests for Wave-4 Smooth GPA (MRG-2), D3 Oorasu Replay, D2 ema_beta ramp, and MRG-0 EDM2 pruning."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.model import draw_cv37_forward, extract_chosen_sc_mid_act
from hydra3_tpu.optim import (
    generation_schedule,
    init_opt_state,
    optimizer_step,
    recover_gpa_primal_x,
)
from hydra3_tpu.rl_loss import compute_vr2_trace_and_gram, draw_cv37_centered_mse_loss
from hydra3_tpu.s3_symmetry import project_s3_equiv_params
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing, Vr2AivatEstimator
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    S34OorasuReplayArchive,
    _build_otb_phi_state_tb,
    ensure_draw_cv37_params,
    prune_edm2_step_snapshots,
)


def _assert_raises_value_error(match_substr: str, fn: Any) -> None:
    try:
        fn()
    except ValueError as exc:
        if match_substr not in str(exc):
            raise AssertionError(
                f"Expected ValueError matching {match_substr!r}, got {str(exc)!r}"
            ) from exc
        return
    raise AssertionError(f"Expected ValueError matching {match_substr!r}, but no exception raised")


def _tiny_actor_cfg(*, enable_s3_equiv: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=False,
        wire_version=6,
        enable_s3_equiv=enable_s3_equiv,
    )


def _tiny_privq_cfg(*, enable_draw_cv37_head: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=False,
        wire_version=6,
        enable_draw_cv37_head=enable_draw_cv37_head,
    )


def _tiny_params(cfg: V72ModelConfig, seed: int = 0) -> dict[str, jax.Array]:
    return init_model_params(cfg, seed=seed)


def _tiny_grads(params: dict[str, jax.Array], seed: int = 1) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    return {
        k: jnp.asarray(rng.normal(0.0, 0.05, size=v.shape).astype(np.float32))
        for k, v in params.items()
    }


def test_smooth_gpa_zero_overhead_when_off() -> None:
    cfg = _tiny_actor_cfg()
    params = _tiny_params(cfg, seed=10)
    grads = _tiny_grads(params, seed=11)
    rl_off = V72RlConfig(actor_gpa_mu_x=0.0, actor_gpa_mu_y=0.65, opt_mode="pion")
    opt0 = init_opt_state(params, cfg, use_muon=True, opt_mode="pion", rl_cfg=rl_off)
    assert opt0.gpa_z is None
    _, opt1, _ = optimizer_step(
        params, grads, opt0, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_off
    )
    assert opt1.gpa_z is None

    # PrivQCritic never allocates gpa_z even when actor_gpa_mu_x/y > 0
    qcfg = _tiny_privq_cfg()
    qparams = _tiny_params(qcfg, seed=12)
    rl_on = V72RlConfig(actor_gpa_mu_x=0.9, actor_gpa_mu_y=0.65, opt_mode="pion")
    qopt = init_opt_state(qparams, qcfg, use_muon=True, opt_mode="pion", rl_cfg=rl_on)
    assert qopt.gpa_z is None


def test_smooth_gpa_hyperball_guard() -> None:
    cfg = _tiny_actor_cfg()
    params = _tiny_params(cfg, seed=20)
    grads = _tiny_grads(params, seed=21)
    rl_bad = V72RlConfig(
        actor_gpa_mu_x=0.9866,
        actor_gpa_mu_y=0.65,
        enable_hyperball=True,
        opt_mode="pion",
    )
    _assert_raises_value_error(
        "Smooth GPA incompatible with Soft-Hyperball",
        lambda: init_opt_state(params, cfg, use_muon=True, enable_hyperball=True, rl_cfg=rl_bad),
    )

    opt_ok = init_opt_state(
        params,
        cfg,
        use_muon=True,
        enable_hyperball=False,
        opt_mode="pion",
        enable_smooth_gpa=True,
    )
    _assert_raises_value_error(
        "Smooth GPA incompatible with Soft-Hyperball",
        lambda: optimizer_step(
            params, grads, opt_ok, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_bad
        ),
    )

    rl_ok = V72RlConfig(actor_gpa_mu_x=0.9866, actor_gpa_mu_y=0.65, enable_hyperball=False)
    _assert_raises_value_error(
        "Smooth GPA incompatible with Soft-Hyperball",
        lambda: optimizer_step(
            params,
            grads,
            opt_ok,
            cfg,
            lr=jnp.float32(1e-3),
            region_b_wd=0.01,
            rl_cfg=rl_ok,
            hb_active_override=True,
        ),
    )

    _assert_raises_value_error(
        "Smooth GPA incompatible with Soft-Hyperball",
        lambda: Hydra3TpuTrainer(
            cfg, _tiny_privq_cfg(), rl_bad, pack_steps=1, auto_warmup_compile=False
        ),
    )


def test_smooth_gpa_eq12_exact_displacement_algebra() -> None:
    cfg = _tiny_actor_cfg()
    params0 = _tiny_params(cfg, seed=30)
    init_ref = {k: jnp.array(v, copy=True) for k, v in params0.items()}
    mu_x = 0.85
    mu_y = 0.65
    rl_gpa = V72RlConfig(
        opt_mode="pion",
        muon_wd=0.02,
        region_b_wd=0.01,
        actor_gpa_mu_x=mu_x,
        actor_gpa_mu_y=mu_y,
        max_grad_norm=0.0,
    )
    rl_plain = V72RlConfig(
        opt_mode="pion",
        muon_wd=0.02,
        region_b_wd=0.01,
        actor_gpa_mu_x=0.0,
        actor_gpa_mu_y=0.0,
        max_grad_norm=0.0,
    )
    y_gpa = {k: jnp.array(v, copy=True) for k, v in params0.items()}
    opt_gpa = init_opt_state(y_gpa, cfg, use_muon=True, opt_mode="pion", rl_cfg=rl_gpa)
    assert opt_gpa.gpa_z is not None

    # Reference 3-buffer Smooth GPA Eq. 8: (z, x, y) using plain inner step on z
    z_ref = {k: jnp.array(v, copy=True) for k, v in params0.items()}
    x_ref = {k: jnp.array(v, copy=True) for k, v in params0.items()}
    y_ref = {k: jnp.array(v, copy=True) for k, v in params0.items()}
    opt_ref = init_opt_state(z_ref, cfg, use_muon=True, opt_mode="pion", rl_cfg=rl_plain)

    lr = jnp.float32(5.0e-3)
    for step_i in range(5):
        grads = _tiny_grads(params0, seed=100 + step_i)
        y_gpa, opt_gpa, _ = optimizer_step(
            y_gpa,
            grads,
            opt_gpa,
            cfg,
            lr=lr,
            region_b_wd=0.01,
            rl_cfg=rl_gpa,
            l2_init_params=init_ref,
            l2_init_wd=0.05,
        )
        z_next_ref, opt_ref, _ = optimizer_step(
            z_ref,
            grads,
            opt_ref,
            cfg,
            lr=lr,
            region_b_wd=0.01,
            rl_cfg=rl_plain,
            l2_init_params=init_ref,
            l2_init_wd=0.05,
        )
        for k in params0:
            x_ref[k] = mu_x * x_ref[k] + (1.0 - mu_x) * z_next_ref[k]
            y_ref[k] = mu_y * x_ref[k] + (1.0 - mu_y) * z_next_ref[k]
        z_ref = z_next_ref

    assert opt_gpa.gpa_z is not None
    x_rec = recover_gpa_primal_x(y_gpa, opt_gpa.gpa_z, mu_y, cfg, rl_gpa)
    # Check exact Eq. 8 <-> Eq. 12 equivalence on all unconstrained (non-SimBaV2) Region-A & B tensors
    for k in params0:
        if k in ("critic.w_sb1", "critic.w_sb2"):
            for arr in (opt_gpa.gpa_z[k], y_gpa[k], x_rec[k]):
                np.testing.assert_allclose(np.linalg.norm(np.asarray(arr), axis=-1), 1.0, atol=1e-4)
            continue
        np.testing.assert_allclose(np.asarray(opt_gpa.gpa_z[k]), np.asarray(z_ref[k]), atol=1e-5)
        np.testing.assert_allclose(np.asarray(y_gpa[k]), np.asarray(y_ref[k]), atol=1e-5)
        np.testing.assert_allclose(np.asarray(x_rec[k]), np.asarray(x_ref[k]), atol=1e-5)


def test_smooth_gpa_has_nf_freezes_both_y_and_z() -> None:
    cfg = _tiny_actor_cfg(enable_s3_equiv=True)
    params = project_s3_equiv_params(_tiny_params(cfg, seed=40))
    rl_gpa = V72RlConfig(
        opt_mode="pion",
        actor_gpa_mu_x=0.80,
        actor_gpa_mu_y=0.60,
        nap_w_out_cap=0.5,
        nap_gamma_decay=0.1,
        nap_gamma_drift_thr=0.01,
    )
    opt = init_opt_state(params, cfg, use_muon=True, opt_mode="pion", rl_cfg=rl_gpa)
    # Step 1 separates y and z
    y1, opt1, m1 = optimizer_step(
        params,
        _tiny_grads(params, seed=41),
        opt,
        cfg,
        lr=jnp.float32(1e-2),
        region_b_wd=0.01,
        rl_cfg=rl_gpa,
    )
    assert not bool(m1.nonfinite)
    assert opt1.gpa_z is not None
    assert not np.allclose(np.asarray(y1["layers.0.w_o"]), np.asarray(opt1.gpa_z["layers.0.w_o"]))

    # Step 2 injects NaN into one gradient leaf -> BOTH y and z must freeze bit-identically
    bad_grads = _tiny_grads(params, seed=42)
    bad_grads["scorer.w_out"] = bad_grads["scorer.w_out"].at[0].set(jnp.float32(np.nan))
    y2, opt2, m2 = optimizer_step(
        y1,
        bad_grads,
        opt1,
        cfg,
        lr=jnp.float32(1e-2),
        region_b_wd=0.01,
        rl_cfg=rl_gpa,
    )
    assert bool(m2.nonfinite)
    assert int(opt2.step) == int(opt1.step)
    assert opt2.gpa_z is not None
    for k in y1:
        np.testing.assert_array_equal(np.asarray(y2[k]), np.asarray(y1[k]))
        np.testing.assert_array_equal(np.asarray(opt2.gpa_z[k]), np.asarray(opt1.gpa_z[k]))


def test_smooth_gpa_nap_gamma_decay_on_both_y_and_z() -> None:
    cfg = _tiny_actor_cfg()
    params = _tiny_params(cfg, seed=50)
    params["final_norm.gamma"] = jnp.full((64,), 1.25, dtype=jnp.float32)
    params["layers.0.gamma_pre_attn"] = jnp.full((64,), 0.70, dtype=jnp.float32)
    rl_gpa = V72RlConfig(
        opt_mode="pion",
        actor_gpa_mu_x=0.90,
        actor_gpa_mu_y=0.65,
        nap_gamma_decay=0.20,
        nap_gamma_drift_thr=0.03,
    )
    opt = init_opt_state(params, cfg, use_muon=True, opt_mode="pion", rl_cfg=rl_gpa)
    zero_grads = {k: jnp.zeros_like(v) for k, v in params.items()}
    y1, opt1, _ = optimizer_step(
        params,
        zero_grads,
        opt,
        cfg,
        lr=jnp.float32(1e-3),
        region_b_wd=0.0,
        rl_cfg=rl_gpa,
    )
    assert opt1.gpa_z is not None
    # Both y and z must decay 20% toward 1.0: 1.25 -> 1.20, 0.70 -> 0.76
    np.testing.assert_allclose(np.asarray(y1["final_norm.gamma"]), 1.20, atol=1e-5)
    np.testing.assert_allclose(np.asarray(opt1.gpa_z["final_norm.gamma"]), 1.20, atol=1e-5)
    np.testing.assert_allclose(np.asarray(y1["layers.0.gamma_pre_attn"]), 0.76, atol=1e-5)
    np.testing.assert_allclose(np.asarray(opt1.gpa_z["layers.0.gamma_pre_attn"]), 0.76, atol=1e-5)


def test_recover_gpa_primal_x_reprojects_simbav2_nap_cap_and_s3() -> None:
    cfg = _tiny_actor_cfg(enable_s3_equiv=True)
    rl_gpa = V72RlConfig(
        actor_gpa_mu_x=0.95,
        actor_gpa_mu_y=0.50,
        nap_w_out_cap=0.40,
    )
    y = _tiny_params(cfg, seed=60)
    z = _tiny_params(cfg, seed=61)
    # Construct y and z so raw extrapolation x = 2*y - z violates nap_w_out_cap, unit-sphere rows, and S3
    y["scorer.w_out"] = jnp.full((64,), 0.08, dtype=jnp.float32)  # ||y|| = 0.64
    z["scorer.w_out"] = jnp.zeros((64,), dtype=jnp.float32)  # raw ||x|| = 1.28 > 0.40
    x_rec = recover_gpa_primal_x(y, z, 0.50, cfg, rl_gpa)

    for sb_k in ("critic.w_sb1", "critic.w_sb2"):
        row_norms = np.linalg.norm(np.asarray(x_rec[sb_k]), axis=-1)
        np.testing.assert_allclose(row_norms, 1.0, atol=1e-4)

    w_out_norm = float(np.linalg.norm(np.asarray(x_rec["scorer.w_out"])))
    assert w_out_norm <= 0.40 + 1e-5

    x_proj = project_s3_equiv_params(x_rec)
    for k in x_rec:
        np.testing.assert_allclose(np.asarray(x_rec[k]), np.asarray(x_proj[k]), atol=1e-6)


def test_draw_cv37_region_b_lr_mult_and_l2_init_exempt() -> None:
    qcfg = _tiny_privq_cfg()
    params = ensure_draw_cv37_params(_tiny_params(qcfg, seed=70), qcfg, seed=71)
    init_ref = {k: jnp.zeros_like(v) for k, v in params.items()}
    grads = {k: jnp.zeros_like(v) for k, v in params.items()}
    grads["draw_cv37.w_out"] = jnp.ones_like(params["draw_cv37.w_out"])
    grads["draw_cv37.b_out"] = jnp.ones_like(params["draw_cv37.b_out"])
    # Give draw_cv37.w_ctx non-zero weights and zero grad so L2-Init exemption is testable
    params["draw_cv37.w_ctx"] = jnp.full_like(params["draw_cv37.w_ctx"], 2.0)

    rl_1x = V72RlConfig(opt_mode="pion", draw_cv37_lr_mult=1.0, max_grad_norm=0.0)
    rl_3x = V72RlConfig(opt_mode="pion", draw_cv37_lr_mult=3.0, max_grad_norm=0.0)
    opt_1x = init_opt_state(params, qcfg, use_muon=True, opt_mode="pion")
    opt_3x = init_opt_state(params, qcfg, use_muon=True, opt_mode="pion")

    p1, _, _ = optimizer_step(
        params,
        grads,
        opt_1x,
        qcfg,
        lr=jnp.float32(1e-3),
        region_b_wd=0.0,
        rl_cfg=rl_1x,
        l2_init_params=init_ref,
        l2_init_wd=10.0,
    )
    p3, _, _ = optimizer_step(
        params,
        grads,
        opt_3x,
        qcfg,
        lr=jnp.float32(1e-3),
        region_b_wd=0.0,
        rl_cfg=rl_3x,
        l2_init_params=init_ref,
        l2_init_wd=10.0,
    )
    step_1x = np.asarray(p1["draw_cv37.w_out"] - params["draw_cv37.w_out"])
    step_3x = np.asarray(p3["draw_cv37.w_out"] - params["draw_cv37.w_out"])
    np.testing.assert_allclose(step_3x, 3.0 * step_1x, rtol=1e-5, atol=1e-7)
    # Exempt from L2-Init: zero grad + zero WD leaves draw_cv37.w_ctx unchanged despite l2_init_wd=10
    np.testing.assert_allclose(
        np.asarray(p3["draw_cv37.w_ctx"]), np.asarray(params["draw_cv37.w_ctx"]), atol=1e-7
    )


def test_dynamic_ema_beta_ramp_schedule() -> None:
    rl_const = V72RlConfig(ema_beta=0.992, ema_beta_start=-1.0, critic_warmup_gens=10)
    assert abs(float(generation_schedule(11, rl_const)["actor_ema_beta"]) - 0.992) < 1e-7
    assert abs(float(generation_schedule(500, rl_const)["actor_ema_beta"]) - 0.992) < 1e-7

    rl_ramp = V72RlConfig(
        ema_beta=0.992,
        ema_beta_start=0.960,
        ema_beta_ramp_gens=101,
        critic_warmup_gens=10,
    )
    assert abs(float(generation_schedule(11, rl_ramp)["actor_ema_beta"]) - 0.960) < 1e-7
    assert abs(float(generation_schedule(61, rl_ramp)["actor_ema_beta"]) - 0.976) < 1e-7
    assert abs(float(generation_schedule(111, rl_ramp)["actor_ema_beta"]) - 0.992) < 1e-7
    assert abs(float(generation_schedule(300, rl_ramp)["actor_ema_beta"]) - 0.992) < 1e-7


def test_d3_crn_group_4_guard() -> None:
    rl_bad = V72RlConfig(s34_reset_prob=0.50, crn_group=4)
    _assert_raises_value_error(
        "crn_group == 1",
        lambda: Hydra3TpuTrainer(
            _tiny_actor_cfg(),
            _tiny_privq_cfg(),
            rl_bad,
            pack_steps=1,
            auto_warmup_compile=False,
        ),
    )


def test_d3_archive_heldout_exclusion_scores_in_pts_fresh_seeds_and_u4_prof() -> None:
    archive = S34OorasuReplayArchive(cap=4, seed=999)
    Bc = 16
    # Build mock post-step views: lanes 0..7 kyoku_done, lane 0 terminal, lanes 1..2 East, lanes 3..7 S3/S4
    rounds = np.array(
        [7, 0, 5, 6, 7, 7, 8, 6] + [0] * 8,
        dtype=np.int32,
    )
    honbas = np.arange(Bc, dtype=np.int32)
    round_key = (rounds << 8) | honbas
    scores4 = np.arange(Bc * 4, dtype=np.int32).reshape(Bc, 4) + 250
    init_dealer = (np.arange(Bc, dtype=np.int32) + 1) & 3
    kyotaku = np.arange(Bc, dtype=np.int32) % 3
    u4_prof = (np.arange(Bc * 4, dtype=np.int32).reshape(Bc, 4)) % 4

    v_next = {
        "round_key": round_key,
        "scores4": scores4,
        "init_dealer": init_dealer,
        "kyotaku": kyotaku,
    }
    kd_np = np.array([True] * 8 + [False] * 8, dtype=np.bool_)
    td_np = np.array([True] + [False] * 15, dtype=np.bool_)

    n_rec = archive.record_from_views(v_next, kd_np, td_np, u4_seat_prof_c=u4_prof)
    # Eligible non-terminal round >= 6 lanes are 3, 4, 5, 6, 7 (5 entries), cap=4 keeps tail [4, 5, 6, 7]
    assert n_rec == 5
    assert archive.fill == 4
    assert set(archive.round_idx.tolist()).issubset({6, 7, 8})
    assert np.array_equal(archive.honba, np.array([4, 5, 6, 7], dtype=np.int32))
    # Verify incremental ring wraparound when n_add < cap
    kd_wrap = np.zeros((Bc,), dtype=np.bool_)
    kd_wrap[3] = True
    assert archive.record_from_views(v_next, kd_wrap, td_np, u4_seat_prof_c=u4_prof) == 1
    assert np.array_equal(archive.honba, np.array([3, 5, 6, 7], dtype=np.int32))

    # Build real TerminalVerifiedRing heldout mask for crn_group=1, Bc=16
    tv_ring = TerminalVerifiedRing(
        num_cohorts=2,
        batch_per_cohort=Bc,
        u4=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        crn_group=1,
    )
    ho_mask = tv_ring._heldout_mask_cohort(0)
    assert bool(np.any(ho_mask)) and bool(np.any(~ho_mask))

    recorded_calls: list[dict[str, Any]] = []

    class _MockPool:
        def reset_lanes_from_kyoku_specs(
            self,
            cohort: int,
            lane_ids: np.ndarray,
            round_idx: np.ndarray,
            honba: np.ndarray,
            riichi_sticks: np.ndarray,
            scores_4: np.ndarray,
            init_dealer_a: np.ndarray,
            seeds: np.ndarray,
            *,
            encode_priv: bool = False,
            skip_compact: bool = True,
            scores_in_pts: bool = True,
        ) -> None:
            recorded_calls.append(
                {
                    "cohort": cohort,
                    "lane_ids": lane_ids.copy(),
                    "round_idx": round_idx.copy(),
                    "honba": honba.copy(),
                    "riichi_sticks": riichi_sticks.copy(),
                    "scores_4": scores_4.copy(),
                    "init_dealer": init_dealer_a.copy(),
                    "seeds": seeds.copy(),
                    "encode_priv": encode_priv,
                    "skip_compact": skip_compact,
                    "scores_in_pts": scores_in_pts,
                }
            )

    pool = _MockPool()
    live_u4_prof = np.full((Bc, 4), -1, dtype=np.int32)
    all_td = np.ones((Bc,), dtype=np.bool_)

    sel1 = archive.maybe_reset_terminated_lanes(
        pool, 0, all_td, ho_mask, reset_prob=1.0, u4_seat_prof_c=live_u4_prof
    )
    sel2 = archive.maybe_reset_terminated_lanes(
        pool, 0, all_td, ho_mask, reset_prob=1.0, u4_seat_prof_c=live_u4_prof
    )
    assert len(recorded_calls) == 2

    heldout_set = set(np.flatnonzero(ho_mask).tolist())
    expected_elig = set(np.flatnonzero(~ho_mask).tolist())
    for call in recorded_calls:
        assert call["scores_in_pts"] is False
        assert call["encode_priv"] is True
        lids = set(call["lane_ids"].tolist())
        assert lids.isdisjoint(heldout_set)
        assert lids == expected_elig
        assert np.all(call["round_idx"] >= 6)
        assert call["seeds"].dtype == np.uint64
        assert np.all(call["seeds"] > 0)

    # Fresh unique seeds across calls (zero seed reuse)
    all_seeds = np.concatenate([recorded_calls[0]["seeds"], recorded_calls[1]["seeds"]])
    assert len(set(all_seeds.tolist())) == int(all_seeds.size)

    # Restored u4_seat_prof_id matches archived entries for reset lanes and leaves heldout untouched
    for g_ho in heldout_set:
        assert np.all(live_u4_prof[g_ho] == -1)
    valid_prof_rows = {tuple(row.tolist()) for row in archive.u4_seat_prof_id}
    for g_sel in sel1.tolist():
        assert tuple(live_u4_prof[g_sel].tolist()) in valid_prof_rows
    assert sel2.size == len(expected_elig)


def test_mrg0_edm2_step_snapshot_ring_pruning(tmp_path: Path | None = None) -> None:
    def _run(root: Path) -> None:
        gens = [320, 640, 960, 1280, 1600, 1920]
        for g in gens:
            (root / f"actor.edm2_005.gen{g:05d}.safetensors").write_bytes(b"ok")
            (root / f"actor.edm2_010.gen{g:05d}.safetensors").write_bytes(b"ok")
        keep_non_step = [
            root / "actor.edm2_005.safetensors",
            root / "actor.edm2_010.safetensors",
            root / "actor.ema.safetensors",
        ]
        for p in keep_non_step:
            p.write_bytes(b"keep")

        pruned = prune_edm2_step_snapshots(root, max_snaps=3)
        assert len(pruned) == 6
        surviving_step = sorted(p.name for p in root.glob("actor.edm2_*.gen*.safetensors"))
        assert surviving_step == [
            "actor.edm2_005.gen01280.safetensors",
            "actor.edm2_005.gen01600.safetensors",
            "actor.edm2_005.gen01920.safetensors",
            "actor.edm2_010.gen01280.safetensors",
            "actor.edm2_010.gen01600.safetensors",
            "actor.edm2_010.gen01920.safetensors",
        ]
        for p in keep_non_step:
            assert p.exists()

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))


def test_vr3_draw_cv37_and_otb_cross_module_abi() -> None:
    # End-to-end ABI integration smoke test across W4-2 (model.py), W4-4 (rl_loss/tpu_buffers), and W4-5 (trainer)
    qcfg = _tiny_privq_cfg(enable_draw_cv37_head=True)
    qp = init_model_params(qcfg, seed=123)
    B, T = 4, 3
    rng = np.random.default_rng(777)
    enc = jnp.asarray(rng.normal(0.0, 0.2, size=(B, 39, 64)).astype(np.float32)).astype(
        jnp.bfloat16
    )
    ch_desc = jnp.zeros((B, 16), dtype=jnp.int8)
    sc_mid = extract_chosen_sc_mid_act(qp, qcfg, enc, ch_desc, None)
    assert sc_mid.shape == (B, 64)
    d_hat = draw_cv37_forward(qp, enc, sc_mid)
    assert d_hat.shape == (B, 37, 4)

    obs = jnp.array([0, 4, 34, -1], dtype=jnp.int8)
    u37 = jnp.ones((B, 37), dtype=jnp.uint8)
    seat = jnp.array([0, 1, 2, 3], dtype=jnp.uint8)
    valid = jnp.array([True, True, True, False], dtype=jnp.bool_)
    tgt_dv4 = jnp.asarray(rng.normal(0.0, 0.1, size=(B, 4)).astype(np.float32))
    l_dcv = draw_cv37_centered_mse_loss(d_hat, obs, u37, seat, valid, tgt_dv4)
    assert bool(jnp.isfinite(l_dcv))

    # Test compute_vr2_trace_and_gram with opp_cv4_cat_tb + draw_cv37_tb + otb_phi_state_tb + aivat_oos_shrink
    est = Vr2AivatEstimator(
        imag_deal_m=4,
        aivat_cols=28,
        opp_cv4_cat=True,
        draw_cv37_cols=1,
        otb_state_dim=11,
        aivat_oos_shrink=True,
    )
    assert est.dim == 28 + 1 + 4 + 1
    assert est.w_state_lag is not None and est.w_state_lag.shape == (11,)

    tok_pub_tb = jnp.zeros((T, B, 39, 128), dtype=jnp.bfloat16)
    desc_bk_tb = jnp.zeros((T, B, 32, 16), dtype=jnp.int8)
    lc_tb = jnp.full((T, B), 4, dtype=jnp.int32)
    old_lp_tb = jnp.where(
        jnp.arange(32)[None, None, :] < 4, jnp.log(jnp.float32(0.25)), jnp.float32(-1e30)
    )
    q_priv_tb = jnp.asarray(rng.normal(0.0, 0.1, size=(T, B, 32)).astype(np.float32))
    phi_st = _build_otb_phi_state_tb(
        tok_pub_tb,
        desc_bk_tb,
        lc_tb,
        old_lp_tb,
        q_priv_tb,
        jnp.zeros((T, B), dtype=jnp.float32),
        jnp.ones((4,), dtype=jnp.float32),
    )
    assert phi_st.shape == (T, B, 11)

    adv_out, gxtx, gxty, gcnt, vr_fac, vr3_aux = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(rng.normal(0.0, 0.2, size=(T, B)).astype(np.float32)),
        actor_seat_tb=jnp.zeros((T, B), dtype=jnp.int32),
        term_done_tb=jnp.zeros((T, B), dtype=jnp.bool_),
        kyoku_done_tb=jnp.zeros((T, B), dtype=jnp.bool_),
        delta_ch_tb=jnp.asarray(rng.normal(0.0, 0.05, size=(T, B, 4, 29)).astype(np.float32)),
        w_lag=jnp.asarray(est.w_lag),
        hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_bk_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_priv_tb,
        ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
        opp_cv4_cat_tb=jnp.asarray(rng.normal(0.0, 0.05, size=(T, B, 4)).astype(np.float32)),
        draw_cv37_tb=jnp.asarray(rng.normal(0.0, 0.05, size=(T, B, 4)).astype(np.float32)),
        otb_phi_state_tb=phi_st,
        aivat_oos_shrink=True,
        lagged_w_state=jnp.asarray(est.w_state_lag),
        gamma_chance_lag=jnp.float32(est.gamma_chance_lag),
        gamma_state_lag=jnp.float32(est.gamma_state_lag),
        return_vr3_aux=True,
    )
    assert adv_out.shape == (T, B)
    assert gxtx.shape == (est.dim, est.dim)
    assert gxty.shape == (est.dim,)
    assert vr3_aux["state_xtx"].shape == (11, 11)
    assert vr3_aux["state_xty"].shape == (11,)
    assert bool(jnp.isfinite(vr_fac))
    est.update_from_gram(np.asarray(gxtx), np.asarray(gxty), float(gcnt))
    est.update_state_from_gram(
        np.asarray(vr3_aux["state_xtx"]),
        np.asarray(vr3_aux["state_xty"]),
        float(vr3_aux["state_cnt"]),
    )
    g_ch, g_st = est.update_oos_shrinkage(
        float(vr3_aux["cov_oos_chance"]),
        float(vr3_aux["var_oos_chance"]),
        float(vr3_aux["cov_oos_state"]),
        float(vr3_aux["var_oos_state"]),
    )
    assert 0.0 <= g_ch <= 1.0 and 0.0 <= g_st <= 1.0


def test_train_tpu_cli_wave4_flags() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_cli_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    argv = [
        "train_tpu_v72.py",
        "--tables-dir",
        "/tmp/tables",
        "--out-dir",
        "/tmp/out",
        "--edm2-snap-every",
        "320",
        "--edm2-max-snaps",
        "12",
        "--actor-qpub-rank4-weight",
        "0.05",
        "--actor-qpub-p0",
        "0.05",
        "--actor-qpub-mode",
        "taken_only",
        "--actor-vh-priv-blend",
        "0.5",
        "--imag-deal-anti",
        "--aivat-v28",
        "--aivat-use-vgrp",
        "--aivat-vgrp-ckpt",
        "/tmp/vgrp.bin",
        "--aivat-oos-shrink",
        "--vr3-opp-cv-4cat",
        "--vr3-otb-baseline",
        "--draw-cv37-weight",
        "0.25",
        "--draw-cv37-lr-mult",
        "2.5",
        "--s34-reset-prob",
        "0.5",
        "--s34-archive-cap",
        "4096",
        "--actor-gpa-mu-x",
        "0.9866",
        "--actor-gpa-mu-y",
        "0.65",
        "--use-hbspo",
        "--hbspo-eps-mult",
        "1.45",
        "--hbspo-r-max",
        "2.2",
        "--ema-beta-start",
        "0.9606",
        "--ema-beta-ramp-gens",
        "640",
    ]
    old_argv = sys.argv
    try:
        sys.argv = argv
        args = mod.parse_args()
    finally:
        sys.argv = old_argv

    assert args.edm2_snap_every == 320
    assert args.edm2_max_snaps == 12
    assert abs(args.actor_qpub_rank4_weight - 0.05) < 1e-7
    assert abs(args.actor_qpub_p0 - 0.05) < 1e-7
    assert args.actor_qpub_mode == "taken_only"
    assert abs(args.actor_vh_priv_blend - 0.5) < 1e-7
    assert args.imag_deal_anti is True
    assert args.aivat_v28 is True
    assert args.aivat_use_vgrp is True
    assert args.aivat_vgrp_ckpt == "/tmp/vgrp.bin"
    assert args.aivat_oos_shrink is True
    assert args.vr3_opp_cv_4cat is True
    assert args.vr3_otb_baseline is True
    assert abs(args.draw_cv37_weight - 0.25) < 1e-7
    assert abs(args.draw_cv37_lr_mult - 2.5) < 1e-7
    assert abs(args.s34_reset_prob - 0.5) < 1e-7
    assert args.s34_archive_cap == 4096
    assert abs(args.actor_gpa_mu_x - 0.9866) < 1e-7
    assert abs(args.actor_gpa_mu_y - 0.65) < 1e-7
    assert args.use_hbspo is True
    assert abs(args.hbspo_eps_mult - 1.45) < 1e-7
    assert abs(args.hbspo_r_max - 2.2) < 1e-7
    assert abs(args.ema_beta_start - 0.9606) < 1e-7
    assert args.ema_beta_ramp_gens == 640


if __name__ == "__main__":
    tests = [
        test_smooth_gpa_zero_overhead_when_off,
        test_smooth_gpa_hyperball_guard,
        test_smooth_gpa_eq12_exact_displacement_algebra,
        test_smooth_gpa_has_nf_freezes_both_y_and_z,
        test_smooth_gpa_nap_gamma_decay_on_both_y_and_z,
        test_recover_gpa_primal_x_reprojects_simbav2_nap_cap_and_s3,
        test_draw_cv37_region_b_lr_mult_and_l2_init_exempt,
        test_dynamic_ema_beta_ramp_schedule,
        test_d3_crn_group_4_guard,
        test_d3_archive_heldout_exclusion_scores_in_pts_fresh_seeds_and_u4_prof,
        test_mrg0_edm2_step_snapshot_ring_pruning,
        test_vr3_draw_cv37_and_otb_cross_module_abi,
        test_train_tpu_cli_wave4_flags,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} PASSED", flush=True)
