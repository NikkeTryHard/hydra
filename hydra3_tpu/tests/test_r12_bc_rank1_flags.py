"""Fast CPU unit tests for Report #12 Rank #1 Human BC flags (all default-OFF)."""

# ruff: noqa: E402
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "hydra3_tpu") not in sys.path:
    sys.path.insert(0, str(REPO / "hydra3_tpu"))

from hydra3_tpu.cli.train_bc.args import parse_args
from hydra3_tpu.cli.train_bc.checkpoint import save_swa_snapshot_checkpoint
from hydra3_tpu.cli.train_bc.config import (
    build_model_configs,
    build_run_configs_from_args,
    estimate_sched_total_steps,
    wsd_decay_start_step,
    wsd_label_smoothing_bc,
    wsd_lr_bc,
)
from hydra3_tpu.cli.train_bc.loader import host_dict_to_device_batch, make_synthetic_batch_np
from hydra3_tpu.cli.train_bc.loss import actor_bc_microbatch_loss, privq_bc_microbatch_loss
from hydra3_tpu.cli.train_bc.loss_common import compute_global_denoms
from hydra3_tpu.cli.train_bc.runner import main as run_bc_main
from hydra3_tpu.cli.train_bc.state import init_bc_train_state
from hydra3_tpu.cli.train_bc.step import make_bc_train_step_fn
from hydra3_tpu.cli.train_bc.swa_utils import (
    SwaTracker,
    average_swa_safetensors,
    compute_swa_target_steps,
    mask_excess_active_rows,
)
from hydra3_tpu.cli.train_bc.types import BcTrainConfig
from hydra3_tpu.config import infer_model_cfg_from_ckpt, payoff_vector
from hydra3_tpu.rl_loss import hlgauss_open_tail_10k_probs, hlgauss_target_probs
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    load_safetensors_metadata,
    load_safetensors_params,
    params_to_numpy_f32,
)


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _assert_raises_value_error(fn: object, *args: object) -> None:
    try:
        assert callable(fn)
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn}({args})")


def test_cli_defaults_all_off_and_validation() -> None:
    """All 7 Report #12 flags default to OFF and reject invalid argument combinations."""
    ns = parse_args([])
    assert ns.hlgauss_mode == "legacy_24k"
    assert ns.b2_mean_weight is False
    assert ns.cand_target_all_rows is False
    assert ns.actor_vh_all_rows is False
    assert ns.label_smoothing_end == -1.0
    assert ns.wsd_decay_start_frac == -1.0
    assert ns.max_active_decisions == 0
    assert ns.swa_snapshots == 0
    assert abs(ns.swa_tail_frac - 0.04) < 1.0e-12

    _, _, bc_cfg = build_run_configs_from_args(ns)
    assert bc_cfg.hlgauss_mode == "legacy_24k"
    assert bc_cfg.b2_mean_weight is False
    assert bc_cfg.cand_target_all_rows is False
    assert bc_cfg.actor_vh_all_rows is False
    assert bc_cfg.label_smoothing_end == -1.0
    assert bc_cfg.wsd_decay_start_frac == -1.0

    ns_on = parse_args(
        [
            "--hlgauss-mode=open_tail_10k",
            "--b2-mean-weight",
            "--cand-target-all-rows",
            "--actor-vh-all-rows",
            "--label-smoothing=0.015",
            "--label-smoothing-end=0.005",
            "--wsd-decay-start-frac=0.80",
            "--max-active-decisions=100000",
            "--swa-snapshots=5",
            "--swa-tail-frac=0.04",
        ]
    )
    _, _, bc_on = build_run_configs_from_args(ns_on)
    assert bc_on.hlgauss_mode == "open_tail_10k"
    assert bc_on.b2_mean_weight is True
    assert bc_on.cand_target_all_rows is True
    assert bc_on.actor_vh_all_rows is True
    assert abs(bc_on.label_smoothing_end - 0.005) < 1.0e-12
    assert abs(bc_on.wsd_decay_start_frac - 0.80) < 1.0e-12

    for bad_argv in (
        ["--wsd-decay-start-frac", "0.05"],
        ["--wsd-decay-start-frac", "1.0"],
        ["--label-smoothing-end", "1.2"],
        ["--max-active-decisions", "-1"],
        ["--swa-snapshots", "-2"],
        ["--swa-tail-frac", "0.0"],
        ["--swa-tail-frac", "1.5"],
    ):
        _assert_raises_value_error(parse_args, bad_argv)


def test_hlgauss_open_tail_10k_and_legacy_unchanged() -> None:
    """Verify open-tail 10k HL-Gauss symmetry, exact sum=1, tail mass, and legacy_24k invariance."""
    pts = jnp.asarray(
        [-25000.0, -12000.0, -10000.0, -5000.0, 0.0, 5000.0, 10000.0, 12000.0, 25000.0],
        dtype=jnp.float32,
    )
    probs = np.asarray(jax.device_get(hlgauss_open_tail_10k_probs(pts)), dtype=np.float64)
    assert probs.shape == (9, 21)
    assert bool(np.all(np.isfinite(probs)))
    assert bool(np.all(probs > 0.0))
    assert float(np.max(np.abs(np.sum(probs, axis=-1) - 1.0))) < 1.0e-6

    # Mirror symmetry: p(-y)[k] == p(+y)[20 - k] and p(0) symmetric around bin 10.
    for i in range(4):
        assert float(np.max(np.abs(probs[i] - probs[8 - i][::-1]))) < 1.0e-6
    assert float(np.max(np.abs(probs[4] - probs[4][::-1]))) < 1.0e-6
    assert int(np.argmax(probs[4])) == 10
    assert abs(probs[4, 10] - (_phi(0.5) - _phi(-0.5))) < 1.0e-5

    # Exact open-tail probabilities at +-10000 and +-25000 (no hard target clamp).
    assert abs(probs[6, 20] - _phi(0.5)) < 1.0e-5
    assert abs(probs[6, 19] - (_phi(-0.5) - _phi(-1.5))) < 1.0e-5
    assert abs(probs[2, 0] - _phi(0.5)) < 1.0e-5
    assert probs[8, 20] > 0.99999
    assert probs[0, 0] > 0.99999
    assert probs[6, 20] < probs[7, 20] < probs[8, 20]

    # Legacy 24k HL-Gauss remains untouched and still clamps +-30000 to +-24000.
    leg_24 = np.asarray(
        jax.device_get(hlgauss_target_probs(jnp.asarray([24000.0, 30000.0, 0.0], jnp.float32))),
        dtype=np.float64,
    )
    assert float(np.max(np.abs(leg_24[0] - leg_24[1]))) == 0.0
    assert float(np.max(np.abs(np.sum(leg_24, axis=-1) - 1.0))) < 1.0e-6

    # Verify both Actor L_HL and PrivQ L_HL dispatch to open_tail_10k vs legacy_24k.
    device = jax.devices()[0]
    actor_cfg, privq_cfg = build_model_configs(preset="5m_clean", wire_version=6)
    hlg_kw = {
        "preset": "5m_clean",
        "wire_version": 6,
        "max_events": 72,
        "batch_size": 8,
        "grad_accum": 1,
        "actor_hlgauss_weight": 0.2,
        "critic_hlgauss_weight": 0.2,
    }
    cfg_leg = BcTrainConfig(**hlg_kw, hlgauss_mode="legacy_24k")
    cfg_ot = BcTrainConfig(**hlg_kw, hlgauss_mode="open_tail_10k")
    state = init_bc_train_state(actor_cfg, privq_cfg, cfg_leg, seed=11, device=device)
    assert state.privq_params is not None
    raw = make_synthetic_batch_np(np.random.default_rng(12), 8, wire_version=6, max_events=72)
    raw["kyoku_dpts_f32"][:] = np.array(
        [-25000.0, -12000.0, -4000.0, 0.0, 2000.0, 8000.0, 12000.0, 25000.0], dtype=np.float32
    )
    batch = host_dict_to_device_batch(raw, device, actor_cfg, cfg_leg)
    u4 = jnp.asarray(payoff_vector(cfg_leg.utility_mode, cfg_leg.uma_lambda), dtype=jnp.float32)

    al_leg, _ = actor_bc_microbatch_loss(state.actor_params, actor_cfg, cfg_leg, batch)
    al_ot, _ = actor_bc_microbatch_loss(state.actor_params, actor_cfg, cfg_ot, batch)
    _, qm_leg = privq_bc_microbatch_loss(state.privq_params, privq_cfg, cfg_leg, batch, u4)
    _, qm_ot = privq_bc_microbatch_loss(state.privq_params, privq_cfg, cfg_ot, batch, u4)
    assert abs(float(al_leg) - float(al_ot)) > 1.0e-3
    assert abs(float(qm_leg["sum_w_hlg"]) - float(qm_ot["sum_w_hlg"])) > 1.0e-2


def test_b2_mean_weight_exact_half_ratio() -> None:
    """`b2_mean_weight=True` contributes exact 0.5x legacy B2 loss and B2 head gradient."""
    device = jax.devices()[0]
    actor_cfg, _ = build_model_configs(preset="5m_clean", wire_version=6)
    base_kw = {
        "preset": "5m_clean",
        "wire_version": 6,
        "max_events": 72,
        "batch_size": 8,
        "grad_accum": 1,
        "train_privq": False,
    }
    cfg_zero = BcTrainConfig(**base_kw, b2_weight=0.0, b2_mean_weight=False)
    cfg_leg = BcTrainConfig(**base_kw, b2_weight=0.04, b2_mean_weight=False)
    cfg_mean = BcTrainConfig(**base_kw, b2_weight=0.04, b2_mean_weight=True)

    state = init_bc_train_state(actor_cfg, None, cfg_leg, seed=21, device=device)
    raw = make_synthetic_batch_np(np.random.default_rng(22), 8, wire_version=6, max_events=72)
    batch = host_dict_to_device_batch(raw, device, actor_cfg, cfg_leg)

    l_pol, _ = actor_bc_microbatch_loss(state.actor_params, actor_cfg, cfg_zero, batch)
    (l_leg, aux_leg), g_leg = jax.value_and_grad(
        lambda p: actor_bc_microbatch_loss(p, actor_cfg, cfg_leg, batch), has_aux=True
    )(state.actor_params)
    (l_mean, aux_mean), g_mean = jax.value_and_grad(
        lambda p: actor_bc_microbatch_loss(p, actor_cfg, cfg_mean, batch), has_aux=True
    )(state.actor_params)

    delta_leg = float(l_leg) - float(l_pol)
    delta_mean = float(l_mean) - float(l_pol)
    logged_b2 = float(aux_leg["l_b2"])
    assert logged_b2 > 0.0
    assert abs(logged_b2 - float(aux_mean["l_b2"])) < 1.0e-6
    assert abs(delta_leg - 2.0 * 0.04 * logged_b2) < 1.0e-5
    assert abs(delta_mean - 1.0 * 0.04 * logged_b2) < 1.0e-5
    assert abs((delta_mean / delta_leg) - 0.5) < 1.0e-5

    for k in ("belief.w_b2_wait", "belief.w_b2_danger"):
        gl = np.asarray(jax.device_get(g_leg[k]), dtype=np.float32)
        gm = np.asarray(jax.device_get(g_mean[k]), dtype=np.float32)
        assert float(np.max(np.abs(gl))) > 0.0
        assert float(np.max(np.abs(gm - 0.5 * gl))) < 1.0e-5


def test_cand_target_and_actor_vh_all_rows_masking() -> None:
    """`cand_target_all_rows` & `actor_vh_all_rows` supervise `critic_mask==0` rows while PrivQ stays subsampled."""
    device = jax.devices()[0]
    actor_cfg, privq_cfg = build_model_configs(preset="5m", wire_version=7)
    base_kw = {
        "preset": "5m",
        "wire_version": 7,
        "max_events": 96,
        "batch_size": 8,
        "grad_accum": 1,
        "cand_target_weight": 0.05,
        "actor_rank4_weight": 0.05,
        "actor_hlgauss_weight": 0.05,
    }
    cfg_default = BcTrainConfig(**base_kw, cand_target_all_rows=False, actor_vh_all_rows=False)
    cfg_all = BcTrainConfig(**base_kw, cand_target_all_rows=True, actor_vh_all_rows=True)
    cfg_actor_no_cmask = BcTrainConfig(
        **base_kw, cand_target_all_rows=True, actor_vh_all_rows=True, train_privq=False
    )
    assert cfg_default.need_critic_mask is True
    assert cfg_actor_no_cmask.need_critic_mask is False

    state = init_bc_train_state(actor_cfg, privq_cfg, cfg_default, seed=31, device=device)
    raw = make_synthetic_batch_np(
        np.random.default_rng(32), 8, wire_version=7, max_events=96, pad_tail=1
    )
    # Only row 0 has critic_mask=1; rows 1..6 are active decisions with critic_mask=0; row 7 is padded.
    raw["critic_mask_f32"][:] = 0.0
    raw["critic_mask_f32"][0] = 1.0

    raw_pert_mid = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    raw_pert_mid["kyoku_dpts_f32"][1:7] = -18000.0
    raw_pert_mid["final_rank4_u8"][1:7] = np.array([3, 2, 1, 0], dtype=np.uint8)

    raw_pert_pad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    raw_pert_pad["kyoku_dpts_f32"][7] = 24000.0
    raw_pert_pad["final_rank4_u8"][7] = np.array([0, 1, 2, 3], dtype=np.uint8)

    b0 = host_dict_to_device_batch(raw, device, actor_cfg, cfg_default)
    b_mid = host_dict_to_device_batch(raw_pert_mid, device, actor_cfg, cfg_default)
    b_pad = host_dict_to_device_batch(raw_pert_pad, device, actor_cfg, cfg_default)

    d_def = compute_global_denoms(b0, cfg_default)
    d_all = compute_global_denoms(b0, cfg_all)
    assert float(d_def.ct_n) == 1.0 and float(d_all.ct_n) == 7.0
    assert float(d_def.actor_v_seat_n) == 4.0 and float(d_all.actor_v_seat_n) == 28.0
    assert float(d_def.actor_hlg_w) == 1.0 and float(d_all.actor_hlg_w) == 7.0
    # PrivQ denominators remain kyoku-subsampled regardless of actor_vh_all_rows!
    assert float(d_all.q_w) == 1.0 and float(d_all.v_seat_w) == 4.0 and float(d_all.hlg_w) == 1.0

    # Default flags: rows 1..6 (critic_mask==0) are masked out of CandTarget & Actor VH.
    (l_d0, aux_d0), g_d0 = jax.value_and_grad(
        lambda p: actor_bc_microbatch_loss(p, actor_cfg, cfg_default, b0), has_aux=True
    )(state.actor_params)
    (l_dm, aux_dm), g_dm = jax.value_and_grad(
        lambda p: actor_bc_microbatch_loss(p, actor_cfg, cfg_default, b_mid), has_aux=True
    )(state.actor_params)
    assert abs(float(l_d0) - float(l_dm)) < 1.0e-6
    assert abs(float(aux_d0["l_cand_target"]) - float(aux_dm["l_cand_target"])) < 1.0e-6
    for k in ("cand_target.w", "critic.w_rank4", "critic.w_hlgauss"):
        assert float(np.max(np.abs(np.asarray(g_d0[k]) - np.asarray(g_dm[k])))) < 1.0e-6

    # All-rows flags: rows 1..6 ARE supervised, while padded row 7 stays strictly masked out.
    (l_a0, aux_a0), g_a0 = jax.value_and_grad(
        lambda p: actor_bc_microbatch_loss(p, actor_cfg, cfg_all, b0), has_aux=True
    )(state.actor_params)
    (l_am, aux_am), g_am = jax.value_and_grad(
        lambda p: actor_bc_microbatch_loss(p, actor_cfg, cfg_all, b_mid), has_aux=True
    )(state.actor_params)
    (l_ap, aux_ap), g_ap = jax.value_and_grad(
        lambda p: actor_bc_microbatch_loss(p, actor_cfg, cfg_all, b_pad), has_aux=True
    )(state.actor_params)
    assert abs(float(l_a0) - float(l_am)) > 1.0e-4
    assert abs(float(aux_a0["l_cand_target"]) - float(aux_am["l_cand_target"])) > 1.0e-3
    for k in ("cand_target.w", "critic.w_rank4", "critic.w_hlgauss"):
        assert float(np.max(np.abs(np.asarray(g_a0[k]) - np.asarray(g_am[k])))) > 1.0e-5
    assert abs(float(l_a0) - float(l_ap)) < 1.0e-6
    assert abs(float(aux_a0["l_cand_target"]) - float(aux_ap["l_cand_target"])) < 1.0e-6
    for k in ("cand_target.w", "critic.w_rank4", "critic.w_hlgauss"):
        assert float(np.max(np.abs(np.asarray(g_a0[k]) - np.asarray(g_ap[k])))) < 1.0e-6

    # Actor-only batch with critic_mask_f32=None works seamlessly when both all-rows flags are True.
    b_no_cm = host_dict_to_device_batch(raw, device, actor_cfg, cfg_actor_no_cmask)
    assert b_no_cm.critic_mask_f32 is None
    l_nc, aux_nc = actor_bc_microbatch_loss(
        state.actor_params, actor_cfg, cfg_actor_no_cmask, b_no_cm
    )
    assert abs(float(l_nc) - float(l_a0)) < 1.0e-6
    assert abs(float(aux_nc["l_cand_target"]) - float(aux_a0["l_cand_target"])) < 1.0e-6


def test_wsd_decay_start_frac_and_label_smoothing_cooldown_no_recompile() -> None:
    """Verify exact WSD decay_start=80%, linear LS cooldown 0.015->0.005, win/lc<=2 guard, 0 recompiles."""
    # 1) Legacy (81%) vs direct wsd_decay_start_frac=0.80 (exact 80%).
    assert wsd_decay_start_step(0.05, 0.80, 1000, decay_start_frac=-1.0) == 810.0
    assert wsd_decay_start_step(0.05, 0.80, 1000, decay_start_frac=0.80) == 800.0
    assert wsd_lr_bc(1.0, 0.1, 0.05, 0.80, 810, 1000, decay_start_frac=-1.0) == 1.0
    assert wsd_lr_bc(1.0, 0.1, 0.05, 0.80, 800, 1000, decay_start_frac=0.80) == 1.0
    assert wsd_lr_bc(1.0, 0.1, 0.05, 0.80, 801, 1000, decay_start_frac=0.80) < 1.0
    assert abs(wsd_lr_bc(1.0, 0.1, 0.05, 0.80, 900, 1000, decay_start_frac=0.80) - 0.55) < 1.0e-12
    assert abs(wsd_lr_bc(1.0, 0.1, 0.05, 0.80, 1000, 1000, decay_start_frac=0.80) - 0.10) < 1.0e-12

    # 2) Linear LS cooldown 0.015 -> 0.005 across steps 801..1000.
    for s, expected in (
        (1, 0.015),
        (50, 0.015),
        (800, 0.015),
        (850, 0.0125),
        (900, 0.010),
        (950, 0.0075),
        (1000, 0.005),
        (1100, 0.005),
    ):
        got = wsd_label_smoothing_bc(0.015, 0.005, 0.05, 0.80, s, 1000, decay_start_frac=0.80)
        assert abs(got - expected) < 1.0e-12, f"step={s}: got {got}, expected {expected}"
    assert (
        wsd_label_smoothing_bc(0.015, -1.0, 0.05, 0.80, 950, 1000, decay_start_frac=0.80) == 0.015
    )

    # 3) Dynamic cur_ls honors win-legal & lc<=2 guard and incurs ZERO XLA recompiles.
    device = jax.devices()[0]
    actor_cfg, _ = build_model_configs(preset="5m_clean", wire_version=6)
    bc_cfg = BcTrainConfig(
        preset="5m_clean",
        wire_version=6,
        max_events=72,
        batch_size=4,
        grad_accum=2,
        label_smoothing=0.015,
        label_smoothing_end=0.005,
        wsd_decay_start_frac=0.80,
        train_privq=False,
    )
    state = init_bc_train_state(actor_cfg, None, bc_cfg, seed=41, device=device)
    raw = make_synthetic_batch_np(np.random.default_rng(42), 8, wire_version=6, max_events=72)
    # Row 0: lc==2 (zero smoothing); Row 1: lc>=4 with win kind=9 (zero smoothing); Rows 2..7: lc>=4 normal.
    raw["cand_mask_u8"][0, :] = 0
    raw["cand_mask_u8"][0, :2] = 1
    raw["chosen_idx_i32"][0] = 0
    raw["cand_mask_u8"][1, :4] = 1
    raw["cand_desc_i8"][1, 2, 1] = np.int8(9)
    raw["chosen_idx_i32"][1] = 0
    for b in range(2, 8):
        raw["cand_mask_u8"][b, :5] = 1
        raw["cand_desc_i8"][b, :, 1] = np.int8(1)
        raw["chosen_idx_i32"][b] = 0

    # Pure guard check: batch with ONLY lc<=2 and win-legal rows has smooth_ce == hard_ce!
    raw_guard = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    raw_guard["actor_weight_f32"][2:] = 0.0
    b_guard = host_dict_to_device_batch(raw_guard, device, actor_cfg, bc_cfg)
    _, aux_g = actor_bc_microbatch_loss(
        state.actor_params, actor_cfg, bc_cfg, b_guard, label_smoothing=jnp.float32(0.05)
    )
    assert abs(float(aux_g["sum_w_ce_smooth"]) - float(aux_g["sum_w_ce_hard"])) < 1.0e-6

    # Verify JIT train_step compiles once across varying cur_ls values and exact smooth_ce change.
    batch = host_dict_to_device_batch(raw, device, actor_cfg, bc_cfg)
    step_fn = make_bc_train_step_fn(actor_cfg, None, bc_cfg, kernel_ops={})
    lr = np.float32(0.0)  # zero LR keeps params fixed so we compare exact cur_ls sensitivity
    cur_state = state
    smooth_vals: list[float] = []
    hard_vals: list[float] = []
    for cur_ls in (0.015, 0.010, 0.005, 0.0):
        cur_state, m = step_fn(cur_state, batch, lr, lr, np.float32(cur_ls))
        smooth_vals.append(float(m["smooth_ce"]))
        hard_vals.append(float(m["ce"]))
    assert step_fn._cache_size() == 1, f"Expected 1 JIT compilation, got {step_fn._cache_size()}"
    assert abs(smooth_vals[-1] - hard_vals[-1]) < 1.0e-6
    assert abs(smooth_vals[0] - hard_vals[0]) > 1.0e-4
    # Linear interpolation in cur_ls: midpoint (0.010) is exact 2/3 of the way from 0.0 to 0.015.
    expected_mid = hard_vals[0] + (0.010 / 0.015) * (smooth_vals[0] - hard_vals[0])
    assert abs(smooth_vals[1] - expected_mid) < 1.0e-5


def test_max_active_decisions_tail_masking_and_budget_runner() -> None:
    """Verify exact tail-row masking helper and end-to-end synthetic exit at exact budget."""
    aw = np.array([1.0, 0.0, 2.0, 1.5, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    cm = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    aw_orig = aw.copy()
    cm_orig = cm.copy()

    # Interior batch: unmodified.
    aw_i, cm_i, kept_i, cap_i = mask_excess_active_rows(aw, cm, 10)
    assert aw_i is aw and cm_i is cm and kept_i == 5 and cap_i is False

    # Exact fit: unmodified, hit_cap=True.
    aw_e, cm_e, kept_e, cap_e = mask_excess_active_rows(aw, cm, 5)
    assert aw_e is aw and cm_e is cm and kept_e == 5 and cap_e is True

    # Boundary truncation to 3 active rows (indices 0, 2, 3 -> cut=4).
    aw_t, cm_t, kept_t, cap_t = mask_excess_active_rows(aw, cm, 3)
    assert kept_t == 3 and cap_t is True
    assert np.array_equal(aw, aw_orig) and np.array_equal(cm, cm_orig)
    assert int(np.count_nonzero(aw_t > 0.0)) == 3
    assert np.array_equal(aw_t[:4], aw_orig[:4])
    assert np.all(aw_t[4:] == 0.0)
    assert cm_t is not None and np.array_equal(cm_t[:4], cm_orig[:4]) and np.all(cm_t[4:] == 0.0)

    # Zero remaining: all zeroed.
    aw_z, cm_z, kept_z, cap_z = mask_excess_active_rows(aw, cm, 0)
    assert kept_z == 0 and cap_z is True and np.all(aw_z == 0.0)
    assert cm_z is not None and np.all(cm_z == 0.0)

    assert (
        estimate_sched_total_steps(
            train_games=100_000,
            epochs=2,
            global_batch=8192,
            max_active_decisions=81_920_000,
        )
        == 10_000
    )

    # End-to-end synthetic BC runner test: global_batch=8, budget=11 -> 2 steps (8 + 3 = 11) + SWA.
    with tempfile.TemporaryDirectory(prefix="hydra3_r12_budget_") as td:
        out_dir = Path(td)
        argv = (
            f"--synthetic-bench --out-dir={out_dir} --preset=5m_clean --wire-version=6 "
            "--batch-size=4 --grad-accum=2 --no-train-privq --max-active-decisions=11 "
            "--swa-snapshots=2 --swa-tail-frac=0.5 --label-smoothing=0.015 "
            "--label-smoothing-end=0.005 --wsd-decay-start-frac=0.5 "
            "--hlgauss-mode=open_tail_10k --log-every=1 --save-every=0"
        ).split()
        assert run_bc_main(argv) == 0
        lines = [
            json.loads(line)
            for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) == 2 and lines[0]["decisions"] == 8 and lines[1]["decisions"] == 11
        assert (out_dir / "actor.swa_k00_step1.safetensors").is_file()
        assert (out_dir / "actor.swa_k01_step2.safetensors").is_file()
        swa_meta = load_safetensors_metadata(out_dir / "actor.swa.safetensors")
        assert swa_meta["ema_kind"] == "swa" and swa_meta["swa_num_snapshots"] == "2"
        assert swa_meta["hlgauss_mode"] == "open_tail_10k"


def test_swa_schedule_and_fp64_five_snapshot_averaging() -> None:
    """Verify SWA target step schedule and exact FP64 5-snapshot equal-weight safetensors mean."""
    assert compute_swa_target_steps(10000, 5, 0.04) == [9600, 9700, 9800, 9900, 10000]
    assert compute_swa_target_steps(1000, 5, 0.04) == [960, 970, 980, 990, 1000]
    assert compute_swa_target_steps(100, 1, 0.04) == [100]
    assert compute_swa_target_steps(100, 0, 0.04) == []

    device = jax.devices()[0]
    actor_cfg, _ = build_model_configs(preset="5m_clean", wire_version=6)
    bc_cfg = BcTrainConfig(
        preset="5m_clean",
        wire_version=6,
        max_events=72,
        batch_size=4,
        grad_accum=2,
        hlgauss_mode="open_tail_10k",
        train_privq=False,
    )
    base_state = init_bc_train_state(actor_cfg, None, bc_cfg, seed=55, device=device)
    base_np = params_to_numpy_f32(base_state.actor_params)

    with tempfile.TemporaryDirectory(prefix="hydra3_r12_swa5_") as td:
        out_dir = Path(td)
        steps = [960, 970, 980, 990, 1000]
        snap_dicts: list[dict[str, np.ndarray]] = []
        snap_paths: list[Path] = []
        scales = [0.97, 0.99, 1.01, 1.03, 1.05]
        for idx, (st_step, sc) in enumerate(zip(steps, scales, strict=True)):
            p_np = {
                k: np.ascontiguousarray(v * np.float32(sc) + np.float32(idx * 1.0e-3), np.float32)
                for k, v in base_np.items()
            }
            snap_dicts.append(p_np)
            p_jax = {k: jnp.asarray(v) for k, v in p_np.items()}
            sp = save_swa_snapshot_checkpoint(
                out_dir,
                snapshot_idx=idx,
                actor_params=p_jax,
                actor_cfg=actor_cfg,
                bc_cfg=bc_cfg,
                git_sha="abcdef123456",
                step=st_step,
                total_decisions=st_step * 8,
            )
            assert sp.name == f"actor.swa_k{idx:02d}_step{st_step}.safetensors"
            snap_paths.append(sp)

        swa_out = out_dir / "actor.swa.safetensors"
        meta_out = average_swa_safetensors(snap_paths, swa_out, actor_cfg=actor_cfg)
        assert swa_out.is_file()
        assert meta_out["arch"] == "5m_clean"
        assert meta_out["git_sha"] == "abcdef123456"
        assert meta_out["hlgauss_mode"] == "open_tail_10k"
        assert meta_out["is_ema"] == "false"
        assert meta_out["ema_kind"] == "swa"
        assert meta_out["swa_num_snapshots"] == "5"
        assert json.loads(meta_out["swa_sources_json"]) == [p.name for p in snap_paths]

        with st_safe_open(str(swa_out), framework="numpy") as f:
            keys = list(f.keys())
            shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in keys}
        inferred = infer_model_cfg_from_ckpt(keys, shapes, is_priv_qcritic=False, metadata=meta_out)
        assert inferred == actor_cfg

        reloaded = load_safetensors_params(swa_out, actor_cfg, strict=True)
        rel_np = params_to_numpy_f32(reloaded)
        for k in base_np:
            expected_f32 = np.ascontiguousarray(
                np.mean(
                    np.stack([sd[k].astype(np.float64) for sd in snap_dicts], axis=0),
                    axis=0,
                    dtype=np.float64,
                ),
                dtype=np.float32,
            )
            assert np.array_equal(rel_np[k], expected_f32), f"FP64 SWA mean mismatch on {k}"

        expected_canary = compute_canary_logit_hash(rel_np, actor_cfg)
        assert meta_out["canary_logit_hash"] == expected_canary

        # Verify SwaTracker early-exit behavior captures final step when not already in schedule.
        early_dir = out_dir / "early"
        early_dir.mkdir()
        tr = SwaTracker(early_dir, target_steps=100, num_snapshots=5, tail_frac=0.04)
        assert tr.target_steps_list == [96, 97, 98, 99, 100]
        assert not tr.should_capture(95) and tr.should_capture(96)
        tr.capture(
            base_state.actor_params, actor_cfg, bc_cfg, git_sha="dead", step=96, total_decisions=96
        )
        assert not tr.should_capture(96)
        out_early = tr.finalize(
            base_state.actor_params, actor_cfg, bc_cfg, git_sha="dead", step=97, total_decisions=97
        )
        assert out_early == early_dir / "actor.swa.safetensors"
        assert (early_dir / "actor.swa_k00_step96.safetensors").is_file()
        assert (early_dir / "actor.swa_k01_step97.safetensors").is_file()
        assert load_safetensors_metadata(out_early)["swa_num_snapshots"] == "2"


if __name__ == "__main__":
    for _fn in (
        test_cli_defaults_all_off_and_validation,
        test_hlgauss_open_tail_10k_and_legacy_unchanged,
        test_b2_mean_weight_exact_half_ratio,
        test_cand_target_and_actor_vh_all_rows_masking,
        test_wsd_decay_start_frac_and_label_smoothing_cooldown_no_recompile,
        test_max_active_decisions_tail_masking_and_budget_runner,
        test_swa_schedule_and_fp64_five_snapshot_averaging,
    ):
        _fn()
        print(f"PASS {_fn.__name__}", flush=True)
