"""Fast pure-CPU unit & smoke tests for PrivQ-Search calibration fine-tuner.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 hydra3_tpu/legacy/tests/test_privq_search_calib.py
"""

from __future__ import annotations

# ruff: noqa: E402
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "legacy" / "scripts"
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp
import numpy as np
import train_privq_search_calib as calib  # type: ignore[import-not-found]
from hydra3_tpu.config import (
    MAX_EVENTS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    payoff_vector,
)
from hydra3_tpu.optim import param_allows_wd
from hydra3_tpu.safetensors_io import init_model_params


def test_1_exp_tilt_rank4_exactness_monotonicity_and_clamps() -> None:
    """Verify solve_exp_tilt_rank4 exact expectation, monotone tilt, edge clamps, and zero NaNs."""
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)  # [1.0, 0.6, 0.0, -1.2]
    p_base = jnp.asarray(
        [
            [0.25, 0.25, 0.25, 0.25],
            [0.70, 0.20, 0.08, 0.02],
            [0.02, 0.08, 0.20, 0.70],
            [0.999, 0.001, 0.0, 0.0],
            [0.0, 0.0, 0.001, 0.999],
            [0.40, 0.30, 0.20, 0.10],
            [0.40, 0.30, 0.20, 0.10],
        ],
        dtype=jnp.float32,
    )
    u_targets = jnp.asarray([-0.85, -0.45, 0.40, -1.10, 0.90, -5.0, 5.0], dtype=jnp.float32)
    p_out = calib.solve_exp_tilt_rank4(p_base, u_targets, u4)
    p_np = np.asarray(p_out, dtype=np.float64)
    u4_np = np.asarray(u4, dtype=np.float64)

    assert np.all(np.isfinite(p_np)), f"Non-finite probabilities in exp-tilt output: {p_np}"
    assert np.all(p_np > 0.0), f"Expected strictly positive probabilities, got {p_np}"
    assert np.allclose(np.sum(p_np, axis=-1), 1.0, atol=1.0e-5)

    exp_u = np.sum(p_np * u4_np[None, :], axis=-1)
    # Interior rows 0..4 must recover E[u4] == u_target within 1e-4.
    for i in range(5):
        err = abs(float(exp_u[i]) - float(u_targets[i]))
        assert err < 1.0e-4, f"Row {i}: E[u4]={exp_u[i]:.6f} vs target={float(u_targets[i]):.6f}"

    # Clamped boundary rows 5..6 must land at [u_min + 1e-3, u_max - 1e-3] cleanly.
    assert abs(float(exp_u[5]) - (float(np.min(u4_np)) + 1.0e-3)) < 1.0e-4
    assert abs(float(exp_u[6]) - (float(np.max(u4_np)) - 1.0e-3)) < 1.0e-4

    # Verify exact exponential-tilt monotonicity (no bimodal jump): log(p_out / p0) is linear in u4.
    p0_floor = np.maximum(np.asarray(p_base, dtype=np.float64), 1.0e-4)
    p0_floor /= np.sum(p0_floor, axis=-1, keepdims=True)
    for i in range(5):
        log_ratio = np.log(p_np[i] / p0_floor[i])
        slopes = (log_ratio[:3] - log_ratio[3]) / (u4_np[:3] - u4_np[3])
        assert np.allclose(slopes, slopes[0], atol=1.0e-3), (
            f"Row {i}: non-monotone / non-exponential tilt slopes={slopes}"
        )
        # Downward tilt from uniform prior (row 0) must be strictly increasing toward 4th place.
        if i == 0:
            assert p_np[0, 3] > p_np[0, 2] > p_np[0, 1] > p_np[0, 0]


def _make_tiny_calib_batch(batch_size: int = 4, seed: int = 17) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok_pub = rng.normal(0.0, 0.25, (batch_size, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    priv_ext = rng.normal(0.0, 0.25, (batch_size, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)
    tok_pub_u16 = jax.lax.bitcast_convert_type(jnp.asarray(tok_pub, dtype=jnp.bfloat16), jnp.uint16)
    priv_ext_u16 = jax.lax.bitcast_convert_type(
        jnp.asarray(priv_ext, dtype=jnp.bfloat16), jnp.uint16
    )

    events = np.zeros((batch_size, MAX_EVENTS), dtype=np.uint32)
    events[:, 0] = np.uint32((0 & 3) | (1 << 2) | (4 << 6) | (1 << 13))
    ev_lens = np.ones((batch_size,), dtype=np.int32)

    chosen_desc = np.full((batch_size, 16), -1, dtype=np.int8)
    fatal_desc = np.full((batch_size, 16), -1, dtype=np.int8)
    safe_desc = np.full((batch_size, 16), -1, dtype=np.int8)
    for b in range(batch_size):
        # Safe discard on tile face b
        chosen_desc[b, 0] = b
        chosen_desc[b, 1] = calib.KIND_DISCARD
        chosen_desc[b, 3] = b
        chosen_desc[b, 4] = 0
        chosen_desc[b, 7] = b
        # Distinct fatal discard on tile face 10 + b
        fatal_desc[b, 0] = 10 + b
        fatal_desc[b, 1] = calib.KIND_DISCARD
        fatal_desc[b, 3] = 10 + b
        fatal_desc[b, 4] = 0
        fatal_desc[b, 7] = 10 + b
        # Distinct safe non-chosen discard on tile face 20 + b
        safe_desc[b, 0] = 20 + b
        safe_desc[b, 1] = calib.KIND_DISCARD
        safe_desc[b, 3] = 20 + b
        safe_desc[b, 4] = 0
        safe_desc[b, 7] = 20 + b

    u4_np = payoff_vector("arena")
    term_rel_rank4 = np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (batch_size, 1))
    term_ret_u = np.full((batch_size,), float(u4_np[0]), dtype=np.float32)
    p_base4 = np.tile(np.array([0.35, 0.30, 0.20, 0.15], dtype=np.float32), (batch_size, 1))
    return {
        "tok_pub_u16": tok_pub_u16,
        "priv_extra_u16": priv_ext_u16,
        "events_u32": jnp.asarray(events),
        "event_lens": jnp.asarray(ev_lens),
        "chosen_desc_i8": jnp.asarray(chosen_desc),
        "fatal_desc_i8": jnp.asarray(fatal_desc),
        "has_fatal_ron": jnp.ones((batch_size,), dtype=jnp.bool_),
        "safe_desc_i8": jnp.asarray(safe_desc),
        "has_safe_nc": jnp.ones((batch_size,), dtype=jnp.bool_),
        "is_belief": jnp.array([True, False, True, False][:batch_size], dtype=jnp.bool_),
        "u_ron_cf": jnp.full((batch_size,), -1.05, dtype=jnp.float32),
        "p_base4": jnp.asarray(p_base4),
        "term_rel_rank4": jnp.asarray(term_rel_rank4),
        "term_ret_u": jnp.asarray(term_ret_u),
        "hlgauss_tgt": jnp.full((batch_size,), 3200.0, dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((batch_size,), dtype=jnp.float32),
    }


def test_2_single_step_loss_ron_cf_l2_anchor_and_simbav2_proj() -> None:
    """Verify finite grads, L_ron_cf pull toward u_ron_cf, L2 anchor to params_base, SimBaV2 L2."""
    # Note: Hydra3 v7.2 HEAD_DIM is fixed at 64, so H=2 requires width = 2 * 64 = 128.
    cfg = V72ModelConfig(
        preset="tiny_calib_test",
        width=128,
        depth=1,
        heads=2,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_dist_q_rank4=True,
    )
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    params_base = init_model_params(cfg, seed=101)
    params = {k: jnp.array(v, copy=True) for k, v in params_base.items()}
    opt_state = calib.init_calib_opt_state(params)
    batch = _make_tiny_calib_batch(batch_size=4, seed=17)

    # 2a. Inactive fatal-Ron mask must produce exact 0.0 l_ron_cf.
    batch_no_ron = {**batch, "has_fatal_ron": jnp.zeros((4,), dtype=jnp.bool_)}
    loss_noron, aux_noron = calib.privq_calib_loss(
        params, cfg, batch_no_ron, u4, ron_cf_weight=0.35, kernel_ops={}
    )
    assert math.isfinite(float(loss_noron))
    assert float(aux_noron["l_ron_cf"]) == 0.0

    # 2b. Single step + 3-step trajectory must reduce fatal-Ron Q_u toward u_ron_cf (-1.05).
    loss0, aux0 = calib.privq_calib_loss(params, cfg, batch, u4, ron_cf_weight=1.0, kernel_ops={})
    q_fat_before = float(aux0["q_u_fatal_mean"])
    l_ron_before = float(aux0["l_ron_cf"])
    assert math.isfinite(float(loss0)) and math.isfinite(q_fat_before)

    lr = jnp.float32(3.0e-3)
    for _ in range(3):
        params, opt_state, step_aux = calib.calib_train_step(
            params,
            opt_state,
            params_base,
            cfg,
            batch,
            u4,
            lr=lr,
            ron_cf_weight=1.0,
            l2_anchor=0.005,
            max_grad_norm=0.5,
            kernel_ops={},
        )
        assert float(step_aux["nonfinite"]) == 0.0
        assert math.isfinite(float(step_aux["grad_norm"]))
        assert float(step_aux["grad_norm"]) > 0.0

    _, aux1 = calib.privq_calib_loss(params, cfg, batch, u4, ron_cf_weight=1.0, kernel_ops={})
    q_fat_after = float(aux1["q_u_fatal_mean"])
    l_ron_after = float(aux1["l_ron_cf"])
    assert q_fat_after < q_fat_before - 1.0e-3, (
        f"Expected fatal Q_u to move toward u_ron_cf=-1.05, got {q_fat_before:.5f} -> {q_fat_after:.5f}"
    )
    assert l_ron_after < l_ron_before, (
        f"Expected l_ron_cf to decrease, got {l_ron_before:.5f} -> {l_ron_after:.5f}"
    )

    # 2c. SimBaV2 unit-sphere row L2 projection must hold on critic.w_sb1 and critic.w_sb2.
    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        row_norms = np.linalg.norm(np.asarray(params[sb_key], dtype=np.float64), axis=-1)
        assert np.allclose(row_norms, 1.0, atol=1.0e-5), (
            f"{sb_key} row norms deviated from unit sphere: "
            f"min={row_norms.min():.6f} max={row_norms.max():.6f}"
        )

    # 2d. Decoupled L2 anchor must pull toward params_base (NOT toward 0!).
    # Construct base = +2.0 and displaced = +1.5 on layers.0.w_down (between 0 and +2.0):
    # standard WD toward 0 would decrease it (< 1.5), whereas anchor toward base increases it (> 1.5).
    test_key = "layers.0.w_down"
    exempt_key = "final_norm.gamma"
    assert param_allows_wd(test_key)
    assert not param_allows_wd(exempt_key)

    p_ref = {k: jnp.array(v, copy=True) for k, v in params_base.items()}
    p_ref[test_key] = jnp.full_like(p_ref[test_key], 2.0)
    p_disp = {k: jnp.array(v, copy=True) for k, v in p_ref.items()}
    p_disp[test_key] = jnp.full_like(p_disp[test_key], 1.5)
    p_disp[exempt_key] = jnp.full_like(p_disp[exempt_key], 1.5)
    zero_grads = {k: jnp.zeros_like(v) for k, v in p_disp.items()}
    opt_zero = calib.init_calib_opt_state(p_disp)

    p_anchored, _, opt_m = calib.calib_optimizer_step(
        p_disp,
        zero_grads,
        opt_zero,
        p_ref,
        cfg,
        lr=jnp.float32(0.1),
        l2_anchor=0.5,
        max_grad_norm=0.5,
    )
    assert float(opt_m["nonfinite"]) == 0.0
    # Expected: 1.5 - (0.1 * 0.5) * (1.5 - 2.0) = 1.525 (strictly toward +2.0, away from 0!)
    expected_val = 1.5 - 0.05 * (1.5 - 2.0)
    assert np.allclose(np.asarray(p_anchored[test_key]), expected_val, atol=1.0e-5), (
        f"L2 anchor failed to pull toward params_base: got mean={float(jnp.mean(p_anchored[test_key]))}"
    )
    # Norm gamma is WD-exempt -> must remain untouched at 1.5!
    assert np.allclose(np.asarray(p_anchored[exempt_key]), 1.5, atol=1.0e-6)

    # 2e. NaN gradient guard must leave params, opt_state, and step completely unchanged.
    nan_grads = {k: jnp.zeros_like(v) for k, v in p_disp.items()}
    nan_grads[test_key] = jnp.full_like(p_disp[test_key], jnp.nan)
    p_nf, opt_nf, nf_m = calib.calib_optimizer_step(
        p_disp, nan_grads, opt_zero, p_ref, cfg, lr=jnp.float32(0.1), l2_anchor=0.5
    )
    assert float(nf_m["nonfinite"]) == 1.0
    assert int(opt_nf.step) == int(opt_zero.step)
    assert np.array_equal(np.asarray(p_nf[test_key]), np.asarray(p_disp[test_key]))


def test_3_action_id_to_discard_tile_red5_and_fatal_ron_finder() -> None:
    """Verify action_id_to_discard_tile_red5 across discards, red-5s, tsumogiri, and non-discards."""
    # Regular discards 0..33
    for t in range(34):
        assert calib.action_id_to_discard_tile_red5(t) == (t, False)

    # Red-5 discards 34, 35, 36 -> 5m(4), 5p(13), 5s(22)
    assert calib.action_id_to_discard_tile_red5(34) == (4, True)
    assert calib.action_id_to_discard_tile_red5(35) == (13, True)
    assert calib.action_id_to_discard_tile_red5(36) == (22, True)

    # Fused Riichi regular & red-5 discards 87..123
    for t in range(34):
        assert calib.action_id_to_discard_tile_red5(87 + t) == (t, False)
    assert calib.action_id_to_discard_tile_red5(87 + 34) == (4, True)
    assert calib.action_id_to_discard_tile_red5(87 + 35) == (13, True)
    assert calib.action_id_to_discard_tile_red5(87 + 36) == (22, True)

    # Tsumogiri (71) and Riichi-Tsumogiri (124) regular & red-5 via desc_row
    desc_reg = np.full((16,), -1, dtype=np.int8)
    desc_reg[calib.DESC_COL_KIND] = calib.KIND_TSUMOGIRI
    desc_reg[calib.DESC_COL_PRIMARY_FACE] = 17
    desc_reg[calib.DESC_COL_PRIMARY_RED] = 0
    assert calib.action_id_to_discard_tile_red5(71, desc_reg) == (17, False)
    assert calib.action_id_to_discard_tile_red5(124, desc_reg) == (17, False)

    desc_red = np.full((16,), -1, dtype=np.int8)
    desc_red[calib.DESC_COL_KIND] = calib.KIND_TSUMOGIRI
    desc_red[calib.DESC_COL_PRIMARY_FACE] = 13
    desc_red[calib.DESC_COL_PRIMARY_RED] = 1
    assert calib.action_id_to_discard_tile_red5(71, desc_red) == (13, True)
    assert calib.action_id_to_discard_tile_red5(124, desc_red) == (13, True)
    assert calib.action_id_to_discard_tile_red5(71, None) == (-1, False)

    # Non-discard actions: self-kans (37..70), riichi (72), tsumo (73), ron (74), calls/pass (75..86)
    for aid in [*range(37, 71), 72, 73, 74, 75, 76, 77, 78, 84, 85, 86, -1, 125]:
        assert calib.action_id_to_discard_tile_red5(aid, desc_reg) == (-1, False)

    # find_worst_fatal_ron selects most negative ron_util_delta (including red-5 extra dora)
    aids = np.array([74, 5, 13, 35, 71], dtype=np.int32)
    descs = np.full((5, 16), -1, dtype=np.int8)
    descs[4, calib.DESC_COL_PRIMARY_FACE] = 5
    descs[4, calib.DESC_COL_PRIMARY_RED] = 0
    di = np.zeros((34,), dtype=np.float32)
    rud = np.zeros((34,), dtype=np.float32)
    rud5 = np.zeros((3,), dtype=np.float32)
    di[5] = 1.0
    di[13] = 1.0
    rud[5] = -0.35
    rud[13] = -0.50
    rud5[1] = -0.82  # Red 5p (aid=35) is strictly worse than black 5p (aid=13)
    found, slot, worst_rud = calib.find_worst_fatal_ron(aids, descs, 5, di, rud, rud5)
    assert found and slot == 3 and abs(worst_rud - (-0.82)) < 1.0e-6


def test_4_stable_rank_and_hanchan_backfill() -> None:
    """Verify compute_stable_rank on known spectra and exact HanchanCollector kyoku backfill."""
    for n in (8, 32):
        sr_eye = calib.compute_stable_rank(np.eye(n, dtype=np.float32))
        assert abs(sr_eye - float(n)) < 1.0e-4, f"Identity({n}) stable rank={sr_eye}"

    u = np.arange(1, 17, dtype=np.float32)[:, None]
    v = np.arange(1, 9, dtype=np.float32)[None, :]
    sr_r1 = calib.compute_stable_rank(u @ v)
    assert abs(sr_r1 - 1.0) < 1.0e-5, f"Rank-1 stable rank={sr_r1}"

    diag_mat = np.diag([2.0, 1.0, 1.0, 1.0]).astype(np.float32)
    # ||W||_F^2 = 4 + 1 + 1 + 1 = 7, ||W||_2^2 = 4 -> 1.75
    assert abs(calib.compute_stable_rank(diag_mat) - 1.75) < 1.0e-5
    assert calib.compute_stable_rank(np.zeros((8, 8), dtype=np.float32)) == 0.0

    # Verify HanchanCollector exact kyoku remaining-score-delta backfill (e.g. Riichi -1000 then win +8000)
    col = calib.HanchanCollector(num_cohorts=1, batch_per_cohort=1)
    z_tok = np.zeros((SEQ_LEN, 128), dtype=np.uint16)
    z_pe = np.zeros((SEQ_LEN, 16), dtype=np.uint16)
    z_ev = np.zeros((MAX_EVENTS,), dtype=np.uint32)
    z_d = np.zeros((16,), dtype=np.int8)
    z_p4 = np.zeros((4,), dtype=np.float32)

    # Step 0: seat 1 declares Riichi (-1000 pts = -10.0 raw MahCu units)
    r0 = calib._PendingTransition(
        actor_seat=1,
        ds_prefix_at_t=float(col.kyoku_ds_prefix[0, 0, 1]),
        tok_pub_u16=z_tok,
        priv_extra_u16=z_pe,
        events_u32=z_ev,
        event_lens=0,
        chosen_desc_i8=z_d,
        fatal_desc_i8=z_d,
        has_fatal_ron=False,
        is_belief=False,
        u_ron_cf=0.0,
        p_base4=z_p4,
    )
    col.add_record(0, 0, r0)
    done0 = col.on_post_step(
        0,
        np.array([[0.0, -10.0, 0.0, 0.0]], dtype=np.float32),
        np.array([0], dtype=np.uint8),
        np.array([0], dtype=np.uint8),
        np.array([[0, 1, 2, 3]], dtype=np.int8),
    )
    assert not done0

    # Step 1: seat 1 wins (+9000 pts = +90.0 raw MahCu units), kyoku + hanchan terminate
    r1 = calib._PendingTransition(
        actor_seat=1,
        ds_prefix_at_t=float(col.kyoku_ds_prefix[0, 0, 1]),
        tok_pub_u16=z_tok,
        priv_extra_u16=z_pe,
        events_u32=z_ev,
        event_lens=0,
        chosen_desc_i8=z_d,
        fatal_desc_i8=z_d,
        has_fatal_ron=False,
        is_belief=True,
        u_ron_cf=0.0,
        p_base4=z_p4,
    )
    col.add_record(0, 0, r1)
    done1 = col.on_post_step(
        0,
        np.array([[-80.0, 90.0, 0.0, -10.0]], dtype=np.float32),
        np.array([1], dtype=np.uint8),
        np.array([1], dtype=np.uint8),
        np.array([[3, 0, 1, 2]], dtype=np.int8),
    )
    assert len(done1) == 1
    recs_fin, trk_fin = done1[0]
    # Step 0 remaining kyoku delta = -1000 + 9000 = +8000; Step 1 remaining kyoku delta = +9000!
    assert abs(recs_fin[0].hlgauss_tgt - 8000.0) < 1.0e-4 and recs_fin[0].hlgauss_mask == 1.0
    assert abs(recs_fin[1].hlgauss_tgt - 9000.0) < 1.0e-4 and recs_fin[1].hlgauss_mask == 1.0

    # Ring append verifies actor-relative rank4 rotation for seat 1 (abs ranks [3, 0, 1, 2] -> rel [0, 1, 2, 3])
    ring = calib.CalibRingBuffer(capacity=8)
    ring.append_hanchan(recs_fin, trk_fin, payoff_vector("arena"))
    assert ring.size == 2
    assert list(ring.term_rel_rank4[0]) == [0, 1, 2, 3]
    assert abs(float(ring.term_ret_u[0]) - 1.0) < 1.0e-6


def test_5_safe_anchor_south4_greedy_riichi_belief_and_cli_defaults() -> None:
    """Verify L_safe_anchor, South-4 greedy gating, opp_riichi belief probs, ring, and r4 CLI."""
    cfg = V72ModelConfig(
        preset="tiny_calib_test",
        width=128,
        depth=1,
        heads=2,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_dist_q_rank4=True,
    )
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    params_base = init_model_params(cfg, seed=202)
    batch = _make_tiny_calib_batch(batch_size=4, seed=29)

    # 5a. Exact zero L_safe_anchor at params == params_base, and exact zero when has_safe_nc=False.
    loss_eq, aux_eq = calib.privq_calib_loss(
        params_base,
        cfg,
        batch,
        u4,
        params_base=params_base,
        ron_cf_weight=0.25,
        safe_anchor_weight=0.15,
        kernel_ops={},
    )
    assert math.isfinite(float(loss_eq))
    assert math.isfinite(float(aux_eq["l_safe_anchor"]))
    assert float(aux_eq["l_safe_anchor"]) < 1.0e-10
    assert abs(float(aux_eq["safe_nc_frac"]) - 1.0) < 1.0e-6

    rng = np.random.default_rng(303)
    params_pert = {k: jnp.array(v, copy=True) for k, v in params_base.items()}
    w_q = params_pert["scorer.w_q_rank4"]
    noise = jnp.asarray(rng.normal(0.0, 0.25, size=w_q.shape), dtype=w_q.dtype)
    params_pert["scorer.w_q_rank4"] = w_q + noise

    batch_no_safe = {**batch, "has_safe_nc": jnp.zeros((4,), dtype=jnp.bool_)}
    (loss_off, aux_off), grads_off = jax.value_and_grad(
        lambda p: calib.privq_calib_loss(
            p,
            cfg,
            batch_no_safe,
            u4,
            params_base=params_base,
            ron_cf_weight=0.25,
            safe_anchor_weight=1.0,
            kernel_ops={},
        ),
        has_aux=True,
    )(params_pert)
    assert math.isfinite(float(loss_off))
    assert float(aux_off["l_safe_anchor"]) == 0.0
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads_off.values())

    loss_pert, aux_pert = calib.privq_calib_loss(
        params_pert,
        cfg,
        batch,
        u4,
        params_base=params_base,
        ron_cf_weight=0.25,
        safe_anchor_weight=1.0,
        kernel_ops={},
    )
    anc_before = float(aux_pert["l_safe_anchor"])
    assert math.isfinite(float(loss_pert)) and math.isfinite(anc_before)
    assert anc_before > 1.0e-5, (
        f"Expected perturbed scorer to have positive l_safe_anchor, got {anc_before}"
    )

    # 5b. With safe_anchor_weight > 0, relative gap (q_safe - q_chosen) stays strictly tighter.
    p_unanc = {k: jnp.array(v, copy=True) for k, v in params_pert.items()}
    p_anc = {k: jnp.array(v, copy=True) for k, v in params_pert.items()}
    opt_unanc = calib.init_calib_opt_state(p_unanc)
    opt_anc = calib.init_calib_opt_state(p_anc)
    lr = jnp.float32(5.0e-3)
    for _ in range(5):
        p_unanc, opt_unanc, _ = calib.calib_train_step(
            p_unanc,
            opt_unanc,
            params_base,
            cfg,
            batch,
            u4,
            lr=lr,
            ron_cf_weight=0.25,
            safe_anchor_weight=0.0,
            l2_anchor=0.0,
            max_grad_norm=0.5,
            kernel_ops={},
        )
        p_anc, opt_anc, step_m = calib.calib_train_step(
            p_anc,
            opt_anc,
            params_base,
            cfg,
            batch,
            u4,
            lr=lr,
            ron_cf_weight=0.25,
            safe_anchor_weight=2.0,
            l2_anchor=0.0,
            max_grad_norm=0.5,
            kernel_ops={},
        )
        assert float(step_m["nonfinite"]) == 0.0
        assert math.isfinite(float(step_m["l_safe_anchor"]))

    _, aux_unanc_end = calib.privq_calib_loss(
        p_unanc,
        cfg,
        batch,
        u4,
        params_base=params_base,
        ron_cf_weight=0.25,
        safe_anchor_weight=1.0,
        kernel_ops={},
    )
    _, aux_anc_end = calib.privq_calib_loss(
        p_anc,
        cfg,
        batch,
        u4,
        params_base=params_base,
        ron_cf_weight=0.25,
        safe_anchor_weight=1.0,
        kernel_ops={},
    )
    anc_unanc = float(aux_unanc_end["l_safe_anchor"])
    anc_anchored = float(aux_anc_end["l_safe_anchor"])
    assert anc_anchored < anc_before, (
        f"Expected L_safe_anchor to pull safe gap toward base: "
        f"{anc_before:.6f} -> {anc_anchored:.6f}"
    )
    assert anc_anchored < anc_unanc, (
        f"Expected anchored safe gap ({anc_anchored:.6f}) < unanchored ({anc_unanc:.6f})"
    )

    # 5c. no_explore_south4=True forces greedy selection on South-4/Oorasu & West-cont turns.
    tok_f32 = np.zeros((8, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok_f32[0:2, calib._TOK_MATCH_ROW, calib._TOK_MATCH_COL_OORASU] = 1.0
    tok_f32[2:4, calib._TOK_MATCH_ROW, calib._TOK_MATCH_COL_WEST_CONT] = 1.0
    tok_u16 = jax.lax.bitcast_convert_type(jnp.asarray(tok_f32, dtype=jnp.bfloat16), jnp.uint16)
    s4_jax = calib.extract_is_south4_jax(tok_u16)
    s4_np = (calib.extract_slice_flags_np(np.asarray(tok_u16)) & calib.SLICE_BIT_SOUTH4) != 0
    assert np.array_equal(np.asarray(s4_jax, dtype=np.bool_), s4_np)
    assert list(s4_np) == [True, True, True, True, False, False, False, False]

    logits = jnp.zeros((8, 32), dtype=jnp.float32).at[:, 0].set(jnp.float32(1.0e-3))
    lc = jnp.full((8,), 10, dtype=jnp.int32)
    key = jax.random.PRNGKey(404)
    non_s4_explored = False
    for _ in range(16):
        ch, key = calib._select_hero_actions(
            logits,
            lc,
            key,
            temp_explore=5.0,
            temp_explore_frac=1.0,
            explore=True,
            force_greedy_mask=s4_jax,
        )
        ch_np = np.asarray(ch, dtype=np.int32)
        assert np.all(ch_np[:4] == 0), f"South-4 rows must stay strictly greedy, got {ch_np[:4]}"
        if bool(np.any(ch_np[4:] != 0)):
            non_s4_explored = True
    assert non_s4_explored, "Expected non-South-4 turns to explore when explore=True"

    s4_explored_when_unmasked = False
    for _ in range(16):
        ch, key = calib._select_hero_actions(
            logits,
            lc,
            key,
            temp_explore=5.0,
            temp_explore_frac=1.0,
            explore=True,
            force_greedy_mask=None,
        )
        if bool(np.any(np.asarray(ch, dtype=np.int32)[:4] != 0)):
            s4_explored_when_unmasked = True
            break
    assert s4_explored_when_unmasked, "Expected South-4 turns to explore when mask is disabled"

    # 5d. opp_riichi belief priority sampling, safe mask picker, ring storage, and r4 CLI defaults.
    sf = np.array(
        [calib.SLICE_BIT_OPP_RIICHI] * 6
        + [calib.SLICE_BIT_OPP_RIICHI | calib.SLICE_BIT_OPP_MELD] * 6
        + [calib.SLICE_BIT_OPP_MELD] * 20
        + [calib.SLICE_BIT_SOUTH4] * 15
        + [0] * 53,
        dtype=np.uint8,
    )
    p_bel = calib.compute_belief_sample_probs(sf, belief_mix_frac=0.35, belief_p_riichi=0.60)
    assert np.allclose(p_bel[:12], 0.60, atol=1.0e-9)
    assert np.allclose(p_bel[12:47], 0.45, atol=1.0e-9)
    assert 0.0 < float(p_bel[47]) < 0.45
    assert abs(float(np.mean(p_bel)) - 0.35) < 1.0e-9
    assert np.all(calib.compute_belief_sample_probs(sf, belief_mix_frac=0.0) == 0.0)
    assert np.all(calib.compute_belief_sample_probs(sf, belief_mix_frac=1.0) == 1.0)
    p_low = calib.compute_belief_sample_probs(sf, belief_mix_frac=0.10, belief_p_riichi=0.60)
    assert abs(float(np.mean(p_low)) - 0.10) < 1.0e-9
    assert float(p_low[0]) > float(p_low[12]) > float(p_low[47]) == 0.0

    safe_mask = np.zeros((2, 8), dtype=np.bool_)
    safe_mask[0, 2] = True
    safe_mask[0, 5] = True
    has_any, picked = calib.pick_random_safe_nonchosen_from_mask(safe_mask, rng)
    assert bool(has_any[0]) and int(picked[0]) in (2, 5)
    assert not bool(has_any[1])

    ring = calib.CalibRingBuffer(capacity=4)
    safe_d = np.full((16,), 7, dtype=np.int8)
    z_d = np.zeros((16,), dtype=np.int8)
    rec = calib._PendingTransition(
        actor_seat=0,
        ds_prefix_at_t=0.0,
        tok_pub_u16=np.zeros((SEQ_LEN, 128), dtype=np.uint16),
        priv_extra_u16=np.zeros((SEQ_LEN, 16), dtype=np.uint16),
        events_u32=np.zeros((MAX_EVENTS,), dtype=np.uint32),
        event_lens=0,
        chosen_desc_i8=z_d,
        fatal_desc_i8=z_d,
        has_fatal_ron=False,
        safe_desc_i8=safe_d,
        has_safe_nc=True,
        is_belief=False,
        u_ron_cf=0.0,
        p_base4=np.zeros((4,), dtype=np.float32),
    )
    ring.append_hanchan([rec], np.array([0, 1, 2, 3], dtype=np.int8), payoff_vector("arena"))
    sb = ring.sample_batch(rng, 2)
    assert np.all(sb["has_safe_nc"])
    assert np.array_equal(sb["safe_desc_i8"][0], safe_d)

    base_argv = ["--actor-ckpt", "a", "--privq-ckpt", "p", "--vgrp-ckpt", "v", "--out-dir", "o"]
    ap = calib.build_arg_parser()
    args_def = ap.parse_args(base_argv)
    assert args_def.no_explore_south4 is True
    assert args_def.temp_explore == 0.20
    assert args_def.temp_explore_frac == 0.10
    assert args_def.gens == 120
    assert args_def.updates_per_gen == 8
    assert args_def.lr == 1.5e-5
    assert args_def.min_lr == 2.0e-6
    assert args_def.warmup_gens == 8
    assert args_def.l2_anchor == 0.50
    assert args_def.ema_beta == 0.90
    assert args_def.belief_mix_frac == 0.35
    assert args_def.belief_p_riichi == 0.60
    assert args_def.ron_cf_weight == 0.25
    assert args_def.safe_anchor_weight == 0.15
    assert ap.parse_args([*base_argv, "--no-explore-south4"]).no_explore_south4 is True
    assert ap.parse_args([*base_argv, "--explore-south4"]).no_explore_south4 is False


def main() -> int:
    for fn in (
        test_1_exp_tilt_rank4_exactness_monotonicity_and_clamps,
        test_2_single_step_loss_ron_cf_l2_anchor_and_simbav2_proj,
        test_3_action_id_to_discard_tile_red5_and_fatal_ron_finder,
        test_4_stable_rank_and_hanchan_backfill,
        test_5_safe_anchor_south4_greedy_riichi_belief_and_cli_defaults,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
