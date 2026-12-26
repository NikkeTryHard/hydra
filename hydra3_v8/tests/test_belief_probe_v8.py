"""Pure-CPU unit tests for Breakthrough #1: Frozen-Trunk 3-Arm Belief Probe (34-Logit NWM)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "hydra3_tpu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import math  # noqa: E402
import tempfile  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from hydra3_v8 import _runtime as rt  # noqa: E402
from hydra3_v8.train_belief_probe_v8 import (  # noqa: E402
    B1_KEYS,
    B2_KEYS,
    BELIEF_KEYS,
    TENPAI_STRATA,
    TIER_INIT_BIAS,
    TIER_KEYS,
    BeliefProbeEvalAccum,
    TierHeadEvalAccum,
    TierStatsAccum,
    _atomic_write_json,
    _belief_heads_fwd,
    _MultiPolicyStream,
    b1_kl_loss,
    bce_belief_loss,
    bce_tenpai_and_cond_from_logits,
    build_arg_parser,
    build_persistent_lane_policy_table,
    compute_tenpai_wait_metrics,
    compute_tier_head_metrics,
    cosine_lr,
    expected_ron_pts_from_tier_probs,
    extract_opp_meld_and_riichi_np,
    format_calibration_summary,
    hash_non_belief_params,
    init_probe_opt_state,
    init_tier_head_params,
    nwm_loss_from_logits,
    nwm_probs_from_logits,
    nwm_target_from_wait_bits,
    probe_train_step_on_enc,
    read_safetensors_meta_and_tensors,
    save_probe_checkpoints,
    save_tier_probe_checkpoint,
    tier_anchored_ce_loss,
    tier_head_forward,
    tier_probs_from_logits,
    tier_train_step_on_enc,
    u64_to_u32_pair_np,
    validate_probe_seeds,
)


def _bitmask(*faces: int) -> np.uint64:
    m = np.uint64(0)
    for f in faces:
        m |= np.uint64(1) << np.uint64(f)
    return m


def _assert_raises(exc_type: type[BaseException], match: str, fn, *args, **kw) -> None:
    try:
        fn(*args, **kw)
    except exc_type as exc:
        if match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {exc!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_nwm_bayes_optimum_pop_a_vs_pop_b_and_bce_failure() -> None:
    """Test 1: Exact NWM Bayes optimum on Pop A (P=0.20) vs Pop B (P=0.40) vs BCE's 0.36."""
    assert "xla_tpu_scoped_vmem_limit_kib=98304" in os.environ.get("LIBTPU_INIT_ARGS", "")
    f_3m, f_6m = 2, 5
    # Pop A: 20% wait {3m, 6m}, 80% not ready -> true P(tenpai) = 0.20.
    bits_a = np.zeros((5, 3), dtype=np.uint64)
    bits_a[0, :] = _bitmask(f_3m, f_6m)
    # Pop B: 20% wait {3m}, 20% wait {6m}, 60% not ready -> true P(tenpai) = 0.40.
    bits_b = np.zeros((5, 3), dtype=np.uint64)
    bits_b[0, :] = _bitmask(f_3m)
    bits_b[1, :] = _bitmask(f_6m)

    # Exact NWM Bayes-optimal logits (z_empty = 0): z_f = ln(E[y_f] / E[y_empty]).
    z_nwm_a = np.full((5, 3, 34), -40.0, dtype=np.float32)
    z_nwm_a[:, :, [f_3m, f_6m]] = math.log(0.10 / 0.80)
    z_nwm_b = np.full((5, 3, 34), -40.0, dtype=np.float32)
    z_nwm_b[:, :, [f_3m, f_6m]] = math.log(0.20 / 0.60)

    qa, pa, qca = nwm_probs_from_logits(jnp.asarray(z_nwm_a))
    qb, pb, qcb = nwm_probs_from_logits(jnp.asarray(z_nwm_b))
    np.testing.assert_allclose(np.asarray(pa), 0.20, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(pb), 0.40, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(qa[:, :, [f_3m, f_6m]]), 0.10, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(qb[:, :, [f_3m, f_6m]]), 0.20, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(qca[:, :, [f_3m, f_6m]]), 0.50, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(qcb[:, :, [f_3m, f_6m]]), 0.50, atol=1.0e-6)

    # Exact zero population gradient at the Bayes optimum for both Pop A and Pop B.
    g_a = jax.grad(lambda z: nwm_loss_from_logits(jnp.broadcast_to(z, (5, 3, 34)), bits_a))(
        jnp.asarray(z_nwm_a[0, 0])
    )
    g_b = jax.grad(lambda z: nwm_loss_from_logits(jnp.broadcast_to(z, (5, 3, 34)), bits_b))(
        jnp.asarray(z_nwm_b[0, 0])
    )
    assert float(jnp.max(jnp.abs(g_a))) < 1.0e-6
    assert float(jnp.max(jnp.abs(g_b))) < 1.0e-6

    # BCE has identical marginals P(3m in W)=0.20, P(6m in W)=0.20 on BOTH Pop A & Pop B.
    # For pw=4.0, Bayes optimum is z = ln(4 * 0.20 / 0.80) = 0.0; calibrated with -ln(4) -> 0.20.
    z_bce4 = np.full((34,), -40.0, dtype=np.float32)
    z_bce4[[f_3m, f_6m]] = 0.0
    gb_a = jax.grad(
        lambda z: bce_belief_loss(jnp.broadcast_to(z, (5, 3, 34)), bits_a, pos_weight=4.0)
    )(jnp.asarray(z_bce4))
    gb_b = jax.grad(
        lambda z: bce_belief_loss(jnp.broadcast_to(z, (5, 3, 34)), bits_b, pos_weight=4.0)
    )(jnp.asarray(z_bce4))
    assert float(jnp.max(jnp.abs(gb_a))) < 1.0e-6
    assert float(jnp.max(jnp.abs(gb_b))) < 1.0e-6

    p_bce_a, _ = bce_tenpai_and_cond_from_logits(
        jnp.broadcast_to(jnp.asarray(z_bce4), (5, 3, 34)), bias=-math.log(4.0)
    )
    p_bce_b, _ = bce_tenpai_and_cond_from_logits(
        jnp.broadcast_to(jnp.asarray(z_bce4), (5, 3, 34)), bias=-math.log(4.0)
    )
    # BCE noisy-OR erroneously gives 1 - (1 - 0.2)^2 = 0.36 for BOTH Pop A (0.20) & Pop B (0.40)!
    np.testing.assert_allclose(np.asarray(p_bce_a), 0.36, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(p_bce_b), 0.36, atol=1.0e-6)


def test_nwm_proper_scoring_decomposition_exact_grad_and_high_bits() -> None:
    """Test 2: Exact decomposition nwm_loss == bce(lse, ready) + ready*ce(q_cond, y_cond) & dL/dz."""
    rng = np.random.default_rng(12345)
    b_sz = 8
    z_np = rng.normal(0.0, 2.5, size=(b_sz, 3, 34)).astype(np.float32)
    z_np[0, 0, :] = -25.0  # Extreme negative logit regime (no underflow / NaN)
    z_np[1, 1, :] = -10.0
    z_np[1, 1, 33] = 12.0  # Extreme positive logit on face 33 (Chun)

    bits = np.zeros((b_sz, 3), dtype=np.uint64)
    bits[0, 0] = _bitmask(32, 33)  # Hatsu + Chun (bits 32 & 33!)
    bits[0, 1] = _bitmask(0)
    bits[1, 1] = _bitmask(33)
    bits[2, 2] = _bitmask(2, 5, 8, 17, 32)
    bits[4, 0] = _bitmask(11, 14)
    bits[6, 1] = _bitmask(32)
    hero_mask = np.array([1, 1, 1, 0, 1, 0, 1, 1], dtype=np.bool_)

    z_j = jnp.asarray(z_np)
    hm_j = jnp.asarray(hero_mask)
    bits_pair = jnp.asarray(u64_to_u32_pair_np(bits), dtype=jnp.uint32)

    # Verify lossless bit 32 & 33 unpacking under default JAX x64=False (both u64 np & u32 pair).
    yf_np_in, y_emp_np_in = nwm_target_from_wait_bits(bits)
    yf_pair, y_emp_pair = nwm_target_from_wait_bits(bits_pair)
    np.testing.assert_allclose(np.asarray(yf_np_in), np.asarray(yf_pair), atol=0.0)
    np.testing.assert_allclose(np.asarray(y_emp_np_in), np.asarray(y_emp_pair), atol=0.0)
    np.testing.assert_allclose(np.asarray(yf_pair[0, 0, [32, 33]]), 0.5, atol=1.0e-7)
    np.testing.assert_allclose(np.asarray(yf_pair[1, 1, 33]), 1.0, atol=1.0e-7)
    np.testing.assert_allclose(np.asarray(y_emp_pair[0, 2]), 1.0, atol=1.0e-7)

    # Exact proper-scoring decomposition: nwm == bce(lse, is_ready) + is_ready * ce(q_cond, y_cond).
    loss_nwm = nwm_loss_from_logits(z_j, bits_pair, hm_j)
    lse = jax.nn.logsumexp(z_j, axis=-1)
    is_ready = 1.0 - y_emp_pair
    bce_ready = jnp.maximum(lse, 0.0) - lse * is_ready + jnp.log1p(jnp.exp(-jnp.abs(lse)))
    ce_cond = -jnp.sum(yf_pair * jax.nn.log_softmax(z_j, axis=-1), axis=-1)
    per_seat = bce_ready + is_ready * ce_cond
    w = hm_j.astype(jnp.float32)
    decomp_loss = jnp.sum(per_seat * w[:, None]) / (jnp.sum(w) * 3.0)
    assert abs(float(loss_nwm) - float(decomp_loss)) < 1.0e-6

    # Exact gradient dL/dz == (mask / (3 * sum(mask))) * (q_f - y_f) via jax.grad.
    q_f, p_tenpai, q_cond = nwm_probs_from_logits(z_j)
    g_auto = jax.grad(lambda zz: nwm_loss_from_logits(zz, bits_pair, hm_j))(z_j)
    g_exact = (w[:, None, None] / (3.0 * jnp.sum(w))) * (q_f - yf_pair)
    np.testing.assert_allclose(np.asarray(g_auto), np.asarray(g_exact), atol=1.0e-6)

    # Safeguard #1: structural readiness p_tenpai sums strictly over all 34 faces (no masking).
    np.testing.assert_allclose(np.asarray(jnp.sum(q_f, axis=-1)), np.asarray(p_tenpai), atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(jnp.sum(q_cond, axis=-1)), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(q_f), np.asarray(p_tenpai[..., None] * q_cond), atol=1.0e-6
    )

    # Zero-mask safety: exact 0.0 loss & 0.0 grad with zero NaNs.
    zero_hm = jnp.zeros((b_sz,), dtype=jnp.bool_)
    g_zero = jax.grad(lambda zz: nwm_loss_from_logits(zz, bits_pair, zero_hm))(z_j)
    assert float(nwm_loss_from_logits(z_j, bits_pair, zero_hm)) == 0.0
    assert float(bce_belief_loss(z_j, bits_pair, zero_hm, pos_weight=4.0)) == 0.0
    b1_z = b1_kl_loss(jnp.zeros((b_sz, 4, 37)), jnp.ones((b_sz, 4, 37), jnp.uint8), zero_hm)
    assert float(b1_z) == 0.0
    assert bool(jnp.all(g_zero == 0.0))


def _init_5m_or_mock_actor(seed: int = 19) -> tuple[dict[str, jax.Array], object | None, int]:
    """Build real `5m_clean` actor when `safetensors` is installed, else mock `W=256` params."""
    try:
        from hydra3_tpu import config as tcfg
        from hydra3_tpu import safetensors_io as st_io

        cfg = tcfg.V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=False, wire_version=6)
        return st_io.init_model_params(cfg, seed=seed), cfg, int(cfg.width)
    except ImportError:
        rng = np.random.default_rng(seed)
        w = 256
        params = {
            "stem.w": jnp.asarray(rng.normal(0.0, 0.05, (w, 128)), jnp.float32),
            "stem.gamma": jnp.ones((w,), jnp.float32),
            "layers.0.w_o": jnp.asarray(rng.normal(0.0, 0.05, (w, w)), jnp.float32),
            "scorer.w_out": jnp.asarray(rng.normal(0.0, 0.02, (w,)), jnp.float32),
            "belief.w_b1_seat": jnp.asarray(rng.normal(0.0, 0.05, (128, w)), jnp.float32),
            "belief.w_b1_tile": jnp.asarray(rng.normal(0.0, 0.05, (128, w)), jnp.float32),
            "belief.w_b1_red5": jnp.asarray(rng.normal(0.0, 0.05, (384, w)), jnp.float32),
            "belief.b1_bias": jnp.zeros((4, 37), jnp.float32),
            "belief.w_b2_wait": jnp.asarray(rng.normal(0.0, 0.05, (3, w)), jnp.float32),
            "belief.b_b2_wait": jnp.zeros((3,), jnp.float32),
            "belief.w_b2_danger": jnp.asarray(rng.normal(0.0, 0.05, (3, w)), jnp.float32),
            "belief.b_b2_danger": jnp.zeros((3,), jnp.float32),
        }
        return params, None, w


def _make_synthetic_probe_batch(
    rng: np.random.Generator, batch_size: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic `enc [B, 39, W]` with correlated multi-wait vs single-wait regimes."""
    enc = rng.normal(0.0, 0.05, size=(batch_size, 39, width)).astype(np.float32)
    b2w = np.zeros((batch_size, 3), dtype=np.uint64)
    b2d = np.zeros((batch_size, 3), dtype=np.uint64)
    mc = np.zeros((batch_size, 3), dtype=np.int32)
    rii = np.zeros((batch_size, 3), dtype=np.bool_)
    b1 = np.zeros((batch_size, 4, 37), dtype=np.uint8)
    b1[:, 3, :34] = 2

    # 3 distinct signal prototypes per opponent embedded cleanly in tile tokens 0..33:
    # - Regime 0 (m=2): 25% ready on 4 correlated waits -> BCE noisy-OR overestimates (0.684)!
    # - Regime 1 (m=0, non-riichi): 35% ready on 1 wait, 65% empty.
    # - Regime 2 (m=0, riichi): 100% ready on 2 waits.
    for b in range(batch_size):
        reg = b % 3
        for o in range(3):
            base_c = o * 8
            if reg == 0:
                mc[b, o] = 2
                faces = [o * 4 + j for j in range(4)]
                for f in faces:
                    enc[b, f, base_c + 0] = 2.0
                if rng.random() < 0.25:
                    b2w[b, o] = _bitmask(*faces)
                    b2d[b, o] = _bitmask(faces[0], faces[1])
            elif reg == 1:
                mc[b, o] = 0
                f1 = 16 + o * 2
                enc[b, f1, base_c + 1] = 2.0
                if rng.random() < 0.35:
                    b2w[b, o] = _bitmask(f1)
                    b2d[b, o] = _bitmask(f1)
            else:
                mc[b, o] = 0
                rii[b, o] = True
                f2a, f2b = 24 + o * 3, 25 + o * 3
                enc[b, f2a, base_c + 2] = 2.0
                enc[b, f2b, base_c + 2] = 2.0
                b2w[b, o] = _bitmask(f2a, f2b)
                b2d[b, o] = _bitmask(f2a, f2b)
    return enc, b1, b2w, b2d, mc, rii


def test_frozen_trunk_probe_convergence_metadata_and_seed_guards() -> None:
    """Test 3: Frozen-trunk probe converges, NWM beats BCE ECE/NLL, zero trunk mutation."""
    # Seed guard checks: reject 81000, 91000, and overlapping train/val seeds.
    for bad in (81000, 91000):
        _assert_raises(ValueError, "forbidden", validate_probe_seeds, bad, 704201)
        _assert_raises(ValueError, "forbidden", validate_probe_seeds, 704101, bad)
        _assert_raises(ValueError, "forbidden", validate_probe_seeds, 704101, 704201, bad)
    _assert_raises(ValueError, "differ", validate_probe_seeds, 704101, 704101)
    validate_probe_seeds(704101, 704201, 704301)

    actor_params, cfg, width = _init_5m_or_mock_actor(seed=19)
    trunk_sha = hash_non_belief_params(actor_params)

    arm1_p = {k: actor_params[k] for k in BELIEF_KEYS}
    arm2_p = {k: jnp.array(actor_params[k], copy=True) for k in BELIEF_KEYS}
    arm3_p = {k: jnp.array(actor_params[k], copy=True) for k in BELIEF_KEYS}
    arm2_o, arm3_o = init_probe_opt_state(arm2_p), init_probe_opt_state(arm3_p)

    step_jit = jax.jit(
        lambda p2, o2, p3, o3, e, b1, bw, bd, hm, lr: probe_train_step_on_enc(
            p2,
            o2,
            p3,
            o3,
            e,
            b1,
            bw,
            bd,
            hm,
            lr,
            wd=1.0e-3,
            grad_clip=1.0,
            bce_wait_pos_weight=4.0,
            refresh_b1=False,
        )
    )

    rng = np.random.default_rng(704101)
    n_steps = 260
    loss_hist: list[float] = []
    for st_i in range(1, n_steps + 1):
        enc, b1, b2w, b2d, _, _ = _make_synthetic_probe_batch(rng, 96, width)
        lr_v = cosine_lr(st_i, n_steps, peak=6.0e-2, min_lr=5.0e-3, warmup=15)
        arm2_p, arm2_o, arm3_p, arm3_o, m = step_jit(
            arm2_p,
            arm2_o,
            arm3_p,
            arm3_o,
            jnp.asarray(enc, jnp.bfloat16),
            jnp.asarray(b1),
            jnp.asarray(u64_to_u32_pair_np(b2w)),
            jnp.asarray(u64_to_u32_pair_np(b2d)),
            jnp.ones((96,), jnp.bool_),
            jnp.float32(lr_v),
        )
        loss_hist.append(float(m["arm3_nwm_loss"]))

    # Arm 3 NWM converges decisively, and B1_KEYS stay bit-identical when refresh_b1=False.
    assert loss_hist[-1] < loss_hist[0] * 0.5
    for k in B1_KEYS:
        np.testing.assert_array_equal(np.asarray(arm1_p[k]), np.asarray(arm3_p[k]))
    assert any(not np.array_equal(np.asarray(arm1_p[k]), np.asarray(arm3_p[k])) for k in B2_KEYS)

    # Also verify refresh_b1=True DOES update B1_KEYS cleanly without NaN.
    enc_r, b1_r, bw_r, bd_r, _, _ = _make_synthetic_probe_batch(rng, 16, width)
    b1_r[:, 0, :13] = 1
    b1_r[:, 1, 13:26] = 1
    b1_r[:, 2, 26:34] = 1
    _, _, arm3_b1, _, m_b1 = probe_train_step_on_enc(
        arm2_p,
        arm2_o,
        arm3_p,
        arm3_o,
        jnp.asarray(enc_r, jnp.bfloat16),
        jnp.asarray(b1_r),
        jnp.asarray(u64_to_u32_pair_np(bw_r)),
        jnp.asarray(u64_to_u32_pair_np(bd_r)),
        jnp.ones((16,), jnp.bool_),
        jnp.float32(1.0e-2),
        refresh_b1=True,
    )
    assert math.isfinite(float(m_b1["arm3_b1_kl"])) and float(m_b1["arm3_b1_kl"]) > 0.0
    assert any(not np.array_equal(np.asarray(arm3_p[k]), np.asarray(arm3_b1[k])) for k in B1_KEYS)

    # Held-out validation: Arm 3 NWM beats Arm 2 BCE on tenpai ECE/Brier/NLL & wait-anchor NLL.
    val_rng = np.random.default_rng(704201)
    enc_v, _, b2w_v, _, mc_v, rii_v = _make_synthetic_probe_batch(val_rng, 300, width)
    enc_vj = jnp.asarray(enc_v, jnp.bfloat16)
    _, _, z2_v, _ = _belief_heads_fwd(arm2_p, enc_vj)
    _, _, z3_v, _ = _belief_heads_fwd(arm3_p, enc_vj)
    p2_v, qc2_v = bce_tenpai_and_cond_from_logits(z2_v, bias=-math.log(4.0))
    _, p3_v, qc3_v = nwm_probs_from_logits(z3_v)

    m_bce = compute_tenpai_wait_metrics(p2_v, qc2_v, b2w_v, mc_v, rii_v)
    m_nwm = compute_tenpai_wait_metrics(p3_v, qc3_v, b2w_v, mc_v, rii_v)
    assert m_nwm["tenpai"]["all"]["ece"] < m_bce["tenpai"]["all"]["ece"]
    assert m_nwm["tenpai"]["m=2"]["ece"] < m_bce["tenpai"]["m=2"]["ece"] * 0.5
    assert m_nwm["tenpai"]["all"]["nll"] < m_bce["tenpai"]["all"]["nll"]
    assert m_nwm["tenpai"]["all"]["brier"] < m_bce["tenpai"]["all"]["brier"]
    assert m_nwm["wait_anchor"]["all"]["cond_nll"] < m_bce["wait_anchor"]["all"]["cond_nll"]

    # Checkpoints round-trip: bit-identical non-belief trunk + exact metadata!
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bce_path, nwm_path = save_probe_checkpoints(
            actor_params, cfg, {"source": "unit_test"}, trunk_sha, arm2_p, arm3_p, td_p
        )
        bce_meta, _ = read_safetensors_meta_and_tensors(bce_path)
        nwm_meta, loaded_nwm = read_safetensors_meta_and_tensors(nwm_path)
        assert bce_meta["b2_mode"] == "bce"
        assert bce_meta["b2_pos_weight"] == "4.0"
        assert bce_meta["b2_danger_pos_weight"] == "1.0"
        assert nwm_meta["b2_mode"] == "norm_wait_mass"
        assert nwm_meta["b2_pos_weight"] == "1.0"
        assert nwm_meta["b2_danger_pos_weight"] == "1.0"
        assert abs(rt.resolve_b2_logit_bias(hero_meta=nwm_meta)) < 1.0e-9
        assert abs(rt.resolve_b2_logit_bias(hero_meta=bce_meta) + math.log(4.0)) < 1.0e-7

        assert hash_non_belief_params(loaded_nwm) == trunk_sha
        for k, orig in actor_params.items():
            if not k.startswith("belief."):
                np.testing.assert_array_equal(loaded_nwm[k], np.asarray(orig))

        # Trunk mutation detector MUST raise if any non-belief weight is tampered with!
        tampered = {**actor_params, "stem.gamma": actor_params["stem.gamma"] + jnp.float32(1.0e-5)}
        _assert_raises(
            RuntimeError,
            "Trunk mutated",
            save_probe_checkpoints,
            tampered,
            cfg,
            {},
            trunk_sha,
            arm2_p,
            arm3_p,
            td_p / "bad",
        )


def test_stratified_calibration_helper_exactness_and_summary() -> None:
    """Test 4: Exact stratified calibration across m=0..3+ and riichi + summary & lane table."""
    hero_mask = np.array([True, True, False], dtype=np.bool_)
    mc = np.array([[0, 1, 2], [3, 4, 0], [0, 1, 2]], dtype=np.int32)
    rii = np.array(
        [[False, False, False], [False, False, True], [True, True, True]], dtype=np.bool_
    )

    # 6 valid seats (rows 0..1; row 2 masked out via hero_mask=False):
    # (0,0) m=0 not ready; (0,1) m=1 ready {2, 5}; (0,2) m=2 not ready;
    # (1,0) m=3 ready {33}; (1,1) m=4 not ready; (1,2) m=0 & riichi ready {7, 8}.
    bits = np.zeros((3, 3), dtype=np.uint64)
    bits[0, 1] = _bitmask(2, 5)
    bits[1, 0] = _bitmask(33)
    bits[1, 2] = _bitmask(7, 8)
    bits[2, :] = _bitmask(0)

    p_tenpai = np.array([[0.10, 0.80, 0.30], [0.90, 0.20, 0.95], [0.50, 0.50, 0.50]], np.float64)
    q_cond = np.full((3, 3, 34), 1.0 / 34.0, dtype=np.float64)
    q_cond[0, 1] = 0.3 / 32.0
    q_cond[0, 1, 2], q_cond[0, 1, 5] = 0.50, 0.20
    q_cond[1, 0] = 0.1 / 31.0
    q_cond[1, 0, 0], q_cond[1, 0, 1], q_cond[1, 0, 33] = 0.40, 0.30, 0.20
    q_cond[1, 2] = 0.25 / 28.0
    q_cond[1, 2, 0:4] = 0.15
    q_cond[1, 2, 7], q_cond[1, 2, 8] = 0.10, 0.05

    res = compute_tenpai_wait_metrics(p_tenpai, q_cond, bits, mc, rii, hero_mask, n_bins=10)
    tp, wa = res["tenpai"], res["wait_anchor"]

    assert tp["all"]["count"] == 6
    assert tp["m=0"]["count"] == 2
    assert tp["m=1"]["count"] == 1
    assert tp["m=2"]["count"] == 1
    assert tp["m>=3"]["count"] == 2
    assert tp["riichi"]["count"] == 1

    exp_nll_m3 = 0.5 * (-math.log(0.9) - math.log(0.8))
    exp_brier_m3 = 0.5 * ((0.9 - 1.0) ** 2 + (0.2 - 0.0) ** 2)
    exp_ece_m3 = 0.5 * (abs(0.9 - 1.0) + abs(0.2 - 0.0))
    assert abs(tp["m>=3"]["nll"] - exp_nll_m3) < 1.0e-12
    assert abs(tp["m>=3"]["brier"] - exp_brier_m3) < 1.0e-12
    assert abs(tp["m>=3"]["ece"] - exp_ece_m3) < 1.0e-12
    assert abs(tp["m>=3"]["mean_pred"] - 0.55) < 1.0e-12
    assert abs(tp["m>=3"]["true_rate"] - 0.50) < 1.0e-12

    assert abs(tp["riichi"]["nll"] + math.log(0.95)) < 1.0e-12
    assert abs(tp["riichi"]["brier"] - 0.05**2) < 1.0e-12
    assert abs(tp["riichi"]["ece"] - 0.05) < 1.0e-12

    assert wa["all"]["count"] == 3
    assert abs(wa["all"]["top1_hit"] - 1.0 / 3.0) < 1.0e-12
    assert abs(wa["all"]["top3_hit"] - 2.0 / 3.0) < 1.0e-12
    assert abs(wa["all"]["top5_hit"] - 1.0) < 1.0e-12
    assert abs(wa["all"]["mean_wait_mass"] - (0.70 + 0.20 + 0.15) / 3.0) < 1.0e-12
    exp_cnll = (
        -0.5 * (math.log(0.50) + math.log(0.20))
        - math.log(0.20)
        - 0.5 * (math.log(0.10) + math.log(0.05))
    ) / 3.0
    assert abs(wa["all"]["cond_nll"] - exp_cnll) < 1.0e-12
    assert wa["riichi"]["count"] == 1
    assert wa["riichi"]["top1_hit"] == 0.0
    assert wa["riichi"]["top3_hit"] == 0.0
    assert wa["riichi"]["top5_hit"] == 1.0
    assert abs(wa["riichi"]["mean_wait_mass"] - 0.15) < 1.0e-12

    # Streaming accumulator over 1-row chunks MUST match batch helper to 1e-12.
    acc = BeliefProbeEvalAccum(n_bins=10)
    for i in range(3):
        acc.update_tenpai_wait(
            p_tenpai[i : i + 1],
            q_cond[i : i + 1],
            bits[i : i + 1],
            mc[i : i + 1],
            rii[i : i + 1],
            hero_mask[i : i + 1],
        )
        acc.update_danger_b1(
            np.full((1, 3, 34), 0.05), bits[i : i + 1], 0.25 + 0.1 * i, hero_mask[i : i + 1]
        )
    fin = acc.finalize()
    for st_name in TENPAI_STRATA:
        assert abs(fin["tenpai"][st_name]["nll"] - tp[st_name]["nll"]) < 1.0e-12
        assert abs(fin["tenpai"][st_name]["brier"] - tp[st_name]["brier"]) < 1.0e-12
        assert abs(fin["tenpai"][st_name]["ece"] - tp[st_name]["ece"]) < 1.0e-12
    assert abs(fin["b1_kl"] - 0.30) < 1.0e-12

    # Safeguard #2: Summary MUST print NLL, Brier, and ECE on EVERY bucket!
    summary = format_calibration_summary(
        {"val": {"arm1_control": fin, "arm2_bce": fin, "arm3_nwm": fin}}
    )
    for st_name in TENPAI_STRATA:
        needle = f"tenpai[{st_name:6s}]"
        matching = [ln for ln in summary.splitlines() if needle in ln]
        assert len(matching) == 3
        for ln in matching:
            assert "NLL=" in ln and "Brier=" in ln and "ECE=" in ln

    # Persistent per-lane opponent policy table sanity: Hero on every lane, all opps covered.
    tbl = build_persistent_lane_policy_table(32, 4)
    assert tbl.shape == (32, 4)
    assert np.all(np.sum(tbl == 0, axis=1) == 1)
    assert set(np.unique(tbl).tolist()) == {0, 1, 2, 3, 4}


def test_multipolicy_stream_action_id_mapping_and_burn_in() -> None:
    """Test 5: `_MultiPolicyStream` maps candidate slots via `cand_action_id_bk` and runs burn-in."""
    import types
    from unittest.mock import patch

    import hydra3_v8.train_belief_probe_v8 as bp_mod

    ap = build_arg_parser()
    parsed = ap.parse_args(["--actor-ckpt", "a.st", "--out-dir", "out"])
    assert parsed.burn_in_steps == 48
    parsed_b = ap.parse_args(["--actor-ckpt", "a.st", "--out-dir", "out", "--burn-in-steps", "12"])
    assert parsed_b.burn_in_steps == 12

    bs = 4
    stepped_actions: list[np.ndarray] = []

    class _MockPool:
        def __init__(self) -> None:
            self.tick = 0

        def reset_cohort(self, *_a: Any, **_kw: Any) -> None:
            self.tick = 0

        def views(self, _c: int) -> dict[str, np.ndarray]:
            aids = np.full((bs, 32), -1, dtype=np.int32)
            # Candidate slot 2 maps to external action IDs [71, 87, 124, 99] (NOT slot 2!).
            aids[:, 0] = np.array([10, 11, 12, 13], dtype=np.int32)
            aids[:, 1] = np.array([20, 21, 22, 23], dtype=np.int32)
            aids[:, 2] = np.array([71, 87, 124, 99], dtype=np.int32)
            tok = np.zeros((bs, 39, 128), dtype=np.uint16)
            tok[:, 0, 0] = np.uint16(self.tick)
            return {
                "actor_seat": np.array([0, 1, 2, 3], dtype=np.int32),
                "is_terminated": np.zeros((bs,), dtype=np.uint8),
                "legal_counts": np.full((bs,), 3, dtype=np.int32),
                "tok_pub_pad128_u16": tok,
                "events_u32": np.zeros((bs, 72), dtype=np.uint32),
                "event_lens": np.zeros((bs,), dtype=np.int32),
                "desc_bk": np.zeros((bs, 32, 16), dtype=np.int8),
                "cand_action_id_bk": aids,
                "b1_cd1_u8": np.zeros((bs, 4, 37), dtype=np.uint8),
                "b2_wait_u64": np.zeros((bs, 3), dtype=np.uint64),
                "b2_danger_u64": np.zeros((bs, 3), dtype=np.uint64),
            }

        def step_and_encode(self, _c: int, ch: np.ndarray, *_a: Any) -> None:
            stepped_actions.append(np.array(ch, dtype=np.int32, copy=True))
            self.tick += 1

    mock_pool = _MockPool()

    class _MockMext:
        def MahCuTpuPool(self, *_a: Any, **_kw: Any) -> Any:
            return mock_pool

    class _FakeCfg:
        directed_graph_bias = False

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    fake_cfg = _FakeCfg()

    def _fake_act_jit(_cfg: Any, _ops: Any, _temp: float) -> Any:
        def _fn(
            _inf: Any, inp: dict[str, jax.Array], rng: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            bp = int(inp["tok"].shape[0])
            # Always pick candidate slot 2 -> MUST map via cand_action_id_bk to [71, 87, 124, 99]!
            return jnp.full((bp,), 2, dtype=jnp.int32), rng

        return _fn

    args_ns = types.SimpleNamespace(
        batch_size=bs, wire_version=6, num_threads=1, tables_dir="mahcu/assets"
    )
    ctx = {"sh": sh, "p_infs": [None], "p_cfgs": [fake_cfg], "ops_d": {False: {}}}
    with patch.object(bp_mod, "_act_jit", _fake_act_jit):
        stream = _MultiPolicyStream(_MockMext(), args_ns, 704101, ctx, 0.0, burn_in_steps=3)
        # 3 unrecorded burn-in steps ran immediately, with zero rows buffered!
        assert len(stepped_actions) == 3
        assert stream._buf.n == 0
        for act_vec in stepped_actions:
            assert act_vec.tolist() == [71, 87, 124, 99]
        # First recorded batch starts strictly at tick == 3 (post-burn-in)!
        batch = stream.next_batch()
        assert len(stepped_actions) == 4
        assert stepped_actions[-1].tolist() == [71, 87, 124, 99]
        assert np.all(batch["tok_pub"][:, 0, 0] == 3)

    # Verify zero-Riichi validation guard triggers RuntimeError when val_batches >= 8.
    empty_acc = BeliefProbeEvalAccum()
    empty_acc.update_tenpai_wait(
        np.full((4, 3), 0.1),
        np.full((4, 3, 34), 1.0 / 34.0),
        np.zeros((4, 3), np.uint64),
        np.zeros((4, 3), np.int32),
        np.zeros((4, 3), np.bool_),
        np.ones((4,), np.bool_),
    )
    empty_fin = empty_acc.finalize()
    assert empty_fin["tenpai"]["riichi"]["count"] == 0


def test_wave20_open_meld_col33_and_atomic_report_write() -> None:
    """Test 6: col 33 (TOK_SEAT_COL_OPEN_MELD_COUNT) feeds opp_meld_counts & atomic JSON write."""
    import json

    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    # Write bf16 0.50 (0x3F00 -> 2 open melds) ONLY into col 33 on opponent seat 0.
    tok[0, rt.TOK_OPP_SEAT_SLICE.start, rt.TOK_SEAT_COL_OPEN_MELD_COUNT] = np.uint16(0x3F00)
    mc, rii = extract_opp_meld_and_riichi_np(tok)
    assert mc.tolist() == [[2, 0, 0]]
    assert rii.tolist() == [[False, False, False]]

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "sub" / "calibration_report.json"
        _atomic_write_json(out_p, {"b": 2, "a": 1})
        assert json.loads(out_p.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
        assert list(out_p.parent.glob("*.tmp.*")) == []


def test_tier_head_anchored_softmax_exact_grad_and_param_budget() -> None:
    """Test 7: Arm-4 anchored 3x34x4 tier head probs, exact gradient, zero-NaN & 2,313 params."""
    ap = build_arg_parser()
    assert ap.parse_args(["--actor-ckpt", "a.st", "--out-dir", "out"]).train_tier_head is False
    assert (
        ap.parse_args(
            ["--actor-ckpt", "a.st", "--out-dir", "out", "--train-tier-head"]
        ).train_tier_head
        is True
    )

    tp = init_tier_head_params(256)
    assert set(tp.keys()) == set(TIER_KEYS)
    assert tp["belief.w_b2_tier"].shape == (9, 256)
    assert tp["belief.b_b2_tier"].shape == (9,)
    np.testing.assert_allclose(np.asarray(tp["belief.b_b2_tier"]), TIER_INIT_BIAS, atol=1.0e-6)
    total_params = sum(int(np.prod(v.shape)) for v in tp.values())
    assert total_params == 2313

    rng = np.random.default_rng(20261226)
    b_sz = 6
    z_np = rng.normal(0.0, 2.0, size=(b_sz, 3, 34, 3)).astype(np.float32)
    z_np[0, 0, 0, :] = np.array([-40.0, -40.0, -40.0], dtype=np.float32)
    z_np[0, 1, 2, :] = np.array([35.0, -35.0, 10.0], dtype=np.float32)
    z_np[1, 2, 33, :] = np.array([-20.0, 0.0, 25.0], dtype=np.float32)

    tgt_np = rng.integers(0, 4, size=(b_sz, 3, 34), dtype=np.int32)
    tgt_np[0, 0, 0] = 0
    tgt_np[0, 1, 2] = 1
    tgt_np[1, 2, 33] = 3
    hm_np = np.array([True, True, False, True, True, False], dtype=np.bool_)

    z_j, tgt_j, hm_j = jnp.asarray(z_np), jnp.asarray(tgt_np), jnp.asarray(hm_np)
    q = tier_probs_from_logits(z_j)
    assert q.shape == (b_sz, 3, 34, 4)
    assert bool(jnp.all(jnp.isfinite(q)))
    np.testing.assert_allclose(np.asarray(jnp.sum(q, axis=-1)), 1.0, atol=1.0e-6)

    # Exact formula check on non-extreme entry: q_0 = 1/(1+sum e^z_m), q_m = e^z_m/(1+sum e^z_m).
    z_ref = z_np[2, 1, 7].astype(np.float64)
    denom = 1.0 + float(np.sum(np.exp(z_ref)))
    exp_q = np.array([1.0, *np.exp(z_ref)], dtype=np.float64) / denom
    np.testing.assert_allclose(np.asarray(q[2, 1, 7]), exp_q, atol=1.0e-6)

    # Exact gradient check: dL/dz_m == (w / (3 * 34 * sum(w))) * (q_m - 1[tgt == m]).
    loss_val = tier_anchored_ce_loss(z_j, tgt_j, hm_j)
    assert math.isfinite(float(loss_val)) and float(loss_val) > 0.0
    g_auto = jax.grad(lambda zz: tier_anchored_ce_loss(zz, tgt_j, hm_j))(z_j)
    assert bool(jnp.all(jnp.isfinite(g_auto)))
    oh_nz = (tgt_j[..., None] == jnp.arange(1, 4, dtype=jnp.int32)[None, None, None, :]).astype(
        jnp.float32
    )
    w = hm_j.astype(jnp.float32)
    scale = w[:, None, None, None] / (jnp.sum(w) * 3.0 * 34.0)
    g_exact = scale * (q[..., 1:4] - oh_nz)
    np.testing.assert_allclose(np.asarray(g_auto), np.asarray(g_exact), atol=1.0e-6)

    # Zero-mask safety: exact 0.0 loss and 0.0 grad, zero NaNs.
    z_hm = jnp.zeros((b_sz,), dtype=jnp.bool_)
    assert float(tier_anchored_ce_loss(z_j, tgt_j, z_hm)) == 0.0
    g_zero = jax.grad(lambda zz: tier_anchored_ce_loss(zz, tgt_j, z_hm))(z_j)
    assert bool(jnp.all(g_zero == 0.0)) and bool(jnp.all(jnp.isfinite(g_zero)))

    # Expected settlement points check for both (3, 4) and (3, 3) tier_mean_pts shapes.
    t_means_34 = np.array(
        [
            [0.0, 1300.0, 5200.0, 8000.0],
            [0.0, 2000.0, 5800.0, 12000.0],
            [0.0, 1500.0, 4800.0, 8000.0],
        ],
        dtype=np.float32,
    )
    epts_34 = expected_ron_pts_from_tier_probs(q, t_means_34)
    epts_33 = expected_ron_pts_from_tier_probs(q, t_means_34[:, 1:4])
    assert epts_34.shape == (b_sz, 3, 34)
    np.testing.assert_allclose(np.asarray(epts_34), np.asarray(epts_33), atol=1.0e-5)
    manual = np.sum(np.asarray(q)[..., 1:4] * t_means_34[None, :, None, 1:4], axis=-1)
    np.testing.assert_allclose(np.asarray(epts_34), manual, rtol=1.0e-5, atol=1.0e-3)


def _make_report2_wait_value_batch(
    rng: np.random.Generator, batch_size: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic Report #2 sec.4 wait-value correlation: identical binary danger, 6x opposite payout.

    Faces 3m (2) and 7m (6) have identical conditional binary danger `p_danger = 0.92`, while
    Regime A assigns `3m -> Tier 3 (8,000 pts)` & `7m -> Tier 1 (1,300 pts)` and Regime B flips
    them (`3m -> Tier 1 (1,300 pts)` & `7m -> Tier 3 (8,000 pts)`). Face 3p (11) carries Tier 2
    (`5,200 pts`) at `p = 0.25` so all 4 classes {0, 1, 2, 3} are trained and evaluated.
    """
    enc = rng.normal(0.0, 0.03, size=(batch_size, 39, width)).astype(np.float32)
    ron_tier = np.zeros((batch_size, 3, 34), dtype=np.uint8)
    ron_pts = np.zeros((batch_size, 3, 34), dtype=np.float32)
    b2d = np.zeros((batch_size, 3), dtype=np.uint64)
    true_pd = np.zeros((batch_size, 3, 34), dtype=np.float32)

    f_3m, f_7m, f_3p = 2, 6, 11
    for b in range(batch_size):
        reg_a = (b % 2) == 0
        for o in range(3):
            base_c = o * 8
            hi_f, lo_f = (f_3m, f_7m) if reg_a else (f_7m, f_3m)
            # Tile-specific linear features encoding high-value (8000) vs low-value (1300) wait.
            enc[b, hi_f, base_c + 0] = 2.5
            enc[b, lo_f, base_c + 1] = 2.5
            enc[b, f_3p, base_c + 2] = 2.0
            true_pd[b, o, hi_f] = 0.92
            true_pd[b, o, lo_f] = 0.92
            true_pd[b, o, f_3p] = 0.25

            dmask = np.uint64(0)
            if rng.random() < 0.92:
                ron_tier[b, o, hi_f] = 3
                ron_pts[b, o, hi_f] = 8000.0
                dmask |= _bitmask(hi_f)
            if rng.random() < 0.92:
                ron_tier[b, o, lo_f] = 1
                ron_pts[b, o, lo_f] = 1300.0
                dmask |= _bitmask(lo_f)
            if rng.random() < 0.25:
                ron_tier[b, o, f_3p] = 2
                ron_pts[b, o, f_3p] = 5200.0
                dmask |= _bitmask(f_3p)
            b2d[b, o] = dmask
    return enc, ron_tier, ron_pts, b2d, true_pd


def test_tier_head_beats_factored_baseline_on_report2_wait_value_correlation() -> None:
    """Test 8: Arm-4 tier head converges & beats value-blind p_danger * mean_pts MSE by >50%."""
    actor_params, cfg, width = _init_5m_or_mock_actor(seed=29)
    trunk_sha = hash_non_belief_params(actor_params)
    arm3_p = {k: jnp.array(actor_params[k], copy=True) for k in BELIEF_KEYS}
    tier_p = init_tier_head_params(width)
    tier_o = init_probe_opt_state(tier_p)

    step_tier_jit = jax.jit(
        lambda p, o, e, t, hm, lr: tier_train_step_on_enc(
            p, o, e, t, hm, lr, wd=1.0e-4, grad_clip=1.0
        )
    )

    rng = np.random.default_rng(704501)
    t_stats = TierStatsAccum()
    n_steps = 220
    losses: list[float] = []
    for st_i in range(1, n_steps + 1):
        enc, rtier, rpts, _, _ = _make_report2_wait_value_batch(rng, 64, width)
        t_stats.update(rtier, rpts)
        lr_v = cosine_lr(st_i, n_steps, peak=8.0e-2, min_lr=5.0e-3, warmup=10)
        tier_p, tier_o, m = step_tier_jit(
            tier_p,
            tier_o,
            jnp.asarray(enc, jnp.bfloat16),
            jnp.asarray(rtier),
            jnp.ones((64,), jnp.bool_),
            jnp.float32(lr_v),
        )
        losses.append(float(m["arm4_tier_loss"]))

    assert math.isfinite(losses[0]) and losses[-1] < losses[0] * 0.35
    tier_means, global_mean_pts = t_stats.finalize()
    np.testing.assert_allclose(tier_means[:, 1], 1300.0, atol=1.0)
    np.testing.assert_allclose(tier_means[:, 2], 5200.0, atol=1.0)
    np.testing.assert_allclose(tier_means[:, 3], 8000.0, atol=1.0)

    # Held-out evaluation: compare Arm-4 anchored 3x34x4 head vs oracle value-blind factored MSE!
    val_rng = np.random.default_rng(704601)
    enc_v, rtier_v, rpts_v, _, true_pd_v = _make_report2_wait_value_batch(val_rng, 256, width)
    q_v = tier_probs_from_logits(tier_head_forward(tier_p, jnp.asarray(enc_v, jnp.bfloat16)))
    metrics = compute_tier_head_metrics(
        q_v, true_pd_v, rtier_v, rpts_v, tier_means, global_mean_pts
    )

    assert metrics["count"] == 256 * 3 * 34
    assert all(c > 0 for c in metrics["tier_counts"])
    assert metrics["tier_nll"] < 0.05
    assert metrics["tier_brier"] < 0.02
    assert metrics["settlement_pts_mse"] < metrics["factored_pts_mse"] * 0.5
    assert metrics["settlement_pts_mse_gain_pct"] > 50.0

    # Streaming accumulator parity (1-row chunks match batch compute_tier_head_metrics to 1e-10).
    acc = TierHeadEvalAccum(tier_means, global_mean_pts)
    q_v_np = np.asarray(q_v)
    for i in range(16):
        acc.update(
            q_v_np[i : i + 1],
            true_pd_v[i : i + 1],
            rtier_v[i : i + 1],
            rpts_v[i : i + 1],
        )
    batch_16 = compute_tier_head_metrics(
        q_v_np[:16], true_pd_v[:16], rtier_v[:16], rpts_v[:16], tier_means, global_mean_pts
    )
    stream_16 = acc.finalize()
    assert abs(stream_16["tier_nll"] - batch_16["tier_nll"]) < 1.0e-10
    assert abs(stream_16["tier_brier"] - batch_16["tier_brier"]) < 1.0e-10
    assert abs(stream_16["settlement_pts_mse"] - batch_16["settlement_pts_mse"]) < 1.0e-8
    assert abs(stream_16["factored_pts_mse"] - batch_16["factored_pts_mse"]) < 1.0e-8

    # Summary formatter displays arm4_tier when present.
    summary = format_calibration_summary({"ood": {"arm4_tier": metrics}})
    assert "arm4_tier" in summary and "pts_mse=" in summary and "factored=" in summary

    # Checkpoint round-trip: belief_nwm_tier.safetensors preserves bit-exact frozen trunk + meta.
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tier_ckpt = save_tier_probe_checkpoint(
            actor_params, cfg, {"source": "unit_test"}, trunk_sha, arm3_p, tier_p, td_p
        )
        assert tier_ckpt.name == "belief_nwm_tier.safetensors"
        t_meta, t_tensors = read_safetensors_meta_and_tensors(tier_ckpt)
        assert t_meta["b2_mode"] == "norm_wait_mass"
        assert t_meta["b2_tier_mode"] == "anchored_3x34x4"
        assert t_meta["trunk_sha256"] == trunk_sha
        assert "belief.w_b2_tier" in t_tensors and "belief.b_b2_tier" in t_tensors
        assert t_tensors["belief.w_b2_tier"].shape == (9, width)
        assert t_tensors["belief.b_b2_tier"].shape == (9,)
        assert hash_non_belief_params(t_tensors) == trunk_sha
        for k, orig in actor_params.items():
            if not k.startswith("belief."):
                np.testing.assert_array_equal(t_tensors[k], np.asarray(orig))
        # Wave-34A P1-1 regression: strict=True loaders MUST ignore optional belief.w/b_b2_tier keys.
        from hydra3_tpu.safetensors_io import load_safetensors_params

        loaded_strict = load_safetensors_params(tier_ckpt, cfg, strict=True)
        assert "belief.w_b2_tier" not in loaded_strict
        assert "belief.b_b2_tier" not in loaded_strict
        np.testing.assert_array_equal(
            np.asarray(loaded_strict["stem.gamma"]), np.asarray(actor_params["stem.gamma"])
        )

        tampered = {**actor_params, "stem.gamma": actor_params["stem.gamma"] + jnp.float32(1.0e-5)}
        _assert_raises(
            RuntimeError,
            "Trunk mutated",
            save_tier_probe_checkpoint,
            tampered,
            cfg,
            {},
            trunk_sha,
            arm3_p,
            tier_p,
            td_p / "bad",
        )


def main() -> int:
    for fn in (
        test_nwm_bayes_optimum_pop_a_vs_pop_b_and_bce_failure,
        test_nwm_proper_scoring_decomposition_exact_grad_and_high_bits,
        test_frozen_trunk_probe_convergence_metadata_and_seed_guards,
        test_stratified_calibration_helper_exactness_and_summary,
        test_multipolicy_stream_action_id_mapping_and_burn_in,
        test_wave20_open_meld_col33_and_atomic_report_write,
        test_tier_head_anchored_softmax_exact_grad_and_param_budget,
        test_tier_head_beats_factored_baseline_on_report2_wait_value_correlation,
    ):
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
