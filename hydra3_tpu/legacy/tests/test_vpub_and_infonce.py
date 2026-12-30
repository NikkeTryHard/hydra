"""Fast pure-CPU unit tests for Path C4 `V_pub` trainer & Path C1 InfoNCE rescorer.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    python3 scripts/_mem_guard.py -- pytest -q hydra3_tpu/legacy/tests/test_vpub_and_infonce.py
"""

from __future__ import annotations

# ruff: noqa: E402
import importlib
import json
import math
import os
import signal
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "scripts"
_TPU_LEGACY_SCRIPTS_DIR = _TPU_PKG_ROOT / "legacy" / "scripts"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR), str(_TPU_LEGACY_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
for _ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
    if _ext_dir.is_dir() and str(_ext_dir) not in sys.path:
        sys.path.append(str(_ext_dir))

import eval_search_tpu  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
import train_infonce_rescorer_tpu as infonce_cli  # type: ignore[import-not-found]
import train_vpub_tpu as vpub_cli  # type: ignore[import-not-found]
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    payoff_vector,
)
from hydra3_tpu.infonce_rescorer import (
    RESCORER_VERSION,
    WORLD_FEAT_DIM,
    InfoNCERescorerConfig,
    _build_world_seat_features,
    _sdpa_bf16,
    _unpack_world_physics_u32,
    detect_duplicate_negatives,
    expected_infonce_rescorer_specs,
    infonce_loss_and_metrics,
    infonce_train_step,
    init_infonce_opt_state,
    init_infonce_rescorer_params,
    load_infonce_rescorer,
    save_infonce_rescorer,
    score_worlds,
)
from hydra3_tpu.model import forward_model
from hydra3_tpu.safetensors_io import (
    V73_WIRE_KEYS,
    count_params,
    expected_param_specs,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
    save_safetensors_params,
)
from safetensors import safe_open as st_safe_open


def _assert_raises(exc_type: type[BaseException], match: str, fn: Callable[[], object]) -> None:
    try:
        fn()
    except exc_type as exc:
        if match not in str(exc):
            raise AssertionError(
                f"Expected {exc_type.__name__} matching {match!r}, got {str(exc)!r}"
            ) from exc
        return
    raise AssertionError(
        f"Expected {exc_type.__name__} matching {match!r}, but no exception raised"
    )


def test_infonce_param_count_shape_determinism_dropout_and_grads() -> None:
    """Verify ~3.1M param count, `[G, K]` shape, determinism, dropout=0.2 finite grads & SDPA VJP."""
    cfg_21m = InfoNCERescorerConfig()
    specs_21m = expected_infonce_rescorer_specs(cfg_21m)
    n_params_21m = sum(int(np.prod(s)) for s in specs_21m.values())
    assert 2_500_000 <= n_params_21m <= 3_500_000, f"Unexpected 21m param count: {n_params_21m:,}"

    cfg_14m = InfoNCERescorerConfig(actor_width=384)
    n_params_14m = sum(int(np.prod(s)) for s in expected_infonce_rescorer_specs(cfg_14m).values())
    assert 2_500_000 <= n_params_14m <= 3_500_000, f"Unexpected 14m param count: {n_params_14m:,}"

    key = jax.random.PRNGKey(42)
    params = init_infonce_rescorer_params(cfg_21m, key)
    assert count_params(params) == n_params_21m

    rng = np.random.default_rng(7)
    G, K = 2, 6
    enc = jnp.asarray(rng.normal(0.0, 0.3, (G, SEQ_LEN, cfg_21m.actor_width)), dtype=jnp.bfloat16)
    worlds = jnp.asarray(rng.integers(0, 3, size=(G, K, 4, 37)), dtype=jnp.uint8)

    score_jit = jax.jit(lambda p, e, w: score_worlds(p, cfg_21m, e, w, dropout_rate=0.0, rng=None))
    sc0 = score_jit(params, enc, worlds)
    sc1 = score_jit(params, enc, worlds)
    assert sc0.shape == (G, K)
    assert sc0.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(sc0)))
    assert np.array_equal(np.asarray(sc0), np.asarray(sc1)), "dropout_rate=0.0 must be bit-exact"

    _assert_raises(
        ValueError,
        "rng must be provided",
        lambda: score_worlds(params, cfg_21m, enc, worlds, dropout_rate=0.2, rng=None),
    )

    sc_d0 = score_worlds(params, cfg_21m, enc, worlds, dropout_rate=0.2, rng=jax.random.PRNGKey(1))
    sc_d1 = score_worlds(params, cfg_21m, enc, worlds, dropout_rate=0.2, rng=jax.random.PRNGKey(2))
    assert bool(jnp.all(jnp.isfinite(sc_d0))) and bool(jnp.all(jnp.isfinite(sc_d1)))
    assert not np.allclose(np.asarray(sc_d0), np.asarray(sc_d1)), (
        "dropout_rate=0.2 with distinct RNG keys should differ"
    )

    # Verify finite non-zero gradients under dropout_rate=0.2 on a lean config for fast CPU run.
    cfg_small = InfoNCERescorerConfig(
        actor_width=64, width=64, depth=2, heads=2, ff_dim=128, dropout=0.2
    )
    p_sm = init_infonce_rescorer_params(cfg_small, jax.random.PRNGKey(9))
    enc_sm = jnp.asarray(rng.normal(0.0, 0.3, (2, SEQ_LEN, 64)), dtype=jnp.bfloat16)
    w_sm = jnp.asarray(rng.integers(0, 3, size=(2, 5, 4, 37)), dtype=jnp.uint8)

    def _loss_fn(p: dict[str, jax.Array]) -> jax.Array:
        s = score_worlds(p, cfg_small, enc_sm, w_sm, dropout_rate=0.2, rng=jax.random.PRNGKey(11))
        loss, _ = infonce_loss_and_metrics(s, label_smoothing=0.02)
        return loss

    loss_val, grads = jax.value_and_grad(_loss_fn)(p_sm)
    assert math.isfinite(float(loss_val))
    nonzero_grad_keys = 0
    for k, g in grads.items():
        assert bool(jnp.all(jnp.isfinite(g))), f"Non-finite gradient in {k!r}"
        if float(jnp.max(jnp.abs(g))) > 0.0:
            nonzero_grad_keys += 1
    assert nonzero_grad_keys >= len(grads) - 1, (
        f"Expected gradients through all layers, got {nonzero_grad_keys}/{len(grads)}"
    )

    # Verify custom BF16 SDPA VJP matches standard FP32 autograd reference within BF16 tolerance.
    q = jnp.asarray(rng.normal(0.0, 0.5, (2, 6, 2, 16)), dtype=jnp.float32)
    k_t = jnp.asarray(rng.normal(0.0, 0.5, (2, 5, 2, 16)), dtype=jnp.float32)
    v_t = jnp.asarray(rng.normal(0.0, 0.5, (2, 5, 2, 16)), dtype=jnp.float32)
    scale = 1.0 / math.sqrt(16.0)

    def _ref_sdpa(qq: jax.Array, kk: jax.Array, vv: jax.Array) -> jax.Array:
        sc = scale * jnp.einsum("bqhd,bshd->bhqs", qq, kk)
        pr = jax.nn.softmax(sc, axis=-1)
        return jnp.sum(jnp.einsum("bhqs,bshd->bqhd", pr, vv) ** 2)

    g_ref = jax.grad(_ref_sdpa, argnums=(0, 1, 2))(q, k_t, v_t)
    g_bf16 = jax.grad(
        lambda qq, kk, vv: jnp.sum(_sdpa_bf16(qq, kk, vv, scale).astype(jnp.float32) ** 2),
        argnums=(0, 1, 2),
    )(q, k_t, v_t)
    for idx, (gr, gb) in enumerate(zip(g_ref, g_bf16)):
        rel = float(jnp.linalg.norm(gr - gb) / jnp.maximum(jnp.linalg.norm(gr), 1.0e-6))
        assert rel < 0.05, f"SDPA custom_vjp arg {idx} relative error too large: {rel:.4f}"


def test_infonce_save_load_roundtrip_bit_exact(tmp_path: Path | None = None) -> None:
    """Verify `save_infonce_rescorer` / `load_infonce_rescorer` round-trip bit-exactness."""
    cfg = InfoNCERescorerConfig(actor_width=64, width=64, depth=2, heads=2, ff_dim=128, dropout=0.2)
    params = init_infonce_rescorer_params(cfg, jax.random.PRNGKey(123))

    def _run(root: Path) -> None:
        ckpt_path = root / "infonce_test.safetensors"
        save_infonce_rescorer(ckpt_path, params, cfg, meta={"test_tag": "roundtrip_c1"})

        loaded_params, loaded_cfg, meta = load_infonce_rescorer(ckpt_path)
        assert loaded_cfg == cfg
        assert meta["test_tag"] == "roundtrip_c1"
        assert set(loaded_params) == set(params)
        for k in params:
            assert np.array_equal(np.asarray(params[k]), np.asarray(loaded_params[k])), (
                f"Bit mismatch after save/load on {k!r}"
            )

        rng = np.random.default_rng(55)
        enc = jnp.asarray(rng.normal(0.0, 0.25, (2, SEQ_LEN, 64)), dtype=jnp.bfloat16)
        worlds = jnp.asarray(rng.integers(0, 3, size=(2, 4, 4, 37)), dtype=jnp.uint8)
        sc_before = score_worlds(params, cfg, enc, worlds, dropout_rate=0.0)
        sc_after = score_worlds(loaded_params, loaded_cfg, enc, worlds, dropout_rate=0.0)
        assert np.array_equal(np.asarray(sc_before), np.asarray(sc_after))

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))


def test_infonce_loss_drops_and_masks_duplicate_negatives() -> None:
    """Verify duplicate multiplicity preservation (default), explicit exclusion, & 10-step drop."""
    # 1. Duplicate-negative handling: default preserves multiplicity (Lean Theorem #109);
    #    explicit `exclude_dup_neg=True` masks the duplicate out of loss and rank.
    rng = np.random.default_rng(99)
    G, K_neg = 4, 7
    w_true = rng.integers(0, 3, size=(G, 1, 4, 37), dtype=np.uint8)
    w_neg = rng.integers(0, 3, size=(G, K_neg, 4, 37), dtype=np.uint8)
    # Guarantee no accidental duplicates, then inject one exact duplicate at (row=0, neg=0).
    w_neg[:, :, 0, 0] = (w_true[:, 0:1, 0, 0] + np.uint8(1)) % np.uint8(4)
    w_neg[0, 0] = w_true[0, 0]
    worlds_all = jnp.asarray(np.concatenate([w_true, w_neg], axis=1), dtype=jnp.uint8)

    dup_mask = detect_duplicate_negatives(worlds_all)
    assert bool(dup_mask[0, 0]) is True
    assert int(jnp.sum(dup_mask)) == 1

    sc_a = jnp.asarray(rng.normal(0.0, 1.0, (G, 1 + K_neg)), dtype=jnp.float32)
    sc_b = sc_a.at[0, 1].set(jnp.float32(1.0e4))  # huge score on duplicate negative at (0, 0)
    loss_a_ex, m_a_ex = infonce_loss_and_metrics(
        sc_a, dup_neg_mask=dup_mask, label_smoothing=0.02, exclude_dup_neg=True
    )
    loss_b_ex, m_b_ex = infonce_loss_and_metrics(
        sc_b, dup_neg_mask=dup_mask, label_smoothing=0.02, exclude_dup_neg=True
    )
    assert abs(float(loss_a_ex) - float(loss_b_ex)) < 1.0e-6, (
        f"Masked duplicate negative leaked into loss under exclude_dup_neg=True: "
        f"{float(loss_a_ex)} vs {float(loss_b_ex)}"
    )
    assert float(m_a_ex["mean_true_rank"]) == float(m_b_ex["mean_true_rank"])

    # Default `exclude_dup_neg=False` keeps all valid negatives in the denominator while
    # preserving `dup_neg_frac` telemetry.
    loss_a_def, m_a_def = infonce_loss_and_metrics(
        sc_a, dup_neg_mask=dup_mask, label_smoothing=0.02
    )
    loss_b_def, m_b_def = infonce_loss_and_metrics(
        sc_b, dup_neg_mask=dup_mask, label_smoothing=0.02
    )
    assert float(loss_b_def) > float(loss_a_def) + 100.0, (
        "Default exclude_dup_neg=False must keep duplicate negatives in the InfoNCE denominator"
    )
    exp_dup_frac = 1.0 / float(G * K_neg)
    assert abs(float(m_a_def["dup_neg_frac"]) - exp_dup_frac) < 1.0e-6
    assert abs(float(m_b_def["dup_neg_frac"]) - exp_dup_frac) < 1.0e-6

    # 2. 10-step synthetic InfoNCE optimization must drop loss cleanly.
    cfg = InfoNCERescorerConfig(actor_width=64, width=64, depth=2, heads=2, ff_dim=128, dropout=0.2)
    key = jax.random.PRNGKey(2026)
    key, init_k = jax.random.split(key)
    params = init_infonce_rescorer_params(cfg, init_k)
    opt_state = init_infonce_opt_state(params)

    # Synthesize a cleanly separable batch: true worlds concentrate opp tiles in suit 0..8,
    # whereas negatives concentrate in suit 18..26 (and inject 1 duplicate negative on row 0).
    enc = jnp.asarray(rng.normal(0.0, 0.3, (G, SEQ_LEN, 64)), dtype=jnp.bfloat16)
    wt = np.zeros((G, 1, 4, 37), dtype=np.uint8)
    wt[:, 0, :3, 0:9] = 2
    wt[:, 0, 3, 9:27] = 1
    wn = np.zeros((G, K_neg, 4, 37), dtype=np.uint8)
    wn[:, :, :3, 18:27] = 2
    wn[:, :, 3, 0:18] = 1
    wn[0, 0] = wt[0, 0]  # exact duplicate negative
    w_syn = jnp.asarray(np.concatenate([wt, wn], axis=1), dtype=jnp.uint8)

    sc0 = score_worlds(params, cfg, enc, w_syn, dropout_rate=0.0)
    loss_init, _ = infonce_loss_and_metrics(
        sc0, dup_neg_mask=detect_duplicate_negatives(w_syn), label_smoothing=0.02
    )

    step_jit = jax.jit(
        lambda p, o, r: infonce_train_step(
            p,
            o,
            cfg,
            enc,
            w_syn,
            lr=jnp.float32(3.0e-3),
            rng=r,
            dropout_rate=0.2,
            label_smoothing=0.02,
            wd=0.01,
        )
    )
    for _ in range(10):
        key, sk = jax.random.split(key)
        params, opt_state, step_m = step_jit(params, opt_state, sk)
        assert float(step_m["nonfinite"]) == 0.0

    sc10 = score_worlds(params, cfg, enc, w_syn, dropout_rate=0.0)
    loss_after, m_after = infonce_loss_and_metrics(
        sc10, dup_neg_mask=detect_duplicate_negatives(w_syn), label_smoothing=0.02
    )
    assert float(loss_after) < float(loss_init) * 0.5, (
        f"Expected InfoNCE loss to drop >50% over 10 steps: {float(loss_init):.4f} -> {float(loss_after):.4f}"
    )
    assert float(m_after["top1"]) >= 0.75, (
        f"Expected high synthetic top1, got {float(m_after['top1']):.3f}"
    )

    # 3. Helper checks: b2_logit_bias & tactical oversampling weights.
    assert abs(infonce_cli.resolve_b2_logit_bias(4.0) - (-math.log(4.0))) < 1.0e-12
    assert infonce_cli.resolve_b2_logit_bias(1.0) == 0.0
    tok = np.zeros((4, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok[:, 38, 15] = 40.0 / 70.0  # mid-kyoku live_wall = 40
    tok[0, 38, 102] = 1.0  # opp Riichi
    tok[1, 38, 100] = 0.25  # 1+ opp meld
    tok[2, 0, 16] = 1.0  # Hero tenpai
    elig, flags, probs = infonce_cli.extract_tactical_flags_and_weights(tok)
    assert bool(np.all(elig))
    assert (flags[0] & infonce_cli.TACT_BIT_OPP_RIICHI) != 0
    assert (flags[1] & infonce_cli.TACT_BIT_OPP_MELD) != 0
    assert (flags[2] & infonce_cli.TACT_BIT_HERO_TENPAI_1SH) != 0
    assert probs[0] > probs[1] > probs[2] > probs[3] > 0.0


def test_vpub_frozen_backbone_policy_bit_identical_and_simbav2_norms() -> None:
    """Verify `vpub_train_step` leaves all non-critic policy params bit-exact & keeps SimBaV2 L2=1."""
    # Check exact 21m critic.* parameter inventory (11 tensors, 1,594,407 params).
    specs_21m = expected_param_specs(V72ModelConfig.from_preset("21m", is_priv_qcritic=False))
    critic_21m_params = sum(int(np.prod(specs_21m[k])) for k in vpub_cli.VPUB_CRITIC_KEYS)
    assert len(vpub_cli.VPUB_CRITIC_KEYS) == 11
    assert critic_21m_params == 1_594_407, (
        f"Expected 1,594,407 21m critic params, got {critic_21m_params:,}"
    )

    cfg = V72ModelConfig(
        preset="tiny_vpub_test",
        width=128,
        depth=1,
        heads=2,
        ff_dim=128,
        is_priv_qcritic=False,
    )
    base_params = init_model_params(cfg, seed=77)
    cur_params = {k: jnp.array(v, copy=True) for k, v in base_params.items()}
    opt_state = vpub_cli.init_vpub_opt_state(cur_params)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    rng = np.random.default_rng(19)
    B = 8
    tok_f = rng.normal(0.0, 0.3, (B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_u16 = jax.lax.bitcast_convert_type(jnp.asarray(tok_f, dtype=jnp.bfloat16), jnp.uint16)
    ev = np.zeros((B, MAX_EVENTS), dtype=np.uint32)
    ev[:, 0] = np.uint32((0 & 3) | (1 << 2) | (4 << 6) | (1 << 13))
    el = np.ones((B,), dtype=np.int32)
    rel_ranks = np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1))
    rel_scores = np.tile(np.array([8500.0, 2000.0, -3500.0, -7000.0], dtype=np.float32), (B, 1))
    batch = {
        "tok_pub_u16": tok_u16,
        "events_u32": jnp.asarray(ev),
        "event_lens": jnp.asarray(el),
        "rel_ranks": jnp.asarray(rel_ranks),
        "rel_scores": jnp.asarray(rel_scores),
    }

    enc0, orig_b = vpub_cli.vpub_encode_frozen(
        cur_params,
        cfg,
        batch["tok_pub_u16"],
        batch["events_u32"],
        batch["event_lens"],
        kernel_ops={},
    )
    loss_before, _ = vpub_cli.vpub_loss_from_encoded(
        vpub_cli.extract_critic_params(cur_params),
        cfg,
        enc0,
        orig_b,
        batch["rel_ranks"],
        batch["rel_scores"],
        u4,
    )

    step_jit = jax.jit(
        lambda p, o: vpub_cli.vpub_train_step(
            p,
            o,
            cfg,
            batch,
            u4,
            lr=jnp.float32(3.0e-3),
            wd=0.01,
            hlgauss_weight=0.25,
            kernel_ops={},
        )
    )
    for _ in range(5):
        cur_params, opt_state, aux = step_jit(cur_params, opt_state)
        assert float(aux["nonfinite"]) == 0.0
        assert math.isfinite(float(aux["loss_total"]))

    loss_after, _ = vpub_cli.vpub_loss_from_encoded(
        vpub_cli.extract_critic_params(cur_params),
        cfg,
        enc0,
        orig_b,
        batch["rel_ranks"],
        batch["rel_scores"],
        u4,
    )
    assert float(loss_after) < float(loss_before), (
        f"Expected V_pub loss to decrease: {float(loss_before):.4f} -> {float(loss_after):.4f}"
    )

    # 1. ALL non-critic.* policy/backbone/belief params must remain 100% bit-identical.
    critic_set = set(vpub_cli.VPUB_CRITIC_KEYS)
    for k in base_params:
        b_arr = np.asarray(base_params[k])
        c_arr = np.asarray(cur_params[k])
        if k not in critic_set:
            assert np.array_equal(b_arr, c_arr), f"Non-critic param {k!r} was modified!"
    assert vpub_cli.verify_policy_bit_identical(base_params, cur_params, cfg) == 0.0

    # 2. Active critic.* tensors must actually update.
    for ck in ("critic.w_in", "critic.w_sb1", "critic.w_sb2", "critic.w_rank4", "critic.w_hlgauss"):
        diff = float(np.max(np.abs(np.asarray(base_params[ck]) - np.asarray(cur_params[ck]))))
        assert diff > 1.0e-5, f"Expected critic tensor {ck!r} to update, got max_diff={diff:.3e}"

    # 3. SimBaV2 w_sb1/w_sb2 row L2 norms must remain on the exact unit sphere.
    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        row_norms = np.linalg.norm(np.asarray(cur_params[sb_key], dtype=np.float64), axis=-1)
        assert np.allclose(row_norms, 1.0, atol=1.0e-5), (
            f"{sb_key} row norms deviated from unit sphere: "
            f"min={row_norms.min():.6f} max={row_norms.max():.6f}"
        )


def test_forbidden_eval_seeds_rejected(tmp_path: Path | None = None) -> None:
    """Ensure neither trainer ever allows reserved eval seeds 81000 / 91000."""

    def _run(root: Path) -> None:
        vpub_args = vpub_cli.build_arg_parser().parse_args(
            [
                "--actor-ckpt",
                str(root / "dummy.safetensors"),
                "--out-ckpt",
                str(root / "out.safetensors"),
                "--seed",
                "81000",
            ]
        )
        _assert_raises(ValueError, "81000/91000", lambda: vpub_cli.run_vpub_training(vpub_args))

        infonce_args = infonce_cli.build_arg_parser().parse_args(
            [
                "--actor-ckpt",
                str(root / "dummy.safetensors"),
                "--out-ckpt",
                str(root / "out.safetensors"),
                "--val-seed",
                "91000",
            ]
        )
        _assert_raises(
            ValueError, "81000/91000", lambda: infonce_cli.run_infonce_training(infonce_args)
        )

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))


def _import_mahcu_tpu_ext() -> Any:
    for ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
        if ext_dir.is_dir() and str(ext_dir) not in sys.path:
            sys.path.append(str(ext_dir))
    return importlib.import_module("_mahcu_tpu_ext")


def _f32_to_bf16_u16_jax(arr: np.ndarray) -> jax.Array:
    return jax.lax.bitcast_convert_type(jnp.asarray(arr, dtype=jnp.bfloat16), jnp.uint16)


def _init_v73_actor_with_nonzero_wire_keys(
    cfg: V72ModelConfig,
    *,
    seed: int,
    wire_seed: int,
    scale: float = 0.25,
) -> dict[str, jax.Array]:
    params = init_model_params(cfg, seed=seed, zero_init_v73=True)
    rng = np.random.default_rng(wire_seed)
    for k in V73_WIRE_KEYS:
        assert k in params, f"Expected v7.3 wire key {k!r} in params"
        shape = tuple(int(d) for d in params[k].shape)
        arr = rng.normal(0.0, float(scale), size=shape).astype(np.float32)
        params[k] = jnp.asarray(arr, dtype=jnp.float32)
        assert float(np.max(np.abs(arr))) > 0.0
    return params


@contextmanager
def _patch_tiny_preset_for_cli() -> Iterator[None]:
    """Enable a fast CPU-sized `tiny` preset inside CLI trainers without touching source files."""
    orig_from_preset = V72ModelConfig.from_preset
    orig_vpub_resolve = vpub_cli.resolve_arch_from_ckpt
    orig_infonce_resolve = infonce_cli.resolve_arch_from_ckpt
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    def _from_preset_with_tiny(
        cls: type[V72ModelConfig],
        name: str,
        *,
        is_priv_qcritic: bool = False,
        enable_qboost_4seat: bool = False,
        enable_graph_bias: bool = True,
        wire_version: int | None = WIRE_VERSION_V72,
        **kwargs: Any,
    ) -> V72ModelConfig:
        if name == "tiny":
            extra = {k: v for k, v in kwargs.items() if v is not None}
            return cls(
                preset="tiny",
                width=64,
                depth=1,
                heads=1,
                ff_dim=128,
                is_priv_qcritic=is_priv_qcritic,
                enable_qboost_4seat=enable_qboost_4seat,
                enable_graph_bias=enable_graph_bias,
                wire_version=WIRE_VERSION_V72 if wire_version is None else int(wire_version),
                **extra,
            )
        return orig_from_preset(
            name,
            is_priv_qcritic=is_priv_qcritic,
            enable_qboost_4seat=enable_qboost_4seat,
            enable_graph_bias=enable_graph_bias,
            wire_version=wire_version,
            **kwargs,
        )

    def _wrap_resolve(
        orig_fn: Callable[[str | Path, str], str],
    ) -> Callable[[str | Path, str], str]:
        def _resolve(ckpt_path: str | Path, requested: str = "auto") -> str:
            with st_safe_open(str(ckpt_path), framework="numpy") as f:
                width = int(f.get_slice("stem.w").get_shape()[0])
            req = str(requested).strip().lower()
            if width == 64 and req in ("auto", "tiny"):
                return "tiny"
            return orig_fn(ckpt_path, requested)

        return _resolve

    try:
        with (
            mock.patch.object(
                V72ModelConfig, "from_preset", new=classmethod(_from_preset_with_tiny)
            ),
            mock.patch.object(vpub_cli, "resolve_arch_from_ckpt", _wrap_resolve(orig_vpub_resolve)),
            mock.patch.object(
                infonce_cli, "resolve_arch_from_ckpt", _wrap_resolve(orig_infonce_resolve)
            ),
        ):
            yield
    finally:
        signal.signal(signal.SIGINT, orig_sigint)
        signal.signal(signal.SIGTERM, orig_sigterm)


def test_vpub_v73_e2e_selfplay_mixed_opp_and_tok_ext_sensitivity(
    tmp_path: Path | None = None,
) -> None:
    """Verify Hydra 7.3 (`wire_version=7`) V_pub ring, `tok_ext` sensitivity, & mixed v7+v6 E2E."""

    def _run(root: Path) -> None:
        with _patch_tiny_preset_for_cli():
            cfg_v7 = V72ModelConfig.from_preset(
                "tiny", is_priv_qcritic=False, wire_version=WIRE_VERSION_V73
            )
            cfg_v6 = V72ModelConfig.from_preset(
                "tiny", is_priv_qcritic=False, wire_version=WIRE_VERSION_V72
            )
            assert cfg_v7.wire_version == WIRE_VERSION_V73
            assert cfg_v7.max_events == MAX_EVENTS_V73 == 96
            assert cfg_v6.wire_version == WIRE_VERSION_V72
            assert cfg_v6.max_events == MAX_EVENTS_V72 == 72

            hero_params = _init_v73_actor_with_nonzero_wire_keys(
                cfg_v7, seed=7301, wire_seed=73010, scale=0.25
            )
            opp_v7_params = _init_v73_actor_with_nonzero_wire_keys(
                cfg_v7, seed=7302, wire_seed=73020, scale=0.25
            )
            opp_v6_params = init_model_params(cfg_v6, seed=7303)
            for k in V73_WIRE_KEYS:
                assert k not in opp_v6_params

            hero_ckpt = root / "hero_v7.safetensors"
            opp_v7_ckpt = root / "opp_v7.safetensors"
            opp_v6_ckpt = root / "opp_v6.safetensors"
            out_ckpt = root / "actor_vpub_v7.safetensors"
            out_dir = root / "vpub_v7_logs"

            save_safetensors_params(hero_ckpt, hero_params, cfg=cfg_v7)
            save_safetensors_params(opp_v7_ckpt, opp_v7_params, cfg=cfg_v7)
            save_safetensors_params(opp_v6_ckpt, opp_v6_params, cfg=cfg_v6)

            opp_v6_meta = load_safetensors_metadata(opp_v6_ckpt)
            assert opp_v6_meta["wire_version"] == "6"
            assert opp_v6_meta["max_events"] == "72"
            opp_v6_upgraded = load_safetensors_params(opp_v6_ckpt, cfg_v7)
            for k in V73_WIRE_KEYS:
                assert float(np.max(np.abs(np.asarray(opp_v6_upgraded[k])))) == 0.0

            # 1. Verify VPubRingBuffer(..., wire_version=7) shapes & sample_batch tok_ext_u16.
            rng = np.random.default_rng(7304)
            ring7 = vpub_cli.VPubRingBuffer(capacity=16, wire_version=WIRE_VERSION_V73)
            assert ring7.events_u32.shape == (16, MAX_EVENTS_V73)
            assert ring7.tok_ext_u16 is not None
            assert ring7.tok_ext_u16.shape == (16, SEQ_LEN, TOK_EXT_COLS_V73)

            ring6 = vpub_cli.VPubRingBuffer(capacity=8)
            assert ring6.events_u32.shape == (8, MAX_EVENTS_V72)
            assert ring6.tok_ext_u16 is None

            recs: list[Any] = []
            for i in range(6):
                tok_pub_i = np.asarray(
                    _f32_to_bf16_u16_jax(
                        rng.normal(0.0, 0.3, (SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
                    ),
                    dtype=np.uint16,
                )
                tok_ext_i = np.asarray(
                    _f32_to_bf16_u16_jax(
                        rng.normal(0.0, 0.5, (SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32)
                    ),
                    dtype=np.uint16,
                )
                ev_i = np.zeros((MAX_EVENTS_V73,), dtype=np.uint32)
                ev_i[0] = np.uint32((0 & 3) | (1 << 2) | (4 << 6) | (1 << 13))
                recs.append(
                    vpub_cli._PendingHeroState(
                        actor_seat=i & 3,
                        tok_pub_u16=tok_pub_i,
                        events_u32=ev_i,
                        event_lens=1,
                        scores_at_t=np.array(
                            [25000.0, 25000.0, 25000.0, 25000.0], dtype=np.float32
                        ),
                        tok_ext_u16=tok_ext_i,
                    )
                )
            added = ring7.append_hanchan(
                recs,
                np.array([0, 1, 2, 3], dtype=np.int8),
                np.array([34000.0, 27000.0, 22000.0, 17000.0], dtype=np.float32),
            )
            assert added == len(recs)
            sampled = ring7.sample_batch(np.random.default_rng(7305), mb_size=4)
            assert "tok_ext_u16" in sampled
            assert sampled["tok_ext_u16"].shape == (4, SEQ_LEN, TOK_EXT_COLS_V73)
            assert sampled["events_u32"].shape == (4, MAX_EVENTS_V73)
            assert bool(np.any(sampled["tok_ext_u16"] != 0))

            bad_rec = vpub_cli._PendingHeroState(
                actor_seat=0,
                tok_pub_u16=recs[0].tok_pub_u16,
                events_u32=recs[0].events_u32,
                event_lens=1,
                scores_at_t=recs[0].scores_at_t,
                tok_ext_u16=None,
            )
            _assert_raises(
                ValueError,
                "tok_ext_u16",
                lambda: ring7.append_hanchan(
                    [bad_rec],
                    np.array([0, 1, 2, 3], dtype=np.int8),
                    np.array([34000.0, 27000.0, 22000.0, 17000.0], dtype=np.float32),
                ),
            )

            # 2. Verify vpub_encode_frozen depends numerically on tok_ext_u16 (stem.w_ext active).
            tok_pub_j = jnp.asarray(sampled["tok_pub_u16"])
            ev_j = jnp.asarray(sampled["events_u32"])
            el_j = jnp.asarray(sampled["event_lens"])
            tok_ext_nz_j = jnp.asarray(sampled["tok_ext_u16"])
            tok_ext_zero_j = jnp.zeros_like(tok_ext_nz_j)

            enc_zero, orig_b0 = vpub_cli.vpub_encode_frozen(
                hero_params,
                cfg_v7,
                tok_pub_j,
                ev_j,
                el_j,
                tok_ext_u16=tok_ext_zero_j,
                kernel_ops={},
            )
            enc_nz, orig_b1 = vpub_cli.vpub_encode_frozen(
                hero_params,
                cfg_v7,
                tok_pub_j,
                ev_j,
                el_j,
                tok_ext_u16=tok_ext_nz_j,
                kernel_ops={},
            )
            assert orig_b0 == orig_b1 == 4
            assert bool(jnp.all(jnp.isfinite(enc_zero))) and bool(jnp.all(jnp.isfinite(enc_nz)))
            enc_diff = float(
                np.max(
                    np.abs(
                        np.asarray(enc_nz, dtype=np.float32)
                        - np.asarray(enc_zero, dtype=np.float32)
                    )
                )
            )
            assert enc_diff > 1.0e-3, (
                "Expected vpub_encode_frozen to depend on tok_ext_u16 via stem.w_ext, "
                f"got max_diff={enc_diff:.3e}"
            )

            # 3. Run 2-gen run_vpub_training on wire_version=7 with mixed v7 + legacy v6 opponents.
            vpub_args = vpub_cli.build_arg_parser().parse_args(
                [
                    "--actor-ckpt",
                    str(hero_ckpt),
                    "--opp-ckpts",
                    f"{opp_v7_ckpt},{opp_v6_ckpt}",
                    "--tables-dir",
                    _TABLES_DIR,
                    "--out-ckpt",
                    str(out_ckpt),
                    "--out-dir",
                    str(out_dir),
                    "--wire-version",
                    "7",
                    "--gens",
                    "2",
                    "--batch-per-cohort",
                    "8",
                    "--num-cohorts",
                    "1",
                    "--num-threads",
                    "2",
                    "--mb-size",
                    "8",
                    "--decisions-per-gen",
                    "16",
                    "--updates-per-gen",
                    "2",
                    "--ring-capacity",
                    "256",
                    "--mixed-table-frac",
                    "0.75",
                    "--val-games",
                    "2",
                    "--max-val-states",
                    "16",
                    "--eval-every",
                    "1",
                    "--seed",
                    "410731",
                    "--val-seed",
                    "420731",
                    "--no-use-tier2-pallas",
                ]
            )
            summary = vpub_cli.run_vpub_training(vpub_args)
            assert summary["wire_version"] == WIRE_VERSION_V73
            assert summary["max_events"] == MAX_EVENTS_V73
            assert summary["gens_completed"] == 2
            assert summary["max_policy_logit_diff"] == 0.0
            assert out_ckpt.is_file()

            # 4. Assert metadata, bit-identical V73_WIRE_KEYS, and zero policy logit drift.
            out_meta = load_safetensors_metadata(out_ckpt)
            assert out_meta["wire_version"] == "7"
            assert out_meta["max_events"] == "96"

            loaded_out = load_safetensors_params(out_ckpt, cfg_v7)
            for k in V73_WIRE_KEYS:
                assert k in loaded_out
                assert np.array_equal(np.asarray(hero_params[k]), np.asarray(loaded_out[k])), (
                    f"Output V_pub checkpoint modified frozen v7.3 key {k!r}"
                )
                assert float(np.max(np.abs(np.asarray(loaded_out[k])))) > 0.0
            assert vpub_cli.verify_policy_bit_identical(hero_params, loaded_out, cfg_v7) == 0.0

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))


def test_infonce_v73_e2e_save_load_metadata_and_tok_ext_sensitivity(
    tmp_path: Path | None = None,
) -> None:
    """Verify InfoNCE v7.3 metadata, flat_part4 unpack parity, E2E training, & tok_ext flow."""

    def _run(root: Path) -> None:
        # 1. Verify save_infonce_rescorer wire_version metadata (v7, default v6, invalid 99).
        res_cfg = InfoNCERescorerConfig(
            actor_width=64, width=64, depth=1, heads=2, ff_dim=128, dropout=0.2
        )
        res_params = init_infonce_rescorer_params(res_cfg, jax.random.PRNGKey(7310))

        ckpt_v7 = root / "rescorer_v7.safetensors"
        save_infonce_rescorer(ckpt_v7, res_params, res_cfg, wire_version=WIRE_VERSION_V73)
        loaded_p7, loaded_c7, meta7 = load_infonce_rescorer(ckpt_v7)
        assert loaded_c7 == res_cfg
        assert meta7["wire_version"] == "7"
        assert meta7["max_events"] == "96"
        for k in res_params:
            assert np.array_equal(np.asarray(res_params[k]), np.asarray(loaded_p7[k]))

        ckpt_v6_def = root / "rescorer_default.safetensors"
        save_infonce_rescorer(ckpt_v6_def, res_params, res_cfg)
        _, loaded_c6, meta6 = load_infonce_rescorer(ckpt_v6_def)
        assert loaded_c6 == res_cfg
        assert meta6["wire_version"] == "6"
        assert meta6["max_events"] == "72"

        _assert_raises(
            ValueError,
            "wire_version",
            lambda: save_infonce_rescorer(
                root / "rescorer_bad.safetensors", res_params, res_cfg, wire_version=99
            ),
        )

        # 2. Verify _unpack_flat_part4(..., wire_version=7) bit-for-bit against MahCuTpuPool views.
        mext = _import_mahcu_tpu_ext()
        bc_fp4 = 8
        pool = mext.MahCuTpuPool(
            _TABLES_DIR,
            batch_per_cohort=bc_fp4,
            num_cohorts=1,
            num_threads=2,
            seed=7321,
            privq_factorization_a=True,
            wire_version=WIRE_VERSION_V73,
        )
        pool.reset_cohort(0, True, True)
        ar_fp4 = np.arange(bc_fp4, dtype=np.int32)
        for _ in range(12):
            v_step = pool.views(0)
            acts_step = np.ascontiguousarray(v_step["cand_action_id_bk"][ar_fp4, 0], dtype=np.int32)
            pool.step_and_encode(
                0, acts_step, encode_priv=False, auto_reset=True, skip_compact=True
            )

        view = pool.views(0)
        bucket_id = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint8)
        bs4 = (6, 4, 4, 4)
        slices7 = mext.flat_part4_slices(*bs4, wire_version=WIRE_VERSION_V73)
        flat_u32, counts4, overflow, g0, g1, g2, g3 = pool.pack_rollout_step_flat_3opp_u32(
            0, bucket_id, *bs4
        )
        assert not bool(overflow)
        assert [int(c) for c in counts4] == [2, 2, 2, 2]

        flat_j = jnp.asarray(np.array(flat_u32, copy=True), dtype=jnp.uint32)
        view_tok = np.asarray(view["tok_pub_pad128_u16"], dtype=np.uint16)
        view_ev = np.asarray(view["events_u32"], dtype=np.uint32)
        view_el = np.asarray(view["event_lens"], dtype=np.int32)
        view_desc = np.asarray(view["desc_bk"], dtype=np.int8)
        view_lc = np.asarray(view["legal_counts"], dtype=np.int32)
        view_tok_ext = np.asarray(view["tok_ext_u16"], dtype=np.uint16)
        view_cand_feat = np.asarray(view["cand_feat_u16"], dtype=np.uint16)
        assert view_ev.shape == (bc_fp4, MAX_EVENTS_V73)
        assert view_tok_ext.shape == (bc_fp4, SEQ_LEN, TOK_EXT_COLS_V73)
        assert view_cand_feat.shape == (bc_fp4, 32, CAND_FEAT_COLS_V73)
        assert bool(np.any(view_ev != 0))
        assert bool(np.any(view_tok_ext != 0))
        assert bool(np.any(view_cand_feat != 0))

        gids_all = (g0, g1, g2, g3)
        for mod_name, unpack_fn in (
            ("train_vpub_tpu", vpub_cli._unpack_flat_part4),
            ("train_infonce_rescorer_tpu", infonce_cli._unpack_flat_part4),
        ):
            unpacked = unpack_fn(flat_j, bs4, slices7, wire_version=WIRE_VERSION_V73)
            assert len(unpacked) == 4
            for bk_idx, (bk_tuple, gids_arr) in enumerate(zip(unpacked, gids_all)):
                tok_k, ev_k, el_k, desc_k, lc_k, tok_ext_k, cand_feat_k = bk_tuple
                b_cap = bs4[bk_idx]
                c_k = int(counts4[bk_idx])
                g_sel = np.asarray(gids_arr[:c_k], dtype=np.int32)

                assert tok_ext_k is not None and cand_feat_k is not None
                assert tok_k.shape == (b_cap, SEQ_LEN, PUBLIC_WIRE_WIDTH)
                assert ev_k.shape == (b_cap, MAX_EVENTS_V73)
                assert tok_ext_k.shape == (b_cap, SEQ_LEN, TOK_EXT_COLS_V73)
                assert cand_feat_k.shape == (b_cap, 32, CAND_FEAT_COLS_V73)

                assert np.array_equal(np.asarray(tok_k[:c_k]), view_tok[g_sel]), (
                    f"{mod_name} bucket {bk_idx} tok_u16 mismatch"
                )
                assert np.array_equal(np.asarray(ev_k[:c_k]), view_ev[g_sel]), (
                    f"{mod_name} bucket {bk_idx} events_u32 mismatch"
                )
                assert np.array_equal(np.asarray(el_k[:c_k]), view_el[g_sel]), (
                    f"{mod_name} bucket {bk_idx} event_lens mismatch"
                )
                assert np.array_equal(np.asarray(desc_k[:c_k]), view_desc[g_sel]), (
                    f"{mod_name} bucket {bk_idx} desc_bk mismatch"
                )
                assert np.array_equal(np.asarray(lc_k[:c_k]), view_lc[g_sel]), (
                    f"{mod_name} bucket {bk_idx} legal_counts mismatch"
                )
                assert np.array_equal(np.asarray(tok_ext_k[:c_k]), view_tok_ext[g_sel]), (
                    f"{mod_name} bucket {bk_idx} tok_ext_u16 mismatch"
                )
                assert np.array_equal(np.asarray(cand_feat_k[:c_k]), view_cand_feat[g_sel]), (
                    f"{mod_name} bucket {bk_idx} cand_feat_u16 mismatch"
                )

        # 3. End-to-end 2-gen run_infonce_training on wire_version=7 with tiny Hero + opp ckpt.
        with _patch_tiny_preset_for_cli():
            cfg_v7 = V72ModelConfig.from_preset(
                "tiny", is_priv_qcritic=False, wire_version=WIRE_VERSION_V73
            )
            hero_params = _init_v73_actor_with_nonzero_wire_keys(
                cfg_v7, seed=7331, wire_seed=73310, scale=0.25
            )
            opp_v7_params = _init_v73_actor_with_nonzero_wire_keys(
                cfg_v7, seed=7332, wire_seed=73320, scale=0.25
            )
            hero_ckpt = root / "infonce_hero_v7.safetensors"
            opp_v7_ckpt = root / "infonce_opp_v7.safetensors"
            out_ckpt = root / "infonce_rescorer_v7.safetensors"
            out_dir = root / "infonce_v7_logs"

            save_safetensors_params(hero_ckpt, hero_params, cfg=cfg_v7)
            save_safetensors_params(opp_v7_ckpt, opp_v7_params, cfg=cfg_v7)

            infonce_args = infonce_cli.build_arg_parser().parse_args(
                [
                    "--actor-ckpt",
                    str(hero_ckpt),
                    "--opp-ckpts",
                    str(opp_v7_ckpt),
                    "--tables-dir",
                    _TABLES_DIR,
                    "--out-ckpt",
                    str(out_ckpt),
                    "--out-dir",
                    str(out_dir),
                    "--wire-version",
                    "7",
                    "--width",
                    "64",
                    "--depth",
                    "1",
                    "--heads",
                    "2",
                    "--ff-dim",
                    "128",
                    "--dropout",
                    "0.2",
                    "--k-neg",
                    "7",
                    "--val-k-prop",
                    "8",
                    "--gens",
                    "2",
                    "--roots-per-gen",
                    "16",
                    "--ring-capacity",
                    "32",
                    "--mb-roots",
                    "8",
                    "--updates-per-gen",
                    "2",
                    "--encode-chunk-size",
                    "8",
                    "--batch-per-cohort",
                    "8",
                    "--num-cohorts",
                    "1",
                    "--num-threads",
                    "2",
                    "--mixed-table-frac",
                    "0.75",
                    "--val-roots",
                    "16",
                    "--val-mb",
                    "8",
                    "--eval-every",
                    "1",
                    "--seed",
                    "450731",
                    "--val-seed",
                    "460731",
                    "--no-use-tier2-pallas",
                ]
            )
            summary = infonce_cli.run_infonce_training(infonce_args)
            assert summary["wire_version"] == WIRE_VERSION_V73
            assert summary["max_events"] == MAX_EVENTS_V73
            assert summary["gens_completed"] == 2
            assert out_ckpt.is_file()

            # 4. Reload saved InfoNCE checkpoint + verify metadata & forward_model tok_ext flow.
            loaded_res_p, loaded_res_cfg, loaded_res_meta = load_infonce_rescorer(out_ckpt)
            assert loaded_res_cfg.actor_width == cfg_v7.width
            assert loaded_res_cfg.width == 64
            assert loaded_res_cfg.depth == 1
            assert loaded_res_cfg.heads == 2
            assert loaded_res_cfg.ff_dim == 128
            assert loaded_res_meta["wire_version"] == "7"
            assert loaded_res_meta["max_events"] == "96"
            assert loaded_res_meta["exclude_dup_neg"] == "false"
            assert loaded_res_meta["score_offset_mode"] == "none"

            # Theorem #110 P2: loss_event & loss_within are always computed & logged at (1.0, 1.0).
            m_lines = (out_dir / "infonce_metrics.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(m_lines) == 2
            for m_line in m_lines:
                m_row = json.loads(m_line)
                assert "loss_event" in m_row and math.isfinite(float(m_row["loss_event"]))
                assert "loss_within" in m_row and math.isfinite(float(m_row["loss_within"]))
                assert float(m_row["loss_event"]) >= 0.0
                assert float(m_row["loss_within"]) >= 0.0
            assert "val_loss_event" in summary["val_best"]
            assert "val_loss_within" in summary["val_best"]
            assert math.isfinite(float(summary["val_best"]["val_loss_event"]))
            assert math.isfinite(float(summary["val_best"]["val_loss_within"]))

            rng_s = np.random.default_rng(7335)
            tok_bf16 = jnp.asarray(
                rng_s.normal(0.0, 0.3, (4, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            tok_ext_nz = jnp.asarray(
                rng_s.normal(0.0, 0.5, (4, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            tok_ext_zero = jnp.zeros((4, SEQ_LEN, TOK_EXT_COLS_V73), dtype=jnp.bfloat16)
            ev_s = jnp.asarray(view_ev[:4], dtype=jnp.uint32)
            el_s = jnp.asarray(view_el[:4], dtype=jnp.int32)
            desc_s = jnp.asarray(view_desc[:4], dtype=jnp.int8)
            lc_s = jnp.maximum(jnp.asarray(view_lc[:4], dtype=jnp.int32), jnp.int32(1))
            cf_bf16 = jax.lax.bitcast_convert_type(
                jnp.asarray(view_cand_feat[:4], dtype=jnp.uint16), jnp.bfloat16
            )

            out_zero = forward_model(
                hero_params,
                cfg_v7,
                tok_bf16,
                tokens_ext_bf16=tok_ext_zero,
                events_u32=ev_s,
                event_lens=el_s,
                desc_bk=desc_s,
                cand_feat_bf16=cf_bf16,
                legal_counts=lc_s,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={},
            )
            out_nz = forward_model(
                hero_params,
                cfg_v7,
                tok_bf16,
                tokens_ext_bf16=tok_ext_nz,
                events_u32=ev_s,
                event_lens=el_s,
                desc_bk=desc_s,
                cand_feat_bf16=cf_bf16,
                legal_counts=lc_s,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={},
            )
            assert out_zero.action_logits is not None and out_nz.action_logits is not None
            enc_diff = float(
                np.max(
                    np.abs(
                        np.asarray(out_nz.encoded, dtype=np.float32)
                        - np.asarray(out_zero.encoded, dtype=np.float32)
                    )
                )
            )
            assert enc_diff > 1.0e-3, (
                "Expected forward_model encoded to depend on tokens_ext_bf16, "
                f"got max_diff={enc_diff:.3e}"
            )
            logit_diff = float(
                np.max(
                    np.abs(
                        np.asarray(out_nz.action_logits, dtype=np.float32)
                        - np.asarray(out_zero.action_logits, dtype=np.float32)
                    )
                )
            )
            assert logit_diff > 1.0e-4, (
                "Expected forward_model action_logits to depend on tokens_ext_bf16, "
                f"got max_diff={logit_diff:.3e}"
            )

            worlds_s = jnp.asarray(rng_s.integers(0, 3, size=(4, 8, 4, 37)), dtype=jnp.uint8)
            sc_zero = score_worlds(
                loaded_res_p, loaded_res_cfg, out_zero.encoded, worlds_s, dropout_rate=0.0
            )
            sc_nz = score_worlds(
                loaded_res_p, loaded_res_cfg, out_nz.encoded, worlds_s, dropout_rate=0.0
            )
            assert sc_zero.shape == (4, 8) and sc_nz.shape == (4, 8)
            assert bool(jnp.all(jnp.isfinite(sc_zero))) and bool(jnp.all(jnp.isfinite(sc_nz)))
            sc_diff = float(np.max(np.abs(np.asarray(sc_nz) - np.asarray(sc_zero))))
            assert sc_diff > 1.0e-5, (
                "Expected reloaded InfoNCE rescorer scores to depend on tokens_ext_bf16, "
                f"got max_diff={sc_diff:.3e}"
            )

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))


def test_rank1_physics_augmented_infonce_e2e_and_serve(
    tmp_path: Path | None = None,
) -> None:
    """Verify Rank #1 SWAR physics unpack, features, metadata, C++ ABI, training, & serving."""

    def _pack_phys_word(
        can_win_bits: list[int],
        legal_ron_bits: list[int],
        *,
        is_tenpai: int,
        is_furiten: int,
        has_ron_yaku: int,
        is_riichi_opp: int,
        shanten: int,
        wait_live: int,
        dora_plus_red: int,
        word3: int = 0,
    ) -> tuple[int, int, int, int]:
        w0 = 0
        w1 = 0
        w2 = 0
        for b in can_win_bits:
            if b < 32:
                w0 |= 1 << b
            else:
                w2 |= 1 << (b - 32)
        for b in legal_ron_bits:
            if b < 32:
                w1 |= 1 << b
            else:
                w2 |= 1 << (2 + (b - 32))
        w2 |= (is_tenpai & 1) << 4
        w2 |= (is_furiten & 1) << 5
        w2 |= (has_ron_yaku & 1) << 6
        w2 |= (is_riichi_opp & 1) << 7
        w2 |= (shanten & 0xFF) << 8
        w2 |= (wait_live & 0xFF) << 16
        w2 |= (dora_plus_red & 0xFF) << 24
        return (w0, w1, w2, word3)

    def _run(root: Path) -> None:
        # 1. Bit-for-bit verification of `_unpack_world_physics_u32` across all bitfields & clamps.
        g_syn, k_syn = 2, 3
        phys_np = np.zeros((g_syn, k_syn, 3, 4), dtype=np.uint32)
        exp_cw = np.zeros((g_syn, k_syn, 3, 34), dtype=np.float32)
        exp_lr = np.zeros((g_syn, k_syn, 3, 34), dtype=np.float32)
        exp_sc = np.zeros((g_syn, k_syn, 3, 6), dtype=np.float32)
        exp_sh_div7 = np.zeros((g_syn, k_syn, 3), dtype=np.float32)

        def _set_case(
            g: int,
            k: int,
            o: int,
            cw_bits: list[int],
            lr_bits: list[int],
            *,
            is_tenpai: int,
            is_furiten: int,
            has_ron_yaku: int,
            is_riichi_opp: int,
            shanten: int,
            wait_live: int,
            dora_plus_red: int,
            word3: int = 0,
        ) -> None:
            w0, w1, w2, w3 = _pack_phys_word(
                cw_bits,
                lr_bits,
                is_tenpai=is_tenpai,
                is_furiten=is_furiten,
                has_ron_yaku=has_ron_yaku,
                is_riichi_opp=is_riichi_opp,
                shanten=shanten,
                wait_live=wait_live,
                dora_plus_red=dora_plus_red,
                word3=word3,
            )
            phys_np[g, k, o] = np.array([w0, w1, w2, w3], dtype=np.uint32)
            for b in cw_bits:
                exp_cw[g, k, o, b] = 1.0
            for b in lr_bits:
                exp_lr[g, k, o, b] = 1.0
            exp_sc[g, k, o, 0] = np.float32(min(shanten, 7)) * np.float32(1.0 / 7.0)
            exp_sh_div7[g, k, o] = np.float32(float(min(shanten, 7)) / 7.0)
            exp_sc[g, k, o, 1] = np.float32(is_tenpai)
            exp_sc[g, k, o, 2] = np.float32(is_furiten)
            exp_sc[g, k, o, 3] = np.float32(min(wait_live, 32)) * np.float32(1.0 / 32.0)
            exp_sc[g, k, o, 4] = np.float32(has_ron_yaku)
            exp_sc[g, k, o, 5] = np.float32(min(dora_plus_red, 8)) * np.float32(1.0 / 8.0)

        _set_case(
            0,
            0,
            0,
            [],
            [],
            is_tenpai=0,
            is_furiten=0,
            has_ron_yaku=0,
            is_riichi_opp=0,
            shanten=0,
            wait_live=0,
            dora_plus_red=0,
        )
        _set_case(
            0,
            0,
            1,
            [0, 1, 15, 31, 32],
            [0, 16, 31, 33],
            is_tenpai=1,
            is_furiten=0,
            has_ron_yaku=1,
            is_riichi_opp=0,
            shanten=0,
            wait_live=11,
            dora_plus_red=5,
        )
        _set_case(
            0,
            0,
            2,
            [33],
            [32],
            is_tenpai=1,
            is_furiten=1,
            has_ron_yaku=0,
            is_riichi_opp=1,
            shanten=3,
            wait_live=32,
            dora_plus_red=8,
            word3=0xDEADBEEF,
        )
        _set_case(
            0,
            1,
            0,
            list(range(0, 32, 2)) + [32],
            list(range(1, 32, 2)) + [33],
            is_tenpai=1,
            is_furiten=0,
            has_ron_yaku=1,
            is_riichi_opp=1,
            shanten=8,
            wait_live=45,
            dora_plus_red=13,
        )
        _set_case(
            0,
            1,
            1,
            list(range(1, 32, 2)) + [33],
            list(range(0, 32, 2)) + [32],
            is_tenpai=0,
            is_furiten=1,
            has_ron_yaku=1,
            is_riichi_opp=0,
            shanten=7,
            wait_live=1,
            dora_plus_red=1,
        )
        _set_case(
            0,
            1,
            2,
            list(range(34)),
            list(range(34)),
            is_tenpai=1,
            is_furiten=1,
            has_ron_yaku=1,
            is_riichi_opp=1,
            shanten=6,
            wait_live=27,
            dora_plus_red=16,
        )

        rng = np.random.default_rng(7400)
        for g in range(g_syn):
            for k in range(k_syn):
                if g == 0 and k < 2:
                    continue
                for o in range(3):
                    cw_b = [b for b in range(34) if int(rng.integers(0, 2)) == 1]
                    lr_b = [b for b in range(34) if int(rng.integers(0, 2)) == 1]
                    _set_case(
                        g,
                        k,
                        o,
                        cw_b,
                        lr_b,
                        is_tenpai=int(rng.integers(0, 2)),
                        is_furiten=int(rng.integers(0, 2)),
                        has_ron_yaku=int(rng.integers(0, 2)),
                        is_riichi_opp=int(rng.integers(0, 2)),
                        shanten=int(rng.integers(0, 11)),
                        wait_live=int(rng.integers(0, 41)),
                        dora_plus_red=int(rng.integers(0, 17)),
                    )

        phys_j = jnp.asarray(phys_np, dtype=jnp.uint32)
        cw_j, lr_j, sc_j = _unpack_world_physics_u32(phys_j)
        assert cw_j.shape == (g_syn, k_syn, 3, 34) and cw_j.dtype == jnp.float32
        assert lr_j.shape == (g_syn, k_syn, 3, 34) and lr_j.dtype == jnp.float32
        assert sc_j.shape == (g_syn, k_syn, 3, 6) and sc_j.dtype == jnp.float32
        assert np.array_equal(np.asarray(cw_j), exp_cw), "can_win_34 bit mismatch"
        assert np.array_equal(np.asarray(lr_j), exp_lr), "legal_ron_34 bit mismatch"
        sc_np = np.asarray(sc_j)
        assert np.array_equal(sc_np[..., 1:], exp_sc[..., 1:]), "physics flags/ratios bit mismatch"
        assert np.allclose(sc_np[..., 0], exp_sc[..., 0], atol=1.0e-7, rtol=0.0)
        assert np.allclose(sc_np[..., 0], exp_sh_div7, atol=1.0e-6, rtol=0.0)
        assert float(sc_np[0, 1, 0, 3]) == 1.0, "wait_live > 32 must clamp to 1.0"
        assert float(sc_np[0, 1, 0, 5]) == 1.0, "dora_plus_red > 8 must clamp to 1.0"
        _assert_raises(
            ValueError,
            "world_phys_u32",
            lambda: _unpack_world_physics_u32(jnp.zeros((g_syn, k_syn, 3, 3), dtype=jnp.uint32)),
        )

        # 2. `_build_world_seat_features(..., use_physics_feats=True)` shape, fail-closed, & delta.
        worlds_syn = jnp.asarray(rng.integers(0, 3, size=(g_syn, k_syn, 4, 37)), dtype=jnp.uint8)
        _assert_raises(
            ValueError,
            "world_phys_u32",
            lambda: _build_world_seat_features(worlds_syn, None, use_physics_feats=True),
        )
        _assert_raises(
            ValueError,
            "world_phys_u32",
            lambda: _build_world_seat_features(
                worlds_syn,
                jnp.zeros((g_syn, k_syn + 1, 3, 4), dtype=jnp.uint32),
                use_physics_feats=True,
            ),
        )
        feats_a = _build_world_seat_features(worlds_syn, phys_j, use_physics_feats=True)
        assert feats_a.shape == (g_syn, k_syn, 3, WORLD_FEAT_DIM)
        assert feats_a.dtype == jnp.bfloat16
        assert bool(jnp.all(jnp.isfinite(feats_a)))

        phys_b_np = phys_np.copy()
        phys_b_np[:, :, :, 0] ^= np.uint32(0x00FF00FF)
        phys_b_np[:, :, :, 1] ^= np.uint32(0x0F0F0F0F)
        phys_b_np[:, :, :, 2] ^= np.uint32((1 << 4) | (1 << 5) | (1 << 6) | (2 << 24))
        phys_b_j = jnp.asarray(phys_b_np, dtype=jnp.uint32)
        feats_b = _build_world_seat_features(worlds_syn, phys_b_j, use_physics_feats=True)
        assert feats_b.shape == (g_syn, k_syn, 3, WORLD_FEAT_DIM)
        assert feats_b.dtype == jnp.bfloat16
        assert bool(jnp.all(jnp.isfinite(feats_b)))

        fa_f32 = np.asarray(feats_a, dtype=np.float32)
        fb_f32 = np.asarray(feats_b, dtype=np.float32)
        assert np.array_equal(fa_f32[..., :37], fb_f32[..., :37])
        assert np.array_equal(fa_f32[..., 111:], fb_f32[..., 111:])
        assert not np.array_equal(fa_f32[..., 37:111], fb_f32[..., 37:111])
        assert float(np.max(np.abs(fa_f32 - fb_f32))) > 0.1

        cfg_phys = InfoNCERescorerConfig(
            actor_width=64,
            width=64,
            depth=1,
            heads=2,
            ff_dim=128,
            dropout=0.2,
            use_physics_feats=True,
        )
        params_phys = init_infonce_rescorer_params(cfg_phys, jax.random.PRNGKey(7401))
        enc_syn = jnp.asarray(
            rng.normal(0.0, 0.3, (g_syn, SEQ_LEN, 64)).astype(np.float32), dtype=jnp.bfloat16
        )
        _assert_raises(
            ValueError,
            "world_phys_u32",
            lambda: score_worlds(params_phys, cfg_phys, enc_syn, worlds_syn, None),
        )
        sc_phys_a = score_worlds(params_phys, cfg_phys, enc_syn, worlds_syn, phys_j)
        sc_phys_b = score_worlds(params_phys, cfg_phys, enc_syn, worlds_syn, phys_b_j)
        assert sc_phys_a.shape == (g_syn, k_syn) and sc_phys_b.shape == (g_syn, k_syn)
        assert bool(jnp.all(jnp.isfinite(sc_phys_a))) and bool(jnp.all(jnp.isfinite(sc_phys_b)))
        assert float(np.max(np.abs(np.asarray(sc_phys_a) - np.asarray(sc_phys_b)))) > 1.0e-4

        # 3. `save_infonce_rescorer` / `load_infonce_rescorer` round-trip & legacy default.
        cfg_nophys = InfoNCERescorerConfig(
            actor_width=64,
            width=64,
            depth=1,
            heads=2,
            ff_dim=128,
            dropout=0.2,
            use_physics_feats=False,
        )
        ckpt_phys1 = root / "rescorer_phys1.safetensors"
        save_infonce_rescorer(ckpt_phys1, params_phys, cfg_phys, wire_version=WIRE_VERSION_V73)
        lp1, lc1, lm1 = load_infonce_rescorer(ckpt_phys1)
        assert lm1["use_physics_feats"] == "1"
        assert lm1["wire_version"] == "7"
        assert lc1.use_physics_feats is True
        assert lc1 == cfg_phys
        for k in params_phys:
            assert np.array_equal(np.asarray(params_phys[k]), np.asarray(lp1[k]))

        ckpt_phys0 = root / "rescorer_phys0.safetensors"
        save_infonce_rescorer(ckpt_phys0, params_phys, cfg_nophys, wire_version=WIRE_VERSION_V73)
        lp0, lc0, lm0 = load_infonce_rescorer(ckpt_phys0)
        assert lm0["use_physics_feats"] == "0"
        assert lc0.use_physics_feats is False
        assert lc0 == cfg_nophys
        for k in params_phys:
            assert np.array_equal(np.asarray(params_phys[k]), np.asarray(lp0[k]))

        ckpt_legacy = root / "rescorer_legacy_no_phys_key.safetensors"
        save_safetensors_numpy(
            ckpt_legacy,
            params_to_numpy_f32(params_phys),
            metadata={
                "rescorer_version": RESCORER_VERSION,
                "actor_width": "64",
                "width": "64",
                "depth": "1",
                "heads": "2",
                "ff_dim": "128",
                "dropout": "0.200000",
                "rms_eps": "1e-06",
                "wire_version": "7",
                "max_events": "96",
            },
        )
        assert "use_physics_feats" not in load_safetensors_metadata(ckpt_legacy)
        lp_leg, lc_leg, lm_leg = load_infonce_rescorer(ckpt_legacy)
        assert "use_physics_feats" not in lm_leg
        assert lc_leg.use_physics_feats is False
        assert lc_leg == cfg_nophys
        for k in params_phys:
            assert np.array_equal(np.asarray(params_phys[k]), np.asarray(lp_leg[k]))

        # 4. C++ `mext.compute_world_physics_batch` ABI, contiguity, & zeroing on invalid worlds.
        mext = _import_mahcu_tpu_ext()
        g_cpp, k_cpp = 4, 3
        pool = mext.MahCuTpuPool(
            _TABLES_DIR,
            batch_per_cohort=g_cpp,
            num_cohorts=1,
            num_threads=2,
            seed=7411,
            privq_factorization_a=True,
            wire_version=WIRE_VERSION_V73,
        )
        bpool = mext.BeliefSearchPool(
            _TABLES_DIR,
            batch_size=8,
            num_threads=2,
            wire_version=WIRE_VERSION_V73,
        )
        pool.reset_cohort(0, True, True)
        ar_cpp = np.arange(g_cpp, dtype=np.int32)
        for _ in range(12):
            v_step = pool.views(0)
            acts_step = np.ascontiguousarray(v_step["cand_action_id_bk"][ar_cpp, 0], dtype=np.int32)
            pool.step_and_encode(
                0, acts_step, encode_priv=False, auto_reset=True, skip_compact=True
            )

        state_bytes_list = [pool.get_state_bytes(0, g) for g in range(g_cpp)]
        tw = mext.extract_true_worlds_batch(state_bytes_list)
        w_true = np.ascontiguousarray(tw["worlds_4x37"], dtype=np.uint8)
        wv_true = np.ascontiguousarray(tw["world_valid"], dtype=np.uint8)
        assert w_true.shape == (g_cpp, 1, 4, 37)
        assert bool(np.all(wv_true == 1))

        worlds_4x37 = np.ascontiguousarray(np.repeat(w_true, k_cpp, axis=1), dtype=np.uint8)
        world_valid = np.array(
            [[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]],
            dtype=np.uint8,
        )
        phys_cpp = mext.compute_world_physics_batch(
            bpool, state_bytes_list, worlds_4x37, world_valid, True
        )
        assert isinstance(phys_cpp, np.ndarray)
        assert phys_cpp.dtype == np.uint32
        assert phys_cpp.shape == (g_cpp, k_cpp, 3, 4)
        assert bool(phys_cpp.flags["C_CONTIGUOUS"])
        invalid_mask = world_valid == 0
        assert np.array_equal(
            phys_cpp[invalid_mask],
            np.zeros((int(np.sum(invalid_mask)), 3, 4), dtype=np.uint32),
        ), "Invalid worlds (world_valid == 0) must be exact zero"
        w1_cpp = phys_cpp[..., 1]
        w2_cpp = phys_cpp[..., 2]
        w3_cpp = phys_cpp[..., 3]
        has_legal_ron = (w1_cpp != 0) | ((w2_cpp & np.uint32(0xC)) != 0)
        assert bool(np.all(w3_cpp[~has_legal_ron] == 0)), (
            "word3 must be zero whenever legal_ron == 0"
        )
        assert bool(np.all((w3_cpp >> np.uint32(29)) == 0)), (
            "Upper reserved bits 29..31 of word3 must be zero"
        )
        if bool(np.any(has_legal_ron)):
            w3_lr = w3_cpp[has_legal_ron]
            max_tier = w3_lr & np.uint32(0x3)
            mean_tier = (w3_lr >> np.uint32(2)) & np.uint32(0x3)
            max_bp10 = (w3_lr >> np.uint32(4)) & np.uint32(0x3FF)
            mean_bp10 = (w3_lr >> np.uint32(14)) & np.uint32(0x3FF)
            assert bool(np.all((max_tier >= 1) & (max_tier <= 3))), (
                "word3 max_ron_tier must be in {1, 2, 3} when legal_ron != 0"
            )
            assert bool(np.all((mean_tier >= 1) & (mean_tier <= max_tier))), (
                "word3 mean_ron_tier must satisfy 1 <= mean_tier <= max_tier"
            )
            assert bool(np.all(mean_bp10 <= max_bp10)), (
                "word3 mean_ron_bp_10 must satisfy mean_bp10 <= max_bp10"
            )
        assert bool(np.any(phys_cpp[world_valid == 1] != 0)), (
            "Expected non-zero physics on valid mid-kyoku worlds"
        )
        assert np.array_equal(phys_cpp[0, 0], phys_cpp[0, 2])
        assert np.array_equal(phys_cpp[2, 0], phys_cpp[2, 1])

        feats_cpp = _build_world_seat_features(
            jnp.asarray(worlds_4x37), jnp.asarray(phys_cpp), use_physics_feats=True
        )
        assert feats_cpp.shape == (g_cpp, k_cpp, 3, WORLD_FEAT_DIM)
        assert feats_cpp.dtype == jnp.bfloat16
        assert bool(jnp.all(jnp.isfinite(feats_cpp)))

        # 5. E2E 2-gen training (`--wire-version 7 --use-physics-feats`) + live Path-B serving.
        with _patch_tiny_preset_for_cli():
            cfg_v7 = V72ModelConfig.from_preset(
                "tiny", is_priv_qcritic=False, wire_version=WIRE_VERSION_V73
            )
            hero_params = _init_v73_actor_with_nonzero_wire_keys(
                cfg_v7, seed=7431, wire_seed=74310, scale=0.25
            )
            opp_v7_params = _init_v73_actor_with_nonzero_wire_keys(
                cfg_v7, seed=7432, wire_seed=74320, scale=0.25
            )
            hero_ckpt = root / "phys_hero_v7.safetensors"
            opp_v7_ckpt = root / "phys_opp_v7.safetensors"
            out_ckpt = root / "phys_infonce_v7.safetensors"
            out_dir = root / "phys_infonce_v7_logs"

            save_safetensors_params(hero_ckpt, hero_params, cfg=cfg_v7)
            save_safetensors_params(opp_v7_ckpt, opp_v7_params, cfg=cfg_v7)

            infonce_args = infonce_cli.build_arg_parser().parse_args(
                [
                    "--actor-ckpt",
                    str(hero_ckpt),
                    "--opp-ckpts",
                    str(opp_v7_ckpt),
                    "--tables-dir",
                    _TABLES_DIR,
                    "--out-ckpt",
                    str(out_ckpt),
                    "--out-dir",
                    str(out_dir),
                    "--wire-version",
                    "7",
                    "--use-physics-feats",
                    "--width",
                    "64",
                    "--depth",
                    "1",
                    "--heads",
                    "2",
                    "--ff-dim",
                    "128",
                    "--dropout",
                    "0.2",
                    "--k-neg",
                    "7",
                    "--val-k-prop",
                    "8",
                    "--gens",
                    "2",
                    "--roots-per-gen",
                    "16",
                    "--ring-capacity",
                    "32",
                    "--mb-roots",
                    "8",
                    "--updates-per-gen",
                    "2",
                    "--encode-chunk-size",
                    "8",
                    "--batch-per-cohort",
                    "8",
                    "--num-cohorts",
                    "1",
                    "--num-threads",
                    "2",
                    "--mixed-table-frac",
                    "0.75",
                    "--val-roots",
                    "16",
                    "--val-mb",
                    "8",
                    "--eval-every",
                    "1",
                    "--seed",
                    "450741",
                    "--val-seed",
                    "460741",
                    "--no-use-tier2-pallas",
                ]
            )
            summary = infonce_cli.run_infonce_training(infonce_args)
            assert summary["wire_version"] == WIRE_VERSION_V73
            assert summary["max_events"] == MAX_EVENTS_V73
            assert summary["use_physics_feats"] is True
            assert summary["gens_completed"] == 2
            assert out_ckpt.is_file()

            metrics_lines = (
                (out_dir / "infonce_metrics.jsonl").read_text(encoding="utf-8").splitlines()
            )
            assert len(metrics_lines) == 2
            for line in metrics_lines:
                row = json.loads(line)
                assert int(row["nonfinite"]) == 0, f"Non-finite step in training row: {row}"
                assert math.isfinite(float(row["nce_loss"]))
                assert math.isfinite(float(row["grad_norm"]))
                assert math.isfinite(float(row["val_nce_loss"]))
            for split_key in ("val_before", "val_best", "val_final"):
                for m_name, m_val in summary[split_key].items():
                    assert math.isfinite(float(m_val)), f"Non-finite {split_key}.{m_name}={m_val!r}"

            trained_p, trained_cfg, trained_meta = load_infonce_rescorer(out_ckpt)
            assert trained_meta["wire_version"] == "7"
            assert trained_meta["max_events"] == "96"
            assert trained_meta["use_physics_feats"] == "1"
            assert trained_cfg.use_physics_feats is True
            assert trained_cfg.actor_width == cfg_v7.width
            for k, arr in trained_p.items():
                assert bool(jnp.all(jnp.isfinite(arr))), f"Non-finite trained weight {k!r}"

            eval_parsed = eval_search_tpu.build_arg_parser().parse_args(
                [
                    "--search-mode",
                    "path_b",
                    "--wire-version",
                    "7",
                    "--opp-wire-version",
                    "7",
                    "--cand-ckpt",
                    str(hero_ckpt),
                    "--cand-arch",
                    "tiny",
                    "--vpub-ckpt",
                    str(hero_ckpt),
                    "--infonce-rescorer-ckpt",
                    str(out_ckpt),
                    "--opp-type",
                    "v72",
                    "--opp-ckpt",
                    str(opp_v7_ckpt),
                    "--opp-arch",
                    "tiny",
                    "--tables",
                    _TABLES_DIR,
                    "--games",
                    "2",
                    "--cohort-batch",
                    "4",
                    "--no-bidirectional",
                    "--no-use-aivat",
                    "--seed",
                    "470741",
                    "--k-prop",
                    "8",
                    "--k1-worlds",
                    "4",
                    "--k-worlds",
                    "4",
                    "--wave-size",
                    "8",
                    "--shortlist-m",
                    "2",
                    "--rollout-depth",
                    "1",
                    "--oorasu-rollout-depth",
                    "1",
                    "--beta-mag",
                    "0.0",
                    "--guard-mode",
                    "sparta_ev",
                    "--tactical-only",
                    "--kernel-backend",
                    "xla",
                    "--num-threads",
                    "2",
                ]
            )
            eval_cfg = eval_search_tpu.SearchEvalConfig.from_namespace(eval_parsed)
            eval_cfg.validate()

            observed: dict[str, Any] = {"infonce_use_physics": False, "infonce_calls": 0}
            base_adapter_cls = eval_search_tpu.NativeBeliefSearchAdapter

            class _PhysicsObservingAdapter(base_adapter_cls):  # type: ignore[valid-type, misc]
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    observed["infonce_use_physics"] = bool(kwargs.get("infonce_use_physics", False))
                    raw_ic = kwargs.get("infonce_score_fn")
                    if raw_ic is not None:

                        def _wrapped_ic(*a: Any, **kw: Any) -> Any:
                            observed["infonce_calls"] += 1
                            assert len(a) == 4, (
                                f"Expected 4 args (params, enc, worlds, phys), got {len(a)}"
                            )
                            assert tuple(int(d) for d in a[3].shape[1:]) == (8, 3, 4)
                            assert a[3].dtype == jnp.uint32
                            out_sc = raw_ic(*a, **kw)
                            assert bool(jnp.all(jnp.isfinite(out_sc)))
                            return out_sc

                        kwargs["infonce_score_fn"] = _wrapped_ic
                    super().__init__(*args, **kwargs)

            with mock.patch.object(
                eval_search_tpu, "NativeBeliefSearchAdapter", _PhysicsObservingAdapter
            ):
                eval_summary = eval_search_tpu.evaluate_search_tpu(eval_cfg)

            assert eval_summary["search_infonce_use_physics"] is True
            assert eval_summary["infonce_use_physics"] is True
            assert int(eval_summary["search_wire_version"]) == WIRE_VERSION_V73
            assert eval_summary["search_open_leaf_mode"] == "vpub_actor"
            assert eval_summary["search_skip_stage1_privq"] is True
            assert int(eval_summary["games_completed"]) >= 2
            assert int(eval_summary["search_stage2_turns"]) > 0
            assert observed["infonce_use_physics"] is True
            assert int(observed["infonce_calls"]) > 0
            assert 0.0 < float(eval_summary["infonce_ess_frac"]) <= 1.0

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))


def test_infonce_wave24_defensive_frac_default_and_dup_frac_masking() -> None:
    """Verify `--defensive-frac` defaults to 0.0 and `dup_frac` masks out inactive `wv=0` rows."""
    # 1. CLI default `--defensive-frac` must be 0.0 (matching deployment q_test), opt-in preserved.
    ap = infonce_cli.build_arg_parser()
    args_def = ap.parse_args(["--actor-ckpt", "a.st", "--out-ckpt", "o.st"])
    assert float(args_def.defensive_frac) == 0.0
    assert infonce_cli.resolve_defensive_count(63, float(args_def.defensive_frac)) == 0
    args_opt = ap.parse_args(
        ["--actor-ckpt", "a.st", "--out-ckpt", "o.st", "--defensive-frac", "0.15"]
    )
    assert abs(float(args_opt.defensive_frac) - 0.15) < 1.0e-12
    assert infonce_cli.resolve_defensive_count(63, float(args_opt.defensive_frac)) > 0

    # 2. `dup_frac` must exclude padded `~row_active` (`wv=0`) tail rows identically to `nce_loss`.
    rng = np.random.default_rng(2401)
    g_act, g_pad, k_neg = 5, 3, 8
    k_all = 1 + k_neg
    sc_act = rng.normal(0.0, 1.0, size=(g_act, k_all)).astype(np.float32)
    wv_act = np.ones((g_act, k_all), dtype=np.bool_)
    dup_act = np.zeros((g_act, k_neg), dtype=np.bool_)
    dup_act[0, 0] = True
    dup_act[0, 3] = True
    dup_act[2, 5] = True  # exact active dup_frac = 3 / (5 * 8) = 0.075
    expected_dup = 3.0 / float(g_act * k_neg)

    for ex_dup in (False, True):
        loss_ref, m_ref = infonce_loss_and_metrics(
            jnp.asarray(sc_act),
            world_valid=jnp.asarray(wv_act),
            dup_neg_mask=jnp.asarray(dup_act),
            label_smoothing=0.0,
            exclude_dup_neg=ex_dup,
        )
        assert abs(float(m_ref["dup_neg_frac"]) - expected_dup) < 1.0e-6

        for pad_dup_val in (True, False):
            sc_pad = np.concatenate(
                [sc_act, rng.normal(0.0, 5.0, size=(g_pad, k_all)).astype(np.float32)], axis=0
            )
            wv_pad = np.concatenate([wv_act, np.zeros((g_pad, k_all), dtype=np.bool_)], axis=0)
            dup_pad = np.concatenate(
                [dup_act, np.full((g_pad, k_neg), pad_dup_val, dtype=np.bool_)], axis=0
            )
            loss_p, m_p = infonce_loss_and_metrics(
                jnp.asarray(sc_pad),
                world_valid=jnp.asarray(wv_pad),
                dup_neg_mask=jnp.asarray(dup_pad),
                label_smoothing=0.0,
                exclude_dup_neg=ex_dup,
            )
            assert abs(float(loss_p) - float(loss_ref)) < 1.0e-6
            assert abs(float(m_p["dup_neg_frac"]) - expected_dup) < 1.0e-6, (
                f"Padded rows (ex_dup={ex_dup}, pad_dup_val={pad_dup_val}) leaked into dup_frac: "
                f"got {float(m_p['dup_neg_frac']):.6f}, expected {expected_dup:.6f}"
            )
            assert float(m_p["active_rows"]) == float(g_act)

    # All-inactive chunk must return 0.0 cleanly (zero NaN/Inf).
    loss_zero, m_zero = infonce_loss_and_metrics(
        jnp.zeros((4, k_all), dtype=jnp.float32),
        world_valid=jnp.zeros((4, k_all), dtype=jnp.bool_),
        dup_neg_mask=jnp.ones((4, k_neg), dtype=jnp.bool_),
        label_smoothing=0.0,
    )
    assert float(loss_zero) == 0.0
    assert float(m_zero["dup_neg_frac"]) == 0.0
    assert float(m_zero["active_rows"]) == 0.0

    # 3. `evaluate_infonce_val` active-row weighting matches exact unpadded `dup_neg_frac`.
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    w_true = np.zeros((g_act, 1, 4, 37), dtype=np.uint8)
    w_true[:, 0, 0, 0] = 1
    w_neg = np.zeros((g_act, k_neg, 4, 37), dtype=np.uint8)
    w_neg[:, :, 0, 1] = 1
    w_neg[0, 0] = w_true[0, 0]
    w_neg[0, 3] = w_true[0, 0]
    w_neg[2, 5] = w_true[2, 0]
    val_ds = infonce_cli.InfoNCEValDataset(
        encoded_hero_u16=np.zeros((g_act, SEQ_LEN, 16), dtype=np.uint16),
        worlds_all_u8=np.concatenate([w_true, w_neg], axis=1),
        world_valid_u8=np.ones((g_act, k_all), dtype=np.uint8),
        tact_flags_u8=np.zeros((g_act,), dtype=np.uint8),
    )

    def _eval_stub(
        _p: Any,
        _enc: jax.Array,
        worlds_u8: jax.Array,
        wv_u8: jax.Array,
        _phys: Any = None,
    ) -> dict[str, jax.Array]:
        sc = jnp.zeros((worlds_u8.shape[0], worlds_u8.shape[1]), dtype=jnp.float32)
        _, metrics = infonce_loss_and_metrics(
            sc,
            world_valid=wv_u8 > 0,
            dup_neg_mask=detect_duplicate_negatives(worlds_u8),
            label_smoothing=0.0,
        )
        return metrics

    val_m = infonce_cli.evaluate_infonce_val(
        {}, val_ds, eval_jit=_eval_stub, val_mb=4, sharding=sharding
    )
    assert abs(float(val_m["val_dup_neg_frac"]) - expected_dup) < 1.0e-6
    assert float(val_m["val_active_roots"]) == float(g_act)


def test_infonce_wave24_mirror_mixed_ratio_and_uniform_persistent_opps() -> None:
    """Verify 1:1 mirror/mixed root ratio and uniform persistent per-lane N-opponent coverage."""
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    tiny_cfg = V72ModelConfig(preset="tiny", width=32, depth=1, heads=1, ff_dim=64)

    class _OverflowPool:
        def __init__(self, bc: int) -> None:
            self.bc = bc

        def reset_cohort(self, cohort: int, encode_priv: bool, skip_compact: bool) -> None:
            del cohort, encode_priv, skip_compact

        def pack_rollout_step_flat_3opp_u32(
            self, cohort: int, bucket_id: np.ndarray, b_h: int, b_o0: int, b_o1: int, b_o2: int
        ) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            del cohort, bucket_id, b_h, b_o0, b_o1, b_o2
            empty = np.zeros((0,), dtype=np.int32)
            return (
                np.zeros((1,), dtype=np.uint32),
                np.zeros((4,), dtype=np.int32),
                True,
                empty,
                empty,
                empty,
                empty,
            )

    class _StubMext:
        def flat_part4_slices(self, b_h: int, b_o0: int, b_o1: int, b_o2: int) -> dict[str, int]:
            del b_h, b_o0, b_o1, b_o2
            return {}

    def _make_stub_view(bc: int, actor_seat: np.ndarray) -> dict[str, Any]:
        tok = np.zeros((bc, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        tok[:, 0, 0] = np.arange(bc, dtype=np.uint16)
        return {
            "tok_pub_pad128_u16": tok,
            "events_u32": np.zeros((bc, MAX_EVENTS_V72), dtype=np.uint32),
            "event_lens": np.ones((bc,), dtype=np.int32),
            "desc_bk": np.zeros((bc, 32, 16), dtype=np.int8),
            "legal_counts": np.full((bc,), 2, dtype=np.int32),
            "actor_seat": actor_seat.astype(np.int32),
        }

    # 1. Mirror + mixed root collection ratio at mixed_table_frac=0.75 must be exact 25% / 75%.
    bc_mix = 16
    n_opps = 5
    opp_tags = [10 + i for i in range(n_opps)]
    runner_mix = infonce_cli._BeliefRolloutRunner(
        mext=_StubMext(),
        actor_cfg=tiny_cfg,
        hero_params_dev={},
        opp_cfgs=[tiny_cfg] * n_opps,
        opp_inf_list=opp_tags,
        rollout_ops={},
        batch_per_cohort=bc_mix,
        mixed_table_frac=0.75,
        temp_explore=0.0,
        temp_explore_frac=0.0,
        sharding=sharding,
        is_cpu=True,
    )
    assert runner_mix.n_mirror == 4 and runner_mix.n_mixed == 12

    def _stub_selfplay_jit(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any, Any]:
        del kwargs
        tok_u16 = args[1]
        b_sz = int(tok_u16.shape[0])
        lane_ids = tok_u16[:, 0, 0].astype(jnp.float32)
        b1 = jnp.broadcast_to(lane_ids[:, None, None], (b_sz, 4, 37))
        b2 = jnp.broadcast_to(lane_ids[:, None, None], (b_sz, 3, 34))
        return jnp.zeros((b_sz,), dtype=jnp.int32), b1, b2, args[6]

    def _stub_opp_full_jit(o_inf: Any, *args: Any) -> jax.Array:
        b_sz = int(args[0].shape[0])
        return jnp.full((b_sz,), int(o_inf), dtype=jnp.int32)

    runner_mix._selfplay_jit = _stub_selfplay_jit  # type: ignore[assignment]
    runner_mix._get_opp_full_jit = lambda _cfg: _stub_opp_full_jit  # type: ignore[assignment]

    pool_ovf = _OverflowPool(bc_mix)
    runner_mix.reset_cohort(pool_ovf, 0, advance_episode=False)
    key = jax.random.PRNGKey(2402)
    mirror_roots = 0
    mixed_roots = 0
    for tick in range(4):
        seat_t = (np.arange(bc_mix, dtype=np.int32) + tick) & 3
        chosen, h_gids, b1_h, b2_h, key = runner_mix.step_actions(
            pool_ovf, 0, _make_stub_view(bc_mix, seat_t), key, explore=False
        )
        # All 4 seats of every mirror lane must still be stepped by Hero (action == 0).
        assert np.all(chosen[~runner_mix.is_mixed_lane] == 0)
        # Collected Hero roots must strictly satisfy rel == 0 and align 1:1 with b1_h / b2_h.
        rel_h = (seat_t[h_gids] - runner_mix.hero_seat_mixed[h_gids]) & 3
        assert np.all(rel_h == 0)
        assert b1_h.shape == (h_gids.size, 4, 37) and b2_h.shape == (h_gids.size, 3, 34)
        assert np.array_equal(b1_h[:, 0, 0].astype(np.int32), h_gids)
        assert np.array_equal(b2_h[:, 0, 0].astype(np.int32), h_gids)
        mirror_roots += int(np.sum(~runner_mix.is_mixed_lane[h_gids]))
        mixed_roots += int(np.sum(runner_mix.is_mixed_lane[h_gids]))

    assert mirror_roots == 4 and mixed_roots == 12
    mixed_frac = mixed_roots / float(mirror_roots + mixed_roots)
    assert abs(mixed_frac - 0.75) < 1.0e-9, f"Expected 0.75 mixed frac, got {mixed_frac:.4f}"

    # 2. n_opps=5 with num_cohorts=1 (val): uniform 20% seat share + 100% per-lane persistence.
    bc_val = 20
    runner_val = infonce_cli._BeliefRolloutRunner(
        mext=_StubMext(),
        actor_cfg=tiny_cfg,
        hero_params_dev={},
        opp_cfgs=[tiny_cfg] * n_opps,
        opp_inf_list=opp_tags,
        rollout_ops={},
        batch_per_cohort=bc_val,
        mixed_table_frac=1.0,
        temp_explore=0.0,
        temp_explore_frac=0.0,
        sharding=sharding,
        is_cpu=True,
    )
    runner_val._selfplay_jit = _stub_selfplay_jit  # type: ignore[assignment]
    runner_val._get_opp_full_jit = lambda _cfg: _stub_opp_full_jit  # type: ignore[assignment]

    pool_val_ovf = _OverflowPool(bc_val)
    runner_val.reset_cohort(pool_val_ovf, 0, advance_episode=False)
    lane_seat_opps: dict[tuple[int, int], set[int]] = {}
    seat_opp_counts = np.zeros((3, n_opps), dtype=np.int64)
    for tick in range(200):
        seat_t = (np.arange(bc_val, dtype=np.int32) + tick) & 3
        chosen, h_gids, _, _, key = runner_val.step_actions(
            pool_val_ovf, 0, _make_stub_view(bc_val, seat_t), key, explore=False
        )
        rel_t = (seat_t - runner_val.hero_seat_mixed) & 3
        assert np.array_equal(h_gids, np.flatnonzero(rel_t == 0).astype(np.int32))
        for lane_i in range(bc_val):
            r = int(rel_t[lane_i])
            if r == 0:
                assert int(chosen[lane_i]) == 0
            else:
                opp_id = int(chosen[lane_i]) - 10
                assert 0 <= opp_id < n_opps
                lane_seat_opps.setdefault((lane_i, r), set()).add(opp_id)
                seat_opp_counts[r - 1, opp_id] += 1

    # Every (lane, opp_seat) must keep the exact same persistent opponent for all 200 ticks.
    assert len(lane_seat_opps) == bc_val * 3
    for lane_i in range(bc_val):
        triple = []
        for r in (1, 2, 3):
            seen = lane_seat_opps[(lane_i, r)]
            assert len(seen) == 1, f"Lane {lane_i} rel {r} swapped opponents mid-episode: {seen}"
            triple.append(next(iter(seen)))
        assert tuple(triple) == (
            (lane_i + 0) % n_opps,
            (lane_i + 1) % n_opps,
            (lane_i + 2) % n_opps,
        )
        assert len(set(triple)) == 3
    # Every opponent gets exact 20% share at each seat (4 lanes * 50 cycles = 200 turns/opp/seat).
    assert np.all(seat_opp_counts == 200), f"Non-uniform opp seat counts:\n{seat_opp_counts}"

    # 3. Verify real MahCuTpuPool flat-pack fast path (n_opps=5, chunked Pass 0 + Pass 1) matches
    #    full-view fallback bit-for-bit on chosen_local, hero_gids, b1_h, and b2_h.
    mext = _import_mahcu_tpu_ext()
    bc_real = 20
    real_pool = mext.MahCuTpuPool(
        _TABLES_DIR,
        batch_per_cohort=bc_real,
        num_cohorts=1,
        num_threads=2,
        seed=2403,
        privq_factorization_a=True,
        wire_version=WIRE_VERSION_V72,
    )
    real_pool.reset_cohort(0, True, True)
    ar_r = np.arange(bc_real, dtype=np.int32)
    for _ in range(10):
        v_s = real_pool.views(0)
        acts_s = np.ascontiguousarray(v_s["cand_action_id_bk"][ar_r, 0], dtype=np.int32)
        real_pool.step_and_encode(0, acts_s, encode_priv=False, auto_reset=True, skip_compact=True)

    cfg_sm = V72ModelConfig(preset="tiny", width=64, depth=1, heads=1, ff_dim=128)
    hero_p = init_model_params(cfg_sm, seed=2410)
    opp_infs_real = [
        infonce_cli.pack_eval_infer_params(init_model_params(cfg_sm, seed=2411 + i), cfg_sm)
        for i in range(n_opps)
    ]
    runner_fast = infonce_cli._BeliefRolloutRunner(
        mext=mext,
        actor_cfg=cfg_sm,
        hero_params_dev=hero_p,
        opp_cfgs=[cfg_sm] * n_opps,
        opp_inf_list=opp_infs_real,
        rollout_ops={},
        batch_per_cohort=bc_real,
        mixed_table_frac=0.75,
        temp_explore=0.0,
        temp_explore_frac=0.0,
        sharding=sharding,
        is_cpu=True,
    )
    assert runner_fast.n_mirror == 5 and runner_fast.n_mixed == 15
    v_real = real_pool.views(0)
    k_chk = jax.random.PRNGKey(2404)
    ch_fast, hg_fast, b1_fast, b2_fast, _ = runner_fast.step_actions(
        real_pool, 0, v_real, k_chk, explore=False, opp_rotation=0
    )
    ch_ovf, hg_ovf, b1_ovf, b2_ovf, _ = runner_fast.step_actions(
        _OverflowPool(bc_real), 0, v_real, k_chk, explore=False, opp_rotation=0
    )
    assert np.array_equal(ch_fast, ch_ovf), "Flat-pack fast path != fallback chosen_local"
    assert np.array_equal(hg_fast, hg_ovf), "Flat-pack fast path != fallback hero_gids"
    assert np.allclose(b1_fast, b1_ovf, atol=1.0e-5), "Flat-pack fast path != fallback b1_h"
    assert np.allclose(b2_fast, b2_ovf, atol=1.0e-5), "Flat-pack fast path != fallback b2_h"


def test_wave74b_lean109_duplicate_multiplicity_unbiasedness(
    tmp_path: Path | None = None,
) -> None:
    """Lean Theorem #109 analytical counterexample on {A, B} with p=q=(0.9, 0.1), K=2.

    Proves:
    - Default `exclude_dup_neg=False` has exact `dE[L]/dDelta|_{Delta=0} == 0.0` (unbiased!)
      for both standard InfoNCE and telescoping grouped InfoNCE.
    - Legacy `exclude_dup_neg=True` drops 730/1000 rows and exhibits exact nonzero bias
      `dE[L_row * 1_active]/dDelta|_{Delta=0} == -0.024` (`-4/45` conditioned on active rows).
    - `_finalize_root_chunk` retains roots where negatives match `w_true` (`valid_neg >= 1`).
    - `save_infonce_rescorer` stamps `"exclude_dup_neg": "false"` by default.
    """
    # Exact 1000-row discrete population for (H_0, H_1, H_2) ~ p x q x q with p = q = (0.9, 0.1).
    # State A = 1, state B = 0; logit s(A) = delta, s(B) = 0.0.
    outcomes = (
        ((1, 1, 1), 729),
        ((1, 1, 0), 81),
        ((1, 0, 1), 81),
        ((1, 0, 0), 9),
        ((0, 1, 1), 81),
        ((0, 1, 0), 9),
        ((0, 0, 1), 9),
        ((0, 0, 0), 1),
    )
    rows_is_a: list[tuple[int, int, int]] = []
    for triple, cnt in outcomes:
        rows_is_a.extend([triple] * cnt)
    assert len(rows_is_a) == 1000
    is_a_j = jnp.asarray(rows_is_a, dtype=jnp.float32)  # [1000, 3]
    dup_j = jnp.asarray(
        [[r[1] == r[0], r[2] == r[0]] for r in rows_is_a], dtype=jnp.bool_
    )  # [1000, 2]
    phys_j = jnp.zeros((1000, 3, 3, 4), dtype=jnp.uint32)
    # Give A and B distinct legal-Ron signatures so telescoping splits across both classes.
    phys_j = phys_j.at[:, :, 0, 1].set(is_a_j.astype(jnp.uint32))

    def _std_obj(
        delta: jax.Array, *, exclude_dup_neg: bool
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        loss, m = infonce_loss_and_metrics(
            is_a_j * delta,
            dup_neg_mask=dup_j,
            label_smoothing=0.0,
            exclude_dup_neg=exclude_dup_neg,
        )
        return loss * (m["active_rows"] / jnp.float32(1000.0)), m

    def _tele_obj(
        delta: jax.Array, *, exclude_dup_neg: bool
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        loss, m = infonce_cli.telescoping_grouped_infonce_loss_and_metrics(
            is_a_j * delta,
            phys_j,
            dup_neg_mask=dup_j,
            event_loss_weight=1.0,
            within_loss_weight=1.0,
            exclude_dup_neg=exclude_dup_neg,
        )
        return loss * (m["active_rows"] / jnp.float32(1000.0)), m

    for name, obj_fn in (("standard", _std_obj), ("telescoping", _tele_obj)):
        (_, m_def), grad_def = jax.value_and_grad(
            lambda d, fn=obj_fn: fn(d, exclude_dup_neg=False), has_aux=True
        )(jnp.float32(0.0))
        assert float(m_def["active_rows"]) == 1000.0, f"{name}: dropped rows under default"
        assert abs(float(m_def["dup_neg_frac"]) - 0.82) < 1.0e-6
        assert abs(float(grad_def)) < 1.0e-6, (
            f"{name} exclude_dup_neg=False must be unbiased (0.0), got {float(grad_def):.6e}"
        )

        (_, m_ex), grad_ex_uncond = jax.value_and_grad(
            lambda d, fn=obj_fn: fn(d, exclude_dup_neg=True), has_aux=True
        )(jnp.float32(0.0))
        assert float(m_ex["active_rows"]) == 270.0, (
            f"{name}: expected 270 active rows under exclude_dup_neg=True, "
            f"got {float(m_ex['active_rows'])}"
        )
        assert abs(float(grad_ex_uncond) - (-0.024)) < 1.0e-6, (
            f"{name} exclude_dup_neg=True expected bias -0.024, got {float(grad_ex_uncond):.6f}"
        )
        grad_ex_cond = float(grad_ex_uncond) / 0.270
        assert abs(grad_ex_cond - (-4.0 / 45.0)) < 1.0e-5

    # Verify `_finalize_root_chunk` never drops a root when all valid negatives match `w_true`.
    class _AllDupMext:
        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, np.ndarray]:
            n = len(sb_list)
            w = np.zeros((n, 1, 4, 37), dtype=np.uint8)
            w[:, 0, 0, 0] = 2
            return {"worlds_4x37": w, "world_valid": np.ones((n, 1), dtype=np.uint8)}

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], **kwargs: Any
        ) -> dict[str, np.ndarray]:
            n = len(sb_list)
            k = int(kwargs["K"])
            w = np.zeros((n, k, 4, 37), dtype=np.uint8)
            w[:, :, 0, 0] = 2  # 100% identical to w_true!
            return {"worlds_4x37": w, "world_valid": np.ones((n, k), dtype=np.uint8)}

    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    enc_u16, w_keep, wv_keep, _, _, _, _ = infonce_cli._finalize_root_chunk(
        mext=_AllDupMext(),
        sp=None,
        encode_chunk_jit=lambda _a, tok, _e, _l: jnp.zeros(
            (tok.shape[0], SEQ_LEN, 16), dtype=jnp.uint16
        ),
        frozen_actor_dev={},
        sharding=sharding,
        encode_chunk_size=4,
        tok_list=[np.zeros((SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16) for _ in range(3)],
        ev_list=[np.zeros((MAX_EVENTS_V72,), dtype=np.uint32) for _ in range(3)],
        el_list=[1, 1, 1],
        sb_list=[b"r0", b"r1", b"r2"],
        b1_list=[np.full((4, 37), 0.25, dtype=np.float32) for _ in range(3)],
        b2_list=[np.full((3, 34), 0.1, dtype=np.float32) for _ in range(3)],
        tf_list=[1, 1, 1],
        k_neg=3,
        defensive_temp=1.35,
        defensive_frac=0.0,
        b2_logit_bias=0.0,
        seed=7409,
    )
    assert enc_u16.shape[0] == 3 and w_keep.shape == (3, 4, 4, 37) and wv_keep.shape == (3, 4)

    # Verify checkpoint metadata stamps `exclude_dup_neg="false"` and `score_offset_mode`.
    cfg = InfoNCERescorerConfig(actor_width=32, width=32, depth=1, heads=2, ff_dim=64, dropout=0.2)
    params = init_infonce_rescorer_params(cfg, jax.random.PRNGKey(7409))

    def _check_meta(root: Path) -> None:
        p_def = root / "lean109_def.safetensors"
        save_infonce_rescorer(p_def, params, cfg)
        _, _, m_def_st = load_infonce_rescorer(p_def)
        assert m_def_st["exclude_dup_neg"] == "false"
        assert m_def_st["score_offset_mode"] == "none"

        p_mis = root / "lean109_mis.safetensors"
        save_infonce_rescorer(p_mis, params, cfg, score_offset_mode="log_w_mis_exact")
        _, _, m_mis_st = load_infonce_rescorer(p_mis)
        assert m_mis_st["exclude_dup_neg"] == "false"
        assert m_mis_st["score_offset_mode"] == "log_w_mis_exact"

    if tmp_path is not None:
        _check_meta(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _check_meta(Path(td))


def test_wave74b_lean111_defensive_mis_offset_and_k_ord_floor() -> None:
    """Verify Lean Theorem #111 P1-C (`k_ord` floor), P0-A (zero double-counting), & P0-B (`g_mask`)."""
    # 1. P1-C: resolve_defensive_mis_counts enforces K / k_ord <= 3/2 for all K >= 1 (incl. 191).
    assert infonce_cli.resolve_defensive_mis_counts(0) == (0, 0, 0)
    assert infonce_cli.resolve_defensive_mis_counts(191) == (128, 31, 32)
    assert 191.0 / 128.0 <= 1.5
    assert infonce_cli.resolve_defensive_mis_counts(192) == (128, 32, 32)
    assert infonce_cli.resolve_defensive_mis_counts(63) == (42, 10, 11)
    for k_w in range(1, 257):
        k_ord, k_ron, k_hv = infonce_cli.resolve_defensive_mis_counts(k_w)
        assert k_ord + k_ron + k_hv == k_w
        assert k_ord >= 1 and k_ron >= 0 and k_hv >= 0
        assert (float(k_w) / float(k_ord)) <= 1.5 + 1.0e-12, (
            f"k_worlds={k_w} violated K/k_ord <= 3/2: k_ord={k_ord}"
        )

    # 2. `resolve_score_offset_mode` metadata mapping.
    assert infonce_cli.resolve_score_offset_mode("defensive_mis", "scarcity_imh") == (
        "log_w_mis_exact"
    )
    assert infonce_cli.resolve_score_offset_mode("joint_dfa_lpl", "scarcity_seq") == (
        "log_w_base_exact"
    )
    assert infonce_cli.resolve_score_offset_mode("joint_dfa_lpl", "scarcity_imh") == "none"
    assert infonce_cli.resolve_score_offset_mode("legacy", "scarcity_seq") == "none"
    assert infonce_cli.resolve_score_offset_mode("constructive", "scarcity_seq") == "none"

    # 3. P0-A: Exact symmetric log_w_mis offset with large unnormalized log_Z (~+70) preserves
    #    pairwise differences without clipping and yields exact Bayes optimum g*(H) = log(p*/P_gamma).
    wt_lwm = np.array([72.5, 61.0], dtype=np.float64)
    neg_lwm = np.array([[72.5, 70.0, 74.25, -np.inf], [59.5, 63.0, 61.0, 58.0]], dtype=np.float64)
    wv_t = np.ones((2, 1), dtype=np.uint8)
    wv_n = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.uint8)
    sw_exact = {
        "w_true_log_w_mis_f64": wt_lwm,
        "w_true_valid_u8": np.array([1, 1], dtype=np.uint8),
        "log_w_mis_f64": neg_lwm,
    }
    off_mis = infonce_cli.compute_defensive_mis_symmetric_log_offset(
        sw_exact,
        wv_true=wv_t,
        wv_neg=wv_n,
        phys_true_u32=None,
        phys_neg_u32=None,
        genbutsu_3x34=np.zeros((2, 3, 34), dtype=np.uint8),
        shortlist_tile_faces_i32=None,
    )
    assert off_mis.shape == (2, 5) and off_mis.dtype == np.float32
    assert bool(np.all(np.isfinite(off_mis)))
    # Exact pairwise differences preserved despite +70 unnormalized offset (zero clipping!).
    for g in range(2):
        for k in range(4):
            if wv_n[g, k] == 1:
                got_diff = float(off_mis[g, 1 + k] - off_mis[g, 0])
                exp_diff = float(neg_lwm[g, k] - wt_lwm[g])
                assert abs(got_diff - exp_diff) < 1.0e-5, (
                    f"Row {g} neg {k} diff mismatch: {got_diff} vs {exp_diff}"
                )
            else:
                assert float(off_mis[g, 1 + k]) == 0.0
    assert float(off_mis[0, 1]) == float(off_mis[0, 0])  # exact match when H_k == H*

    # Analytical zero-double-counting proof on {A, B}:
    # P_gamma = (0.7, 0.3), r_0 = (0.5, 0.5), r_mix = (0.25, 0.75), p* = (0.8, 0.2), K = 1.
    # Unnormalized log_w_mis(H) = log(P_gamma(H) / r_mix(H)) + 70.0.
    p_gam = (0.7, 0.3)
    r_mix = (0.25, 0.75)
    lwm_a = math.log(p_gam[0] / r_mix[0]) + 70.0
    lwm_b = math.log(p_gam[1] / r_mix[1]) + 70.0
    pairs_2w = (((1, 1), 20), ((1, 0), 60), ((0, 1), 5), ((0, 0), 15))  # exact p* x r_mix * 100
    rows_2w = [p for p, c in pairs_2w for _ in range(c)]
    is_a_2w = jnp.asarray(rows_2w, dtype=jnp.float32)  # [100, 2]
    sw_2w = {
        "w_true_log_w_mis_f64": np.array(
            [lwm_a if r[0] == 1 else lwm_b for r in rows_2w], dtype=np.float64
        ),
        "w_true_valid_u8": np.ones((100,), dtype=np.uint8),
        "log_w_mis_f64": np.array(
            [[lwm_a if r[1] == 1 else lwm_b] for r in rows_2w], dtype=np.float64
        ),
    }
    off_2w = jnp.asarray(
        infonce_cli.compute_defensive_mis_symmetric_log_offset(
            sw_2w,
            wv_true=np.ones((100, 1), dtype=np.uint8),
            wv_neg=np.ones((100, 1), dtype=np.uint8),
            phys_true_u32=None,
            phys_neg_u32=None,
            genbutsu_3x34=np.zeros((100, 3, 34), dtype=np.uint8),
            shortlist_tile_faces_i32=None,
        ),
        dtype=jnp.float32,
    )
    delta_target = math.log((0.8 / 0.7) / (0.2 / 0.3))
    grad_at_target = float(
        jax.grad(
            lambda d: infonce_loss_and_metrics(
                is_a_2w * d, score_offset=off_2w, label_smoothing=0.0
            )[0]
        )(jnp.float32(delta_target))
    )
    assert abs(grad_at_target) < 1.0e-5, (
        f"Expected zero gradient at exact g*=log(p*/P_gamma) (delta={delta_target:.4f}), "
        f"got {grad_at_target:.6e}"
    )

    # 4. P0-A (`joint_dfa_lpl` + `scarcity_seq`): symmetric log_w_base offset + invalid row guard.
    sw_seq = {
        "w_true_log_w_base_f64": np.array([54.2, -np.inf], dtype=np.float64),
        "w_true_valid_u8": np.array([1, 0], dtype=np.uint8),
        "log_weight_f64": np.array([[52.0, 56.5], [50.0, 51.0]], dtype=np.float64),
    }
    off_seq = infonce_cli.compute_joint_dfa_seq_symmetric_log_offset(
        sw_seq,
        wv_true=np.ones((2, 1), dtype=np.uint8),
        wv_neg=np.ones((2, 2), dtype=np.uint8),
    )
    assert abs(float(off_seq[0, 1] - off_seq[0, 0]) - (52.0 - 54.2)) < 1.0e-5
    assert abs(float(off_seq[0, 2] - off_seq[0, 0]) - (56.5 - 54.2)) < 1.0e-5
    # Row 1 has w_true_valid_u8 == 0 -> must emit symmetric 0.0 on all candidates.
    assert np.array_equal(off_seq[1], np.zeros((3,), dtype=np.float32))

    # 5. P0-B: `eff_g_mask_u64` overrides raw genbutsu_3x34 in `_eval_defensive_mis_events_from_phys`
    #    and in the fallback path of `compute_defensive_mis_symmetric_log_offset`.
    phys_t = np.zeros((1, 1, 3, 4), dtype=np.uint32)
    phys_t[0, 0, 0, 0] = np.uint32(1 << 5)  # can_win on tile 5 only
    gb_raw = np.zeros((1, 3, 34), dtype=np.uint8)
    gb_raw[0, 0, 5] = 1  # raw public genbutsu contains tile 5
    sl_f = np.array([[5, -1, -1, -1]], dtype=np.int32)
    t_seat = np.array([0], dtype=np.int32)

    in_e_raw, _ = infonce_cli._eval_defensive_mis_events_from_phys(phys_t, gb_raw, sl_f, t_seat)
    assert bool(in_e_raw[0, 0]) is False  # tile 5 masked out by raw genbutsu
    in_e_eff, _ = infonce_cli._eval_defensive_mis_events_from_phys(
        phys_t, gb_raw, sl_f, t_seat, eff_g_mask_u64=np.array([0], dtype=np.uint64)
    )
    assert bool(in_e_eff[0, 0]) is True  # relaxed eff_g_mask=0 admits tile 5 identically to C++

    # Fallback path when `w_true_valid_u8 == [0]` uses `eff_g_mask_u64` and `lam_f64` symmetrically.
    lam = np.array([[0.7, 0.2, 0.1]], dtype=np.float64)
    p_e_val = 0.05
    p_v_val = 0.01
    exp_r_e = 0.7 + 0.2 / p_e_val
    exp_r_0 = 0.7
    sw_fb = {
        "w_true_log_w_mis_f64": np.array([-np.inf], dtype=np.float64),
        "w_true_valid_u8": np.array([0], dtype=np.uint8),
        "eff_g_mask_u64": np.array([0], dtype=np.uint64),
        "lam_f64": lam,
        "p_e_f64": np.array([p_e_val], dtype=np.float64),
        "p_v_f64": np.array([p_v_val], dtype=np.float64),
        "target_seat_i32": t_seat,
        "log_w_base_f64": np.array([[10.0, 12.0]], dtype=np.float64),
        "log_w_mis_f64": np.array(
            [[10.0 - math.log(exp_r_e), 12.0 - math.log(exp_r_0)]], dtype=np.float64
        ),
    }
    off_fb = infonce_cli.compute_defensive_mis_symmetric_log_offset(
        sw_fb,
        wv_true=np.ones((1, 1), dtype=np.uint8),
        wv_neg=np.ones((1, 2), dtype=np.uint8),
        phys_true_u32=phys_t,
        phys_neg_u32=None,
        genbutsu_3x34=gb_raw,
        shortlist_tile_faces_i32=sl_f,
    )
    assert abs(float(off_fb[0, 0]) - (-math.log(exp_r_e))) < 1.0e-5
    assert abs(float(off_fb[0, 1]) - (-math.log(exp_r_e))) < 1.0e-5
    assert abs(float(off_fb[0, 2]) - (-math.log(exp_r_0))) < 1.0e-5

    # 6. Verify `sample_worlds_batch_b1b2_with_info` passes `w_true_u8` and falls back on old mocks.
    seen_calls: list[tuple[str, bool, tuple[int, ...] | None]] = []

    class _Wave74AMock:
        def sample_defensive_mis_worlds_batch(
            self, _sp: Any, sb: list[bytes], *_args: Any, **kw: Any
        ) -> dict[str, Any]:
            wt = kw.get("w_true_u8")
            seen_calls.append(("mis", wt is not None, None if wt is None else tuple(wt.shape)))
            g, k = len(sb), kw["k_ordinary"] + kw["k_marked_ron"] + kw["k_marked_hv"]
            return {
                "worlds_4x37": np.zeros((g, k, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, k), dtype=np.uint8),
                "log_w_mis_f64": np.zeros((g, k), dtype=np.float64),
                "w_true_log_w_mis_f64": np.zeros((g,), dtype=np.float64),
                "w_true_valid_u8": np.ones((g,), dtype=np.uint8),
            }

        def sample_joint_dfa_worlds_batch(
            self, _sp: Any, sb: list[bytes], *_args: Any, **kw: Any
        ) -> dict[str, Any]:
            wt = kw.get("w_true_u8")
            seen_calls.append((kw["mode"], wt is not None, None if wt is None else tuple(wt.shape)))
            g, k = len(sb), int(kw["K"])
            return {
                "worlds_4x37": np.zeros((g, k, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, k), dtype=np.uint8),
                "log_weight_f64": np.zeros((g, k), dtype=np.float64),
                "w_true_log_w_base_f64": np.zeros((g,), dtype=np.float64),
                "w_true_valid_u8": np.ones((g,), dtype=np.uint8),
            }

    class _LegacyNoWTrueMock:
        def sample_defensive_mis_worlds_batch(
            self,
            _sp: Any,
            sb: list[bytes],
            _b1: Any,
            _b2: Any,
            _sl: Any,
            *,
            k_ordinary: int,
            k_marked_ron: int,
            k_marked_hv: int,
            seed: int,
            genbutsu_3x34: Any,
            b2_logit_bias: float,
            b2_is_nwm: bool,
            alpha_bag: float,
            alpha_tenpai: float,
            beta_bag_34: Any,
            beta_tenpai_34: Any,
            use_a2_mixture: bool,
            scarcity_delta: float,
            non_riichi_genbutsu: bool,
        ) -> dict[str, Any]:
            del seed, genbutsu_3x34, b2_logit_bias, b2_is_nwm, alpha_bag, alpha_tenpai
            del beta_bag_34, beta_tenpai_34, use_a2_mixture, scarcity_delta, non_riichi_genbutsu
            g, k = len(sb), k_ordinary + k_marked_ron + k_marked_hv
            return {
                "worlds_4x37": np.zeros((g, k, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, k), dtype=np.uint8),
            }

    b1_m = np.full((2, 4, 37), 0.25, dtype=np.float32)
    b2_m = np.full((2, 3, 34), 0.1, dtype=np.float32)
    gb_m = np.zeros((2, 3, 34), dtype=np.uint8)
    wt_m = np.zeros((2, 1, 4, 37), dtype=np.uint8)

    _, _, info_mis = infonce_cli.sample_worlds_batch_b1b2_with_info(
        _Wave74AMock(),
        None,
        [b"a", b"b"],
        b1_probs=b1_m,
        b2_wait_probs=b2_m,
        genbutsu_3x34=gb_m,
        k_worlds=6,
        seed=1,
        defensive_temp=1.35,
        defensive_count=0,
        b2_logit_bias=0.0,
        proposal_mode="defensive_mis",
        w_true_u8=wt_m,
    )
    assert info_mis is not None
    _, _, info_seq = infonce_cli.sample_worlds_batch_b1b2_with_info(
        _Wave74AMock(),
        None,
        [b"a", b"b"],
        b1_probs=b1_m,
        b2_wait_probs=b2_m,
        genbutsu_3x34=gb_m,
        k_worlds=6,
        seed=2,
        defensive_temp=1.35,
        defensive_count=0,
        b2_logit_bias=0.0,
        proposal_mode="joint_dfa_lpl",
        joint_dfa_mode="scarcity_seq",
        w_true_u8=wt_m,
    )
    assert info_seq is not None
    _, _, info_imh = infonce_cli.sample_worlds_batch_b1b2_with_info(
        _Wave74AMock(),
        None,
        [b"a", b"b"],
        b1_probs=b1_m,
        b2_wait_probs=b2_m,
        genbutsu_3x34=gb_m,
        k_worlds=6,
        seed=3,
        defensive_temp=1.35,
        defensive_count=0,
        b2_logit_bias=0.0,
        proposal_mode="joint_dfa_lpl",
        joint_dfa_mode="scarcity_imh",
        w_true_u8=wt_m,
    )
    assert info_imh is None
    assert seen_calls == [
        ("mis", True, (2, 4, 37)),
        ("scarcity_seq", True, (2, 4, 37)),
        ("scarcity_imh", False, None),
    ]
    w_leg_mis, wv_leg_mis, _ = infonce_cli.sample_worlds_batch_b1b2_with_info(
        _LegacyNoWTrueMock(),
        None,
        [b"a", b"b"],
        b1_probs=b1_m,
        b2_wait_probs=b2_m,
        genbutsu_3x34=gb_m,
        k_worlds=6,
        seed=4,
        defensive_temp=1.35,
        defensive_count=0,
        b2_logit_bias=0.0,
        proposal_mode="defensive_mis",
        w_true_u8=wt_m,
    )
    assert w_leg_mis.shape == (2, 6, 4, 37) and wv_leg_mis.shape == (2, 6)


def test_wave74b_lean110_clamping_nan_safety_and_unconditional_metrics() -> None:
    """Verify Lean Theorem #110 P2 clamping, NaN-safe inactive row gradients, & (1,1) metrics."""
    rng = np.random.default_rng(7410)

    # 1. Clamp: same-signature candidates across extreme logits never emit negative loss_event.
    sc_same = jnp.asarray(
        [
            [12.34567, 12.34567, 12.34567, -30.0, 0.0, 12.34567],
            [-5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
            [0.0, -100.0, -100.0, -100.0, -100.0, -100.0],
        ],
        dtype=jnp.float32,
    )
    phys_same = jnp.zeros((3, 6, 3, 4), dtype=jnp.uint32)  # all sig_id == 0
    loss_s, m_s = infonce_cli.telescoping_grouped_infonce_loss_and_metrics(
        sc_same, phys_same, event_loss_weight=1.0, within_loss_weight=1.0
    )
    assert float(m_s["loss_event"]) >= 0.0 and float(m_s["loss_event"]) < 1.0e-6
    assert float(m_s["loss_within"]) >= 0.0
    assert abs(float(loss_s) - float(m_s["nce_loss"])) < 1.0e-6

    # 2. NaN-safety on inactive rows (both scores=NaN and score_offset=-inf/NaN).
    sc_clean = jnp.asarray(rng.normal(0.0, 1.0, size=(3, 5)), dtype=jnp.float32)
    off_clean = jnp.asarray(rng.normal(0.0, 0.5, size=(3, 5)), dtype=jnp.float32)
    wv_clean = jnp.ones((3, 5), dtype=jnp.bool_)
    phys_clean = jnp.zeros((3, 5, 3, 4), dtype=jnp.uint32)
    phys_clean = phys_clean.at[:, :2, 0, 1].set(jnp.uint32(1))

    sc_nan = jnp.concatenate([sc_clean, jnp.full((1, 5), jnp.nan, dtype=jnp.float32)], axis=0)
    off_nan = jnp.concatenate(
        [off_clean, jnp.asarray([[-jnp.inf, jnp.nan, jnp.inf, 0.0, jnp.nan]], dtype=jnp.float32)],
        axis=0,
    )
    wv_nan = jnp.concatenate([wv_clean, jnp.zeros((1, 5), dtype=jnp.bool_)], axis=0)
    phys_nan = jnp.concatenate([phys_clean, jnp.zeros((1, 5, 3, 4), dtype=jnp.uint32)], axis=0)

    # Telescoping loss & grad check.
    (l_c_t, m_c_t), g_c_t = jax.value_and_grad(
        lambda s: infonce_cli.telescoping_grouped_infonce_loss_and_metrics(
            s, phys_clean, score_offset=off_clean, world_valid=wv_clean
        ),
        has_aux=True,
    )(sc_clean)
    (l_n_t, m_n_t), g_n_t = jax.value_and_grad(
        lambda s: infonce_cli.telescoping_grouped_infonce_loss_and_metrics(
            s, phys_nan, score_offset=off_nan, world_valid=wv_nan
        ),
        has_aux=True,
    )(sc_nan)
    assert math.isfinite(float(l_n_t)) and bool(jnp.all(jnp.isfinite(g_n_t)))
    assert abs(float(l_n_t) - float(l_c_t)) < 1.0e-6
    assert np.allclose(np.asarray(g_n_t[:3]), np.asarray(g_c_t), atol=1.0e-6)
    assert np.array_equal(np.asarray(g_n_t[3]), np.zeros((5,), dtype=np.float32))
    for k in ("nce_loss", "loss_event", "loss_within", "grouped_loss", "score_std"):
        assert math.isfinite(float(m_n_t[k]))
        assert abs(float(m_n_t[k]) - float(m_c_t[k])) < 1.0e-6

    # Standard InfoNCE loss & grad check.
    (l_c_s, _), g_c_s = jax.value_and_grad(
        lambda s: infonce_loss_and_metrics(
            s, score_offset=off_clean, world_valid=wv_clean, label_smoothing=0.0
        ),
        has_aux=True,
    )(sc_clean)
    (l_n_s, m_n_s), g_n_s = jax.value_and_grad(
        lambda s: infonce_loss_and_metrics(
            s, score_offset=off_nan, world_valid=wv_nan, label_smoothing=0.0
        ),
        has_aux=True,
    )(sc_nan)
    assert math.isfinite(float(l_n_s)) and bool(jnp.all(jnp.isfinite(g_n_s)))
    assert abs(float(l_n_s) - float(l_c_s)) < 1.0e-6
    assert np.allclose(np.asarray(g_n_s[:3]), np.asarray(g_c_s), atol=1.0e-6)
    assert np.array_equal(np.asarray(g_n_s[3]), np.zeros((5,), dtype=np.float32))
    assert math.isfinite(float(m_n_s["score_std"]))

    # 3. Exact telescoping identity at (1.0, 1.0): loss_event + loss_within == nce_loss.
    assert float(m_c_t["loss_event"]) > 0.0 and float(m_c_t["loss_within"]) > 0.0
    assert abs(float(m_c_t["loss_event"]) + float(m_c_t["loss_within"]) - float(l_c_s)) < 1.0e-6
    assert abs(float(l_c_t) - float(l_c_s)) < 1.0e-6


def test_wave82b_lean107_108_besag_clifford_slot0_unbiasedness_and_wiring() -> None:
    """Exact Theorem #107/#108/#109 proof on {A, B, C} + Besag-Clifford IMH trainer wiring."""
    # 1. Exact analytical Theorem #107/#108/#109 proof on finite state space {A=0, B=1, C=2}:
    #    deliberately slow-mixing reversible IMH kernel K (zero burn-in, alpha = 0.247 ~ 0.25)
    #    targeting pi = (0.6, 0.3, 0.1) under true posterior p* = (0.2, 0.3, 0.5) with K_neg = 2.
    pi = np.array([0.6, 0.3, 0.1], dtype=np.float64)
    p_star = np.array([0.2, 0.3, 0.5], dtype=np.float64)
    q_prop = np.array([0.03, 0.27, 0.70], dtype=np.float64)
    k_mat = np.zeros((3, 3), dtype=np.float64)
    acc_mat = np.ones((3, 3), dtype=np.float64)
    for x in range(3):
        off_sum = 0.0
        for y in range(3):
            if y == x:
                continue
            a_xy = min(1.0, (pi[y] * q_prop[x]) / (pi[x] * q_prop[y]))
            acc_mat[x, y] = a_xy
            k_mat[x, y] = q_prop[y] * a_xy
            off_sum += k_mat[x, y]
        k_mat[x, x] = 1.0 - off_sum

    assert np.allclose(np.sum(k_mat, axis=1), 1.0, atol=1.0e-15)
    # Exact detailed balance: pi(x) K(x, y) == pi(y) K(y, x).
    flow = pi[:, None] * k_mat
    assert float(np.max(np.abs(flow - flow.T))) < 1.0e-15
    alpha_stat = float(np.sum(pi[:, None] * q_prop[None, :] * acc_mat))
    assert 0.20 <= alpha_stat <= 0.30, f"Expected slow-mixing alpha ~ 0.25, got {alpha_stat:.4f}"
    assert float(np.min(np.diag(k_mat))) >= 0.70

    # Enumerate ALL 3 * 3^3 = 81 exact (J, X_0, X_1, X_2) reversible-path outcomes (H* = X_J).
    ratios = p_star / pi
    y_rows: list[tuple[int, int, int]] = []
    path_probs_list: list[float] = []
    joint_by_path = np.zeros((3, 3, 3, 3), dtype=np.float64)  # [x0, x1, x2, j]
    for x0 in range(3):
        for x1 in range(3):
            for x2 in range(3):
                path = (x0, x1, x2)
                for j_pos in range(3):
                    h_true = path[j_pos]
                    prob = (1.0 / 3.0) * p_star[h_true]
                    # Backward steps from j_pos down to 0 via time-reversed kernel K (= K).
                    for t in range(j_pos - 1, -1, -1):
                        prob *= k_mat[path[t + 1], path[t]]
                    # Forward steps from j_pos up to 2 via K.
                    for t in range(j_pos + 1, 3):
                        prob *= k_mat[path[t - 1], path[t]]
                    joint_by_path[x0, x1, x2, j_pos] = prob
                    # Permute X_J = H* to slot 0 and remaining path states to slots 1..2.
                    others = [path[m] for m in range(3) if m != j_pos]
                    y_rows.append((h_true, others[0], others[1]))
                    path_probs_list.append(prob)

    path_probs_f64 = np.asarray(path_probs_list, dtype=np.float64)
    assert abs(float(np.sum(path_probs_f64)) - 1.0) < 1.0e-12

    # Direct Theorem #107 check: P(J = j | X = (x0, x1, x2)) == r(x_j) / sum_m r(x_m).
    for x0 in range(3):
        for x1 in range(3):
            for x2 in range(3):
                p_vec = joint_by_path[x0, x1, x2]
                p_tot = float(np.sum(p_vec))
                assert p_tot > 0.0
                r_vec = np.array([ratios[x0], ratios[x1], ratios[x2]], dtype=np.float64)
                assert np.allclose(p_vec / p_tot, r_vec / float(np.sum(r_vec)), atol=1.0e-13)

    y_states_j = jnp.asarray(y_rows, dtype=jnp.int32)  # [81, 3]
    path_probs_j = jnp.asarray(path_probs_f64, dtype=jnp.float32)  # [81]
    worlds_np = np.zeros((81, 3, 4, 37), dtype=np.uint8)
    worlds_np[:, :, 0, 0] = np.asarray(y_rows, dtype=np.uint8)
    dup_j = detect_duplicate_negatives(jnp.asarray(worlds_np, dtype=jnp.uint8))  # [81, 2]
    # Assign legal-Ron signature z(A)=1, z(B)=1, z(C)=0 so telescoping spans both event & within.
    phys_np = np.zeros((81, 3, 3, 4), dtype=np.uint32)
    phys_np[:, :, 0, 1] = (np.asarray(y_rows, dtype=np.int32) < 2).astype(np.uint32)
    phys_j = jnp.asarray(phys_np, dtype=jnp.uint32)

    g_star = jnp.asarray(np.log(ratios), dtype=jnp.float32)

    def _slot0_expected_loss(
        g_vec: jax.Array,
        *,
        use_telescoping: bool,
        event_w: float = 1.0,
        within_w: float = 1.0,
        exclude_dup_neg: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        sc_all = g_vec[y_states_j]  # [81, 3]
        if use_telescoping:

            def _one_tele(
                sc_r: jax.Array, ph_r: jax.Array, dup_r: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                l_i, m_i = infonce_cli.telescoping_grouped_infonce_loss_and_metrics(
                    sc_r[None, :],
                    ph_r[None, :, :, :],
                    dup_neg_mask=dup_r[None, :],
                    event_loss_weight=event_w,
                    within_loss_weight=within_w,
                    label_smoothing=0.0,
                    exclude_dup_neg=exclude_dup_neg,
                )
                return l_i, m_i["active_rows"]

            losses_81, act_81 = jax.vmap(_one_tele)(sc_all, phys_j, dup_j)
        else:

            def _one_std(sc_r: jax.Array, dup_r: jax.Array) -> tuple[jax.Array, jax.Array]:
                l_i, m_i = infonce_loss_and_metrics(
                    sc_r[None, :],
                    dup_neg_mask=dup_r[None, :],
                    label_smoothing=0.0,
                    exclude_dup_neg=exclude_dup_neg,
                )
                return l_i, m_i["active_rows"]

            losses_81, act_81 = jax.vmap(_one_std)(sc_all, dup_j)

        active_mass = jnp.sum(path_probs_j * act_81)
        cond_loss = jnp.sum(path_probs_j * losses_81) / jnp.maximum(
            active_mass, jnp.float32(1.0e-30)
        )
        return cond_loss, active_mass

    for label, use_tele, ev_w, wi_w in (
        ("standard", False, 1.0, 1.0),
        ("telescoping_1_1", True, 1.0, 1.0),
        ("telescoping_2_0.5", True, 2.0, 0.5),
    ):
        (_, act_def), grad_def = jax.value_and_grad(
            lambda g, ut=use_tele, ew=ev_w, ww=wi_w: _slot0_expected_loss(
                g, use_telescoping=ut, event_w=ew, within_w=ww, exclude_dup_neg=False
            ),
            has_aux=True,
        )(g_star)
        max_g_def = float(jnp.max(jnp.abs(grad_def)))
        assert abs(float(act_def) - 1.0) < 1.0e-6
        assert max_g_def < 1.0e-6, (
            f"{label}: Besag-Clifford slot-0 with exclude_dup_neg=False must be unbiased at g*, "
            f"got max|grad|={max_g_def:.3e} ({np.asarray(grad_def).tolist()})"
        )

        (_, act_ex), grad_ex = jax.value_and_grad(
            lambda g, ut=use_tele, ew=ev_w, ww=wi_w: _slot0_expected_loss(
                g, use_telescoping=ut, event_w=ew, within_w=ww, exclude_dup_neg=True
            ),
            has_aux=True,
        )(g_star)
        max_g_ex = float(jnp.max(jnp.abs(grad_ex)))
        assert float(act_ex) < 0.5, f"{label}: expected heavy dup drop under exclude_dup_neg=True"
        assert max_g_ex > 1.0e-2, (
            f"{label}: expected strong bias (> 1e-2) under exclude_dup_neg=True, "
            f"got max|grad|={max_g_ex:.3e}"
        )

    # 2. Metadata & CLI parser wiring.
    assert infonce_cli.resolve_score_offset_mode("joint_dfa_lpl", "besag_clifford_imh") == "none"
    parsed_bc = infonce_cli.build_arg_parser().parse_args(
        [
            "--actor-ckpt",
            "dummy_actor.safetensors",
            "--out-ckpt",
            "dummy_out.safetensors",
            "--proposal-mode",
            "joint_dfa_lpl",
            "--joint-dfa-mode",
            "besag_clifford_imh",
        ]
    )
    assert parsed_bc.proposal_mode == "joint_dfa_lpl"
    assert parsed_bc.joint_dfa_mode == "besag_clifford_imh"
    assert float(parsed_bc.label_smoothing) == 0.0

    # Nonzero label smoothing must be rejected under besag_clifford_imh.
    with tempfile.TemporaryDirectory() as td:
        ls_args = infonce_cli.build_arg_parser().parse_args(
            [
                "--actor-ckpt",
                str(Path(td) / "actor.safetensors"),
                "--out-ckpt",
                str(Path(td) / "out.safetensors"),
                "--proposal-mode",
                "joint_dfa_lpl",
                "--joint-dfa-mode",
                "besag_clifford_imh",
                "--label-smoothing",
                "0.02",
            ]
        )
        tiny_cfg_bc = V72ModelConfig(preset="tiny", width=64, depth=1, heads=1, ff_dim=128)
        with (
            mock.patch.object(infonce_cli, "load_safetensors_metadata", return_value={}),
            mock.patch.object(infonce_cli, "_import_mahcu_tpu_ext", return_value=object()),
            mock.patch.object(infonce_cli, "resolve_model_cfg_from_ckpt", return_value=tiny_cfg_bc),
            mock.patch.object(infonce_cli, "load_safetensors_params", return_value={}),
            mock.patch.object(infonce_cli, "_make_rollout_packer", return_value=lambda p: p),
            mock.patch.object(infonce_cli, "_pack_model_for_rollout", return_value={}),
        ):
            _assert_raises(
                ValueError,
                "--label-smoothing == 0.0",
                lambda: infonce_cli.run_infonce_training(ls_args),
            )

    # 3. `sample_worlds_batch_b1b2_with_info` forwards `w_true_u8` and returns `sw`.
    seen_bc: list[tuple[str, tuple[int, ...] | None, bool]] = []

    class _BcImhMock:
        def __init__(self, wt_valid: np.ndarray) -> None:
            self.wt_valid = wt_valid

        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, np.ndarray]:
            n = len(sb_list)
            w = np.zeros((n, 1, 4, 37), dtype=np.uint8)
            for i in range(n):
                w[i, 0, 0, 0] = np.uint8(i + 1)
            return {"worlds_4x37": w, "world_valid": np.ones((n, 1), dtype=np.uint8)}

        def sample_joint_dfa_worlds_batch(
            self, _sp: Any, sb: list[bytes], *_args: Any, **kw: Any
        ) -> dict[str, Any]:
            wt = kw.get("w_true_u8")
            wt_shape = None if wt is None else tuple(int(d) for d in wt.shape)
            wt_ok = wt is not None and np.asarray(wt).dtype == np.uint8
            seen_bc.append((str(kw["mode"]), wt_shape, wt_ok))
            g, k = len(sb), int(kw["K"])
            w_neg = np.zeros((g, k, 4, 37), dtype=np.uint8)
            w_neg[:, :, 0, 1] = 1
            return {
                "worlds_4x37": w_neg,
                "world_valid": np.ones((g, k), dtype=np.uint8),
                "log_weight_f64": np.zeros((g, k), dtype=np.float64),
                "w_true_log_w_base_f64": np.zeros((g,), dtype=np.float64),
                "w_true_valid_u8": self.wt_valid.astype(np.uint8, copy=True),
            }

    b1_bc = np.full((2, 4, 37), 0.25, dtype=np.float32)
    b2_bc = np.full((2, 3, 34), 0.1, dtype=np.float32)
    gb_bc = np.zeros((2, 3, 34), dtype=np.uint8)
    wt_bc = np.zeros((2, 1, 4, 37), dtype=np.uint8)
    wt_bc[0, 0, 0, 0] = 1
    wt_bc[1, 0, 0, 0] = 2

    w_out, wv_out, info_bc = infonce_cli.sample_worlds_batch_b1b2_with_info(
        _BcImhMock(np.array([1, 0], dtype=np.uint8)),
        None,
        [b"s0", b"s1"],
        b1_probs=b1_bc,
        b2_wait_probs=b2_bc,
        genbutsu_3x34=gb_bc,
        k_worlds=4,
        seed=8201,
        defensive_temp=1.35,
        defensive_count=0,
        b2_logit_bias=0.0,
        proposal_mode="joint_dfa_lpl",
        joint_dfa_mode="besag_clifford_imh",
        w_true_u8=wt_bc,
    )
    assert w_out.shape == (2, 4, 4, 37) and wv_out.shape == (2, 4)
    assert info_bc is not None
    assert np.array_equal(info_bc["w_true_valid_u8"], np.array([1, 0], dtype=np.uint8))
    assert seen_bc == [("besag_clifford_imh", (2, 4, 37), True)]

    # 4. `_finalize_root_chunk` drops roots with `w_true_valid_u8 == 0` and keeps `== 1`.
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    seen_bc.clear()
    enc_k, w_k, wv_k, tf_k, phys_k, off_k, sl_k = infonce_cli._finalize_root_chunk(
        mext=_BcImhMock(np.array([1, 0, 1, 0], dtype=np.uint8)),
        sp=None,
        encode_chunk_jit=lambda _a, tok, _e, _l: jnp.broadcast_to(
            tok[:, :, :1], (tok.shape[0], SEQ_LEN, 16)
        ),
        frozen_actor_dev={},
        sharding=sharding,
        encode_chunk_size=4,
        tok_list=[np.full((SEQ_LEN, PUBLIC_WIRE_WIDTH), i + 1, dtype=np.uint16) for i in range(4)],
        ev_list=[np.zeros((MAX_EVENTS_V72,), dtype=np.uint32) for _ in range(4)],
        el_list=[1, 1, 1, 1],
        sb_list=[b"r0", b"r1", b"r2", b"r3"],
        b1_list=[np.full((4, 37), 0.25, dtype=np.float32) for _ in range(4)],
        b2_list=[np.full((3, 34), 0.1, dtype=np.float32) for _ in range(4)],
        tf_list=[10, 20, 30, 40],
        k_neg=3,
        defensive_temp=1.35,
        defensive_frac=0.0,
        b2_logit_bias=0.0,
        seed=8202,
        proposal_mode="joint_dfa_lpl",
        joint_dfa_mode="besag_clifford_imh",
    )
    assert seen_bc == [("besag_clifford_imh", (4, 4, 37), True)]
    assert enc_k.shape == (2, SEQ_LEN, 16)
    assert w_k.shape == (2, 4, 4, 37) and wv_k.shape == (2, 4)
    assert tf_k.tolist() == [10, 30]
    assert w_k[:, 0, 0, 0].tolist() == [1, 3]
    assert enc_k[:, 0, 0].tolist() == [1, 3]
    assert phys_k is None and off_k is None and sl_k is None

    # All-infeasible chunk (`w_true_valid_u8 == [0, 0]`) must return empty arrays cleanly.
    enc_e, w_e, wv_e, tf_e, phys_e, off_e, sl_e = infonce_cli._finalize_root_chunk(
        mext=_BcImhMock(np.array([0, 0], dtype=np.uint8)),
        sp=None,
        encode_chunk_jit=lambda _a, tok, _e, _l: jnp.zeros(
            (tok.shape[0], SEQ_LEN, 16), dtype=jnp.uint16
        ),
        frozen_actor_dev={},
        sharding=sharding,
        encode_chunk_size=4,
        tok_list=[np.zeros((SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16) for _ in range(2)],
        ev_list=[np.zeros((MAX_EVENTS_V72,), dtype=np.uint32) for _ in range(2)],
        el_list=[1, 1],
        sb_list=[b"x0", b"x1"],
        b1_list=[np.full((4, 37), 0.25, dtype=np.float32) for _ in range(2)],
        b2_list=[np.full((3, 34), 0.1, dtype=np.float32) for _ in range(2)],
        tf_list=[1, 2],
        k_neg=3,
        defensive_temp=1.35,
        defensive_frac=0.0,
        b2_logit_bias=0.0,
        seed=8203,
        proposal_mode="joint_dfa_lpl",
        joint_dfa_mode="besag_clifford_imh",
    )
    assert enc_e.shape[0] == 0 and w_e.shape == (0, 4, 4, 37) and wv_e.shape == (0, 4)
    assert tf_e.shape == (0,) and phys_e is None and off_e is None and sl_e is None


def test_wave84a_neal_truth_slot_conditional_ensemble_and_warning_fix() -> None:
    """Verify Report #7 §2.3 bias, §3.2 Neal Truth-Slot exactness, & zero -inf RuntimeWarning."""
    # 1. Exact Report #7 §2.3 binary counterexample: p*(E) = r_0(E) = 0.5, k_0 = 1, k_1 = 1.
    #    r_mix(E) = 0.75, r_mix(E^c) = 0.25 => offset diff log(r_0/r_mix) = log(1/3).
    #    At true residual delta = 0 (r = 1/3), fixed-quota expected gradient is exact -1/70,
    #    and the MLE is r* = (sqrt(3) - 1) / 2 -> implied p_hat(E) ~ 52.337% != 50%.
    log_off_diff_fq = math.log((0.5 / 0.75) / (0.5 / 0.25))  # log(1/3)
    fq_outcomes = ((0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1))

    def _fixed_quota_expected_grad(delta: float) -> float:
        r = math.exp(delta + log_off_diff_fq)
        exp_pi_e = 0.0
        exp_true_e = 0.0
        for x0, x1, x2 in fq_outcomes:
            n_e = x0 + x1 + x2
            n_0 = 3 - n_e
            exp_pi_e += 0.25 * ((n_e * r) / (n_0 + n_e * r))
            exp_true_e += 0.25 * float(x0)
        return exp_pi_e - exp_true_e

    grad_fq_true = _fixed_quota_expected_grad(0.0)
    assert abs(grad_fq_true - (-1.0 / 70.0)) < 1.0e-12, (
        f"Expected fixed-quota gradient -1/70, got {grad_fq_true:.15f}"
    )
    r_star_fq = (math.sqrt(3.0) - 1.0) / 2.0
    delta_star_fq = math.log(r_star_fq) - log_off_diff_fq
    assert abs(_fixed_quota_expected_grad(delta_star_fq)) < 1.0e-12
    p_hat_fq = (0.5 * math.exp(delta_star_fq)) / (0.5 * math.exp(delta_star_fq) + 0.5)
    assert abs(p_hat_fq - ((3.0 * r_star_fq) / (3.0 * r_star_fq + 1.0))) < 1.0e-12
    assert 0.5233 < p_hat_fq < 0.5235, f"Expected biased MLE ~52.34%, got {p_hat_fq:.6f}"

    # 2a. Exact enumeration over ALL (x*, b*, j*, X_{-j*}) for binary truth-slot ensembles:
    #     both 3-slot (k_0=2, k_1=1) and 2-slot (k_0=1, k_1=1), symmetric and asymmetric.
    for k0_bin, k1_bin, p_star_e, r0_e, p_gam_e in (
        (2, 1, 0.5, 0.5, 0.5),
        (1, 1, 0.5, 0.5, 0.5),
        (2, 1, 0.35, 0.5, 0.62),
        (1, 1, 0.72, 0.28, 0.41),
    ):
        n_bin = k0_bin + k1_bin
        lam0_b = float(k0_bin) / float(n_bin)
        lam1_b = float(k1_bin) / float(n_bin)
        r_branch = (
            (1.0 - r0_e, r0_e),  # branch 0: r_0
            (0.0, 1.0),  # branch 1: r_1 = 1_E / p_e
        )
        r_mix_b = (lam0_b * (1.0 - r0_e), lam0_b * r0_e + lam1_b * 1.0)
        p_star_b = (1.0 - p_star_e, p_star_e)
        p_gam_b = (1.0 - p_gam_e, p_gam_e)
        log_w_mis_b = (
            math.log(p_gam_b[0] / r_mix_b[0]),
            math.log(p_gam_b[1] / r_mix_b[1]),
        )
        delta_true_b = math.log((p_star_b[1] / p_gam_b[1]) / (p_star_b[0] / p_gam_b[0]))
        slot_branches_b = tuple([0] * k0_bin + [1] * k1_bin)

        ke_arr = np.array([[k0_bin, k1_bin, 0], [k0_bin, k1_bin, 0]], dtype=np.int64)
        resp_bin = infonce_cli.compute_truth_slot_branch_responsibilities(
            ke_arr,
            np.array([r0_e, r0_e], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([False, True], dtype=np.bool_),
            np.array([False, False], dtype=np.bool_),
        )

        # Enumerate all (x*, b*, j*, X_{-j*}) tuples in float64.
        grad_ts_b = 0.0
        tot_prob_b = 0.0
        for x_star in (0, 1):
            px = p_star_b[x_star]
            for b_star in (0, 1):
                pb = float(resp_bin[x_star, b_star])
                if pb <= 0.0:
                    continue
                slots_in_b = [j for j, sb in enumerate(slot_branches_b) if sb == b_star]
                pj_given_b = 1.0 / float(len(slots_in_b))
                for j_star in slots_in_b:
                    rem_branches = [slot_branches_b[j] for j in range(n_bin) if j != j_star]
                    # Iterate all 2^(n_bin - 1) realizations of X_{-j*}.
                    for mask in range(1 << (n_bin - 1)):
                        neg_states = [(mask >> idx) & 1 for idx in range(n_bin - 1)]
                        p_neg = 1.0
                        for st_k, br_k in zip(neg_states, rem_branches):
                            p_neg *= r_branch[br_k][st_k]
                        if p_neg <= 0.0:
                            continue
                        prob = px * pb * pj_given_b * p_neg
                        tot_prob_b += prob
                        cands = (x_star, *neg_states)
                        logits = [(delta_true_b if s == 1 else 0.0) + log_w_mis_b[s] for s in cands]
                        mx = max(logits)
                        ex = [math.exp(v - mx) for v in logits]
                        z = sum(ex)
                        pi_e = sum(e for s, e in zip(cands, ex) if s == 1) / z
                        grad_ts_b += prob * (pi_e - float(x_star))

        assert abs(tot_prob_b - 1.0) < 1.0e-12
        assert abs(grad_ts_b) < 1.0e-12, (
            f"Binary truth-slot ({k0_bin},{k1_bin}) expected 0.0 grad at g*, got {grad_ts_b:.3e}"
        )

    # 2b. Exact 3-branch (k_0=2, k_1=1, k_2=1) enumeration over {0:~E, 1:E\V, 2:V, 3:dead-end}
    #     with branch-dependent dead-end failure probabilities (r_0(dead) != r_1(dead) != r_2(dead)).
    m0, m1, m2 = 0.50, 0.30, 0.20
    p_e_3 = m1 + m2  # 0.50
    p_v_3 = m2  # 0.20
    surv = (0.90, 0.75, 0.60)
    r0_3 = (
        m0 * surv[0],
        m1 * surv[1],
        m2 * surv[2],
        1.0 - (m0 * surv[0] + m1 * surv[1] + m2 * surv[2]),
    )
    r1_3 = (
        0.0,
        (m1 / p_e_3) * surv[1],
        (m2 / p_e_3) * surv[2],
        1.0 - ((m1 / p_e_3) * surv[1] + (m2 / p_e_3) * surv[2]),
    )
    r2_3 = (0.0, 0.0, (m2 / p_v_3) * surv[2], 1.0 - surv[2])
    r_br_3 = (r0_3, r1_3, r2_3)
    assert abs(r0_3[3] - r1_3[3]) > 0.05 and abs(r1_3[3] - r2_3[3]) > 0.05

    k_eff_3 = (2, 1, 1)
    n_3 = sum(k_eff_3)  # 4
    lam_full_3 = tuple(k / float(n_3) for k in k_eff_3)
    r_mix_full_3 = tuple(sum(lam_full_3[b] * r_br_3[b][s] for b in range(3)) for s in range(3))
    p_star_3 = (0.55, 0.25, 0.20)
    p_gam_3 = (0.60, 0.30, 0.10)
    g_star_3 = tuple(math.log(p_star_3[s] / p_gam_3[s]) for s in range(3))
    lwm_full_3 = tuple(math.log(p_gam_3[s] / r_mix_full_3[s]) for s in range(3))
    slot_br_3 = (0, 0, 1, 2)

    resp_3 = infonce_cli.compute_truth_slot_branch_responsibilities(
        np.tile(np.array([k_eff_3], dtype=np.int64), (3, 1)),
        np.full((3,), p_e_3, dtype=np.float64),
        np.full((3,), p_v_3, dtype=np.float64),
        np.array([False, True, True], dtype=np.bool_),
        np.array([False, False, True], dtype=np.bool_),
    )

    grad_exact_3 = np.zeros((3,), dtype=np.float64)
    grad_wrong_nm1 = np.zeros((3,), dtype=np.float64)
    grad_wrong_drop_dead = np.zeros((3,), dtype=np.float64)
    tot_prob_3 = 0.0
    for x_star in range(3):
        px = p_star_3[x_star]
        for b_star in range(3):
            pb = float(resp_3[x_star, b_star])
            if pb <= 0.0:
                continue
            slots_b = [j for j, sb in enumerate(slot_br_3) if sb == b_star]
            pj = 1.0 / float(len(slots_b))
            # Deliberately wrong N-1 remaining-branch mixture for negative control:
            k_rem_wrong = [k_eff_3[b] - (1 if b == b_star else 0) for b in range(3)]
            lam_wrong = [k / float(n_3 - 1) for k in k_rem_wrong]
            r_mix_wrong = [sum(lam_wrong[b] * r_br_3[b][s] for b in range(3)) for s in range(3)]
            lwm_wrong = [math.log(p_gam_3[s] / r_mix_wrong[s]) for s in range(3)]

            for j_star in slots_b:
                rem_br = [slot_br_3[j] for j in range(n_3) if j != j_star]
                # Exact enumeration over 4^3 = 64 realizations of X_{-j*} (state 3 = failed slot).
                for s0 in range(4):
                    p0 = r_br_3[rem_br[0]][s0]
                    if p0 <= 0.0:
                        continue
                    for s1 in range(4):
                        p1 = r_br_3[rem_br[1]][s1]
                        if p1 <= 0.0:
                            continue
                        for s2 in range(4):
                            p2 = r_br_3[rem_br[2]][s2]
                            if p2 <= 0.0:
                                continue
                            prob = px * pb * pj * p0 * p1 * p2
                            tot_prob_3 += prob
                            valid_cands = [x_star] + [s for s in (s0, s1, s2) if s < 3]

                            # Exact full N-slot offset (failed slots masked as zero-mass).
                            lg_ok = [g_star_3[s] + lwm_full_3[s] for s in valid_cands]
                            mx_ok = max(lg_ok)
                            ex_ok = [math.exp(v - mx_ok) for v in lg_ok]
                            z_ok = sum(ex_ok)
                            for s, e in zip(valid_cands, ex_ok):
                                grad_exact_3[s] += prob * (e / z_ok)
                            grad_exact_3[x_star] -= prob

                            # Wrong N-1 mixture offset control.
                            lg_w = [g_star_3[s] + lwm_wrong[s] for s in valid_cands]
                            mx_w = max(lg_w)
                            ex_w = [math.exp(v - mx_w) for v in lg_w]
                            z_w = sum(ex_w)
                            for s, e in zip(valid_cands, ex_w):
                                grad_wrong_nm1[s] += prob * (e / z_w)
                            grad_wrong_nm1[x_star] -= prob

                            # Wrong control: conditioning j_star on non-failed slots only changes
                            # survival weight of branch b_star by 1 / (1 - r_{b_star}(dead)).
                            p_cond_ok = prob / (1.0 - r_br_3[b_star][3])
                            for s, e in zip(valid_cands, ex_ok):
                                grad_wrong_drop_dead[s] += p_cond_ok * (e / z_ok)
                            grad_wrong_drop_dead[x_star] -= p_cond_ok

    assert abs(tot_prob_3 - 1.0) < 1.0e-12
    assert float(np.max(np.abs(grad_exact_3))) < 1.0e-12, (
        f"3-branch + dead-end truth-slot expected 0.0 grad at g*, got {grad_exact_3.tolist()}"
    )
    assert float(np.max(np.abs(grad_wrong_nm1))) > 1.0e-3, (
        "Using N-1 mixture instead of full N-slot mixture must induce measurable gradient bias"
    )
    assert float(np.max(np.abs(grad_wrong_drop_dead))) > 1.0e-3, (
        "Dropping failed slots from j_star selection must induce measurable gradient bias"
    )

    # 3. Direct tests of `apply_truth_slot_conditional_ensemble`:
    #    - N=3 edge case (lam_f64 shape (G, 3) MUST NOT be sliced even though N == 3!)
    #    - Multi-branch synthetic batch with collapsed p_v=0/k2=0, collapsed p_e=0/k1=k2=0,
    #      failed slots (wv == 0) retained in j_star selection pool, k_eff fallback from
    #      branch_id_u8, no j_star/b_star leakage in sw_out, exact log_w_mis alignment,
    #      and exact empirical Monte Carlo replacement shares.
    w_n3 = np.arange(2 * 3 * 4 * 37, dtype=np.uint8).reshape(2, 3, 4, 37)
    wv_n3 = np.ones((2, 3), dtype=np.uint8)
    lam_n3 = np.array([[2.0 / 3.0, 1.0 / 3.0, 0.0], [2.0 / 3.0, 1.0 / 3.0, 0.0]], dtype=np.float64)
    sw_n3 = {
        "worlds_4x37": w_n3,
        "world_valid": wv_n3,
        "branch_id_u8": np.array([[0, 0, 1], [0, 0, 1]], dtype=np.uint8),
        "log_w_mis_f64": np.array([[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]], dtype=np.float64),
        "log_w_base_f64": np.array([[10.5, 11.5, 13.0], [20.5, 21.5, 23.0]], dtype=np.float64),
        "lam_f64": lam_n3,
        "p_e_f64": np.array([0.5, 0.5], dtype=np.float64),
        "p_v_f64": np.array([0.0, 0.0], dtype=np.float64),
        "w_true_log_w_mis_f64": np.array([10.2, 21.8], dtype=np.float64),
        "w_true_valid_u8": np.array([1, 1], dtype=np.uint8),
    }
    w_neg_n3, wv_neg_n3, sw_out_n3, diag_n3 = infonce_cli.apply_truth_slot_conditional_ensemble(
        w_n3,
        wv_n3,
        sw_n3,
        in_e_true=np.array([False, True], dtype=np.bool_),
        in_v_true=np.array([False, False], dtype=np.bool_),
        rng=8401,
    )
    assert w_neg_n3.shape == (2, 2, 4, 37) and wv_neg_n3.shape == (2, 2)
    assert sw_out_n3["lam_f64"].shape == (2, 3)
    assert np.array_equal(sw_out_n3["lam_f64"], lam_n3), "N=3 must NOT slice lam_f64!"
    assert sw_out_n3["k_eff_i32"].shape == (2, 3)
    assert np.array_equal(sw_out_n3["k_eff_i32"], np.array([[2, 1, 0], [2, 1, 0]], dtype=np.int32))
    assert sw_out_n3["log_w_mis_f64"].shape == (2, 2)
    assert sw_out_n3["branch_id_u8"].shape == (2, 2)
    assert "j_star" not in sw_out_n3 and "b_star" not in sw_out_n3
    assert int(diag_n3["b_star"][0]) == 0 and int(diag_n3["j_star"][0]) in (0, 1)

    # Multi-root batch with collapsed branches + failed slots (N=8, K_neg=7).
    g_mb, n_mb = 4, 8
    w_mb = np.zeros((g_mb, n_mb, 4, 37), dtype=np.uint8)
    for g in range(g_mb):
        for j in range(n_mb):
            w_mb[g, j, 0, 0] = np.uint8(g * 16 + j)
    wv_mb = np.ones((g_mb, n_mb), dtype=np.uint8)
    wv_mb[0, 1] = 0  # failed slot in branch 0
    wv_mb[0, 4] = 0  # failed slot in branch 1
    wv_mb[0, 7] = 0  # failed slot in branch 2
    bid_mb = np.array(
        [
            [0, 0, 0, 0, 1, 1, 2, 2],  # root 0: full (4, 2, 2), H* in V
            [0, 0, 0, 0, 1, 1, 1, 1],  # root 1: collapsed p_v=0/k2=0 (4, 4, 0), H* in E\V
            [0, 0, 0, 0, 0, 0, 0, 0],  # root 2: collapsed p_e=p_v=0 (8, 0, 0)
            [0, 0, 0, 0, 1, 1, 2, 2],  # root 3: full (4, 2, 2), H* outside E
        ],
        dtype=np.uint8,
    )
    lwb_mb = np.broadcast_to(np.arange(n_mb, dtype=np.float64)[None, :] + 30.0, (g_mb, n_mb)).copy()
    lwm_mb = lwb_mb - 1.25
    lwb_mb[wv_mb == 0] = -np.inf
    lwm_mb[wv_mb == 0] = -np.inf
    p_e_mb = np.array([0.25, 0.20, 0.0, 0.25], dtype=np.float64)
    p_v_mb = np.array([0.10, 0.0, 0.0, 0.10], dtype=np.float64)
    # Intentionally omit k_eff_i32 and lam_f64 to test fallback counting from N-slot branch_id_u8.
    sw_mb = {
        "worlds_4x37": w_mb,
        "world_valid": wv_mb,
        "branch_id_u8": bid_mb,
        "log_w_base_f64": lwb_mb,
        "log_w_mis_f64": lwm_mb,
        "p_e_f64": p_e_mb,
        "p_v_f64": p_v_mb,
        "w_true_log_w_mis_f64": np.array([31.0, 32.0, 33.0, 34.0], dtype=np.float64),
        "w_true_valid_u8": np.array([1, 0, 1, 1], dtype=np.uint8),
        "eff_g_mask_u64": np.zeros((g_mb,), dtype=np.uint64),
        "target_seat_i32": np.zeros((g_mb,), dtype=np.int32),
    }
    in_e_mb = np.array([True, True, False, False], dtype=np.bool_)
    in_v_mb = np.array([True, False, False, False], dtype=np.bool_)

    w_neg_a, wv_neg_a, sw_out_a, diag_a = infonce_cli.apply_truth_slot_conditional_ensemble(
        w_mb, wv_mb, sw_mb, in_e_true=in_e_mb, in_v_true=in_v_mb, rng=8402
    )
    w_neg_b, wv_neg_b, sw_out_b, diag_b = infonce_cli.apply_truth_slot_conditional_ensemble(
        w_mb, wv_mb, sw_mb, in_e_true=in_e_mb, in_v_true=in_v_mb, rng=8402
    )
    assert np.array_equal(w_neg_a, w_neg_b) and np.array_equal(wv_neg_a, wv_neg_b)
    assert np.array_equal(sw_out_a["log_w_mis_f64"], sw_out_b["log_w_mis_f64"])
    assert np.array_equal(diag_a["j_star"], diag_b["j_star"])
    assert np.array_equal(diag_a["b_star"], diag_b["b_star"])
    assert "j_star" not in sw_out_a and "b_star" not in sw_out_a

    # Verify full N-slot lam_f64 & k_eff_i32 (NOT N-1!).
    exp_k_eff_mb = np.array([[4, 2, 2], [4, 4, 0], [8, 0, 0], [4, 2, 2]], dtype=np.int32)
    assert np.array_equal(sw_out_a["k_eff_i32"], exp_k_eff_mb)
    assert np.allclose(sw_out_a["lam_f64"], exp_k_eff_mb.astype(np.float64) / 8.0, atol=1.0e-15)

    # Verify exact slot drop alignment on every root.
    for g in range(g_mb):
        js = int(diag_a["j_star"][g])
        bs = int(diag_a["b_star"][g])
        assert int(bid_mb[g, js]) == bs
        keep_js = [j for j in range(n_mb) if j != js]
        assert np.array_equal(w_neg_a[g, :, 0, 0], w_mb[g, keep_js, 0, 0])
        assert np.array_equal(wv_neg_a[g], wv_mb[g, keep_js])
        assert np.array_equal(sw_out_a["branch_id_u8"][g], bid_mb[g, keep_js])
        assert np.array_equal(sw_out_a["log_w_mis_f64"][g], lwm_mb[g, keep_js])
        assert np.array_equal(sw_out_a["log_w_base_f64"][g], lwb_mb[g, keep_js])

    # Verify exact analytical responsibilities and Monte Carlo failed-slot retention.
    # Root 0: [4, 2/0.25=8, 2/0.10=20] / 32 = [0.125, 0.25, 0.625].
    # Root 1: [4, 4/0.20=20, 0] / 24 = [1/6, 5/6, 0].
    # Root 2 & 3: [1, 0, 0].
    exp_resp_mb = np.array(
        [[0.125, 0.25, 0.625], [1.0 / 6.0, 5.0 / 6.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    assert np.allclose(diag_a["resp_probs"], exp_resp_mb, atol=1.0e-12)

    n_mc = 4000
    w_mc = np.broadcast_to(w_mb[0:1], (n_mc, n_mb, 4, 37))
    wv_mc = np.broadcast_to(wv_mb[0:1], (n_mc, n_mb))
    sw_mc = {
        "branch_id_u8": np.broadcast_to(bid_mb[0:1], (n_mc, n_mb)),
        "p_e_f64": np.full((n_mc,), 0.25, dtype=np.float64),
        "p_v_f64": np.full((n_mc,), 0.10, dtype=np.float64),
    }
    _, wv_neg_mc, _, diag_mc = infonce_cli.apply_truth_slot_conditional_ensemble(
        w_mc,
        wv_mc,
        sw_mc,
        in_e_true=np.ones((n_mc,), dtype=np.bool_),
        in_v_true=np.ones((n_mc,), dtype=np.bool_),
        rng=8403,
    )
    assert np.allclose(diag_mc["branch_replace_fracs"], exp_resp_mb[0], atol=0.03)
    # Failed slots j in {1, 4, 7} MUST be selectable for j_star at uniform 1/k_b rate!
    j_mc = diag_mc["j_star"]
    b_mc = diag_mc["b_star"]
    for b_idx, dead_j, exp_u in ((0, 1, 0.25), (1, 4, 0.50), (2, 7, 0.50)):
        in_b = b_mc == b_idx
        dead_pick_rate = float(np.mean(j_mc[in_b] == dead_j))
        assert abs(dead_pick_rate - exp_u) < 0.06, (
            f"Branch {b_idx} failed slot {dead_j} pick rate {dead_pick_rate:.3f} != {exp_u:.3f}"
        )
    # Whenever a failed slot was NOT dropped, it remains wv_neg == 0.
    not_dropped_7 = j_mc != 7
    assert np.all(wv_neg_mc[not_dropped_7, -1] == 0)

    # 4. Zero RuntimeWarning on -inf - -inf dead-end entries in compute_defensive_mis_symmetric_log_offset
    #    (both Path 0 and Path 1 fallback, verifying Path 1 uses full N-slot lam_f64!).
    phys_true_mb = np.zeros((g_mb, 1, 3, 4), dtype=np.uint32)
    phys_true_mb[1, 0, 0, 0] = np.uint32(1 << 3)  # root 1 (w_true_valid=0) waits on tile 3 (in E)
    sl_mb = np.full((g_mb, 4), -1, dtype=np.int32)
    sl_mb[:, 0] = 3
    gb_mb = np.zeros((g_mb, 3, 34), dtype=np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        off_mb = infonce_cli.compute_defensive_mis_symmetric_log_offset(
            sw_out_a,
            wv_true=np.ones((g_mb, 1), dtype=np.uint8),
            wv_neg=wv_neg_a,
            phys_true_u32=phys_true_mb,
            phys_neg_u32=None,
            genbutsu_3x34=gb_mb,
            shortlist_tile_faces_i32=sl_mb,
        )
    assert off_mb.shape == (g_mb, 1 + (n_mb - 1)) and off_mb.dtype == np.float32
    assert bool(np.all(np.isfinite(off_mb)))
    # Root 1 went through Path 1 fallback with full N=8 lam=[0.5, 0.5, 0.0], p_e=0.20, in_e=True:
    exp_r1_full = 0.5 + 0.5 / 0.20  # 3.0 (would be 3/7 + 4/7/0.20 = 3.286 if wrongly N-1!)
    assert abs(float(off_mb[1, 0]) - (-math.log(exp_r1_full))) < 1.0e-5, (
        f"Path 1 fallback must use full N-slot lam_f64: got {float(off_mb[1, 0]):.6f}, "
        f"expected {-math.log(exp_r1_full):.6f}"
    )
    # Dead-end negative slots in root 0 must have exact 0.0 offset.
    assert np.all(off_mb[0, 1:][wv_neg_a[0] == 0] == 0.0)

    # 5. CLI flag defaults, validation, and `_finalize_root_chunk` wiring (N = 1 + K_neg -> 43/10/11).
    ap = infonce_cli.build_arg_parser()
    args_def = ap.parse_args(["--actor-ckpt", "a.st", "--out-ckpt", "o.st"])
    assert args_def.truth_slot_ensemble is False
    args_ts = ap.parse_args(
        [
            "--actor-ckpt",
            "a.st",
            "--out-ckpt",
            "o.st",
            "--proposal-mode",
            "defensive_mis",
            "--truth-slot-ensemble",
        ]
    )
    assert args_ts.truth_slot_ensemble is True

    with tempfile.TemporaryDirectory() as td:
        bad_ts_args = ap.parse_args(
            [
                "--actor-ckpt",
                str(Path(td) / "a.st"),
                "--out-ckpt",
                str(Path(td) / "o.st"),
                "--proposal-mode",
                "legacy",
                "--truth-slot-ensemble",
            ]
        )
        tiny_cfg_ts = V72ModelConfig(preset="tiny", width=64, depth=1, heads=1, ff_dim=128)
        with (
            mock.patch.object(infonce_cli, "load_safetensors_metadata", return_value={}),
            mock.patch.object(infonce_cli, "_import_mahcu_tpu_ext", return_value=object()),
            mock.patch.object(infonce_cli, "resolve_model_cfg_from_ckpt", return_value=tiny_cfg_ts),
            mock.patch.object(infonce_cli, "load_safetensors_params", return_value={}),
            mock.patch.object(infonce_cli, "_make_rollout_packer", return_value=lambda p: p),
            mock.patch.object(infonce_cli, "_pack_model_for_rollout", return_value={}),
        ):
            _assert_raises(
                ValueError,
                "--truth-slot-ensemble requires --proposal-mode=defensive_mis",
                lambda: infonce_cli.run_infonce_training(bad_ts_args),
            )

    seen_mis_counts: list[tuple[int, int, int]] = []

    class _TruthSlotMext:
        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, np.ndarray]:
            n = len(sb_list)
            w = np.zeros((n, 1, 4, 37), dtype=np.uint8)
            w[:, 0, 0, 0] = 99
            return {"worlds_4x37": w, "world_valid": np.ones((n, 1), dtype=np.uint8)}

        def compute_world_physics_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            worlds_4x37: np.ndarray,
            _world_valid: np.ndarray,
            _flag: bool,
        ) -> np.ndarray:
            g = len(sb_list)
            k = int(worlds_4x37.shape[1])
            phys = np.zeros((g, k, 3, 4), dtype=np.uint32)
            # Root 0 H* in V (wait on tile 5, dora=4); root 1 H* outside E.
            phys[0, 0, 0, 0] = np.uint32(1 << 5)
            phys[0, 0, 0, 2] = np.uint32(4 << 24)
            return phys

        def sample_defensive_mis_worlds_batch(
            self, _sp: Any, sb_list: list[bytes], *_args: Any, **kw: Any
        ) -> dict[str, Any]:
            k0, k1, k2 = int(kw["k_ordinary"]), int(kw["k_marked_ron"]), int(kw["k_marked_hv"])
            seen_mis_counts.append((k0, k1, k2))
            g, n_tot = len(sb_list), k0 + k1 + k2
            bid = np.broadcast_to(
                np.array([0] * k0 + [1] * k1 + [2] * k2, dtype=np.uint8)[None, :], (g, n_tot)
            ).copy()
            lam = np.broadcast_to(
                np.array([k0 / n_tot, k1 / n_tot, k2 / n_tot], dtype=np.float64)[None, :], (g, 3)
            ).copy()
            w = np.zeros((g, n_tot, 4, 37), dtype=np.uint8)
            wv = np.ones((g, n_tot), dtype=np.uint8)
            wv[:, -1] = 0  # one failed slot with -inf weights
            lwb = np.full((g, n_tot), 15.0, dtype=np.float64)
            lwm = np.full((g, n_tot), 14.0, dtype=np.float64)
            lwb[:, -1] = -np.inf
            lwm[:, -1] = -np.inf
            return {
                "worlds_4x37": w,
                "world_valid": wv,
                "branch_id_u8": bid,
                "lam_f64": lam,
                "p_e_f64": np.full((g,), 0.2, dtype=np.float64),
                "p_v_f64": np.full((g,), 0.05, dtype=np.float64),
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
                "eff_g_mask_u64": np.zeros((g,), dtype=np.uint64),
                "log_w_base_f64": lwb,
                "log_w_mis_f64": lwm,
                "w_true_log_w_mis_f64": np.full((g,), 14.5, dtype=np.float64),
                "w_true_valid_u8": np.ones((g,), dtype=np.uint8),
            }

    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    diag_fc: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        enc_ts, w_ts, wv_ts, _, phys_ts, off_ts, _ = infonce_cli._finalize_root_chunk(
            mext=_TruthSlotMext(),
            sp=None,
            encode_chunk_jit=lambda _a, tok, _e, _l: jnp.zeros(
                (tok.shape[0], SEQ_LEN, 16), dtype=jnp.uint16
            ),
            frozen_actor_dev={},
            sharding=sharding,
            encode_chunk_size=4,
            tok_list=[np.zeros((SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16) for _ in range(2)],
            ev_list=[np.zeros((MAX_EVENTS_V72,), dtype=np.uint32) for _ in range(2)],
            el_list=[1, 1],
            sb_list=[b"r0", b"r1"],
            b1_list=[np.full((4, 37), 0.25, dtype=np.float32) for _ in range(2)],
            b2_list=[np.full((3, 34), 0.1, dtype=np.float32) for _ in range(2)],
            tf_list=[1, 2],
            shortlist_faces_list=[np.array([5, -1, -1, -1], dtype=np.int32) for _ in range(2)],
            k_neg=63,
            defensive_temp=1.35,
            defensive_frac=0.0,
            b2_logit_bias=0.0,
            seed=8404,
            use_physics_feats=True,
            proposal_mode="defensive_mis",
            truth_slot_ensemble=True,
            out_diag=diag_fc,
        )
    assert seen_mis_counts == [(43, 10, 11)], (
        f"Expected 64-slot (43, 10, 11) for k_neg=63 truth-slot ensemble, got {seen_mis_counts}"
    )
    assert enc_ts.shape == (2, SEQ_LEN, 16)
    assert w_ts.shape == (2, 64, 4, 37) and wv_ts.shape == (2, 64)
    assert phys_ts is not None and phys_ts.shape == (2, 64, 3, 4)
    assert off_ts is not None and off_ts.shape == (2, 64) and bool(np.all(np.isfinite(off_ts)))
    assert "truth_slot_b_star" in diag_fc and diag_fc["truth_slot_b_star"].shape == (2,)
    assert int(diag_fc["truth_slot_b_star"][1]) == 0

    # 6. Live C++ `_mahcu_tpu_ext` parity: verify `_eval_defensive_mis_events_from_phys` +
    #    `apply_truth_slot_conditional_ensemble` + `compute_defensive_mis_symmetric_log_offset`
    #    match C++ `v8_defensive_mis_sampler.hpp` ratio & emit zero RuntimeWarning.
    mext = _import_mahcu_tpu_ext()
    g_cpp = 8
    pool_cpp = mext.MahCuTpuPool(
        _TABLES_DIR,
        batch_per_cohort=g_cpp,
        num_cohorts=1,
        num_threads=2,
        seed=8405,
        privq_factorization_a=True,
        wire_version=WIRE_VERSION_V72,
    )
    sp_cpp = mext.BeliefSearchPool(
        _TABLES_DIR, batch_size=g_cpp, num_threads=2, wire_version=WIRE_VERSION_V72
    )
    pool_cpp.reset_cohort(0, True, True)
    ar_c = np.arange(g_cpp, dtype=np.int32)
    for _ in range(18):
        v_c = pool_cpp.views(0)
        acts_c = np.ascontiguousarray(v_c["cand_action_id_bk"][ar_c, 0], dtype=np.int32)
        pool_cpp.step_and_encode(0, acts_c, encode_priv=False, auto_reset=True, skip_compact=True)
    v_c = pool_cpp.views(0)
    sb_c = [pool_cpp.get_state_bytes(0, g) for g in range(g_cpp)]
    tw_c = mext.extract_true_worlds_batch(sb_c)
    wt_c = np.ascontiguousarray(tw_c["worlds_4x37"], dtype=np.uint8)
    wvt_c = np.ascontiguousarray(tw_c["world_valid"], dtype=np.uint8)
    tok_c = np.asarray(v_c["tok_pub_pad128_u16"], dtype=np.uint16)
    gb_c = infonce_cli.extract_genbutsu_np(tok_c)
    desc_c = np.asarray(v_c["desc_bk"], dtype=np.int8)
    lc_c = np.asarray(v_c["legal_counts"], dtype=np.int32)
    sl_c = np.stack(
        [
            infonce_cli.extract_hero_shortlist_faces_one_np(desc_c[g], int(lc_c[g]))
            for g in range(g_cpp)
        ],
        axis=0,
    )
    b1_c = np.full((g_cpp, 4, 37), 0.25, dtype=np.float32)
    b2_c = np.full((g_cpp, 3, 34), 0.12, dtype=np.float32)
    k0_c, k1_c, k2_c = infonce_cli.resolve_defensive_mis_counts(16)
    sw_c = mext.sample_defensive_mis_worlds_batch(
        sp_cpp,
        sb_c,
        b1_c,
        b2_c,
        sl_c,
        k_ordinary=k0_c,
        k_marked_ron=k1_c,
        k_marked_hv=k2_c,
        seed=8406,
        genbutsu_3x34=gb_c,
        b2_logit_bias=0.0,
        b2_is_nwm=False,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=None,
        beta_tenpai_34=None,
        use_a2_mixture=True,
        scarcity_delta=0.25,
        non_riichi_genbutsu=True,
        w_true_u8=wt_c[:, 0, :, :],
    )
    phys_t_c = mext.compute_world_physics_batch(sp_cpp, sb_c, wt_c, wvt_c, True)
    in_e_c, in_v_c = infonce_cli._eval_defensive_mis_events_from_phys(
        phys_t_c,
        gb_c,
        sl_c,
        sw_c["target_seat_i32"],
        eff_g_mask_u64=sw_c["eff_g_mask_u64"],
    )
    lam_c = np.asarray(sw_c["lam_f64"], dtype=np.float64)
    pe_c = np.asarray(sw_c["p_e_f64"], dtype=np.float64)
    pv_c = np.asarray(sw_c["p_v_f64"], dtype=np.float64)
    wt_val_c = np.asarray(sw_c["w_true_valid_u8"], dtype=np.uint8)
    for g in range(g_cpp):
        if wt_val_c[g] > 0:
            ratio_py = (
                lam_c[g, 0]
                + (
                    lam_c[g, 1] / pe_c[g]
                    if (in_e_c[g, 0] and lam_c[g, 1] > 0 and pe_c[g] > 0)
                    else 0.0
                )
                + (
                    lam_c[g, 2] / pv_c[g]
                    if (in_v_c[g, 0] and lam_c[g, 2] > 0 and pv_c[g] > 0)
                    else 0.0
                )
            )
            ratio_cpp = math.exp(
                float(sw_c["w_true_log_w_base_f64"][g] - sw_c["w_true_log_w_mis_f64"][g])
            )
            assert abs(ratio_py - ratio_cpp) < 1.0e-9, (
                f"Root {g}: Python (in_e={bool(in_e_c[g, 0])}, in_v={bool(in_v_c[g, 0])}) "
                f"ratio {ratio_py:.12f} != C++ ratio {ratio_cpp:.12f}"
            )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        wn_c, wvn_c, sw_out_c, diag_c = infonce_cli.apply_truth_slot_conditional_ensemble(
            sw_c["worlds_4x37"],
            sw_c["world_valid"],
            sw_c,
            phys_true_u32=phys_t_c,
            genbutsu_3x34=gb_c,
            shortlist_tile_faces_i32=sl_c,
            rng=8407,
        )
        off_c = infonce_cli.compute_defensive_mis_symmetric_log_offset(
            sw_out_c,
            wv_true=wvt_c,
            wv_neg=wvn_c,
            phys_true_u32=phys_t_c,
            phys_neg_u32=None,
            genbutsu_3x34=gb_c,
            shortlist_tile_faces_i32=sl_c,
        )
    assert wn_c.shape == (g_cpp, 15, 4, 37) and wvn_c.shape == (g_cpp, 15)
    assert np.array_equal(sw_out_c["lam_f64"], lam_c)
    assert off_c.shape == (g_cpp, 16) and bool(np.all(np.isfinite(off_c)))
    assert int(np.sum(diag_c["branch_replace_counts"])) == g_cpp


def test_wave89a_filter_w_true_invalid_before_truth_slot_and_offsets() -> None:
    """Verify Wave-88C P1-1 fix: `w_true_valid_u8 == 0` filtered before Neal & offsets."""
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])

    def _encode_id_jit(_actor: Any, tok: jax.Array, _ev: jax.Array, _el: jax.Array) -> jax.Array:
        return jnp.broadcast_to(tok[:, :, :1], (tok.shape[0], SEQ_LEN, 16))

    class _DefMisFilterMock:
        def __init__(
            self,
            wt_valid: np.ndarray,
            *,
            wt_lwm: np.ndarray | None = None,
            emit_cpp_events: bool = False,
            wt_in_e: np.ndarray | None = None,
            wt_in_v: np.ndarray | None = None,
        ) -> None:
            self.wt_valid = np.asarray(wt_valid, dtype=np.uint8)
            self.wt_lwm = (
                np.asarray(wt_lwm, dtype=np.float64)
                if wt_lwm is not None
                else np.where(self.wt_valid > 0, 14.5 + np.arange(self.wt_valid.size), 0.0)
            )
            self.emit_cpp_events = bool(emit_cpp_events)
            self.wt_in_e = wt_in_e
            self.wt_in_v = wt_in_v
            self.phys_seen_sb: list[list[bytes]] = []
            self.last_neg_lwm: np.ndarray | None = None

        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, np.ndarray]:
            n = len(sb_list)
            w = np.zeros((n, 1, 4, 37), dtype=np.uint8)
            for i, sb in enumerate(sb_list):
                w[i, 0, 0, 0] = np.uint8(int(sb.decode("ascii")[1:]) + 1)
            return {"worlds_4x37": w, "world_valid": np.ones((n, 1), dtype=np.uint8)}

        def compute_world_physics_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            worlds_4x37: np.ndarray,
            _world_valid: np.ndarray,
            _flag: bool,
        ) -> np.ndarray:
            self.phys_seen_sb.append(list(sb_list))
            g = len(sb_list)
            k = int(worlds_4x37.shape[1])
            phys = np.zeros((g, k, 3, 4), dtype=np.uint32)
            for i, sb in enumerate(sb_list):
                # Root r3 has H* in V (wait on tile 5, dora=4); other roots outside E.
                if sb == b"r3":
                    phys[i, 0, 0, 0] = np.uint32(1 << 5)
                    phys[i, 0, 0, 2] = np.uint32(4 << 24)
            return phys

        def sample_defensive_mis_worlds_batch(
            self, _sp: Any, sb_list: list[bytes], *_args: Any, **kw: Any
        ) -> dict[str, Any]:
            k0, k1, k2 = int(kw["k_ordinary"]), int(kw["k_marked_ron"]), int(kw["k_marked_hv"])
            g, n_tot = len(sb_list), k0 + k1 + k2
            bid = np.broadcast_to(
                np.array([0] * k0 + [1] * k1 + [2] * k2, dtype=np.uint8)[None, :], (g, n_tot)
            ).copy()
            lam = np.broadcast_to(
                np.array([k0 / n_tot, k1 / n_tot, k2 / n_tot], dtype=np.float64)[None, :], (g, 3)
            ).copy()
            w = np.zeros((g, n_tot, 4, 37), dtype=np.uint8)
            for r in range(g):
                for j in range(n_tot):
                    w[r, j, 0, 1] = np.uint8(j + 1)
            wv = np.ones((g, n_tot), dtype=np.uint8)
            # Distinct per-slot log_w_mis values so exact vs Path-1 ratio_only is unmistakable.
            slot_offsets = np.linspace(-3.0, 4.5, n_tot, dtype=np.float64)
            lwm = self.wt_lwm[:g, None] + slot_offsets[None, :]
            lwb = lwm + 1.1
            self.last_neg_lwm = lwm.copy()
            # Put degenerate p_e=0, p_v=0 on invalid rows to catch any leak into Neal/Path-1.
            p_e = np.where(self.wt_valid[:g] > 0, 0.20, 0.0).astype(np.float64)
            p_v = np.where(self.wt_valid[:g] > 0, 0.05, 0.0).astype(np.float64)
            out: dict[str, Any] = {
                "worlds_4x37": w,
                "world_valid": wv,
                "branch_id_u8": bid,
                "lam_f64": lam,
                "p_e_f64": p_e,
                "p_v_f64": p_v,
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
                "eff_g_mask_u64": np.zeros((g,), dtype=np.uint64),
                "log_w_base_f64": lwb,
                "log_w_mis_f64": lwm,
                "w_true_log_w_mis_f64": self.wt_lwm[:g].copy(),
                "w_true_valid_u8": self.wt_valid[:g].copy(),
            }
            if self.emit_cpp_events:
                assert self.wt_in_e is not None and self.wt_in_v is not None
                out["w_true_in_e_u8"] = np.asarray(self.wt_in_e[:g], dtype=np.uint8).copy()
                out["w_true_in_v_u8"] = np.asarray(self.wt_in_v[:g], dtype=np.uint8).copy()
            return out

    def _chunk_inputs(n_roots: int) -> dict[str, Any]:
        return {
            "tok_list": [
                np.full((SEQ_LEN, PUBLIC_WIRE_WIDTH), i + 1, dtype=np.uint16)
                for i in range(n_roots)
            ],
            "ev_list": [np.zeros((MAX_EVENTS_V72,), dtype=np.uint32) for _ in range(n_roots)],
            "el_list": [1] * n_roots,
            "sb_list": [f"r{i}".encode("ascii") for i in range(n_roots)],
            "b1_list": [np.full((4, 37), 0.25, dtype=np.float32) for _ in range(n_roots)],
            "b2_list": [np.full((3, 34), 0.1, dtype=np.float32) for _ in range(n_roots)],
            "tf_list": [10 * (i + 1) for i in range(n_roots)],
            "shortlist_faces_list": [
                np.array([5, -1, -1, -1], dtype=np.int32) for _ in range(n_roots)
            ],
        }

    # 1. `defensive_mis`, `truth_slot_ensemble=False`: drops w_true_valid_u8 == 0 roots
    #    (both C++ 0.0 sentinel and -inf) while valid roots keep exact `log_w_mis_exact` offsets.
    k_neg = 15
    mock_no_ts = _DefMisFilterMock(
        np.array([1, 0, 1, 0], dtype=np.uint8),
        wt_lwm=np.array([71.5, 0.0, 63.25, -np.inf], dtype=np.float64),
    )
    diag_no_ts: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        enc_0, w_0, wv_0, tf_0, phys_0, off_0, _ = infonce_cli._finalize_root_chunk(
            mext=mock_no_ts,
            sp=None,
            encode_chunk_jit=_encode_id_jit,
            frozen_actor_dev={},
            sharding=sharding,
            encode_chunk_size=4,
            **_chunk_inputs(4),
            k_neg=k_neg,
            defensive_temp=1.35,
            defensive_frac=0.0,
            b2_logit_bias=0.0,
            seed=8901,
            use_physics_feats=False,
            proposal_mode="defensive_mis",
            truth_slot_ensemble=False,
            out_diag=diag_no_ts,
        )
    assert enc_0.shape == (2, SEQ_LEN, 16)
    assert w_0.shape == (2, 1 + k_neg, 4, 37) and wv_0.shape == (2, 1 + k_neg)
    assert tf_0.tolist() == [10, 30]
    assert w_0[:, 0, 0, 0].tolist() == [1, 3]
    assert enc_0[:, 0, 0].tolist() == [1, 3]
    assert phys_0 is None
    assert diag_no_ts["n_true_invalid_dropped"] == 2
    assert mock_no_ts.phys_seen_sb == []
    assert off_0 is not None and off_0.shape == (2, 1 + k_neg) and bool(np.all(np.isfinite(off_0)))
    assert mock_no_ts.last_neg_lwm is not None
    for out_i, orig_i in ((0, 0), (1, 2)):
        got_diffs = off_0[out_i, 1:] - off_0[out_i, 0]
        exp_diffs = mock_no_ts.last_neg_lwm[orig_i] - mock_no_ts.wt_lwm[orig_i]
        assert np.allclose(got_diffs, exp_diffs, atol=1.0e-5)

    # 2a. `defensive_mis`, `truth_slot_ensemble=True` (fallback physics path):
    #     invalid rows [r0, r2] are dropped BEFORE physics & Neal truth-slot replacement,
    #     excluded from `truth_slot_branch_counts`, and valid rows keep exact `log_w_mis_exact`.
    mock_ts_phys = _DefMisFilterMock(
        np.array([0, 1, 0, 1], dtype=np.uint8),
        wt_lwm=np.array([0.0, 52.0, -np.inf, 67.75], dtype=np.float64),
        emit_cpp_events=False,
    )
    diag_ts_phys: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        enc_1, w_1, wv_1, tf_1, phys_1, off_1, _ = infonce_cli._finalize_root_chunk(
            mext=mock_ts_phys,
            sp=None,
            encode_chunk_jit=_encode_id_jit,
            frozen_actor_dev={},
            sharding=sharding,
            encode_chunk_size=4,
            **_chunk_inputs(4),
            k_neg=k_neg,
            defensive_temp=1.35,
            defensive_frac=0.0,
            b2_logit_bias=0.0,
            seed=8902,
            use_physics_feats=False,
            proposal_mode="defensive_mis",
            truth_slot_ensemble=True,
            out_diag=diag_ts_phys,
        )
    assert enc_1.shape == (2, SEQ_LEN, 16)
    assert w_1.shape == (2, 1 + k_neg, 4, 37) and wv_1.shape == (2, 1 + k_neg)
    assert tf_1.tolist() == [20, 40]
    assert w_1[:, 0, 0, 0].tolist() == [2, 4]
    assert enc_1[:, 0, 0].tolist() == [2, 4]
    assert phys_1 is None
    assert mock_ts_phys.phys_seen_sb == [[b"r1", b"r3"]], (
        f"Invalid roots must never enter compute_world_physics_batch, got {mock_ts_phys.phys_seen_sb}"
    )
    assert diag_ts_phys["n_true_invalid_dropped"] == 2
    assert diag_ts_phys["truth_slot_b_star"].shape == (2,)
    assert int(diag_ts_phys["truth_slot_b_star"][0]) == 0  # r1 H* outside E
    assert int(np.sum(diag_ts_phys["truth_slot_branch_counts"])) == 2
    assert off_1 is not None and off_1.shape == (2, 1 + k_neg) and bool(np.all(np.isfinite(off_1)))
    assert mock_ts_phys.last_neg_lwm is not None
    for out_i, orig_i in ((0, 1), (1, 3)):
        kept_slots = w_1[out_i, 1:, 0, 1].astype(np.int64) - 1
        got_diffs = off_1[out_i, 1:] - off_1[out_i, 0]
        exp_diffs = mock_ts_phys.last_neg_lwm[orig_i, kept_slots] - mock_ts_phys.wt_lwm[orig_i]
        assert np.allclose(got_diffs, exp_diffs, atol=1.0e-5)

    # 2b. `defensive_mis`, `truth_slot_ensemble=True` with Wave-89B C++ `w_true_in_e_u8`/`w_true_in_v_u8`:
    #     consumes C++ event flags directly (zero `compute_world_physics_batch` calls when
    #     `use_physics_feats=False`), excludes invalid rows from `truth_slot_branch_counts`.
    mock_ts_cpp = _DefMisFilterMock(
        np.array([0, 1, 0, 1], dtype=np.uint8),
        wt_lwm=np.array([0.0, 41.0, 0.0, 49.5], dtype=np.float64),
        emit_cpp_events=True,
        wt_in_e=np.array([1, 1, 1, 0], dtype=np.uint8),
        wt_in_v=np.array([1, 1, 0, 0], dtype=np.uint8),
    )
    diag_ts_cpp: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        enc_2, w_2, _, tf_2, _, off_2, _ = infonce_cli._finalize_root_chunk(
            mext=mock_ts_cpp,
            sp=None,
            encode_chunk_jit=_encode_id_jit,
            frozen_actor_dev={},
            sharding=sharding,
            encode_chunk_size=4,
            **_chunk_inputs(4),
            k_neg=k_neg,
            defensive_temp=1.35,
            defensive_frac=0.0,
            b2_logit_bias=0.0,
            seed=8903,
            use_physics_feats=False,
            proposal_mode="defensive_mis",
            truth_slot_ensemble=True,
            out_diag=diag_ts_cpp,
        )
    assert enc_2.shape == (2, SEQ_LEN, 16) and tf_2.tolist() == [20, 40]
    assert mock_ts_cpp.phys_seen_sb == [], (
        "C++ w_true_in_e_u8/w_true_in_v_u8 must bypass compute_world_physics_batch when phys=False"
    )
    assert diag_ts_cpp["n_true_invalid_dropped"] == 2
    assert diag_ts_cpp["truth_slot_b_star"].shape == (2,)
    assert int(diag_ts_cpp["truth_slot_b_star"][1]) == 0  # r3 has w_true_in_e_u8 == 0
    assert int(np.sum(diag_ts_cpp["truth_slot_branch_counts"])) == 2
    assert off_2 is not None and mock_ts_cpp.last_neg_lwm is not None
    for out_i, orig_i in ((0, 1), (1, 3)):
        kept_slots = w_2[out_i, 1:, 0, 1].astype(np.int64) - 1
        got_diffs = off_2[out_i, 1:] - off_2[out_i, 0]
        exp_diffs = mock_ts_cpp.last_neg_lwm[orig_i, kept_slots] - mock_ts_cpp.wt_lwm[orig_i]
        assert np.allclose(got_diffs, exp_diffs, atol=1.0e-5)

    # 2c. All-invalid chunk (`w_true_valid_u8 == [0, 0]`) under `truth_slot_ensemble=True`:
    #     returns empty arrays, skips physics, and keeps `truth_slot_branch_counts == [0, 0, 0]`.
    mock_all_bad = _DefMisFilterMock(
        np.array([0, 0], dtype=np.uint8),
        wt_lwm=np.array([0.0, -np.inf], dtype=np.float64),
    )
    diag_bad: dict[str, Any] = {}
    enc_b, w_b, wv_b, tf_b, phys_b, off_b, _ = infonce_cli._finalize_root_chunk(
        mext=mock_all_bad,
        sp=None,
        encode_chunk_jit=_encode_id_jit,
        frozen_actor_dev={},
        sharding=sharding,
        encode_chunk_size=4,
        **_chunk_inputs(2),
        k_neg=k_neg,
        defensive_temp=1.35,
        defensive_frac=0.0,
        b2_logit_bias=0.0,
        seed=8904,
        use_physics_feats=True,
        proposal_mode="defensive_mis",
        truth_slot_ensemble=True,
        out_diag=diag_bad,
    )
    assert enc_b.shape[0] == 0 and w_b.shape == (0, 1 + k_neg, 4, 37)
    assert wv_b.shape == (0, 1 + k_neg) and tf_b.shape == (0,)
    assert phys_b is not None and phys_b.shape == (0, 1 + k_neg, 3, 4)
    assert off_b is not None and off_b.shape == (0, 1 + k_neg)
    assert mock_all_bad.phys_seen_sb == []
    assert diag_bad["n_true_invalid_dropped"] == 2
    assert diag_bad["truth_slot_b_star"].shape == (0,)
    assert diag_bad["truth_slot_branch_counts"].tolist() == [0, 0, 0]

    # 3. `joint_dfa_lpl` + `scarcity_seq`: drops `w_true_valid_u8 == 0` roots before offset calc.
    class _SeqDfaFilterMock:
        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, np.ndarray]:
            n = len(sb_list)
            w = np.zeros((n, 1, 4, 37), dtype=np.uint8)
            for i in range(n):
                w[i, 0, 0, 0] = np.uint8(i + 1)
            return {"worlds_4x37": w, "world_valid": np.ones((n, 1), dtype=np.uint8)}

        def sample_joint_dfa_worlds_batch(
            self, _sp: Any, sb_list: list[bytes], *_args: Any, **kw: Any
        ) -> dict[str, Any]:
            assert str(kw["mode"]) == "scarcity_seq"
            g, k = len(sb_list), int(kw["K"])
            assert g == 3 and k == 2
            return {
                "worlds_4x37": np.zeros((g, k, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, k), dtype=np.uint8),
                "log_weight_f64": np.array(
                    [[52.0, 56.0], [50.0, 51.0], [49.0, 53.5]], dtype=np.float64
                ),
                "w_true_log_w_base_f64": np.array([54.0, 0.0, 51.0], dtype=np.float64),
                "w_true_valid_u8": np.array([1, 0, 1], dtype=np.uint8),
            }

    diag_seq: dict[str, Any] = {}
    enc_s, w_s, _, tf_s, _, off_s, _ = infonce_cli._finalize_root_chunk(
        mext=_SeqDfaFilterMock(),
        sp=None,
        encode_chunk_jit=_encode_id_jit,
        frozen_actor_dev={},
        sharding=sharding,
        encode_chunk_size=4,
        **_chunk_inputs(3),
        k_neg=2,
        defensive_temp=1.35,
        defensive_frac=0.0,
        b2_logit_bias=0.0,
        seed=8905,
        proposal_mode="joint_dfa_lpl",
        joint_dfa_mode="scarcity_seq",
        out_diag=diag_seq,
    )
    assert enc_s.shape == (2, SEQ_LEN, 16) and tf_s.tolist() == [10, 30]
    assert w_s[:, 0, 0, 0].tolist() == [1, 3]
    assert diag_seq["n_true_invalid_dropped"] == 1
    assert off_s is not None and off_s.shape == (2, 3)
    assert np.allclose(off_s[0, 1:] - off_s[0, 0], np.array([-2.0, 2.0]), atol=1.0e-5)
    assert np.allclose(off_s[1, 1:] - off_s[1, 0], np.array([-2.0, 2.5]), atol=1.0e-5)

    # 4. Direct `apply_truth_slot_conditional_ensemble` with `valid_true_mask` + C++ event keys.
    w_d = np.zeros((4, 8, 4, 37), dtype=np.uint8)
    wv_d = np.ones((4, 8), dtype=np.uint8)
    sw_d = {
        "branch_id_u8": np.broadcast_to(
            np.array([0, 0, 0, 0, 1, 1, 2, 2], dtype=np.uint8)[None, :], (4, 8)
        ).copy(),
        "p_e_f64": np.array([0.0, 0.25, 0.0, 0.25], dtype=np.float64),
        "p_v_f64": np.array([0.0, 0.10, 0.0, 0.10], dtype=np.float64),
        "w_true_in_e_u8": np.array([1, 1, 1, 0], dtype=np.uint8),
        "w_true_in_v_u8": np.array([1, 1, 1, 0], dtype=np.uint8),
    }
    _, _, _, diag_vm = infonce_cli.apply_truth_slot_conditional_ensemble(
        w_d,
        wv_d,
        sw_d,
        valid_true_mask=np.array([False, True, False, True], dtype=np.bool_),
        rng=8906,
    )
    assert np.array_equal(diag_vm["resp_probs"][[0, 2]], np.zeros((2, 3), dtype=np.float64))
    assert diag_vm["b_star"][[0, 2]].tolist() == [255, 255]
    assert int(diag_vm["b_star"][3]) == 0
    assert int(np.sum(diag_vm["truth_slot_branch_counts"])) == 2
    assert np.array_equal(diag_vm["branch_replace_counts"], diag_vm["truth_slot_branch_counts"])
    assert abs(float(np.sum(diag_vm["branch_replace_fracs"])) - 1.0) < 1.0e-12

    # 5. End-to-end `collect_infonce_roots` records `n_true_invalid_dropped` & clean
    #    `truth_slot_branch_counts` in `out_aux`.
    class _MiniPool:
        def __init__(self) -> None:
            self.tick = 0
            tok = np.zeros((2, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
            tok[:, infonce_cli._TOK_MATCH_ROW, infonce_cli._TOK_MATCH_COL_OPP_RIICHI_ANY] = (
                np.uint16(0x3F80)
            )
            self._view = {
                "tok_pub_pad128_u16": tok,
                "events_u32": np.zeros((2, MAX_EVENTS_V72), dtype=np.uint32),
                "event_lens": np.ones((2,), dtype=np.int32),
                "legal_counts": np.full((2,), 3, dtype=np.int32),
                "cand_action_id_bk": np.zeros((2, 4), dtype=np.int32),
                "desc_bk": np.zeros((2, 4, 8), dtype=np.int8),
            }

        def views(self, _c: int) -> dict[str, np.ndarray]:
            return self._view

        def get_state_bytes(self, _c: int, g: int) -> bytes:
            return f"r{g}".encode("ascii")

        def step_and_encode(self, *_args: Any, **_kwargs: Any) -> None:
            self.tick += 1

    class _MiniRunner:
        def step_actions(
            self, _pool: Any, _c: int, _view: Any, rng_key: jax.Array, **_kw: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, jax.Array]:
            return (
                np.zeros((2,), dtype=np.int32),
                np.array([0, 1], dtype=np.int32),
                np.full((2, 4, 37), 0.25, dtype=np.float32),
                np.full((2, 3, 34), 0.1, dtype=np.float32),
                rng_key,
            )

    aux_collect: dict[str, Any] = {}
    mock_collect = _DefMisFilterMock(
        np.array([1, 0], dtype=np.uint8),
        wt_lwm=np.array([55.0, 0.0], dtype=np.float64),
        emit_cpp_events=True,
        wt_in_e=np.array([0, 1], dtype=np.uint8),
        wt_in_v=np.array([0, 1], dtype=np.uint8),
    )
    enc_c, w_c, wv_c, _, _, _, _ = infonce_cli.collect_infonce_roots(
        mext=mock_collect,
        pool=_MiniPool(),
        sp=None,
        runner=_MiniRunner(),  # type: ignore[arg-type]
        encode_chunk_jit=_encode_id_jit,
        frozen_actor_dev={},
        sharding=sharding,
        encode_chunk_size=2,
        target_roots=2,
        k_neg=k_neg,
        defensive_temp=1.35,
        defensive_frac=0.0,
        b2_logit_bias=0.0,
        np_rng=np.random.default_rng(8907),
        rng_key=jax.random.PRNGKey(8907),
        explore=False,
        num_cohorts=1,
        batch_per_cohort=2,
        seed_salt=8907,
        proposal_mode="defensive_mis",
        truth_slot_ensemble=True,
        out_aux=aux_collect,
    )
    assert enc_c.shape[0] == 2 and w_c.shape == (2, 1 + k_neg, 4, 37)
    assert wv_c.shape == (2, 1 + k_neg)
    assert aux_collect["n_true_invalid_dropped"] == 1
    assert aux_collect["truth_slot_branch_counts"].tolist() == [2, 0, 0]
    assert aux_collect["score_offset_f32"].shape == (2, 1 + k_neg)


def main() -> int:
    for fn in (
        test_infonce_param_count_shape_determinism_dropout_and_grads,
        test_infonce_save_load_roundtrip_bit_exact,
        test_infonce_loss_drops_and_masks_duplicate_negatives,
        test_vpub_frozen_backbone_policy_bit_identical_and_simbav2_norms,
        test_forbidden_eval_seeds_rejected,
        test_vpub_v73_e2e_selfplay_mixed_opp_and_tok_ext_sensitivity,
        test_infonce_v73_e2e_save_load_metadata_and_tok_ext_sensitivity,
        test_rank1_physics_augmented_infonce_e2e_and_serve,
        test_infonce_wave24_defensive_frac_default_and_dup_frac_masking,
        test_infonce_wave24_mirror_mixed_ratio_and_uniform_persistent_opps,
        test_wave74b_lean109_duplicate_multiplicity_unbiasedness,
        test_wave74b_lean111_defensive_mis_offset_and_k_ord_floor,
        test_wave74b_lean110_clamping_nan_safety_and_unconditional_metrics,
        test_wave82b_lean107_108_besag_clifford_slot0_unbiasedness_and_wiring,
        test_wave84a_neal_truth_slot_conditional_ensemble_and_warning_fix,
        test_wave89a_filter_w_true_invalid_before_truth_slot_and_offsets,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
