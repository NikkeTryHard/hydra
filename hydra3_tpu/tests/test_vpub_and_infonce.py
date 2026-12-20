"""Fast pure-CPU unit tests for Path C4 `V_pub` trainer & Path C1 InfoNCE rescorer.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    python3 scripts/_mem_guard.py -- pytest -q hydra3_tpu/tests/test_vpub_and_infonce.py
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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "scripts"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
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
    """Verify duplicate-negative exclusion + clean InfoNCE loss drop over 10 optimizer steps."""
    # 1. Exact duplicate-negative masking test.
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
    sc_b = sc_a.at[0, 1].set(jnp.float32(1.0e4))  # huge score on masked duplicate negative!
    loss_a, m_a = infonce_loss_and_metrics(sc_a, dup_neg_mask=dup_mask, label_smoothing=0.02)
    loss_b, m_b = infonce_loss_and_metrics(sc_b, dup_neg_mask=dup_mask, label_smoothing=0.02)
    assert abs(float(loss_a) - float(loss_b)) < 1.0e-6, (
        f"Masked duplicate negative leaked into loss: {float(loss_a)} vs {float(loss_b)}"
    )
    assert float(m_a["mean_true_rank"]) == float(m_b["mean_true_rank"])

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
        wire_version: int = WIRE_VERSION_V72,
    ) -> V72ModelConfig:
        if name == "tiny":
            return cls(
                preset="tiny",
                width=64,
                depth=1,
                heads=1,
                ff_dim=128,
                is_priv_qcritic=is_priv_qcritic,
                enable_qboost_4seat=enable_qboost_4seat,
                enable_graph_bias=enable_graph_bias,
                wire_version=int(wire_version),
            )
        return orig_from_preset(
            name,
            is_priv_qcritic=is_priv_qcritic,
            enable_qboost_4seat=enable_qboost_4seat,
            enable_graph_bias=enable_graph_bias,
            wire_version=wire_version,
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
        assert bool(np.all(phys_cpp[..., 3] == 0)), "Reserved word3 must be zero"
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
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
