"""Fast pure-CPU unit tests for Path C4 `V_pub` trainer & Path C1 InfoNCE rescorer.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    python3 scripts/_mem_guard.py -- pytest -q hydra3_tpu/tests/test_vpub_and_infonce.py
"""

from __future__ import annotations

# ruff: noqa: E402
import math
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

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
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp
import numpy as np
import train_infonce_rescorer_tpu as infonce_cli  # type: ignore[import-not-found]
import train_vpub_tpu as vpub_cli  # type: ignore[import-not-found]
from hydra3_tpu.config import (
    MAX_EVENTS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    payoff_vector,
)
from hydra3_tpu.infonce_rescorer import (
    InfoNCERescorerConfig,
    _sdpa_bf16,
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
from hydra3_tpu.safetensors_io import count_params, expected_param_specs, init_model_params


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


def main() -> int:
    for fn in (
        test_infonce_param_count_shape_determinism_dropout_and_grads,
        test_infonce_save_load_roundtrip_bit_exact,
        test_infonce_loss_drops_and_masks_duplicate_negatives,
        test_vpub_frozen_backbone_policy_bit_identical_and_simbav2_norms,
        test_forbidden_eval_seeds_rejected,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
