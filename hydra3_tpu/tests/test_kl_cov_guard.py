"""Unit tests for the opt-in KL-Cov / Clip-Cov surgical entropy-collapse guard (arXiv:2505.22617).

Fast CPU-only verification covering:
  1. V72RlConfig opt-in defaults, mode validation ("clip_cov" | "ema" | "old"), strict bound
     validation (including clip_cov coef <= 1.0 and fail-fast on mode="old" under locked
     ppo_epochs=1, num_minibatches=1), plus actor_minibatch_loss fail-closed on ema_logp=None.
  2. Bit-exact zero-diff parity (atol=0, rtol=0) AND strict absence of kl_cov_* aux keys when
     disabled (kl_cov_frac=0.0 or kl_cov_coef=0.0) across dense [B, 32] and ragged [max_TC].
  3. Exact top-k positive-covariance selection weights strictly over valid_mask: zero leakage from
     padded/NaN/Inf tokens, negative-cov exclusion, fractional weight scaling when
     frac * n_valid < 1.0 (sum(top_weight) / n_valid == frac with zero small-batch overshoot),
     permutation invariance, and upfront shape validation.
  4. Genuine on-policy (theta == theta_old, ppo_epochs=1, num_minibatches=1) verification proving:
     - "old" raises ValueError in V72RlConfig;
     - "clip_cov" and "ema" both produce strictly nonzero, selective gradient damping on top-cov
       tokens while leaving low/negative-covariance token gradients untouched (dense + ragged).
  5. Zero NaN/Inf forward and gradient values under n_valid == 0, all-negative covariance,
     exact positive/zero ties, extreme uncapped logits, and explicit valid-action old_lp/ema_lp
     == -inf double-where regression inside actor_minibatch_loss.
  6. Multi-minibatch "old" mode selective gradient damping vs global entropy bonus, linear scaling
     in kl_cov_coef, and dense vs ragged parity.
  7. Static-shape jax.jit compilation across varying dynamic n_valid counts for all 3 modes.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_TPU_ROOT = Path(__file__).resolve().parents[1]
if str(_TPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_ROOT))

from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig  # noqa: E402
from hydra3_tpu.model import forward_model  # noqa: E402
from hydra3_tpu.rl_loss import (  # noqa: E402
    actor_minibatch_loss,
    compute_kl_cov_penalty,
    kl_cov_selection_mask,
    kl_cov_selection_weights,
)
from hydra3_tpu.safetensors_io import init_model_params  # noqa: E402
from hydra3_tpu.trainer import (  # noqa: E402
    _aggregate_actor_aux_host,
    _kl_cov_needs_ema,
    _needs_actor_ema_sweep,
)


def _load_train_tpu_v72_module() -> Any:
    """Load `hydra3_tpu/scripts/train_tpu_v72.py` without executing `main()`."""
    mod_name = "train_tpu_v72_kl_cov_test"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    script_path = _TPU_ROOT / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_actor_cfg(*, logit_softcap: float = 18.0) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_kl_cov",
        width=128,
        depth=1,
        heads=2,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        enable_dist_q_rank4=False,
        logit_softcap=logit_softcap,
    )


def _make_dense_batch(
    *,
    b_sz: int = 8,
    seed: int = 115,
    lc_vals: list[int] | None = None,
    hero_vals: list[bool] | None = None,
    old_lp_bk_override: np.ndarray | None = None,
    ema_lp_bk_override: np.ndarray | None = None,
    chosen_local_override: np.ndarray | None = None,
    adv_td_override: np.ndarray | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    lcs = np.asarray(
        lc_vals if lc_vals is not None else [4, 5, 3, 6, 4, 3, 5, 4][:b_sz],
        dtype=np.int32,
    )
    assert lcs.shape == (b_sz,)
    hero = np.asarray(
        hero_vals if hero_vals is not None else [True] * b_sz,
        dtype=np.bool_,
    )
    assert hero.shape == (b_sz,)

    tok = rng.normal(0.0, 0.35, (b_sz, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    ev = np.zeros((b_sz, 72), dtype=np.uint32)
    el = np.ones((b_sz,), dtype=np.int32)
    desc_bk = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    old_lp = np.full((b_sz, 32), -1.0e30, dtype=np.float32)
    ema_lp = np.full((b_sz, 32), -1.0e30, dtype=np.float32)
    q_priv = np.zeros((b_sz, 32), dtype=np.float32)
    chosen = np.zeros((b_sz,), dtype=np.int32)

    for b in range(b_sz):
        lc = int(lcs[b])
        for k in range(lc):
            desc_bk[b, k, 0] = 1
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = k % 34
        if lc > 0:
            raw_old = rng.normal(0.0, 1.2, size=(lc,)).astype(np.float32)
            raw_old -= np.max(raw_old)
            old_lp[b, :lc] = raw_old - np.log(np.sum(np.exp(raw_old)))
            raw_ema = rng.normal(0.0, 0.6, size=(lc,)).astype(np.float32)
            raw_ema -= np.max(raw_ema)
            ema_lp[b, :lc] = raw_ema - np.log(np.sum(np.exp(raw_ema)))
            q_priv[b, :lc] = rng.normal(0.0, 0.2, size=(lc,)).astype(np.float32)
            chosen[b] = int(rng.integers(0, lc))

    if old_lp_bk_override is not None:
        old_lp = np.asarray(old_lp_bk_override, dtype=np.float32)
    if ema_lp_bk_override is not None:
        ema_lp = np.asarray(ema_lp_bk_override, dtype=np.float32)
    if chosen_local_override is not None:
        chosen = np.asarray(chosen_local_override, dtype=np.int32)
    adv_td = (
        np.asarray(adv_td_override, dtype=np.float32)
        if adv_td_override is not None
        else rng.normal(0.0, 0.8, size=(b_sz,)).astype(np.float32)
    )

    return {
        "tokens_bf16": jnp.asarray(tok, dtype=jnp.bfloat16),
        "events_u32": jnp.asarray(ev),
        "event_lens": jnp.asarray(el),
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lcs),
        "chosen_local": jnp.asarray(chosen),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(ema_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(adv_td),
        "hero_mask": jnp.asarray(hero),
        "rank4_soft_tgt": jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((b_sz,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((b_sz,), dtype=jnp.float32),
        "b1_target_u8": jnp.ones((b_sz, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.0),
        "ent_scale": jnp.float32(0.0),
        "skip_actor_value_head": True,
    }


def _dense_to_ragged(batch: dict[str, Any]) -> dict[str, Any]:
    desc_bk = np.asarray(batch["desc_bk"])
    lcs = np.asarray(batch["legal_counts"], dtype=np.int32)
    ch_local = np.asarray(batch["chosen_local"], dtype=np.int32)
    old_bk = np.asarray(batch["old_logp"])
    ema_bk = None if batch["ema_logp"] is None else np.asarray(batch["ema_logp"])
    q_bk = np.asarray(batch["q_priv"])
    b_sz = int(lcs.shape[0])
    total_cands = max(1, int(np.sum(lcs)))
    tc_pad = total_cands + 4

    desc_i8 = np.full((tc_pad, 16), -1, dtype=np.int8)
    gid = np.full((tc_pad,), b_sz, dtype=np.int32)
    old_flat = np.full((tc_pad,), -1.0e30, dtype=np.float32)
    ema_flat = np.full((tc_pad,), -1.0e30, dtype=np.float32)
    q_flat = np.zeros((tc_pad,), dtype=np.float32)
    ch_flat = np.zeros((b_sz,), dtype=np.int32)

    cur = 0
    for b in range(b_sz):
        lc = int(lcs[b])
        if lc > 0:
            desc_i8[cur : cur + lc] = desc_bk[b, :lc]
            gid[cur : cur + lc] = b
            old_flat[cur : cur + lc] = old_bk[b, :lc]
            if ema_bk is not None:
                ema_flat[cur : cur + lc] = ema_bk[b, :lc]
            q_flat[cur : cur + lc] = q_bk[b, :lc]
            ch_flat[b] = cur + int(ch_local[b])
            cur += lc
        else:
            ch_flat[b] = 0

    rag = dict(batch)
    rag.pop("desc_bk")
    rag.pop("chosen_local")
    rag["desc_i8"] = jnp.asarray(desc_i8)
    rag["cand_game_id"] = jnp.asarray(gid)
    rag["chosen_flat"] = jnp.asarray(ch_flat)
    rag["old_logp"] = jnp.asarray(old_flat)
    rag["ema_logp"] = None if ema_bk is None else jnp.asarray(ema_flat)
    rag["q_priv"] = jnp.asarray(q_flat)
    return rag


def _compute_on_policy_logp_bk(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    batch: dict[str, Any],
) -> jax.Array:
    """Forward `params` to obtain exact on-policy `log_softmax(action_logits)` [B, 32]."""
    out = forward_model(
        params,
        cfg,
        batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out.action_logits is not None
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < batch["legal_counts"].astype(jnp.int32)[:, None]
    masked = jnp.where(valid_bk, out.action_logits.astype(jnp.float32), jnp.float32(-1.0e30))
    return jnp.where(valid_bk, jax.nn.log_softmax(masked, axis=-1), jnp.float32(-1.0e30))


def test_config_defaults_and_bounds() -> None:
    """V72RlConfig defaults KL-Cov off and enforces mode, coef, and on-policy no-op guards."""
    cfg_default = V72RlConfig()
    assert cfg_default.kl_cov_frac == 0.0
    assert cfg_default.kl_cov_coef == 0.0
    assert cfg_default.kl_cov_mode == "clip_cov"

    for ok_kw in (
        {"kl_cov_frac": 0.0, "kl_cov_coef": 0.0},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 1.0, "kl_cov_mode": "clip_cov"},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 0.5, "kl_cov_mode": "CLIP_COV"},
        {"kl_cov_frac": 1.0, "kl_cov_coef": 0.0, "kl_cov_mode": "clip_cov"},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 2.5, "kl_cov_mode": "ema"},
        {"kl_cov_frac": 0.0, "kl_cov_coef": 2.5, "kl_cov_mode": "old"},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 0.0, "kl_cov_mode": "old"},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 1.0, "kl_cov_mode": "old", "ppo_epochs": 2},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 1.0, "kl_cov_mode": "old", "num_minibatches": 2},
    ):
        cfg_ok = V72RlConfig(**ok_kw)
        assert cfg_ok.kl_cov_frac == ok_kw["kl_cov_frac"]
        assert cfg_ok.kl_cov_coef == ok_kw["kl_cov_coef"]
        if "kl_cov_mode" in ok_kw:
            assert cfg_ok.kl_cov_mode == str(ok_kw["kl_cov_mode"]).lower()

    for bad_kw in (
        {"kl_cov_frac": -1.0e-6},
        {"kl_cov_frac": 1.0001},
        {"kl_cov_frac": float("nan")},
        {"kl_cov_frac": float("inf")},
        {"kl_cov_frac": float("-inf")},
        {"kl_cov_coef": -1.0e-6},
        {"kl_cov_coef": float("nan")},
        {"kl_cov_coef": float("inf")},
        {"kl_cov_coef": float("-inf")},
        {"kl_cov_mode": "unknown"},
        # clip_cov enforces coef in [0.0, 1.0]
        {"kl_cov_mode": "clip_cov", "kl_cov_coef": 1.01},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 1.5, "kl_cov_mode": "clip_cov"},
        # mode="old" MUST fail fast when ppo_epochs == 1 and num_minibatches == 1
        {
            "kl_cov_mode": "old",
            "kl_cov_frac": 0.002,
            "kl_cov_coef": 1.0,
            "ppo_epochs": 1,
            "num_minibatches": 1,
        },
    ):
        raised = False
        try:
            V72RlConfig(**bad_kw)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for V72RlConfig({bad_kw})"

    # actor_minibatch_loss fails closed when kl_cov_mode="ema" is active and ema_logp is None.
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1150)
    batch_no_ema = _make_dense_batch(b_sz=4, seed=1150)
    batch_no_ema["ema_logp"] = None
    rl_ema_active = V72RlConfig(
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.0,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        dr_control_variate=False,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_cov_frac=0.25,
        kl_cov_coef=1.0,
        kl_cov_mode="ema",
    )
    raised_ema = False
    try:
        actor_minibatch_loss(params, cfg, rl_ema_active, **batch_no_ema)
    except ValueError:
        raised_ema = True
    assert raised_ema, "Expected ValueError for kl_cov_mode='ema' with ema_logp=None"


def test_bit_exact_disabled_parity() -> None:
    """Disabled KL-Cov matches HEAD bit-for-bit (atol=0, rtol=0) and omits kl_cov_* aux keys."""
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1151)
    dense_batch = _make_dense_batch(b_sz=8, seed=1152, lc_vals=[4, 5, 1, 6, 4, 3, 5, 2])
    ragged_batch = _dense_to_ragged(dense_batch)

    base_kw: dict[str, Any] = {
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.01,
        "ent_cat_weights": (0.0, 0.0, 0.0, 0.0),
        "dr_control_variate": False,
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
    }
    rl_ref = V72RlConfig(**base_kw)
    disabled_variants = (
        ("clip_zero_coef", V72RlConfig(**base_kw, kl_cov_frac=0.25, kl_cov_coef=0.0)),
        ("clip_zero_frac", V72RlConfig(**base_kw, kl_cov_frac=0.0, kl_cov_coef=0.5)),
        (
            "ema_zero_frac",
            V72RlConfig(**base_kw, kl_cov_frac=0.0, kl_cov_coef=2.0, kl_cov_mode="ema"),
        ),
        (
            "old_zero_coef",
            V72RlConfig(**base_kw, kl_cov_frac=0.25, kl_cov_coef=0.0, kl_cov_mode="old"),
        ),
    )

    for batch_kind, batch in (("dense", dense_batch), ("ragged", ragged_batch)):
        (l_ref, aux_ref), g_ref = jax.value_and_grad(
            lambda p, b=batch: actor_minibatch_loss(p, cfg, rl_ref, **b), has_aux=True
        )(params)
        for key in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
            assert key not in aux_ref, f"Disabled aux must omit {key} ({batch_kind})"

        for label, rl_dis in disabled_variants:
            (l_dis, aux_dis), g_dis = jax.value_and_grad(
                lambda p, b=batch, r=rl_dis: actor_minibatch_loss(p, cfg, r, **b), has_aux=True
            )(params)
            np.testing.assert_array_equal(np.asarray(l_dis), np.asarray(l_ref))
            assert set(aux_dis) == set(aux_ref)
            for k_aux, v_ref in aux_ref.items():
                np.testing.assert_array_equal(np.asarray(aux_dis[k_aux]), np.asarray(v_ref))
            for k_p in params:
                np.testing.assert_array_equal(
                    np.asarray(g_dis[k_p]),
                    np.asarray(g_ref[k_p]),
                    err_msg=f"Bit-exact grad drift ({batch_kind}, {label}) on {k_p}",
                )


def test_selection_weights_top_k_fractional_and_shape_validation() -> None:
    """Exact top-k positive-cov selection, fractional small-batch scaling, and shape checks."""
    # Upfront shape mismatch checks (even when frac == 0.0 / coef == 0.0).
    a4 = jnp.zeros((4,), dtype=jnp.float32)
    a22 = jnp.zeros((2, 2), dtype=jnp.float32)
    b4 = jnp.ones((4,), dtype=jnp.bool_)
    for fn_call in (
        lambda: kl_cov_selection_weights(a4, a22, b4, kl_cov_frac=0.0),
        lambda: kl_cov_selection_weights(a4, a4, b4.reshape(2, 2), kl_cov_frac=0.25),
        lambda: kl_cov_selection_mask(a22, a4, b4, kl_cov_frac=0.25),
        lambda: compute_kl_cov_penalty(a4, a4, a22, b4, kl_cov_frac=0.0, kl_cov_coef=0.0),
        lambda: compute_kl_cov_penalty(a4, a22, a4, b4, kl_cov_frac=0.25, kl_cov_coef=1.0),
    ):
        raised = False
        try:
            fn_call()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on shape mismatch"

    # 6 valid tokens + 4 invalid padded tokens (including extreme/NaN/Inf sentinels).
    # Valid sums: sum(old_lp[0:6]) = -6.0 -> mean = -1.0; sum(adv[0:6]) = 0.0 -> mean = 0.0.
    # Expected valid covs:
    #   idx 0: (+0.9)*(+3.0) = +2.70  (rank 1, positive)
    #   idx 1: (-0.8)*(-2.0) = +1.60  (rank 2, positive)
    #   idx 2: (+0.5)*(+1.0) = +0.50  (rank 4, positive)
    #   idx 3: (+0.2)*(-0.5) = -0.10  (negative -> entropy-increasing, never selected)
    #   idx 4: (-0.4)*(+0.5) = -0.20  (negative -> entropy-increasing, never selected)
    #   idx 5: (-0.4)*(-2.0) = +0.80  (rank 3, positive)
    old_lp = jnp.array(
        [-0.1, -1.8, -0.5, -0.8, -1.4, -1.4, 1.0e6, float("nan"), float("inf"), -1.0e6],
        dtype=jnp.float32,
    )
    adv = jnp.array(
        [3.0, -2.0, 1.0, -0.5, 0.5, -2.0, 1.0e6, float("nan"), float("inf"), -1.0e6],
        dtype=jnp.float32,
    )
    valid = jnp.array(
        [True, True, True, True, True, True, False, False, False, False],
        dtype=jnp.bool_,
    )
    expected_cov = np.array([2.70, 1.60, 0.50, -0.10, -0.20, 0.80, 0.0, 0.0, 0.0, 0.0], np.float32)

    # frac = 1/3 -> frac * n_valid = 2.0 -> exact top 2 positive valid indices {0, 1} with weight 1.0
    w2, cov2 = kl_cov_selection_weights(old_lp, adv, valid, kl_cov_frac=1.0 / 3.0)
    np.testing.assert_allclose(np.asarray(cov2), expected_cov, atol=1.0e-5)
    np.testing.assert_array_equal(
        np.asarray(w2),
        np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    # frac = 0.5 -> round(6 * 0.5) = 3 -> exact top 3 positive valid indices {0, 1, 5}
    mask3, _ = kl_cov_selection_mask(old_lp, adv, valid, kl_cov_frac=0.5)
    np.testing.assert_array_equal(
        np.asarray(mask3),
        np.array([True, True, False, False, False, True, False, False, False, False]),
    )

    # frac = 1.0 -> negative-cov tokens {3, 4} MUST NOT be selected
    mask_all_pos, _ = kl_cov_selection_mask(old_lp, adv, valid, kl_cov_frac=1.0)
    np.testing.assert_array_equal(
        np.asarray(mask_all_pos),
        np.array([True, True, True, False, False, True, False, False, False, False]),
    )

    # P1 fractional weight check: frac * n_valid = 0.25 (n_valid=6, frac=0.25/6)
    frac_sub = 0.25 / 6.0
    w_sub, _ = kl_cov_selection_weights(old_lp, adv, valid, kl_cov_frac=frac_sub)
    expected_w_sub = np.array([0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(w_sub), expected_w_sub, rtol=1.0e-6, atol=1.0e-6)
    assert math.isclose(float(jnp.sum(w_sub)) / 6.0, frac_sub, rel_tol=1.0e-6, abs_tol=1.0e-7)

    kl_vals = jnp.array([0.4, 0.2, 0.9, 5.0, 7.0, 0.3, 100.0, 200.0, 300.0, 400.0], jnp.float32)
    loss_sub, met_sub = compute_kl_cov_penalty(
        old_lp, adv, kl_vals, valid, kl_cov_frac=frac_sub, kl_cov_coef=1.5
    )
    assert math.isclose(float(loss_sub), 1.5 * (0.25 * 0.4) / 6.0, rel_tol=1.0e-6, abs_tol=1.0e-7)
    assert math.isclose(float(met_sub["kl_cov_active_frac"]), frac_sub, rel_tol=1.0e-6)
    assert math.isclose(float(met_sub["kl_cov_pos_cov_mean"]), 2.70, rel_tol=1.0e-5)

    # P1 realistic 1v3 league microbatch check: B=512, n_valid=435, frac=0.001 -> mass=0.435
    rng_lg = np.random.default_rng(118)
    old_lg = jnp.asarray(rng_lg.normal(-1.0, 0.8, size=(512,)).astype(np.float32))
    adv_lg = jnp.asarray(rng_lg.normal(0.0, 1.0, size=(512,)).astype(np.float32))
    val_lg = jnp.arange(512) < 435
    w_lg, _ = kl_cov_selection_weights(old_lg, adv_lg, val_lg, kl_cov_frac=0.001)
    assert math.isclose(float(jnp.sum(w_lg)), 0.435, rel_tol=1.0e-5, abs_tol=1.0e-6)
    assert math.isclose(float(jnp.sum(w_lg)) / 435.0, 0.001, rel_tol=1.0e-5, abs_tol=1.0e-7)

    # Exact token-mean penalty scaling and permutation invariance on 2D [2, 5] layout.
    loss_1d, met_1d = compute_kl_cov_penalty(
        old_lp, adv, kl_vals, valid, kl_cov_frac=1.0 / 3.0, kl_cov_coef=1.5
    )
    expected_loss = 1.5 * (0.4 + 0.2) / 6.0
    assert math.isclose(float(loss_1d), expected_loss, rel_tol=1.0e-6, abs_tol=1.0e-6)
    assert math.isclose(float(met_1d["kl_cov_active_frac"]), 2.0 / 6.0, rel_tol=1.0e-6)
    assert math.isclose(float(met_1d["kl_cov_pos_cov_mean"]), 0.5 * (2.70 + 1.60), rel_tol=1.0e-5)

    perm = np.array([7, 5, 1, 8, 3, 0, 9, 2, 6, 4], dtype=np.int32)
    loss_2d, met_2d = compute_kl_cov_penalty(
        old_lp[perm].reshape(2, 5),
        adv[perm].reshape(2, 5),
        kl_vals[perm].reshape(2, 5),
        valid[perm].reshape(2, 5),
        kl_cov_frac=1.0 / 3.0,
        kl_cov_coef=1.5,
    )
    assert math.isclose(float(loss_2d), float(loss_1d), rel_tol=1.0e-6, abs_tol=1.0e-6)
    for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        assert math.isclose(float(met_2d[k_m]), float(met_1d[k_m]), rel_tol=1.0e-6, abs_tol=1.0e-6)


def test_on_policy_theta_eq_old_clip_cov_and_ema() -> None:
    """Under strict 1-step on-policy (theta == theta_old, ep=1, mb=1), clip_cov & ema actively damp."""
    # 1. Exact logit-space on-policy check (logits_new == logits_old):
    #    - clip_cov damps top-cov tokens' PPO gradients by (1 - coef * top_weight) and leaves
    #      low/negative-cov token gradients BIT-EXACT unchanged.
    #    - ema applies nonzero Forward-KL(pi_ema || pi_new) damping ONLY on top-cov tokens and
    #      leaves low/negative-cov token gradients BIT-EXACT unchanged.
    b_sz = 8
    chosen = jnp.zeros((b_sz,), dtype=jnp.int32)
    valid = jnp.ones((b_sz,), dtype=jnp.bool_)
    logits_onpol = jnp.array(
        [
            [2.0, 0.0, 0.0, 0.0],  # high p(a0), high +adv -> top 1 +cov
            [1.6, 0.0, 0.0, 0.0],  # high p(a0), high +adv -> top 2 +cov
            [-0.5, 0.5, 0.5, 0.5],  # low p(a0), +adv -> negative cov
            [-0.6, 0.5, 0.5, 0.5],  # low p(a0), +adv -> negative cov
            [-0.2, 0.2, 0.2, 0.2],  # low p(a0), slight -adv -> small +cov
            [-0.1, 0.2, 0.2, 0.2],  # low p(a0), slight -adv -> small +cov
            [1.2, 0.0, 0.0, 0.0],  # high p(a0), -adv -> negative cov
            [1.0, 0.0, 0.0, 0.0],  # high p(a0), -adv -> negative cov
        ],
        dtype=jnp.float32,
    )
    old_lp_bk = jax.nn.log_softmax(logits_onpol, axis=-1)
    ch_old_lp = old_lp_bk[jnp.arange(b_sz), chosen]
    # Slightly less confident EMA policy (represents lagged R-NaD anchor before recent sharpening).
    ema_lp_bk = jax.nn.log_softmax(logits_onpol * jnp.float32(0.5), axis=-1)
    p_ema_bk = jnp.exp(ema_lp_bk)
    adv = jnp.array([2.5, 2.0, 0.8, 0.6, -0.1, -0.1, -2.5, -3.2], dtype=jnp.float32)

    top_w, _ = kl_cov_selection_weights(ch_old_lp, adv, valid, kl_cov_frac=0.25)
    np.testing.assert_array_equal(
        np.asarray(top_w),
        np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    def _ppo_per_row(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        ch_lp = lp[jnp.arange(b_sz), chosen]
        ratio = jnp.exp(ch_lp - ch_old_lp)
        surr = jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.28) * adv)
        return -surr

    g_ppo = np.asarray(jax.grad(lambda z: jnp.mean(_ppo_per_row(z)))(logits_onpol))
    g_clip_half = np.asarray(
        jax.grad(lambda z: jnp.mean(_ppo_per_row(z) * (1.0 - 0.5 * top_w)))(logits_onpol)
    )
    g_clip_full = np.asarray(
        jax.grad(lambda z: jnp.mean(_ppo_per_row(z) * (1.0 - 1.0 * top_w)))(logits_onpol)
    )

    def _ppo_plus_ema_cov(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        kl_ema = jnp.sum(p_ema_bk * (ema_lp_bk - lp), axis=-1)
        l_kc, _ = compute_kl_cov_penalty(
            ch_old_lp, adv, kl_ema, valid, kl_cov_frac=0.25, kl_cov_coef=1.0
        )
        return jnp.mean(_ppo_per_row(z)) + l_kc

    g_ema_cov = np.asarray(jax.grad(_ppo_plus_ema_cov)(logits_onpol))

    for idx in (0, 1):
        np.testing.assert_allclose(g_clip_half[idx], 0.5 * g_ppo[idx], rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_array_equal(g_clip_full[idx], np.zeros((4,), dtype=np.float32))
        delta_ema = g_ema_cov[idx] - g_ppo[idx]
        # EMA is less peaked than logits_onpol, so Forward-KL(pi_ema || pi_new) opposes PPO push.
        assert float(np.dot(delta_ema, g_ppo[idx])) < 0.0, (idx, delta_ema, g_ppo[idx])
        assert float(np.linalg.norm(g_ema_cov[idx])) < float(np.linalg.norm(g_ppo[idx]))
    for idx in range(2, b_sz):
        np.testing.assert_array_equal(g_clip_half[idx], g_ppo[idx])
        np.testing.assert_array_equal(g_clip_full[idx], g_ppo[idx])
        np.testing.assert_array_equal(g_ema_cov[idx], g_ppo[idx])

    # 2. End-to-end actor_minibatch_loss with TRUE on-policy old_logp from forward_model(params)!
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1181)
    params = {**params, "scorer.w_out": params["scorer.w_out"] * jnp.float32(10.0)}
    params_ema = init_model_params(cfg, seed=1182)
    params_ema = {**params_ema, "scorer.w_out": params_ema["scorer.w_out"] * jnp.float32(5.0)}

    dense_base = _make_dense_batch(b_sz=8, seed=1183, lc_vals=[4, 5, 3, 6, 4, 3, 5, 4])
    onpol_old_lp = _compute_on_policy_logp_bk(params, cfg, dense_base)
    onpol_ema_lp = _compute_on_policy_logp_bk(params_ema, cfg, dense_base)
    dense_onpol = {**dense_base, "old_logp": onpol_old_lp, "ema_logp": onpol_ema_lp}
    ragged_onpol = _dense_to_ragged(dense_onpol)

    common_onpol: dict[str, Any] = {
        "ppo_epochs": 1,
        "num_minibatches": 1,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.0,
        "ent_cat_weights": (0.0, 0.0, 0.0, 0.0),
        "dr_control_variate": False,
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
    }
    rl_base = V72RlConfig(**common_onpol)
    rl_clip = V72RlConfig(
        **common_onpol, kl_cov_frac=0.25, kl_cov_coef=0.75, kl_cov_mode="clip_cov"
    )
    rl_ema = V72RlConfig(**common_onpol, kl_cov_frac=0.25, kl_cov_coef=1.0, kl_cov_mode="ema")
    rl_ema_2x = V72RlConfig(**common_onpol, kl_cov_frac=0.25, kl_cov_coef=2.0, kl_cov_mode="ema")

    (l_base, _), g_base = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_base, **dense_onpol), has_aux=True
    )(params)
    (l_clip, aux_clip), g_clip = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_clip, **dense_onpol), has_aux=True
    )(params)
    (l_clip_rag, aux_clip_rag), g_clip_rag = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_clip, **ragged_onpol), has_aux=True
    )(params)
    (l_ema, aux_ema), g_ema = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_ema, **dense_onpol), has_aux=True
    )(params)
    (l_ema_rag, aux_ema_rag), g_ema_rag = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_ema, **ragged_onpol), has_aux=True
    )(params)
    l_ema_2x, aux_ema_2x = actor_minibatch_loss(params, cfg, rl_ema_2x, **dense_onpol)

    # Confirm genuine on-policy batch: approx_kl ~ 0.0!
    assert abs(float(aux_clip["approx_kl"])) < 1.0e-5

    # clip_cov actively damps on-policy gradients and matches dense vs ragged!
    assert float(aux_clip["kl_cov_loss"]) == 0.0
    assert 0.0 < float(aux_clip["kl_cov_active_frac"]) <= 0.25 + 1.0e-6
    assert float(aux_clip["kl_cov_pos_cov_mean"]) > 0.0
    g_clip_shift = max(float(jnp.max(jnp.abs(g_clip[k] - g_base[k]))) for k in params)
    assert g_clip_shift > 1.0e-4, f"clip_cov must damp on-policy grads, got shift={g_clip_shift}"
    np.testing.assert_allclose(float(l_clip_rag), float(l_clip), rtol=1.0e-5, atol=1.0e-5)
    for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        np.testing.assert_allclose(
            float(aux_clip_rag[k_m]), float(aux_clip[k_m]), rtol=1.0e-5, atol=1.0e-5
        )
    max_clip_rag_diff = max(float(jnp.max(jnp.abs(g_clip_rag[k] - g_clip[k]))) for k in params)
    assert max_clip_rag_diff < 1.0e-4, f"clip_cov dense/ragged grad diff: {max_clip_rag_diff}"

    # ema mode actively damps on-policy gradients via D_KL(pi_ema || pi_new) & scales linearly!
    assert float(aux_ema["kl_cov_loss"]) > 1.0e-5
    assert 0.0 < float(aux_ema["kl_cov_active_frac"]) <= 0.25 + 1.0e-6
    assert float(aux_ema["kl_cov_pos_cov_mean"]) > 0.0
    np.testing.assert_allclose(
        float(l_ema - l_base), float(aux_ema["kl_cov_loss"]), rtol=1.0e-5, atol=1.0e-6
    )
    np.testing.assert_allclose(
        float(aux_ema_2x["kl_cov_loss"]),
        2.0 * float(aux_ema["kl_cov_loss"]),
        rtol=1.0e-5,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        float(l_ema_2x - l_base), 2.0 * float(l_ema - l_base), rtol=1.0e-5, atol=1.0e-6
    )
    g_ema_shift = max(float(jnp.max(jnp.abs(g_ema[k] - g_base[k]))) for k in params)
    assert g_ema_shift > 1.0e-4, f"ema mode must damp on-policy grads, got shift={g_ema_shift}"
    np.testing.assert_allclose(float(l_ema_rag), float(l_ema), rtol=1.0e-5, atol=1.0e-5)
    for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        np.testing.assert_allclose(
            float(aux_ema_rag[k_m]), float(aux_ema[k_m]), rtol=1.0e-5, atol=1.0e-5
        )
    max_ema_rag_diff = max(float(jnp.max(jnp.abs(g_ema_rag[k] - g_ema[k]))) for k in params)
    assert max_ema_rag_diff < 1.0e-4, f"ema mode dense/ragged grad diff: {max_ema_rag_diff}"


def test_edge_cases_zero_nan_inf_grads_and_neg_inf_double_where() -> None:
    """Zero NaN/Inf under n_valid==0, neg-cov, ties, extreme logits, and valid old_lp=-inf."""

    def _loss_and_grad(
        old_lp: jax.Array,
        adv: jax.Array,
        logits: jax.Array,
        old_dist_lp: jax.Array,
        valid: jax.Array,
        *,
        frac: float = 0.25,
        coef: float = 1.0,
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        def _fn(z: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            lp_new = jax.nn.log_softmax(z, axis=-1)
            p_old = jnp.exp(old_dist_lp)
            kl_b = jnp.sum(p_old * (old_dist_lp - lp_new), axis=-1)
            return compute_kl_cov_penalty(
                old_lp, adv, kl_b, valid, kl_cov_frac=frac, kl_cov_coef=coef
            )

        (val, met), grad = jax.value_and_grad(_fn, has_aux=True)(logits)
        return val, met, grad

    b_sz = 6
    logits_base = jnp.linspace(-1.0, 1.0, b_sz * 4, dtype=jnp.float32).reshape(b_sz, 4)
    old_dist_lp = jax.nn.log_softmax(logits_base * 0.5, axis=-1)

    # 1. n_valid == 0 (all invalid, including NaN/Inf old_lp/adv sentinels)
    val0, met0, grad0 = _loss_and_grad(
        jnp.full((b_sz,), float("nan"), dtype=jnp.float32),
        jnp.full((b_sz,), float("inf"), dtype=jnp.float32),
        logits_base,
        old_dist_lp,
        jnp.zeros((b_sz,), dtype=jnp.bool_),
    )
    assert float(val0) == 0.0
    assert float(met0["kl_cov_active_frac"]) == 0.0
    assert float(met0["kl_cov_pos_cov_mean"]) == 0.0
    assert bool(jnp.all(jnp.isfinite(grad0)))
    np.testing.assert_array_equal(np.asarray(grad0), np.zeros((b_sz, 4), dtype=np.float32))

    # 2. All-negative covariance (strictly anti-correlated logp and adv -> entropy-increasing)
    old_lp_neg = jnp.array([-0.1, -0.4, -0.7, -1.3, -1.6, -1.9], dtype=jnp.float32)
    adv_neg = jnp.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=jnp.float32)
    val_neg, met_neg, grad_neg = _loss_and_grad(
        old_lp_neg, adv_neg, logits_base, old_dist_lp, jnp.ones((b_sz,), dtype=jnp.bool_)
    )
    assert float(val_neg) == 0.0
    assert float(met_neg["kl_cov_active_frac"]) == 0.0
    assert float(met_neg["kl_cov_pos_cov_mean"]) == 0.0
    np.testing.assert_array_equal(np.asarray(grad_neg), np.zeros((b_sz, 4), dtype=np.float32))

    # 3. All-identical positive covariance ties (exact IEEE-754 binary floats -> every cov == +0.5)
    old_lp_tie = jnp.array([-0.25, -1.25, -0.25, -1.25, -0.25, -1.25], dtype=jnp.float32)
    adv_tie = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=jnp.float32)
    val_tie, met_tie, grad_tie = _loss_and_grad(
        old_lp_tie, adv_tie, logits_base, old_dist_lp, jnp.ones((b_sz,), dtype=jnp.bool_), frac=0.25
    )
    assert math.isfinite(float(val_tie)) and float(val_tie) > 0.0
    assert math.isclose(float(met_tie["kl_cov_active_frac"]), 1.0, rel_tol=1.0e-6)
    assert math.isclose(float(met_tie["kl_cov_pos_cov_mean"]), 0.5, rel_tol=1.0e-6)
    assert bool(jnp.all(jnp.isfinite(grad_tie)))

    # 4. All-zero covariance ties (constant adv -> cov == 0.0 everywhere -> none selected)
    val_zero, met_zero, grad_zero = _loss_and_grad(
        old_lp_tie,
        jnp.ones((b_sz,), dtype=jnp.float32),
        logits_base,
        old_dist_lp,
        jnp.ones((b_sz,), dtype=jnp.bool_),
    )
    assert float(val_zero) == 0.0
    assert float(met_zero["kl_cov_active_frac"]) == 0.0
    np.testing.assert_array_equal(np.asarray(grad_zero), np.zeros((b_sz, 4), dtype=np.float32))

    # 5. Extreme logits (+500 / -500) -> finite Forward-KL loss and bounded [-1, 1] logit gradient
    logits_ext = jnp.array(
        [
            [500.0, -500.0, 0.0, -250.0],
            [-500.0, 500.0, -100.0, 0.0],
            [400.0, 400.0, -400.0, -400.0],
            [-300.0, 0.0, 300.0, -300.0],
            [250.0, -250.0, 250.0, -250.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    val_ext, _, grad_ext = _loss_and_grad(
        old_lp_tie, adv_tie, logits_ext, old_dist_lp, jnp.ones((b_sz,), dtype=jnp.bool_), frac=0.5
    )
    assert math.isfinite(float(val_ext)) and float(val_ext) > 0.0
    assert bool(jnp.all(jnp.isfinite(grad_ext)))
    assert float(jnp.max(jnp.abs(grad_ext))) <= 1.0 + 1.0e-6

    # 6. End-to-end actor_minibatch_loss with n_valid == 0, extreme uncapped logits, AND
    #    explicit valid-action old_lp == -inf / ema_lp == -inf double-where guard across all modes!
    cfg_uncapped = _tiny_actor_cfg(logit_softcap=0.0)
    params_ext = init_model_params(cfg_uncapped, seed=1156)
    params_ext = {**params_ext, "scorer.w_out": params_ext["scorer.w_out"] * jnp.float32(250.0)}

    base_edge_kw: dict[str, Any] = {
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.0,
        "ent_cat_weights": (0.0, 0.0, 0.0, 0.0),
        "dr_control_variate": False,
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "kl_cov_frac": 0.25,
    }
    mode_cfgs = (
        V72RlConfig(**base_edge_kw, kl_cov_coef=0.8, kl_cov_mode="clip_cov"),
        V72RlConfig(**base_edge_kw, kl_cov_coef=1.0, kl_cov_mode="ema"),
        V72RlConfig(**base_edge_kw, kl_cov_coef=1.0, kl_cov_mode="old", ppo_epochs=2),
    )

    batch_no_hero = _make_dense_batch(b_sz=4, seed=1157, hero_vals=[False, False, False, False])
    batch_lc1 = _make_dense_batch(b_sz=4, seed=1158, lc_vals=[1, 1, 1, 1])
    batch_ext = _make_dense_batch(b_sz=4, seed=1159, lc_vals=[4, 5, 3, 4])

    for rl_m in mode_cfgs:
        (l_nh, aux_nh), g_nh = jax.value_and_grad(
            lambda p, r=rl_m: actor_minibatch_loss(p, cfg_uncapped, r, **batch_no_hero),
            has_aux=True,
        )(params_ext)
        assert float(l_nh) == 0.0
        assert float(aux_nh["kl_cov_loss"]) == 0.0
        assert float(aux_nh["kl_cov_active_frac"]) == 0.0
        assert float(aux_nh["kl_cov_pos_cov_mean"]) == 0.0
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_nh))

        (l_lc1, aux_lc1), g_lc1 = jax.value_and_grad(
            lambda p, r=rl_m: actor_minibatch_loss(p, cfg_uncapped, r, **batch_lc1),
            has_aux=True,
        )(params_ext)
        assert float(l_lc1) == 0.0
        assert float(aux_lc1["kl_cov_loss"]) == 0.0
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_lc1))

        (l_e, aux_e), g_e = jax.value_and_grad(
            lambda p, r=rl_m: actor_minibatch_loss(p, cfg_uncapped, r, **batch_ext),
            has_aux=True,
        )(params_ext)
        assert math.isfinite(float(l_e))
        assert math.isfinite(float(aux_e["kl_cov_loss"]))
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_e))

    # P2-4 explicit regression: valid legal action has old_lp = -inf and ema_lp = -inf
    # (pos_old == False / pos_ema == False on valid slot) -> strictly finite loss & grads!
    old_inf = np.asarray(batch_ext["old_logp"]).copy()
    ema_inf = np.asarray(batch_ext["ema_logp"]).copy()
    ch_arr = np.asarray(batch_ext["chosen_local"], dtype=np.int32)
    lc_arr = np.asarray(batch_ext["legal_counts"], dtype=np.int32)
    for b in range(4):
        other_k = (int(ch_arr[b]) + 1) % int(lc_arr[b])
        old_inf[b, other_k] = -np.inf
        ema_inf[b, other_k] = -np.inf
    batch_neg_inf = {
        **batch_ext,
        "old_logp": jnp.asarray(old_inf, dtype=jnp.float32),
        "ema_logp": jnp.asarray(ema_inf, dtype=jnp.float32),
    }
    rag_neg_inf = _dense_to_ragged(batch_neg_inf)

    cfg_std = _tiny_actor_cfg()
    params_std = init_model_params(cfg_std, seed=1162)
    for rl_m in mode_cfgs:
        for b_kind, b_in in (("dense", batch_neg_inf), ("ragged", rag_neg_inf)):
            (l_inf, aux_inf), g_inf = jax.value_and_grad(
                lambda p, r=rl_m, bi=b_in: actor_minibatch_loss(p, cfg_std, r, **bi),
                has_aux=True,
            )(params_std)
            assert math.isfinite(float(l_inf)), (rl_m.kl_cov_mode, b_kind, l_inf)
            assert math.isfinite(float(aux_inf["kl_cov_loss"])), (rl_m.kl_cov_mode, b_kind)
            assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_inf)), (
                f"Non-finite gradient under valid old_lp/ema_lp == -inf ({rl_m.kl_cov_mode}, {b_kind})"
            )


def test_selective_gradient_damping_old_mode_multi_mb() -> None:
    """Multi-mb KL-Cov ('old') damps ONLY high-positive-cov tokens vs global entropy bonus."""
    b_sz = 8
    chosen = jnp.zeros((b_sz,), dtype=jnp.int32)
    valid = jnp.ones((b_sz,), dtype=jnp.bool_)

    logits_old = jnp.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [1.6, 0.0, 0.0, 0.0],
            [-0.5, 0.5, 0.5, 0.5],
            [-0.6, 0.5, 0.5, 0.5],
            [-0.2, 0.2, 0.2, 0.2],
            [-0.1, 0.2, 0.2, 0.2],
            [1.2, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    old_lp_bk = jax.nn.log_softmax(logits_old, axis=-1)
    p_old_bk = jnp.exp(old_lp_bk)
    ch_old_lp = old_lp_bk[jnp.arange(b_sz), chosen]
    adv = jnp.array([2.5, 2.0, 0.8, 0.6, -0.1, -0.1, -2.5, -3.2], dtype=jnp.float32)

    def _ppo_loss(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        ch_lp = lp[jnp.arange(b_sz), chosen]
        ratio = jnp.exp(ch_lp - ch_old_lp)
        surr = jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.28) * adv)
        return -jnp.mean(surr)

    # Shift logits one small PPO step away from logits_old (as on mb >= 1 / ep >= 1).
    logits_new = logits_old - jnp.float32(0.4) * jax.grad(_ppo_loss)(logits_old)

    def _ppo_plus_kl_cov(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        kl_fwd = jnp.sum(p_old_bk * (old_lp_bk - lp), axis=-1)
        l_kc, _ = compute_kl_cov_penalty(
            ch_old_lp, adv, kl_fwd, valid, kl_cov_frac=0.25, kl_cov_coef=1.0
        )
        return _ppo_loss(z) + l_kc

    def _ppo_plus_global_ent(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        ent = -jnp.sum(jnp.exp(lp) * lp, axis=-1)
        return _ppo_loss(z) - jnp.float32(0.05) * jnp.mean(ent)

    g_ppo = np.asarray(jax.grad(_ppo_loss)(logits_new))
    g_klcov = np.asarray(jax.grad(_ppo_plus_kl_cov)(logits_new))
    g_ent = np.asarray(jax.grad(_ppo_plus_global_ent)(logits_new))

    for idx in (0, 1):
        delta_g = g_klcov[idx] - g_ppo[idx]
        assert float(np.dot(delta_g, g_ppo[idx])) < 0.0, (idx, delta_g, g_ppo[idx])
        assert float(np.linalg.norm(g_klcov[idx])) < float(np.linalg.norm(g_ppo[idx]))
        assert g_ppo[idx, 0] < 0.0 and delta_g[0] > 0.0

    for idx in range(2, b_sz):
        np.testing.assert_array_equal(g_klcov[idx], g_ppo[idx])
        assert float(np.linalg.norm(g_ent[idx] - g_ppo[idx])) > 1.0e-5

    # End-to-end actor_minibatch_loss dense vs ragged parity & linear scaling for mode="old".
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1153)
    params = {**params, "scorer.w_out": params["scorer.w_out"] * jnp.float32(12.0)}
    dense_batch = _make_dense_batch(b_sz=8, seed=1154, lc_vals=[4, 5, 3, 6, 4, 3, 5, 4])
    ragged_batch = _dense_to_ragged(dense_batch)

    common_rl: dict[str, Any] = {
        "ppo_epochs": 2,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.0,
        "ent_cat_weights": (0.0, 0.0, 0.0, 0.0),
        "dr_control_variate": False,
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
    }
    rl_off = V72RlConfig(**common_rl, kl_cov_frac=0.0, kl_cov_coef=0.0, kl_cov_mode="old")
    rl_c1 = V72RlConfig(**common_rl, kl_cov_frac=0.25, kl_cov_coef=1.0, kl_cov_mode="old")
    rl_c2 = V72RlConfig(**common_rl, kl_cov_frac=0.25, kl_cov_coef=2.5, kl_cov_mode="old")

    (l_off, _), g_off = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_off, **dense_batch), has_aux=True
    )(params)
    (l_c1, aux_c1), g_c1 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_c1, **dense_batch), has_aux=True
    )(params)
    l_c2, aux_c2 = actor_minibatch_loss(params, cfg, rl_c2, **dense_batch)
    (l_rag, aux_rag), g_rag = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_c1, **ragged_batch), has_aux=True
    )(params)

    assert float(aux_c1["kl_cov_loss"]) > 1.0e-5
    assert 0.0 < float(aux_c1["kl_cov_active_frac"]) <= 0.25 + 1.0e-6
    assert float(aux_c1["kl_cov_pos_cov_mean"]) > 0.0
    np.testing.assert_allclose(
        float(l_c1 - l_off), float(aux_c1["kl_cov_loss"]), rtol=1.0e-5, atol=1.0e-6
    )
    np.testing.assert_allclose(
        float(aux_c2["kl_cov_loss"]), 2.5 * float(aux_c1["kl_cov_loss"]), rtol=1.0e-5, atol=1.0e-6
    )
    np.testing.assert_allclose(
        float(l_c2 - l_off), 2.5 * float(l_c1 - l_off), rtol=1.0e-5, atol=1.0e-6
    )

    np.testing.assert_allclose(float(l_rag), float(l_c1), rtol=1.0e-5, atol=1.0e-5)
    for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        np.testing.assert_allclose(
            float(aux_rag[k_m]), float(aux_c1[k_m]), rtol=1.0e-5, atol=1.0e-5
        )
    max_g_diff = max(float(jnp.max(jnp.abs(g_rag[k_p] - g_c1[k_p]))) for k_p in params)
    assert max_g_diff < 1.0e-4, f"Dense vs ragged KL-Cov grad diff too large: {max_g_diff}"
    g_shift = max(float(jnp.max(jnp.abs(g_c1[k_p] - g_off[k_p]))) for k_p in params)
    assert g_shift > 1.0e-4, f"Expected KL-Cov to modify actor gradients, got {g_shift}"


def test_jax_jit_static_shape_compilation() -> None:
    """jax.jit compiles cleanly with static shapes across dynamic n_valid counts for all 3 modes."""
    b_sz = 16

    @jax.jit
    def _jit_kl_cov(
        old_lp: jax.Array,
        adv: jax.Array,
        kl_vals: jax.Array,
        valid: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        def _loss(kv: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            return compute_kl_cov_penalty(
                old_lp, adv, kv, valid, kl_cov_frac=0.125, kl_cov_coef=1.0
            )

        (loss_v, met_v), grad_v = jax.value_and_grad(_loss, has_aux=True)(kl_vals)
        return loss_v, met_v, grad_v

    rng = np.random.default_rng(1159)
    old_lp = jnp.asarray(rng.normal(-1.0, 0.7, size=(b_sz,)).astype(np.float32))
    adv = jnp.asarray(rng.normal(0.0, 1.0, size=(b_sz,)).astype(np.float32))
    kl_vals = jnp.asarray(np.abs(rng.normal(0.0, 0.2, size=(b_sz,))).astype(np.float32))

    # Vary dynamic n_valid from 0 to B (including sub-1 frac*n_valid = 0.125 and 0.375!).
    for n_val in (0, 1, 3, 8, 12, b_sz):
        valid = jnp.arange(b_sz) < n_val
        l_jit, m_jit, g_jit = _jit_kl_cov(old_lp, adv, kl_vals, valid)
        l_eager, m_eager = compute_kl_cov_penalty(
            old_lp, adv, kl_vals, valid, kl_cov_frac=0.125, kl_cov_coef=1.0
        )
        np.testing.assert_allclose(float(l_jit), float(l_eager), rtol=1.0e-6, atol=1.0e-6)
        for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
            np.testing.assert_allclose(
                float(m_jit[k_m]), float(m_eager[k_m]), rtol=1.0e-6, atol=1.0e-6
            )
        assert bool(jnp.all(jnp.isfinite(g_jit)))

    # End-to-end jax.jit(jax.value_and_grad(actor_minibatch_loss)) for clip_cov, ema, and old.
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1160)
    batch_base = _make_dense_batch(b_sz=8, seed=1161)

    jit_rl_cfgs = (
        V72RlConfig(
            b1_weight=0.0,
            b2_weight=0.0,
            kl_ema_beta=0.0,
            ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
            dr_control_variate=False,
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            kl_cov_frac=0.25,
            kl_cov_coef=0.5,
            kl_cov_mode="clip_cov",
        ),
        V72RlConfig(
            b1_weight=0.0,
            b2_weight=0.0,
            kl_ema_beta=0.0,
            ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
            dr_control_variate=False,
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            kl_cov_frac=0.25,
            kl_cov_coef=1.0,
            kl_cov_mode="ema",
        ),
        V72RlConfig(
            ppo_epochs=2,
            b1_weight=0.0,
            b2_weight=0.0,
            kl_ema_beta=0.0,
            ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
            dr_control_variate=False,
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            kl_cov_frac=0.25,
            kl_cov_coef=1.0,
            kl_cov_mode="old",
        ),
    )

    for rl_cfg in jit_rl_cfgs:

        @jax.jit
        def _jit_actor_step(
            p: dict[str, jax.Array],
            hero_m: jax.Array,
            _rc: V72RlConfig = rl_cfg,
        ) -> tuple[jax.Array, dict[str, jax.Array], dict[str, jax.Array]]:
            b_in = {**batch_base, "hero_mask": hero_m}
            (loss_v, aux_v), grads_v = jax.value_and_grad(
                lambda prm: actor_minibatch_loss(prm, cfg, _rc, **b_in), has_aux=True
            )(p)
            return loss_v, aux_v, grads_v

        for n_hero in (0, 2, 5, 8):
            hero_m = jnp.arange(8) < n_hero
            l_j, a_j, g_j = _jit_actor_step(params, hero_m)
            assert math.isfinite(float(l_j))
            assert math.isfinite(float(a_j["kl_cov_loss"]))
            assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_j))
            if n_hero == 0:
                assert float(a_j["kl_cov_loss"]) == 0.0
                assert float(a_j["kl_cov_active_frac"]) == 0.0


def test_train_tpu_v72_cli_and_rl_cfg_wiring() -> None:
    """Verify `train_tpu_v72.py` CLI parsing, fail-fast checks, and V72RlConfig wiring."""
    tmod = _load_train_tpu_v72_module()
    with tempfile.TemporaryDirectory(prefix="test_kl_cov_cli_") as td:
        base_argv = ["--tables-dir", td, "--out-dir", str(Path(td) / "out")]

        # 1. Default (disabled, 0% overhead)
        args_def = tmod.parse_args(base_argv)
        assert args_def.kl_cov_frac == 0.0
        assert args_def.kl_cov_coef == 0.0
        assert args_def.kl_cov_mode == "clip_cov"
        rl_def = V72RlConfig(
            kl_cov_frac=float(args_def.kl_cov_frac),
            kl_cov_coef=float(args_def.kl_cov_coef),
            kl_cov_mode=str(args_def.kl_cov_mode),
            ppo_epochs=int(args_def.ppo_epochs),
            num_minibatches=int(args_def.num_minibatches),
        )
        assert rl_def.kl_cov_frac == 0.0
        assert rl_def.kl_cov_coef == 0.0
        assert rl_def.kl_cov_mode == "clip_cov"

        # 2. Active clip_cov (1-step on-policy)
        args_clip = tmod.parse_args(
            [
                *base_argv,
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "0.5",
                "--kl-cov-mode",
                "clip_cov",
            ]
        )
        assert math.isclose(args_clip.kl_cov_frac, 0.002, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(args_clip.kl_cov_coef, 0.5, rel_tol=0.0, abs_tol=1.0e-12)
        assert args_clip.kl_cov_mode == "clip_cov"

        # 3. Active ema with --kl-ema-beta 0.0 (valid on 1-step on-policy, coef > 1.0 allowed)
        args_ema = tmod.parse_args(
            [
                *base_argv,
                "--kl-ema-beta",
                "0.0",
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "1.5",
                "--kl-cov-mode",
                "ema",
            ]
        )
        assert args_ema.kl_ema_beta == 0.0
        assert math.isclose(args_ema.kl_cov_frac, 0.002, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(args_ema.kl_cov_coef, 1.5, rel_tol=0.0, abs_tol=1.0e-12)
        assert args_ema.kl_cov_mode == "ema"

        # 4. Active old succeeds when ppo_epochs > 1 or num_minibatches > 1
        args_old_ep2 = tmod.parse_args(
            [
                *base_argv,
                "--ppo-epochs",
                "2",
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "1.0",
                "--kl-cov-mode",
                "old",
            ]
        )
        assert args_old_ep2.kl_cov_mode == "old"
        args_old_mb2 = tmod.parse_args(
            [
                *base_argv,
                "--num-minibatches",
                "2",
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "1.0",
                "--kl-cov-mode",
                "old",
            ]
        )
        assert args_old_mb2.kl_cov_mode == "old"

        # 5. Fail-fast on mode="old" at ppo_epochs=1, num_minibatches=1 and out-of-range inputs
        for bad_flags in (
            [
                "--ppo-epochs",
                "1",
                "--num-minibatches",
                "1",
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "1.0",
                "--kl-cov-mode",
                "old",
            ],
            ["--kl-cov-frac=-0.01"],
            ["--kl-cov-frac=1.01"],
            ["--kl-cov-frac=nan"],
            ["--kl-cov-coef=-0.1"],
            ["--kl-cov-coef=inf"],
            ["--kl-cov-mode", "clip_cov", "--kl-cov-coef", "1.5"],
        ):
            raised = False
            try:
                tmod.parse_args([*base_argv, *bad_flags])
            except ValueError:
                raised = True
            assert raised, f"Expected ValueError for train_tpu_v72.parse_args({bad_flags})"

        # Invalid mode rejected by argparse choices
        raised_choice = False
        err_buf = io.StringIO()
        try:
            with contextlib.redirect_stderr(err_buf):
                tmod.parse_args([*base_argv, "--kl-cov-mode", "invalid_mode"])
        except SystemExit:
            raised_choice = True
        assert raised_choice, "Expected argparse SystemExit for invalid --kl-cov-mode"
        assert "invalid choice" in err_buf.getvalue()

    # 6. Verify EVERY V72RlConfig(...) instantiation in train_tpu_v72.py wires all 3 fields.
    src_path = _TPU_ROOT / "scripts" / "train_tpu_v72.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    rl_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "V72RlConfig"
    ]
    assert rl_calls, "Expected at least one V72RlConfig(...) call in train_tpu_v72.py"
    for call in rl_calls:
        kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
        for req_field in ("kl_cov_frac", "kl_cov_coef", "kl_cov_mode"):
            assert req_field in kw_names, (
                f"V72RlConfig call at train_tpu_v72.py:{call.lineno} missing {req_field}"
            )


def test_trainer_ema_gate_and_aux_aggregation() -> None:
    """trainer.py triggers ema_all sweep for kl_cov_mode='ema' at kl_ema_beta=0 and aggregates aux."""
    # Active kl_cov_mode="ema" MUST trigger EMA sweep even with kl_ema_beta == 0.0!
    cfg_ema_on = V72RlConfig(
        kl_ema_beta=0.0,
        kl_ema_end=-1.0,
        kl_cov_frac=0.002,
        kl_cov_coef=1.0,
        kl_cov_mode="ema",
    )
    assert _kl_cov_needs_ema(cfg_ema_on) is True
    assert _needs_actor_ema_sweep(cfg_ema_on, has_opd=False, sched_kl_ema_beta=0.0) is True
    assert (
        _needs_actor_ema_sweep(cfg_ema_on, has_opd=False, sched_kl_ema_beta=0.0, critic_only=True)
        is False
    )

    # Zero-overhead invariant: disabled, clip_cov, and old MUST NOT trigger EMA sweep when kl_ema=0.
    for zero_oh_cfg in (
        V72RlConfig(kl_ema_beta=0.0, kl_ema_end=-1.0),
        V72RlConfig(
            kl_ema_beta=0.0,
            kl_ema_end=-1.0,
            kl_cov_frac=0.002,
            kl_cov_coef=0.5,
            kl_cov_mode="clip_cov",
        ),
        V72RlConfig(
            kl_ema_beta=0.0,
            kl_ema_end=-1.0,
            kl_cov_frac=0.002,
            kl_cov_coef=1.0,
            kl_cov_mode="old",
            ppo_epochs=2,
        ),
        V72RlConfig(
            kl_ema_beta=0.0,
            kl_ema_end=-1.0,
            kl_cov_frac=0.0,
            kl_cov_coef=1.0,
            kl_cov_mode="ema",
        ),
        V72RlConfig(
            kl_ema_beta=0.0,
            kl_ema_end=-1.0,
            kl_cov_frac=0.002,
            kl_cov_coef=0.0,
            kl_cov_mode="ema",
        ),
    ):
        assert _kl_cov_needs_ema(zero_oh_cfg) is False
        assert _needs_actor_ema_sweep(zero_oh_cfg, has_opd=False, sched_kl_ema_beta=0.0) is False

    # Existing kl_ema_beta > 0 behavior remains intact.
    cfg_std_ema = V72RlConfig(kl_ema_beta=0.005)
    assert _kl_cov_needs_ema(cfg_std_ema) is False
    assert _needs_actor_ema_sweep(cfg_std_ema, has_opd=False, sched_kl_ema_beta=0.005) is True

    # Dynamic host aux aggregation handles both presence and absence of kl_cov_* keys cleanly.
    aux_without = _aggregate_actor_aux_host(
        [{"entropy": 1.2, "approx_kl": 0.01}, {"entropy": 1.4, "approx_kl": 0.03}],
        ppo_epochs=1,
        num_minibatches=2,
    )
    assert math.isclose(aux_without["entropy"], 1.3, rel_tol=1.0e-6)
    for k_cov in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        assert k_cov not in aux_without

    aux_with = _aggregate_actor_aux_host(
        [
            {
                "entropy": 1.2,
                "kl_cov_loss": 0.02,
                "kl_cov_active_frac": 0.002,
                "kl_cov_pos_cov_mean": 1.5,
            },
            {
                "entropy": 1.4,
                "kl_cov_loss": 0.06,
                "kl_cov_active_frac": 0.004,
                "kl_cov_pos_cov_mean": 2.5,
            },
        ],
        ppo_epochs=1,
        num_minibatches=2,
    )
    assert math.isclose(aux_with["kl_cov_loss"], 0.04, rel_tol=1.0e-6)
    assert math.isclose(aux_with["kl_cov_active_frac"], 0.003, rel_tol=1.0e-6)
    assert math.isclose(aux_with["kl_cov_pos_cov_mean"], 2.0, rel_tol=1.0e-6)


def main() -> None:
    tests = [
        test_config_defaults_and_bounds,
        test_bit_exact_disabled_parity,
        test_selection_weights_top_k_fractional_and_shape_validation,
        test_on_policy_theta_eq_old_clip_cov_and_ema,
        test_edge_cases_zero_nan_inf_grads_and_neg_inf_double_where,
        test_selective_gradient_damping_old_mode_multi_mb,
        test_jax_jit_static_shape_compilation,
        test_train_tpu_v72_cli_and_rl_cfg_wiring,
        test_trainer_ema_gate_and_aux_aggregation,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} KL-COV GUARD TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
