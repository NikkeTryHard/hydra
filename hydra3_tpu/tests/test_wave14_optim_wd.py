"""Wave-14 regression tests for zero-gradient belief-head weight-decay gating in optim.py."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.optim import (
    _ADAMW_PACK_MAX_ELEMS,
    OptState,
    _cautious_adamw_tensor,
    init_opt_state,
    optimizer_step,
    param_allows_wd,
)
from hydra3_tpu.safetensors_io import ParamsDict, init_model_params


def _make_tiny_actor_cfg() -> V72ModelConfig:
    # W=64, depth=1 keeps CPU compilation fast while exercising both large (>=4096)
    # and small (<4096) Region-B AdamW tensors (belief.w_b1_seat = 128*64 = 8192 >= 4096,
    # belief.w_b2_wait = 3*64 = 192 < 4096, stem.w = 64*128 = 8192 >= 4096).
    return V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        enable_s3_equiv=False,
    )


def _zero_grads(params: ParamsDict) -> ParamsDict:
    return {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()}


def _run_frozen_belief_case(*, opt_mode: str, cautious_wd: bool) -> None:
    cfg = _make_tiny_actor_cfg()
    rl_cfg = V72RlConfig(
        opt_mode=opt_mode,
        use_muon=(opt_mode == "muon"),
        cautious_wd=cautious_wd,
        cautious_adam_mask=False,
        enable_hyperball=False,
    )
    params = init_model_params(cfg, seed=17)
    assert int(params["belief.w_b1_seat"].size) >= _ADAMW_PACK_MAX_ELEMS
    assert int(params["belief.w_b2_wait"].size) < _ADAMW_PACK_MAX_ELEMS
    assert int(params["stem.w"].size) >= _ADAMW_PACK_MAX_ELEMS

    # Ensure belief weights are nonzero so any weight decay would visibly shrink them.
    rng = np.random.default_rng(123)
    for k in (
        "belief.w_b1_seat",
        "belief.w_b1_tile",
        "belief.w_b1_red5",
        "belief.w_b2_wait",
        "belief.w_b2_danger",
    ):
        params[k] = jnp.asarray(rng.normal(0.0, 0.25, size=params[k].shape), dtype=jnp.float32)

    orig_belief = {k: np.array(v, copy=True) for k, v in params.items() if k.startswith("belief.")}
    orig_stem_w_in = np.array(params["stem.w"], copy=True)
    orig_dw1_w = np.array(params["event_gru.dw1_w"], copy=True)
    assert int(params["event_gru.dw1_w"].size) < _ADAMW_PACK_MAX_ELEMS
    assert param_allows_wd("stem.w")
    assert param_allows_wd("event_gru.dw1_w")

    opt_state = init_opt_state(params, cfg, use_muon=(opt_mode == "muon"), rl_cfg=rl_cfg)
    l2_anchor = {k: v + jnp.float32(0.5) for k, v in params.items()}

    # Nonzero gradients on backbone/scorer, identically zero on all belief.* and stem/dw1 probes.
    grads = _zero_grads(params)
    grads["layers.0.w_o"] = jnp.asarray(
        rng.normal(0.0, 0.05, size=params["layers.0.w_o"].shape), dtype=jnp.float32
    )
    grads["scorer.w_out"] = jnp.asarray(
        rng.normal(0.0, 0.05, size=params["scorer.w_out"].shape), dtype=jnp.float32
    )

    lr = jnp.float32(1.0e-2)
    wd = 0.05

    @jax.jit
    def _step(p: ParamsDict, g: ParamsDict, st: OptState):
        return optimizer_step(
            p,
            g,
            st,
            cfg,
            lr=lr,
            region_b_wd=wd,
            rl_cfg=rl_cfg,
            l2_init_params=l2_anchor,
            l2_init_wd=0.05,
        )

    cur_p, cur_st = params, opt_state
    for _ in range(10):
        cur_p, cur_st, metrics = _step(cur_p, grads, cur_st)
        assert not bool(metrics.nonfinite)

    for k, expected in orig_belief.items():
        actual = np.array(cur_p[k])
        assert np.array_equal(actual, expected), f"Frozen belief key {k} drifted under zero grad"
        assert np.all(np.array(cur_st.adam_m[k]) == 0.0)
        assert np.all(np.array(cur_st.adam_v[k]) == 0.0)

    # Non-belief Region-B weights (both large >=4096 and packed <4096) still receive decoupled WD
    # (plus L2-Init) even when their step gradient is zero, except under cautious_wd where u == 0.
    if not cautious_wd:
        assert not np.array_equal(np.array(cur_p["stem.w"]), orig_stem_w_in)
        assert not np.array_equal(np.array(cur_p["event_gru.dw1_w"]), orig_dw1_w)


def test_frozen_belief_zero_grad_stays_bit_exact() -> None:
    """Frozen belief.* weights (g == 0) stay 100% bit-exact over 10 AdamW/Muon steps with wd=0.05."""
    for opt_mode in ("muon", "adamw"):
        for cautious_wd in (False, True):
            _run_frozen_belief_case(opt_mode=opt_mode, cautious_wd=cautious_wd)


def test_active_belief_receives_exact_decoupled_wd_and_partial_freeze() -> None:
    """Active belief heads get bit-exact normal AdamW WD while sibling frozen heads stay unchanged."""
    cfg = _make_tiny_actor_cfg()
    rl_cfg = V72RlConfig(
        opt_mode="muon",
        use_muon=True,
        cautious_wd=False,
        cautious_adam_mask=False,
        enable_hyperball=False,
        max_grad_norm=0.0,
    )
    params = init_model_params(cfg, seed=29)
    rng = np.random.default_rng(456)
    for k in ("belief.w_b1_seat", "belief.w_b2_wait", "belief.w_b2_danger"):
        params[k] = jnp.asarray(rng.normal(0.0, 0.3, size=params[k].shape), dtype=jnp.float32)

    opt_state = init_opt_state(params, cfg, use_muon=True, rl_cfg=rl_cfg)
    grads = _zero_grads(params)
    # Activate b1_seat (large path) and b2_wait (packed path); freeze b2_danger and b1_tile.
    grads["belief.w_b1_seat"] = jnp.asarray(
        rng.normal(0.0, 0.05, size=params["belief.w_b1_seat"].shape), dtype=jnp.float32
    )
    grads["belief.w_b2_wait"] = jnp.asarray(
        rng.normal(0.0, 0.05, size=params["belief.w_b2_wait"].shape), dtype=jnp.float32
    )

    lr = jnp.float32(5.0e-3)
    wd = 0.05
    p_wd, st_wd, m_wd = optimizer_step(
        params,
        grads,
        opt_state,
        cfg,
        lr=lr,
        region_b_wd=wd,
        rl_cfg=rl_cfg,
    )
    p_nowd, _, _ = optimizer_step(
        params,
        grads,
        opt_state,
        cfg,
        lr=lr,
        region_b_wd=0.0,
        rl_cfg=rl_cfg,
    )
    assert not bool(m_wd.nonfinite)

    # Frozen siblings remain 100% bit-exact unchanged.
    assert np.array_equal(np.array(p_wd["belief.w_b1_tile"]), np.array(params["belief.w_b1_tile"]))
    assert np.array_equal(
        np.array(p_wd["belief.w_b2_danger"]), np.array(params["belief.w_b2_danger"])
    )

    # Active belief heads match ungated _cautious_adamw_tensor bit-for-bit and differ from wd=0.0.
    t_f = jnp.float32(1.0)
    bc1_inv = 1.0 / (1.0 - (rl_cfg.adam_beta1**t_f))
    bc2_inv = 1.0 / (1.0 - (rl_cfg.adam_beta2**t_f))
    for k in ("belief.w_b1_seat", "belief.w_b2_wait"):
        ref_p, ref_m, ref_v = _cautious_adamw_tensor(
            params[k],
            grads[k],
            opt_state.adam_m[k],
            opt_state.adam_v[k],
            lr=lr,
            wd=wd,
            beta1=rl_cfg.adam_beta1,
            beta2=rl_cfg.adam_beta2,
            eps=rl_cfg.adam_eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            gate_wd_on_nonzero_grad=False,
        )
        assert np.array_equal(np.array(p_wd[k]), np.array(ref_p)), f"Active {k} WD mismatch"
        assert np.array_equal(np.array(st_wd.adam_m[k]), np.array(ref_m))
        assert np.array_equal(np.array(st_wd.adam_v[k]), np.array(ref_v))
        assert not np.array_equal(np.array(p_wd[k]), np.array(p_nowd[k]))


def test_non_belief_zero_grad_still_decays_without_l2_init() -> None:
    """Non-belief Region-B weights still receive normal decoupled WD on a zero-grad step."""
    cfg = _make_tiny_actor_cfg()
    rl_cfg = V72RlConfig(
        opt_mode="muon",
        use_muon=True,
        cautious_wd=False,
        cautious_adam_mask=False,
        enable_hyperball=False,
    )
    params = init_model_params(cfg, seed=41)
    rng = np.random.default_rng(789)
    params["stem.w"] = jnp.asarray(
        rng.normal(0.0, 0.3, size=params["stem.w"].shape), dtype=jnp.float32
    )
    params["event_gru.dw1_w"] = jnp.asarray(
        rng.normal(0.0, 0.3, size=params["event_gru.dw1_w"].shape), dtype=jnp.float32
    )
    opt_state = init_opt_state(params, cfg, use_muon=True, rl_cfg=rl_cfg)
    grads = _zero_grads(params)

    lr = jnp.float32(1.0e-2)
    wd = 0.05
    p_next, _, _ = optimizer_step(
        params,
        grads,
        opt_state,
        cfg,
        lr=lr,
        region_b_wd=wd,
        rl_cfg=rl_cfg,
    )
    for k in ("stem.w", "event_gru.dw1_w"):
        mult = float(rl_cfg.event_gru_dw_lr_mult) if k == "event_gru.dw1_w" else 1.0
        scale = np.float32(1.0) - np.float32(lr) * np.float32(mult) * np.float32(wd)
        expected = np.array(params[k]) * scale
        np.testing.assert_allclose(np.array(p_next[k]), expected, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    test_frozen_belief_zero_grad_stays_bit_exact()
    test_active_belief_receives_exact_decoupled_wd_and_partial_freeze()
    test_non_belief_zero_grad_still_decays_without_l2_init()
    print("ALL WAVE-14 OPTIM BELIEF-WD TESTS PASSED!")
