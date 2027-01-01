"""Regression tests for TV-ring 64-block striped de-clustering, critic telemetry, and optimizer fixes."""

from __future__ import annotations

import inspect
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.buffers.tv_ring_init import TerminalVerifiedRing
from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.optim.adamw_cautious import (
    _ADAMW_PACK_MAX_ELEMS,
    _cautious_adamw_packed,
    _cautious_adamw_tensor,
    _cautious_adamw_update,
)
from hydra3_tpu.optim.grad_utils import _is_zero_grad_wd_gated_key, init_opt_state, param_allows_wd
from hydra3_tpu.optim.hyperball import optimizer_step
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer.compile.sweep_post_assemble import build_sweep_post_assemble
from hydra3_tpu.trainer.generation.critic_update import run_critic_update
from hydra3_tpu.trainer.generation.state import GenerationState

_U4 = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)


def _alloc_chunks(ring: TerminalVerifiedRing, total: int, pattern: tuple[int, ...]) -> np.ndarray:
    parts: list[np.ndarray] = []
    rem, idx = total, 0
    while rem > 0:
        n = min(rem, pattern[idx % len(pattern)])
        idx += 1
        parts.append(ring._alloc_v_dst_slots(n).copy())
        ring.v_fill = min(ring.v_fill + n, ring.cap)
        ring.v_ptr = (int(ring._v_blk_order[ring._v_blk_cursor]) * 64 + ring._v_blk_off) % ring.cap
        rem -= n
    return np.concatenate(parts, axis=0)


def test_tv_ring_striped_bijection_and_declustering() -> None:
    """Verify dense pre-wrap fill, steady-state bijection, 44-row de-clustering, and <=320 dirty blocks."""
    for cap in (256, 4160, 8192, 8320):
        with TerminalVerifiedRing(
            1, 8, _U4, capacity=cap, unif_eval_cap=256, seed=701 + cap, use_cpp_bridge=False
        ) as ring:
            pre = _alloc_chunks(ring, cap, (44, 17, 63, 129))
            assert np.array_equal(pre, np.arange(cap, dtype=np.int32))
            assert ring.v_fill == cap and ring._v_blk_is_shuffled is True
            order_before = ring._v_blk_order.copy()
            steady = _alloc_chunks(ring, cap, (44, 19, 65, 113))
            assert steady.size == cap and np.array_equal(
                np.sort(steady), np.arange(cap, dtype=np.int32)
            )
            assert not np.array_equal(ring._v_blk_order, order_before)

    with TerminalVerifiedRing(
        1, 8, _U4, capacity=16384, unif_eval_cap=256, seed=702, use_cpp_bridge=False
    ) as ring:
        _alloc_chunks(ring, ring.cap, (4096,))
        adj_same = 0
        for _ in range(100):
            blks = ring._alloc_v_dst_slots(44).copy() // 64
            assert len(set(blks.tolist())) == 44, f"Expected 44 distinct blocks, got {blks}"
            adj_same += int(np.count_nonzero(blks[1:] == blks[:-1]))
        assert adj_same == 0

    with TerminalVerifiedRing(
        1, 8, _U4, capacity=131072, unif_eval_cap=256, seed=703, use_cpp_bridge=False
    ) as ring:
        ring.v_fill = ring.cap
        ring._v_blk_order = ring._slot_rng.permutation(ring._n_v_blocks).astype(np.int32)
        ring._v_blk_cursor, ring._v_blk_off, ring._v_blk_is_shuffled = 0, 0, True
        ring._v_dirty_blocks.clear()
        _alloc_chunks(ring, 16589, (44,))
        assert len(ring._v_dirty_blocks) <= 320, f"Dirty blocks {len(ring._v_dirty_blocks)} > 320"


def test_tv_ring_npz_roundtrip_and_vm1_u_ring_upgrade() -> None:
    """Verify NPZ schema compatibility and hole-free VM #1 u_ring 2048 (u_ptr=904) -> 8192 upgrade."""
    with tempfile.TemporaryDirectory() as td:
        npz_path = Path(td) / "tv_ring_state.npz"
        with TerminalVerifiedRing(
            1, 8, _U4, capacity=4096, unif_eval_cap=2048, seed=801, use_cpp_bridge=False
        ) as r1:
            _alloc_chunks(r1, 4096 + 317, (44,))
            r1.v_ret[:], r1.v_rk4[:, :, 0] = 1.0, 1.0
            r1.u_fill, r1.u_ptr, r1.u_committed_total = 2048, 904, 5000
            r1.u_ret[:], r1.u_rk4[:, :, 0] = 1.0, 1.0
            r1.save_state_npz(npz_path)
            saved_order = r1._v_blk_order.copy()
            saved_cur, saved_off, saved_u = r1._v_blk_cursor, r1._v_blk_off, r1.u_ret.copy()

        with np.load(npz_path) as z:
            assert z["v_blk_order"].shape == (64,) and z["v_blk_state"].shape == (2,)

        with TerminalVerifiedRing(
            1, 8, _U4, capacity=4096, unif_eval_cap=8192, seed=802, use_cpp_bridge=False
        ) as r2:
            assert r2.load_state_npz(npz_path) is True
            assert r2.v_fill == 4096 and np.array_equal(r2._v_blk_order, saved_order)
            assert r2._v_blk_cursor == saved_cur and r2._v_blk_off == saved_off
            assert (
                r2.u_fill == 2048 and r2.u_ptr == 2048 and np.array_equal(r2.u_ret[:2048], saved_u)
            )

            r2.u_ptr = 904
            n_new = 50
            r2._pend_by_lane[0] = [int(r2._free_stack[r2._free_top - 1 - i]) for i in range(n_new)]
            r2._free_top -= n_new
            tdone = np.array([True] + [False] * 7, dtype=np.bool_)
            trk4 = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (8, 1))
            assert r2.commit_terminals(0, tdone, trk4) == n_new
            assert r2.u_fill == 2098 and r2.u_ptr == 2098
            assert np.array_equal(r2.u_ret[:2048], saved_u) and np.all(r2.u_ret[:2098] != 0.0)


class _CriticStub:
    """Minimal trainer stub for `run_critic_update` unit tests."""

    def __init__(self, unified: bool, sep_fn: Any, sharding: Any) -> None:
        self._can_skip_crit_slab_pure_tv = True
        self._use_separate_tv, self._use_unified_tv = (not unified), unified
        self.tv_opt_steps, self.critic_opt_steps = 0, 0
        self._replay_ring = SimpleNamespace(num_gens=0)
        self._sharding, self._tv_separate_grad_fn = sharding, sep_fn

    def _should_sync_kl_ref(self, **_kw: Any) -> bool:
        return False

    def _get_end_of_gen_finalize_fn(self, **_kw: Any) -> Any:
        return lambda *_a: (None,) * 12

    def __getattr__(self, _name: str) -> Any:
        return None


def _make_critic_ctx(rl_cfg: V72RlConfig, mb_fn: Any) -> GenerationState:
    z0 = jnp.float32(0.0)
    ctx = GenerationState(
        gen=1,
        stage_gen=1,
        rl_cfg=rl_cfg,
        state=SimpleNamespace(privq={}, privq_opt={}, actor_ema={}, privq_ema={}),
        eff_critic_epochs=1,
        n_mb=4,
        tv_active=True,
        tv_ring_dev=(),
        rng_key=jax.random.key(0),
        true_d=jnp.bool_(True),
        false_d=jnp.bool_(False),
        _make_opt_tail=lambda *_a: (),
        onpol_mb_indices=[jnp.int32(i) for i in range(4)],
        critic_mb_fn=mb_fn,
        actor_stepped=False,
        opd_buf_aux={},
        sched={"actor_ema_beta": 0.99},
        adv_mean_d=z0,
        adv_std_d=z0,
        ep0_init_kl=z0,
    )
    for k in (
        "actor_aux_steps",
        "actor_gns",
        "actor_gnas",
        "actor_gnbs",
        "actor_nfs",
        "cstar_nums",
        "cstar_dens",
    ):
        setattr(ctx, k, [])
    return ctx


def test_critic_update_averages_tv_aux_and_pure_vhead_loss_critic() -> None:
    """Verify run_critic_update averages tv_aux across mbs and sets loss_critic=tv_v_rk4_ce on Pure-V."""
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    step_vals = (1.0, 2.0, 3.0, 4.0)
    for unified in (True, False):
        for pure_vhead in (True, False):
            rl_cfg = V72RlConfig(
                critic_rollout_weight=0.0,
                tv_every_mb=True,
                q_rk4_weight=0.0 if pure_vhead else 0.25,
                q_mse_weight=0.0 if pure_vhead else 1.5,
                eval_ema_beta=0.0,
            )
            call_i = [0]

            def _mk(v: float) -> dict[str, jax.Array]:
                return {
                    "tv_q_rk4_ce": jnp.float32(10.0 * v),
                    "tv_v_rk4_ce": jnp.float32(2.0 * v),
                    "tv_q_mse": jnp.float32(3.0 * v),
                    "tv_critic_ev": jnp.float32(0.1 * v),
                    "tv_critic_bias": jnp.float32(-0.05 * v),
                }

            def _sep(*_a: Any, _c=call_i, _m=_mk) -> tuple[dict[str, Any], dict[str, jax.Array]]:
                return {}, _m(step_vals[_c[0]])

            def _mb(*_a: Any, _c=call_i, _m=_mk, _u=unified) -> tuple[Any, ...]:
                v = step_vals[_c[0]]
                _c[0] += 1
                z = jnp.float32(0.1)
                return ({}, {}, {"loss_critic": z}, _m(v) if _u else {}, z, z, z, jnp.bool_(False))

            trainer = _CriticStub(unified, _sep, sharding)
            ctx = _make_critic_ctx(rl_cfg, _mb)
            run_critic_update(trainer, ctx)
            assert trainer.tv_opt_steps == 4 and ctx.tv_aux is not None and ctx.crit_aux is not None
            assert abs(float(ctx.tv_aux["tv_v_rk4_ce"]) - 5.0) < 1e-6
            assert abs(float(ctx.tv_aux["tv_q_rk4_ce"]) - 25.0) < 1e-6
            assert abs(float(ctx.tv_aux["tv_critic_ev"]) - 0.25) < 1e-6
            assert abs(float(ctx.crit_aux["loss_critic"]) - (5.0 if pure_vhead else 25.0)) < 1e-6


def test_sweep_post_assemble_masks_forced_ticks_from_adv_stats() -> None:
    """Verify adv_mean_hero and adv_std_hero exclude forced ticks (lc <= 1) and non-hero ticks."""
    b_kw: dict[str, Any] = dict.fromkeys(
        inspect.signature(build_sweep_post_assemble).parameters, False
    )
    b_kw.update(
        B_micro=4,
        Bc=4,
        mu_u4_tbl=None,
        n_crit_grp_total=1,
        n_grp_total=1,
        n_steps=1,
        rl_cfg=V72RlConfig(adv_spread_filter_q=0.0),
        skip_crit_slab=True,
        u4=jnp.asarray(_U4),
    )
    fn = build_sweep_post_assemble(**b_kw)
    z14 = jnp.zeros((1, 4), dtype=jnp.float32)
    c_kw: dict[str, Any] = dict.fromkeys(inspect.signature(fn).parameters)
    c_kw.update(
        B_tot=4,
        T=1,
        _merge_c=lambda x: x,
        num_cohorts=1,
        adv_tb_final=jnp.array([[1.0, 3.0, 100.0, -100.0]], dtype=jnp.float32),
        gae_out=SimpleNamespace(
            returns=z14,
            rank4_soft_tgt=jnp.zeros((1, 4, 4, 4), jnp.float32),
            hlgauss_tgt=z14,
            hlgauss_mask=z14,
        ),
        hero_all=jnp.array([[True, True, True, False]], dtype=jnp.bool_),
        outcomes_tb=SimpleNamespace(u4_seat_prof_id=None),
        pkts_all=SimpleNamespace(legal_counts=jnp.array([[4, 2, 1, 5]], dtype=jnp.int32)),
    )
    out = fn(**c_kw)
    assert abs(float(out[7]) - 2.0) < 1e-6 and abs(float(out[8]) - 1.0) < 1e-6


def test_pure_v_rl_auto_disables_dr_control_variate() -> None:
    """Verify Pure-V RL auto-normalizes dr_control_variate=False even when rb_gate_kappa=0."""
    cfg_pv = V72RlConfig(use_q_boost=False, alpha_q_start=0.0, alpha_q_end=0.0)
    assert cfg_pv.dr_control_variate is False
    for kw in (
        {"use_q_boost": True, "alpha_q_start": 0.0, "alpha_q_end": 0.0},
        {"use_q_boost": False, "alpha_q_start": 0.0, "alpha_q_end": 0.5},
        {"use_q_boost": False, "alpha_q_start": 0.0, "alpha_q_end": 0.0, "adaptive_dr_cstar": True},
        {"use_q_boost": False, "alpha_q_start": 0.0, "alpha_q_end": 0.0, "kuba_baseline": True},
    ):
        assert V72RlConfig(**kw).dr_control_variate is True


def test_zero_grad_wd_gate_and_decoupled_lr_mult_wd() -> None:
    """Verify critic.*/cand_target.* zero-grad WD gate and decoupled 1x WD under key_lr_mults=5.0."""
    for k in ("belief.w_b1_seat", "scorer.w_out", "critic.w_hlgauss", "cand_target.w"):
        assert _is_zero_grad_wd_gated_key(k) is True
    for k in ("stem.w", "layers.0.w_o", "event_gru.dw1_w"):
        assert _is_zero_grad_wd_gated_key(k) is False

    cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=1, heads=1, ff_dim=128, enable_s3_equiv=False
    )
    params = dict(init_model_params(cfg, seed=901))
    rng = np.random.default_rng(902)
    params["critic.w_hlgauss"] = jnp.asarray(
        rng.normal(0.0, 0.25, params["critic.w_hlgauss"].shape), dtype=jnp.float32
    )
    params["cand_target.w"] = jnp.asarray(rng.normal(0.0, 0.25, (4, 64)), dtype=jnp.float32)
    assert param_allows_wd("critic.w_hlgauss") and param_allows_wd("cand_target.w")
    rl_aw = V72RlConfig(opt_mode="adamw", use_muon=False, max_grad_norm=0.0)
    grads_z = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()}
    p_after, _, _ = optimizer_step(
        params,
        grads_z,
        init_opt_state(params, cfg, use_muon=False, rl_cfg=rl_aw),
        cfg,
        lr=jnp.float32(1e-2),
        region_b_wd=0.05,
        rl_cfg=rl_aw,
        l2_init_params={k: v + jnp.float32(0.5) for k, v in params.items()},
        l2_init_wd=0.05,
    )
    for k in ("critic.w_hlgauss", "cand_target.w"):
        assert np.array_equal(np.asarray(p_after[k]), np.asarray(params[k]))

    lr, wd = jnp.float32(1e-2), 0.05
    b_kw: dict[str, Any] = {
        "lr": lr,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "bc1_inv": jnp.float32(10.0),
        "bc2_inv": jnp.float32(20.0),
    }
    p_t = {
        "stem.w": jnp.asarray(rng.normal(0.0, 0.4, (64, 128)), dtype=jnp.float32),
        "event_gru.dw1_w": jnp.asarray(rng.normal(0.0, 0.4, (192,)), dtype=jnp.float32),
    }
    assert int(p_t["stem.w"].size) >= _ADAMW_PACK_MAX_ELEMS > int(p_t["event_gru.dw1_w"].size)
    g_t = {k: jnp.asarray(rng.normal(0.0, 0.1, v.shape), dtype=jnp.float32) for k, v in p_t.items()}
    z_t = {k: jnp.zeros_like(v) for k, v in p_t.items()}
    keys, mults = ["stem.w", "event_gru.dw1_w"], {"stem.w": 5.0, "event_gru.dw1_w": 5.0}

    p1_0, _, _ = _cautious_adamw_update(p_t, g_t, z_t, z_t, keys, wd=0.0, **b_kw)
    p5_0, _, _ = _cautious_adamw_update(
        p_t, g_t, z_t, z_t, keys, wd=0.0, key_lr_mults=mults, **b_kw
    )
    p5_w, _, _ = _cautious_adamw_update(p_t, g_t, z_t, z_t, keys, wd=wd, key_lr_mults=mults, **b_kw)
    pk_w, _, _ = _cautious_adamw_packed(
        p_t, g_t, z_t, z_t, ["event_gru.dw1_w"], wd=wd, key_lr_mults=mults, **b_kw
    )
    for k in keys:
        np.testing.assert_allclose(
            np.asarray(p5_0[k] - p_t[k]), 5.0 * np.asarray(p1_0[k] - p_t[k]), rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(p5_w[k] - p5_0[k]),
            -float(lr) * wd * np.asarray(p_t[k]),
            rtol=1e-5,
            atol=1e-6,
        )
        ref_t, _, _ = _cautious_adamw_tensor(
            p_t[k], g_t[k], z_t[k], z_t[k], wd=wd, **{**b_kw, "lr": lr * jnp.float32(5.0)}, wd_lr=lr
        )
        assert np.array_equal(np.asarray(p5_w[k]), np.asarray(ref_t))
    assert np.array_equal(np.asarray(pk_w["event_gru.dw1_w"]), np.asarray(p5_w["event_gru.dw1_w"]))


if __name__ == "__main__":
    for _fn in (
        test_tv_ring_striped_bijection_and_declustering,
        test_tv_ring_npz_roundtrip_and_vm1_u_ring_upgrade,
        test_critic_update_averages_tv_aux_and_pure_vhead_loss_critic,
        test_sweep_post_assemble_masks_forced_ticks_from_adv_stats,
        test_pure_v_rl_auto_disables_dr_control_variate,
        test_zero_grad_wd_gate_and_decoupled_lr_mult_wd,
    ):
        _fn()
    print("ALL TV-RING DECLUSTERING & CRITIC/OPTIMIZER FIX TESTS PASSED!", flush=True)
