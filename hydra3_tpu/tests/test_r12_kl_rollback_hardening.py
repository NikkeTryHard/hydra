"""CPU regression tests hardening the KL rollback guard (P0-1, P0-2, P0-3, P1-1, P1-3)."""

# ruff: noqa: E402
from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import math
import sys
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, SEQ_LEN, V72ModelConfig, V72RlConfig
from hydra3_tpu.model import forward_model
from hydra3_tpu.optim import generation_schedule
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import Hydra3TpuTrainer, PackedRolloutGroup, make_initial_train_state
from hydra3_tpu.trainer.generation import kl_rollback as kl_rollback_mod
from hydra3_tpu.trainer.generation.kl_rollback import (
    _get_post_step_kl_probe_fn,
    _get_snapshot_actor_opt_fn,
    _select_probe_group_indices,
    evaluate_and_maybe_rollback_actor,
)
from hydra3_tpu.trainer.generation.state import GenerationState


def _tiny_cfg(*, priv: bool = False, **extra: Any) -> V72ModelConfig:
    kw: dict[str, Any] = {"width": 64, "depth": 2, "heads": 1, "ff_dim": 128}
    kw |= {"wire_version": 6, "is_priv_qcritic": priv, **extra}
    return V72ModelConfig(**kw)


def _tiny_rl(**extra: Any) -> V72RlConfig:
    kw: dict[str, Any] = {"gens": 4, "batch_per_cohort": 8, "num_cohorts": 2, "horizon": 8}
    kw |= {"ppo_epochs": 1, "critic_epochs": 1, "critic_warmup_gens": 0, "critic_replay_gens": 0}
    kw |= {"use_vgrp": False, "use_q_boost": False, "alpha_q_start": 0.0, "alpha_q_end": 0.0}
    kw |= {"skip_actor_value_head": True, "b1_weight": 0.0, "b2_weight": 0.0}
    kw |= {"kl_ema_beta": 0.0, "kl_ema_end": 0.0, "actor_lr": 1.0e-4, "critic_lr": 1.0e-3}
    kw |= extra
    return V72RlConfig(**kw)


def _snap(tree: Any) -> list[np.ndarray]:
    return [np.array(jax.device_get(x), copy=True) for x in jax.tree.leaves(tree)]


def _eq_snap(tree: Any, ref: list[np.ndarray]) -> None:
    for cur, r in zip(jax.tree.leaves(tree), ref, strict=True):
        assert np.array_equal(np.asarray(jax.device_get(cur)), r)


def _make_group_pkt(
    bm: int = 8, *, seed: int = 100, legal_counts: np.ndarray | None = None
) -> PackedRolloutGroup:
    rng = np.random.default_rng(seed)
    lcs = (
        np.full((bm,), 4, np.int32)
        if legal_counts is None
        else np.asarray(legal_counts, dtype=np.int32)
    )
    desc = np.full((bm, 32, 16), -1, np.int8)
    for b in range(bm):
        for k in range(int(lcs[b])):
            desc[b, k, 1], desc[b, k, 3] = 1, k
    tok = jnp.asarray(rng.uniform(0.0, 0.25, (bm, SEQ_LEN, PUBLIC_WIRE_WIDTH)), jnp.bfloat16)
    b2z = jnp.zeros((bm, 3, 2), jnp.uint32)
    return PackedRolloutGroup(
        tok_pub_bf16=tok,
        priv_extra_bf16=None,
        events_u32=jnp.asarray(rng.integers(0, 64, (bm, 72), np.uint32)),
        event_lens=jnp.full((bm,), 4, jnp.int32),
        desc_bk=jnp.asarray(desc),
        legal_counts=jnp.asarray(lcs),
        b1_cd1_u8=jnp.zeros((bm, 4, 37), jnp.uint8),
        b2_wait_u32=b2z,
        b2_danger_u32=b2z,
        actor_seat=jnp.arange(bm, dtype=jnp.int32) & 3,
    )


def _stack_pkts(pkts: list[PackedRolloutGroup]) -> PackedRolloutGroup:
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *pkts)


def _manual_forward_and_reverse_kl(
    new_logits: np.ndarray,
    old_lp: np.ndarray,
    legal_counts: np.ndarray,
    hero: np.ndarray,
) -> tuple[float, float]:
    """Reference float64 forward D_KL(p_old || p_new) and reverse D_KL(p_new || p_old)."""
    fwd_sum = 0.0
    rev_sum = 0.0
    n_act = 0
    for i in range(new_logits.shape[0]):
        lc = int(legal_counts[i])
        if lc < 2 or not bool(hero[i]):
            continue
        z_new = new_logits[i, :lc].astype(np.float64)
        z_old = old_lp[i, :lc].astype(np.float64)
        lp_new = z_new - np.log(np.sum(np.exp(z_new - np.max(z_new)))) - np.max(z_new)
        lp_old = z_old - np.log(np.sum(np.exp(z_old - np.max(z_old)))) - np.max(z_old)
        p_new = np.exp(lp_new)
        p_old = np.exp(lp_old)
        fwd_sum += float(np.sum(p_old * (lp_old - lp_new)))
        rev_sum += float(np.sum(p_new * (lp_new - lp_old)))
        n_act += 1
    assert n_act > 0
    return fwd_sum / float(n_act), rev_sum / float(n_act)


class _TinyWirePool:
    """Deterministic Wire-6 CPU mock pool supporting multi-cohort rollouts."""

    def __init__(self, batch: int = 8, num_cohorts: int = 2) -> None:
        self.batch_per_cohort, self.num_cohorts = batch, num_cohorts
        self._step = [0] * num_cohorts
        self._views = [self._make_view(c) for c in range(num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B, st = self.batch_per_cohort, self._step[c]
        rng = np.random.default_rng(1700 + c * 71 + st * 17)
        lcs = np.full((B,), 4, np.int32)
        lcs[0] = 1
        dbk, aids = np.full((B, 32, 16), -1, np.int8), np.full((B, 32), -1, np.int32)
        for b in range(B):
            for k in range(int(lcs[b])):
                dbk[b, k, 1], dbk[b, k, 3], aids[b, k] = 1, k, k
        b1 = np.zeros((B, 4, 37), np.uint8)
        b1[:, :, :8] = 1
        term = np.full((B,), int(st > 0 and st % 4 == 0), np.uint8)
        tp = rng.integers(0x3C00, 0x3E00, (B, SEQ_LEN, PUBLIC_WIRE_WIDTH), np.uint16)
        ds4 = rng.normal(0.0, 2000.0, (B, 4)).astype(np.float32)
        ds4 -= np.mean(ds4, axis=1, keepdims=True)
        rk4 = np.stack([np.roll(np.arange(4, dtype=np.int8), (b + c + st) & 3) for b in range(B)])
        v: dict[str, np.ndarray] = {"tok_pub_u16": tp, "tok_pub_pad128_u16": tp.copy()}
        v["priv_extra_u16"] = rng.integers(0x3C00, 0x3E00, (B, SEQ_LEN, 16), np.uint16)
        v["events_u32"] = rng.integers(0, 64, (B, 72), np.uint32)
        v["event_lens"] = np.full((B,), 4, np.int32)
        v |= {"desc_bk": dbk, "cand_action_id_bk": aids, "legal_counts": lcs, "b1_cd1_u8": b1}
        v["b2_wait_u64"] = np.zeros((B, 3), np.uint64)
        v["b2_danger_u64"] = np.zeros((B, 3), np.uint64)
        v["actor_seat"] = (np.arange(B, dtype=np.int32) + st) & 3
        v["prev_actor_seat"] = np.arange(B, dtype=np.int32) & 3
        v |= {"term_done": term, "kyoku_done": term, "term_rank4": rk4, "ds4_pts": ds4}
        v["scores4"], v["quad_gen"] = np.full((B, 4), 250, np.int32), np.ones((B,), np.int32)
        v |= {k: np.zeros((B,), np.int32) for k in ("round_key", "init_dealer", "kyotaku")}
        v |= {k: np.ones((B,), np.uint8) for k in ("step_call_opp", "step_riichi_opp")}
        u0 = ("step_call_chosen", "step_riichi_ch", "step_win_legal", "step_win_chosen")
        v |= {k: np.zeros((B,), np.uint8) for k in (*u0, "step_ron", "step_tsumo", "is_terminated")}
        return v

    def reset_cohort(self, c: int, *_a: Any, **_kw: Any) -> None:
        self._step[c], self._views[c] = 0, self._make_view(c)

    def step_and_encode(self, c: int, *_a: Any, **_kw: Any) -> None:
        self._step[c] += 1
        self._views[c] = self._make_view(c)

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]


def test_1_p0_3_donation_safe_cached_snapshot() -> None:
    """Verify P0-3 cached snapshot copy survives donate_argnums=(0, 1) bit-exact."""
    a_cfg, q_cfg = _tiny_cfg(), _tiny_cfg(priv=True)
    ap, qp = init_model_params(a_cfg, seed=11), init_model_params(q_cfg, seed=12)
    rc = _tiny_rl(num_minibatches=2, max_cohort_kl_rollback=0.05)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rc, pack_steps=1, seed=13, auto_warmup_compile=False)
    try:
        assert tr._kl_rb_snapshot_fn is None
        snap_fn = _get_snapshot_actor_opt_fn(tr)
        assert tr._kl_rb_snapshot_fn is snap_fn
        assert _get_snapshot_actor_opt_fn(tr) is snap_fn

        st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=14)
        ref_a, ref_o = _snap(st.actor), _snap(st.actor_opt)
        snap_a, snap_o = snap_fn(st.actor, st.actor_opt)
        jax.block_until_ready((snap_a, snap_o))

        @jax.jit(donate_argnums=(0, 1))
        def _donate_mutate(actor_p: Any, actor_opt: Any) -> tuple[Any, Any]:
            return jax.tree.map(lambda x: x + jnp.asarray(1, dtype=x.dtype), (actor_p, actor_opt))

        mut_a, mut_o = _donate_mutate(st.actor, st.actor_opt)
        jax.block_until_ready((mut_a, mut_o))

        orig_leaves = [
            x for x in jax.tree.leaves((st.actor, st.actor_opt)) if isinstance(x, jax.Array)
        ]
        snap_leaves = [x for x in jax.tree.leaves((snap_a, snap_o)) if isinstance(x, jax.Array)]
        assert orig_leaves and len(orig_leaves) == len(snap_leaves)
        assert all(leaf.is_deleted() for leaf in orig_leaves)
        assert all(not leaf.is_deleted() for leaf in snap_leaves)

        _eq_snap(snap_a, ref_a)
        _eq_snap(snap_o, ref_o)
        assert any(
            not np.array_equal(np.asarray(jax.device_get(m)), r)
            for m, r in zip(jax.tree.leaves(mut_a), ref_a, strict=True)
        )
    finally:
        tr.close()


def test_2_p0_1_exact_forward_kl_and_multi_cohort_probe() -> None:
    """Verify P0-1 exact forward KL (distinct from reverse KL) and Cohort-1 shift detection."""
    assert _select_probe_group_indices(16, 2) == (0, 8)
    assert _select_probe_group_indices(8, 2) == (0, 4)
    assert _select_probe_group_indices(1, 2) == (0,) and _select_probe_group_indices(1, 1) == (0,)
    assert _select_probe_group_indices(16, 1) == (0,)
    assert _select_probe_group_indices(12, 3) == (0, 4, 8)

    a_cfg, q_cfg = _tiny_cfg(), _tiny_cfg(priv=True)
    ap = init_model_params(a_cfg, seed=21)
    rc = _tiny_rl(num_cohorts=2, num_minibatches=2, max_cohort_kl_rollback=0.05)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rc, pack_steps=1, seed=22, auto_warmup_compile=False)
    try:
        lcs = np.array([1, 4, 3, 4, 4, 3, 4, 4], dtype=np.int32)
        hero_np = np.array([True, False, True, True, True, True, True, True], dtype=np.bool_)
        pkt = _make_group_pkt(bm=8, seed=23, legal_counts=lcs)

        @jax.jit
        def _jit_logits(params: Any, p: PackedRolloutGroup) -> jax.Array:
            out = forward_model(
                params,
                a_cfg,
                p.tok_pub_bf16,
                events_u32=p.events_u32,
                event_lens=p.event_lens,
                desc_bk=p.desc_bk,
                legal_counts=p.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                skip_q_pub_head=True,
                kernel_ops=tr.rollout_kernel_ops,
            )
            assert out.action_logits is not None
            return out.action_logits

        new_z = np.asarray(_jit_logits(ap, pkt), dtype=np.float32)

        # Build strongly asymmetric old_lp so forward KL and reverse KL diverge widely.
        old_np = np.full((8, 32), -1.0e30, dtype=np.float32)
        for i in range(8):
            lc = int(lcs[i])
            if lc == 1:
                old_np[i, 0] = float("nan")
                continue
            skew = np.array([4.2, -2.5, -1.8, 0.3], dtype=np.float32)[:lc]
            z_old = new_z[i, :lc] + skew
            z_old = z_old - float(np.max(z_old))
            old_np[i, :lc] = z_old - float(np.log(np.sum(np.exp(z_old))))
        old_np[1, :4] = float("nan")  # Masked out when hero is False.

        manual_fwd, manual_rev = _manual_forward_and_reverse_kl(new_z, old_np, lcs, hero_np)
        assert abs(manual_fwd - manual_rev) > 0.25

        probe_fn = _get_post_step_kl_probe_fn(tr)
        kl_single = float(probe_fn(ap, pkt, jnp.asarray(old_np), jnp.asarray(hero_np)))
        assert math.isfinite(kl_single) and abs(kl_single - manual_fwd) < 1.0e-5
        assert abs(kl_single - manual_rev) > 0.25

        # Multi-cohort 16-group stack: Cohort 0 (0..7) has 0 KL; Cohort 1 (8..15) shifts strongly.
        new_lp_exact = np.full((8, 32), -1.0e30, dtype=np.float32)
        for i in range(8):
            lc = int(lcs[i])
            z = new_z[i, :lc] - float(np.max(new_z[i, :lc]))
            new_lp_exact[i, :lc] = z - float(np.log(np.sum(np.exp(z))))
        pkts_16 = _stack_pkts([pkt] * 16)
        old_16 = jnp.asarray(np.stack([new_lp_exact] * 8 + [old_np] * 8, axis=0))
        hero_16 = jnp.asarray(np.stack([hero_np] * 16, axis=0))
        kl_multi = float(probe_fn(ap, pkts_16, old_16, hero_16))
        assert math.isfinite(kl_multi) and kl_multi > 0.25
        assert abs(kl_multi - 0.5 * manual_fwd) < 1.0e-5
    finally:
        tr.close()


def test_3_p0_2_nonfinite_logit_guard_and_rollback() -> None:
    """Verify P0-2 NaN/+Inf/-Inf logits return NaN (never 0.0) and trigger rollback."""
    a_cfg = _tiny_cfg(logit_softcap=0.0)
    q_cfg = _tiny_cfg(priv=True)
    ap, qp = init_model_params(a_cfg, seed=31), init_model_params(q_cfg, seed=32)
    rc = _tiny_rl(num_cohorts=2, num_minibatches=2, max_cohort_kl_rollback=10.0)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rc, pack_steps=1, seed=33, auto_warmup_compile=False)
    try:
        st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=34)
        lcs = np.array([1, 4, 4, 4, 4, 4, 4, 4], dtype=np.int32)
        hero = jnp.asarray([True, False, True, True, True, True, True, True], dtype=jnp.bool_)
        pkt = _make_group_pkt(bm=8, seed=35, legal_counts=lcs)
        old_lp = jnp.full((8, 32), -math.log(4.0), dtype=jnp.float32)
        probe_fn = _get_post_step_kl_probe_fn(tr)

        for bad_idx, bad_val in enumerate((float("nan"), float("inf"), float("-inf")), start=1):
            bad_p = dict(st.actor)
            bad_p["scorer.b_out"] = jnp.full_like(st.actor["scorer.b_out"], bad_val)
            kl_only = float(probe_fn(bad_p, pkt, old_lp, hero))
            assert math.isnan(kl_only), f"Expected NaN for b_out={bad_val}, got {kl_only}"

            out_pair = np.asarray(
                probe_fn(bad_p, pkt, old_lp, hero, (jnp.float32(0.0),)), dtype=np.float32
            )
            assert math.isnan(float(out_pair[0])) and float(out_pair[1]) == 0.0

            ctx = GenerationState(
                gen=bad_idx,
                actor_p=bad_p,
                actor_opt=st.actor_opt,
                actor_stepped=True,
                pkts_all=pkt,
                old_all=old_lp,
                hero_all=hero,
                actor_nfs=[jnp.float32(0.0)],
            )
            tr.actor_opt_steps = 4
            evaluate_and_maybe_rollback_actor(
                tr,
                ctx,
                kl_rb_thr=10.0,
                pre_actor_p=st.actor,
                pre_actor_opt=st.actor_opt,
                pre_actor_opt_steps=0,
                pre_actor_pion_inited=False,
            )
            assert ctx.kl_rollback_triggered is True and math.isnan(ctx.kl_rollback_val)
            assert ctx.actor_nonfinite_rolled_back is True and ctx.actor_stepped is False
            assert ctx.actor_nfs == [] and tr.actor_opt_steps == 0
            assert ctx.actor_p is st.actor and ctx.actor_opt is st.actor_opt
            assert tr.kl_rollback_count == bad_idx
            assert math.isclose(tr._actor_lr_rollback_mult, 0.5)

        # Single active legal action slot corrupted to NaN/+Inf/-Inf (all other logits finite).
        base_logits = np.zeros((8, 32), dtype=np.float32)
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            corrupted = base_logits.copy()
            corrupted[2, 1] = bad_val

            def _fake_fwd(*_a: Any, _z: np.ndarray = corrupted, **_kw: Any) -> Any:
                return SimpleNamespace(action_logits=jnp.asarray(_z, dtype=jnp.float32))

            tr._post_step_kl_probe_fn = None
            with patch.object(kl_rollback_mod, "forward_model", _fake_fwd):
                kl_slot = float(_get_post_step_kl_probe_fn(tr)(st.actor, pkt, old_lp, hero))
            assert math.isnan(kl_slot), f"Single-slot {bad_val} must yield NaN, got {kl_slot}"

        # Non-finite logits strictly on inactive rows or padding slots (>= lc) must NOT trip.
        masked_only = base_logits.copy()
        masked_only[0, 0] = float("nan")  # forced move (lc == 1)
        masked_only[1, 0] = float("inf")  # non-hero row
        masked_only[2, 4] = float("-inf")  # padding slot >= lc(4)

        def _fake_fwd_masked(*_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(action_logits=jnp.asarray(masked_only, dtype=jnp.float32))

        tr._post_step_kl_probe_fn = None
        with patch.object(kl_rollback_mod, "forward_model", _fake_fwd_masked):
            kl_safe = float(_get_post_step_kl_probe_fn(tr)(st.actor, pkt, old_lp, hero))
        assert math.isfinite(kl_safe) and abs(kl_safe) < 1.0e-6
    finally:
        tr.close()


def test_4_p0_1_p1_1_p1_3_multi_mb8_end_to_end_and_default_off() -> None:
    """Verify multi-MB (8 MB) mb=7 explosion/NF rollback, LR log, state I/O, reset, default-OFF."""
    a_cfg, q_cfg = _tiny_cfg(), _tiny_cfg(priv=True)
    ap, qp = init_model_params(a_cfg, seed=41), init_model_params(q_cfg, seed=42)
    rc = _tiny_rl(
        num_cohorts=2,
        horizon=8,
        num_minibatches=8,
        actor_lr=1.0e-4,
        max_cohort_kl_rollback=0.05,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rc, pack_steps=1, seed=43, auto_warmup_compile=False)
    st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=44)
    pool = _TinyWirePool(batch=8, num_cohorts=2)

    orig_get_mb = tr._get_actor_mb_step_fn
    mode: dict[str, Any] = {"kind": "explode_mb7", "seen": []}

    def _wrapped_get_mb(pion_act: bool, hb_act: bool) -> Any:
        base_fn = orig_get_mb(pion_act, hb_act)

        def _mb_intercept(*args: Any, **kwargs: Any) -> Any:
            mb_idx = len(mode["seen"])
            mode["seen"].append(mb_idx)
            new_p, new_opt, mb_aux, gn, gna, gnb, nf = base_fn(*args, **kwargs)
            if mb_idx == 7 and mode["kind"] == "explode_mb7":
                mod_p = dict(new_p)
                w_out = new_p["scorer.w_out"]
                pert_out = jnp.where(
                    (jnp.arange(w_out.shape[0]) % 2) == 0,
                    jnp.float32(6.0),
                    jnp.float32(-6.0),
                ).astype(w_out.dtype)
                mod_p["scorer.w_out"] = w_out + pert_out
                w_tp = new_p["scorer.w_tile_prim"]
                pert_tp = jnp.sin(jnp.arange(w_tp.size, dtype=jnp.float32)).reshape(w_tp.shape)
                mod_p["scorer.w_tile_prim"] = w_tp + (jnp.float32(2.5) * pert_tp).astype(w_tp.dtype)
                new_p = mod_p
            elif mb_idx == 7 and mode["kind"] == "nf_mb7":
                nf = jnp.float32(1.0)
            elif mb_idx == 7 and mode["kind"] == "nan_probe_mb7":
                mod_p = dict(new_p)
                mod_p["scorer.b_out"] = jnp.full_like(new_p["scorer.b_out"], float("nan"))
                new_p = mod_p
            return new_p, new_opt, mb_aux, gn, gna, gnb, nf

        return _mb_intercept

    tr._get_actor_mb_step_fn = _wrapped_get_mb  # type: ignore[method-assign]
    try:
        pre_a1, pre_o1 = _snap(st.actor), _snap(st.actor_opt)

        # Gen 1: explosion injected ONLY on final minibatch mb=7 of 8.
        mode["kind"], mode["seen"] = "explode_mb7", []
        st, m1 = tr.run_generation(st, pool, gen=1)
        assert mode["seen"] == list(range(8)) and m1["approx_kl"] < 0.05
        assert tr._kl_rb_snapshot_fn is not None and tr._post_step_kl_probe_fn is not None
        assert m1["kl_rollback_triggered"] == 1.0 and m1["kl_rollback_count"] == 1.0
        assert m1["kl_rollback_consecutive"] == 1.0 and m1["kl_rollback_repeat_halt"] == 0.0
        assert math.isfinite(m1["kl_rollback_kl"]) and m1["kl_rollback_kl"] > 0.05
        assert math.isclose(
            m1["actor_lr"], 1.0 * generation_schedule(1, rc)["actor_lr"], rel_tol=1.0e-5
        )
        assert math.isclose(m1["actor_lr_rollback_mult"], 0.5)
        assert m1["actor_nonfinite"] == 0.0 and m1["nonfinite"] == 0.0
        assert m1["actor_nonfinite_rolled_back"] == 0.0
        assert m1["actor_stepped"] == 0.0 and tr.actor_opt_steps == 0
        _eq_snap(st.actor, pre_a1)
        _eq_snap(st.actor_opt, pre_o1)

        # Gen 2: non-finite flag injected on final minibatch mb=7 of 8 -> repeat-halt.
        mode["kind"], mode["seen"] = "nf_mb7", []
        st, m2 = tr.run_generation(st, pool, gen=2)
        assert mode["seen"] == list(range(8))
        assert m2["kl_rollback_triggered"] == 1.0 and m2["kl_rollback_count"] == 2.0
        assert m2["kl_rollback_consecutive"] == 2.0 and m2["kl_rollback_repeat_halt"] == 1.0
        assert m2["actor_nonfinite"] == 0.0 and m2["nonfinite"] == 0.0
        assert m2["actor_nonfinite_rolled_back"] == 1.0
        assert math.isclose(
            m2["actor_lr"], 0.5 * generation_schedule(2, rc)["actor_lr"], rel_tol=1.0e-5
        )
        assert math.isclose(m2["actor_lr_rollback_mult"], 0.5)
        assert m2["actor_stepped"] == 0.0 and tr.actor_opt_steps == 0
        _eq_snap(st.actor, pre_a1)
        _eq_snap(st.actor_opt, pre_o1)

        # Export/restore round-trip of consecutive_kl_rollbacks (+ absent key & negative clamp).
        exp = tr.export_trainer_state()
        assert exp["consecutive_kl_rollbacks"] == 2 and exp["kl_rollback_count"] == 2
        assert math.isclose(exp["actor_lr_rollback_mult"], 0.5)

        tr_r = Hydra3TpuTrainer(a_cfg, q_cfg, rc, pack_steps=1, seed=43, auto_warmup_compile=False)
        tr_compat = Hydra3TpuTrainer(
            a_cfg, q_cfg, rc, pack_steps=1, seed=43, auto_warmup_compile=False
        )
        try:
            tr_r.restore_trainer_state(exp)
            assert tr_r._consecutive_kl_rollbacks == 2
            tr_r.restore_trainer_state({"consecutive_kl_rollbacks": -9})
            assert tr_r._consecutive_kl_rollbacks == 0
            tr_compat.restore_trainer_state({"kl_rollback_count": 3, "actor_lr_rollback_mult": 0.5})
            assert tr_compat._consecutive_kl_rollbacks == 0 and tr_compat.kl_rollback_count == 3
        finally:
            tr_r.close()
            tr_compat.close()

        # Gen 3: clean accepted step resets consecutive counter & repeat-halt.
        mode["kind"], mode["seen"] = "normal", []
        st, m3 = tr.run_generation(st, pool, gen=3)
        assert mode["seen"] == list(range(8))
        assert m3["kl_rollback_triggered"] == 0.0 and m3["kl_rollback_count"] == 2.0
        assert m3["kl_rollback_consecutive"] == 0.0 and m3["kl_rollback_repeat_halt"] == 0.0
        assert m3["actor_nonfinite_rolled_back"] == 0.0 and tr._consecutive_kl_rollbacks == 0
        assert m3["actor_stepped"] == 1.0 and tr.actor_opt_steps == 8
        assert math.isclose(
            m3["actor_lr"], 0.5 * generation_schedule(3, rc)["actor_lr"], rel_tol=1.0e-5
        )
        assert math.isclose(m3["actor_lr_rollback_mult"], 0.5)
        assert any(
            not np.array_equal(np.asarray(jax.device_get(cur)), r)
            for cur, r in zip(jax.tree.leaves(st.actor), pre_a1, strict=True)
        )

        # Gen 4: NaN post-step probe logits trigger rollback without leaking NaN into metrics.
        pre_a4, pre_o4 = _snap(st.actor), _snap(st.actor_opt)
        mode["kind"], mode["seen"] = "nan_probe_mb7", []
        st, m4 = tr.run_generation(st, pool, gen=4)
        assert mode["seen"] == list(range(8))
        assert m4["kl_rollback_triggered"] == 1.0 and m4["kl_rollback_count"] == 3.0
        assert m4["kl_rollback_consecutive"] == 1.0 and m4["kl_rollback_repeat_halt"] == 0.0
        assert "kl_rollback_kl" not in m4
        assert m4["actor_nonfinite_rolled_back"] == 1.0
        assert m4["actor_nonfinite"] == 0.0 and m4["nonfinite"] == 0.0
        assert all(math.isfinite(float(v)) for v in m4.values() if isinstance(v, (int, float)))
        assert m4["actor_stepped"] == 0.0 and tr.actor_opt_steps == 8
        _eq_snap(st.actor, pre_a4)
        _eq_snap(st.actor_opt, pre_o4)
    finally:
        tr.close()

    # Default-OFF: zero rollback JIT compilations and zero rollback keys emitted.
    rc_off = _tiny_rl(
        num_cohorts=2, horizon=8, num_minibatches=8, actor_lr=1.0e-4, max_cohort_kl_rollback=0.0
    )
    tr_off = Hydra3TpuTrainer(
        a_cfg, q_cfg, rc_off, pack_steps=1, seed=45, auto_warmup_compile=False
    )
    try:
        st_off = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=46)
        _, m_off = tr_off.run_generation(st_off, _TinyWirePool(batch=8, num_cohorts=2), gen=1)
        assert tr_off._kl_rb_snapshot_fn is None and tr_off._post_step_kl_probe_fn is None
        assert all(
            not k.startswith("kl_rollback")
            and k not in ("actor_lr_rollback_mult", "actor_nonfinite_rolled_back")
            for k in m_off
        )
    finally:
        tr_off.close()


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _t0 = time.perf_counter()
            _fn()
            print(f"[PASS] {_name} ({time.perf_counter() - _t0:.2f}s)", flush=True)
