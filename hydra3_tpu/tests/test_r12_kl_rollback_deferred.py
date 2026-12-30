"""CPU regression tests for Spec #3: strided KL probe, single pack_weights, and deferred D2H."""

# ruff: noqa: E402
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
if str(_ROOT / "hydra3_tpu") not in sys.path:
    sys.path.insert(0, str(_ROOT / "hydra3_tpu"))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, SEQ_LEN, V72ModelConfig, V72RlConfig
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import Hydra3TpuTrainer, PackedRolloutGroup, make_initial_train_state
from hydra3_tpu.trainer import _run_generation_body_method as rgb_mod
from hydra3_tpu.trainer.generation import actor_update as au_mod
from hydra3_tpu.trainer.generation import critic_update as cu_mod
from hydra3_tpu.trainer.generation import kl_rollback as kr_mod

try:
    from test_r12_kl_rollback_hardening import _TinyWirePool
except ModuleNotFoundError:
    from tests.test_r12_kl_rollback_hardening import _TinyWirePool


def _snap(tree: Any) -> list[np.ndarray]:
    return [np.array(jax.device_get(x), copy=True) for x in jax.tree.leaves(tree)]


def _diff(tree: Any, ref: list[np.ndarray]) -> bool:
    return any(
        not np.array_equal(np.asarray(jax.device_get(c)), r)
        for c, r in zip(jax.tree.leaves(tree), ref, strict=True)
    )


def _make_pkt(bm: int) -> PackedRolloutGroup:
    rid, b2, z = jnp.arange(bm, dtype=jnp.int32), jnp.zeros((bm, 3, 2), jnp.uint32), jnp.zeros
    ev = jnp.broadcast_to(rid[:, None], (bm, 72)).astype(jnp.uint32)
    t, d = z((bm, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.bfloat16), z((bm, 32, 16), jnp.int8)
    lc, b1 = jnp.full((bm,), 4, jnp.int32), z((bm, 4, 37), jnp.uint8)
    return PackedRolloutGroup(t, None, ev, rid, d, lc, b1, b2, b2, rid & 3)


def _make_trainer(seed: int, **rl_ex: Any) -> tuple[Hydra3TpuTrainer, Any, dict[str, Any]]:
    base = {"width": 64, "depth": 2, "heads": 1, "ff_dim": 128, "wire_version": 6}
    a_cfg, q_cfg = V72ModelConfig(**base), V72ModelConfig(**(base | {"is_priv_qcritic": True}))
    ap, qp = init_model_params(a_cfg, seed=seed), init_model_params(q_cfg, seed=seed + 1)
    kw: dict[str, Any] = {"gens": 4, "batch_per_cohort": 8, "num_cohorts": 2, "horizon": 4}
    kw |= {"num_minibatches": 2, "ppo_epochs": 1, "critic_epochs": 1, "critic_warmup_gens": 0}
    kw |= {"critic_replay_gens": 0, "use_vgrp": False, "use_q_boost": False, "b1_weight": 0.0}
    kw |= {"alpha_q_start": 0.0, "alpha_q_end": 0.0, "skip_actor_value_head": True}
    kw |= {"b2_weight": 0.0, "kl_ema_beta": 0.01, "kl_ema_end": 0.01, "actor_lr": 1e-3}
    rc = V72RlConfig(**(kw | {"critic_lr": 1e-3, **rl_ex}))
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rc, pack_steps=1, seed=seed + 2, auto_warmup_compile=False)
    st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=seed + 3)
    mode, orig_get_a = {"explode": False, "mb": 0}, tr._get_actor_mb_step_fn

    def _explode(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        wo = p["scorer.w_out"]
        return p | {"scorer.w_out": wo * jnp.asarray(-30.0, dtype=wo.dtype)}

    def _wrap_a(pa: bool, ha: bool) -> Any:
        base_fn = orig_get_a(pa, ha)

        def _inner(*a: Any, **k: Any) -> Any:
            idx, mode["mb"] = mode["mb"], mode["mb"] + 1
            out = base_fn(*a, **k)
            return (_explode(out[0]), *out[1:]) if (mode["explode"] and idx == 1) else out

        return _inner

    tr._get_actor_mb_step_fn = _wrap_a  # type: ignore[method-assign]
    return tr, st, mode


def _wrap_resolve(evs: list[str], tag: str) -> Any:
    orig_res = kr_mod.resolve_pending_kl_rollback

    def _fn(t: Any, c: Any) -> None:
        had = c.kl_rb_pending is not None
        orig_res(t, c)
        evs.append(f"{tag}:{had}->{c.kl_rb_pending is None}")

    return _fn


def test_1_slice_probe_rows_skip_encoded_and_single_pack_weights() -> None:
    """Verify strided row slicing, skip_encoded_output=True, and single pack_weights."""
    assert kr_mod._KL_PROBE_MAX_ROWS_PER_GROUP == 512
    for bm in (4096, 1024, 768, 512, 8):
        pkt = _make_pkt(bm)
        old = jnp.broadcast_to(jnp.arange(bm, dtype=jnp.float32)[:, None], (bm, 32))
        hero = (jnp.arange(bm, dtype=jnp.int32) % 2) == 0
        pkt_s, old_s, hero_s = kr_mod._slice_probe_rows(pkt, old, hero)
        if bm <= 512:
            assert pkt_s is pkt and old_s is old and hero_s is hero
            continue
        stride = bm // 512
        exp = np.arange(0, stride * 512, stride, dtype=np.int32)
        assert pkt_s.legal_counts.shape == (512,) and pkt_s.priv_extra_bf16 is None
        assert old_s.shape == (512, 32) and hero_s.shape == (512,)
        assert np.array_equal(np.asarray(pkt_s.event_lens), exp)
        assert np.array_equal(np.asarray(old_s[:, 0], dtype=np.int32), exp)
        assert np.array_equal(np.asarray(hero_s), (exp % 2) == 0)
    p0, o0, h0 = _make_pkt(1024), jnp.zeros((1024, 32), jnp.float32), jnp.ones((1024,), jnp.bool_)
    assert kr_mod._slice_probe_rows(p0, o0, h0, max_rows=0) == (p0, o0, h0)

    pack_calls, fwd_recs = [], []

    def _fake_fwd(params: Any, _cfg: Any, _tok: Any, **kw: Any) -> Any:
        b = int(kw["legal_counts"].shape[0])
        fwd_recs.append((kw.get("skip_encoded_output"), "_stacked_rollout_w" in params, b))
        return SimpleNamespace(action_logits=jnp.zeros((b, 32), jnp.float32))

    cfg_v = V72ModelConfig(width=128, depth=4, heads=2, ff_dim=128, wire_version=6)
    mega = SimpleNamespace(pack_weights=lambda p, _c: (pack_calls.append(1), p["dummy"] + 1)[1])
    sk = {
        "_post_step_kl_probe_fn": None,
        "actor_cfg": cfg_v,
        "rl_cfg": SimpleNamespace(num_cohorts=2),
    }
    stub = SimpleNamespace(**sk, rollout_kernel_ops={"rollout_mega_6l": mega})
    pkts_4 = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *([_make_pkt(1024)] * 4))
    lp4, h4 = jnp.full((4, 1024, 32), -math.log(4.0)), jnp.ones((4, 1024), jnp.bool_)
    with patch.object(kr_mod, "forward_model", _fake_fwd):
        pfn = kr_mod._get_post_step_kl_probe_fn(stub)
        o2 = pfn({"dummy": jnp.float32(3.0)}, pkts_4, lp4, h4)
        assert math.isfinite(float(o2)) and len(pack_calls) == 1
        assert fwd_recs == [(True, True, 512)] * 2
        fwd_recs.clear()
        p_pre = {"dummy": jnp.float32(3.0), "_stacked_rollout_w": jnp.float32(4.0)}
        lp1, h1 = jnp.full((768, 32), -math.log(4.0)), jnp.ones((768,), jnp.bool_)
        o1 = pfn(p_pre, _make_pkt(768), lp1, h1)
        assert math.isfinite(float(o1)) and len(pack_calls) == 1
        assert fwd_recs == [(True, True, 512)]


def test_2_deferred_order_rollback_and_ema_preservation() -> None:
    """Verify exact deferred event sequence and bit-exact actor/EMA preservation on rollback."""
    kw = {"max_cohort_kl_rollback": 0.05, "eval_ema_beta": 0.99, "enable_edm2_ema": True}
    tr, st, mode = _make_trainer(51, **kw)
    tr.set_eval_actor(st.actor_ema, steps=1)
    tr.set_edm2_actors([st.actor_ema, st.actor_ema], step=1)
    pool, evs = _TinyWirePool(), []
    orig_enq, orig_pf = kr_mod.enqueue_kl_rollback_probe, kr_mod._prefetch_d2h
    orig_prep = rgb_mod.prepare_critic_update

    def _wrap(getter: Any, tag: str) -> Any:
        def _g(*ga: Any, **gk: Any) -> Any:
            base = getter(*ga, **gk)
            return lambda *a, **k: (evs.append(tag), base(*a, **k))[1]

        return _g

    tr._get_critic_mb_step_fn = _wrap(tr._get_critic_mb_step_fn, "critic_mb")  # type: ignore[method-assign]
    tr._get_end_of_gen_finalize_fn = _wrap(tr._get_end_of_gen_finalize_fn, "eog_fn")  # type: ignore[method-assign]
    exp = ["pf", "enq:True", "prep:True", "critic_mb", "critic_mb", "res:True->True", "eog_fn"]

    def _enq(t: Any, c: Any, **k: Any) -> None:
        orig_enq(t, c, **k)
        evs.append(f"enq:{c.kl_rb_pending is not None}")

    def _prep(t: Any, c: Any) -> None:
        evs.append(f"prep:{c.kl_rb_pending is not None}")
        orig_prep(t, c)

    try:
        with (
            patch.object(au_mod, "enqueue_kl_rollback_probe", _enq),
            patch.object(kr_mod, "_prefetch_d2h", lambda a: (evs.append("pf"), orig_pf(a))),
            patch.object(rgb_mod, "prepare_critic_update", _prep),
            patch.object(cu_mod, "resolve_pending_kl_rollback", _wrap_resolve(evs, "res")),
        ):
            st, m1 = tr.run_generation(st, pool, gen=1)
            assert m1["actor_stepped"] == 1.0 and m1["kl_rollback_triggered"] == 0.0 and evs == exp
            assert tr._actor_eval_ema is not None and tr._actor_edm2_emas is not None
            t1 = (st.actor, st.actor_opt, st.actor_ema, tr._actor_eval_ema, tr._actor_edm2_emas)
            refs, pre_q, pre_qe = [_snap(x) for x in t1], _snap(st.privq), _snap(st.privq_ema)
            pre_st = (tr.actor_opt_steps, tr._eval_ema_steps, tr._edm2_step, tr.critic_opt_steps)

            evs.clear()
            mode["explode"], mode["mb"] = True, 0
            st, m2 = tr.run_generation(st, pool, gen=2)
            assert m2["kl_rollback_triggered"] == 1.0 and m2["actor_stepped"] == 0.0 and evs == exp
            t2 = (st.actor, st.actor_opt, st.actor_ema, tr._actor_eval_ema, tr._actor_edm2_emas)
            assert not any(_diff(tree, ref) for tree, ref in zip(t2, refs, strict=True))
            assert (tr.actor_opt_steps, tr._eval_ema_steps, tr._edm2_step) == pre_st[:3]
            assert tr.critic_opt_steps == pre_st[3] + 2
            assert _diff(st.privq, pre_q) and _diff(st.privq_ema, pre_qe)
    finally:
        tr.close()


def test_3_opd_buffer_resolves_before_opd_step_and_default_off() -> None:
    """Verify OPD buffer resolves KL rollback strictly before actor_opd_buf_fn and default-OFF."""
    tr, st, mode = _make_trainer(61, max_cohort_kl_rollback=0.05)
    pool, evs = _TinyWirePool(), []

    def _sample(_bsz: int) -> dict[str, np.ndarray]:
        z2, z32 = np.zeros((2,), np.float32), np.zeros((2, 32), np.float32)
        o2, tp = np.ones((2,), np.float32), np.zeros((2, SEQ_LEN, PUBLIC_WIRE_WIDTH), np.uint16)
        d: dict[str, np.ndarray] = {"tok_pub_u16": tp, "events_u32": np.zeros((2, 72), np.uint32)}
        d |= {"event_lens": np.ones((2,), np.int32), "desc_bk": np.zeros((2, 32, 16), np.int8)}
        d |= {"legal_counts": np.full((2,), 4, np.int32), "override_mask": z2, "dq_gain": z2}
        d |= dict.fromkeys(("sigma_star", "q_completed", "old_logits"), z32)
        return d | {"gamma_purif": o2, "valid_row_mask": o2}

    tr._has_opd_buffer = True
    tr._opd_buffer = SimpleNamespace(sample_batch=_sample, telemetry=lambda: {"active_shards": 1.0})  # type: ignore[assignment]
    tr._get_actor_opd_buf_step_fn = lambda *_a, **_k: (  # type: ignore[method-assign]
        lambda ap_, ao_, *__, **___: (evs.append("opd_buf"), (ap_, ao_, {}, jnp.float32(0.0)))[1]
    )
    try:
        with (
            patch.object(au_mod, "resolve_pending_kl_rollback", _wrap_resolve(evs, "res_a")),
            patch.object(cu_mod, "resolve_pending_kl_rollback", _wrap_resolve(evs, "res_c")),
        ):
            st, m1 = tr.run_generation(st, pool, gen=1)
            assert m1["actor_stepped"] == 1.0 and evs == [
                "res_a:True->True",
                "opd_buf",
                "res_c:False->True",
            ]
            evs.clear()
            mode["explode"], mode["mb"] = True, 0
            pre_a, pre_o = _snap(st.actor), _snap(st.actor_opt)
            st, m2 = tr.run_generation(st, pool, gen=2)
            assert m2["kl_rollback_triggered"] == 1.0 and evs == [
                "res_a:True->True",
                "res_c:False->True",
            ]
            assert not _diff(st.actor, pre_a) and not _diff(st.actor_opt, pre_o)
    finally:
        tr.close()

    tr0, st0, _ = _make_trainer(65, max_cohort_kl_rollback=0.0)
    seen, orig_prep = [], rgb_mod.prepare_critic_update

    def _chk(t: Any, c: Any) -> None:
        seen.append(c.kl_rb_pending is not None)
        orig_prep(t, c)

    try:
        with patch.object(rgb_mod, "prepare_critic_update", _chk):
            tr0.run_generation(st0, _TinyWirePool(), gen=1)
        assert (
            seen == [False]
            and tr0._post_step_kl_probe_fn is None
            and tr0._kl_rb_snapshot_fn is None
        )
    finally:
        tr0.close()


if __name__ == "__main__":
    for _n, _f in sorted(globals().items()):
        if _n.startswith("test_") and callable(_f):
            _t0 = time.perf_counter()
            _f()
            print(f"[PASS] {_n} ({time.perf_counter() - _t0:.2f}s)", flush=True)
