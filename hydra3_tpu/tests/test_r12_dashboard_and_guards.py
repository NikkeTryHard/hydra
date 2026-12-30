"""CPU unit tests for `--dual-clip`, KL rollback guard, and Report #12 5-part dashboard."""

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

import contextlib
import io
import json
import math
import sys
import tempfile
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.cli.train_rl.args import parse_args
from hydra3_tpu.cli.train_rl.r12_credit_probe import (
    backbone_post_block_probes,
    run_panel_backbone_probes_batched,
)
from hydra3_tpu.cli.train_rl.r12_dashboard import (
    R12DashboardRunner,
    _strategic_drift_vs_ref,
    compute_part1_bc_departure,
    compute_part3_plasticity,
    compute_part5_numeric_support,
    load_r12_panel,
    parse_r12_dashboard_gens,
    should_run_r12_dashboard,
)
from hydra3_tpu.cli.train_rl.rl_config_builder import build_rl_config
from hydra3_tpu.cli.train_rl.telemetry_log import log_generation, log_startup_summary
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    unpack_tok_pub_packed_jax,
)
from hydra3_tpu.model import backbone_forward, forward_model
from hydra3_tpu.optim import generation_schedule
from hydra3_tpu.rl_loss import actor_minibatch_loss
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import Hydra3TpuTrainer, PackedRolloutGroup, make_initial_train_state
from hydra3_tpu.trainer.generation.actor_update import _get_post_step_kl_probe_fn


def _parse(*extra: str) -> Any:
    return parse_args(["--tables-dir", "mahcu/assets", "--out-dir", "r12_dummy_out", *extra])


def _assert_raises(exc_cls: type[Exception], match: str, fn: Any) -> None:
    try:
        fn()
    except exc_cls as exc:
        assert (not match) or (match in str(exc)), f"Expected {match!r} in {exc!r}"
        return
    raise AssertionError(f"Expected {exc_cls.__name__} matching {match!r}")


def _bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


def _snap(tree: Any) -> list[np.ndarray]:
    return [np.array(jax.device_get(x), copy=True) for x in jax.tree.leaves(tree)]


def _eq_snap(tree: Any, ref: list[np.ndarray]) -> None:
    for cur, r in zip(jax.tree.leaves(tree), ref, strict=True):
        assert np.array_equal(np.asarray(jax.device_get(cur)), r)


def _tiny_cfg(wire: int = 6, *, priv: bool = False, **extra: Any) -> V72ModelConfig:
    kw: dict[str, Any] = {"width": 64, "depth": 2, "heads": 1, "ff_dim": 128}
    kw |= {"wire_version": wire, "is_priv_qcritic": priv, **extra}
    return V72ModelConfig(**kw)


def _tiny_rl(**extra: Any) -> V72RlConfig:
    kw: dict[str, Any] = {"gens": 4, "batch_per_cohort": 8, "num_cohorts": 2, "horizon": 4}
    kw |= {"ppo_epochs": 1, "critic_epochs": 1, "critic_warmup_gens": 0, "critic_replay_gens": 0}
    kw |= {"use_vgrp": False, "use_q_boost": False, "alpha_q_start": 0.0, "alpha_q_end": 0.0}
    kw |= {"skip_actor_value_head": True, "b1_weight": 0.0, "b2_weight": 0.0}
    kw |= {"kl_ema_beta": 0.0, "kl_ema_end": 0.0, "actor_lr": 2.0e-2, "critic_lr": 1.0e-3}
    kw |= extra
    return V72RlConfig(**kw)


class _TinyWirePool:
    """Deterministic CPU mock pool supporting Wire-6 (72) and Wire-7 (96 + tok_ext/cand_feat)."""

    def __init__(self, batch: int = 8, num_cohorts: int = 2, wire: int = 6) -> None:
        self.batch_per_cohort, self.num_cohorts, self.wire = batch, num_cohorts, wire
        self._step = [0] * num_cohorts
        self._views = [self._make_view(c) for c in range(num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B, st = self.batch_per_cohort, self._step[c]
        rng = np.random.default_rng(900 + c * 67 + st * 13)
        lcs = np.full((B,), 4, np.int32)
        lcs[0] = 1
        dbk, aids = np.full((B, 32, 16), -1, np.int8), np.full((B, 32), -1, np.int32)
        for b in range(B):
            for k in range(int(lcs[b])):
                dbk[b, k, 1] = 1 if (b % 3 != 2 or k > 0) else 4
                dbk[b, k, 3], aids[b, k] = k, k
        b1 = np.zeros((B, 4, 37), np.uint8)
        b1[:, :, :8] = 1
        term = np.full((B,), int(st > 0 and st % 2 == 0), np.uint8)
        tp = rng.integers(0x3C00, 0x3E00, (B, SEQ_LEN, PUBLIC_WIRE_WIDTH), np.uint16)
        ds4 = rng.normal(0.0, 2500.0, (B, 4)).astype(np.float32)
        ds4 -= np.mean(ds4, axis=1, keepdims=True)
        rk4 = np.stack([np.roll(np.arange(4, dtype=np.int8), (b + c + st) & 3) for b in range(B)])
        v: dict[str, np.ndarray] = {"tok_pub_u16": tp, "tok_pub_pad128_u16": tp.copy()}
        v["priv_extra_u16"] = rng.integers(0x3C00, 0x3E00, (B, SEQ_LEN, 16), np.uint16)
        v["events_u32"] = rng.integers(0, 64, (B, 96 if self.wire == 7 else 72), np.uint32)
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
        if self.wire == 7:
            e_sh, c_sh = (B, SEQ_LEN, TOK_EXT_COLS_V73), (B, 32, CAND_FEAT_COLS_V73)
            v["tok_ext_u16"] = rng.integers(0x3C00, 0x3E00, e_sh, np.uint16)
            v["cand_feat_u16"] = rng.integers(0x3C00, 0x3E00, c_sh, np.uint16)
        return v

    def reset_cohort(self, c: int, *_a: Any, **_kw: Any) -> None:
        self._step[c], self._views[c] = 0, self._make_view(c)

    def step_and_encode(self, c: int, *_a: Any, **_kw: Any) -> None:
        self._step[c] += 1
        self._views[c] = self._make_view(c)

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]


def _make_panel(path: Path, *, n: int = 36, wire: int = 6, seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)
    tf = rng.uniform(0.0, 0.25, (n, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tf[:, 38, [100, 102]] = 0.0
    tp, one_bf = _bf16_u16(tf), _bf16_u16(np.array([1.0], np.float32))[0]
    ev = rng.integers(0, 64, (n, 96 if wire == 7 else 72), np.uint32)
    el = rng.integers(1, 8, (n,), np.int32)
    dbk, lcs = np.full((n, 32, 16), -1, np.int8), np.full((n,), 4, np.int32)
    for i in range(n):
        if i == 0:
            lcs[i], dbk[i, 0, 1] = 1, 1
        elif i % 4 == 1:
            dbk[i, :4, 1] = [0, 4, 5, 6]
        elif i % 4 == 2:
            dbk[i, :4, 1] = [1, 3, 2, 1]
        else:
            dbk[i, :4, 1] = [1, 1, 2, 2]
        if i % 4 == 3 and (i // 4) % 2 == 1:
            tp[i, 38, 102] = one_bf
        dbk[i, : lcs[i], 3] = np.arange(lcs[i], dtype=np.int8)
    d: dict[str, np.ndarray] = {"tok_pub_u16": tp, "events_u32": ev, "event_lens": el}
    d |= {"desc_bk": dbk, "legal_counts": lcs, "lane": np.arange(n, dtype=np.int32) % 6}
    if wire == 7:
        e_sh, c_sh = (n, SEQ_LEN, TOK_EXT_COLS_V73), (n, 32, CAND_FEAT_COLS_V73)
        d["tok_ext_u16"] = rng.integers(0x3C00, 0x3E00, e_sh, np.uint16)
        d["cand_feat_u16"] = rng.integers(0x3C00, 0x3E00, c_sh, np.uint16)
    np.savez(path, **d)
    return path


def _build_rl(args: Any, wire: int = 6) -> V72RlConfig:
    ones4 = (1.0, 1.0, 1.0, 1.0)
    kw: dict[str, Any] = {"use_muon": False, "ent_cat_w": ones4, "kl_unif_fwd_cat_w": ones4}
    kw |= {"league_mix": None, "edm2_sigmas": (0.05, 0.10), "eff_actor_anchor_wd": 0.0}
    kw |= {"stage_start_gen": 0, "stage_target_gens": 0, "wire_version": wire}
    return build_rl_config(args, **kw)


def test_1_dual_clip_cli_validation_and_exact_surrogate() -> None:
    """Verify `--dual-clip` CLI/config validation and exact unclipped vs dual-clipped surrogate."""
    a_def = _parse()
    assert a_def.dual_clip == 2.0 and _build_rl(a_def).dual_clip == 2.0
    for val in ("0.0", "1.0", "3.5"):
        a = _parse("--dual-clip", val)
        assert math.isclose(a.dual_clip, float(val))
        assert math.isclose(_build_rl(a).dual_clip, float(val))
    for bad in ("-0.1", "nan", "inf"):
        _assert_raises(ValueError, "dual-clip", lambda b=bad: _parse("--dual-clip", b))
    for bad_f in (-0.1, float("nan"), float("inf")):
        _assert_raises(ValueError, "dual_clip", lambda b=bad_f: V72RlConfig(dual_clip=b))

    a_cfg, B = _tiny_cfg(), 8
    ap, rng = init_model_params(a_cfg, seed=101), np.random.default_rng(102)
    tok = jnp.asarray(rng.normal(0.0, 0.25, (B, SEQ_LEN, PUBLIC_WIRE_WIDTH)), jnp.bfloat16)
    ev, el = jnp.zeros((B, 72), jnp.uint32), jnp.ones((B,), jnp.int32)
    desc = np.full((B, 32, 16), -1, np.int8)
    desc[:, :4, 1], desc[:, :4, 3] = 1, np.arange(4, dtype=np.int8)[None, :]
    desc_j, lc_j = jnp.asarray(desc), jnp.full((B,), 4, jnp.int32)
    fkw: dict[str, Any] = {"events_u32": ev, "event_lens": el, "desc_bk": desc_j}
    fkw |= {"legal_counts": lc_j, "return_dense_bk": True, "skip_value_head": True}
    fkw |= {"skip_belief_heads": True, "skip_q_pub_head": True}
    out = forward_model(ap, a_cfg, tok, **fkw)
    assert out.action_logits is not None
    v_bk = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_j[:, None]
    mz = jnp.where(v_bk, out.action_logits, -1e30)
    cur_lp = jnp.where(v_bk, jax.nn.log_softmax(mz, axis=-1), -1e30)
    # Shift old logp down by ln(4) so ratio == 4.0 > dual_clip(2.0) > 1 + clip_hi(1.28), A = -2.
    old_lp = cur_lp.at[:, 0].set(cur_lp[:, 0] - math.log(4.0))
    lkw: dict[str, Any] = {"tokens_bf16": tok, "events_u32": ev, "event_lens": el}
    lkw |= {"desc_bk": desc_j, "legal_counts": lc_j, "chosen_local": jnp.zeros((B,), jnp.int32)}
    lkw |= {"old_logp": old_lp, "ema_logp": old_lp, "q_priv": jnp.zeros((B, 32))}
    lkw |= {"adv_td": jnp.full((B,), -2.0), "hero_mask": jnp.ones((B,), jnp.bool_)}
    lkw |= {"rank4_soft_tgt": jnp.zeros((B, 4, 4)), "hlgauss_tgt": jnp.zeros((B,))}
    lkw |= {"hlgauss_mask": jnp.zeros((B,)), "b1_target_u8": jnp.zeros((B, 4, 37), jnp.uint8)}
    b2 = jnp.zeros((B, 3, 2), jnp.uint32)
    lkw |= {"b2_wait_u64": b2, "b2_danger_u64": b2, "alpha_q": 0.0, "ent_scale": 0.0}
    lkw |= {"kl_unif_beta": 0.0, "skip_actor_value_head": True}

    def _eval(dc: float) -> dict[str, float]:
        rc = _tiny_rl(clip_lo=0.2, clip_hi=0.28, dual_clip=dc)
        _, aux = actor_minibatch_loss(ap, a_cfg, rc, **lkw)
        return {k: float(v) for k, v in aux.items()}

    a0, a1, a2 = _eval(0.0), _eval(1.0), _eval(2.0)
    assert a0["dual_clip_frac"] == 0.0 and a1["dual_clip_frac"] == 0.0
    assert math.isclose(a0["loss_pg"], a1["loss_pg"], abs_tol=1e-7)
    assert math.isclose(a0["loss_pg"], 8.0, rel_tol=1e-4)
    assert math.isclose(a2["dual_clip_frac"], 1.0, abs_tol=1e-6)
    assert math.isclose(a2["loss_pg"], 4.0, rel_tol=1e-4)


def test_2_kl_rollback_multi_mb_single_step_halve_once_resume_and_default_off() -> None:
    """Verify KL rollback (multi-MB, single-step + packed probe, halve-once, resume, default-OFF)."""
    a_cfg, q_cfg = _tiny_cfg(), _tiny_cfg(priv=True)
    ap, qp = init_model_params(a_cfg, seed=201), init_model_params(q_cfg, seed=202)
    tkw = {"pack_steps": 2, "auto_warmup_compile": False}

    # 1. Default-OFF: bit-exact parity and zero kl_rollback_* keys.
    rc_off = _tiny_rl(num_minibatches=2, max_cohort_kl_rollback=0.0)
    st_a = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=203)
    st_b = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=203)
    tr_a = Hydra3TpuTrainer(a_cfg, q_cfg, rc_off, seed=204, **tkw)
    tr_b = Hydra3TpuTrainer(a_cfg, q_cfg, rc_off, seed=204, **tkw)
    st_a, ma = tr_a.run_generation(st_a, _TinyWirePool(), gen=1)
    st_b, _ = tr_b.run_generation(st_b, _TinyWirePool(), gen=1)
    assert all(not k.startswith("kl_rollback") and k != "actor_lr_rollback_mult" for k in ma)
    assert all(np.array_equal(np.asarray(st_a.actor[k]), np.asarray(st_b.actor[k])) for k in ap)
    tr_a.close()
    tr_b.close()

    # 2. Multi-MB rollback + halve-once + bit-exact actor/opt restore + export/restore round-trip.
    rc_mb = _tiny_rl(num_minibatches=2, max_cohort_kl_rollback=1.0e-12)
    st_mb = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=205)
    pre_a, pre_o = _snap(st_mb.actor), _snap(st_mb.actor_opt)
    tr_mb = Hydra3TpuTrainer(a_cfg, q_cfg, rc_mb, seed=206, **tkw)
    pool_mb = _TinyWirePool()
    st_mb, m1 = tr_mb.run_generation(st_mb, pool_mb, gen=1)
    assert m1["kl_rollback_triggered"] == 1.0 and m1["kl_rollback_count"] == 1.0
    assert math.isclose(m1["actor_lr_rollback_mult"], 0.5) and tr_mb.actor_opt_steps == 0
    assert m1["kl_rollback_kl"] > 1.0e-12
    _eq_snap(st_mb.actor, pre_a)
    _eq_snap(st_mb.actor_opt, pre_o)

    st_mb, m2 = tr_mb.run_generation(st_mb, pool_mb, gen=2)
    assert m2["kl_rollback_triggered"] == 1.0 and m2["kl_rollback_count"] == 2.0
    assert math.isclose(m2["actor_lr_rollback_mult"], 0.5)
    assert math.isclose(
        m1["actor_lr"], 1.0 * generation_schedule(1, rc_mb)["actor_lr"], rel_tol=1e-5
    )
    assert math.isclose(
        m2["actor_lr"], 0.5 * generation_schedule(2, rc_mb)["actor_lr"], rel_tol=1e-5
    )

    exp = tr_mb.export_trainer_state()
    assert exp["kl_rollback_count"] == 2 and math.isclose(exp["actor_lr_rollback_mult"], 0.5)
    tr_r = Hydra3TpuTrainer(a_cfg, q_cfg, rc_mb, seed=206, **tkw)
    tr_r.restore_trainer_state(exp)
    assert tr_r.kl_rollback_count == 2 and math.isclose(tr_r._actor_lr_rollback_mult, 0.5)
    tr_r.restore_trainer_state({"kl_rollback_count": -5, "actor_lr_rollback_mult": 0.0})
    assert tr_r.kl_rollback_count == 0 and math.isclose(tr_r._actor_lr_rollback_mult, 0.5)
    tr_r.restore_trainer_state({"actor_lr_rollback_mult": 2.5})
    assert math.isclose(tr_r._actor_lr_rollback_mult, 0.5)
    tr_mb.close()
    tr_r.close()

    # 3. Single-step (ppo_epochs=1, num_minibatches=1) post-step KL probe + packed packet parity.
    rc_1 = _tiny_rl(num_minibatches=1, max_cohort_kl_rollback=1.0e-12)
    st_1 = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=207)
    pre_a1 = _snap(st_1.actor)
    tr_1 = Hydra3TpuTrainer(a_cfg, q_cfg, rc_1, seed=208, **tkw)
    assert tr_1._post_step_kl_probe_fn is None
    st_1, ms1 = tr_1.run_generation(st_1, _TinyWirePool(), gen=1)
    assert tr_1._post_step_kl_probe_fn is not None
    assert ms1["kl_rollback_triggered"] == 1.0 and ms1["kl_rollback_kl"] > 1.0e-12
    _eq_snap(st_1.actor, pre_a1)

    Bm, rng = 8, np.random.default_rng(209)
    lo_u = rng.integers(0x3C00, 0x3E00, (Bm, TOK_TILE_U32_COLS), np.uint32)
    hi_u = rng.integers(0x3C00, 0x3E00, (Bm, TOK_TILE_U32_COLS), np.uint32)
    t_u32 = jnp.asarray(lo_u | (hi_u << np.uint32(16)), jnp.uint32)
    m_bf = jnp.asarray(rng.uniform(0.0, 0.25, (Bm, TOK_META_ROWS, 128)), jnp.bfloat16)
    m_u16 = lax.bitcast_convert_type(m_bf, jnp.uint16)
    tok_u = unpack_tok_pub_packed_jax(t_u32, m_bf)
    assert bool(jnp.all(jnp.isfinite(tok_u)))
    dp = np.full((Bm, 32, 16), -1, np.int8)
    dp[:, :4, 1], dp[:, :4, 3] = 1, np.arange(4, dtype=np.int8)[None, :]
    cmn: dict[str, Any] = {"priv_extra_bf16": None, "events_u32": jnp.zeros((Bm, 72), jnp.uint32)}
    cmn |= {"event_lens": jnp.ones((Bm,), jnp.int32), "desc_bk": jnp.asarray(dp)}
    cmn |= {"legal_counts": jnp.full((Bm,), 4, jnp.int32)}
    cmn |= {"b1_cd1_u8": jnp.zeros((Bm, 4, 37), jnp.uint8)}
    b2z = jnp.zeros((Bm, 3, 2), jnp.uint32)
    cmn |= {"b2_wait_u32": b2z, "b2_danger_u32": b2z, "actor_seat": jnp.zeros((Bm,), jnp.int32)}
    old0, hero0 = jnp.full((Bm, 32), -math.log(4.0)), jnp.ones((Bm,), jnp.bool_)
    pfn = _get_post_step_kl_probe_fn(tr_1)
    kl_u = float(pfn(st_1.actor, PackedRolloutGroup(tok_pub_bf16=tok_u, **cmn), old0, hero0))
    p_bf = PackedRolloutGroup(tok_pub_bf16=None, tok_tile_u32=t_u32, tok_meta_bf16=m_bf, **cmn)
    p_u16 = PackedRolloutGroup(tok_pub_bf16=None, tok_tile_u32=t_u32, tok_meta_bf16=m_u16, **cmn)
    kl_pb = float(pfn(st_1.actor, p_bf, old0, hero0))
    kl_pu = float(pfn(st_1.actor, p_u16, old0, hero0))
    assert math.isfinite(kl_u) and kl_u >= 0.0 and kl_u == kl_pb == kl_pu
    tr_1.close()


def test_3_r12_wire6_wire7_all_five_parts_probe_parity_and_resume_cache() -> None:
    """Verify Wire-6/7 panels, strict missing-ext check, probe parity <1e-5, Parts 1-5, & cache."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg_w6 = _tiny_cfg(6, enable_attn_res=True)
        cfg_w7 = _tiny_cfg(7, enable_attn_res=True, directed_graph_bias=True, enable_s3_equiv=True)
        p6 = _make_panel(tmp / "panel_w6.npz", n=36, wire=6, seed=31)
        p7 = _make_panel(tmp / "panel_w7.npz", n=36, wire=7, seed=32)
        _assert_raises(ValueError, "tok_ext_u16", lambda: load_r12_panel(p6, cfg_w7))
        pan_67 = load_r12_panel(p7, cfg_w6)
        assert pan_67["events_u32"].shape == (36, 72) and pan_67["tok_ext_u16"] is None
        pan_w6, pan_w7 = load_r12_panel(p6, cfg_w6), load_r12_panel(p7, cfg_w7)
        assert pan_w7["events_u32"].shape == (36, 96) and pan_w7["tok_ext_u16"] is not None
        assert pan_w7["cand_feat_u16"] is not None
        assert all(int(np.sum(pan_w6["type"] == t)) > 0 for t in (0, 1, 2))
        assert int(np.sum(pan_w6["quiet_mask"])) > 0

        for cfg, pan, sd in ((cfg_w6, pan_w6, 301), (cfg_w7, pan_w7, 302)):
            ap = init_model_params(cfg, seed=sd)
            tp = lax.bitcast_convert_type(jnp.asarray(pan["tok_pub_u16"][:8]), jnp.bfloat16)
            ev, el = jnp.asarray(pan["events_u32"][:8]), jnp.asarray(pan["event_lens"][:8])
            ex = (
                lax.bitcast_convert_type(jnp.asarray(pan["tok_ext_u16"][:8]), jnp.bfloat16)
                if cfg.has_tok_ext
                else None
            )
            enc_ref = backbone_forward(ap, cfg, tp, ev, el, tokens_ext_bf16=ex)
            glob, ffn_all = backbone_post_block_probes(ap, cfg, tp, ev, el, tokens_ext_bf16=ex)
            assert glob.shape == (8, cfg.eff_depth + 1, cfg.width)
            assert ffn_all.shape == (cfg.eff_depth, cfg.ff_dim)
            diff = float(jnp.max(jnp.abs(glob[:, -1, :] - enc_ref[:, 38, :].astype(jnp.float32))))
            assert diff < 1.0e-5, f"Probe mismatch wire={cfg.wire_version}: {diff:.2e}"
            ex4 = ex[:4] if ex is not None else None
            _, f4 = backbone_post_block_probes(ap, cfg, tp[:4], ev[:4], el[:4], tokens_ext_bf16=ex4)
            vm = jnp.asarray([1, 1, 1, 1, 0, 0, 0, 0], jnp.float32)
            _, fm = backbone_post_block_probes(
                ap, cfg, tp, ev, el, tokens_ext_bf16=ex, valid_mask=vm
            )
            z8 = jnp.zeros((8,), jnp.float32)
            _, f0 = backbone_post_block_probes(
                ap, cfg, tp, ev, el, tokens_ext_bf16=ex, valid_mask=z8
            )
            assert float(jnp.max(jnp.abs(f4 - fm))) < 1.0e-5 and float(jnp.max(jnp.abs(f0))) == 0.0

        # Part (1) BC departure.
        n = pan_w6["n_rows"]
        bc_z, cur_z = np.full((n, 32), -np.inf, np.float32), np.full((n, 32), -np.inf, np.float32)
        for i in range(n):
            k = int(pan_w6["legal_counts"][i])
            bc_z[i, :k] = np.array([4.5, 0.2, 0.1, 0.0], np.float32)[:k]
            fl_row = (i // 4) % 2 == 0
            cur_z[i, :k] = np.array([0.0, 4.5, 0.1, 0.0], np.float32)[:k] if fl_row else bc_z[i, :k]
        p1_0 = compute_part1_bc_departure(bc_z, bc_z, pan_w6)
        assert p1_0["all"]["flip_rate"] == 0.0 and p1_0["all"]["tv_mean"] == 0.0
        assert p1_0["all"]["kl_fwd_mean"] == 0.0 and p1_0["all"]["kl_rev_mean"] == 0.0
        p1 = compute_part1_bc_departure(cur_z, bc_z, pan_w6)
        for sl in ("all", "discard", "call", "declare", "quiet"):
            assert p1[sl]["n"] > 0 and p1[sl]["tv_mean"] > 0.0 and p1[sl]["kl_rev_mean"] > 0.0
            assert set(p1[sl]["bc_gap_bins"]) == {"le1", "1_3", "gt3"}
            assert p1[sl]["confidence_transitions"]["old_conf_retained_flips"] >= 0

        # Part (3) Plasticity: rank drop warning iff 2 adjacent layers drop > 25%.
        rng = np.random.default_rng(303)
        fg = rng.normal(size=(64, 3, 16)).astype(np.float32)
        fm_a = np.abs(rng.normal(size=(2, 32))).astype(np.float32)
        fr0 = {"layers.0": 2.0, "total": 4.0}
        ir = compute_part3_plasticity(fg, fm_a, fr0, fr0, [])["eff_ranks"]
        g1 = fg.copy()
        g1[:, 1, :] = g1[:, 1, :1]
        assert not compute_part3_plasticity(g1, fm_a, fr0, fr0, ir)["plasticity_rank_drop_warn"]
        g2 = g1.copy()
        g2[:, 0, :] = g2[:, 0, :1]
        assert compute_part3_plasticity(g2, fm_a, fr0, fr0, ir)["plasticity_rank_drop_warn"]

        # Part (4) Strategic drift: one-way call flip warning (n_flips >= 50, dir > 0.90).
        p_cp, nc = tmp / "panel_calls.npz", 80
        dc = np.full((nc, 32, 16), -1, np.int8)
        dc[:, 0, 1], dc[:, 1, 1] = 0, 4
        cp_d = {"tok_pub_u16": np.zeros((nc, SEQ_LEN, PUBLIC_WIRE_WIDTH), np.uint16)}
        cp_d |= {
            "events_u32": np.zeros((nc, 72), np.uint32),
            "event_lens": np.ones((nc,), np.int32),
        }
        cp_d |= {"desc_bk": dc, "legal_counts": np.full((nc,), 2, np.int32)}
        cp_d["lane"] = np.arange(nc, dtype=np.int32) % 10
        np.savez(p_cp, **cp_d)
        pan_c = load_r12_panel(p_cp, cfg_w6)
        rc_z, cc_z = np.full((nc, 32), -np.inf, np.float32), np.full((nc, 32), -np.inf, np.float32)
        rc_z[:, 0], rc_z[:, 1], cc_z[:, 0], cc_z[:, 1] = 2.0, 0.0, 0.0, 2.0
        cc_z[60:, 0], cc_z[60:, 1] = 2.0, 0.0
        p4 = _strategic_drift_vs_ref(cc_z, rc_z, pan_c)
        assert p4["call"]["n_flips"] == 60 and math.isclose(p4["call"]["directionality"], 1.0)
        assert p4["call"]["one_way_warn"] and p4["call"]["shift_3se_warn"]
        assert p4["any_one_way_warn"] and p4["any_shift_3se_warn"]

        # Part (5) Numeric support.
        pk = np.full((n, 32), -np.inf, np.float32)
        for i in range(n):
            k = int(pan_w6["legal_counts"][i])
            pk[i, :k] = np.array([20.0, 0.0, -5.0, -10.0], np.float32)[:k]
        p5 = compute_part5_numeric_support(pk, pan_w6)
        assert p5["nonfinite_logit_count"] == 0 and p5["underflow_1e6_frac"] > 0.0
        qs = ("row_min_p_min", "row_min_p_p01", "row_min_p_p05", "runner_up_p_p01")
        assert all(0.0 <= p5[q] <= 1.0 for q in (*qs, "all_legal_p_p01"))

        # Resume-safe r12_init_ref + prev_cut_logits reload.
        ap7, out_dir = init_model_params(cfg_w7, seed=304), tmp / "run_w7"
        dkw: dict[str, Any] = {"out_dir": out_dir, "panel_path": p7, "actor_cfg": cfg_w7}
        dkw |= {"every": 1, "rank_rows": 16, "credit_audit": False, "chunk_size": 16}
        r1 = R12DashboardRunner(init_actor_params=ap7, explicit_gens="1", **dkw)
        assert r1.run_cut(gen=1, actor_params=ap7, total_decisions=100)["r12/disc_flip_bc"] == 0.0
        ap7_m = {k: v + (0.05 if k == "stem.w_proj" else 0.0) for k, v in ap7.items()}
        r2 = R12DashboardRunner(init_actor_params=ap7_m, explicit_gens="1,2", **dkw)
        assert np.array_equal(r2.bc_logits, r1.bc_logits)
        assert r2.init_frob_norms == r1.init_frob_norms and r2.init_eff_ranks == r1.init_eff_ranks
        assert r2.prev_cut_gen == 1
        r2.run_cut(gen=2, actor_params=ap7_m, total_decisions=200)
        g2_r = json.loads((out_dir / "r12_dashboard" / "gen00002.json").read_text(encoding="utf-8"))
        assert g2_r["part4_strategic_drift"]["prev_cut_gen"] == 1
        assert g2_r["part4_strategic_drift"]["vs_prev"] is not None
        idx10 = np.arange(10, dtype=np.int32)
        gp, fp = run_panel_backbone_probes_batched(ap7, cfg_w7, pan_w7, idx10, 4)
        assert gp.shape == (10, cfg_w7.eff_depth + 1, cfg_w7.width)
        assert fp.shape == (cfg_w7.eff_depth, cfg_w7.ff_dim)


def test_4_end_to_end_wire7_pure_v_trainer_credit_audit() -> None:
    """Verify end-to-end mini Wire-7 Pure-V trainer + Report #12 credit audit (both split modes)."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ex = {"enable_attn_res": True, "directed_graph_bias": True}
        a_cfg, q_cfg = _tiny_cfg(7, priv=False, **ex), _tiny_cfg(7, priv=True, **ex)
        ap, qp = init_model_params(a_cfg, seed=401), init_model_params(q_cfg, seed=402)
        p7 = _make_panel(tmp / "e2e_w7.npz", n=24, wire=7, seed=403)
        for n_mb, exp_mode in ((2, "cohort_mb"), (1, "lane_crn_mask")):
            rc = _tiny_rl(gens=2, num_minibatches=n_mb, actor_lr=1.0e-3)
            st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=404)
            tr = Hydra3TpuTrainer(
                a_cfg, q_cfg, rc, pack_steps=2, seed=405, auto_warmup_compile=False
            )
            out_dir = tmp / f"run_mb{n_mb}"
            dkw: dict[str, Any] = {"out_dir": out_dir, "panel_path": p7, "actor_cfg": a_cfg}
            dkw |= {"init_actor_params": st.actor, "every": 1, "explicit_gens": "1"}
            dkw |= {"rank_rows": 12, "credit_audit": True, "chunk_size": 12}
            dash = R12DashboardRunner(**dkw)
            raw_h = dash.make_pre_actor_audit_fn()

            def _timed_h(trainer: Any, ctx: Any, _fn: Any = raw_h) -> Any:
                time.sleep(0.02)
                return _fn(trainer, ctx)

            st, m = tr.run_generation(st, _TinyWirePool(wire=7), gen=1, pre_actor_audit_fn=_timed_h)
            assert tr._last_r12_audit_s >= 0.02 and tr._last_pre_actor_audit is not None
            r12_m = dash.run_cut(gen=1, actor_params=st.actor, total_decisions=64, metrics=m)
            rec_p = out_dir / "r12_dashboard" / "gen00001.json"
            assert rec_p.is_file() and (out_dir / "r12_dashboard" / "dashboard.jsonl").is_file()
            p2 = json.loads(rec_p.read_text(encoding="utf-8"))["part2_credit_quality"]
            assert p2["split_mode"] == exp_mode
            for ck in ("cos_exact_vs_98_98", "cos_exact_vs_98_85", "cos_98_98_vs_98_85"):
                assert (
                    -1.0001 <= p2[ck] <= 1.0001 and math.isfinite(p2[ck]) and f"r12/{ck}" in r12_m
                )
            for tn in ("exact", "lam98_98", "lam98_85"):
                td_m = p2["traces"][tn]
                assert -1.0001 <= td_m["split_half_cos"] <= 1.0001 and td_m["grad_norm"] > 0.0
                assert td_m["grad_var"] >= 0.0 and td_m["grad_var_x_gen_s"] >= 0.0
            rel_u = p2["layerwise_rel_update_ratios"]
            grps = ("stem", "event_gru", "layers.0", "layers.1", "scorer", "final_norm", "total")
            assert all(g in rel_u and math.isfinite(rel_u[g]) and rel_u[g] >= 0.0 for g in grps)
            assert rel_u["total"] > 0.0 and r12_m["r12/rel_upd_total"] > 0.0
            tr.close()


def test_5_cli_defaults_validation_cadence_and_telemetry_log() -> None:
    """Verify default-OFF CLI flags, validation errors, cadence, and telemetry log formatting."""
    a = _parse()
    assert a.dual_clip == 2.0 and a.max_cohort_kl_rollback == 0.0
    assert a.r12_dashboard_panel == "" and a.r12_dashboard_bc_logits == ""
    assert a.r12_dashboard_bc_ckpt == "" and a.r12_dashboard_every == 0
    assert a.r12_dashboard_gens == "256,512,1024,2048,4096,8192,16384,32768"
    assert a.r12_dashboard_rank_rows == 2048 and a.r12_dashboard_credit_audit is True
    assert _parse("--no-r12-dashboard-credit-audit").r12_dashboard_credit_audit is False

    for av in (
        ("--max-cohort-kl-rollback", "-0.01"),
        ("--max-cohort-kl-rollback", "nan"),
        ("--r12-dashboard-every", "-1"),
        ("--r12-dashboard-rank-rows", "1"),
        ("--r12-dashboard-gens", "0,10"),
        ("--r12-dashboard-gens", "abc"),
    ):
        _assert_raises(ValueError, "", lambda x=av: _parse(*x))
    _assert_raises(
        ValueError, "max_cohort_kl_rollback", lambda: V72RlConfig(max_cohort_kl_rollback=-0.5)
    )
    gens = parse_r12_dashboard_gens("256,512,1024")
    assert gens == frozenset({256, 512, 1024})
    assert should_run_r12_dashboard(256, every=0, explicit_gens=gens)
    assert not should_run_r12_dashboard(255, every=0, explicit_gens=gens)
    assert should_run_r12_dashboard(100, every=50, explicit_gens=frozenset())
    assert not should_run_r12_dashboard(0, every=1, explicit_gens=gens)

    cfg, rc_off = _tiny_cfg(), _build_rl(a)
    skw: dict[str, Any] = {"resolved_opt": "adamw", "kcfg": "cpu", "backend": "cpu"}
    skw |= {"git_sha": "deadbeef", "actor_cfg": cfg, "privq_cfg": cfg}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        log_startup_summary(a, rc_off, privq_preset=a.preset, **skw)
    out_off = buf.getvalue()
    assert "dual_clip=" not in out_off and "kl_rb=" not in out_off and "r12_dash" not in out_off

    a_on = _parse(
        "--dual-clip", "0.0", "--max-cohort-kl-rollback", "0.05", "--r12-dashboard-panel", "x.npz"
    )
    rc_on, buf2 = _build_rl(a_on), io.StringIO()
    with contextlib.redirect_stdout(buf2):
        log_startup_summary(a_on, rc_on, privq_preset=a_on.preset, **skw)
    out_on = buf2.getvalue()
    assert "dual_clip=0" in out_on and "kl_rb=0.05" in out_on and "r12_dash" in out_on

    bm: dict[str, float] = {"decisions_per_sec": 1000.0, "gen_s": 1.0, "rollout_s": 0.4}
    bm |= {"sweep_gae_s": 0.2, "fork_s": 0.0, "actor_upd_s": 0.2, "critic_upd_s": 0.2}
    bm |= {"actor_grad_norm": 1.0, "critic_grad_norm": 1.0, "nonfinite": 0.0}
    b_off, b_on = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(b_off):
        log_generation(a, rc_off, 1, bm, [])
    m_rb = {**bm, "kl_rollback_count": 2.0, "kl_rollback_triggered": 1.0, "kl_rollback_kl": 0.075}
    with contextlib.redirect_stdout(b_on):
        log_generation(a_on, rc_on, 1, m_rb, [])
    assert "klrb=" not in b_off.getvalue() and "klrb=2(trig:0.0750)" in b_on.getvalue()


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _t0 = time.perf_counter()
            _fn()
            print(f"[PASS] {_name} ({time.perf_counter() - _t0:.2f}s)", flush=True)
