"""Unit tests for Wave-14 Fixer D surgical TPU RL/BC/Search/Config seam fixes."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import V72ModelConfig, V72RlConfig, infer_model_cfg_from_ckpt  # noqa: E402
from hydra3_tpu.model import forward_model  # noqa: E402
from hydra3_tpu.rl_loss import actor_minibatch_loss, compute_vr2_trace_and_gram  # noqa: E402
from hydra3_tpu.safetensors_io import init_model_params, save_safetensors_numpy  # noqa: E402
from hydra3_tpu.search_opd_tpu import (  # noqa: E402
    DESC_COL_DRAWN_DISCARD,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    _merge_twin_logits,
    _pairwise_discard_twins,
    _same_tile_discard_twin_mask,
    make_stage1_privq_broadcast_fn,
)
from hydra3_tpu.trainer import Hydra3TpuTrainer, eval_ema_warmup_beta  # noqa: E402


def _load_script(script_name: str) -> Any:
    path = _TPU_PKG_ROOT / "scripts" / f"{script_name}.py"
    spec = importlib.util.spec_from_file_location(f"_w14_{script_name}", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


es_mod: Any = _load_script("eval_search_tpu")
bc_mod: Any = _load_script("train_bc_tpu_v72")
rl_mod: Any = _load_script("train_tpu_v72")


def _tiny_cfgs(
    *, retro: bool = False, critic_perm24: bool = False
) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        preset="5m_clean",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        retro_event_pool=retro,
    )
    q_cfg = V72ModelConfig(
        preset="5m_clean",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        critic_perm24=critic_perm24,
        retro_event_pool=retro,
    )
    return a_cfg, q_cfg


def test_vr2_forced_turn_lc_le_1_passthrough() -> None:
    """Forced lc<=1 turns must pass VR-2 chance deltas straight through at exact 1.0 weight."""
    t_steps, b_sz, k_ch = 12, 2, 4
    gamma, lam = 1.0, 0.95
    actor_seat = jnp.zeros((t_steps, b_sz), dtype=jnp.int32)
    term_done = jnp.zeros((t_steps, b_sz), dtype=jnp.bool_)
    kyoku_done = jnp.zeros((t_steps, b_sz), dtype=jnp.bool_)
    delta_ch = jnp.zeros((t_steps, b_sz, 4, k_ch), dtype=jnp.float32)
    # Place unit chance delta at t=11 for seat 0 on channel 0 in both lanes.
    delta_ch = delta_ch.at[11, :, 0, 0].set(1.0)
    # Lane 0: t=0 real (lc=14), t=1..11 forced (lc=1) -> exact 1.0 weight at t=0 (not 0.95^10!).
    # Lane 1: t=0 real (lc=14), t=1..10 forced (lc=1), t=11 real (lc=5) -> exact 0.95 at t=0.
    lc = jnp.ones((t_steps, b_sz), dtype=jnp.int32)
    lc = lc.at[0, :].set(14).at[11, 1].set(5)
    w_lag = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    adv_raw = jnp.zeros((t_steps, b_sz), dtype=jnp.float32)
    hero = jnp.ones((t_steps, b_sz), dtype=jnp.bool_)
    desc_bk = jnp.zeros((t_steps, b_sz, 32, 16), dtype=jnp.int8)
    old_lp = jnp.full((t_steps, b_sz, 32), -jnp.log(14.0), dtype=jnp.float32)
    q_priv = jnp.zeros((t_steps, b_sz, 32), dtype=jnp.float32)
    ch_local = jnp.zeros((t_steps, b_sz), dtype=jnp.int32)

    adv_vr2, _, _, _, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=actor_seat,
        term_done_tb=term_done,
        kyoku_done_tb=kyoku_done,
        delta_ch_tb=delta_ch,
        w_lag=w_lag,
        hero_tb=hero,
        legal_counts_tb=lc,
        desc_bk_tb=desc_bk,
        old_lp_tb=old_lp,
        q_priv_tb=q_priv,
        ch_local_tb=ch_local,
        gamma=gamma,
        gae_lambda=lam,
        dr_control_variate=False,
    )
    adv_np = np.asarray(adv_vr2, dtype=np.float32)
    assert np.isclose(adv_np[0, 0], 1.0, atol=1.0e-6), f"Expected exact 1.0, got {adv_np[0, 0]}"
    assert np.isclose(adv_np[0, 1], lam, atol=1.0e-6), f"Expected exact {lam}, got {adv_np[0, 1]}"
    assert np.allclose(adv_np[1:11, :], 0.0, atol=1.0e-6)
    assert np.isclose(adv_np[11, 0], 0.0, atol=1.0e-6)
    assert np.isclose(adv_np[11, 1], 1.0, atol=1.0e-6)


def test_ref_reset_every_clock_anchor_new_stage_and_critic_warmup() -> None:
    """ref_reset_every must anchor to stage_start_gen and first non-critic_only gen."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_new_stage = V72RlConfig(
        gens=600,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        num_minibatches=2,
        ref_reset_every=32,
        stage_start_gen=500,
    )
    tr_stage = Hydra3TpuTrainer(a_cfg, q_cfg, rl_new_stage, pack_steps=1, auto_warmup_compile=False)
    assert tr_stage._last_kl_ref_gen == 500
    assert not tr_stage._should_sync_kl_ref(actor_stepped=True, gen=501)
    assert not tr_stage._should_sync_kl_ref(actor_stepped=True, gen=531)
    assert tr_stage._should_sync_kl_ref(actor_stepped=True, gen=532)

    rl_warm = V72RlConfig(
        gens=128,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        num_minibatches=2,
        ref_reset_every=32,
        critic_warmup_gens=40,
        stage_start_gen=0,
    )
    tr_warm = Hydra3TpuTrainer(a_cfg, q_cfg, rl_warm, pack_steps=1, auto_warmup_compile=False)
    dummy_actor = {"w": jnp.ones((2,), dtype=jnp.float32)}
    dummy_state: Any = argparse.Namespace(actor=dummy_actor, actor_ema=dummy_actor)
    for g in range(1, 41):
        _ = tr_warm._resolve_kl_ref_params(dummy_state, critic_only=True, gen=g)
    assert tr_warm._actor_kl_ref is None
    _ = tr_warm._resolve_kl_ref_params(dummy_state, critic_only=False, gen=41)
    assert tr_warm._actor_kl_ref is not None
    assert tr_warm._last_kl_ref_gen == 40
    assert not tr_warm._should_sync_kl_ref(actor_stepped=True, gen=41)
    assert not tr_warm._should_sync_kl_ref(actor_stepped=True, gen=71)
    assert tr_warm._should_sync_kl_ref(actor_stepped=True, gen=72)


def test_pfsp_opp_mass_returns_mass_to_live_selfplay() -> None:
    """Scaling opp_mass < 1 routes freed opponent-table probability back to 4-Hero self-play."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=16,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        num_minibatches=2,
        league_table_mix=(0.2, 0.2, 0.3, 0.3),
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=1, auto_warmup_compile=False, seed=42)
    hm0, sos0 = tr._sample_league_tables(400, 3, opp_mass=0.0)
    assert bool(np.all(hm0))
    assert bool(np.all(sos0 == -1))

    hm_half, _ = tr._sample_league_tables(4000, 3, opp_mass=0.5)
    sp_frac = float(np.mean(np.all(hm_half, axis=-1)))
    # Base probs[0]=0.2, probs[1:4] sum=0.8 -> at opp_mass=0.5, expected probs_eff[0] = 0.60.
    assert abs(sp_frac - 0.60) < 0.035, f"Expected ~0.60 self-play frac, got {sp_frac:.4f}"


class _DummyEgOp:
    def __init__(
        self,
        out_39: jax.Array,
        out_40: jax.Array,
        calls: dict[str, int],
        tag: str,
        *,
        retro_event_pool: bool,
        retro: Any = None,
    ) -> None:
        self._out_39 = out_39
        self._out_40 = out_40
        self._calls = calls
        self._tag = tag
        self.retro_event_pool = retro_event_pool
        if retro is not None:
            self.retro = retro

    def __call__(self, *_args: Any) -> jax.Array:
        self._calls[self._tag] += 1
        return self._out_39

    def padded_40(self, *_args: Any) -> jax.Array:
        self._calls[self._tag] += 1
        return self._out_40


def test_retro_event_pool_stage1_broadcast_uses_retro_op_and_tags_cached_callables() -> None:
    """make_stage1_privq_broadcast_fn must select .retro and tag cached callables with retro_event_pool."""
    _, q_cfg = _tiny_cfgs(retro=True)
    params = init_model_params(q_cfg, seed=7)
    g_roots, k_worlds = 2, 3
    calls: dict[str, int] = {"non_retro": 0, "retro": 0}
    seen_ops_bcast: dict[str, Any] = {}

    retro_op = _DummyEgOp(
        jnp.ones((g_roots, 39, q_cfg.width), dtype=jnp.bfloat16),
        jnp.ones((g_roots, 40, q_cfg.width), dtype=jnp.bfloat16),
        calls,
        "retro",
        retro_event_pool=True,
    )
    non_retro_op = _DummyEgOp(
        jnp.zeros((g_roots, 39, q_cfg.width), dtype=jnp.bfloat16),
        jnp.zeros((g_roots, 40, q_cfg.width), dtype=jnp.bfloat16),
        calls,
        "non_retro",
        retro_event_pool=False,
        retro=retro_op,
    )

    import hydra3_tpu.search_opd_tpu as sopd_mod

    orig_fwd = sopd_mod.forward_model

    def _spy_fwd(*args: Any, **kwargs: Any) -> Any:
        seen_ops_bcast.update(kwargs.get("kernel_ops") or {})
        return orig_fwd(*args, **kwargs)

    sopd_mod.forward_model = _spy_fwd
    try:
        fn = make_stage1_privq_broadcast_fn(
            q_cfg,
            num_worlds=k_worlds,
            kernel_ops={"event_gru_fused": non_retro_op},
            u4=jnp.array([0.9, 0.3, -0.3, -0.9], dtype=jnp.float32),
        )
        tok_pub = jnp.zeros((g_roots, 39, 128), dtype=jnp.bfloat16)
        ev = jnp.zeros((g_roots, 72), dtype=jnp.uint32)
        el = jnp.ones((g_roots,), dtype=jnp.int32)
        desc = jnp.zeros((g_roots, 32, 16), dtype=jnp.int8)
        lc = jnp.full((g_roots,), 2, dtype=jnp.int32)
        priv = jnp.zeros((g_roots, k_worlds, 39, 16), dtype=jnp.bfloat16)
        q_out = fn(params, tok_pub, ev, el, desc, lc, priv)
    finally:
        sopd_mod.forward_model = orig_fwd

    assert q_out.shape == (g_roots, k_worlds, 32)
    assert calls["non_retro"] == 0, "Non-retro Event-GRU op must NOT be called when retro=True"
    assert calls["retro"] == 1, f"Expected exactly 1 root-level retro call, got {calls['retro']}"
    assert getattr(seen_ops_bcast["event_gru_fused_40"], "retro_event_pool", None) is True
    assert getattr(seen_ops_bcast["event_gru_fused"], "retro_event_pool", None) is True


def test_infer_model_cfg_from_ckpt_reads_logit_softcap() -> None:
    """infer_model_cfg_from_ckpt must read logit_softcap from metadata and default to 18.0."""
    cfg0 = V72ModelConfig.from_preset("4m")
    p0 = init_model_params(cfg0, seed=3)
    keys = list(p0)
    shapes = {k: tuple(int(d) for d in v.shape) for k, v in p0.items()}

    inferred_default = infer_model_cfg_from_ckpt(keys, shapes, preset="4m", metadata={})
    assert abs(inferred_default.logit_softcap - 18.0) < 1.0e-6

    inferred_zero = infer_model_cfg_from_ckpt(
        keys, shapes, preset="4m", metadata={"logit_softcap": "0.0"}
    )
    assert abs(inferred_zero.logit_softcap - 0.0) < 1.0e-6

    inferred_custom = infer_model_cfg_from_ckpt(
        keys, shapes, preset="4m", metadata={"logit_softcap": "24.5"}
    )
    assert abs(inferred_custom.logit_softcap - 24.5) < 1.0e-6


def test_search_opd_fused_riichi_twin_collapse() -> None:
    """Fused-Riichi twins (kind=3, from_draw=0 vs 1, same face & red) must collapse identically."""
    desc = np.full((1, 5, 16), -1, dtype=np.int8)
    cols = [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_DRAWN_DISCARD]
    # Slot 0: Riichi discard face=4, red=0, from_draw=0
    desc[0, 0, cols] = [KIND_RIICHI_DISCARD, 4, 0, 0]
    # Slot 1: Riichi discard face=4, red=0, from_draw=1 (TWIN of slot 0)
    desc[0, 1, cols] = [KIND_RIICHI_DISCARD, 4, 0, 1]
    # Slot 2: Riichi discard face=4, red=1, from_draw=1 (different red flag -> NOT a twin)
    desc[0, 2, cols] = [KIND_RIICHI_DISCARD, 4, 1, 1]
    # Slot 3: Plain discard face=4, red=0 (different kind -> NOT a twin of Riichi)
    desc[0, 3, cols] = [KIND_DISCARD, 4, 0, 0]

    desc_j = jnp.asarray(desc)
    valid = jnp.array([[True, True, True, True, False]])
    twin_mask = np.asarray(
        _same_tile_discard_twin_mask(desc_j, jnp.array([0], dtype=jnp.int32), valid)
    )
    assert twin_mask[0].tolist() == [False, True, False, False, False]

    lg = jnp.array([[1.2, 0.8, 0.5, 0.1, -1.0e30]], dtype=jnp.float32)
    is_twin_ij, is_dup_twin = _pairwise_discard_twins(desc_j, valid, lg)
    assert np.asarray(is_dup_twin)[0].tolist() == [False, True, False, False, False]
    act_canon = valid & (~is_dup_twin)
    merged = np.asarray(_merge_twin_logits(lg, is_twin_ij, act_canon, is_dup_twin))[0]
    expected_0 = float(np.logaddexp(1.2, 0.8))
    assert np.isclose(merged[0], expected_0, atol=1.0e-5)
    assert np.isclose(merged[2], 0.5, atol=1.0e-5)
    assert np.isclose(merged[3], 0.1, atol=1.0e-5)


def test_privq_factorization_a_resume_and_bc_guard() -> None:
    """Resume must inherit privq_factorization_a (incl. string meta); BC must reject False."""
    base_argv = ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/w14_res"]
    args_res = rl_mod.parse_args(base_argv)
    assert args_res.privq_factorization_a is False
    rl_mod._reconcile_resume_arch_flags(
        args_res, {}, {"privq_factorization_a": "true"}, resume_dir="/tmp/r"
    )
    assert args_res.privq_factorization_a is True

    # String "false" in meta_d must parse as False, NOT bool("false") == True!
    args_res_f = rl_mod.parse_args(base_argv)
    rl_mod._reconcile_resume_arch_flags(
        args_res_f, {}, {"privq_factorization_a": "false"}, resume_dir="/tmp/r"
    )
    assert args_res_f.privq_factorization_a is False

    args_conflict = rl_mod.parse_args([*base_argv, "--privq-factorization-a"])
    raised_conflict = False
    try:
        rl_mod._reconcile_resume_arch_flags(
            args_conflict, {"privq_factorization_a": False}, {}, resume_dir="/tmp/r"
        )
    except ValueError as exc:
        raised_conflict = "privq_factorization_a" in str(exc)
    assert raised_conflict, "Expected ValueError on explicit privq_factorization_a conflict"

    raised_bc = False
    try:
        bc_mod.BcTrainConfig(privq_factorization_a=False)
    except ValueError as exc:
        raised_bc = "privq_factorization_a=False" in str(exc)
    assert raised_bc, "Expected ValueError on BcTrainConfig(privq_factorization_a=False)"


def test_bc_critic_perm24_flag_and_loss() -> None:
    """BC --critic-perm24 must enable perm24 head, metadata tag, and finite critic_perm24_ce_loss."""
    cli = bc_mod.parse_args(["--synthetic-bench", "--critic-perm24"])
    assert cli.critic_perm24 is True
    a_cfg, q_cfg_full = bc_mod.build_model_configs(preset="5m_clean", critic_perm24=True)
    assert not a_cfg.uses_critic_perm24
    assert q_cfg_full.uses_critic_perm24
    q_cfg = dataclasses.replace(q_cfg_full, width=64, depth=2, heads=1, ff_dim=128)
    bc_cfg = bc_mod.BcTrainConfig(preset="5m_clean", batch_size=4, grad_accum=1, train_privq=True)
    meta = bc_mod.build_bc_ckpt_metadata(
        cfg=q_cfg,
        bc_cfg=bc_cfg,
        git_sha="deadbeef",
        step=1,
        total_decisions=4,
        is_ema=False,
        ema_kind="latest",
    )
    assert meta.get("critic_perm24") == "1"

    params = init_model_params(q_cfg, seed=11)
    assert "critic.w_perm24" in params
    b_sz = 4
    mb = bc_mod.BcPrivqDeviceBatch(
        tok_pub_u16=jnp.zeros((b_sz, 39, 128), dtype=jnp.uint16),
        priv_extra_u16=jnp.zeros((b_sz, 39, 16), dtype=jnp.uint16),
        tok_ext_u16=None,
        events_u32=jnp.zeros((b_sz, 72), dtype=jnp.uint32),
        event_lens_i32=jnp.ones((b_sz,), dtype=jnp.int32),
        cand_desc_i8=jnp.zeros((b_sz, 32, 16), dtype=jnp.int8),
        cand_feat_u16=None,
        cand_mask_u8=jnp.ones((b_sz, 32), dtype=jnp.uint8),
        chosen_idx_i32=jnp.zeros((b_sz,), dtype=jnp.int32),
        critic_mask_f32=jnp.ones((b_sz,), dtype=jnp.float32),
        final_rank4_u8=jnp.tile(jnp.array([[0, 1, 2, 3]], dtype=jnp.uint8), (b_sz, 1)),
        kyoku_dpts_f32=jnp.zeros((b_sz,), dtype=jnp.float32),
    )
    u4 = jnp.array([0.9, 0.3, -0.3, -0.9], dtype=jnp.float32)

    def _loss_fn(p: dict[str, jax.Array]) -> jax.Array:
        loss, _ = bc_mod.privq_bc_microbatch_loss(p, q_cfg, bc_cfg, mb, u4)
        return loss

    val, grads = jax.value_and_grad(_loss_fn)(params)
    assert np.isfinite(float(val))
    assert float(jnp.linalg.norm(grads["critic.w_perm24"])) > 0.0


def test_b1_sinkhorn_probs_marginals_and_gauge_invariance() -> None:
    """_b1_sinkhorn_probs must match Sinkhorn transport marginals and cancel arbitrary row gauges."""
    tok = np.zeros((1, 39, 128), dtype=np.float32)
    # 2 copies unseen per face 0..33 -> 68 unseen tiles total.
    tok[0, :34, 5] = 2.0 * 0.25
    # Mark manzu red-5 (face 4) hero-held (col 1) and pinzu red-5 (face 13) public (col 6);
    # souzu red-5 (face 22) remains unseen -> unseen[34]=0, unseen[35]=0, unseen[36]=1, unseen[22]=1.
    tok[0, 4, 1] = 1.0
    tok[0, 13, 6] = 1.0
    # Opponent melds: 0, 1, 2 -> zone sizes 13, 10, 7; wall = 68 - 30 = 38.
    tok[0, 35, 32] = 0.0
    tok[0, 36, 32] = 1.0 * 0.25
    tok[0, 37, 32] = 2.0 * 0.25

    rng = np.random.default_rng(123)
    b1_lg = jnp.asarray(rng.standard_normal((1, 4, 37)).astype(np.float32))
    row_gauge = jnp.array([[[5.0], [-3.0], [1.5], [-4.0]]], dtype=jnp.float32)
    p1 = np.asarray(es_mod._b1_sinkhorn_probs(b1_lg, jnp.asarray(tok)), dtype=np.float32)
    p2 = np.asarray(
        es_mod._b1_sinkhorn_probs(b1_lg + row_gauge, jnp.asarray(tok)), dtype=np.float32
    )

    col_u = np.full((37,), 2.0, dtype=np.float32)
    col_u[22] = 1.0
    col_u[34] = 0.0
    col_u[35] = 0.0
    col_u[36] = 1.0
    act_cols = col_u > 0.0
    p1_act = p1[0][:, act_cols]
    p2_act = p2[0][:, act_cols]
    assert np.allclose(p1_act, p2_act, atol=1.0e-4)
    assert np.allclose(np.sum(p1_act, axis=0), 1.0, atol=1.0e-4)
    expected_row_sums = np.array([13.0, 10.0, 7.0, 38.0], dtype=np.float32)
    actual_row_sums = np.sum(p1[0] * col_u[None, :], axis=-1)
    assert np.allclose(actual_row_sums, expected_row_sums, atol=1.0e-3)


def test_kickstart_l_ks_uses_pg_denom_under_skip_bh() -> None:
    """When skip_bh=True (b1_weight=0, b2_weight=0), l_ks must divide by n_act (pg_denom), NOT n_hero."""
    a_cfg, _ = _tiny_cfgs()
    params = init_model_params(a_cfg, seed=19)
    rl_cfg = V72RlConfig(b1_weight=0.0, b2_weight=0.0, skip_actor_value_head=True)
    b_sz = 4
    tok = jnp.zeros((b_sz, 39, 128), dtype=jnp.bfloat16)
    ev = jnp.zeros((b_sz, 72), dtype=jnp.uint32)
    el = jnp.ones((b_sz,), dtype=jnp.int32)
    desc = jnp.zeros((b_sz, 32, 16), dtype=jnp.int8)
    # 2 active turns (lc=4) + 2 forced turns (lc=1), all hero=True -> n_act=2, n_hero=4.
    lc = jnp.array([4, 4, 1, 1], dtype=jnp.int32)
    ch = jnp.zeros((b_sz,), dtype=jnp.int32)
    hero = jnp.ones((b_sz,), dtype=jnp.bool_)
    old_lp = jnp.full((b_sz, 32), -jnp.log(4.0), dtype=jnp.float32)
    adv = jnp.zeros((b_sz,), dtype=jnp.float32)
    q_priv = jnp.zeros((b_sz, 32), dtype=jnp.float32)
    ks_lp = jnp.full((b_sz, 32), -jnp.log(4.0), dtype=jnp.float32)
    ks_lp = ks_lp.at[:, 0].set(jnp.log(0.7)).at[:, 1:4].set(jnp.log(0.1))

    out_fwd = forward_model(
        params,
        a_cfg,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc,
        legal_counts=lc,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out_fwd.action_logits is not None
    _, aux = actor_minibatch_loss(
        params,
        a_cfg,
        rl_cfg,
        tokens_bf16=tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc,
        legal_counts=lc,
        chosen_local=ch,
        old_logp=old_lp,
        ema_logp=old_lp,
        q_priv=q_priv,
        adv_td=adv,
        hero_mask=hero,
        rank4_soft_tgt=jnp.zeros((b_sz, 4, 4), dtype=jnp.float32),
        hlgauss_tgt=jnp.zeros((b_sz,), dtype=jnp.float32),
        hlgauss_mask=jnp.zeros((b_sz,), dtype=jnp.float32),
        b1_target_u8=jnp.zeros((b_sz, 4, 37), dtype=jnp.uint8),
        b2_wait_u64=jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        b2_danger_u64=jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        alpha_q=jnp.float32(0.0),
        ent_scale=jnp.float32(0.0),
        ks_teacher_logp=ks_lp,
        ks_beta=0.5,
        skip_actor_value_head=True,
    )
    # Since n_ks_ok == 2 == n_act == pg_denom, loss_ks must equal ks_beta * ks_kl_fwd (NOT 0.5x!).
    assert np.isclose(float(aux["loss_ks"]), 0.5 * float(aux["ks_kl_fwd"]), rtol=1.0e-5)


def test_seam13e_b2_meta_preset_defaults_and_eval_ema_warmup() -> None:
    """Verify 13E P1-3 (B2 meta preserve), P1-4 (5m_loop222 preset defaults), P1-5 (eval_ema warmup)."""
    with tempfile.TemporaryDirectory(prefix="w14_b2_") as td:
        ckpt = Path(td) / "base_actor.safetensors"
        save_safetensors_numpy(
            ckpt,
            {"w": np.zeros((2,), dtype=np.float32)},
            metadata={
                "b2_mode": "nwm_cal",
                "b2_pos_weight": "2.5",
                "b2_danger_pos_weight": "3.25",
            },
        )
        rl_off = V72RlConfig(b2_weight=0.0, b2_pos_weight=4.0)
        b2_preserved = rl_mod._resolve_actor_b2_meta(rl_off, init_actor_path=str(ckpt))
        assert b2_preserved == {
            "b2_mode": "nwm_cal",
            "b2_pos_weight": 2.5,
            "b2_danger_pos_weight": 3.25,
        }
        rl_on = V72RlConfig(b2_weight=0.05, b2_pos_weight=6.0)
        b2_active = rl_mod._resolve_actor_b2_meta(rl_on, init_actor_path=str(ckpt))
        assert b2_active == {"b2_pos_weight": 6.0}

    for preset in ("5m_loop222", "w384_loop220"):
        args_p = rl_mod.parse_args(
            ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/w14_p", "--preset", preset]
        )
        a_cfg, q_cfg = rl_mod.resolve_rl_model_configs(args_p)
        assert a_cfg.wire_version == 7
        assert a_cfg.enable_s3_equiv is True
        assert a_cfg.directed_graph_bias is True
        assert a_cfg.enable_cand_direct is True
        assert q_cfg.wire_version == 7
        assert q_cfg.enable_s3_equiv is True
        assert q_cfg.directed_graph_bias is True
        assert q_cfg.enable_cand_direct is False

    assert abs(eval_ema_warmup_beta(0.996, 0) - 0.10) < 1.0e-9
    assert abs(eval_ema_warmup_beta(0.996, 99) - (100.0 / 109.0)) < 1.0e-9
    assert abs(eval_ema_warmup_beta(0.996, 5000) - 0.996) < 1.0e-9
    assert abs(eval_ema_warmup_beta(0.0, 0) - 0.0) < 1.0e-9


def test_ref_reset_every_forward_kl_guard() -> None:
    """--ref-reset-every > 0 with active KL must fail closed under Forward-KL and pass with Reverse-KL."""
    base_argv = ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/w20_ref_reset"]

    # Default --kl-ema-forward=True and --kl-ema-beta=0.005 must raise ValueError.
    raised_default = False
    try:
        rl_mod.parse_args([*base_argv, "--ref-reset-every", "256"])
    except ValueError as exc:
        msg = str(exc)
        raised_default = ("--ref-reset-every > 0" in msg) and ("--no-kl-ema-forward" in msg)
    assert raised_default, "Expected ValueError on --ref-reset-every > 0 with default Forward-KL"

    # Explicit --kl-ema-forward must also raise ValueError.
    raised_explicit = False
    try:
        rl_mod.parse_args(
            [
                *base_argv,
                "--ref-reset-every",
                "64",
                "--kl-ema-forward",
                "--kl-ema-beta",
                "0.01",
            ]
        )
    except ValueError as exc:
        raised_explicit = "--no-kl-ema-forward" in str(exc)
    assert raised_explicit, "Expected ValueError on --ref-reset-every > 0 with --kl-ema-forward"

    # Reverse-KL (--no-kl-ema-forward) must pass cleanly.
    args_rev = rl_mod.parse_args([*base_argv, "--ref-reset-every", "256", "--no-kl-ema-forward"])
    assert args_rev.ref_reset_every == 256
    assert args_rev.kl_ema_forward is False

    # Disabled KL (--kl-ema-beta 0.0, constant --kl-ema-end -1.0) must pass cleanly.
    args_zero_kl = rl_mod.parse_args(
        [
            *base_argv,
            "--ref-reset-every",
            "256",
            "--kl-ema-forward",
            "--kl-ema-beta",
            "0.0",
            "--kl-ema-end",
            "-1.0",
            "--kl-ema-power",
            "0.0",
        ]
    )
    assert args_zero_kl.ref_reset_every == 256
    assert args_zero_kl.kl_ema_beta == 0.0
    assert args_zero_kl.kl_ema_end == -1.0

    # Cosine ramp-up (--kl-ema-beta 0.0, --kl-ema-end 0.01, --kl-ema-power 0.0) activates KL and
    # must fail closed under Forward-KL.
    raised_ramp = False
    try:
        rl_mod.parse_args(
            [
                *base_argv,
                "--ref-reset-every",
                "256",
                "--kl-ema-forward",
                "--kl-ema-beta",
                "0.0",
                "--kl-ema-end",
                "0.01",
                "--kl-ema-power",
                "0.0",
            ]
        )
    except ValueError as exc:
        raised_ramp = "--no-kl-ema-forward" in str(exc)
    assert raised_ramp, "Expected ValueError on Forward-KL cosine ramp-up with --ref-reset-every"

    # Same cosine ramp-up with Reverse-KL (--no-kl-ema-forward) must pass cleanly.
    args_rev_ramp = rl_mod.parse_args(
        [
            *base_argv,
            "--ref-reset-every",
            "256",
            "--no-kl-ema-forward",
            "--kl-ema-beta",
            "0.0",
            "--kl-ema-end",
            "0.01",
            "--kl-ema-power",
            "0.0",
        ]
    )
    assert args_rev_ramp.ref_reset_every == 256
    assert args_rev_ramp.kl_ema_forward is False
    assert args_rev_ramp.kl_ema_end == 0.01


def test_check_alerts_kl_ema_frozen_bc_thresholds() -> None:
    """_check_alerts relaxes kl_ema thresholds to YELLOW>0.75 / RED>1.50 when kl_ref_frozen_bc=True."""

    def _window(kl_val: float) -> tuple[dict[str, float], list[dict[str, float]]]:
        hist = [
            {"gen": float(g), "actor_stepped": 1.0, "actor/entropy": 0.80, "kl_ema": kl_val}
            for g in range(56, 60)
        ]
        cur = {"gen": 60.0, "actor_stepped": 1.0, "actor/entropy": 0.80, "kl_ema": kl_val}
        return cur, hist

    cur_050, hist_050 = _window(0.50)
    al_default = rl_mod._check_alerts(cur_050, hist_050)
    assert any(a["level"] == "RED" and a["rule"] == "kl_ema_divergence" for a in al_default)
    al_non_frozen = rl_mod._check_alerts(cur_050, hist_050, kl_ref_frozen_bc=False)
    assert any(a["level"] == "RED" and a["rule"] == "kl_ema_divergence" for a in al_non_frozen)
    al_frozen_ok = rl_mod._check_alerts(cur_050, hist_050, kl_ref_frozen_bc=True)
    assert al_frozen_ok == [], f"Expected zero alerts at kl_ema=0.50 frozen-BC, got {al_frozen_ok}"

    cur_085, hist_085 = _window(0.85)
    al_frozen_yel = rl_mod._check_alerts(cur_085, hist_085, kl_ref_frozen_bc=True)
    assert len(al_frozen_yel) == 1
    assert al_frozen_yel[0]["level"] == "YELLOW"
    assert al_frozen_yel[0]["rule"] == "kl_ema_spike"

    cur_160, hist_160 = _window(1.60)
    al_frozen_red = rl_mod._check_alerts(cur_160, hist_160, kl_ref_frozen_bc=True)
    assert len(al_frozen_red) == 1
    assert al_frozen_red[0]["level"] == "RED"
    assert al_frozen_red[0]["rule"] == "kl_ema_divergence"


def test_standalone_init_eval_ema_preserves_warmed_steps() -> None:
    """Standalone --init-eval-ema must seed eval_ema_steps >= 1000; fresh init stays 0; resume restores exact."""
    dummy_eval_ema = {"w": jnp.ones((2,), dtype=jnp.float32)}
    assert rl_mod._resolve_initial_eval_ema_steps(None, start_gen=1) == 0
    assert rl_mod._resolve_initial_eval_ema_steps(None, start_gen=500) == 0
    assert rl_mod._resolve_initial_eval_ema_steps(dummy_eval_ema, start_gen=1) == 1000
    assert rl_mod._resolve_initial_eval_ema_steps(dummy_eval_ema, start_gen=1500) == 1500

    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=16,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        num_minibatches=2,
        eval_ema_beta=0.996,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=1, auto_warmup_compile=False)

    # Fresh warm-start (ap_eval_ema is None) -> steps=0 -> beta=0.10 warmup ramp.
    fresh_steps = rl_mod._resolve_initial_eval_ema_steps(None, start_gen=1)
    tr.set_eval_actor(dummy_eval_ema, steps=fresh_steps)
    assert tr._eval_ema_steps == 0
    assert abs(eval_ema_warmup_beta(0.996, tr._eval_ema_steps) - 0.10) < 1.0e-9

    # Standalone --init-eval-ema -> steps >= 1000 -> beta > 0.99 (preserves pre-warmed weights).
    warmed_steps = rl_mod._resolve_initial_eval_ema_steps(dummy_eval_ema, start_gen=1)
    tr.set_eval_actor(dummy_eval_ema, steps=warmed_steps)
    assert tr._eval_ema_steps == 1000
    assert eval_ema_warmup_beta(0.996, tr._eval_ema_steps) > 0.99

    # Explicit --resume-dir restore_trainer_state still overrides with persisted eval_ema_steps.
    tr.restore_trainer_state({"eval_ema_steps": 42})
    assert tr._eval_ema_steps == 42


def main() -> None:
    tests = [
        test_vr2_forced_turn_lc_le_1_passthrough,
        test_ref_reset_every_clock_anchor_new_stage_and_critic_warmup,
        test_pfsp_opp_mass_returns_mass_to_live_selfplay,
        test_retro_event_pool_stage1_broadcast_uses_retro_op_and_tags_cached_callables,
        test_infer_model_cfg_from_ckpt_reads_logit_softcap,
        test_search_opd_fused_riichi_twin_collapse,
        test_privq_factorization_a_resume_and_bc_guard,
        test_bc_critic_perm24_flag_and_loss,
        test_b1_sinkhorn_probs_marginals_and_gauge_invariance,
        test_kickstart_l_ks_uses_pg_denom_under_skip_bh,
        test_seam13e_b2_meta_preset_defaults_and_eval_ema_warmup,
        test_ref_reset_every_forward_kl_guard,
        test_check_alerts_kl_ema_frozen_bc_thresholds,
        test_standalone_init_eval_ema_preserves_warmed_steps,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} Wave-14 Fixer D tests passed!", flush=True)


if __name__ == "__main__":
    main()
