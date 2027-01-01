"""CPU regression tests for zero-risk hydra3_tpu fixes (TPU-2, TPU-3, TPU-6, WIP NEW-BUG-5).

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONPATH=hydra3_tpu \\
        python3 -u hydra3_tpu/tests/test_zero_risk_regressions.py
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.optim import (
    _cautious_adamw_tensor,
    init_opt_state,
    optimizer_step,
    param_allows_wd,
)
from hydra3_tpu.rl_loss import actor_minibatch_loss, segment_log_softmax
from hydra3_tpu.safetensors_io import init_model_params, muon_slice_map
from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state

_TINY_ACTOR_CFG = V72ModelConfig(
    preset="tiny_cpu",
    width=64,
    depth=2,
    heads=1,
    ff_dim=128,
    is_priv_qcritic=False,
)
_TINY_PRIVQ_CFG = V72ModelConfig(
    preset="tiny_cpu",
    width=64,
    depth=2,
    heads=1,
    ff_dim=128,
    is_priv_qcritic=True,
)


def test_tpu2_optim_nonfinite_preserves_region_b_moments() -> None:
    """TPU-2: Region-B/A NaN grads must not poison or decay adam_m/adam_v; finite updates match bit-for-bit."""
    cfg = _TINY_ACTOR_CFG
    rl_cfg = V72RlConfig()
    params = init_model_params(cfg, seed=101)
    slices_map = muon_slice_map(cfg)
    region_a_key = next(iter(slices_map))
    region_b_keys = [k for k in params if k not in slices_map]
    region_b_key = region_b_keys[0]

    rng = np.random.default_rng(2026)
    base_opt = init_opt_state(params, cfg)
    seeded_opt = base_opt._replace(
        step=jnp.int32(5),
        muon_m={
            k: jnp.asarray(rng.normal(0.0, 0.05, v.shape).astype(np.float32))
            for k, v in base_opt.muon_m.items()
        },
        adam_m={k: jnp.ones_like(v, dtype=jnp.float32) for k, v in base_opt.adam_m.items()},
        adam_v={k: jnp.full_like(v, 0.25, dtype=jnp.float32) for k, v in base_opt.adam_v.items()},
    )
    finite_grads = {
        k: jnp.asarray(rng.normal(0.0, 0.02, v.shape).astype(np.float32)) for k, v in params.items()
    }

    # Case 1: NaN in Region-B gradient must not poison adam_m/adam_v or mutate any param/moment.
    grads_rb_nan = dict(finite_grads)
    grads_rb_nan[region_b_key] = grads_rb_nan[region_b_key].at[0].set(jnp.float32(np.nan))
    p_rb, opt_rb, om_rb = optimizer_step(
        params,
        grads_rb_nan,
        seeded_opt,
        cfg,
        lr=jnp.float32(1e-4),
        region_b_wd=0.02,
        rl_cfg=rl_cfg,
    )
    assert bool(om_rb.nonfinite), "Expected nonfinite=True on Region-B NaN gradient"
    for k in params:
        assert bool(jnp.all(jnp.isfinite(p_rb[k]))), f"Nonfinite param on Region-B NaN: {k}"
        assert bool(jnp.array_equal(p_rb[k], params[k])), f"Param mutated on Region-B NaN: {k}"
    for k in seeded_opt.muon_m:
        assert bool(jnp.array_equal(opt_rb.muon_m[k], seeded_opt.muon_m[k])), (
            f"muon_m mutated on Region-B NaN: {k}"
        )
    for k in region_b_keys:
        assert bool(jnp.all(jnp.isfinite(opt_rb.adam_m[k]))), f"adam_m NaN poisoned: {k}"
        assert bool(jnp.all(jnp.isfinite(opt_rb.adam_v[k]))), f"adam_v NaN poisoned: {k}"
        assert bool(jnp.array_equal(opt_rb.adam_m[k], seeded_opt.adam_m[k])), (
            f"adam_m decayed/mutated on Region-B NaN: {k}"
        )
        assert bool(jnp.array_equal(opt_rb.adam_v[k], seeded_opt.adam_v[k])), (
            f"adam_v decayed/mutated on Region-B NaN: {k}"
        )

    # Case 2: NaN in Region-A gradient must not decay finite Region-B moments (1.0 -> 0.9 bug).
    grads_ra_nan = dict(finite_grads)
    grads_ra_nan[region_a_key] = grads_ra_nan[region_a_key].at[0, 0].set(jnp.float32(np.nan))
    p_ra, opt_ra, om_ra = optimizer_step(
        params,
        grads_ra_nan,
        seeded_opt,
        cfg,
        lr=jnp.float32(1e-4),
        region_b_wd=0.02,
        rl_cfg=rl_cfg,
    )
    assert bool(om_ra.nonfinite), "Expected nonfinite=True on Region-A NaN gradient"
    for k in region_b_keys:
        assert bool(jnp.array_equal(p_ra[k], params[k])), (
            f"Region-B param mutated on Region-A NaN: {k}"
        )
        assert bool(jnp.array_equal(opt_ra.adam_m[k], seeded_opt.adam_m[k])), (
            f"Region-B adam_m decayed on Region-A NaN: {k}"
        )
        assert bool(jnp.array_equal(opt_ra.adam_v[k], seeded_opt.adam_v[k])), (
            f"Region-B adam_v decayed on Region-A NaN: {k}"
        )

    # Case 3: All-finite gradients must match per-tensor _cautious_adamw_tensor bit-for-bit.
    lr = jnp.float32(1e-4)
    wd = 0.03
    p_fin, opt_fin, om_fin = optimizer_step(
        params,
        finite_grads,
        seeded_opt,
        cfg,
        lr=lr,
        region_b_wd=wd,
        rl_cfg=rl_cfg,
    )
    assert not bool(om_fin.nonfinite)
    gn = float(om_fin.grad_norm_total)
    clip_s = jnp.float32(
        rl_cfg.max_grad_norm / max(gn, 1.0e-12) if gn > rl_cfg.max_grad_norm > 0.0 else 1.0
    )
    t_f = jnp.float32(int(seeded_opt.step) + 1)
    bc1_inv = 1.0 / (1.0 - (rl_cfg.adam_beta1**t_f))
    bc2_inv = 1.0 / (1.0 - (rl_cfg.adam_beta2**t_f))
    for k in region_b_keys:
        lr_k = (
            lr * jnp.float32(rl_cfg.event_gru_dw_lr_mult)
            if k in ("event_gru.dw1_w", "event_gru.dw2_w")
            else lr
        )
        ref_p, ref_m, ref_v = _cautious_adamw_tensor(
            params[k],
            finite_grads[k] * clip_s,
            seeded_opt.adam_m[k],
            seeded_opt.adam_v[k],
            lr=lr_k,
            wd=wd if param_allows_wd(k) else 0.0,
            beta1=rl_cfg.adam_beta1,
            beta2=rl_cfg.adam_beta2,
            eps=rl_cfg.adam_eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            wd_lr=lr,
        )
        assert bool(jnp.array_equal(p_fin[k], ref_p)), f"Finite Region-B param mismatch: {k}"
        assert bool(jnp.array_equal(opt_fin.adam_m[k], ref_m)), (
            f"Finite Region-B adam_m mismatch: {k}"
        )
        assert bool(jnp.array_equal(opt_fin.adam_v[k], ref_v)), (
            f"Finite Region-B adam_v mismatch: {k}"
        )
    print(
        "[PASS] TPU-2: Region-A/B NaN preserves adam_m/adam_v and matches finite updates bit-for-bit"
    )


class _SingleCohortMockPool:
    """Minimal deterministic 1-cohort pool recording every step call and actor_seat sequence."""

    def __init__(self, batch: int = 8, tc_mult: int = 16) -> None:
        self.batch_per_cohort = batch
        self.num_cohorts = 1
        self.max_tc = batch * tc_mult
        self._step = [0]
        self.step_calls: list[tuple[int, int]] = []
        self._views = [self._make_view(0)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B, M = self.batch_per_cohort, self.max_tc
        step = self._step[c]
        rng = np.random.default_rng(700 + c * 31 + step)
        lcs = np.full((B,), 4, dtype=np.int32)
        offs = np.arange(B, dtype=np.int32) * 4
        gid = np.full((M,), B, dtype=np.int32)
        desc = np.full((M, 16), -1, dtype=np.int8)
        desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
        aids = np.zeros((M,), dtype=np.uint8)
        for b in range(B):
            for k in range(4):
                idx = b * 4 + k
                gid[idx] = b
                desc[idx, 1] = 1
                desc[idx, 3] = k
                desc_bk[b, k, 1] = 1
                desc_bk[b, k, 3] = k
                aids[idx] = k
        tok_pub = rng.integers(0x3C00, 0x3E00, size=(B, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        tok_pad = np.zeros((B, 39, 128), dtype=np.uint16)
        tok_pad[:, :, :PUBLIC_WIRE_WIDTH] = tok_pub
        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0:4] = 1
        term = np.zeros((B,), dtype=np.uint8)
        if step > 0 and (step % 2 == 0):
            term[:] = 1
        return {
            "tok_pub_u16": tok_pub,
            "tok_pub_pad128_u16": tok_pad,
            "priv_extra_u16": rng.integers(0x3C00, 0x3E00, size=(B, 39, 16), dtype=np.uint16),
            "events_u32": np.zeros((B, 72), dtype=np.uint32),
            "event_lens": np.ones((B,), dtype=np.int32),
            "desc_compact": desc,
            "desc_bk": desc_bk,
            "cand_game_id": gid,
            "cand_action_id": aids,
            "cand_offsets": offs,
            "legal_counts": lcs,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": (np.arange(B, dtype=np.int32) + step) & 3,
            "prev_actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": term,
            "kyoku_done": term,
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1)),
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250, dtype=np.int32),
            "step_call_opp": np.ones((B,), dtype=np.uint8),
            "step_call_chosen": np.zeros((B,), dtype=np.uint8),
            "step_riichi_opp": np.ones((B,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((B,), dtype=np.uint8),
            "step_win_legal": np.zeros((B,), dtype=np.uint8),
            "step_win_chosen": np.zeros((B,), dtype=np.uint8),
            "step_ron": np.zeros((B,), dtype=np.uint8),
            "step_tsumo": np.zeros((B,), dtype=np.uint8),
            "is_terminated": np.zeros((B,), dtype=np.uint8),
        }

    def step_and_encode(
        self,
        c: int,
        acts: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
    ) -> int:
        self.step_calls.append((c, self._step[c]))
        self._step[c] += 1
        self._views[c] = self._make_view(c)
        return self.batch_per_cohort * 4

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]


def test_tpu3_single_cohort_rollout_steps_cleanly() -> None:
    """TPU-3: num_cohorts == 1 rollout completes without AssertionError or duplicate tick-0 stepping."""
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=8,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        critic_replay_gens=1,
        critic_replay_passes=1,
        frozen_league_frac=0.0,
        fork_max_count=0,
        tv_critic_weight=0.0,
    )
    ap = init_model_params(_TINY_ACTOR_CFG, seed=31)
    qp = init_model_params(_TINY_PRIVQ_CFG, seed=32)
    state = make_initial_train_state(ap, qp, _TINY_ACTOR_CFG, _TINY_PRIVQ_CFG, seed=33)
    trainer = Hydra3TpuTrainer(
        _TINY_ACTOR_CFG,
        _TINY_PRIVQ_CFG,
        rl_cfg,
        pack_steps=2,
        seed=34,
        auto_warmup_compile=False,
    )
    pool = _SingleCohortMockPool(batch=8)

    seen_seats: list[list[int]] = []
    orig_step = trainer._rollout_step_w8

    def _recording_step(actor_ro, pkt_c, rk):
        seen_seats.append([int(x) for x in np.asarray(pkt_c.actor_seat[:4])])
        return orig_step(actor_ro, pkt_c, rk)

    trainer._rollout_step_w8 = _recording_step  # type: ignore[method-assign]
    _new_state, metrics = trainer.run_generation(state, pool, gen=1)
    assert pool.step_calls == [(0, 0), (0, 1), (0, 2), (0, 3)], (
        f"Unexpected 1-cohort step calls: {pool.step_calls}"
    )
    assert seen_seats == [
        [0, 1, 2, 3],
        [1, 2, 3, 0],
        [2, 3, 0, 1],
        [3, 0, 1, 2],
    ], f"Duplicate or shifted tick-0 seats on num_cohorts==1: {seen_seats}"
    assert metrics["nonfinite_steps"] == 0.0
    print(f"[PASS] TPU-3: num_cohorts==1 rollout stepped cleanly: {seen_seats}")


def test_tpu6_train_tpu_pre_jax_scoped_vmem_equals_syntax() -> None:
    """TPU-6: train_tpu_v72.py pre-JAX arg parser handles --scoped-vmem-kib=65536 and space syntax."""
    tpu_root = Path(__file__).resolve().parents[1]
    script_path = tpu_root / "scripts" / "train_tpu_v72.py"
    probe = (
        "import importlib.util, os, sys; "
        "sys.argv = ['train_tpu_v72.py'] + sys.argv[1:]; "
        f"spec = importlib.util.spec_from_file_location('train_tpu_v72_probe', {str(script_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "print(os.environ.get('LIBTPU_INIT_ARGS', ''))"
    )
    base_env = dict(os.environ)
    base_env["JAX_PLATFORMS"] = "cpu"
    base_env["CUDA_VISIBLE_DEVICES"] = ""
    base_env.pop("LIBTPU_INIT_ARGS", None)
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = f"{tpu_root}:{existing_pp}" if existing_pp else str(tpu_root)

    for argv, expected in (
        (["--scoped-vmem-kib=65536"], "--xla_tpu_scoped_vmem_limit_kib=65536"),
        (["--scoped-vmem-kib", "49152"], "--xla_tpu_scoped_vmem_limit_kib=49152"),
        ([], "--xla_tpu_scoped_vmem_limit_kib=98304"),
    ):
        proc = subprocess.run(
            [sys.executable, "-c", probe, *argv],
            env=base_env,
            capture_output=True,
            text=True,
            check=True,
        )
        got = proc.stdout.strip().splitlines()[-1]
        assert expected in got, f"argv={argv} expected {expected!r} in LIBTPU_INIT_ARGS={got!r}"
    print("[PASS] TPU-6: train_tpu_v72.py pre-JAX parser handles --scoped-vmem-kib=65536")


def test_wip_new_bug_5_kl_ema_logged_zero_when_beta_zero() -> None:
    """WIP NEW-BUG-5: actor_minibatch_loss logs kl_ema == 0.0 (not -H(pi)) when kl_ema_beta == 0.0."""
    cfg = _TINY_ACTOR_CFG
    ap = init_model_params(cfg, seed=51)
    rng = np.random.default_rng(5151)
    B = 4
    n_cands = 4
    TC = B * n_cands

    tok = jnp.asarray(
        rng.normal(0.0, 0.3, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    lcs = jnp.full((B,), n_cands, dtype=jnp.int32)
    offs = jnp.arange(B, dtype=jnp.int32) * n_cands
    gid = jnp.repeat(jnp.arange(B, dtype=jnp.int32), n_cands)

    desc_np = np.full((TC, 16), -1, dtype=np.int8)
    desc_bk_np = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(n_cands):
            desc_np[b * n_cands + k, 1] = 1
            desc_np[b * n_cands + k, 3] = k
            desc_bk_np[b, k, 1] = 1
            desc_bk_np[b, k, 3] = k
    desc_j = jnp.asarray(desc_np)
    desc_bk = jnp.asarray(desc_bk_np)

    old_lp_flat, _ = segment_log_softmax(
        jnp.asarray(rng.normal(0.0, 0.5, (TC,)).astype(np.float32)), gid, B
    )
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < lcs[:, None]
    flat_src = jnp.where(valid_bk, jnp.minimum(offs[:, None] + slot_k, TC - 1), 0)
    old_lp_bk = jnp.where(valid_bk, old_lp_flat[flat_src], -1.0e30)
    q_priv_flat = jnp.asarray(rng.normal(0.0, 0.3, (TC,)).astype(np.float32))
    q_priv_bk = jnp.where(valid_bk, q_priv_flat[flat_src], 0.0)

    common = {
        "tokens_bf16": tok,
        "events_u32": ev,
        "event_lens": el,
        "legal_counts": lcs,
        "adv_td": jnp.asarray(rng.normal(0.0, 0.5, (B,)).astype(np.float32)),
        "hero_mask": jnp.ones((B,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.full((B, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.ones((B, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.5),
        "ent_scale": jnp.float32(1.0),
    }

    rl_zero = V72RlConfig(kl_ema_beta=0.0)
    # 1. Dense [B, 32] path with dummy zeros ema_logp (matching Wave-8.5 _sweep_and_gae_no_ema)
    _, aux_dense = actor_minibatch_loss(
        ap,
        cfg,
        rl_zero,
        desc_bk=desc_bk,
        chosen_local=jnp.zeros((B,), dtype=jnp.int32),
        old_logp=old_lp_bk,
        ema_logp=jnp.zeros((B, 32), dtype=jnp.float32),
        q_priv=q_priv_bk,
        **common,
    )
    assert float(aux_dense["entropy"]) > 0.1, (
        f"Expected non-trivial entropy, got {aux_dense['entropy']}"
    )
    assert float(aux_dense["kl_ema"]) == 0.0, (
        f"Dense path logged kl_ema={float(aux_dense['kl_ema'])} instead of 0.0 when kl_ema_beta==0.0"
    )

    # 2. Ragged [TC] fallback path with dummy zeros ema_logp
    _, aux_ragged = actor_minibatch_loss(
        ap,
        cfg,
        rl_zero,
        desc_i8=desc_j,
        cand_game_id=gid,
        chosen_flat=offs,
        old_logp=old_lp_flat,
        ema_logp=jnp.zeros((TC,), dtype=jnp.float32),
        q_priv=q_priv_flat,
        **common,
    )
    assert float(aux_ragged["entropy"]) > 0.1
    assert float(aux_ragged["kl_ema"]) == 0.0, (
        f"Ragged path logged kl_ema={float(aux_ragged['kl_ema'])} instead of 0.0 when kl_ema_beta==0.0"
    )

    # 3. Positive kl_ema_beta still computes genuine non-negative KL against ema_logp
    rl_pos = V72RlConfig(kl_ema_beta=0.05)
    _, aux_pos = actor_minibatch_loss(
        ap,
        cfg,
        rl_pos,
        desc_bk=desc_bk,
        chosen_local=jnp.zeros((B,), dtype=jnp.int32),
        old_logp=old_lp_bk,
        ema_logp=old_lp_bk,
        q_priv=q_priv_bk,
        **common,
    )
    assert float(aux_pos["kl_ema"]) >= -1e-6 and np.isfinite(float(aux_pos["kl_ema"]))
    print(
        "[PASS] WIP NEW-BUG-5: kl_ema==0.0 when kl_ema_beta==0.0 "
        f"(dense_ent={float(aux_dense['entropy']):.3f}, pos_kl_ema={float(aux_pos['kl_ema']):.4f})"
    )


if __name__ == "__main__":
    test_tpu2_optim_nonfinite_preserves_region_b_moments()
    test_tpu3_single_cohort_rollout_steps_cleanly()
    test_tpu6_train_tpu_pre_jax_scoped_vmem_equals_syntax()
    test_wip_new_bug_5_kl_ema_logged_zero_when_beta_zero()
    print("ALL ZERO-RISK HYDRA3_TPU REGRESSION TESTS PASSED!")
