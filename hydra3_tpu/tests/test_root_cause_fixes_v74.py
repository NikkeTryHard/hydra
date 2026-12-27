"""Unit tests for the v7.4 10-track forensic root-cause fixes."""

# ruff: noqa: E402
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "hydra3_tpu") not in sys.path:
    sys.path.insert(0, str(REPO / "hydra3_tpu"))
if str(REPO / "build" / "hydra3-tpu") not in sys.path:
    sys.path.append(str(REPO / "build" / "hydra3-tpu"))

from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.model import cand_target_head_forward
from hydra3_tpu.rl_loss import actor_minibatch_loss, compute_semimdp_gae, privq_tv_loss
from hydra3_tpu.safetensors_io import ensure_cand_target_params, init_model_params
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing
from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state


def test_fork_ban_rii_dama_default_false() -> None:
    """Default fork_ban_rii_dama must be False to eliminate -902 pts/ky Dama bias."""
    cfg = V72RlConfig()
    assert cfg.fork_ban_rii_dama is False
    assert cfg.critic_rollout_weight == 1.0
    assert cfg.tv_every_mb is False
    assert cfg.tv_uniform_train is False
    assert cfg.cand_target_stop_grad is False


def test_tv_uniform_train_unbiased_capture() -> None:
    """tv_uniform_train=True must sample uniformly at p=c_tv regardless of tv_weight."""
    ring = TerminalVerifiedRing(
        num_cohorts=2,
        batch_per_cohort=256,
        u4=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        slots_per_lane=8,
        capacity=1024,
        seed=42,
        p_calib=0.10,
        c_tv=0.20,
        wire_version=7,
        uniform_train=True,
    )
    lc = np.full((256,), 5, dtype=np.int32)
    zeros = np.zeros((256,), dtype=np.uint8)
    tv_w = np.where(np.arange(256) < 128, np.float32(8.0), np.float32(1.0))
    ho = ring._heldout_mask_cohort(0)
    hi_hits = 0
    lo_hits = 0
    for _ in range(200):
        idx = ring.select_capture_indices(0, lc, zeros, zeros, tv_weight=tv_w)
        train_idx = idx[~ho[idx]]
        hi_hits += int(np.sum(train_idx < 128))
        lo_hits += int(np.sum(train_idx >= 128))
    ratio = hi_hits / max(lo_hits, 1)
    assert 0.85 <= ratio <= 1.15, (
        f"Expected ~1.0 uniform ratio, got {ratio:.3f} ({hi_hits}/{lo_hits})"
    )


def test_cand_target_stop_grad_blocks_scorer_grad() -> None:
    """cand_target_stop_grad=True must zero out gradients into EditScorer trunk."""
    cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        wire_version=7,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_cand_direct=True,
    )
    p = ensure_cand_target_params(init_model_params(cfg, seed=0), cfg)
    p["cand_target.w"] = jnp.full_like(p["cand_target.w"], 0.1)
    enc = jax.random.normal(jax.random.PRNGKey(1), (4, 39, cfg.width), dtype=jnp.bfloat16)
    desc = jnp.zeros((4, 16), dtype=jnp.int8)
    cf = jnp.zeros((4, 16), dtype=jnp.bfloat16)

    def _loss(params, sg: bool) -> jax.Array:
        out = cand_target_head_forward(
            params, cfg, enc, desc, chosen_cand_feat_bf16=cf, stop_grad_scorer=sg
        )
        return jnp.mean(out * out)

    g_no_sg = jax.grad(lambda pr: _loss(pr, False))(p)
    g_sg = jax.grad(lambda pr: _loss(pr, True))(p)
    assert float(jnp.linalg.norm(g_no_sg["scorer.w_mid"])) > 0.0
    assert float(jnp.linalg.norm(g_sg["scorer.w_mid"])) == 0.0
    assert float(jnp.linalg.norm(g_sg["scorer.w_tile_prim"])) == 0.0
    assert float(jnp.linalg.norm(g_sg["cand_target.w"])) > 0.0


def test_terminal_only_critic_and_pure_vhead_smoke_cpu() -> None:
    """End-to-end CPU smoke: critic_rollout_weight=0.0, tv_every_mb=True, use_q_boost=False, muon, mb=2, ppo_epochs=2."""
    import _mahcu_tpu_ext as mext

    actor_cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        wire_version=7,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_cand_direct=True,
    )
    privq_cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        wire_version=7,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_cand_direct=False,
    )
    rl_cfg = V72RlConfig(
        num_cohorts=2,
        batch_per_cohort=8,
        horizon=16,
        ppo_epochs=2,
        critic_epochs=2,
        num_minibatches=2,
        actor_lr=1.0e-4,
        critic_lr=2.0e-4,
        critic_warmup_gens=0,
        opt_mode="muon",
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        use_q_boost=False,
        unify_trunc_head=False,
        q_huber_delta=0.0,
        adv_fixed_scale=0.50,
        kl_unif_beta=0.015,
        kl_unif_end=0.005,
        kl_unif_fwd_cat_weights=(0.0, 0.0, 0.0, 0.0),
        kl_old_beta=0.05,
        skip_actor_value_head=True,
        cand_target_weight=0.0,
        reading_target_weight=0.0,
        b1_weight=0.04,
        b2_weight=0.025,
        fork_max_count=0,
        fork_ban_rii_dama=False,
        critic_rollout_weight=0.0,
        tv_every_mb=True,
        tv_uniform_train=True,
        tv_critic_slots=8,
        tv_critic_cap=256,
        tv_batch_size=16,
        tv_min_fill=16,
        tv_critic_weight=1.0,
        tv_critic_passes=2,
        tv_p_calib=0.25,
        tv_c_train=0.50,
        privq_factorization_a=True,
        aivat_in_rl=True,
        imag_deal_m=0,
        enable_edm2_ema=False,
        gens=4,
    )
    raw_pool = mext.MahCuTpuPool(
        str(REPO / "mahcu" / "assets"),
        batch_per_cohort=8,
        num_cohorts=2,
        num_threads=2,
        seed=1234,
        privq_factorization_a=True,
        enable_aivat_vr2=True,
        wire_version=7,
    )

    class _NoStratPool:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def select_tv_capture(self, *_args: object, **_kwargs: object) -> object:
            raise AssertionError(
                "must not call stratified C++ select_tv_capture when uniform_train=True"
            )

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    pool = _NoStratPool(raw_pool)
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=2,
        seed=1234,
    )
    actor_p = init_model_params(actor_cfg, seed=10)
    privq_p = init_model_params(privq_cfg, seed=11)
    state = make_initial_train_state(
        actor_p, privq_p, actor_cfg, privq_cfg, opt_mode=rl_cfg.opt_mode
    )
    # Gen 1 with empty TV ring: Pure-TV refill guard skips critic_mb_fn (zero rollout-GAE drift).
    privq_before = {k: np.array(v, copy=True) for k, v in state.privq.items()}
    state, m1 = trainer.run_generation(state, pool, 1)
    assert m1["nonfinite"] == 0.0
    assert m1["tv_active"] == 0.0
    assert np.isfinite(m1["actor/loss_pg"])
    assert trainer.critic_opt_steps == 0
    assert trainer.actor_opt_steps == 2 * 2
    for k, arr_before in privq_before.items():
        assert np.array_equal(np.asarray(state.privq[k]), arr_before)

    # Pre-seed verified terminal ring past tv_min_fill=16 so Pure-TV trains cleanly on gens 2..4.
    assert trainer._tv_ring is not None
    trainer._tv_ring.v_fill = 32
    trainer._tv_ring.v_ptr = 32
    trainer._tv_ring.v_committed_total = 32
    trainer._tv_ring._v_dirty_count = 32
    trainer._tv_ring.v_rk4[:32, :, 0] = 1.0
    for g in range(2, 5):
        state, m = trainer.run_generation(state, pool, g)
        assert m["nonfinite"] == 0.0
        assert m["tv_active"] == 1.0
        assert np.isfinite(m["actor/loss_pg"])
        assert np.isfinite(m["critic/q_act_rk4_ce"])
    assert trainer.critic_opt_steps == 3 * 2 * 2
    assert trainer.actor_opt_steps == 4 * 2 * 2


def test_privq_tv_loss_pure_vhead_zero_q_grad() -> None:
    """q_rk4_weight=0 & q_mse_weight=0 must zero all EditScorer grads and train V_head cleanly."""
    cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        wire_version=7,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_cand_direct=False,
    )
    rl_cfg = V72RlConfig(q_rk4_weight=0.0, q_mse_weight=0.0, use_q_boost=False)
    p = init_model_params(cfg, seed=7)
    u4 = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
    tok = jnp.zeros((4, 39, 128), dtype=jnp.bfloat16)
    priv_ex = jnp.zeros((4, 39, 16), dtype=jnp.bfloat16)
    tok_ext = jnp.zeros((4, 39, 16), dtype=jnp.bfloat16)
    ev = jnp.zeros((4, 96), dtype=jnp.uint32)
    el = jnp.zeros((4,), dtype=jnp.int32)
    desc = jnp.zeros((4, 16), dtype=jnp.int8)
    cf = jnp.zeros((4, 16), dtype=jnp.bfloat16)
    ret = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
    rk4 = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, :, :], (4, 4, 4))

    def _loss(params):
        loss, aux = privq_tv_loss(
            params,
            cfg,
            rl_cfg,
            tokens_priv_bf16=tok,
            tokens_priv_extra_bf16=priv_ex,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=desc,
            chosen_cand_feat_bf16=cf,
            term_returns=ret,
            term_rank4_onehot=rk4,
            u4=u4,
        )
        return loss, aux

    (_, aux), grads = jax.value_and_grad(_loss, has_aux=True)(p)
    assert float(jnp.linalg.norm(grads["scorer.w_mid"])) == 0.0
    assert float(jnp.linalg.norm(grads["scorer.w_tile_prim"])) == 0.0
    v_keys = [k for k in grads if "rank4" in k or "value" in k]
    assert v_keys and any(float(jnp.linalg.norm(grads[k])) > 0.0 for k in v_keys)
    assert np.isfinite(float(aux["tv_critic_ev"]))


def test_terminal_only_single_pass_skips_empty_mbs_cpu() -> None:
    """critic_rollout_weight=0 & tv_every_mb=False must skip empty mbs and take 1 TV step/gen once filled."""
    import _mahcu_tpu_ext as mext

    actor_cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        wire_version=7,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_cand_direct=True,
    )
    privq_cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        wire_version=7,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_cand_direct=False,
    )
    rl_cfg = V72RlConfig(
        num_cohorts=2,
        batch_per_cohort=8,
        horizon=16,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=4,
        actor_lr=1.0e-4,
        critic_lr=1.0e-4,
        critic_warmup_gens=0,
        opt_mode="muon",
        alpha_q_start=0.0,
        alpha_q_end=0.50,
        alpha_q_warmup_gens=2,
        use_q_boost=True,
        q_rk4_weight=0.50,
        q_mse_weight=0.50,
        q_huber_delta=0.0,
        adv_fixed_scale=0.50,
        skip_actor_value_head=True,
        cand_target_weight=0.0,
        reading_target_weight=0.0,
        fork_max_count=0,
        fork_ban_rii_dama=False,
        critic_rollout_weight=0.0,
        tv_every_mb=False,
        tv_uniform_train=True,
        tv_critic_slots=8,
        tv_critic_cap=256,
        tv_batch_size=16,
        tv_min_fill=16,
        tv_critic_weight=1.0,
        tv_critic_passes=2,
        tv_p_calib=0.25,
        tv_c_train=0.50,
        privq_factorization_a=True,
        aivat_in_rl=True,
        imag_deal_m=0,
        enable_edm2_ema=False,
        gens=3,
    )
    pool = mext.MahCuTpuPool(
        str(REPO / "mahcu" / "assets"),
        batch_per_cohort=8,
        num_cohorts=2,
        num_threads=2,
        seed=4321,
        privq_factorization_a=True,
        enable_aivat_vr2=True,
        wire_version=7,
    )
    trainer = Hydra3TpuTrainer(actor_cfg, privq_cfg, rl_cfg, pack_steps=2, seed=4321)
    assert trainer._tv_ring is not None
    # Seed 32 verified terminal rows so tv_active=True triggers deterministically on tiny horizon=16 CPU smoke.
    trainer._tv_ring.v_fill = 32
    trainer._tv_ring.v_committed_total = 32
    trainer._tv_ring._v_dirty_count = 32
    trainer._tv_ring.v_rk4[:32, :, 0] = 1.0
    state = make_initial_train_state(
        init_model_params(actor_cfg, seed=20),
        init_model_params(privq_cfg, seed=21),
        actor_cfg,
        privq_cfg,
        opt_mode=rl_cfg.opt_mode,
    )
    tv_gens = 0
    for g in range(1, 4):
        c_before = trainer.critic_opt_steps
        state, m = trainer.run_generation(state, pool, g)
        assert m["nonfinite"] == 0.0
        if m["tv_active"] > 0.0:
            tv_gens += 1
            assert trainer.critic_opt_steps - c_before == 1, (
                f"Expected 1 critic step/gen on TV-only single-pass, got {trainer.critic_opt_steps - c_before}"
            )
    assert tv_gens >= 1


def test_semimdp_gae_skips_lc1_forced_ticks_zero_ood_bias() -> None:
    """Forced lc<=1 post-Riichi ticks must skip OOD V_priv bootstrap and gae_lambda decay."""
    T, B = 10, 2
    u4 = jnp.array([1.0, 0.3, -0.3, -1.0], dtype=jnp.float32)
    actor_seat = jnp.zeros((T, B), dtype=jnp.int32)
    rewards4 = jnp.zeros((T, B, 4), dtype=jnp.float32)
    rewards4 = rewards4.at[8, 0, 0].set(-1.0)
    rewards4 = rewards4.at[8, 1, 0].set(1.0)
    ds4_pts = jnp.zeros((T, B, 4), dtype=jnp.float32)
    term_done = jnp.zeros((T, B), dtype=jnp.bool_).at[8, :].set(True)
    kyoku_done = term_done
    term_rank4 = jnp.zeros((T, B, 4), dtype=jnp.int32)
    boot_rp = jnp.broadcast_to(jnp.full((4, 4), 0.25, dtype=jnp.float32), (B, 4, 4))
    # t=0 is real Riichi choice (lc=2), t=1..7 are forced tsumogiri (lc=1) with massive OOD v_exp=+100,
    # t=8 is terminal step (lc=1 deal-in/ron).
    lc = jnp.ones((T, B), dtype=jnp.int32).at[0, :].set(2)
    v_exp_clean = jnp.zeros((T, B), dtype=jnp.float32).at[0, :].set(0.25)
    v_exp_ood = v_exp_clean.at[1:9, :].set(100.0)
    q_ch = v_exp_ood

    out_clean = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rank4,
        v_exp=v_exp_clean,
        q_chosen=v_exp_clean,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        use_q_boost=False,
        legal_counts=lc,
    )
    out_ood = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rank4,
        v_exp=v_exp_ood,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        use_q_boost=False,
        legal_counts=lc,
    )
    # Exact undiscounted return minus v_0 with 0.0 sensitivity to +100.0 OOD v_exp on lc==1!
    np.testing.assert_allclose(np.asarray(out_ood.adv_td[0]), np.array([-1.25, 0.75]), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(out_ood.adv_td[0]), np.asarray(out_clean.adv_td[0]), atol=1e-6
    )
    assert float(jnp.max(jnp.abs(out_ood.adv_td[1:9]))) == 0.0


def test_pure_vhead_gates_live_vpi_vr_baseline_off() -> None:
    """Pure V_head (use_q_boost=False, alpha_q=0) must never leak Q_priv via live_vpi."""
    cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        wire_version=7,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_cand_direct=True,
    )
    rl_cfg = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=True,
        live_vpi=True,
        skip_actor_value_head=True,
        cand_target_weight=0.0,
        reading_target_weight=0.0,
    )
    p = init_model_params(cfg, seed=77)
    B, K = 4, 32
    tok = jnp.zeros((B, 39, 128), dtype=jnp.bfloat16)
    tok_ext = jnp.zeros((B, 39, 16), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 96), dtype=jnp.uint32)
    el = jnp.zeros((B,), dtype=jnp.int32)
    desc_bk = jnp.zeros((B, K, 16), dtype=jnp.int8)
    cf = jnp.zeros((B, K, 16), dtype=jnp.bfloat16)
    lc = jnp.full((B,), 4, dtype=jnp.int32)
    ch_loc = jnp.zeros((B,), dtype=jnp.int32)
    old_lp = jnp.full((B, K), -1.3862944, dtype=jnp.float32)
    ema_lp = old_lp
    adv_td = jnp.array([0.5, -0.5, 0.25, -0.25], dtype=jnp.float32)
    hero = jnp.ones((B,), dtype=jnp.bool_)
    rk4 = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, :, :], (B, 4, 4))
    hlg = jnp.zeros((B,), dtype=jnp.float32)
    hlg_m = jnp.zeros((B,), dtype=jnp.float32)
    b1 = jnp.zeros((B, 4, 37), dtype=jnp.uint8)
    b2 = jnp.zeros((B, 3, 2), dtype=jnp.uint32)
    q_a = jnp.linspace(-50.0, 50.0, B * K, dtype=jnp.float32).reshape(B, K)
    q_b = -q_a

    def _loss(params, q_priv_in):
        loss, _ = actor_minibatch_loss(
            params,
            cfg,
            rl_cfg,
            tokens_bf16=tok,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk,
            cand_feat_bf16=cf,
            legal_counts=lc,
            chosen_local=ch_loc,
            old_logp=old_lp,
            ema_logp=ema_lp,
            q_priv=q_priv_in,
            adv_td=adv_td,
            hero_mask=hero,
            rank4_soft_tgt=rk4,
            hlgauss_tgt=hlg,
            hlgauss_mask=hlg_m,
            b1_target_u8=b1,
            b2_wait_u64=b2,
            b2_danger_u64=b2,
            alpha_q=jnp.float32(0.0),
            ent_scale=jnp.float32(0.0),
            is_on_policy_ep0=False,
        )
        return loss

    ga = jax.grad(_loss)(p, q_a)
    gb = jax.grad(_loss)(p, q_b)
    max_diff = max(float(jnp.max(jnp.abs(ga[k] - gb[k]))) for k in ga)
    assert max_diff == 0.0, f"Pure V_head leaked Q_priv via live_vpi: max_diff={max_diff}"


if __name__ == "__main__":
    test_fork_ban_rii_dama_default_false()
    print("PASS test_fork_ban_rii_dama_default_false", flush=True)
    test_tv_uniform_train_unbiased_capture()
    print("PASS test_tv_uniform_train_unbiased_capture", flush=True)
    test_cand_target_stop_grad_blocks_scorer_grad()
    print("PASS test_cand_target_stop_grad_blocks_scorer_grad", flush=True)
    test_privq_tv_loss_pure_vhead_zero_q_grad()
    print("PASS test_privq_tv_loss_pure_vhead_zero_q_grad", flush=True)
    test_semimdp_gae_skips_lc1_forced_ticks_zero_ood_bias()
    print("PASS test_semimdp_gae_skips_lc1_forced_ticks_zero_ood_bias", flush=True)
    test_pure_vhead_gates_live_vpi_vr_baseline_off()
    print("PASS test_pure_vhead_gates_live_vpi_vr_baseline_off", flush=True)
    test_terminal_only_critic_and_pure_vhead_smoke_cpu()
    print("PASS test_terminal_only_critic_and_pure_vhead_smoke_cpu", flush=True)
    test_terminal_only_single_pass_skips_empty_mbs_cpu()
    print("PASS test_terminal_only_single_pass_skips_empty_mbs_cpu", flush=True)
    print("ALL 8 ROOT-CAUSE FIX TESTS PASSED!", flush=True)
