"""Local CPU verification for Post-Round-2.5 TPU production features:
1. On-HBM CriticReplayRing push/overwrite/shuffle.
2. Host-RAM TerminalVerifiedRing (S=4 pending/lane, relative-seat terminal rank rotation, uniform mirror).
3. privq_tv_loss & privq_fork_pair_loss forward + backward gradients + sign_acc/gap_slope calibration.
4. Full Hydra3TpuTrainer end-to-end run with ALL 4 features ON (Replay + Frozen League + G1-TV + CRN Forks).
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.eval_tpu import evaluate_h2h_tpu
from hydra3_tpu.rl_loss import privq_fork_pair_loss, privq_tv_loss
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import CriticReplayRing, TerminalVerifiedRing
from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state


def test_tv_ring_and_replay_ring() -> None:
    u4 = np.asarray(payoff_vector("arena"), dtype=np.float32)
    ring = TerminalVerifiedRing(
        2, 4, u4, slots_per_lane=4, capacity=64, unif_eval_cap=32, seed=42, p_calib=1.0, c_tv=1.0
    )
    Bc = 4
    tok_p = np.zeros((Bc, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
    priv_e = np.zeros((Bc, 39, 16), dtype=np.uint16)
    ev = np.zeros((Bc, 72), dtype=np.uint32)
    el = np.ones((Bc,), dtype=np.int32)
    ch_d = np.zeros((Bc, 16), dtype=np.int8)
    seats = np.array([0, 1, 2, 3], dtype=np.int32)
    lcs = np.array([5, 5, 5, 5], dtype=np.int32)
    call_opp = np.array([0, 1, 0, 1], dtype=np.uint8)
    riichi_opp = np.array([1, 0, 1, 0], dtype=np.uint8)

    for _ in range(6):
        ring.capture_step(0, tok_p, priv_e, ev, el, ch_d, seats, lcs, call_opp, riichi_opp)

    # Terminate lane 1 (training lane, actor_seat=1) -> enters v_* ONLY (never u_*)!
    td = np.array([False, True, False, False], dtype=np.bool_)
    rk4 = np.zeros((Bc, 4), dtype=np.int32)
    rk4[1] = [3, 0, 2, 1]  # abs seat 0->rank3, seat 1->rank0, seat 2->rank2, seat 3->rank1
    n_comm = ring.commit_terminals(0, td, rk4)
    assert n_comm == 6 and ring.v_fill == 6 and ring.u_fill == 0, (
        f"Training lane leaked into heldout u_*: v={ring.v_fill} u={ring.u_fill}"
    )
    assert abs(float(ring.v_ret[0]) - float(u4[0])) < 1e-6
    # Verify relative seat rotation for seat=1: rel 0=abs1(rk0), rel 1=abs2(rk2), rel 2=abs3(rk1), rel 3=abs0(rk3)
    expected = np.zeros((4, 4), dtype=np.float32)
    expected[0, 0] = 1.0
    expected[1, 2] = 1.0
    expected[2, 1] = 1.0
    expected[3, 3] = 1.0
    assert np.allclose(ring.v_rk4[0], expected), f"Relative seat rotation mismatch: {ring.v_rk4[0]}"
    assert not np.any(ring.p_valid[1]), "Pending slots must clear on terminal commit!"

    # Terminate lane 0 (held-out calibration lane, (0 & 7)==0) -> enters u_* ONLY (never v_*)!
    td0 = np.array([True, False, False, False], dtype=np.bool_)
    rk4_0 = np.zeros((Bc, 4), dtype=np.int32)
    rk4_0[0] = [1, 3, 0, 2]  # actor_seat=0 -> rank 1
    n_comm0 = ring.commit_terminals(0, td0, rk4_0)
    assert n_comm0 == 6 and ring.v_fill == 6 and ring.u_fill == 6, (
        f"Held-out lane leaked into train v_*: v={ring.v_fill} u={ring.u_fill}"
    )
    assert abs(float(ring.u_ret[0]) - float(u4[1])) < 1e-6
    assert not np.any(ring.p_valid[0]), "Held-out pending slots must clear on terminal commit!"

    # Replay ring wrap-around & sampling
    rr = CriticReplayRing(max_gens=2, groups_per_gen=2)
    for g in range(3):
        rr.push_generation([g * 10, g * 10 + 1])  # type: ignore[list-item]
    assert rr.num_gens == 2
    samp = rr.sample_shuffled_groups(4, seed=7)
    assert sorted(samp) == [10, 11, 20, 21]  # type: ignore[type-var]
    print(
        "[PASS] TerminalVerifiedRing (relative-seat rotation + uniform mirror) & CriticReplayRing"
    )


def test_tv_and_fork_losses() -> None:
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    rl_cfg = V72RlConfig()
    qp = init_model_params(cfg, seed=55)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    rng = np.random.default_rng(19)
    B = 4
    tok_priv = jnp.asarray(
        rng.normal(0, 0.2, (B, 39, PRIV_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.zeros((B,), dtype=jnp.int32)
    d_ch = np.full((B, 16), -1, dtype=np.int8)
    d_alt = np.full((B, 16), -1, dtype=np.int8)
    d_ch[:, 1] = 1
    d_ch[:, 3] = np.arange(B, dtype=np.int8)
    d_alt[:, 1] = 1
    d_alt[:, 3] = np.arange(B, dtype=np.int8) + 5
    ret = jnp.asarray([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
    rk4 = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4))

    (l_tv, _a_tv), g_tv = jax.value_and_grad(
        lambda p: privq_tv_loss(
            p,
            cfg,
            rl_cfg,
            tokens_priv_bf16=tok_priv,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=jnp.asarray(d_ch),
            term_returns=ret,
            term_rank4_onehot=rk4,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    assert np.isfinite(float(l_tv))
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in g_tv.values())

    dg = jnp.asarray([0.5, -0.4, 0.2, -0.8], dtype=jnp.float32)
    vp = jnp.ones((B,), dtype=jnp.bool_)
    um = jnp.array([True, True, False, False], dtype=jnp.bool_)
    (l_fk, a_fk), g_fk = jax.value_and_grad(
        lambda p: privq_fork_pair_loss(
            p,
            cfg,
            rl_cfg,
            tokens_priv_bf16=tok_priv,
            events_u32=ev,
            event_lens=el,
            desc_ch_i8=jnp.asarray(d_ch),
            desc_alt_i8=jnp.asarray(d_alt),
            dg_target=dg,
            valid_pair=vp,
            unif_mask=um,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    assert np.isfinite(float(l_fk)) and float(a_fk["fork_valid_n"]) == 4.0
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in g_fk.values())
    print(
        f"[PASS] privq_tv_loss ({float(l_tv):.3f}) & privq_fork_pair_loss ({float(l_fk):.3f}) finite grads"
    )


class _MockMahCuPool:
    """Minimal deterministic mock matching _mahcu_tpu_ext views for CPU trainer integration test."""

    def __init__(self, batch: int = 8, num_cohorts: int = 3, tc_mult: int = 16) -> None:
        self.batch_per_cohort = batch
        self.num_cohorts = num_cohorts
        self.M = batch * tc_mult
        self._step = [0] * num_cohorts
        self._views = [self._make_view(c) for c in range(num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B, M = self.batch_per_cohort, self.M
        rng = np.random.default_rng(100 + c * 17 + self._step[c])
        lcs = np.full((B,), 4, dtype=np.int32)
        offs = np.arange(B, dtype=np.int32) * 4
        gid = np.full((M,), B, dtype=np.int32)
        desc = np.full((M, 16), -1, dtype=np.int8)
        aids = np.zeros((M,), dtype=np.uint8)
        for b in range(B):
            for k in range(4):
                idx = b * 4 + k
                gid[idx] = b
                desc[idx, 1] = 1
                desc[idx, 3] = k
                aids[idx] = k
        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0:4] = 1
        term = np.zeros((B,), dtype=np.uint8)
        if self._step[c] > 0 and (self._step[c] % 2 == 0):
            term[:] = 1
        rk4 = np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1))
        return {
            "tok_pub_u16": rng.integers(
                0x3C00, 0x3E00, size=(B, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16
            ),
            "priv_extra_u16": rng.integers(0x3C00, 0x3E00, size=(B, 39, 16), dtype=np.uint16),
            "events_u32": np.zeros((B, 72), dtype=np.uint32),
            "event_lens": np.ones((B,), dtype=np.int32),
            "desc_compact": desc,
            "cand_game_id": gid,
            "cand_action_id": aids,
            "cand_offsets": offs,
            "legal_counts": lcs,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": (np.arange(B, dtype=np.int32) + self._step[c]) & 3,
            "prev_actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": term,
            "kyoku_done": term,
            "term_rank4": rk4,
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

    def reset_cohort(self, c: int, encode_priv: bool = True) -> None:
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def reset_eval_quads(self, c: int, seed: int, qoff: int, encode_priv: bool = False) -> None:
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def step_and_encode(
        self, c: int, acts: np.ndarray, encode_priv: bool = True, auto_reset: bool = True
    ) -> int:
        self._step[c] += 1
        self._views[c] = self._make_view(c)
        return self.batch_per_cohort * 4

    def encode_priv_only(self, c: int) -> None:
        pass

    def save_fork_snaps(self, src_c: int, src_idx: np.ndarray, dst_off: int) -> None:
        pass

    def materialize_crn_forks(
        self, dst_c: int, num_pairs: int, pair_seed: int, encode_priv: bool = True
    ) -> None:
        self._step[dst_c] = 0
        self._views[dst_c] = self._make_view(dst_c)

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]


def test_end_to_end_all_features_and_eval() -> None:
    actor_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    privq_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=2,
        num_minibatches=2,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=16,
        tv_min_fill=16,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
        tv_p_calib=1.0,
        tv_c_train=1.0,
    )
    ap = init_model_params(actor_cfg, seed=11)
    qp = init_model_params(privq_cfg, seed=22)
    opp = jax.tree.map(jnp.copy, ap)
    pool = _MockMahCuPool(batch=8, num_cohorts=3)
    state = make_initial_train_state(ap, qp, actor_cfg, privq_cfg, seed=33)
    trainer = Hydra3TpuTrainer(actor_cfg, privq_cfg, rl_cfg, pack_steps=2, seed=44)

    m: dict[str, float] = {}
    for g in range(1, 4):
        state, m = trainer.run_generation(state, pool, gen=g, league_opp=opp)
        assert m["nonfinite"] == 0.0
        assert m["ep0_init_kl"] < 1e-5, f"ep0_init_kl non-zero: {m['ep0_init_kl']}"
        assert m["fork_valid_n"] == 4.0
        assert m["tv_ring_fill"] > 0
        for req_k in (
            "dual_clip_frac",
            "ratio_dev_mean",
            "actor_grad_norm_a",
            "actor_grad_norm_b",
            "critic_grad_norm_a",
            "critic_grad_norm_b",
            "sweep_gae_ms",
            "hanchans_total",
            "kyokus_total",
            "fork_unif_valid",
            "fork_strat_valid",
            "strat_fork_sign_acc",
        ):
            assert req_k in m and np.isfinite(m[req_k]), f"Missing/nonfinite telemetry key: {req_k}"

    assert m["replay_gens_fill"] == 2.0
    assert m["actor_opt_steps"] == 6.0  # 3 gens x 1 ppo_epoch x 2 mb
    # Independent critic_epochs=2: gen 1: 4 on-policy; gen 2 & 3: 4 on-policy + 1 replay = 4 + 5 + 5 = 14!
    assert m["critic_opt_steps"] == 14.0, (
        f"Expected 14 critic_opt_steps, got {m['critic_opt_steps']}"
    )
    assert m["tv_opt_steps"] > 0.0 and m["tv_active"] == 1.0, (
        f"Expected active TV grads, got steps={m['tv_opt_steps']}"
    )
    assert m["tv_heldout_fill"] > 0.0, (
        f"Expected non-zero heldout calibration ring, got {m['tv_heldout_fill']}"
    )

    # Verify duplicate-deal bidirectional evaluator
    ev = evaluate_h2h_tpu(
        state.actor_ema, opp, actor_cfg, pool, cohort=2, eval_seed=81000, num_quads_per_dir=2
    )
    assert ev["games"] == 16 and np.isfinite(ev["arena_pl120"])

    # Verify compacted 1/4 frozen league (Bc=64, BOTH fits=True AND fits=False fallback!) is BIT-EXACT to full eval!
    pool64 = _MockMahCuPool(batch=64, num_cohorts=2)
    rl64 = V72RlConfig(
        batch_per_cohort=64, num_cohorts=2, horizon=4, num_minibatches=2, frozen_league_frac=0.25
    )
    tr64 = Hydra3TpuTrainer(actor_cfg, privq_cfg, rl64, pack_steps=2, seed=88)
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.rl_loss import sample_gumbel_actions_dense_bk
    from hydra3_tpu.trainer import _put_packet, _views_to_packet_np

    pkt64 = _put_packet(_views_to_packet_np(pool64.views(0)), tr64.device)
    opp2 = init_model_params(actor_cfg, seed=99)
    rk = jax.random.key(1234)

    @jax.jit
    def _full_league_ref(ap_, opp_, pkt_, rk_):
        ao = forward_model(
            ap_,
            actor_cfg,
            pkt_.tok_pub_bf16,
            events_u32=pkt_.events_u32,
            event_lens=pkt_.event_lens,
            desc_i8=pkt_.desc_compact,
            cand_game_id=pkt_.cand_game_id,
            cand_offsets=pkt_.cand_offsets,
            legal_counts=pkt_.legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        oo = forward_model(
            opp_,
            actor_cfg,
            pkt_.tok_pub_bf16,
            events_u32=pkt_.events_u32,
            event_lens=pkt_.event_lens,
            desc_i8=pkt_.desc_compact,
            cand_game_id=pkt_.cand_game_id,
            cand_offsets=pkt_.cand_offsets,
            legal_counts=pkt_.legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        isf = pkt_.actor_seat == 0
        eff = jnp.where(isf[:, None], oo.action_logits, ao.action_logits)
        return sample_gumbel_actions_dense_bk(rk_, eff, pkt_.cand_offsets, pkt_.legal_counts)

    frozen_m64 = jnp.zeros((64, 4), dtype=jnp.bool_).at[:, 0].set(True)
    for seat_override, label in (
        (None, "fits=True (16/64)"),
        (jnp.zeros((64,), dtype=jnp.int32), "fits=False fallback (64/64)"),
    ):
        pkt_test = pkt64._replace(actor_seat=seat_override) if seat_override is not None else pkt64
        ch_l, ch_f, lp_c, _hm_c = tr64._rollout_step_league(ap, opp2, pkt_test, rk, frozen_m64)
        ch_lr, ch_fr, lp_r, _ = _full_league_ref(ap, opp2, pkt_test, rk)
        max_lp_diff = float(jnp.max(jnp.abs(lp_c - lp_r)))
        assert (
            max_lp_diff == 0.0 and bool(jnp.all(ch_l == ch_lr)) and bool(jnp.all(ch_f == ch_fr))
        ), f"Compacted league mismatch ({label}): lp_diff={max_lp_diff}"

    # Verify compacted eval_tpu at B=64
    ev64 = evaluate_h2h_tpu(
        state.actor_ema, opp2, actor_cfg, pool64, cohort=1, eval_seed=81000, num_quads_per_dir=16
    )
    assert ev64["games"] == 128 and np.isfinite(ev64["arena_pl120"])

    print(
        f"[PASS] End-to-end 3-gen trainer (Replay+CompactedLeague+G1-TV+CRN-Forks) + Compacted H2H Eval: "
        f"ep0_kl={m['ep0_init_kl']:.2e}, tv_fill={int(m['tv_ring_fill'])}, "
        f"c_steps={int(m['critic_opt_steps'])}, eval_games={ev['games']}/{ev64['games']}"
    )


if __name__ == "__main__":
    test_tv_ring_and_replay_ring()
    test_tv_and_fork_losses()
    test_end_to_end_all_features_and_eval()
    print("ALL HYDRA3_TPU PRODUCTION FEATURE TESTS PASSED!")
