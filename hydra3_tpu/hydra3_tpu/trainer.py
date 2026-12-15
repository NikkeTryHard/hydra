"""High-throughput Hydra3 v7.2 TPU Pure Zero-RL Trainer (Full Post-Round-2.5 Feature Parity).

Architecture:
- 2-cohort ping-pong host C++23 MahCuTpuPool (_mahcu_tpu_ext, 637k dec/s on Genoa)
  overlapped with async jax.device_put and TPU Actor rollout inference (0.0% starvation).
- Full Post-Round-2.5 Pure Zero-RL stack:
  1. Mixed-self frozen league (1/4 frozen seat rotating across winds with exact Commit-A
     executed-action, behavior logp, and hero_mask bookkeeping).
  2. On-HBM shuffled Critic Replay Ring (4-8 gens resident in TPU v6e 31.25 GiB HBM,
     zero PCIe transfer, Fisher-Yates shuffled microbatches).
  3. Co-accumulated G1-TV Delayed Terminal-Verified Critic Ring (Commit-D.1 + E: S=4
     pending snapshots/lane, exact ground-truth terminal ranks, co-accumulated before
     MuonV72 + read-only EMA uniform held-out evaluation).
  4. Rollout-wide cross-kyoku CRN Counterfactual Forks (Commit-B + E: 256 pairs across
     8 shuffled rollout waves, identical continuation wall seed across kyoku transitions,
     25% uniform calibration / 75% strategic priority, co-accumulated before MuonV72).
  5. Complete ClearML-ready combat style, ep0_init_kl, true per-update MAX grad norm,
     and nonfinite telemetry.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, NamedTuple

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np

from .config import (
    SCORE_UNIT_PTS,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from .model import ParamsDict, forward_model
from .optim import (
    OptState,
    generation_schedule,
    init_opt_state,
    optimizer_step,
    update_ema,
)
from .rl_loss import (
    actor_minibatch_loss,
    compute_semimdp_gae,
    privq_fork_pair_loss,
    privq_minibatch_loss,
    privq_tv_loss,
    sample_gumbel_actions_dense_bk,
)
from .tpu_buffers import (
    CriticReplayGroup,
    CriticReplayRing,
    TerminalVerifiedRing,
)


class CohortPacket(NamedTuple):
    """Single-tick cohort inputs transferred to TPU HBM (compact Arch-1B wire)."""

    tok_pub_bf16: jax.Array       # [Bc, 39, 96] bf16
    priv_extra_bf16: jax.Array    # [Bc, 39, 8] bf16
    events_u32: jax.Array         # [Bc, 72] u32
    event_lens: jax.Array         # [Bc] i32
    desc_compact: jax.Array       # [M, 16] i8
    cand_game_id: jax.Array       # [M] i32
    cand_offsets: jax.Array       # [Bc] i32
    legal_counts: jax.Array       # [Bc] u8/i32
    b1_cd1_u8: jax.Array          # [Bc, 4, 37] u8
    b2_wait_u32: jax.Array        # [Bc, 3, 2] u32
    b2_danger_u32: jax.Array      # [Bc, 3, 2] u32
    actor_seat: jax.Array         # [Bc] i32


class StepOutcome(NamedTuple):
    """Post-step transition outcomes recorded for Semi-MDP GAE."""

    term_done: jax.Array          # [Bc] bool
    kyoku_done: jax.Array         # [Bc] bool
    term_rank4: jax.Array         # [Bc, 4] i32
    ds4_pts: jax.Array            # [Bc, 4] f32


class TrainState(NamedTuple):
    actor: ParamsDict
    actor_ema: ParamsDict
    actor_opt: OptState
    privq: ParamsDict
    privq_ema: ParamsDict
    privq_opt: OptState
    rng_key: jax.Array


def make_initial_train_state(
    actor_params: ParamsDict,
    privq_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    seed: int = 2026,
) -> TrainState:
    return TrainState(
        actor=jax.tree.map(jnp.copy, actor_params),
        actor_ema=jax.tree.map(jnp.copy, actor_params),
        actor_opt=init_opt_state(actor_params, actor_cfg),
        privq=jax.tree.map(jnp.copy, privq_params),
        privq_ema=jax.tree.map(jnp.copy, privq_params),
        privq_opt=init_opt_state(privq_params, privq_cfg),
        rng_key=jax.random.key(seed),
    )


def _views_to_packet_np(v: dict[str, Any]) -> tuple[np.ndarray, ...]:
    return (
        v["tok_pub_u16"].copy(),
        v["priv_extra_u16"].copy(),
        v["events_u32"].copy(),
        v["event_lens"].astype(np.int32, copy=True),
        v["desc_compact"].copy(),
        v["cand_game_id"].copy(),
        v["cand_offsets"].astype(np.int32, copy=True),
        v["legal_counts"].copy(),
        v["b1_cd1_u8"].copy(),
        v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2).copy(),
        v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2).copy(),
        v["actor_seat"].astype(np.int32, copy=True),
    )


def _put_packet(np_pkt: tuple[np.ndarray, ...], device: jax.Device) -> CohortPacket:
    d = jax.device_put(np_pkt, device)
    return CohortPacket(
        tok_pub_bf16=jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
        priv_extra_bf16=jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
        events_u32=d[2],
        event_lens=d[3],
        desc_compact=d[4],
        cand_game_id=d[5],
        cand_offsets=d[6],
        legal_counts=d[7],
        b1_cd1_u8=d[8],
        b2_wait_u32=d[9],
        b2_danger_u32=d[10],
        actor_seat=d[11],
    )


def _pack_k_packets(
    pkt_k: CohortPacket,      # leading [K, Bc, ...] or [K, M, ...]
    ch_flat_k: jax.Array,     # [K, Bc] i32
    Bc: int,
) -> tuple[CohortPacket, jax.Array]:
    K = ch_flat_k.shape[0]
    M = pkt_k.desc_compact.shape[1]
    k_ar = jnp.arange(K, dtype=jnp.int32)

    gid_k = pkt_k.cand_game_id.astype(jnp.int32)
    gid_packed = jnp.where(gid_k < Bc, gid_k + k_ar[:, None] * Bc, K * Bc).reshape(K * M)
    offs_packed = (pkt_k.cand_offsets.astype(jnp.int32) + k_ar[:, None] * M).reshape(K * Bc)
    ch_packed = (ch_flat_k.astype(jnp.int32) + k_ar[:, None] * M).reshape(K * Bc)

    packed = CohortPacket(
        tok_pub_bf16=pkt_k.tok_pub_bf16.reshape(K * Bc, 39, 96),
        priv_extra_bf16=pkt_k.priv_extra_bf16.reshape(K * Bc, 39, 8),
        events_u32=pkt_k.events_u32.reshape(K * Bc, 72),
        event_lens=pkt_k.event_lens.reshape(K * Bc),
        desc_compact=pkt_k.desc_compact.reshape(K * M, 16),
        cand_game_id=gid_packed,
        cand_offsets=offs_packed,
        legal_counts=pkt_k.legal_counts.reshape(K * Bc),
        b1_cd1_u8=pkt_k.b1_cd1_u8.reshape(K * Bc, 4, 37),
        b2_wait_u32=pkt_k.b2_wait_u32.reshape(K * Bc, 3, 2),
        b2_danger_u32=pkt_k.b2_danger_u32.reshape(K * Bc, 3, 2),
        actor_seat=pkt_k.actor_seat.reshape(K * Bc),
    )
    return packed, ch_packed


class Hydra3TpuTrainer:
    """Ping-pong TPU v6e Pure Zero-RL Trainer with Replay, Frozen League, G1-TV, & CRN Forks."""

    def __init__(
        self,
        actor_cfg: V72ModelConfig,
        privq_cfg: V72ModelConfig,
        rl_cfg: V72RlConfig,
        *,
        pack_steps: int = 4,
        kernel_ops: dict[str, Any] | None = None,
        rollout_kernel_ops: dict[str, Any] | None = None,
        device: jax.Device | None = None,
        seed: int = 2026,
    ) -> None:
        self.actor_cfg = actor_cfg
        self.privq_cfg = privq_cfg
        self.rl_cfg = rl_cfg
        self.pack_steps = pack_steps
        self.kernel_ops = kernel_ops or {}
        self.rollout_kernel_ops = rollout_kernel_ops if rollout_kernel_ops is not None else self.kernel_ops
        self.device = device or jax.devices()[0]
        self.seed = int(seed)
        self.u4_np = np.asarray(payoff_vector(rl_cfg.utility_mode, rl_cfg.lambda_4th), dtype=np.float32)
        self.u4 = jnp.asarray(self.u4_np, dtype=jnp.float32)

        n_steps = rl_cfg.num_cohorts * rl_cfg.horizon
        steps_per_mb = n_steps // rl_cfg.num_minibatches
        assert steps_per_mb % pack_steps == 0
        n_grp_total = n_steps // pack_steps

        self.actor_opt_steps = 0
        self.critic_opt_steps = 0
        self.tv_opt_steps = 0
        self.total_fork_pairs = 0
        self.total_decisions = 0
        self.hanchans_total = 0
        self.kyokus_total = 0
        self._win_gen_ms: deque[float] = deque(maxlen=20)
        self._win_agn: deque[float] = deque(maxlen=20)
        self._win_cgn: deque[float] = deque(maxlen=20)
        self._win_clip: deque[float] = deque(maxlen=20)
        self._replay_ring = CriticReplayRing(rl_cfg.critic_replay_gens, n_grp_total)
        self._tv_ring: TerminalVerifiedRing | None = (
            TerminalVerifiedRing(
                rl_cfg.num_cohorts,
                rl_cfg.batch_per_cohort,
                self.u4_np,
                slots_per_lane=rl_cfg.tv_critic_slots,
                capacity=rl_cfg.tv_critic_cap,
                seed=self.seed + 77,
            )
            if rl_cfg.tv_critic_slots > 0
            else None
        )
        self._compile_fns()

    def _with_actor_ro(self, params: ParamsDict) -> ParamsDict:
        if self._pack_actor_ro is not None:
            return {**params, "_stacked_rollout_w": self._pack_actor_ro(params)}
        return params

    def _with_privq_ro(self, params: ParamsDict) -> ParamsDict:
        if self._pack_privq_ro is not None:
            return {**params, "_stacked_rollout_w": self._pack_privq_ro(params)}
        return params

    def _compile_fns(self) -> None:
        actor_cfg = self.actor_cfg
        privq_cfg = self.privq_cfg
        rl_cfg = self.rl_cfg
        u4 = self.u4
        kops = self.kernel_ops
        rkops = self.rollout_kernel_ops
        Bc = rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_steps = rl_cfg.num_cohorts * rl_cfg.horizon
        steps_per_mb = n_steps // rl_cfg.num_minibatches
        n_grp_mb = steps_per_mb // K
        inv_ngrp = jnp.float32(1.0 / float(n_grp_mb))

        # Pre-stacked 6-layer rollout weight packers (eliminates 192x/gen 26.1 MiB weight stacking!)
        mega = rkops.get("rollout_mega_6l")
        can_pack_a = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and actor_cfg.depth == 6
            and actor_cfg.rec_loops == 1
            and actor_cfg.enable_attn_res
            and actor_cfg.enable_graph_bias
        )
        can_pack_q = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and privq_cfg.depth == 6
            and privq_cfg.rec_loops == 1
            and privq_cfg.enable_attn_res
            and privq_cfg.enable_graph_bias
        )
        self._pack_actor_ro = jax.jit(lambda p: mega.pack_weights(p, actor_cfg)) if can_pack_a else None
        self._pack_privq_ro = jax.jit(lambda p: mega.pack_weights(p, privq_cfg)) if can_pack_q else None

        use_compact_league = Bc >= 64
        B_hero = min(Bc, ((int(math.ceil(Bc * 0.85)) + 11) // 12) * 12) if use_compact_league else Bc
        B_opp = min(Bc, ((int(math.ceil(Bc * 0.375)) + 11) // 12) * 12) if use_compact_league else Bc

        @jax.jit
        def pack_group_fn(
            pkts_tuple: tuple[CohortPacket, ...],
            ch_tuple: tuple[jax.Array, ...],
            old_tuple: tuple[jax.Array, ...],
            hero_tuple: tuple[jax.Array, ...],
        ) -> tuple[CohortPacket, jax.Array, jax.Array, jax.Array]:
            pkt_k = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *pkts_tuple)
            ch_k = jnp.stack(ch_tuple, axis=0)
            old_k = jnp.stack(old_tuple, axis=0)      # [K, Bc, 32]
            hero_k = jnp.stack(hero_tuple, axis=0)
            pkt_m, ch_m = _pack_k_packets(pkt_k, ch_k, Bc)
            return pkt_m, ch_m, old_k.reshape(B_micro, 32), hero_k.reshape(B_micro)

        @jax.jit
        def make_critic_group_fn(
            pkt_m: CohortPacket,
            ch_m: jax.Array,
            ret_k: jax.Array,
            rk4_k: jax.Array,
            hlg_k: jax.Array,
            hlgm_k: jax.Array,
        ) -> CriticReplayGroup:
            return CriticReplayGroup(
                tok_pub_bf16=pkt_m.tok_pub_bf16,
                priv_extra_bf16=pkt_m.priv_extra_bf16,
                events_u32=pkt_m.events_u32,
                event_lens=pkt_m.event_lens,
                chosen_desc_i8=pkt_m.desc_compact[ch_m],
                returns=ret_k.reshape(B_micro),
                rank4_soft_tgt=rk4_k.reshape(B_micro, 4, 4),
                hlgauss_tgt=hlg_k.reshape(B_micro),
                hlgauss_mask=hlgm_k.reshape(B_micro),
            )

        @jax.jit
        def rollout_step_fn(
            actor_params: ParamsDict,
            pkt: CohortPacket,
            rng_key: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            out = forward_model(
                actor_params,
                actor_cfg,
                pkt.tok_pub_bf16,
                events_u32=pkt.events_u32,
                event_lens=pkt.event_lens,
                desc_i8=pkt.desc_compact,
                cand_game_id=pkt.cand_game_id,
                cand_offsets=pkt.cand_offsets,
                legal_counts=pkt.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            ch_local, ch_flat, old_logp_bk, _ = sample_gumbel_actions_dense_bk(
                rng_key, out.action_logits, pkt.cand_offsets, pkt.legal_counts
            )
            hero_all = jnp.ones((Bc,), dtype=jnp.bool_)
            return ch_local, ch_flat, old_logp_bk, hero_all

        @jax.jit
        def rollout_step_league_fn(
            actor_params: ParamsDict,
            opp_params: ParamsDict,
            pkt: CohortPacket,
            rng_key: jax.Array,
            frozen_seat_mask: jax.Array,  # [Bc, 4] bool (per-game independent opponent sampling, CUDA parity)
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            """Commit-A + P0.2 per-game independent frozen-opponent rollout with static-shape compaction."""
            is_frozen_b = frozen_seat_mask[jnp.arange(Bc, dtype=jnp.int32), pkt.actor_seat]

            def _full_eval(_):
                act_o = forward_model(
                    actor_params, actor_cfg, pkt.tok_pub_bf16,
                    events_u32=pkt.events_u32, event_lens=pkt.event_lens,
                    desc_i8=pkt.desc_compact, cand_game_id=pkt.cand_game_id,
                    cand_offsets=pkt.cand_offsets, legal_counts=pkt.legal_counts,
                    return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
                )
                opp_o = forward_model(
                    opp_params, actor_cfg, pkt.tok_pub_bf16,
                    events_u32=pkt.events_u32, event_lens=pkt.event_lens,
                    desc_i8=pkt.desc_compact, cand_game_id=pkt.cand_game_id,
                    cand_offsets=pkt.cand_offsets, legal_counts=pkt.legal_counts,
                    return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
                )
                return jnp.where(is_frozen_b[:, None], opp_o.action_logits, act_o.action_logits)

            if use_compact_league:
                n_opp = jnp.sum(is_frozen_b.astype(jnp.int32))
                n_hero = Bc - n_opp
                fits = (n_hero <= B_hero) & (n_opp <= B_opp)

                def _compact_eval(_):
                    idx_h = jnp.argsort(is_frozen_b.astype(jnp.int32))[:B_hero]
                    idx_o = jnp.argsort((~is_frozen_b).astype(jnp.int32))[:B_opp]
                    h_sub = forward_model(
                        actor_params, actor_cfg, pkt.tok_pub_bf16[idx_h],
                        events_u32=pkt.events_u32[idx_h], event_lens=pkt.event_lens[idx_h],
                        desc_i8=pkt.desc_compact, cand_game_id=pkt.cand_game_id,
                        cand_offsets=pkt.cand_offsets[idx_h], legal_counts=pkt.legal_counts[idx_h],
                        return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
                    ).action_logits
                    o_sub = forward_model(
                        opp_params, actor_cfg, pkt.tok_pub_bf16[idx_o],
                        events_u32=pkt.events_u32[idx_o], event_lens=pkt.event_lens[idx_o],
                        desc_i8=pkt.desc_compact, cand_game_id=pkt.cand_game_id,
                        cand_offsets=pkt.cand_offsets[idx_o], legal_counts=pkt.legal_counts[idx_o],
                        return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
                    ).action_logits
                    l_h = jnp.zeros((Bc, 32), dtype=jnp.float32).at[idx_h].set(h_sub)
                    l_o = jnp.zeros((Bc, 32), dtype=jnp.float32).at[idx_o].set(o_sub)
                    return jnp.where(is_frozen_b[:, None], l_o, l_h)

                eff_logits_bk = lax.cond(fits, _compact_eval, _full_eval, None)
            else:
                eff_logits_bk = _full_eval(None)

            ch_local, ch_flat, beh_logp_bk, _ = sample_gumbel_actions_dense_bk(
                rng_key, eff_logits_bk, pkt.cand_offsets, pkt.legal_counts
            )
            return ch_local, ch_flat, beh_logp_bk, ~is_frozen_b

        @jax.jit
        def sweep_group_fn(
            actor_ema: ParamsDict,
            privq_ema: ParamsDict,
            pkt_m: CohortPacket,
            ch_m: jax.Array,
            old_m: jax.Array,  # [B_micro, 32] f32
        ):
            """Zero-SparseCore dense [B_micro, 32] Dual-EMA Sweep + Split-Stem PrivQ."""
            a_out = forward_model(
                actor_ema,
                actor_cfg,
                pkt_m.tok_pub_bf16,
                events_u32=pkt_m.events_u32,
                event_lens=pkt_m.event_lens,
                desc_i8=pkt_m.desc_compact,
                cand_game_id=pkt_m.cand_game_id,
                cand_offsets=pkt_m.cand_offsets,
                legal_counts=pkt_m.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < pkt_m.legal_counts.astype(jnp.int32)[:, None]
            ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
            ema_lp_bk = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)

            q_out = forward_model(
                privq_ema,
                privq_cfg,
                pkt_m.tok_pub_bf16,
                tokens_priv_extra_bf16=pkt_m.priv_extra_bf16,
                events_u32=pkt_m.events_u32,
                event_lens=pkt_m.event_lens,
                desc_i8=pkt_m.desc_compact,
                cand_game_id=pkt_m.cand_game_id,
                cand_offsets=pkt_m.cand_offsets,
                legal_counts=pkt_m.legal_counts,
                return_dense_bk=True,
                u4=u4,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            q_priv_bk = q_out.action_logits  # [B_micro, 32] f32
            p_old_bk = jnp.where(valid_bk, jnp.exp(old_m), 0.0)
            z_old = jnp.sum(p_old_bk, axis=-1)
            v_num = jnp.sum(p_old_bk * q_priv_bk, axis=-1)
            v_exp_m = jnp.where(z_old > 1.0e-7, v_num / jnp.maximum(z_old, 1.0e-30), v_num)
            ch_local_m = jnp.clip(ch_m.astype(jnp.int32) - pkt_m.cand_offsets.astype(jnp.int32), 0, 31)
            q_ch_m = q_priv_bk[jnp.arange(B_micro, dtype=jnp.int32), ch_local_m]
            return ema_lp_bk, q_priv_bk, v_exp_m.reshape(K, Bc), q_ch_m.reshape(K, Bc)

        @jax.jit
        def boot_and_gae_fn(
            privq_ema: ParamsDict,
            actor_seat_ns: jax.Array,
            outcomes_tb: StepOutcome,
            v_exp_all: jax.Array,
            q_ch_all: jax.Array,
            boot_tok_pub: jax.Array,
            boot_priv_ex: jax.Array,
            boot_events: jax.Array,
            boot_lens: jax.Array,
            boot_seat: jax.Array,
        ):
            num_cohorts = rl_cfg.num_cohorts
            T = rl_cfg.horizon
            B_tot = num_cohorts * Bc

            out_b = forward_model(
                privq_ema,
                privq_cfg,
                boot_tok_pub.reshape(B_tot, 39, 96),
                tokens_priv_extra_bf16=boot_priv_ex.reshape(B_tot, 39, 8),
                events_u32=boot_events.reshape(B_tot, 72),
                event_lens=boot_lens.reshape(B_tot),
                skip_value_head=False,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            rp_rel = jax.nn.softmax(out_b.rank4_logits, axis=-1)
            st_flat = boot_seat.reshape(B_tot)
            abs_seats = jnp.arange(4, dtype=jnp.int32)[None, :]
            rel_for_abs = (abs_seats - st_flat[:, None]) & 3
            boot_rp_tot = rp_rel[jnp.arange(B_tot, dtype=jnp.int32)[:, None], rel_for_abs]

            def _merge_c(x):
                x = jnp.swapaxes(x, 0, 1)
                return x.reshape((T, B_tot) + x.shape[3:])

            actor_seat_tb = _merge_c(actor_seat_ns.reshape(num_cohorts, T, Bc))
            term_done_tb = _merge_c(outcomes_tb.term_done.reshape(num_cohorts, T, Bc))
            kyoku_done_tb = _merge_c(outcomes_tb.kyoku_done.reshape(num_cohorts, T, Bc))
            term_rk4_tb = _merge_c(outcomes_tb.term_rank4.reshape(num_cohorts, T, Bc, 4))
            ds4_tb = _merge_c(outcomes_tb.ds4_pts.reshape(num_cohorts, T, Bc, 4))
            v_exp_tb = _merge_c(v_exp_all.reshape(num_cohorts, T, Bc))
            q_ch_tb = _merge_c(q_ch_all.reshape(num_cohorts, T, Bc))

            term_u = u4[jnp.clip(term_rk4_tb, 0, 3)]
            nonterm_r = (
                rl_cfg.score_shaping_weight * (ds4_tb / 25000.0)
                if rl_cfg.score_shaping_weight != 0.0
                else jnp.zeros_like(ds4_tb)
            )
            rewards4_tb = jnp.where(term_done_tb[..., None], term_u, nonterm_r)

            gae_out = compute_semimdp_gae(
                actor_seat=actor_seat_tb,
                rewards4=rewards4_tb,
                ds4_pts=ds4_tb,
                term_done=term_done_tb,
                kyoku_done=kyoku_done_tb,
                term_rank4_abs=term_rk4_tb,
                v_exp=v_exp_tb,
                q_chosen=q_ch_tb,
                boot_rp_abs=boot_rp_tot,
                u4=u4,
                gamma=rl_cfg.gamma,
                gae_lambda=rl_cfg.gae_lambda,
                use_q_boost=rl_cfg.use_q_boost,
            )

            def _unmerge_c(x):
                x = x.reshape((T, num_cohorts, Bc) + x.shape[2:])
                x = jnp.swapaxes(x, 0, 1)
                return x.reshape((n_steps, Bc) + x.shape[3:])

            return (
                _unmerge_c(gae_out.adv_td),
                _unmerge_c(gae_out.returns),
                _unmerge_c(gae_out.rank4_soft_tgt),
                _unmerge_c(gae_out.hlgauss_tgt),
                _unmerge_c(gae_out.hlgauss_mask),
            )

        @jax.jit(donate_argnums=(0, 1))
        def actor_mb_step_fn(
            actor_params: ParamsDict,
            actor_opt: OptState,
            pkts_mb: CohortPacket,
            ch_mb: jax.Array,
            old_mb: jax.Array,
            ema_mb: jax.Array,
            q_mb: jax.Array,
            hero_mb: jax.Array,
            adv_mb: jax.Array,
            rk4_mb: jax.Array,
            hlg_mb: jax.Array,
            hlgm_mb: jax.Array,
            alpha_q: jax.Array,
            ent_scale: jax.Array,
            kl_unif: jax.Array,
            lr: jax.Array,
        ):
            """Fused lax.scan microbatch accumulation + MuonV72/Cautious-AdamW step in ONE HLO!"""

            def _scan_body(g_acc, xs):
                pkt_m, ch_m, old_m, ema_m, q_m, hero_m, adv_k, rk4_k, hlg_k, hlgm_k = xs

                def _loss_fn(p):
                    return actor_minibatch_loss(
                        p,
                        actor_cfg,
                        rl_cfg,
                        tokens_bf16=pkt_m.tok_pub_bf16,
                        events_u32=pkt_m.events_u32,
                        event_lens=pkt_m.event_lens,
                        desc_i8=pkt_m.desc_compact,
                        cand_game_id=pkt_m.cand_game_id,
                        cand_offsets=pkt_m.cand_offsets,
                        legal_counts=pkt_m.legal_counts,
                        chosen_flat=ch_m,
                        old_logp=old_m,
                        ema_logp=ema_m,
                        q_priv=q_m,
                        adv_td=adv_k.reshape(B_micro),
                        hero_mask=hero_m,
                        rank4_soft_tgt=rk4_k.reshape(B_micro, 4, 4),
                        hlgauss_tgt=hlg_k.reshape(B_micro),
                        hlgauss_mask=hlgm_k.reshape(B_micro),
                        b1_target_u8=pkt_m.b1_cd1_u8,
                        b2_wait_u64=pkt_m.b2_wait_u32,
                        b2_danger_u64=pkt_m.b2_danger_u32,
                        alpha_q=alpha_q,
                        ent_scale=ent_scale,
                        kl_unif_beta=kl_unif,
                        kernel_ops=kops,
                    )

                (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(actor_params)
                g_new = jax.tree.map(lambda a, g: a + g * inv_ngrp, g_acc, grads)
                return g_new, aux

            g_init = jax.tree.map(jnp.zeros_like, actor_params)
            g_acc, aux_stack = lax.scan(
                _scan_body,
                g_init,
                (pkts_mb, ch_mb, old_mb, ema_mb, q_mb, hero_mb, adv_mb, rk4_mb, hlg_mb, hlgm_mb),
            )
            mb_aux = jax.tree.map(lambda x: jnp.mean(x, axis=0), aux_stack)
            new_p, new_opt, om = optimizer_step(
                actor_params, g_acc, actor_opt, actor_cfg,
                lr=lr, region_b_wd=rl_cfg.actor_anchor_wd, rl_cfg=rl_cfg,
            )
            return (
                new_p,
                new_opt,
                mb_aux,
                om.grad_norm_total,
                om.grad_norm_region_a,
                om.grad_norm_region_b,
                om.nonfinite,
            )

        def _critic_scan_accum(privq_params: ParamsDict, cg_mb: CriticReplayGroup):
            def _scan_body(g_acc, cg: CriticReplayGroup):
                def _loss_fn(p):
                    return privq_minibatch_loss(
                        p,
                        privq_cfg,
                        rl_cfg,
                        tokens_priv_bf16=cg.tok_pub_bf16,
                        tokens_priv_extra_bf16=cg.priv_extra_bf16,
                        events_u32=cg.events_u32,
                        event_lens=cg.event_lens,
                        chosen_desc_i8=cg.chosen_desc_i8,
                        returns=cg.returns,
                        rank4_soft_tgt=cg.rank4_soft_tgt,
                        hlgauss_tgt=cg.hlgauss_tgt,
                        hlgauss_mask=cg.hlgauss_mask,
                        u4=u4,
                        kernel_ops=kops,
                    )

                (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(privq_params)
                g_new = jax.tree.map(lambda a, g: a + g * inv_ngrp, g_acc, grads)
                return g_new, aux

            g_init = jax.tree.map(jnp.zeros_like, privq_params)
            g_acc, aux_stack = lax.scan(_scan_body, g_init, cg_mb)
            mb_aux = jax.tree.map(lambda x: jnp.mean(x, axis=0), aux_stack)
            return g_acc, mb_aux

        @jax.jit(donate_argnums=(0, 1))
        def critic_mb_step_plain_fn(
            privq_params: ParamsDict,
            privq_opt: OptState,
            cg_mb: CriticReplayGroup,
            lr: jax.Array,
        ):
            """Fused lax.scan critic accumulation + MuonV72/Cautious-AdamW step in ONE HLO!"""
            g_acc, mb_aux = _critic_scan_accum(privq_params, cg_mb)
            new_p, new_opt, om = optimizer_step(
                privq_params, g_acc, privq_opt, privq_cfg,
                lr=lr, region_b_wd=rl_cfg.critic_wd, rl_cfg=rl_cfg,
            )
            return (
                new_p,
                new_opt,
                mb_aux,
                om.grad_norm_total,
                om.grad_norm_region_a,
                om.grad_norm_region_b,
                om.nonfinite,
            )

        @jax.jit(donate_argnums=(0, 1))
        def critic_mb_step_tv_fn(
            privq_params: ParamsDict,
            privq_opt: OptState,
            cg_mb: CriticReplayGroup,
            tv_mb: tuple[jax.Array, ...],
            tv_weight: jax.Array,
            lr: jax.Array,
        ):
            """Fused lax.scan critic + G1-TV co-accumulation + MuonV72 step in ONE HLO!"""
            g_acc, mb_aux = _critic_scan_accum(privq_params, cg_mb)

            def _tv_body(g_a, tv_item):
                tok_pub, priv_ex, events, ev_lens, ch_desc, term_ret, term_rk4 = tv_item

                def _tv_loss(p):
                    return privq_tv_loss(
                        p, privq_cfg, rl_cfg,
                        tokens_priv_bf16=tok_pub, tokens_priv_extra_bf16=priv_ex,
                        events_u32=events, event_lens=ev_lens, chosen_desc_i8=ch_desc,
                        term_returns=term_ret, term_rank4_onehot=term_rk4, u4=u4, kernel_ops=kops,
                    )

                (_, aux), grads = jax.value_and_grad(_tv_loss, has_aux=True)(privq_params)
                return jax.tree.map(lambda a, g: a + g * tv_weight, g_a, grads), aux

            g_acc, tv_aux_stack = lax.scan(_tv_body, g_acc, tv_mb)
            tv_aux = jax.tree.map(lambda x: jnp.mean(x, axis=0), tv_aux_stack)
            new_p, new_opt, om = optimizer_step(
                privq_params, g_acc, privq_opt, privq_cfg,
                lr=lr, region_b_wd=rl_cfg.critic_wd, rl_cfg=rl_cfg,
            )
            return (
                new_p,
                new_opt,
                mb_aux,
                tv_aux,
                om.grad_norm_total,
                om.grad_norm_region_a,
                om.grad_norm_region_b,
                om.nonfinite,
            )

        @jax.jit
        def critic_mb_accum_scan_fn(
            privq_params: ParamsDict,
            cg_mb: CriticReplayGroup,
        ):
            return _critic_scan_accum(privq_params, cg_mb)

        @jax.jit(donate_argnums=(0,))
        def critic_tv_accum_fn(
            g_acc: ParamsDict,
            privq_params: ParamsDict,
            tok_pub: jax.Array,
            priv_ex: jax.Array,
            events: jax.Array,
            ev_lens: jax.Array,
            ch_desc: jax.Array,
            term_ret: jax.Array,
            term_rk4: jax.Array,
            weight: jax.Array,
        ):
            def _loss_fn(p):
                return privq_tv_loss(
                    p, privq_cfg, rl_cfg,
                    tokens_priv_bf16=tok_pub, tokens_priv_extra_bf16=priv_ex,
                    events_u32=events, event_lens=ev_lens,
                    chosen_desc_i8=ch_desc, term_returns=term_ret, term_rank4_onehot=term_rk4,
                    u4=u4, kernel_ops=kops,
                )

            (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(privq_params)
            g_new = jax.tree.map(lambda a, g: a + g * weight, g_acc, grads)
            return g_new, aux

        @jax.jit
        def tv_unif_eval_fn(
            privq_ema: ParamsDict,
            tok_pub: jax.Array,
            priv_ex: jax.Array,
            events: jax.Array,
            ev_lens: jax.Array,
            ch_desc: jax.Array,
            term_ret: jax.Array,
            term_rk4: jax.Array,
        ):
            _, aux = privq_tv_loss(
                privq_ema, privq_cfg, rl_cfg,
                tokens_priv_bf16=tok_pub, tokens_priv_extra_bf16=priv_ex,
                events_u32=events, event_lens=ev_lens,
                chosen_desc_i8=ch_desc, term_returns=term_ret, term_rank4_onehot=term_rk4,
                u4=u4, kernel_ops=rkops,
            )
            return aux

        @jax.jit
        def fork_policy_step_fn(
            actor_ema: ParamsDict,
            tok_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc: jax.Array,
            gid: jax.Array,
            offs: jax.Array,
            lcs: jax.Array,
        ) -> jax.Array:
            tok = jax.lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
            out = forward_model(
                actor_ema, actor_cfg, tok, events_u32=ev, event_lens=el, desc_i8=desc,
                cand_game_id=gid, cand_offsets=offs, legal_counts=lcs,
                return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
            )
            return out.action_logits  # [Bc, 32] f32

        @jax.jit
        def fork_privq_root_fn(
            privq_ema: ParamsDict,
            tok_pub_u16: jax.Array,
            priv_ex_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc: jax.Array,
            gid: jax.Array,
            offs: jax.Array,
            lcs: jax.Array,
        ) -> jax.Array:
            """Root PrivQ action-value evaluation [Bc, 32] for policy+critic-informed fork alt mixture."""
            tok_pub = jax.lax.bitcast_convert_type(tok_pub_u16, jnp.bfloat16)
            priv_ex = jax.lax.bitcast_convert_type(priv_ex_u16, jnp.bfloat16)
            out = forward_model(
                privq_ema, privq_cfg, tok_pub, tokens_priv_extra_bf16=priv_ex,
                events_u32=ev, event_lens=el, desc_i8=desc,
                cand_game_id=gid, cand_offsets=offs, legal_counts=lcs,
                return_dense_bk=True, u4=u4, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
            )
            return out.action_logits  # [Bc, 32] f32

        @jax.jit
        def fork_greedy_step_fn(
            actor_ema: ParamsDict,
            tok_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc: jax.Array,
            gid: jax.Array,
            offs: jax.Array,
            lcs: jax.Array,
        ) -> jax.Array:
            """On-TPU masked argmax for CRN fork ticks 1..15 (transfers [Bc] i32 = 2 KB vs 64 KB!)."""
            tok = jax.lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
            out = forward_model(
                actor_ema, actor_cfg, tok, events_u32=ev, event_lens=el, desc_i8=desc,
                cand_game_id=gid, cand_offsets=offs, legal_counts=lcs,
                return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
            )
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
            masked = jnp.where(valid_bk, out.action_logits, -1.0e30)
            return jnp.argmax(masked, axis=-1).astype(jnp.int32)

        @jax.jit
        def fork_boot_val_fn(
            privq_ema: ParamsDict,
            tok_pub_u16: jax.Array,
            priv_ex_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            cur_seat: jax.Array,     # [Bc] i32
            hero_seat: jax.Array,    # [Bc] i32 (original fork root hero seat!)
        ) -> jax.Array:
            tok_pub = jax.lax.bitcast_convert_type(tok_pub_u16, jnp.bfloat16)
            priv_ex = jax.lax.bitcast_convert_type(priv_ex_u16, jnp.bfloat16)
            out = forward_model(
                privq_ema, privq_cfg, tok_pub, tokens_priv_extra_bf16=priv_ex,
                events_u32=ev, event_lens=el,
                skip_value_head=False, skip_belief_heads=True, kernel_ops=rkops,
            )
            rp_rel = jax.nn.softmax(out.rank4_logits, axis=-1)  # [Bc, 4, 4]
            rel_hero = (hero_seat - cur_seat) & 3               # [Bc] in 0..3
            rp_hero = rp_rel[jnp.arange(Bc, dtype=jnp.int32), rel_hero]  # [Bc, 4]
            return jnp.sum(rp_hero * u4[None, :], axis=-1)      # [Bc] f32

        @jax.jit(donate_argnums=(0,))
        def critic_fork_accum_fn(
            g_acc: ParamsDict,
            privq_params: ParamsDict,
            tok_pub: jax.Array,
            priv_ex: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc_ch: jax.Array,
            desc_alt: jax.Array,
            dg_tgt: jax.Array,
            valid_p: jax.Array,
            unif_m: jax.Array,
            weight: jax.Array,
        ):
            def _loss_fn(p):
                return privq_fork_pair_loss(
                    p, privq_cfg, rl_cfg,
                    tokens_priv_bf16=tok_pub, tokens_priv_extra_bf16=priv_ex,
                    events_u32=ev, event_lens=el,
                    desc_ch_i8=desc_ch, desc_alt_i8=desc_alt, dg_target=dg_tgt,
                    valid_pair=valid_p, unif_mask=unif_m, u4=u4, kernel_ops=kops,
                )

            (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(privq_params)
            g_new = jax.tree.map(lambda a, g: a + g * weight, g_acc, grads)
            return g_new, aux

        @jax.jit(donate_argnums=(0, 2))
        def critic_opt_fn(privq_params: ParamsDict, grads: ParamsDict, privq_opt: OptState, lr: jax.Array):
            new_p, new_opt, om = optimizer_step(
                privq_params, grads, privq_opt, privq_cfg,
                lr=lr, region_b_wd=rl_cfg.critic_wd, rl_cfg=rl_cfg,
            )
            return (
                new_p,
                new_opt,
                om.grad_norm_total,
                om.grad_norm_region_a,
                om.grad_norm_region_b,
                om.nonfinite,
            )

        self._pack_group = pack_group_fn
        self._make_critic_group = make_critic_group_fn
        self._rollout_step = rollout_step_fn
        self._rollout_step_league = rollout_step_league_fn
        self._sweep_group = sweep_group_fn
        self._boot_and_gae = boot_and_gae_fn
        self._actor_mb_step = actor_mb_step_fn
        self._critic_mb_step_plain = critic_mb_step_plain_fn
        self._critic_mb_step_tv = critic_mb_step_tv_fn
        self._critic_mb_accum_scan = critic_mb_accum_scan_fn
        self._critic_tv_accum = critic_tv_accum_fn
        self._tv_unif_eval = tv_unif_eval_fn
        self._fork_policy_step = fork_policy_step_fn
        self._fork_privq_root = fork_privq_root_fn
        self._fork_greedy_step = fork_greedy_step_fn
        self._fork_boot_val = fork_boot_val_fn
        self._critic_fork_accum = critic_fork_accum_fn
        self._critic_opt = critic_opt_fn
        self._ema_fn = jax.jit(lambda e, m, b: update_ema(e, m, b), donate_argnums=(0,))
        self._inv_ngrp = inv_ngrp

    def _run_crn_forks(
        self,
        actor_ema_ro: ParamsDict,
        privq_ema_ro: ParamsDict,
        pool: Any,
        gen: int,
        num_pairs: int,
        unif_mask_np: np.ndarray,
        ref_action_ids_np: np.ndarray | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Materialize rollout-wide saved states into cohort 2 and run paired cross-kyoku CRN forks."""
        Bc = self.rl_cfg.batch_per_cohort
        P = int(num_pairs)
        assert 2 * P <= Bc and pool.num_cohorts >= 3
        pair_seed_base = (int(self.seed) * 0x9E3779B97F4A7C15 + int(gen) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        pool.materialize_crn_forks(2, P, pair_seed_base, True)

        v0 = pool.views(2)
        # Save exact root observations for even lanes [0, 2, ..., 2*P-2] (P pairs)
        even = np.arange(0, 2 * P, 2, dtype=np.int32)
        root_tok_pub = v0["tok_pub_u16"][even].copy()
        root_priv_ex = v0["priv_extra_u16"][even].copy()
        root_ev = v0["events_u32"][even].copy()
        root_el = v0["event_lens"][even].astype(np.int32, copy=True)
        root_seat = v0["actor_seat"][even].astype(np.int32, copy=True)

        # Evaluate actor_ema AND privq_ema at root for CUDA-parity alt mixture (50% actor / 25% critic / 25% unif)
        d0 = jax.device_put(
            (
                v0["tok_pub_u16"].copy(), v0["priv_extra_u16"].copy(),
                v0["events_u32"].copy(), v0["event_lens"].astype(np.int32, copy=True),
                v0["desc_compact"].copy(), v0["cand_game_id"].copy(),
                v0["cand_offsets"].astype(np.int32, copy=True), v0["legal_counts"].astype(np.int32, copy=True),
            ),
            self.device,
        )
        logits0_d = self._fork_policy_step(actor_ema_ro, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7])
        qvals0_d = self._fork_privq_root(privq_ema_ro, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7])
        logits0, qvals0 = jax.device_get((logits0_d, qvals0_d))
        logits0 = np.asarray(logits0, dtype=np.float32)
        qvals0 = np.asarray(qvals0, dtype=np.float32)

        rng = np.random.default_rng(self.seed + gen * 31337)
        offs0 = v0["cand_offsets"]
        lcs0 = v0["legal_counts"]
        desc0 = v0["desc_compact"]
        act_ids0 = v0["cand_action_id"]

        acts0 = np.zeros((Bc,), dtype=np.int32)
        desc_ch = np.zeros((P, 16), dtype=np.int8)
        desc_alt = np.zeros((P, 16), dtype=np.int8)
        valid_p = np.zeros((P,), dtype=np.bool_)
        hero_seat_512 = np.zeros((Bc,), dtype=np.int32)

        for p in range(P):
            d_ch = 2 * p
            d_alt = 2 * p + 1
            lc = int(lcs0[d_ch])
            o_ch = int(offs0[d_ch])
            o_alt = int(offs0[d_alt])
            hero_seat_512[d_ch] = root_seat[p]
            hero_seat_512[d_alt] = root_seat[p]
            if lc <= 0:
                continue
            z = logits0[d_ch, :lc]
            q = qvals0[d_ch, :lc]
            order = np.argsort(-z)
            # P0.2 CUDA parity: anchor fork reference branch on the EXACT executed rollout action!
            k_ch = int(order[0])
            if ref_action_ids_np is not None:
                ref_aid = int(ref_action_ids_np[p])
                if ref_aid >= 0:
                    matches = np.flatnonzero(act_ids0[o_ch : o_ch + lc] == ref_aid)
                    if matches.size > 0:
                        k_ch = int(matches[0])
            if lc >= 2:
                u_mix = float(rng.random())
                if u_mix < 0.50:
                    # Top non-chosen actor action
                    k_alt = int(order[1]) if int(order[0]) == k_ch else int(order[0])
                elif u_mix < 0.75:
                    # Top non-chosen PrivQ action (critic-informed exploration, CUDA parity)
                    q_order = np.argsort(-q)
                    k_alt = int(q_order[1]) if int(q_order[0]) == k_ch else int(q_order[0])
                else:
                    # Uniform legal alternative != k_ch (Commit-B unbiased exploration)
                    r_alt = int(rng.integers(0, lc - 1))
                    k_alt = r_alt if r_alt < k_ch else r_alt + 1
                valid_p[p] = (k_alt != k_ch)
            else:
                k_alt = k_ch
            acts0[d_ch] = int(act_ids0[o_ch + k_ch])
            acts0[d_alt] = int(act_ids0[o_alt + k_alt])
            desc_ch[p] = desc0[o_ch + k_ch]
            desc_alt[p] = desc0[o_alt + k_alt]

        done_512 = np.zeros((Bc,), dtype=np.bool_)
        term_ret_512 = np.zeros((Bc,), dtype=np.float32)

        def _record_done(vn):
            newly = (vn["term_done"] > 0) & (~done_512)
            if np.any(newly):
                idx = np.flatnonzero(newly)
                rk = np.clip(vn["term_rank4"][idx, hero_seat_512[idx]].astype(np.int32), 0, 3)
                term_ret_512[idx] = self.u4_np[rk]
                done_512[idx] = True

        pool.step_and_encode(2, acts0, False, False)
        _record_done(pool.views(2))

        # Roll out fork_horizon - 1 greedy actor_ema ticks via TPU-side masked argmax (2 KB transfer!)
        for _ in range(max(0, self.rl_cfg.fork_horizon - 1)):
            if np.all(done_512[: 2 * P]):
                break
            vf = pool.views(2)
            df = jax.device_put(
                (
                    vf["tok_pub_u16"].copy(), vf["events_u32"].copy(), vf["event_lens"].astype(np.int32, copy=True),
                    vf["desc_compact"].copy(), vf["cand_game_id"].copy(),
                    vf["cand_offsets"].astype(np.int32, copy=True), vf["legal_counts"].astype(np.int32, copy=True),
                ),
                self.device,
            )
            ch_local = np.asarray(jax.device_get(self._fork_greedy_step(actor_ema_ro, *df)), dtype=np.int32)
            lcs = vf["legal_counts"]
            offs = vf["cand_offsets"]
            aids = vf["cand_action_id"]
            acts = np.zeros((Bc,), dtype=np.int32)
            alive = (~done_512[: 2 * P]) & (lcs[: 2 * P] > 0)
            if np.any(alive):
                aidx = np.flatnonzero(alive)
                acts[aidx] = aids[offs[aidx] + ch_local[aidx]].astype(np.int32)
            pool.step_and_encode(2, acts, False, False)
            _record_done(pool.views(2))

        # Bootstrap surviving lanes with privq_ema ValueHead (split-stem + pre-stacked weights!)
        pool.encode_priv_only(2)
        vend = pool.views(2)
        db = jax.device_put(
            (
                vend["tok_pub_u16"].copy(), vend["priv_extra_u16"].copy(),
                vend["events_u32"].copy(), vend["event_lens"].astype(np.int32, copy=True),
                vend["actor_seat"].astype(np.int32, copy=True), hero_seat_512,
            ),
            self.device,
        )
        boot_v = np.asarray(jax.device_get(self._fork_boot_val(privq_ema_ro, *db)), dtype=np.float32)
        g_512 = np.where(done_512, term_ret_512, boot_v)
        dg_p = (g_512[1 : 2 * P : 2] - g_512[0 : 2 * P : 2]).astype(np.float32)

        d_root = jax.device_put(
            (root_tok_pub, root_priv_ex, root_ev, root_el, desc_ch, desc_alt, dg_p, valid_p, unif_mask_np),
            self.device,
        )
        return (
            jax.lax.bitcast_convert_type(d_root[0], jnp.bfloat16),
            jax.lax.bitcast_convert_type(d_root[1], jnp.bfloat16),
            d_root[2], d_root[3], d_root[4], d_root[5], d_root[6], d_root[7], d_root[8],
        )

    def run_generation(
        self,
        state: TrainState,
        pool: Any,
        gen: int,
        *,
        league_opp: ParamsDict | None = None,
    ) -> tuple[TrainState, dict[str, float]]:
        t_gen0 = time.perf_counter()
        rl_cfg = self.rl_cfg
        C = rl_cfg.num_cohorts
        T = rl_cfg.horizon
        Bc = rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_mb = rl_cfg.num_minibatches
        N_steps = C * T
        steps_per_mb = N_steps // n_mb
        n_grp_total = N_steps // K
        n_grp_mb = steps_per_mb // K
        sched = generation_schedule(gen, rl_cfg)

        use_league = (league_opp is not None) and (rl_cfg.frozen_league_frac > 0.0)
        # P0.2 CUDA parity: per-game independent opposing-seat frozen opponent mask (1 guaranteed live
        # hero seat per game + each opposing seat independently frozen with p_opp = 4/3 * frac).
        frozen_masks_c: list[jax.Array] = []
        if use_league:
            lg_rng = np.random.default_rng(self.seed + gen * 7919)
            p_opp = min(1.0, (4.0 / 3.0) * float(rl_cfg.frozen_league_frac))
            for _c in range(C):
                m_np = lg_rng.random((Bc, 4)) < p_opp
                hero_s = lg_rng.integers(0, 4, size=(Bc,))
                m_np[np.arange(Bc), hero_s] = False
                frozen_masks_c.append(jax.device_put(m_np, self.device))

        # Schedule rollout-wide fork capture ticks (8 waves x 32 pairs = 256 pairs across T*C ticks)
        do_forks = (rl_cfg.fork_max_count > 0) and (pool.num_cohorts >= 3)
        fork_rng = np.random.default_rng(self.seed + gen * 1009)
        fork_schedule: dict[tuple[int, int], int] = {}
        fork_sel_map: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
        fork_n_per_wave = 0
        fork_unif_mask = np.zeros((max(1, rl_cfg.fork_max_count),), dtype=np.bool_)
        fork_ref_action_ids = np.full((max(1, rl_cfg.fork_max_count),), -1, dtype=np.int32)
        if do_forks:
            n_waves = min(max(1, rl_cfg.fork_waves), N_steps)
            fork_n_per_wave = max(1, rl_cfg.fork_max_count // n_waves)
            actual_pairs = n_waves * fork_n_per_wave
            fork_unif_mask = np.zeros((actual_pairs,), dtype=np.bool_)
            fork_ref_action_ids = np.full((actual_pairs,), -1, dtype=np.int32)
            ticks = fork_rng.choice(N_steps, size=n_waves, replace=False)
            for w_idx, tk in enumerate(sorted(int(x) for x in ticks)):
                fork_schedule[(tk // C, tk % C)] = w_idx
        else:
            actual_pairs = 0

        cur_np = [_views_to_packet_np(pool.views(c)) for c in range(C)]
        cur_dev = [_put_packet(cur_np[c], self.device) for c in range(C)]
        cur_act_ids = [pool.views(c)["cand_action_id"].copy() for c in range(C)]
        cur_offs = [pool.views(c)["cand_offsets"].astype(np.int32, copy=True) for c in range(C)]
        cur_call_opp = [pool.views(c)["step_call_opp"].copy() for c in range(C)]
        cur_riichi_opp = [pool.views(c)["step_riichi_opp"].copy() for c in range(C)]

        pkts_c: list[list[CohortPacket]] = [[] for _ in range(C)]
        outs_np_c: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(C)]
        ch_flat_c: list[list[jax.Array]] = [[] for _ in range(C)]
        old_lp_c: list[list[jax.Array]] = [[] for _ in range(C)]
        hero_c: list[list[jax.Array]] = [[] for _ in range(C)]

        # Combat style & terminal counters
        cnt_call_opp = cnt_call_ch = cnt_riichi_opp = cnt_riichi_ch = 0
        cnt_win_leg = cnt_win_ch = cnt_ron = cnt_tsumo = cnt_kyoku = cnt_games = 0
        tv_verified_this_gen = 0

        rng_key = state.rng_key
        t_roll0 = time.perf_counter()
        # Pre-pack rollout weights ONCE per generation (saves 192x 26.1 MiB weight stacking!)
        actor_ro = self._with_actor_ro(state.actor)
        opp_ro = self._with_actor_ro(league_opp) if use_league else None
        pending_tpu: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None] = [None] * C
        pending_tick: list[tuple[int, int] | None] = [None] * C

        def _capture_and_step(cohort_idx: int, ch_local_np: np.ndarray, tick_tc: tuple[int, int] | None) -> None:
            nonlocal cnt_call_opp, cnt_call_ch, cnt_riichi_opp, cnt_riichi_ch
            nonlocal cnt_win_leg, cnt_win_ch, cnt_ron, cnt_tsumo, cnt_kyoku, cnt_games, tv_verified_this_gen
            flat_ch = cur_offs[cohort_idx] + ch_local_np
            act_arr = cur_act_ids[cohort_idx][flat_ch].astype(np.int32)
            if tick_tc is not None and tick_tc in fork_sel_map:
                w_i, sel_i = fork_sel_map[tick_tc]
                d_off = w_i * fork_n_per_wave
                fork_ref_action_ids[d_off : d_off + sel_i.size] = act_arr[sel_i]
            pre_np = cur_np[cohort_idx]

            pool.step_and_encode(cohort_idx, act_arr, True, True)
            v_next = pool.views(cohort_idx)

            # Capture G1-TV pending snapshots using exact pre-step obs + exact pre-step call/riichi flags
            # BEFORE commit_terminals so a decision on the terminal tick is also eligible!
            if self._tv_ring is not None:
                ch_desc_b = pre_np[4][flat_ch]  # [Bc, 16] i8
                self._tv_ring.capture_step(
                    cohort_idx,
                    pre_np[0], pre_np[1], pre_np[2], pre_np[3], ch_desc_b,
                    pre_np[11], pre_np[7], v_next["step_call_opp"], v_next["step_riichi_opp"],
                )

            td_np = v_next["term_done"].astype(np.bool_, copy=True)
            kd_np = v_next["kyoku_done"].astype(np.bool_, copy=True)
            rk4_np = v_next["term_rank4"].astype(np.int32, copy=True)
            ds4_np = v_next["ds4_pts"].astype(np.float32, copy=True) * SCORE_UNIT_PTS
            outs_np_c[cohort_idx].append((td_np, kd_np, rk4_np, ds4_np))

            if self._tv_ring is not None:
                tv_verified_this_gen += self._tv_ring.commit_terminals(cohort_idx, td_np, rk4_np)

            cnt_call_opp += int(np.sum(v_next["step_call_opp"]))
            cnt_call_ch += int(np.sum(v_next["step_call_chosen"]))
            cnt_riichi_opp += int(np.sum(v_next["step_riichi_opp"]))
            cnt_riichi_ch += int(np.sum(v_next["step_riichi_ch"]))
            cnt_win_leg += int(np.sum(v_next["step_win_legal"]))
            cnt_win_ch += int(np.sum(v_next["step_win_chosen"]))
            cnt_ron += int(np.sum(v_next["step_ron"]))
            cnt_tsumo += int(np.sum(v_next["step_tsumo"]))
            cnt_kyoku += int(np.sum(kd_np))
            cnt_games += int(np.sum(td_np))

            cur_call_opp[cohort_idx] = v_next["step_call_opp"].copy()
            cur_riichi_opp[cohort_idx] = v_next["step_riichi_opp"].copy()
            cur_act_ids[cohort_idx] = v_next["cand_action_id"].copy()
            cur_offs[cohort_idx] = v_next["cand_offsets"].astype(np.int32, copy=True)
            cur_np[cohort_idx] = _views_to_packet_np(v_next)
            cur_dev[cohort_idx] = _put_packet(cur_np[cohort_idx], self.device)

        for t_idx in range(T):
            for c in range(C):
                # Capture rollout-wide fork snapshots BEFORE stepping cohort c at scheduled wave ticks!
                if do_forks and (t_idx, c) in fork_schedule:
                    w_idx = fork_schedule[(t_idx, c)]
                    lcs_now = cur_np[c][7]
                    elig = np.flatnonzero(lcs_now >= 2)
                    if elig.size >= fork_n_per_wave:
                        n_unif = max(1, fork_n_per_wave // 4)
                        n_strat = fork_n_per_wave - n_unif
                        u_sel = fork_rng.choice(elig, size=n_unif, replace=False)
                        rem = np.setdiff1d(elig, u_sel, assume_unique=True)
                        if rem.size >= n_strat and n_strat > 0:
                            w_p = 1.0 + 3.0 * cur_riichi_opp[c][rem].astype(np.float64) + 2.0 * cur_call_opp[c][rem].astype(np.float64)
                            w_p = w_p / np.sum(w_p)
                            s_sel = fork_rng.choice(rem, size=n_strat, replace=False, p=w_p)
                            sel = np.concatenate([u_sel, s_sel]).astype(np.int32)
                        else:
                            sel = fork_rng.choice(elig, size=fork_n_per_wave, replace=False).astype(np.int32)
                        dst_off = w_idx * fork_n_per_wave
                        fork_unif_mask[dst_off : dst_off + n_unif] = True
                        fork_sel_map[(t_idx, c)] = (w_idx, sel)
                        pool.save_fork_snaps(c, sel, dst_off)
                    else:
                        sel = fork_rng.integers(0, Bc, size=fork_n_per_wave, dtype=np.int32)
                        fork_sel_map[(t_idx, c)] = (w_idx, sel)
                        pool.save_fork_snaps(c, sel, w_idx * fork_n_per_wave)

                rng_key, step_key = jax.random.split(rng_key)
                pkt_c = cur_dev[c]
                pkts_c[c].append(pkt_c)
                if use_league:
                    assert opp_ro is not None
                    ch_local_d, ch_flat_d, old_lp_d, hero_d = self._rollout_step_league(
                        actor_ro, opp_ro, pkt_c, step_key, frozen_masks_c[c]
                    )
                else:
                    ch_local_d, ch_flat_d, old_lp_d, hero_d = self._rollout_step(actor_ro, pkt_c, step_key)
                ch_flat_c[c].append(ch_flat_d)
                old_lp_c[c].append(old_lp_d)
                hero_c[c].append(hero_d)

                prev_c = (c - 1) % C
                if pending_tpu[prev_c] is not None:
                    prev_ch_local = np.asarray(jax.device_get(pending_tpu[prev_c][0]), dtype=np.int32)
                    _capture_and_step(prev_c, prev_ch_local, pending_tick[prev_c])
                pending_tpu[c] = (ch_local_d, ch_flat_d, old_lp_d, hero_d)
                pending_tick[c] = (t_idx, c)

        last_c = C - 1
        last_ch_local = np.asarray(jax.device_get(pending_tpu[last_c][0]), dtype=np.int32)
        _capture_and_step(last_c, last_ch_local, pending_tick[last_c])
        t_roll_s = time.perf_counter() - t_roll0

        # 1. Fused pack + EMA/PrivQ sweep + Semi-MDP GAE
        t_sw0 = time.perf_counter()
        actor_ema_ro = self._with_actor_ro(state.actor_ema)
        privq_ema_ro = self._with_privq_ro(state.privq_ema)

        flat_pkts = [p for c in range(C) for p in pkts_c[c]]
        flat_outs_np = [o for c in range(C) for o in outs_np_c[c]]
        flat_ch = [x for c in range(C) for x in ch_flat_c[c]]
        flat_old = [x for c in range(C) for x in old_lp_c[c]]
        flat_hero = [x for c in range(C) for x in hero_c[c]]

        pkts_grps, ch_grps, old_grps, hero_grps = [], [], [], []
        for g in range(n_grp_total):
            p_m, ch_m, old_m, h_m = self._pack_group(
                tuple(flat_pkts[g * K : (g + 1) * K]),
                tuple(flat_ch[g * K : (g + 1) * K]),
                tuple(flat_old[g * K : (g + 1) * K]),
                tuple(flat_hero[g * K : (g + 1) * K]),
            )
            pkts_grps.append(p_m)
            ch_grps.append(ch_m)
            old_grps.append(old_m)
            hero_grps.append(h_m)

        ema_grps, q_grps, ve_grps, qc_grps = [], [], [], []
        for g in range(n_grp_total):
            e_m, q_m, ve_k, qc_k = self._sweep_group(
                actor_ema_ro, privq_ema_ro, pkts_grps[g], ch_grps[g], old_grps[g]
            )
            ema_grps.append(e_m)
            q_grps.append(q_m)
            ve_grps.append(ve_k)
            qc_grps.append(qc_k)

        out_dev = jax.device_put(
            (
                np.stack([o[0] for o in flat_outs_np], axis=0),
                np.stack([o[1] for o in flat_outs_np], axis=0),
                np.stack([o[2] for o in flat_outs_np], axis=0),
                np.stack([o[3] for o in flat_outs_np], axis=0),
            ),
            self.device,
        )
        outcomes_tb = StepOutcome(term_done=out_dev[0], kyoku_done=out_dev[1], term_rank4=out_dev[2], ds4_pts=out_dev[3])
        actor_seat_ns = jnp.concatenate([p.actor_seat.reshape(K, Bc) for p in pkts_grps], axis=0)
        v_exp_all = jnp.concatenate(ve_grps, axis=0)
        q_ch_all = jnp.concatenate(qc_grps, axis=0)

        boot_tok_pub = jnp.stack([cur_dev[c].tok_pub_bf16 for c in range(C)], axis=0)
        boot_priv_ex = jnp.stack([cur_dev[c].priv_extra_bf16 for c in range(C)], axis=0)
        boot_events = jnp.stack([cur_dev[c].events_u32 for c in range(C)], axis=0)
        boot_lens = jnp.stack([cur_dev[c].event_lens for c in range(C)], axis=0)
        boot_seat = jnp.stack([cur_dev[c].actor_seat for c in range(C)], axis=0)

        adv_td_tb, returns_tb, rk4_tgt_tb, hlg_tgt_tb, hlg_mask_tb = self._boot_and_gae(
            privq_ema_ro, actor_seat_ns, outcomes_tb, v_exp_all, q_ch_all,
            boot_tok_pub, boot_priv_ex, boot_events, boot_lens, boot_seat,
        )
        adv_grps = [adv_td_tb[g * K : (g + 1) * K] for g in range(n_grp_total)]
        ret_grps = [returns_tb[g * K : (g + 1) * K] for g in range(n_grp_total)]
        rk4_grps = [rk4_tgt_tb[g * K : (g + 1) * K] for g in range(n_grp_total)]
        hlg_grps = [hlg_tgt_tb[g * K : (g + 1) * K] for g in range(n_grp_total)]
        hlgm_grps = [hlg_mask_tb[g * K : (g + 1) * K] for g in range(n_grp_total)]

        # Build compact critic-only groups (reused by both on-policy critic & on-HBM Replay Ring!)
        crit_grps = [
            self._make_critic_group(pkts_grps[g], ch_grps[g], ret_grps[g], rk4_grps[g], hlg_grps[g], hlgm_grps[g])
            for g in range(n_grp_total)
        ]
        jax.block_until_ready(adv_td_tb)
        t_sweep_s = time.perf_counter() - t_sw0

        # 1b. Optional Rollout-Wide Cross-Kyoku CRN Counterfactual Forks
        t_fk0 = time.perf_counter()
        fork_batch = None
        if do_forks and actual_pairs > 0:
            fork_batch = self._run_crn_forks(
                actor_ema_ro, privq_ema_ro, pool, gen, actual_pairs, fork_unif_mask, fork_ref_action_ids
            )
        t_fork_s = time.perf_counter() - t_fk0

        def _stack_slice(items):
            return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *items)

        # 2. Actor PPO + Aux updates (Fused lax.scan + optimizer_step inside ONE compiled HLO!)
        t_act0 = time.perf_counter()
        actor_p = state.actor
        actor_opt = state.actor_opt
        actor_aux: dict[str, jax.Array] = {}
        actor_gn = jnp.float32(0.0)
        actor_gn_a = jnp.float32(0.0)
        actor_gn_b = jnp.float32(0.0)
        actor_nf = jnp.bool_(False)
        ep0_init_kl = jnp.float32(0.0)
        if not sched["critic_only"]:
            a_lr = jnp.float32(sched["actor_lr"])
            a_aq = jnp.float32(sched["alpha_q"])
            a_es = jnp.float32(sched["ent_scale"])
            a_ku = jnp.float32(sched["kl_unif"])
            actor_mbs = [
                (
                    _stack_slice(pkts_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(ch_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(old_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(ema_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(q_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(hero_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(adv_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(rk4_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(hlg_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                    _stack_slice(hlgm_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]),
                )
                for mb in range(n_mb)
            ]
            for ep in range(rl_cfg.ppo_epochs):
                for mb in range(n_mb):
                    actor_p, actor_opt, mb_aux, gn_e, gna_e, gnb_e, nf_e = self._actor_mb_step(
                        actor_p, actor_opt, *actor_mbs[mb], a_aq, a_es, a_ku, a_lr,
                    )
                    if ep == 0 and mb == 0:
                        ep0_init_kl = mb_aux["approx_kl"]
                    self.actor_opt_steps += 1
                    actor_aux = mb_aux
                    actor_gn = jnp.maximum(actor_gn, gn_e)
                    actor_gn_a = jnp.maximum(actor_gn_a, gna_e)
                    actor_gn_b = jnp.maximum(actor_gn_b, gnb_e)
                    actor_nf = actor_nf | nf_e
        jax.block_until_ready(actor_p)
        t_actor_s = time.perf_counter() - t_act0

        # 3. PrivQCritic updates (Fused lax.scan + G1-TV + CRN Forks + Replay)
        t_cr0 = time.perf_counter()
        privq_p = state.privq
        privq_opt = state.privq_opt
        privq_gn = jnp.float32(0.0)
        privq_gn_a = jnp.float32(0.0)
        privq_gn_b = jnp.float32(0.0)
        privq_nf = jnp.bool_(False)
        crit_aux: dict[str, jax.Array] = {}
        tv_aux: dict[str, jax.Array] = {}
        fork_aux: dict[str, jax.Array] = {}
        c_lr = jnp.float32(sched["critic_lr"])

        # P1.1: Strictly decouple TV batch size & activation threshold from pack_steps!
        tv_bs = (
            min(self._tv_ring.cap, max(1, int(rl_cfg.tv_batch_size)))
            if self._tv_ring is not None
            else 0
        )
        tv_min_fill = (
            min(self._tv_ring.cap, max(tv_bs, int(rl_cfg.tv_min_fill)))
            if self._tv_ring is not None
            else 0
        )
        tv_active = (self._tv_ring is not None) and (self._tv_ring.v_fill >= tv_min_fill) and (rl_cfg.tv_critic_weight > 0.0)
        tv_passes = max(1, rl_cfg.tv_critic_passes)
        tv_w_per_pass = jnp.float32(rl_cfg.tv_critic_weight / float(tv_passes))
        eff_critic_epochs = rl_cfg.critic_epochs if rl_cfg.critic_epochs > 0 else rl_cfg.ppo_epochs

        crit_mbs = [_stack_slice(crit_grps[mb * n_grp_mb : (mb + 1) * n_grp_mb]) for mb in range(n_mb)]
        for ep in range(eff_critic_epochs):
            for mb in range(n_mb):
                has_fork_here = (fork_batch is not None) and (ep == 0) and (mb == n_mb - 1)
                if not has_fork_here:
                    if tv_active and self._tv_ring is not None:
                        tv_list = [self._tv_ring.sample_train_batch_split(tv_bs, self.device) for _ in range(tv_passes)]
                        tv_mb = _stack_slice(tv_list)
                        privq_p, privq_opt, crit_aux, tv_aux, gn_c, gna_c, gnb_c, nf_c = self._critic_mb_step_tv(
                            privq_p, privq_opt, crit_mbs[mb], tv_mb, tv_w_per_pass, c_lr,
                        )
                        self.tv_opt_steps += 1
                    else:
                        privq_p, privq_opt, crit_aux, gn_c, gna_c, gnb_c, nf_c = self._critic_mb_step_plain(
                            privq_p, privq_opt, crit_mbs[mb], c_lr,
                        )
                else:
                    g_acc, crit_aux = self._critic_mb_accum_scan(privq_p, crit_mbs[mb])
                    if tv_active and self._tv_ring is not None:
                        for _ in range(tv_passes):
                            tv_b = self._tv_ring.sample_train_batch_split(tv_bs, self.device)
                            g_acc, tv_aux = self._critic_tv_accum(g_acc, privq_p, *tv_b, tv_w_per_pass)
                        self.tv_opt_steps += 1
                    g_acc, fork_aux = self._critic_fork_accum(
                        g_acc, privq_p, *fork_batch, jnp.float32(rl_cfg.fork_pair_weight)
                    )
                    privq_p, privq_opt, gn_c, gna_c, gnb_c, nf_c = self._critic_opt(privq_p, g_acc, privq_opt, c_lr)

                self.critic_opt_steps += 1
                privq_gn = jnp.maximum(privq_gn, gn_c)
                privq_gn_a = jnp.maximum(privq_gn_a, gna_c)
                privq_gn_b = jnp.maximum(privq_gn_b, gnb_c)
                privq_nf = privq_nf | nf_c

        # On-HBM Shuffled Critic Experience Replay (Fused lax.scan + optional G1-TV + MuonV72!)
        if rl_cfg.critic_replay_gens > 0:
            self._replay_ring.push_generation(crit_grps)
            if rl_cfg.critic_replay_passes > 0 and self._replay_ring.num_gens >= 2:
                for rp_i in range(rl_cfg.critic_replay_passes):
                    r_grps = self._replay_ring.sample_shuffled_groups(
                        n_grp_mb, seed=self.seed + gen * 9973 + rp_i * 131
                    )
                    r_mb = _stack_slice(r_grps)
                    if tv_active and self._tv_ring is not None:
                        tv_mb = _stack_slice([self._tv_ring.sample_train_batch_split(tv_bs, self.device)])
                        privq_p, privq_opt, _, tv_aux, gn_r, gna_r, gnb_r, nf_r = self._critic_mb_step_tv(
                            privq_p, privq_opt, r_mb, tv_mb, tv_w_per_pass, c_lr,
                        )
                        self.tv_opt_steps += 1
                    else:
                        privq_p, privq_opt, _, gn_r, gna_r, gnb_r, nf_r = self._critic_mb_step_plain(
                            privq_p, privq_opt, r_mb, c_lr,
                        )
                    self.critic_opt_steps += 1
                    privq_gn = jnp.maximum(privq_gn, gn_r)
                    privq_gn_a = jnp.maximum(privq_gn_a, gna_r)
                    privq_gn_b = jnp.maximum(privq_gn_b, gnb_r)
                    privq_nf = privq_nf | nf_r

        actor_ema = state.actor_ema if sched["critic_only"] else self._ema_fn(state.actor_ema, actor_p, rl_cfg.ema_beta)
        privq_ema = self._ema_fn(state.privq_ema, privq_p, float(sched["eff_privq_ema"]))

        # Commit-E P1.4: Read-only EMA evaluation on held-out UNIFORM terminal samples (split-stem!)
        tv_unif_aux: dict[str, jax.Array] = {}
        if self._tv_ring is not None and self._tv_ring.u_fill >= 256:
            ub = self._tv_ring.sample_uniform_eval_batch_split(512, self.device)
            tv_unif_aux = self._tv_unif_eval(self._with_privq_ro(privq_ema), *ub)

        jax.block_until_ready((privq_p, actor_ema, privq_ema))
        t_critic_s = time.perf_counter() - t_cr0
        t_gen_s = time.perf_counter() - t_gen0

        decs = C * T * Bc
        self.total_decisions += decs
        self.hanchans_total += cnt_games
        self.kyokus_total += cnt_kyoku

        # Single batched device_get for ALL end-of-generation scalar telemetry (replaces ~25 host syncs!)
        dev_scalars: dict[str, Any] = {
            "adv_mean": jnp.mean(adv_td_tb),
            "adv_std": jnp.std(adv_td_tb),
            "actor_gn": actor_gn,
            "actor_gn_a": actor_gn_a,
            "actor_gn_b": actor_gn_b,
            "privq_gn": privq_gn,
            "privq_gn_a": privq_gn_a,
            "privq_gn_b": privq_gn_b,
            "actor_nf": actor_nf,
            "privq_nf": privq_nf,
            "ep0_init_kl": ep0_init_kl,
            "actor_aux": actor_aux,
            "crit_aux": crit_aux,
            "tv_aux": tv_aux,
            "tv_unif_aux": tv_unif_aux,
            "fork_aux": fork_aux,
        }
        hs = jax.device_get(dev_scalars)
        adv_mean_f = float(hs["adv_mean"])
        adv_std_f = float(hs["adv_std"])
        agn_f = float(hs["actor_gn"])
        agna_f = float(hs["actor_gn_a"])
        agnb_f = float(hs["actor_gn_b"])
        cgn_f = float(hs["privq_gn"])
        cgna_f = float(hs["privq_gn_a"])
        cgnb_f = float(hs["privq_gn_b"])
        anf_b = bool(hs["actor_nf"])
        cnf_b = bool(hs["privq_nf"])
        gen_ms_f = t_gen_s * 1000.0
        self._win_gen_ms.append(gen_ms_f)
        self._win_agn.append(agn_f)
        self._win_cgn.append(cgn_f)

        metrics: dict[str, float] = {
            "gen": float(gen),
            "decisions": float(decs),
            "decisions_per_sec": float(decs) / max(t_gen_s, 1.0e-9),
            "from_scratch": False,
            "gen_s": t_gen_s,
            "gen_ms": gen_ms_f,
            "gen_ms_p95": float(np.percentile(self._win_gen_ms, 95)),
            "rollout_s": t_roll_s,
            "rollout_ms": t_roll_s * 1000.0,
            "sweep_gae_s": t_sweep_s,
            "sweep_gae_ms": t_sweep_s * 1000.0,
            "fork_s": t_fork_s,
            "fork_ms": t_fork_s * 1000.0,
            "actor_upd_s": t_actor_s,
            "ppo_ms": t_actor_s * 1000.0,
            "critic_upd_s": t_critic_s,
            "critic_ms": t_critic_s * 1000.0,
            "actor_lr": float(sched["actor_lr"]),
            "critic_lr": float(sched["critic_lr"]),
            "alpha_q": float(sched["alpha_q"]),
            "ent_scale": float(sched["ent_scale"]),
            "kl_unif": float(sched["kl_unif"]),
            "kl_old_beta": float(rl_cfg.kl_old_beta),
            "adv_mean": adv_mean_f,
            "adv_std": adv_std_f,
            "ep0_init_kl": float(hs["ep0_init_kl"]),
            "actor_grad_norm": agn_f,
            "actor_grad_norm_a": agna_f,
            "actor_grad_norm_b": agnb_f,
            "actor_grad_norm_p95": float(np.percentile(self._win_agn, 95)),
            "critic_grad_norm": cgn_f,
            "critic_grad_norm_a": cgna_f,
            "critic_grad_norm_b": cgnb_f,
            "critic_grad_norm_p95": float(np.percentile(self._win_cgn, 95)),
            "actor_nonfinite": float(anf_b),
            "critic_nonfinite": float(cnf_b),
            "nonfinite": float(anf_b or cnf_b),
            "nonfinite_steps": float(anf_b or cnf_b),
            "actor_opt_steps": float(self.actor_opt_steps),
            "critic_opt_steps": float(self.critic_opt_steps),
            "tv_opt_steps": float(self.tv_opt_steps),
            "tv_active": 1.0 if tv_active else 0.0,
            "call_rate": float(cnt_call_ch) / float(max(cnt_call_opp, 1)),
            "riichi_rate": float(cnt_riichi_ch) / float(max(cnt_riichi_opp, 1)),
            "win_chosen_rate": float(cnt_win_ch) / float(decs),
            "win_legal_rate": float(cnt_win_leg) / float(decs),
            "win_take_ratio": min(1.0, float(cnt_win_ch) / float(max(cnt_win_leg, 1))),
            "dealin_per_kyoku": float(cnt_ron) / float(max(cnt_kyoku, 1)),
            "tsumo_per_kyoku": float(cnt_tsumo) / float(max(cnt_kyoku, 1)),
            "completed_games": float(cnt_games),
            "hanchans_done": float(cnt_games),
            "hanchans_total": float(self.hanchans_total),
            "kyokus_done": float(cnt_kyoku),
            "kyokus_total": float(self.kyokus_total),
            "replay_gens_fill": float(self._replay_ring.num_gens),
        }
        if gen == 1 or (gen % 10 == 0):
            try:
                mstats = self.device.memory_stats()
                if isinstance(mstats, dict):
                    if "bytes_in_use" in mstats:
                        metrics["tpu_hbm_used_gb"] = float(mstats["bytes_in_use"]) / float(1024**3)
                    if "peak_bytes_in_use" in mstats:
                        metrics["tpu_hbm_peak_gb"] = float(mstats["peak_bytes_in_use"]) / float(1024**3)
            except Exception:
                pass
        if self._tv_ring is not None:
            metrics["tv_ring_fill"] = float(self._tv_ring.v_fill)
            metrics["tv_heldout_fill"] = float(self._tv_ring.u_fill)
            metrics["tv_verified_gen"] = float(tv_verified_this_gen)
            metrics["tv_verified_per_gen"] = float(tv_verified_this_gen)
            metrics["tv_verified_total"] = float(self._tv_ring.verified_total)
            metrics["tv_train_committed_total"] = float(self._tv_ring.v_committed_total)
            metrics["tv_heldout_committed_total"] = float(self._tv_ring.u_committed_total)
        for k, v in hs["actor_aux"].items():
            metrics[f"actor/{k}"] = float(v)
        for k, v in hs["crit_aux"].items():
            metrics[f"critic/{k}"] = float(v)
        for k, v in hs["tv_aux"].items():
            metrics[f"tv/{k}"] = float(v)
        for k, v in hs["tv_unif_aux"].items():
            metrics[f"tv_unif/{k}"] = float(v)
        for k, v in hs["fork_aux"].items():
            metrics[k] = float(v)
        if "fork_valid_n" in metrics:
            self.total_fork_pairs += int(round(metrics["fork_valid_n"]))
            metrics["fork_pairs"] = float(self.total_fork_pairs)
            metrics["valid_forks_per_mdec"] = float(self.total_fork_pairs) * 1.0e6 / float(max(self.total_decisions, 1))
        # Exact flat aliases matching clearml_v72_tailer.py expectations 1:1
        if "actor/entropy" in metrics:
            metrics["entropy"] = metrics["actor/entropy"]
            metrics["kl_ema"] = metrics["actor/kl_ema"]
            metrics["approx_kl"] = metrics["actor/approx_kl"]
            metrics["clip_frac"] = metrics["actor/clip_frac"]
            metrics["dual_clip_frac"] = metrics.get("actor/dual_clip_frac", 0.0)
            metrics["ratio_dev_mean"] = metrics.get("actor/ratio_dev_mean", 0.0)
            self._win_clip.append(metrics["clip_frac"])
            metrics["clip_frac_p95"] = float(np.percentile(self._win_clip, 95))
        if "critic/q_act_rk4_ce" in metrics:
            metrics["q_act_rk4_ce"] = metrics["critic/q_act_rk4_ce"]
            metrics["q_mse"] = metrics["critic/q_mse"]
            metrics["rank4_ce"] = metrics["critic/v_rk4_ce"]
            metrics["hlgauss"] = metrics["critic/v_hlg_ce"]
            metrics["hlgauss_ce"] = metrics["critic/v_hlg_ce"]
        if "tv/tv_q_mse" in metrics:
            metrics["tv_q_mse"] = metrics["tv/tv_q_mse"]
            metrics["tv_rk4_ce"] = metrics["tv/tv_q_rk4_ce"]
        if "tv_unif/tv_q_mse" in metrics:
            metrics["tv_unif_q_mse"] = metrics["tv_unif/tv_q_mse"]
            metrics["tv_unif_rk4_ce"] = metrics["tv_unif/tv_q_rk4_ce"]
            metrics["tv_unif_n"] = float(min(512, self._tv_ring.u_fill)) if self._tv_ring is not None else 0.0

        return (
            TrainState(
                actor=actor_p,
                actor_ema=actor_ema,
                actor_opt=actor_opt,
                privq=privq_p,
                privq_ema=privq_ema,
                privq_opt=privq_opt,
                rng_key=rng_key,
            ),
            metrics,
        )
