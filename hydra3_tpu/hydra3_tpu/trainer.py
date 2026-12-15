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
    ContiguousCriticReplayRing,
    CriticReplayGroup,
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
    device: jax.Device | None = None,
) -> TrainState:
    """Create initial TrainState committed to `device` (eliminates 166s Gen-2 recompile!)."""
    dev = device or jax.devices()[0]
    state = TrainState(
        actor=jax.tree.map(jnp.copy, actor_params),
        actor_ema=jax.tree.map(jnp.copy, actor_params),
        actor_opt=init_opt_state(actor_params, actor_cfg),
        privq=jax.tree.map(jnp.copy, privq_params),
        privq_ema=jax.tree.map(jnp.copy, privq_params),
        privq_opt=init_opt_state(privq_params, privq_cfg),
        rng_key=jax.random.key(seed),
    )
    return jax.device_put(state, dev)


def _views_to_packet_np(v: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """Zero-copy packet view assembly from 4 KiB-aligned MahCu nanobind CohortBuffers slabs."""
    return (
        v["tok_pub_u16"],
        v["priv_extra_u16"],
        v["events_u32"],
        np.asarray(v["event_lens"], dtype=np.int32),
        v["desc_compact"],
        v["cand_game_id"],
        np.asarray(v["cand_offsets"], dtype=np.int32),
        v["legal_counts"],
        v["b1_cd1_u8"],
        v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2),
        v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2),
        np.asarray(v["actor_seat"], dtype=np.int32),
    )


def _extract_call_riichi_opp(v: dict[str, Any], Bc: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact pre-step call/riichi opportunity flags from desc_compact (mahcu_tpu_pool.hpp:415-418)."""
    gid = v["cand_game_id"]
    knd = v["desc_compact"][:, 1]
    valid = gid < Bc
    call_opp = np.zeros((Bc,), dtype=np.uint8)
    riichi_opp = np.zeros((Bc,), dtype=np.uint8)
    cg = gid[valid & (knd >= 4) & (knd <= 6)]
    if cg.size:
        call_opp[cg] = 1
    rg = gid[valid & (knd == 3)]
    if rg.size:
        riichi_opp[rg] = 1
    return call_opp, riichi_opp


def _put_packet(np_pkt: tuple[np.ndarray, ...], device: jax.Device) -> CohortPacket:
    if device.platform == "cpu":
        d = jax.device_put(np_pkt, device, may_alias=False)
    else:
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
        self.u4 = jax.device_put(jnp.asarray(self.u4_np, dtype=jnp.float32), self.device)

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
        self._replay_ring = ContiguousCriticReplayRing(rl_cfg.critic_replay_gens, n_grp_total)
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
        # Static TV & CRN fork shapes for unified zero-recompile critic_mb_step
        self._tv_bs = (
            min(self._tv_ring.cap, max(1, int(rl_cfg.tv_batch_size)))
            if self._tv_ring is not None
            else 0
        )
        self._tv_min_fill = (
            min(self._tv_ring.cap, max(self._tv_bs, int(rl_cfg.tv_min_fill)))
            if self._tv_ring is not None
            else 0
        )
        self._has_tv_feature = (self._tv_ring is not None) and (rl_cfg.tv_critic_weight > 0.0)
        self._has_fork_feature = rl_cfg.fork_max_count > 0
        if self._has_fork_feature:
            fw = min(max(1, rl_cfg.fork_waves), n_steps)
            fn_w = max(1, rl_cfg.fork_max_count // fw)
            self._fork_actual_pairs = fw * fn_w
        else:
            self._fork_actual_pairs = 0
        self._dummy_fork_cache: tuple[jax.Array, ...] | None = None

        # Pre-stacked 6L rollout weight caches (avoid redundant repacking between eval/sweep/gens)
        self._privq_ro_cache: tuple[ParamsDict, Any] | None = None
        self._actor_ema_ro_cache: tuple[ParamsDict, Any] | None = None
        self._opp_ro_cache: tuple[ParamsDict, Any] | None = None
        self._compile_fns()

    def _with_actor_ro(self, params: ParamsDict, *, cache_kind: str = "") -> ParamsDict:
        p = jax.device_put(params, self.device)
        if self._pack_actor_ro is None:
            return p
        if cache_kind == "actor_ema":
            if self._actor_ema_ro_cache is not None and self._actor_ema_ro_cache[0] is params:
                return {**p, "_stacked_rollout_w": self._actor_ema_ro_cache[1]}
            packed = self._pack_actor_ro(p)
            self._actor_ema_ro_cache = (params, packed)
            return {**p, "_stacked_rollout_w": packed}
        if cache_kind == "opp":
            if self._opp_ro_cache is not None and self._opp_ro_cache[0] is params:
                return {**p, "_stacked_rollout_w": self._opp_ro_cache[1]}
            packed = self._pack_actor_ro(p)
            self._opp_ro_cache = (params, packed)
            return {**p, "_stacked_rollout_w": packed}
        return {**p, "_stacked_rollout_w": self._pack_actor_ro(p)}

    def _with_privq_ro(self, params: ParamsDict) -> ParamsDict:
        p = jax.device_put(params, self.device)
        if self._pack_privq_ro is None:
            return p
        if self._privq_ro_cache is not None and self._privq_ro_cache[0] is params:
            return {**p, "_stacked_rollout_w": self._privq_ro_cache[1]}
        packed = self._pack_privq_ro(p)
        self._privq_ro_cache = (params, packed)
        return {**p, "_stacked_rollout_w": packed}

    def _get_dummy_fork_batch(self) -> tuple[jax.Array, ...]:
        if self._dummy_fork_cache is None:
            P = self._fork_actual_pairs
            raw = (
                np.zeros((P, 39, 96), dtype=np.uint16),
                np.zeros((P, 39, 8), dtype=np.uint16),
                np.zeros((P, 72), dtype=np.uint32),
                np.zeros((P,), dtype=np.int32),
                np.full((P, 16), -1, dtype=np.int8),
                np.full((P, 16), -1, dtype=np.int8),
                np.zeros((P,), dtype=np.float32),
                np.zeros((P,), dtype=np.bool_),
                np.zeros((P,), dtype=np.bool_),
            )
            d = jax.device_put(raw, self.device)
            self._dummy_fork_cache = (
                lax.bitcast_convert_type(d[0], jnp.bfloat16),
                lax.bitcast_convert_type(d[1], jnp.bfloat16),
                d[2], d[3], d[4], d[5], d[6], d[7], d[8],
            )
        return self._dummy_fork_cache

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
        n_grp_total = n_steps // K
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

        # Rank 5: Bit-identical active_b compaction cap for actor_ema sweep.
        # B_micro=2048 -> B_act=1536 (aligned to 128/256/512/24); lax.cond falls back to B_micro on overflow.
        if B_micro >= 256:
            B_act = min(B_micro, ((int(math.ceil(B_micro * 0.75)) + 127) // 128) * 128)
        elif B_micro >= 16:
            B_act = min(B_micro, ((int(math.ceil(B_micro * 0.75)) + 3) // 4) * 4)
        else:
            B_act = B_micro
        use_compact_ema = B_act < B_micro
        self._sweep_b_act = B_act

        @jax.jit
        def stack_and_pack_rollout_fn(
            flat_pkts: tuple[CohortPacket, ...],
            flat_ch: tuple[jax.Array, ...],
            flat_old: tuple[jax.Array, ...],
            flat_hero: tuple[jax.Array, ...],
        ) -> tuple[CohortPacket, jax.Array, jax.Array, jax.Array]:
            """Stack all N_steps rollout packets and pack into [n_grp_total, B_micro, ...] in ONE JIT."""
            pkt_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_pkts)
            ch_ns = jnp.stack(flat_ch, axis=0)      # [N_steps, Bc]
            old_ns = jnp.stack(flat_old, axis=0)    # [N_steps, Bc, 32]
            hero_ns = jnp.stack(flat_hero, axis=0)  # [N_steps, Bc]

            M = pkt_ns.desc_compact.shape[1]
            k_ar = jnp.arange(K, dtype=jnp.int32)[None, :, None]  # [1, K, 1]

            gid_gk = pkt_ns.cand_game_id.reshape(n_grp_total, K, M).astype(jnp.int32)
            gid_packed = jnp.where(gid_gk < Bc, gid_gk + k_ar * Bc, K * Bc).reshape(n_grp_total, K * M)
            offs_packed = (
                pkt_ns.cand_offsets.reshape(n_grp_total, K, Bc).astype(jnp.int32) + k_ar * M
            ).reshape(n_grp_total, B_micro)
            ch_packed = (
                ch_ns.reshape(n_grp_total, K, Bc).astype(jnp.int32) + k_ar * M
            ).reshape(n_grp_total, B_micro)

            pkts_all = CohortPacket(
                tok_pub_bf16=pkt_ns.tok_pub_bf16.reshape(n_grp_total, B_micro, 39, 96),
                priv_extra_bf16=pkt_ns.priv_extra_bf16.reshape(n_grp_total, B_micro, 39, 8),
                events_u32=pkt_ns.events_u32.reshape(n_grp_total, B_micro, 72),
                event_lens=pkt_ns.event_lens.reshape(n_grp_total, B_micro),
                desc_compact=pkt_ns.desc_compact.reshape(n_grp_total, K * M, 16),
                cand_game_id=gid_packed,
                cand_offsets=offs_packed,
                legal_counts=pkt_ns.legal_counts.reshape(n_grp_total, B_micro),
                b1_cd1_u8=pkt_ns.b1_cd1_u8.reshape(n_grp_total, B_micro, 4, 37),
                b2_wait_u32=pkt_ns.b2_wait_u32.reshape(n_grp_total, B_micro, 3, 2),
                b2_danger_u32=pkt_ns.b2_danger_u32.reshape(n_grp_total, B_micro, 3, 2),
                actor_seat=pkt_ns.actor_seat.reshape(n_grp_total, B_micro),
            )
            return (
                pkts_all,
                ch_packed,
                old_ns.reshape(n_grp_total, B_micro, 32),
                hero_ns.reshape(n_grp_total, B_micro),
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

        def _sweep_one_group(
            actor_ema: ParamsDict,
            privq_ema: ParamsDict,
            pkt_m: CohortPacket,
            ch_m: jax.Array,
            old_m: jax.Array,   # [B_micro, 32] f32
            hero_m: jax.Array,  # [B_micro] bool
            need_actor_ema: jax.Array,  # scalar bool
        ):
            """Bit-identical active_b-compacted actor_ema + full Split-Stem PrivQ sweep."""
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            lc_i32 = pkt_m.legal_counts.astype(jnp.int32)
            valid_bk = slot_k < lc_i32[:, None]
            active_b = (lc_i32 >= 2) & hero_m.astype(jnp.bool_)

            def _run_actor_ema(_):
                def _full_actor_ema(_):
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
                    ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
                    lp = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)
                    return jnp.where(active_b[:, None], lp, 0.0)

                if use_compact_ema:
                    n_act = jnp.sum(active_b.astype(jnp.int32))
                    fits = n_act <= B_act

                    def _compact_actor_ema(_):
                        idx_a = jnp.argsort((~active_b).astype(jnp.int32))[:B_act]
                        lc_sub = pkt_m.legal_counts[idx_a]
                        a_sub = forward_model(
                            actor_ema,
                            actor_cfg,
                            pkt_m.tok_pub_bf16[idx_a],
                            events_u32=pkt_m.events_u32[idx_a],
                            event_lens=pkt_m.event_lens[idx_a],
                            desc_i8=pkt_m.desc_compact,
                            cand_game_id=pkt_m.cand_game_id,
                            cand_offsets=pkt_m.cand_offsets[idx_a],
                            legal_counts=lc_sub,
                            return_dense_bk=True,
                            skip_value_head=True,
                            skip_belief_heads=True,
                            kernel_ops=rkops,
                        ).action_logits
                        valid_sub = slot_k < lc_sub.astype(jnp.int32)[:, None]
                        lp_sub = jnp.where(
                            valid_sub,
                            jax.nn.log_softmax(jnp.where(valid_sub, a_sub, -1.0e30), axis=-1),
                            -1.0e30,
                        )
                        lp_full = jnp.zeros((B_micro, 32), dtype=jnp.float32).at[idx_a].set(lp_sub)
                        return jnp.where(active_b[:, None], lp_full, 0.0)

                    return lax.cond(fits, _compact_actor_ema, _full_actor_ema, None)
                return _full_actor_ema(None)

            ema_lp_bk = lax.cond(
                need_actor_ema,
                _run_actor_ema,
                lambda _: jnp.zeros((B_micro, 32), dtype=jnp.float32),
                None,
            )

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
            return ema_lp_bk, q_priv_bk, v_exp_m, q_ch_m

        @jax.jit
        def sweep_group_fn(
            actor_ema: ParamsDict,
            privq_ema: ParamsDict,
            pkt_m: CohortPacket,
            ch_m: jax.Array,
            old_m: jax.Array,
            hero_m: jax.Array,
        ):
            """Single-group compacted sweep helper (exposed for direct parity verification)."""
            ema_lp, q_bk, ve, qc = _sweep_one_group(
                actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, jnp.bool_(True)
            )
            return ema_lp, q_bk, ve.reshape(K, Bc), qc.reshape(K, Bc)

        @jax.jit
        def sweep_and_gae_fn(
            actor_ema: ParamsDict,
            privq_ema: ParamsDict,
            pkts_all: CohortPacket,   # [n_grp_total, B_micro, ...]
            ch_all: jax.Array,        # [n_grp_total, B_micro] i32
            old_all: jax.Array,       # [n_grp_total, B_micro, 32] f32
            hero_all: jax.Array,      # [n_grp_total, B_micro] bool
            outcomes_tb: StepOutcome, # [n_steps, Bc, ...]
            boot_tok_pub: jax.Array,  # [C, Bc, 39, 96] bf16
            boot_priv_ex: jax.Array,  # [C, Bc, 39, 8] bf16
            boot_events: jax.Array,   # [C, Bc, 72] u32
            boot_lens: jax.Array,     # [C, Bc] i32
            boot_seat: jax.Array,     # [C, Bc] i32
            need_actor_ema: jax.Array,  # scalar bool
        ):
            """Fused lax.scan Dual-EMA Sweep + Boot + Semi-MDP GAE + Critic Slab in ONE HLO!"""

            def _sweep_body(_, xs):
                pkt_m, ch_m, old_m, hero_m = xs
                return None, _sweep_one_group(
                    actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, need_actor_ema
                )

            _, (ema_all, q_all, v_exp_g, q_ch_g) = lax.scan(
                _sweep_body, None, (pkts_all, ch_all, old_all, hero_all)
            )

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

            actor_seat_ns = pkts_all.actor_seat.reshape(n_steps, Bc)
            v_exp_all = v_exp_g.reshape(n_steps, Bc)
            q_ch_all = q_ch_g.reshape(n_steps, Bc)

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

            adv_td_tb = _unmerge_c(gae_out.adv_td)
            returns_tb = _unmerge_c(gae_out.returns)
            rk4_tgt_tb = _unmerge_c(gae_out.rank4_soft_tgt)
            hlg_tgt_tb = _unmerge_c(gae_out.hlgauss_tgt)
            hlg_mask_tb = _unmerge_c(gae_out.hlgauss_mask)

            adv_all = adv_td_tb.reshape(n_grp_total, B_micro)
            ret_all = returns_tb.reshape(n_grp_total, B_micro)
            rk4_all = rk4_tgt_tb.reshape(n_grp_total, B_micro, 4, 4)
            hlg_all = hlg_tgt_tb.reshape(n_grp_total, B_micro)
            hlgm_all = hlg_mask_tb.reshape(n_grp_total, B_micro)

            chosen_desc_all = jax.vmap(lambda d, ch: d[ch])(pkts_all.desc_compact, ch_all)
            crit_slab = CriticReplayGroup(
                tok_pub_bf16=pkts_all.tok_pub_bf16,
                priv_extra_bf16=pkts_all.priv_extra_bf16,
                events_u32=pkts_all.events_u32,
                event_lens=pkts_all.event_lens,
                chosen_desc_i8=chosen_desc_all,
                returns=ret_all,
                rank4_soft_tgt=rk4_all,
                hlgauss_tgt=hlg_all,
                hlgauss_mask=hlgm_all,
            )
            return (
                ema_all,
                q_all,
                adv_all,
                rk4_all,
                hlg_all,
                hlgm_all,
                crit_slab,
                jnp.mean(adv_td_tb),
                jnp.std(adv_td_tb),
            )

        @jax.jit(donate_argnums=(0, 1))
        def actor_mb_step_fn(
            actor_params: ParamsDict,
            actor_opt: OptState,
            pkts_all: CohortPacket,   # [n_grp_total, B_micro, ...]
            ch_all: jax.Array,        # [n_grp_total, B_micro]
            old_all: jax.Array,       # [n_grp_total, B_micro, 32]
            ema_all: jax.Array,       # [n_grp_total, B_micro, 32]
            q_all: jax.Array,         # [n_grp_total, B_micro, 32]
            hero_all: jax.Array,      # [n_grp_total, B_micro]
            adv_all: jax.Array,       # [n_grp_total, B_micro]
            rk4_all: jax.Array,       # [n_grp_total, B_micro, 4, 4]
            hlg_all: jax.Array,       # [n_grp_total, B_micro]
            hlgm_all: jax.Array,      # [n_grp_total, B_micro]
            mb_start: jax.Array,      # scalar i32 (mb * n_grp_mb)
            alpha_q: jax.Array,
            ent_scale: jax.Array,
            kl_unif: jax.Array,
            lr: jax.Array,
        ):
            """Zero-copy lax.scan microbatch accumulation + MuonV72/Cautious-AdamW step in ONE HLO!"""
            grp_indices = jnp.arange(n_grp_mb, dtype=jnp.int32) + mb_start

            def _scan_body(g_acc, g_idx: jax.Array):
                pkt_m = jax.tree.map(lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False), pkts_all)
                ch_m = lax.dynamic_index_in_dim(ch_all, g_idx, axis=0, keepdims=False)
                old_m = lax.dynamic_index_in_dim(old_all, g_idx, axis=0, keepdims=False)
                ema_m = lax.dynamic_index_in_dim(ema_all, g_idx, axis=0, keepdims=False)
                q_m = lax.dynamic_index_in_dim(q_all, g_idx, axis=0, keepdims=False)
                hero_m = lax.dynamic_index_in_dim(hero_all, g_idx, axis=0, keepdims=False)
                adv_m = lax.dynamic_index_in_dim(adv_all, g_idx, axis=0, keepdims=False)
                rk4_m = lax.dynamic_index_in_dim(rk4_all, g_idx, axis=0, keepdims=False)
                hlg_m = lax.dynamic_index_in_dim(hlg_all, g_idx, axis=0, keepdims=False)
                hlgm_m = lax.dynamic_index_in_dim(hlgm_all, g_idx, axis=0, keepdims=False)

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
                        adv_td=adv_m,
                        hero_mask=hero_m,
                        rank4_soft_tgt=rk4_m,
                        hlgauss_tgt=hlg_m,
                        hlgauss_mask=hlgm_m,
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
            g_acc, aux_stack = lax.scan(_scan_body, g_init, grp_indices)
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

        has_tv_feature = self._has_tv_feature
        has_fork_feature = self._has_fork_feature
        tv_bs = self._tv_bs
        max_tv_passes = max(1, int(rl_cfg.tv_critic_passes))

        @jax.jit(donate_argnums=(0, 1))
        def critic_mb_step_fn(
            privq_params: ParamsDict,
            privq_opt: OptState,
            crit_slab: CriticReplayGroup,       # [S_total, B_micro, ...] contiguous HBM slab
            grp_indices: jax.Array,             # [n_grp_mb] i32
            lr: jax.Array,
            tv_ring: tuple[jax.Array, ...] | None,   # fixed [cap, ...] HBM ring or None
            tv_fill: jax.Array,                 # scalar i32
            tv_active: jax.Array,               # scalar bool
            tv_rng_key: jax.Array,              # PRNG key
            tv_n_passes: jax.Array,             # scalar i32
            tv_weight: jax.Array,               # scalar f32
            fork_batch: tuple[jax.Array, ...] | None,  # fixed [P, ...] or None
            has_fork: jax.Array,                # scalar bool
            fork_weight: jax.Array,             # scalar f32
        ):
            """Unified ZERO-RECOMPILE Critic step: slab lax.scan + on-TPU G1-TV + CRN Forks + MuonV72!"""

            def _scan_body(g_acc, g_idx: jax.Array):
                cg = jax.tree.map(lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False), crit_slab)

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
            g_acc, aux_stack = lax.scan(_scan_body, g_init, grp_indices)
            mb_aux = jax.tree.map(lambda x: jnp.mean(x, axis=0), aux_stack)

            if has_tv_feature:
                assert tv_ring is not None

                def _tv_one_pass(g_cur, k_p):
                    idx = jax.random.randint(
                        k_p, shape=(tv_bs,), minval=0, maxval=jnp.maximum(tv_fill, 1), dtype=jnp.int32
                    )

                    def _tv_loss(p):
                        return privq_tv_loss(
                            p, privq_cfg, rl_cfg,
                            tokens_priv_bf16=tv_ring[0][idx],
                            tokens_priv_extra_bf16=tv_ring[1][idx],
                            events_u32=tv_ring[2][idx],
                            event_lens=tv_ring[3][idx],
                            chosen_desc_i8=tv_ring[4][idx],
                            term_returns=tv_ring[5][idx],
                            term_rank4_onehot=tv_ring[6][idx],
                            u4=u4,
                            kernel_ops=kops,
                        )

                    (_, t_aux), t_grads = jax.value_and_grad(_tv_loss, has_aux=True)(privq_params)
                    return jax.tree.map(lambda a, g: a + g * tv_weight, g_cur, t_grads), t_aux

                def _do_tv(g_a):
                    if max_tv_passes <= 1:
                        return _tv_one_pass(g_a, tv_rng_key)
                    z = jnp.float32(0.0)
                    aux_init = {"tv_q_mse": z, "tv_q_rk4_ce": z, "tv_v_rk4_ce": z}

                    def _tv_loop(i, carry):
                        g_c, a_sum = carry
                        g_n, t_aux = _tv_one_pass(g_c, jax.random.fold_in(tv_rng_key, i))
                        return g_n, jax.tree.map(lambda s, x: s + x, a_sum, t_aux)

                    g_out, aux_tot = lax.fori_loop(0, tv_n_passes, _tv_loop, (g_a, aux_init))
                    inv_p = jnp.float32(1.0) / jnp.maximum(tv_n_passes.astype(jnp.float32), 1.0)
                    return g_out, jax.tree.map(lambda s: s * inv_p, aux_tot)

                def _skip_tv(g_a):
                    z = jnp.float32(0.0)
                    return g_a, {"tv_q_mse": z, "tv_q_rk4_ce": z, "tv_v_rk4_ce": z}

                g_acc, tv_aux = lax.cond(tv_active, _do_tv, _skip_tv, g_acc)
            else:
                tv_aux = {}

            if has_fork_feature:
                assert fork_batch is not None

                def _do_fork(g_a):
                    def _fork_loss(p):
                        return privq_fork_pair_loss(
                            p, privq_cfg, rl_cfg,
                            tokens_priv_bf16=fork_batch[0],
                            tokens_priv_extra_bf16=fork_batch[1],
                            events_u32=fork_batch[2],
                            event_lens=fork_batch[3],
                            desc_ch_i8=fork_batch[4],
                            desc_alt_i8=fork_batch[5],
                            dg_target=fork_batch[6],
                            valid_pair=fork_batch[7],
                            unif_mask=fork_batch[8],
                            u4=u4,
                            kernel_ops=kops,
                        )

                    (_, f_aux), f_grads = jax.value_and_grad(_fork_loss, has_aux=True)(privq_params)
                    return jax.tree.map(lambda a, g: a + g * fork_weight, g_a, f_grads), f_aux

                def _skip_fork(g_a):
                    z = jnp.float32(0.0)
                    return g_a, {
                        "fork_loss": z,
                        "fork_sign_acc": z,
                        "strat_fork_sign_acc": z,
                        "fork_gap_slope": z,
                        "fork_valid_n": z,
                        "fork_unif_valid": z,
                        "fork_strat_valid": z,
                    }

                g_acc, fork_aux = lax.cond(has_fork, _do_fork, _skip_fork, g_acc)
            else:
                fork_aux = {}

            new_p, new_opt, om = optimizer_step(
                privq_params, g_acc, privq_opt, privq_cfg,
                lr=lr, region_b_wd=rl_cfg.critic_wd, rl_cfg=rl_cfg,
            )
            return (
                new_p,
                new_opt,
                mb_aux,
                tv_aux,
                fork_aux,
                om.grad_norm_total,
                om.grad_norm_region_a,
                om.grad_norm_region_b,
                om.nonfinite,
            )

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

        self._stack_and_pack_rollout = stack_and_pack_rollout_fn
        self._rollout_step = rollout_step_fn
        self._rollout_step_league = rollout_step_league_fn
        self._sweep_group = sweep_group_fn
        self._sweep_and_gae = sweep_and_gae_fn
        self._actor_mb_step = actor_mb_step_fn
        self._critic_mb_step = critic_mb_step_fn
        self._tv_unif_eval = tv_unif_eval_fn
        self._fork_policy_step = fork_policy_step_fn
        self._fork_privq_root = fork_privq_root_fn
        self._fork_greedy_step = fork_greedy_step_fn
        self._fork_boot_val = fork_boot_val_fn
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
        is_cpu = self.device.platform == "cpu"
        raw_d0 = (
            v0["tok_pub_u16"], v0["priv_extra_u16"],
            v0["events_u32"], np.asarray(v0["event_lens"], dtype=np.int32),
            v0["desc_compact"], v0["cand_game_id"],
            np.asarray(v0["cand_offsets"], dtype=np.int32), np.asarray(v0["legal_counts"], dtype=np.int32),
        )
        d0 = jax.device_put(raw_d0, self.device, may_alias=False) if is_cpu else jax.device_put(raw_d0, self.device)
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
            raw_df = (
                vf["tok_pub_u16"], vf["events_u32"], np.asarray(vf["event_lens"], dtype=np.int32),
                vf["desc_compact"], vf["cand_game_id"],
                np.asarray(vf["cand_offsets"], dtype=np.int32), np.asarray(vf["legal_counts"], dtype=np.int32),
            )
            df = jax.device_put(raw_df, self.device, may_alias=False) if is_cpu else jax.device_put(raw_df, self.device)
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
        raw_db = (
            vend["tok_pub_u16"], vend["priv_extra_u16"],
            vend["events_u32"], np.asarray(vend["event_lens"], dtype=np.int32),
            np.asarray(vend["actor_seat"], dtype=np.int32), hero_seat_512,
        )
        db = jax.device_put(raw_db, self.device, may_alias=False) if is_cpu else jax.device_put(raw_db, self.device)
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

        cur_dev = [_put_packet(_views_to_packet_np(pool.views(c)), self.device) for c in range(C)]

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
        opp_ro = self._with_actor_ro(league_opp, cache_kind="opp") if use_league else None
        pending_tpu: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None] = [None] * C
        pending_tick: list[tuple[int, int] | None] = [None] * C

        def _capture_and_step(cohort_idx: int, ch_local_np: np.ndarray, tick_tc: tuple[int, int] | None) -> None:
            nonlocal cnt_call_opp, cnt_call_ch, cnt_riichi_opp, cnt_riichi_ch
            nonlocal cnt_win_leg, cnt_win_ch, cnt_ron, cnt_tsumo, cnt_kyoku, cnt_games, tv_verified_this_gen
            v_cur = pool.views(cohort_idx)
            flat_ch = np.asarray(v_cur["cand_offsets"], dtype=np.int32) + ch_local_np
            act_arr = v_cur["cand_action_id"][flat_ch].astype(np.int32)
            if tick_tc is not None and tick_tc in fork_sel_map:
                w_i, sel_i = fork_sel_map[tick_tc]
                d_off = w_i * fork_n_per_wave
                fork_ref_action_ids[d_off : d_off + sel_i.size] = act_arr[sel_i]

            # Capture G1-TV pending snapshots directly from zero-copy pre-step CohortBuffers views
            # BEFORE pool.step_and_encode overwrites the slab (eliminates 588 MB/gen host memcpy!).
            if self._tv_ring is not None:
                pre_call_opp, pre_riichi_opp = _extract_call_riichi_opp(v_cur, Bc)
                ch_desc_b = v_cur["desc_compact"][flat_ch]  # [Bc, 16] i8
                self._tv_ring.capture_step(
                    cohort_idx,
                    v_cur["tok_pub_u16"],
                    v_cur["priv_extra_u16"],
                    v_cur["events_u32"],
                    np.asarray(v_cur["event_lens"], dtype=np.int32),
                    ch_desc_b,
                    np.asarray(v_cur["actor_seat"], dtype=np.int32),
                    v_cur["legal_counts"],
                    pre_call_opp,
                    pre_riichi_opp,
                )

            pool.step_and_encode(cohort_idx, act_arr, True, True)
            v_next = pool.views(cohort_idx)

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

            cur_dev[cohort_idx] = _put_packet(_views_to_packet_np(v_next), self.device)

        for t_idx in range(T):
            for c in range(C):
                # Capture rollout-wide fork snapshots BEFORE stepping cohort c at scheduled wave ticks!
                if do_forks and (t_idx, c) in fork_schedule:
                    w_idx = fork_schedule[(t_idx, c)]
                    v_c = pool.views(c)
                    lcs_now = v_c["legal_counts"]
                    elig = np.flatnonzero(lcs_now >= 2)
                    if elig.size >= fork_n_per_wave:
                        n_unif = max(1, fork_n_per_wave // 4)
                        n_strat = fork_n_per_wave - n_unif
                        u_sel = fork_rng.choice(elig, size=n_unif, replace=False)
                        rem = np.setdiff1d(elig, u_sel, assume_unique=True)
                        if rem.size >= n_strat and n_strat > 0:
                            call_c, rii_c = _extract_call_riichi_opp(v_c, Bc)
                            w_p = 1.0 + 3.0 * rii_c[rem].astype(np.float64) + 2.0 * call_c[rem].astype(np.float64)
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

        # 1. Rank 5: Fused pack + lax.scan Dual-EMA Sweep (active_b compacted) + Boot/GAE + Critic Slab!
        t_sw0 = time.perf_counter()
        actor_ema_ro = self._with_actor_ro(state.actor_ema, cache_kind="actor_ema")
        privq_ema_ro = self._with_privq_ro(state.privq_ema)

        flat_pkts = tuple(p for c in range(C) for p in pkts_c[c])
        flat_outs_np = [o for c in range(C) for o in outs_np_c[c]]
        flat_ch = tuple(x for c in range(C) for x in ch_flat_c[c])
        flat_old = tuple(x for c in range(C) for x in old_lp_c[c])
        flat_hero = tuple(x for c in range(C) for x in hero_c[c])

        pkts_all, ch_all, old_all, hero_all = self._stack_and_pack_rollout(
            flat_pkts, flat_ch, flat_old, flat_hero
        )
        # Drop per-tick rollout lists early so ~585 MB of unstacked buffers can be reclaimed
        del pkts_c, ch_flat_c, old_lp_c, hero_c, flat_pkts, flat_ch, flat_old, flat_hero

        out_dev = jax.device_put(
            (
                np.stack([o[0] for o in flat_outs_np], axis=0),
                np.stack([o[1] for o in flat_outs_np], axis=0),
                np.stack([o[2] for o in flat_outs_np], axis=0),
                np.stack([o[3] for o in flat_outs_np], axis=0),
            ),
            self.device,
        )
        outcomes_tb = StepOutcome(
            term_done=out_dev[0], kyoku_done=out_dev[1], term_rank4=out_dev[2], ds4_pts=out_dev[3]
        )

        boot_tok_pub = jnp.stack([cur_dev[c].tok_pub_bf16 for c in range(C)], axis=0)
        boot_priv_ex = jnp.stack([cur_dev[c].priv_extra_bf16 for c in range(C)], axis=0)
        boot_events = jnp.stack([cur_dev[c].events_u32 for c in range(C)], axis=0)
        boot_lens = jnp.stack([cur_dev[c].event_lens for c in range(C)], axis=0)
        boot_seat = jnp.stack([cur_dev[c].actor_seat for c in range(C)], axis=0)
        need_actor_ema_d = jax.device_put(np.bool_(not sched["critic_only"]), self.device)

        (
            ema_all,
            q_all,
            adv_all,
            rk4_all,
            hlg_all,
            hlgm_all,
            crit_slab,
            adv_mean_d,
            adv_std_d,
        ) = self._sweep_and_gae(
            actor_ema_ro,
            privq_ema_ro,
            pkts_all,
            ch_all,
            old_all,
            hero_all,
            outcomes_tb,
            boot_tok_pub,
            boot_priv_ex,
            boot_events,
            boot_lens,
            boot_seat,
            need_actor_ema_d,
        )
        jax.block_until_ready(adv_mean_d)
        t_sweep_s = time.perf_counter() - t_sw0

        # 1b. Optional Rollout-Wide Cross-Kyoku CRN Counterfactual Forks
        t_fk0 = time.perf_counter()
        fork_batch = None
        if do_forks and actual_pairs > 0:
            fork_batch = self._run_crn_forks(
                actor_ema_ro, privq_ema_ro, pool, gen, actual_pairs, fork_unif_mask, fork_ref_action_ids
            )
        t_fork_s = time.perf_counter() - t_fk0

        # 2. Actor PPO + Aux updates (Zero-copy lax.scan + optimizer_step inside ONE compiled HLO!)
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
            a_lr, a_aq, a_es, a_ku = jax.device_put(
                (
                    np.float32(sched["actor_lr"]),
                    np.float32(sched["alpha_q"]),
                    np.float32(sched["ent_scale"]),
                    np.float32(sched["kl_unif"]),
                ),
                self.device,
            )
            mb_starts = [jax.device_put(np.int32(mb * n_grp_mb), self.device) for mb in range(n_mb)]
            for ep in range(rl_cfg.ppo_epochs):
                for mb in range(n_mb):
                    actor_p, actor_opt, mb_aux, gn_e, gna_e, gnb_e, nf_e = self._actor_mb_step(
                        actor_p,
                        actor_opt,
                        pkts_all,
                        ch_all,
                        old_all,
                        ema_all,
                        q_all,
                        hero_all,
                        adv_all,
                        rk4_all,
                        hlg_all,
                        hlgm_all,
                        mb_starts[mb],
                        a_aq,
                        a_es,
                        a_ku,
                        a_lr,
                    )
                    if ep == 0 and mb == 0:
                        ep0_init_kl = mb_aux["approx_kl"]
                    self.actor_opt_steps += 1
                    actor_aux = mb_aux
                    actor_gn = jnp.maximum(actor_gn, gn_e)
                    actor_gn_a = jnp.maximum(actor_gn_a, gna_e)
                    actor_gn_b = jnp.maximum(actor_gn_b, gnb_e)
                    actor_nf = actor_nf | nf_e
        # Free Actor-only rollout slabs immediately before Critic / Replay updates
        del pkts_all, ch_all, old_all, ema_all, q_all, hero_all, adv_all, rk4_all, hlg_all, hlgm_all
        jax.block_until_ready(actor_p)
        t_actor_s = time.perf_counter() - t_act0

        # 3. Rank 6: PrivQCritic updates (Contiguous HBM Replay Slab + On-HBM Delta-Synced G1-TV + Unified JIT!)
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

        # P1.1: Strictly decoupled TV batch size & activation threshold from pack_steps!
        tv_active = (
            self._has_tv_feature
            and (self._tv_ring is not None)
            and (self._tv_ring.v_fill >= self._tv_min_fill)
        )
        tv_passes = max(1, int(rl_cfg.tv_critic_passes))
        eff_critic_epochs = rl_cfg.critic_epochs if rl_cfg.critic_epochs > 0 else rl_cfg.ppo_epochs

        # Sync ONLY newly committed training TV entries (~4.3 MB/gen) into fixed [cap, ...] HBM ring!
        tv_ring_dev = (
            self._tv_ring.sync_verified_to_device(self.device)
            if (self._has_tv_feature and self._tv_ring is not None)
            else None
        )
        tv_fill_i = max(1, self._tv_ring.v_fill) if self._tv_ring is not None else 1

        c_lr, tv_fill_d, tv_active_d, tv_w_d, tv_np_onpol_d, tv_np_rep_d, fork_w_d, false_d, true_d = jax.device_put(
            (
                np.float32(sched["critic_lr"]),
                np.int32(tv_fill_i),
                np.bool_(tv_active),
                np.float32(rl_cfg.tv_critic_weight / float(tv_passes)),
                np.int32(tv_passes),
                np.int32(1),
                np.float32(rl_cfg.fork_pair_weight),
                np.bool_(False),
                np.bool_(True),
            ),
            self.device,
        )
        dummy_fork_dev = self._get_dummy_fork_batch() if self._has_fork_feature else None

        # Push current generation into contiguous HBM Replay Slab BEFORE critic loop so BOTH
        # on-policy and replay minibatches index the EXACT SAME static-shape HBM slab (0 copies)!
        if rl_cfg.critic_replay_gens > 0:
            onpol_slot = self._replay_ring.push_generation_slab(crit_slab, self.device)
            del crit_slab
            assert self._replay_ring.slab is not None
            crit_source_slab = self._replay_ring.slab
            onpol_base = onpol_slot * n_grp_total
        else:
            crit_source_slab = crit_slab
            onpol_base = 0

        onpol_mb_indices = [
            jax.device_put(
                np.arange(onpol_base + mb * n_grp_mb, onpol_base + (mb + 1) * n_grp_mb, dtype=np.int32),
                self.device,
            )
            for mb in range(n_mb)
        ]

        for ep in range(eff_critic_epochs):
            for mb in range(n_mb):
                has_fork_here = (fork_batch is not None) and (ep == 0) and (mb == n_mb - 1)
                # Exact 1:1 parity with CUDA v72_rl_trainer.cu:3652: co-accumulate G1-TV ONCE per
                # generation (on the final live critic step), NOT on all 5 live+replay steps (which
                # caused 28.8x ring oversampling & tv_train=0.956 vs tv_unif=1.158 memorization!).
                has_tv_here = tv_active and (ep == eff_critic_epochs - 1) and (mb == n_mb - 1)
                if has_tv_here:
                    rng_key, tv_key = jax.random.split(rng_key)
                else:
                    tv_key = rng_key
                fk_in = fork_batch if has_fork_here else dummy_fork_dev
                fk_flag = true_d if has_fork_here else false_d
                tv_flag = true_d if has_tv_here else false_d

                (
                    privq_p,
                    privq_opt,
                    crit_aux,
                    tv_aux_step,
                    fork_aux_step,
                    gn_c,
                    gna_c,
                    gnb_c,
                    nf_c,
                ) = self._critic_mb_step(
                    privq_p,
                    privq_opt,
                    crit_source_slab,
                    onpol_mb_indices[mb],
                    c_lr,
                    tv_ring_dev,
                    tv_fill_d,
                    tv_flag,
                    tv_key,
                    tv_np_onpol_d,
                    tv_w_d,
                    fk_in,
                    fk_flag,
                    fork_w_d,
                )
                if has_tv_here:
                    tv_aux = tv_aux_step
                    self.tv_opt_steps += 1
                if has_fork_here:
                    fork_aux = fork_aux_step
                self.critic_opt_steps += 1
                privq_gn = jnp.maximum(privq_gn, gn_c)
                privq_gn_a = jnp.maximum(privq_gn_a, gna_c)
                privq_gn_b = jnp.maximum(privq_gn_b, gnb_c)
                privq_nf = privq_nf | nf_c

        # Zero-Copy On-HBM Shuffled Critic Experience Replay (same unified HLO, 0 _stack_slice!)
        # Note: TV is strictly disabled on replay passes (1x/gen parity with CUDA).
        if rl_cfg.critic_replay_gens > 0 and rl_cfg.critic_replay_passes > 0 and self._replay_ring.num_gens >= 2:
            for rp_i in range(rl_cfg.critic_replay_passes):
                r_idx = self._replay_ring.sample_indices(
                    n_grp_mb, seed=self.seed + gen * 9973 + rp_i * 131, device=self.device
                )
                (
                    privq_p,
                    privq_opt,
                    _,
                    _,
                    _,
                    gn_r,
                    gna_r,
                    gnb_r,
                    nf_r,
                ) = self._critic_mb_step(
                    privq_p,
                    privq_opt,
                    crit_source_slab,
                    r_idx,
                    c_lr,
                    tv_ring_dev,
                    tv_fill_d,
                    false_d,
                    rng_key,
                    tv_np_rep_d,
                    tv_w_d,
                    dummy_fork_dev,
                    false_d,
                    fork_w_d,
                )
                self.critic_opt_steps += 1
                privq_gn = jnp.maximum(privq_gn, gn_r)
                privq_gn_a = jnp.maximum(privq_gn_a, gna_r)
                privq_gn_b = jnp.maximum(privq_gn_b, gnb_r)
                privq_nf = privq_nf | nf_r

        # Invalidate pre-stacked rollout caches right before donated EMA buffer updates!
        if not sched["critic_only"]:
            self._actor_ema_ro_cache = None
        actor_ema = state.actor_ema if sched["critic_only"] else self._ema_fn(state.actor_ema, actor_p, rl_cfg.ema_beta)
        self._privq_ro_cache = None
        privq_ema = self._ema_fn(state.privq_ema, privq_p, float(sched["eff_privq_ema"]))

        # Commit-E P1.4: Read-only EMA evaluation on held-out UNIFORM terminal samples (split-stem!)
        # Also primes `_privq_ro_cache` for next-gen sweep with zero redundant weight packing!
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
            "adv_mean": adv_mean_d,
            "adv_std": adv_std_d,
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
