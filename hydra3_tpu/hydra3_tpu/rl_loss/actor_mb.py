"""Exact single-tick Actor Coupled-Clipping DR/VRPO + Forward-KL EMAgnet + Aux loss."""

from __future__ import annotations

import sys

import jax

from ..config import V72ModelConfig, V72RlConfig
from ..model import ParamsDict
from .actor_mb_aux import actor_mb_aux
from .actor_mb_common import ActorMbState
from .actor_mb_dense import actor_mb_dense
from .actor_mb_pg import actor_mb_pg
from .actor_mb_ragged import actor_mb_ragged
from .actor_mb_reg import actor_mb_reg
from .actor_mb_setup import actor_mb_setup
from .actor_mb_surrogate import actor_mb_surrogate
from .actor_mb_tail import actor_mb_tail
from .common import SingleIntervActorBatch


def actor_minibatch_loss(
    actor_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_bf16: jax.Array | None = None,  # [B, 39, 112] or [B, 39, 128] bf16/u16
    tokens_packed: tuple[jax.Array, jax.Array]
    | None = None,  # ([B, 384] u32, [B, 5, 128] bf16/u16)
    tokens_ext_bf16: jax.Array | None = None,  # [B, 39, 16] bf16/u16 (v7.3)
    events_u32: jax.Array,  # [B, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [B] i32
    desc_i8: jax.Array | None = None,  # [max_TC, 16] i8 (legacy compact path)
    cand_game_id: jax.Array | None = None,  # [max_TC] i32 (legacy compact path)
    desc_bk: jax.Array | None = None,  # [B, 32, 16] i8 (Wave-8 host-preformatted fast path!)
    cand_feat_bf16: jax.Array | None = None,  # [B, 32, 16] bf16/u16 (v7.3)
    legal_counts: jax.Array,  # [B] u8/i32
    chosen_flat: jax.Array | None = None,  # [B] i32 (legacy)
    chosen_local: jax.Array | None = None,  # [B] i32 in 0..31 (Wave-8 dense path)
    old_logp: jax.Array,  # [B, 32] or [max_TC] f32
    ema_logp: jax.Array | None = None,  # [B, 32] or [max_TC] f32
    q_priv: jax.Array,  # [B, 32] or [max_TC] f32 (stop_grad)
    adv_td: jax.Array,  # [B] f32
    hero_mask: jax.Array,  # [B] bool
    rank4_soft_tgt: jax.Array,  # [B, 4, 4] f32
    hlgauss_tgt: jax.Array,  # [B] f32
    hlgauss_mask: jax.Array,  # [B] f32
    b1_target_u8: jax.Array,  # [B, 4, 37] u8
    b2_wait_u64: jax.Array,  # [B, 3] u64 or [B, 3, 2] u32
    b2_danger_u64: jax.Array,  # [B, 3] u64 or [B, 3, 2] u32
    alpha_q: jax.Array,  # scalar f32
    ent_scale: jax.Array,  # scalar f32
    kl_unif_beta: jax.Array | None = None,  # optional scheduled scalar f32
    kl_ema_beta: jax.Array | None = None,  # optional scheduled scalar f32 (cosine/powerlaw anneal)
    reading_target_weight: jax.Array
    | float
    | None = None,  # optional scheduled scalar f32 (cosine anneal)
    kl_unif_fwd_scale: jax.Array
    | float
    | None = 1.0,  # optional scheduled scalar f32 (Ataraxos fwd-KL anneal)
    cand_offsets: jax.Array | None = None,  # [B] i32 (enables zero-scatter dense MXU EditScorer)
    cstar_cat: jax.Array | None = None,  # optional [4] f32 lagged-EMA c*_kappa (VR-1D)
    adv_spread_thr: jax.Array
    | float
    | None = None,  # optional scalar f32 Mode-1 S_spread threshold
    clip_lo_override: jax.Array | float | None = None,
    clip_hi_override: jax.Array | float | None = None,
    is_on_policy_ep0: bool | jax.Array = True,
    v_state: jax.Array | None = None,  # optional [B] f32 action-independent PrivQ ValueHead for c*
    skip_actor_value_head: bool = True,  # skip dead unread Actor ValueHead when PrivQCritic is active
    opd_sigma_star: jax.Array | None = None,  # optional [B, 32] f32 Phase-4C purified search target
    opd_hard_mask: jax.Array | None = None,  # optional [B] bool strictly public VoI hard-turn mask
    opd_surp_w: jax.Array | None = None,  # optional [B] f32 KataGo surprise weight w_surp
    opd_delta_jensen: jax.Array | None = None,  # optional [B] f32 Theorem-G4 Jensen gap telemetry
    opd_gamma_purif: jax.Array
    | None = None,  # optional [B] f32 Obscuro purification gamma telemetry
    opd_inv_global_w: jax.Array
    | float
    | None = None,  # P0-02: global n_grp / sum(w_surp[hard]) denominator
    opd_q_completed_bk: jax.Array
    | None = None,  # OPD-P0-6: optional [B, 32] f32 search completed Q for override calibration
    opd_override_mask: jax.Array
    | None = None,  # OPD-P1-9: optional [B] bool/u8 SPARTA-accepted override mask
    opd_dq_gain: jax.Array
    | None = None,  # OPD-P1-9: optional [B] f32 EV gain for override FKL weighting
    q_beh_bk: jax.Array
    | None = None,  # Wave-3: optional [B, 32] (or [max_TC]) f32 behavior sampling probs
    tokens_priv_extra_bf16: jax.Array
    | None = None,  # optional [B, 39, 16] bf16/u16 for Actor ReadingTarget aux loss
    priv_q_rank4_probs: jax.Array
    | None = None,  # ABC-1b: optional [B, 32, 4] (or [B, 4] / [TC, 4]) from privq_ema
    priv_v_rank4_probs: jax.Array | None = None,  # ABC-2: optional [B, 4, 4] from privq_ema
    priv_v_hlg_probs: jax.Array | None = None,  # ABC-2: optional [B, 21] from privq_ema
    actor_qpub_active: jax.Array | bool = False,  # warmup gate gen > max(critic_warmup, 40)
    loop_kd_weight: float | None = None,  # RLTT intermediate self-distillation KL(sg(pi^K)||pi^k)
    ks_teacher_logp: jax.Array | None = None,  # optional [B, 32] f32 temp-scaled H711 log_softmax
    ks_beta: jax.Array | float | None = None,  # optional scalar f32 online kickstarting weight
    si_batch: SingleIntervActorBatch | None = None,  # optional Report #5 single-interv batch
    sub_group_size: int
    | None = None,  # optional fused-microbatch subgroup size for exact n_act norm
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact single-tick Actor Coupled-Clipping DR/VRPO + Forward-KL EMAgnet + Aux loss."""
    _pkg = sys.modules[__package__]
    state = ActorMbState(
        forward_model=_pkg.forward_model,
        actor_params=actor_params,
        cfg=cfg,
        rl_cfg=rl_cfg,
        tokens_bf16=tokens_bf16,
        tokens_packed=tokens_packed,
        tokens_ext_bf16=tokens_ext_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_i8=desc_i8,
        cand_game_id=cand_game_id,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat_bf16,
        legal_counts=legal_counts,
        chosen_flat=chosen_flat,
        chosen_local=chosen_local,
        old_logp=old_logp,
        ema_logp=ema_logp,
        q_priv=q_priv,
        adv_td=adv_td,
        hero_mask=hero_mask,
        rank4_soft_tgt=rank4_soft_tgt,
        hlgauss_tgt=hlgauss_tgt,
        hlgauss_mask=hlgauss_mask,
        b1_target_u8=b1_target_u8,
        b2_wait_u64=b2_wait_u64,
        b2_danger_u64=b2_danger_u64,
        alpha_q=alpha_q,
        ent_scale=ent_scale,
        kl_unif_beta=kl_unif_beta,
        kl_ema_beta=kl_ema_beta,
        reading_target_weight=reading_target_weight,
        kl_unif_fwd_scale=kl_unif_fwd_scale,
        cand_offsets=cand_offsets,
        cstar_cat=cstar_cat,
        adv_spread_thr=adv_spread_thr,
        clip_lo_override=clip_lo_override,
        clip_hi_override=clip_hi_override,
        is_on_policy_ep0=is_on_policy_ep0,
        v_state=v_state,
        skip_actor_value_head=skip_actor_value_head,
        opd_sigma_star=opd_sigma_star,
        opd_hard_mask=opd_hard_mask,
        opd_surp_w=opd_surp_w,
        opd_delta_jensen=opd_delta_jensen,
        opd_gamma_purif=opd_gamma_purif,
        opd_inv_global_w=opd_inv_global_w,
        opd_q_completed_bk=opd_q_completed_bk,
        opd_override_mask=opd_override_mask,
        opd_dq_gain=opd_dq_gain,
        q_beh_bk=q_beh_bk,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        priv_q_rank4_probs=priv_q_rank4_probs,
        priv_v_rank4_probs=priv_v_rank4_probs,
        priv_v_hlg_probs=priv_v_hlg_probs,
        actor_qpub_active=actor_qpub_active,
        loop_kd_weight=loop_kd_weight,
        ks_teacher_logp=ks_teacher_logp,
        ks_beta=ks_beta,
        si_batch=si_batch,
        sub_group_size=sub_group_size,
        kernel_ops=kernel_ops,
    )
    state = actor_mb_setup(state)
    if state.use_dense_bk:
        state = actor_mb_dense(state)
    else:
        state = actor_mb_ragged(state)
    state = actor_mb_surrogate(state)
    state = actor_mb_pg(state)
    state = actor_mb_reg(state)
    state = actor_mb_aux(state)
    return actor_mb_tail(state)
