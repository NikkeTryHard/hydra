"""Post-step forward-KL rollback guard, fused snapshot copy, and repeat-halt logic."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ...config import supports_vertical_vmem_backbone
from ...model import forward_model
from ..packets import PackedRolloutGroup, _pkt_tokens_args
from ..raw_unpack_split import _prefetch_d2h
from .state import GenerationState

_KL_PROBE_MAX_ROWS_PER_GROUP: int = 512


class KLRollbackRepeatError(RuntimeError):
    """Raised by training loops when KL rollback triggers on consecutive generations."""


class _PendingKLRollback(NamedTuple):
    """Async post-step KL probe output paired with its pre-step rollback snapshot."""

    probe_out: jax.Array
    kl_rb_thr: float
    pre_actor_p: Any
    pre_actor_opt: Any
    pre_actor_opt_steps: int
    pre_actor_pion_inited: bool


def _select_probe_group_indices(n_grp_total: int, num_cohorts: int) -> tuple[int, ...]:
    """Select one evenly strided group index per cohort across `[0, n_grp_total)`."""
    g_tot = max(1, int(n_grp_total))
    k = min(max(1, int(num_cohorts)), g_tot)
    return tuple((c * g_tot) // k for c in range(k))


def _slice_probe_rows(
    pkt_g: PackedRolloutGroup,
    old_g: jax.Array,
    hero_g: jax.Array,
    max_rows: int = _KL_PROBE_MAX_ROWS_PER_GROUP,
) -> tuple[PackedRolloutGroup, jax.Array, jax.Array]:
    """Uniformly stride one `[B_micro, ...]` group to `<= max_rows` rows (identity when small)."""
    b_micro = int(old_g.shape[0])
    if max_rows <= 0 or b_micro <= max_rows:
        return pkt_g, old_g, hero_g
    stride = b_micro // max_rows
    stop = stride * max_rows
    sl = slice(0, stop, stride)
    return jax.tree.map(lambda x: x[sl], pkt_g), old_g[sl], hero_g[sl]


def _get_snapshot_actor_opt_fn(trainer: Any) -> Any:
    """Lazily compile one fused XLA copy of `(actor_p, actor_opt)` safe under donation."""
    fn = getattr(trainer, "_kl_rb_snapshot_fn", None)
    if fn is not None:
        return fn

    @jax.jit
    def _snapshot_actor_opt(actor_p: Any, actor_opt: Any) -> tuple[Any, Any]:
        return jax.tree.map(jnp.copy, (actor_p, actor_opt))

    trainer._kl_rb_snapshot_fn = _snapshot_actor_opt
    return _snapshot_actor_opt


def _forward_kl_group(
    actor_p: Any,
    actor_cfg: Any,
    ro_ops: Any,
    pkt: PackedRolloutGroup,
    old: jax.Array,
    hero: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute `(kl_sum, active_count, any_nonfinite)` for one `[B_micro, ...]` group.

    Measures exact forward movement KL `D_KL(pi_old || pi_new)` over active hero rows
    (`legal_counts >= 2` and `hero == True`) and flags any non-finite post-step logits
    or log-probabilities so NaN/Inf logits never silently evaluate to `0.0`.
    """
    tok_bf, tok_pk = _pkt_tokens_args(pkt)
    if tok_pk is not None and tok_pk[1].dtype == jnp.uint16:
        tok_pk = (tok_pk[0], lax.bitcast_convert_type(tok_pk[1], jnp.bfloat16))
    out = forward_model(
        actor_p,
        actor_cfg,
        tok_bf,
        tokens_packed=tok_pk,
        tokens_ext_bf16=pkt.tok_ext_bf16,
        events_u32=pkt.events_u32,
        event_lens=pkt.event_lens,
        desc_bk=pkt.desc_bk,
        cand_feat_bf16=pkt.cand_feat_bf16,
        legal_counts=pkt.legal_counts,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        skip_q_pub_head=True,
        skip_encoded_output=True,
        kernel_ops=ro_ops,
    )
    assert out.action_logits is not None
    lc_i32 = pkt.legal_counts.astype(jnp.int32)
    valid_bk = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_i32[:, None]
    active_b = (lc_i32 >= 2) & hero.astype(jnp.bool_)
    raw_logits_bk = out.action_logits.astype(jnp.float32)
    logits_bk = jnp.where(valid_bk, raw_logits_bk, jnp.float32(-1.0e30))
    logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(logits_bk, axis=-1), jnp.float32(-1.0e30))
    old_lp = old.astype(jnp.float32)
    old_lp_masked = jnp.where(valid_bk, old_lp, jnp.float32(-1.0e30))
    log_p_old = jnp.where(
        valid_bk, jax.nn.log_softmax(old_lp_masked, axis=-1), jnp.float32(-1.0e30)
    )
    any_nonfinite = jnp.any(
        active_b[:, None]
        & valid_bk
        & (
            (~jnp.isfinite(raw_logits_bk))
            | (~jnp.isfinite(logp_bk))
            | jnp.isnan(old_lp)
            | jnp.isposinf(old_lp)
            | jnp.isnan(log_p_old)
            | jnp.isposinf(log_p_old)
        )
    )
    p_old = jnp.where(valid_bk, jnp.exp(log_p_old), jnp.float32(0.0))
    pos_m = valid_bk & (p_old > jnp.float32(0.0))
    safe_old_lp = jnp.where(pos_m, log_p_old, jnp.float32(0.0))
    safe_new_lp = jnp.where(pos_m, logp_bk, jnp.float32(0.0))
    diff = jnp.where(pos_m, safe_old_lp - safe_new_lp, jnp.float32(0.0))
    kl_b = jnp.maximum(
        jnp.sum(jnp.where(pos_m, p_old * diff, jnp.float32(0.0)), axis=-1),
        jnp.float32(0.0),
    )
    kl_sum = jnp.sum(jnp.where(active_b, kl_b, jnp.float32(0.0)))
    n_act = jnp.sum(active_b.astype(jnp.float32))
    return kl_sum, n_act, any_nonfinite


def _get_post_step_kl_probe_fn(trainer: Any) -> Any:
    """Lazily compile a post-step forward-KL probe covering single-group and multi-cohort inputs."""
    fn = trainer._post_step_kl_probe_fn
    if fn is not None:
        return fn
    actor_cfg = trainer.actor_cfg
    ro_ops = trainer.rollout_kernel_ops
    num_cohorts = max(1, int(trainer.rl_cfg.num_cohorts))
    rollout_mega = ro_ops.get("rollout_mega_6l") if isinstance(ro_ops, dict) else None
    can_pack_ro = bool(
        rollout_mega is not None
        and hasattr(rollout_mega, "pack_weights")
        and supports_vertical_vmem_backbone(actor_cfg)
        and actor_cfg.enable_graph_bias
    )

    @jax.jit
    def _post_step_kl_probe(
        actor_p: Any,
        pkt: PackedRolloutGroup,
        old_lp: jax.Array,
        hero: jax.Array,
        actor_nfs: tuple[jax.Array, ...] | None = None,
    ) -> jax.Array:
        actor_p_probe = actor_p
        if can_pack_ro and isinstance(actor_p, dict) and ("_stacked_rollout_w" not in actor_p):
            assert rollout_mega is not None
            actor_p_probe = {
                **actor_p,
                "_stacked_rollout_w": rollout_mega.pack_weights(actor_p, actor_cfg),
            }
        if old_lp.ndim == 2:
            pkt_s, old_s, hero_s = _slice_probe_rows(pkt, old_lp, hero)
            kl_sum_tot, n_act_tot, any_nf_tot = _forward_kl_group(
                actor_p_probe, actor_cfg, ro_ops, pkt_s, old_s, hero_s
            )
        else:
            probe_idxs = _select_probe_group_indices(int(old_lp.shape[0]), num_cohorts)
            kl_sum_tot = jnp.float32(0.0)
            n_act_tot = jnp.float32(0.0)
            any_nf_tot = jnp.bool_(False)
            for g_idx in probe_idxs:
                pkt_g = jax.tree.map(lambda x, i=g_idx: x[i], pkt)
                pkt_s, old_s, hero_s = _slice_probe_rows(pkt_g, old_lp[g_idx], hero[g_idx])
                ks_g, na_g, nf_g = _forward_kl_group(
                    actor_p_probe, actor_cfg, ro_ops, pkt_s, old_s, hero_s
                )
                kl_sum_tot = kl_sum_tot + ks_g
                n_act_tot = n_act_tot + na_g
                any_nf_tot = any_nf_tot | nf_g
        kl_mean = kl_sum_tot / jnp.maximum(n_act_tot, jnp.float32(1.0))
        kl_out = jnp.where(
            any_nf_tot | (~jnp.isfinite(kl_mean)),
            jnp.float32(jnp.nan),
            kl_mean,
        )
        if actor_nfs is None:
            return kl_out
        if actor_nfs:
            nf_vec = jnp.stack([jnp.asarray(x, dtype=jnp.float32) for x in actor_nfs], axis=0)
            any_mb_nf = jnp.any((nf_vec > jnp.float32(0.0)) | (~jnp.isfinite(nf_vec)))
        else:
            any_mb_nf = jnp.bool_(False)
        return jnp.stack([kl_out, any_mb_nf.astype(jnp.float32)], axis=0)

    trainer._post_step_kl_probe_fn = _post_step_kl_probe
    return _post_step_kl_probe


def enqueue_kl_rollback_probe(
    trainer: Any,
    ctx: GenerationState,
    *,
    kl_rb_thr: float,
    pre_actor_p: Any,
    pre_actor_opt: Any,
    pre_actor_opt_steps: int,
    pre_actor_pion_inited: bool,
) -> None:
    """Enqueue the post-step KL probe and async D2H prefetch without blocking the host."""
    if not ctx.actor_stepped:
        return
    probe_fn = _get_post_step_kl_probe_fn(trainer)
    pkts_probe = (
        ctx.pkts_all._replace(priv_extra_bf16=None)
        if hasattr(ctx.pkts_all, "_replace")
        and getattr(ctx.pkts_all, "priv_extra_bf16", None) is not None
        else ctx.pkts_all
    )
    probe_out = probe_fn(
        ctx.actor_p,
        pkts_probe,
        ctx.old_all,
        ctx.hero_all,
        tuple(ctx.actor_nfs or ()),
    )
    _prefetch_d2h(probe_out)
    ctx.kl_rb_pending = _PendingKLRollback(
        probe_out=probe_out,
        kl_rb_thr=float(kl_rb_thr),
        pre_actor_p=pre_actor_p,
        pre_actor_opt=pre_actor_opt,
        pre_actor_opt_steps=int(pre_actor_opt_steps),
        pre_actor_pion_inited=bool(pre_actor_pion_inited),
    )


def resolve_pending_kl_rollback(trainer: Any, ctx: GenerationState) -> None:
    """Consume any in-flight KL probe result and rollback actor+opt if unsafe."""
    pending = ctx.kl_rb_pending
    if pending is None:
        return
    ctx.kl_rb_pending = None
    probe_host = np.asarray(pending.probe_out, dtype=np.float32)
    cohort_kl = float(probe_host[0])
    any_mb_nf = bool(probe_host[1] > 0.5)
    nonfinite_trip = any_mb_nf or (not math.isfinite(cohort_kl))
    if nonfinite_trip or (cohort_kl > pending.kl_rb_thr):
        ctx.actor_p = pending.pre_actor_p
        ctx.actor_opt = pending.pre_actor_opt
        trainer.actor_opt_steps = pending.pre_actor_opt_steps
        trainer._actor_pion_inited = pending.pre_actor_pion_inited
        ctx.actor_stepped = False
        ctx.kl_rollback_triggered = True
        ctx.kl_rollback_val = float(cohort_kl)
        trainer.kl_rollback_count += 1
        trainer._consecutive_kl_rollbacks += 1
        ctx.kl_rollback_repeat_halt = bool(trainer._consecutive_kl_rollbacks >= 2)
        trainer._actor_lr_rollback_mult = min(float(trainer._actor_lr_rollback_mult), 0.5)
        if nonfinite_trip:
            ctx.actor_nonfinite_rolled_back = True
            ctx.actor_nfs = []
        halt_tag = " [REPEAT-HALT]" if ctx.kl_rollback_repeat_halt else ""
        reasons: list[str] = []
        if any_mb_nf:
            reasons.append("mb_nonfinite")
        if not math.isfinite(cohort_kl):
            reasons.append("probe_nonfinite")
        elif cohort_kl > pending.kl_rb_thr:
            reasons.append("kl_exceeded")
        reason_s = "+".join(reasons) if reasons else "kl_exceeded"
        print(
            f"[KL-ROLLBACK]{halt_tag} gen={ctx.gen} cohort_kl={cohort_kl:.6f} "
            f"thr={pending.kl_rb_thr:.6f} reason={reason_s} (count={trainer.kl_rollback_count}, "
            f"consec={trainer._consecutive_kl_rollbacks}, "
            f"lr_mult={trainer._actor_lr_rollback_mult:g}); reverted actor+opt",
            flush=True,
        )
    else:
        trainer._consecutive_kl_rollbacks = 0


def evaluate_and_maybe_rollback_actor(
    trainer: Any,
    ctx: GenerationState,
    *,
    kl_rb_thr: float,
    pre_actor_p: Any,
    pre_actor_opt: Any,
    pre_actor_opt_steps: int,
    pre_actor_pion_inited: bool,
) -> None:
    """Evaluate post-step forward movement KL across all cohorts and rollback if unsafe."""
    enqueue_kl_rollback_probe(
        trainer,
        ctx,
        kl_rb_thr=kl_rb_thr,
        pre_actor_p=pre_actor_p,
        pre_actor_opt=pre_actor_opt,
        pre_actor_opt_steps=pre_actor_opt_steps,
        pre_actor_pion_inited=pre_actor_pion_inited,
    )
    resolve_pending_kl_rollback(trainer, ctx)
