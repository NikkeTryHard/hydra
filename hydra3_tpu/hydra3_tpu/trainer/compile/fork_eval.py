from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from ...model import ParamsDict, forward_model
from ...rl_loss import privq_tv_loss
from ..infer_params import BootValInferParams, _as_params_dict
from ..raw_views import RolloutInferParams


@dataclass
class ForkEvalFns:
    diag_weight_canaries_fn: Any
    fork_actor_step_fn: Any
    fork_boot_val_fn: Any
    fork_privq_root_fn: Any
    gather_asi_cand_fn: Any
    gather_boot_lp_fn: Any
    tv_unif_eval_append_fn: Any
    tv_unif_eval_fn: Any


def build_fork_eval(
    *,
    B_micro: Any,
    actor_cfg: Any,
    n_grp_total: Any,
    privq_cfg: Any,
    rkops: Any,
    rl_cfg: Any,
    u4: Any,
) -> ForkEvalFns:
    # 6. Held-Out Uniform TV Eval & Unified Wave-8 CRN Fork Inference JITs

    @jax.jit
    def tv_unif_eval_fn(
        privq_ema: ParamsDict,
        tok_pub: jax.Array | tuple[jax.Array, jax.Array],
        priv_ex: jax.Array,
        events: jax.Array,
        ev_lens: jax.Array,
        ch_desc: jax.Array,
        term_ret: jax.Array,
        term_rk4: jax.Array,
        tok_ext: jax.Array | None = None,
        ch_cf: jax.Array | None = None,
        u4_act: jax.Array | None = None,
    ):
        is_pk_tv = isinstance(tok_pub, tuple)
        _, aux = privq_tv_loss(
            privq_ema,
            privq_cfg,
            rl_cfg,
            tokens_priv_bf16=None if is_pk_tv else tok_pub,
            tokens_packed=tok_pub if is_pk_tv else None,
            tokens_priv_extra_bf16=priv_ex,
            tokens_ext_bf16=tok_ext,
            events_u32=events,
            event_lens=ev_lens,
            chosen_desc_i8=ch_desc,
            chosen_cand_feat_bf16=ch_cf,
            term_returns=term_ret,
            term_rank4_onehot=term_rk4,
            u4=u4,
            u4_act_b4=u4_act,
            kernel_ops=rkops,
        )
        return aux

    @jax.jit
    def tv_unif_eval_append_fn(
        privq_ema: ParamsDict,
        tok_pub: jax.Array | tuple[jax.Array, jax.Array],
        priv_ex: jax.Array,
        events: jax.Array,
        ev_lens: jax.Array,
        ch_desc: jax.Array,
        term_ret: jax.Array,
        term_rk4: jax.Array,
        prev_scalars_vec: jax.Array,
        tok_ext: jax.Array | None = None,
        ch_cf: jax.Array | None = None,
        u4_act: jax.Array | None = None,
    ) -> jax.Array:
        """Evaluate held-out uniform TV loss and append 3 scalars for ONE single D2H transfer."""
        is_pk_tv = isinstance(tok_pub, tuple)
        _, aux = privq_tv_loss(
            privq_ema,
            privq_cfg,
            rl_cfg,
            tokens_priv_bf16=None if is_pk_tv else tok_pub,
            tokens_packed=tok_pub if is_pk_tv else None,
            tokens_priv_extra_bf16=priv_ex,
            tokens_ext_bf16=tok_ext,
            events_u32=events,
            event_lens=ev_lens,
            chosen_desc_i8=ch_desc,
            chosen_cand_feat_bf16=ch_cf,
            term_returns=term_ret,
            term_rank4_onehot=term_rk4,
            u4=u4,
            u4_act_b4=u4_act,
            kernel_ops=rkops,
        )
        tail3 = jnp.stack(
            [
                aux["tv_q_mse"].astype(jnp.float32),
                aux["tv_q_rk4_ce"].astype(jnp.float32),
                aux["tv_v_rk4_ce"].astype(jnp.float32),
            ],
            axis=0,
        )
        return jnp.concatenate([prev_scalars_vec, tail3], axis=0)

    @jax.jit
    def fork_actor_step_fn(
        actor_ema: RolloutInferParams | ParamsDict,
        tok_pad128_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        desc_bk: jax.Array,
        lcs: jax.Array,
        ban_rii_lane: jax.Array | None = None,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Unified CRN fork actor step (accepts slim 34-leaf RolloutInferParams or ParamsDict).

        Returns `(logits_bk [B_f, 32], ch_local [B_f])`: root reads `logits_bk` (32 KB),
        greedy ticks read ONLY `ch_local` (1 KB) without compiling two separate actor JITs!
        Optionally masks Riichi candidates ONLY on lanes where `ban_rii_lane` is True
        (PRISM Regime-2 Dama continuation, Hero-only with legal non-empty fallback).
        """
        out = forward_model(
            _as_params_dict(actor_ema),
            actor_cfg,
            tok_pad128_u16,
            tokens_ext_bf16=tok_ext_u16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk,
            cand_feat_bf16=cand_feat_u16,
            legal_counts=lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.action_logits is not None
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
        if ban_rii_lane is not None:
            is_rii_cand = (desc_bk[:, :, 1].astype(jnp.int32) == 3) | (
                desc_bk[:, :, 6].astype(jnp.int32) > 0
            )
            no_rii = valid_bk & (~(ban_rii_lane.astype(jnp.bool_)[:, None] & is_rii_cand))
            eff_mask = jnp.where(jnp.any(no_rii, axis=-1, keepdims=True), no_rii, valid_bk)
        else:
            eff_mask = valid_bk
        masked = jnp.where(eff_mask, out.action_logits, -1.0e30)
        ch_local = jnp.argmax(masked, axis=-1).astype(jnp.int32)
        return out.action_logits, ch_local

    @jax.jit
    def fork_privq_root_fn(
        privq_ema: RolloutInferParams | ParamsDict,
        tok_pad128_u16: jax.Array,
        priv_ex_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        desc_bk: jax.Array,
        lcs: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
        u4_root: jax.Array | None = None,
    ) -> jax.Array:
        """Root PrivQ action-value evaluation [P, 32] (slim 36-leaf RolloutInferParams)."""
        out = forward_model(
            _as_params_dict(privq_ema),
            privq_cfg,
            tok_pad128_u16,
            tokens_priv_extra_bf16=priv_ex_u16,
            tokens_ext_bf16=tok_ext_u16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk,
            cand_feat_bf16=cand_feat_u16,
            legal_counts=lcs,
            return_dense_bk=True,
            u4=(u4_root if u4_root is not None else u4),
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.action_logits is not None
        return out.action_logits

    @jax.jit
    def fork_boot_val_fn(
        privq_ema: BootValInferParams | ParamsDict,
        tok_pad128_u16: jax.Array,
        priv_ex_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        cur_seat: jax.Array,  # [B_f] i32
        hero_seat: jax.Array,  # [B_f] i32 (original fork root hero seat)
        tok_ext_u16: jax.Array | None = None,
        u4_hero: jax.Array | None = None,  # optional [B_f, 4] f32 (multi-utility)
    ) -> jax.Array:
        out = forward_model(
            _as_params_dict(privq_ema),
            privq_cfg,
            tok_pad128_u16,
            tokens_priv_extra_bf16=priv_ex_u16,
            tokens_ext_bf16=tok_ext_u16,
            events_u32=ev,
            event_lens=el,
            skip_value_head=False,
            skip_belief_heads=True,
            skip_encoded_output=True,
            kernel_ops=rkops,
        )
        assert out.rank4_logits is not None
        rp_rel = jax.nn.softmax(out.rank4_logits, axis=-1)
        rel_hero = (hero_seat - cur_seat) & 3
        rel_oh = (rel_hero[:, None] == jnp.arange(4, dtype=jnp.int32)[None, :]).astype(jnp.float32)
        rp_hero = jnp.einsum("br,brc->bc", rel_oh, rp_rel)
        if rl_cfg.fork_delta_p:
            return rp_hero
        u4_eff_b = u4_hero.astype(jnp.float32) if u4_hero is not None else u4[None, :]
        return jnp.sum(rp_hero * u4_eff_b, axis=-1)

    @jax.jit
    def gather_boot_lp_fn(both_lp: jax.Array, comb_slot: jax.Array) -> jax.Array:
        return both_lp[comb_slot]

    @jax.jit
    def gather_asi_cand_fn(
        old_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
        q_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
        cand_flat_idx: jax.Array,  # [M_cap] i32
    ) -> tuple[jax.Array, jax.Array]:
        n_tot = n_grp_total * B_micro
        idx_s = jnp.clip(cand_flat_idx, 0, n_tot - 1)
        return old_all.reshape(n_tot, 32)[idx_s], q_all.reshape(n_tot, 32)[idx_s]

    @jax.jit
    def diag_weight_canaries_fn(
        actor_p: ParamsDict,
        actor_ema: ParamsDict,
    ) -> tuple[jax.Array, jax.Array]:
        diff_sq = jnp.float32(0.0)
        norm_sq = jnp.float32(0.0)
        for k, v in actor_p.items():
            if k.startswith("_"):
                continue
            vf = v.astype(jnp.float32)
            ef = actor_ema[k].astype(jnp.float32)
            d = vf - ef
            diff_sq = diff_sq + jnp.sum(d * d)
            norm_sq = norm_sq + jnp.sum(vf * vf)
        rel_diff = jnp.sqrt(jnp.maximum(diff_sq, 0.0)) / jnp.maximum(
            jnp.sqrt(jnp.maximum(norm_sq, 0.0)), 1.0e-12
        )
        eg_sq = jnp.float32(0.0)
        for eg_k in (
            "event_gru.dw1_w",
            "event_gru.dw2_w",
            "event_gru.gru_wx",
            "event_gru.gru_wh",
        ):
            if eg_k in actor_p:
                w = actor_p[eg_k].astype(jnp.float32)
                eg_sq = eg_sq + jnp.sum(w * w)
        eg_norm = jnp.sqrt(jnp.maximum(eg_sq, 0.0))
        return rel_diff, eg_norm

    return ForkEvalFns(
        diag_weight_canaries_fn=diag_weight_canaries_fn,
        fork_actor_step_fn=fork_actor_step_fn,
        fork_boot_val_fn=fork_boot_val_fn,
        fork_privq_root_fn=fork_privq_root_fn,
        gather_asi_cand_fn=gather_asi_cand_fn,
        gather_boot_lp_fn=gather_boot_lp_fn,
        tv_unif_eval_append_fn=tv_unif_eval_append_fn,
        tv_unif_eval_fn=tv_unif_eval_fn,
    )
