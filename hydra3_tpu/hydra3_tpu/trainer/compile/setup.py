from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from ...config import V72ModelConfig, supports_vertical_vmem_backbone
from ...eval_tpu import compact_partition_sizes
from ...model import ParamsDict
from ...tpu_buffers import (
    crit_slab_out_shardings,
    tpu_desc_bk_i8_format,
    tpu_tok16_bf16_format,
    tpu_tok_bf16_format,
    tpu_u32_3d_format,
)
from ..constants_sampling import _fn_accepts_kwarg
from ..exposure_helpers import compute_3opp_bucket_caps
from ..infer_params import pack_boot_val_infer_params
from ..packets import PackedRolloutGroup
from ..raw_views import _backbone_s01_keys, _pack_scorer_shared_35, pack_rollout_infer_params
from .compiled_fns import CompileInputs


@dataclass
class SetupResult:
    B_hero: int
    B_micro: int
    B_opp: int
    Bc: int
    _stack_bb: Any
    _unstack_bb: Any
    actor_bb_keys: frozenset[str]
    actor_cfg: Any
    bb_vert_op: Any
    can_compact_crit_78: bool
    can_hoist_actor_bb: bool
    can_hoist_privq_bb: bool
    crit_slab_out_s: Any
    inv_ngrp: Any
    kops: dict[str, Any]
    max_ev: int
    n_crit_grp_total: int
    n_grp_mb: int
    n_grp_total: int
    n_steps: int
    pack_out_s: Any
    privq_bb_keys: frozenset[str]
    privq_cfg: Any
    rkops: dict[str, Any]
    rl_cfg: Any
    skip_belief_targets: bool
    u4: Any
    use_compact_league: bool
    mega: Any
    can_pack_a: bool
    can_pack_q: bool
    pack_s35: Any
    pack_actor_ro: Any
    pack_privq_ro: Any
    pack_actor_infer: Any
    pack_privq_infer: Any
    pack_privq_boot_infer: Any
    b_strag: int
    b_hero_3: int
    b_opp_3_caps: tuple[int, int, int]
    b_opp_3: int
    flat_league_total_rows: int
    sweep_b_act: int
    use_compact_ema: bool
    tok_row4_fmt: Any
    u32_3d_fmt: Any
    desc_i8_fmt: Any
    pkts_all_out_s: Any
    pkts_all_packed_out_s: Any
    pack_out_s_nopriv: Any
    pack_out_s_packed: Any
    pack_out_s_packed_nopriv: Any


def build_setup(inputs: CompileInputs) -> SetupResult:
    actor_cfg = inputs.actor_cfg
    privq_cfg = inputs.privq_cfg
    rl_cfg = inputs.rl_cfg
    u4 = inputs.u4
    kops = inputs.kernel_ops
    rkops = inputs.rollout_kernel_ops
    Bc = rl_cfg.batch_per_cohort
    K = inputs.pack_steps
    B_micro = K * Bc
    n_steps = rl_cfg.num_cohorts * rl_cfg.horizon
    n_grp_total = n_steps // K
    steps_per_mb = n_steps // rl_cfg.num_minibatches
    n_grp_mb = steps_per_mb // K
    inv_ngrp = jnp.float32(1.0 / float(n_grp_mb))

    # Pre-stacked 4L/6L/8L rollout weight packers (eliminates 192x/gen weight stacking!)
    mega = rkops.get("rollout_mega_6l")
    can_pack_a = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(actor_cfg)
        and actor_cfg.enable_graph_bias
    )
    can_pack_q = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(privq_cfg)
        and privq_cfg.enable_graph_bias
    )
    pack_s35 = jax.jit(_pack_scorer_shared_35)
    pack_actor_ro = jax.jit(lambda p: mega.pack_weights(p, actor_cfg)) if can_pack_a else None
    pack_privq_ro = jax.jit(lambda p: mega.pack_weights(p, privq_cfg)) if can_pack_q else None
    pack_actor_infer = jax.jit(
        (lambda p: pack_rollout_infer_params(p, actor_cfg, mega.pack_weights(p, actor_cfg)))
        if can_pack_a
        else (lambda p: pack_rollout_infer_params(p, actor_cfg, None))
    )
    pack_privq_infer = jax.jit(
        (lambda p: pack_rollout_infer_params(p, privq_cfg, mega.pack_weights(p, privq_cfg)))
        if can_pack_q
        else (lambda p: pack_rollout_infer_params(p, privq_cfg, None))
    )
    pack_privq_boot_infer = jax.jit(
        (lambda p: pack_boot_val_infer_params(p, privq_cfg, mega.pack_weights(p, privq_cfg)))
        if can_pack_q
        else (lambda p: pack_boot_val_infer_params(p, privq_cfg, None))
    )

    # Wave-8 Rank 6: Hoisted 2x3L training backbone weight stack/unstack outside lax.scan / fori_loop!
    bb_vert_op = kops.get("backbone_vert_train") or kops.get("backbone_vert_fn")

    def _can_hoist_bb(cfg: V72ModelConfig) -> bool:
        return (
            bb_vert_op is not None
            and hasattr(bb_vert_op, "stack_weights")
            and hasattr(bb_vert_op, "unstack_dweights")
            and supports_vertical_vmem_backbone(cfg)
            and cfg.enable_graph_bias
        )

    def _stack_bb(params: ParamsDict, cfg: V72ModelConfig) -> Any:
        assert bb_vert_op is not None
        if _fn_accepts_kwarg(bb_vert_op.stack_weights, "cfg"):
            return bb_vert_op.stack_weights(params, cfg=cfg)
        return bb_vert_op.stack_weights(params)

    def _unstack_bb(dw_stacked: Any, cfg: V72ModelConfig) -> ParamsDict:
        assert bb_vert_op is not None
        if _fn_accepts_kwarg(bb_vert_op.unstack_dweights, "cfg"):
            return bb_vert_op.unstack_dweights(dw_stacked, cfg=cfg)
        return bb_vert_op.unstack_dweights(dw_stacked)

    can_hoist_actor_bb = _can_hoist_bb(actor_cfg)
    can_hoist_privq_bb = _can_hoist_bb(privq_cfg)
    actor_bb_keys = frozenset(_backbone_s01_keys(actor_cfg))
    privq_bb_keys = frozenset(_backbone_s01_keys(privq_cfg))

    use_compact_league = Bc >= 64
    eff_opp_p = inputs._league_eff_opp_frac if inputs._league_eff_opp_frac > 0.0 else 0.25
    B_hero, B_opp = compact_partition_sizes(Bc, eff_opp_p) if use_compact_league else (Bc, Bc)
    b_strag = max(96, (((B_opp // 2) + 23) // 24) * 24) if use_compact_league else 0
    if use_compact_league:
        b_hero_3, b_opp_3_caps = compute_3opp_bucket_caps(
            Bc, eff_opp_p, inputs._static_league_opp_weights
        )
        b_opp_3 = max(b_opp_3_caps)
        flat_league_total_rows = max(
            B_hero + B_opp,
            b_hero_3 + sum(b_opp_3_caps) + b_strag,
        )
    else:
        b_hero_3 = Bc
        b_opp_3_caps = (Bc, Bc, Bc)
        b_opp_3 = Bc
        flat_league_total_rows = 2 * Bc

    # Legacy compatibility attribute (Wave-8.5 runs actor_ema directly on full B_micro
    # with zero argsort / SparseCore OFFLOAD_GATHER / scatter and zero B=1536 recompile!).
    if B_micro >= 256:
        B_act = min(B_micro, ((math.ceil(B_micro * 0.75) + 127) // 128) * 128)
    elif B_micro >= 16:
        B_act = min(B_micro, ((math.ceil(B_micro * 0.75) + 3) // 4) * 4)
    else:
        B_act = B_micro
    sweep_b_act = B_act
    use_compact_ema = inputs._can_compact_ema
    can_compact_crit_78 = inputs._can_compact_crit_78
    n_crit_grp_total = inputs._crit_n_grp_total
    max_ev = inputs._max_events
    has_tok_ext = inputs._has_tok_ext
    tok_row4_fmt = tpu_tok_bf16_format(inputs._sharding)
    tok16_fmt = tpu_tok16_bf16_format(inputs._sharding)
    u32_3d_fmt = tpu_u32_3d_format(inputs._sharding)
    desc_i8_fmt = tpu_desc_bk_i8_format(inputs._sharding)
    pkts_all_out_s = PackedRolloutGroup(
        tok_pub_bf16=tok_row4_fmt,  # type: ignore[arg-type]
        priv_extra_bf16=tok16_fmt,  # type: ignore[arg-type]
        events_u32=u32_3d_fmt,  # type: ignore[arg-type]
        event_lens=None,  # type: ignore[arg-type]
        desc_bk=desc_i8_fmt,  # type: ignore[arg-type]
        legal_counts=None,  # type: ignore[arg-type]
        b1_cd1_u8=None,  # type: ignore[arg-type]
        b2_wait_u32=None,  # type: ignore[arg-type]
        b2_danger_u32=None,  # type: ignore[arg-type]
        actor_seat=None,  # type: ignore[arg-type]
        tok_ext_bf16=tok16_fmt if has_tok_ext else None,  # type: ignore[arg-type]
        cand_feat_bf16=tok16_fmt if bool(actor_cfg.has_cand_feat) else None,  # type: ignore[arg-type]
        tok_tile_u32=None,  # type: ignore[arg-type]
        tok_meta_bf16=None,  # type: ignore[arg-type]
    )
    pkts_all_packed_out_s = pkts_all_out_s._replace(
        tok_pub_bf16=None,
        tok_tile_u32=u32_3d_fmt,  # type: ignore[arg-type]
        tok_meta_bf16=tok_row4_fmt,  # type: ignore[arg-type]
    )
    pack_out_s = (pkts_all_out_s, None, None, None)
    pack_out_s_nopriv = (
        pkts_all_out_s._replace(priv_extra_bf16=None),
        None,
        None,
        None,
    )
    pack_out_s_packed = (pkts_all_packed_out_s, None, None, None)
    pack_out_s_packed_nopriv = (
        pkts_all_packed_out_s._replace(priv_extra_bf16=None),
        None,
        None,
        None,
    )
    crit_slab_out_s = crit_slab_out_shardings(
        inputs._sharding, has_v73_ext=has_tok_ext, packed_tok_pub=inputs._packed_tok_pub
    )
    skip_belief_targets = inputs._skip_belief_targets
    return SetupResult(
        B_hero=B_hero,
        B_micro=B_micro,
        B_opp=B_opp,
        Bc=Bc,
        _stack_bb=_stack_bb,
        _unstack_bb=_unstack_bb,
        actor_bb_keys=actor_bb_keys,
        actor_cfg=actor_cfg,
        bb_vert_op=bb_vert_op,
        can_compact_crit_78=can_compact_crit_78,
        can_hoist_actor_bb=can_hoist_actor_bb,
        can_hoist_privq_bb=can_hoist_privq_bb,
        crit_slab_out_s=crit_slab_out_s,
        inv_ngrp=inv_ngrp,
        kops=kops,
        max_ev=max_ev,
        n_crit_grp_total=n_crit_grp_total,
        n_grp_mb=n_grp_mb,
        n_grp_total=n_grp_total,
        n_steps=n_steps,
        pack_out_s=pack_out_s,
        privq_bb_keys=privq_bb_keys,
        privq_cfg=privq_cfg,
        rkops=rkops,
        rl_cfg=rl_cfg,
        skip_belief_targets=skip_belief_targets,
        u4=u4,
        use_compact_league=use_compact_league,
        mega=mega,
        can_pack_a=can_pack_a,
        can_pack_q=can_pack_q,
        pack_s35=pack_s35,
        pack_actor_ro=pack_actor_ro,
        pack_privq_ro=pack_privq_ro,
        pack_actor_infer=pack_actor_infer,
        pack_privq_infer=pack_privq_infer,
        pack_privq_boot_infer=pack_privq_boot_infer,
        b_strag=b_strag,
        b_hero_3=b_hero_3,
        b_opp_3_caps=b_opp_3_caps,
        b_opp_3=b_opp_3,
        flat_league_total_rows=flat_league_total_rows,
        sweep_b_act=sweep_b_act,
        use_compact_ema=use_compact_ema,
        tok_row4_fmt=tok_row4_fmt,
        u32_3d_fmt=u32_3d_fmt,
        desc_i8_fmt=desc_i8_fmt,
        pkts_all_out_s=pkts_all_out_s,
        pkts_all_packed_out_s=pkts_all_packed_out_s,
        pack_out_s_nopriv=pack_out_s_nopriv,
        pack_out_s_packed=pack_out_s_packed,
        pack_out_s_packed_nopriv=pack_out_s_packed_nopriv,
    )
