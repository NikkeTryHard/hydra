from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ...config import CAND_FEAT_COLS_V73, PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, TOK_EXT_COLS_V73
from ...kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS as _TOK_META_ROWS
from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS
from ...tpu_buffers import (
    CriticReplayGroup,
    tpu_tok16_bf16_format,
    tpu_tok_bf16_3d_format,
)
from ..packets import (
    BootRawPacket,
    PackedRolloutGroup,
    PartitionedLeagueStep,
    RolloutRawStep,
    StepOutcome,
)
from .state import WarmupEnv


def _build_warmup_specs(
    self: Any,
    env: WarmupEnv,
) -> None:
    B_micro = env.B_micro
    Bc = env.Bc
    C = env.C
    _sds = env._sds
    b1_all_sh = env.b1_all_sh
    b1_grp_sh = env.b1_grp_sh
    b1_step_sh = env.b1_step_sh
    b2_all_sh = env.b2_all_sh
    b2_grp_sh = env.b2_grp_sh
    b2_step_sh = env.b2_step_sh
    desc_i8_fmt = env.desc_i8_fmt
    has_cand_feat = env.has_cand_feat
    has_tok_ext = env.has_tok_ext
    max_ev = env.max_ev
    n_crit_grp_total = env.n_crit_grp_total
    n_grp_total = env.n_grp_total
    n_steps = env.n_steps
    rl_cfg = env.rl_cfg
    s_f32 = env.s_f32
    tok_row4_fmt = env.tok_row4_fmt
    u32_3d_fmt = env.u32_3d_fmt
    tok16_fmt = tpu_tok16_bf16_format(env.sh) if tok_row4_fmt is not None else None
    tv_cap = int(self._tv_ring.cap) if self._tv_ring is not None else 0
    tok_3d_fmt = (
        tpu_tok_bf16_3d_format(env.sh)
        if (tok_row4_fmt is not None and tv_cap >= 64 and (tv_cap % 64) == 0)
        else None
    )

    part_pkt_sds = PartitionedLeagueStep(
        maj_tok_pad128_u16=_sds((self._b_hero, 39, 128), jnp.uint16),
        maj_events_u32=_sds((self._b_hero, max_ev), jnp.uint32),
        maj_event_lens=_sds((self._b_hero,), jnp.int32),
        maj_desc_bk=_sds((self._b_hero, 32, 16), jnp.int8),
        maj_legal_counts=_sds((self._b_hero,), jnp.int32),
        min_tok_pad128_u16=_sds((self._b_opp, 39, 128), jnp.uint16),
        min_events_u32=_sds((self._b_opp, max_ev), jnp.uint32),
        min_event_lens=_sds((self._b_opp,), jnp.int32),
        min_desc_bk=_sds((self._b_opp, 32, 16), jnp.int8),
        min_legal_counts=_sds((self._b_opp,), jnp.int32),
        inv_slot=_sds((Bc,), jnp.int32),
        use_minor_u8=_sds((Bc,), jnp.uint8),
        priv_extra_u16=_sds((Bc, 39, PRIV_EXTRA_COLS), jnp.uint16),
        b1_cd1_u8=_sds(b1_step_sh, jnp.uint8),
        b2_wait_u32=_sds(b2_step_sh, jnp.uint32),
        b2_danger_u32=_sds(b2_step_sh, jnp.uint32),
        actor_seat=_sds((Bc,), jnp.int32),
        maj_tok_ext_u16=_sds((self._b_hero, 39, TOK_EXT_COLS_V73), jnp.uint16)
        if has_tok_ext
        else None,
        maj_cand_feat_u16=_sds((self._b_hero, 32, CAND_FEAT_COLS_V73), jnp.uint16)
        if has_cand_feat
        else None,
        min_tok_ext_u16=_sds((self._b_opp, 39, TOK_EXT_COLS_V73), jnp.uint16)
        if has_tok_ext
        else None,
        min_cand_feat_u16=_sds((self._b_opp, 32, CAND_FEAT_COLS_V73), jnp.uint16)
        if has_cand_feat
        else None,
    )
    raw_pkt_sds = RolloutRawStep(
        tok_pub_pad128_u16=_sds((Bc, 39, 128), jnp.uint16),
        priv_extra_u16=_sds((Bc, 39, PRIV_EXTRA_COLS), jnp.uint16),
        events_u32=_sds((Bc, max_ev), jnp.uint32),
        event_lens=_sds((Bc,), jnp.int32),
        desc_bk=_sds((Bc, 32, 16), jnp.int8),
        legal_counts=_sds((Bc,), jnp.int32),
        b1_cd1_u8=_sds(b1_step_sh, jnp.uint8),
        b2_wait_u32=_sds(b2_step_sh, jnp.uint32),
        b2_danger_u32=_sds(b2_step_sh, jnp.uint32),
        actor_seat=_sds((Bc,), jnp.int32),
        tok_ext_u16=_sds((Bc, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
        cand_feat_u16=_sds((Bc, 32, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
    )
    pkts_all_sds = PackedRolloutGroup(
        tok_pub_bf16=(
            None
            if self._packed_tok_pub
            else _sds((n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16, fmt=tok_row4_fmt)
        ),
        priv_extra_bf16=_sds(
            (n_grp_total, B_micro, 39, PRIV_EXTRA_COLS), jnp.bfloat16, fmt=tok16_fmt
        ),
        events_u32=_sds((n_grp_total, B_micro, max_ev), jnp.uint32, fmt=u32_3d_fmt),
        event_lens=_sds((n_grp_total, B_micro), jnp.int32),
        desc_bk=_sds((n_grp_total, B_micro, 32, 16), jnp.int8, fmt=desc_i8_fmt),
        legal_counts=_sds((n_grp_total, B_micro), jnp.int32),
        b1_cd1_u8=_sds(b1_all_sh, jnp.uint8),
        b2_wait_u32=_sds(b2_all_sh, jnp.uint32),
        b2_danger_u32=_sds(b2_all_sh, jnp.uint32),
        actor_seat=_sds((n_grp_total, B_micro), jnp.int32),
        tok_ext_bf16=(
            _sds((n_grp_total, B_micro, 39, TOK_EXT_COLS_V73), jnp.bfloat16, fmt=tok16_fmt)
            if has_tok_ext
            else None
        ),
        cand_feat_bf16=(
            _sds((n_grp_total, B_micro, 32, CAND_FEAT_COLS_V73), jnp.bfloat16, fmt=tok16_fmt)
            if has_cand_feat
            else None
        ),
        tok_tile_u32=(
            _sds((n_grp_total, B_micro, _TOK_TILE_U32_COLS), jnp.uint32, fmt=u32_3d_fmt)
            if self._packed_tok_pub
            else None
        ),
        tok_meta_bf16=(
            _sds((n_grp_total, B_micro, _TOK_META_ROWS, 128), jnp.bfloat16, fmt=tok_row4_fmt)
            if self._packed_tok_pub
            else None
        ),
    )
    pkts_all_sds_nopriv = pkts_all_sds._replace(priv_extra_bf16=None)
    ch_all_sds = _sds((n_grp_total, B_micro), jnp.int32)
    old_all_sds = _sds((n_grp_total, B_micro, 32), jnp.float32)
    hero_all_sds = _sds((n_grp_total, B_micro), jnp.bool_)
    outcomes_sds = StepOutcome(
        term_done=_sds((n_steps, Bc), jnp.bool_),
        kyoku_done=_sds((n_steps, Bc), jnp.bool_),
        term_rank4=_sds((n_steps, Bc, 4), jnp.int32),
        ds4_pts=_sds((n_steps, Bc, 4), jnp.float32),
        crn_key=_sds((n_steps, Bc), jnp.int32) if rl_cfg.crn_group == 4 else None,
        kyoku_vgrp_rp_abs=_sds((n_steps, Bc, 4, 4), jnp.float32) if rl_cfg.use_vgrp else None,
        crn_beta_lag=s_f32 if rl_cfg.crn_group == 4 else None,
        open_win4=(
            _sds((n_steps, Bc, 4), jnp.bool_) if float(rl_cfg.open_win_bonus) != 0.0 else None
        ),
        riichi_decl4=(
            _sds((n_steps, Bc, 4), jnp.bool_) if float(rl_cfg.riichi_penalty) != 0.0 else None
        ),
        gae_lam_inter=s_f32 if self._use_decoupled_gae_inter else None,
        dama_win4=(
            _sds((n_steps, Bc, 4), jnp.bool_)
            if float(getattr(rl_cfg, "dama_win_bonus", 0.0)) != 0.0
            else None
        ),
        opp_cv_scale=s_f32 if self._use_qboost_4seat else None,
        u4_seat_prof_id=(_sds((n_steps, Bc, 4), jnp.int32) if self._use_multi_utility else None),
        boot_u4_seat_prof_id=(_sds((C, Bc, 4), jnp.int32) if self._use_multi_utility else None),
        draw_obs_tile37=(_sds((n_steps, Bc), jnp.int8) if self._use_draw_cv37 else None),
        draw_u37_u8=(_sds((n_steps, Bc, 37), jnp.uint8) if self._use_draw_cv37 else None),
        draw_is_new=(_sds((n_steps, Bc), jnp.uint8) if self._use_draw_cv37 else None),
        draw_seat=(_sds((n_steps, Bc), jnp.uint8) if self._use_draw_cv37 else None),
    )
    if rl_cfg.unify_trunc_head:
        boot_pkt_sds = BootRawPacket(
            tok_pub_pad128_u16=None if self._packed_tok_pub else _sds((Bc, 39, 128), jnp.uint16),
            priv_extra_u16=_sds((Bc, 39, PRIV_EXTRA_COLS), jnp.uint16),
            events_u32=_sds((Bc, max_ev), jnp.uint32),
            event_lens=_sds((Bc,), jnp.int32),
            actor_seat=_sds((Bc,), jnp.int32),
            desc_bk=_sds((Bc, 32, 16), jnp.int8),
            legal_counts=_sds((Bc,), jnp.int32),
            boot_beh_lp=_sds((Bc, 32), jnp.float32),
            tok_ext_u16=_sds((Bc, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
            cand_feat_u16=_sds((Bc, 32, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
            tok_tile_u32=_sds((Bc, _TOK_TILE_U32_COLS), jnp.uint32)
            if self._packed_tok_pub
            else None,
            tok_meta_u16=_sds((Bc, _TOK_META_ROWS, 128), jnp.uint16)
            if self._packed_tok_pub
            else None,
        )
    else:
        boot_pkt_sds = BootRawPacket(
            tok_pub_pad128_u16=None if self._packed_tok_pub else _sds((Bc, 39, 128), jnp.uint16),
            priv_extra_u16=_sds((Bc, 39, PRIV_EXTRA_COLS), jnp.uint16),
            events_u32=_sds((Bc, max_ev), jnp.uint32),
            event_lens=_sds((Bc,), jnp.int32),
            actor_seat=_sds((Bc,), jnp.int32),
            tok_ext_u16=_sds((Bc, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
            tok_tile_u32=_sds((Bc, _TOK_TILE_U32_COLS), jnp.uint32)
            if self._packed_tok_pub
            else None,
            tok_meta_u16=_sds((Bc, _TOK_META_ROWS, 128), jnp.uint16)
            if self._packed_tok_pub
            else None,
        )
    boot_pkts_sds = tuple(boot_pkt_sds for _ in range(C))

    s_crit = (
        (rl_cfg.critic_replay_gens * n_crit_grp_total)
        if rl_cfg.critic_replay_gens > 0
        else n_crit_grp_total
    )
    crit_slab_sds = CriticReplayGroup(
        tok_pub_bf16=(
            None
            if self._packed_tok_pub
            else _sds((s_crit, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16, fmt=tok_row4_fmt)
        ),
        priv_extra_bf16=_sds(
            (s_crit, B_micro, 39, PRIV_EXTRA_COLS), jnp.bfloat16, fmt=tok_row4_fmt
        ),
        events_u32=_sds((s_crit, B_micro, max_ev), jnp.uint32, fmt=u32_3d_fmt),
        event_lens=_sds((s_crit, B_micro), jnp.int32),
        chosen_desc_i8=_sds((s_crit, B_micro, 16), jnp.int8),
        returns=_sds((s_crit, B_micro), jnp.float32),
        rank4_soft_tgt=_sds((s_crit, B_micro, 4, 4), jnp.float32),
        hlgauss_tgt=_sds((s_crit, B_micro), jnp.float32),
        hlgauss_mask=_sds((s_crit, B_micro), jnp.float32),
        tok_ext_bf16=(
            _sds((s_crit, B_micro, 39, TOK_EXT_COLS_V73), jnp.bfloat16, fmt=tok_row4_fmt)
            if has_tok_ext
            else None
        ),
        chosen_cand_feat_bf16=(
            _sds((s_crit, B_micro, CAND_FEAT_COLS_V73), jnp.bfloat16) if has_cand_feat else None
        ),
        u4_act=_sds((s_crit, B_micro, 4), jnp.float32) if self._use_multi_utility else None,
        tok_tile_u32=(
            _sds((s_crit, B_micro, _TOK_TILE_U32_COLS), jnp.uint32, fmt=u32_3d_fmt)
            if self._packed_tok_pub
            else None
        ),
        tok_meta_bf16=(
            _sds((s_crit, B_micro, _TOK_META_ROWS, 128), jnp.bfloat16, fmt=tok_row4_fmt)
            if self._packed_tok_pub
            else None
        ),
    )
    if self._has_tv_feature and self._tv_ring is not None:
        if self._packed_tok_pub:
            tv_ring_sds_tmp: tuple[jax.ShapeDtypeStruct, ...] = (
                _sds((self._tv_ring.cap, _TOK_TILE_U32_COLS), jnp.uint32),
                _sds((self._tv_ring.cap, _TOK_META_ROWS, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
                _sds((self._tv_ring.cap, 39, PRIV_EXTRA_COLS), jnp.bfloat16),
                _sds((self._tv_ring.cap, max_ev), jnp.uint32),
                _sds((self._tv_ring.cap,), jnp.int32),
                _sds((self._tv_ring.cap, 16), jnp.int8),
                _sds((self._tv_ring.cap,), jnp.float32),
                _sds((self._tv_ring.cap, 4, 4), jnp.float32),
            )
        else:
            tv_ring_sds_tmp = (
                _sds((self._tv_ring.cap, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16, fmt=tok_3d_fmt),
                _sds((self._tv_ring.cap, 39, PRIV_EXTRA_COLS), jnp.bfloat16),
                _sds((self._tv_ring.cap, max_ev), jnp.uint32),
                _sds((self._tv_ring.cap,), jnp.int32),
                _sds((self._tv_ring.cap, 16), jnp.int8),
                _sds((self._tv_ring.cap,), jnp.float32),
                _sds((self._tv_ring.cap, 4, 4), jnp.float32),
            )
        if has_tok_ext:
            tv_ring_sds_tmp = tv_ring_sds_tmp + (
                _sds((self._tv_ring.cap, 39, TOK_EXT_COLS_V73), jnp.bfloat16),
            )
        if has_cand_feat:
            tv_ring_sds_tmp = tv_ring_sds_tmp + (
                _sds((self._tv_ring.cap, CAND_FEAT_COLS_V73), jnp.bfloat16),
            )
        if self._use_multi_utility:
            tv_ring_sds_tmp = tv_ring_sds_tmp + (_sds((self._tv_ring.cap, 4), jnp.float32),)
        tv_ring_sds: tuple[jax.ShapeDtypeStruct, ...] | None = tv_ring_sds_tmp
    else:
        tv_ring_sds = None

    raw_grp_sds = RolloutRawStep(
        tok_pub_pad128_u16=_sds((B_micro, 39, 128), jnp.uint16),
        priv_extra_u16=_sds((B_micro, 39, PRIV_EXTRA_COLS), jnp.uint16),
        events_u32=_sds((B_micro, max_ev), jnp.uint32),
        event_lens=_sds((B_micro,), jnp.int32),
        desc_bk=_sds((B_micro, 32, 16), jnp.int8),
        legal_counts=_sds((B_micro,), jnp.int32),
        b1_cd1_u8=_sds(b1_grp_sh, jnp.uint8),
        b2_wait_u32=_sds(b2_grp_sh, jnp.uint32),
        b2_danger_u32=_sds(b2_grp_sh, jnp.uint32),
        actor_seat=_sds((B_micro,), jnp.int32),
        tok_ext_u16=_sds((B_micro, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
        cand_feat_u16=_sds((B_micro, 32, CAND_FEAT_COLS_V73), jnp.uint16)
        if has_cand_feat
        else None,
    )
    flat_groups_sds = tuple(raw_grp_sds for _ in range(n_grp_total))
    flat_raw_sds = tuple(raw_pkt_sds for _ in range(n_steps))
    flat_ch_sds = tuple(_sds((Bc,), jnp.int32) for _ in range(n_steps))
    flat_old_sds = tuple(_sds((Bc, 32), jnp.float32) for _ in range(n_steps))
    flat_hero_sds = tuple(_sds((Bc,), jnp.bool_) for _ in range(n_steps))
    flat_both_lp_sds = tuple(
        _sds((self._flat_league_total_rows, 32), jnp.float32) for _ in range(n_steps)
    )
    comb_slot_all_sds = _sds((n_steps, Bc), jnp.int32)

    gen_crit_slab_sds = CriticReplayGroup(
        tok_pub_bf16=(
            None
            if self._packed_tok_pub
            else _sds(
                (n_crit_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH),
                jnp.bfloat16,
                fmt=tok_row4_fmt,
            )
        ),
        priv_extra_bf16=_sds(
            (n_crit_grp_total, B_micro, 39, PRIV_EXTRA_COLS), jnp.bfloat16, fmt=tok_row4_fmt
        ),
        events_u32=_sds((n_crit_grp_total, B_micro, max_ev), jnp.uint32, fmt=u32_3d_fmt),
        event_lens=_sds((n_crit_grp_total, B_micro), jnp.int32),
        chosen_desc_i8=_sds((n_crit_grp_total, B_micro, 16), jnp.int8),
        returns=_sds((n_crit_grp_total, B_micro), jnp.float32),
        rank4_soft_tgt=_sds((n_crit_grp_total, B_micro, 4, 4), jnp.float32),
        hlgauss_tgt=_sds((n_crit_grp_total, B_micro), jnp.float32),
        hlgauss_mask=_sds((n_crit_grp_total, B_micro), jnp.float32),
        tok_ext_bf16=(
            _sds(
                (n_crit_grp_total, B_micro, 39, TOK_EXT_COLS_V73),
                jnp.bfloat16,
                fmt=tok_row4_fmt,
            )
            if has_tok_ext
            else None
        ),
        chosen_cand_feat_bf16=(
            _sds((n_crit_grp_total, B_micro, CAND_FEAT_COLS_V73), jnp.bfloat16)
            if has_cand_feat
            else None
        ),
        u4_act=(
            _sds((n_crit_grp_total, B_micro, 4), jnp.float32) if self._use_multi_utility else None
        ),
        tok_tile_u32=(
            _sds((n_crit_grp_total, B_micro, _TOK_TILE_U32_COLS), jnp.uint32, fmt=u32_3d_fmt)
            if self._packed_tok_pub
            else None
        ),
        tok_meta_bf16=(
            _sds(
                (n_crit_grp_total, B_micro, _TOK_META_ROWS, 128),
                jnp.bfloat16,
                fmt=tok_row4_fmt,
            )
            if self._packed_tok_pub
            else None
        ),
    )

    env.part_pkt_sds = part_pkt_sds
    env.raw_pkt_sds = raw_pkt_sds
    env.pkts_all_sds = pkts_all_sds
    env.pkts_all_sds_nopriv = pkts_all_sds_nopriv
    env.ch_all_sds = ch_all_sds
    env.old_all_sds = old_all_sds
    env.hero_all_sds = hero_all_sds
    env.outcomes_sds = outcomes_sds
    env.boot_pkts_sds = boot_pkts_sds
    env.crit_slab_sds = crit_slab_sds
    env.tv_ring_sds = tv_ring_sds
    env.raw_grp_sds = raw_grp_sds
    env.flat_groups_sds = flat_groups_sds
    env.flat_raw_sds = flat_raw_sds
    env.flat_ch_sds = flat_ch_sds
    env.flat_old_sds = flat_old_sds
    env.flat_hero_sds = flat_hero_sds
    env.flat_both_lp_sds = flat_both_lp_sds
    env.comb_slot_all_sds = comb_slot_all_sds
    env.gen_crit_slab_sds = gen_crit_slab_sds
