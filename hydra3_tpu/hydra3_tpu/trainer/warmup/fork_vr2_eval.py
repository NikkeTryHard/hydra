from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ...config import CAND_FEAT_COLS_V73, PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, TOK_EXT_COLS_V73
from ...eval_tpu import _call_slices_fn, _flat_total_words
from ...kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS as _TOK_META_ROWS
from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS
from .state import WarmupEnv


def _lower_eval_aux(
    self: Any,
    env: WarmupEnv,
    lowered_jobs: list[tuple[str, Any]],
    *,
    use_2cohort_forks: bool,
    include_tv_unif_eval: bool,
) -> None:
    B_micro = env.B_micro
    Bc = env.Bc
    C = env.C
    T = env.T
    _sds = env._sds
    a_inf_sds = env.a_inf_sds
    can_skip_priv_wu = env.can_skip_priv_wu
    ch_all_sds = env.ch_all_sds
    fps_fn = env.fps_fn
    has_cand_feat = env.has_cand_feat
    has_tok_ext = env.has_tok_ext
    hero_all_sds = env.hero_all_sds
    max_ev = env.max_ev
    n_grp_total = env.n_grp_total
    n_steps = env.n_steps
    old_all_sds = env.old_all_sds
    pkts_all_sds = env.pkts_all_sds
    pkts_all_sds_nopriv = env.pkts_all_sds_nopriv
    q_boot_sds = env.q_boot_sds
    q_inf_sds = env.q_inf_sds
    q_p_sds = env.q_p_sds
    q_ro_sds = env.q_ro_sds
    rk_sds = env.rk_sds
    rl_cfg = env.rl_cfg
    s_f32 = env.s_f32
    s_i32 = env.s_i32
    tv_ring_sds = env.tv_ring_sds
    wire_v = env.wire_v

    if self._has_fork_feature and self._fork_actual_pairs > 0:
        P, B_f, _ = self._fork_shapes(use_2c=use_2cohort_forks)
        fork_batch_sds: tuple[Any, ...] = (
            _sds((P, 39, 128), jnp.uint16),
            _sds((P, 39, PRIV_EXTRA_COLS), jnp.uint16),
            _sds((P, max_ev), jnp.uint32),
            _sds((P,), jnp.int32),
            _sds((P, 16), jnp.int8),
            _sds((P, 16), jnp.int8),
            _sds((P,), jnp.float32),
            _sds((P,), jnp.bool_),
            _sds((P,), jnp.bool_),
        )
        if rl_cfg.fork_delta_p or rl_cfg.fork_triangle_k3 or rl_cfg.fork_asi_ppi or has_tok_ext:
            fork_batch_sds = fork_batch_sds + (
                _sds((P, 4), jnp.float32) if rl_cfg.fork_delta_p else None,
                _sds((P,), jnp.float32) if rl_cfg.fork_asi_ppi else None,
                _sds((P, 16), jnp.int8) if rl_cfg.fork_triangle_k3 else None,
                _sds((P, 4), jnp.float32)
                if (rl_cfg.fork_triangle_k3 and rl_cfg.fork_delta_p)
                else None,
                _sds((P, 4), jnp.float32)
                if (rl_cfg.fork_triangle_k3 and rl_cfg.fork_delta_p)
                else None,
                _sds((P,), jnp.float32) if rl_cfg.fork_triangle_k3 else None,
                _sds((P,), jnp.float32) if rl_cfg.fork_triangle_k3 else None,
                _sds((P,), jnp.bool_) if rl_cfg.fork_triangle_k3 else None,
            )
        if has_tok_ext:
            fork_batch_sds = fork_batch_sds + (
                _sds((P, 39, TOK_EXT_COLS_V73), jnp.uint16),
                _sds((P, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
                _sds((P, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
                _sds((P, CAND_FEAT_COLS_V73), jnp.uint16)
                if (has_cand_feat and rl_cfg.fork_triangle_k3)
                else None,
            )
        if self._use_multi_utility:
            fork_batch_sds = fork_batch_sds + (_sds((P, 4), jnp.float32),)
        if rl_cfg.fork_asi_ppi and self._asi_cand_cap > 0:
            lowered_jobs.append(
                (
                    "gather_asi_cand",
                    self._gather_asi_cand.lower(
                        old_all_sds,
                        old_all_sds,
                        _sds((self._asi_cand_cap,), jnp.int32),
                    ),
                )
            )
        lowered_jobs.append(
            (
                "fork_grad",
                self._fork_grad_fn.lower(q_p_sds, fork_batch_sds, s_f32),
            )
        )
        if fps_fn is not None:
            fork_flat_slices = _call_slices_fn(fps_fn, B_f, 0, wire_version=wire_v)
            fork_flat_fn = self._get_fork_actor_step_flat_u32_fn(fork_flat_slices, B_f)
            lowered_jobs.append(
                (
                    "fork_actor_step_flat_u32",
                    fork_flat_fn.lower(
                        a_inf_sds,
                        _sds((_flat_total_words(fork_flat_slices),), jnp.uint32),
                        _sds((B_f,), jnp.bool_),
                    ),
                )
            )
        fork_act_v73_bf: tuple[Any, ...] = (
            (_sds((B_f, 39, TOK_EXT_COLS_V73), jnp.uint16),) if has_tok_ext else ()
        ) + ((_sds((B_f, 32, CAND_FEAT_COLS_V73), jnp.uint16),) if has_cand_feat else ())
        lowered_jobs.append(
            (
                "fork_actor_step",
                self._fork_actor_step.lower(
                    a_inf_sds,
                    _sds((B_f, 39, 128), jnp.uint16),
                    _sds((B_f, max_ev), jnp.uint32),
                    _sds((B_f,), jnp.int32),
                    _sds((B_f, 32, 16), jnp.int8),
                    _sds((B_f,), jnp.int32),
                    _sds((B_f,), jnp.bool_),
                    *fork_act_v73_bf,
                ),
            )
        )
        fork_act_v73_p: tuple[Any, ...] = (
            (_sds((P, 39, TOK_EXT_COLS_V73), jnp.uint16),) if has_tok_ext else ()
        ) + ((_sds((P, 32, CAND_FEAT_COLS_V73), jnp.uint16),) if has_cand_feat else ())
        if P != B_f:
            lowered_jobs.append(
                (
                    "fork_actor_root",
                    self._fork_actor_step.lower(
                        a_inf_sds,
                        _sds((P, 39, 128), jnp.uint16),
                        _sds((P, max_ev), jnp.uint32),
                        _sds((P,), jnp.int32),
                        _sds((P, 32, 16), jnp.int8),
                        _sds((P,), jnp.int32),
                        _sds((P,), jnp.bool_),
                        *fork_act_v73_p,
                    ),
                )
            )
        fork_privq_tail: tuple[Any, ...] = fork_act_v73_p
        if self._use_multi_utility:
            fork_privq_tail = (
                _sds((P, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
                _sds((P, 32, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
                _sds((P, 4), jnp.float32),
            )
        lowered_jobs.append(
            (
                "fork_privq_root",
                self._fork_privq_root.lower(
                    q_inf_sds,
                    _sds((P, 39, 128), jnp.uint16),
                    _sds((P, 39, PRIV_EXTRA_COLS), jnp.uint16),
                    _sds((P, max_ev), jnp.uint32),
                    _sds((P,), jnp.int32),
                    _sds((P, 32, 16), jnp.int8),
                    _sds((P,), jnp.int32),
                    *fork_privq_tail,
                ),
            )
        )
        fork_boot_tail: tuple[Any, ...] = (
            (_sds((B_f, 39, TOK_EXT_COLS_V73), jnp.uint16),) if has_tok_ext else ()
        )
        if self._use_multi_utility:
            fork_boot_tail = (
                (_sds((B_f, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None),
                _sds((B_f, 4), jnp.float32),
            )
        lowered_jobs.append(
            (
                "fork_boot_val",
                self._fork_boot_val.lower(
                    q_boot_sds,
                    _sds((B_f, 39, 128), jnp.uint16),
                    _sds((B_f, 39, PRIV_EXTRA_COLS), jnp.uint16),
                    _sds((B_f, max_ev), jnp.uint32),
                    _sds((B_f,), jnp.int32),
                    _sds((B_f,), jnp.int32),
                    _sds((B_f,), jnp.int32),
                    *fork_boot_tail,
                ),
            )
        )

    if self._use_separate_tv and tv_ring_sds is not None:
        lowered_jobs.append(
            (
                "tv_separate_grad",
                self._tv_separate_grad_fn.lower(q_p_sds, tv_ring_sds, s_i32, rk_sds, s_i32, s_f32),
            )
        )

    if self._use_vr2 and self._vr2_apply_and_gram is not None:
        vr2_w_sds = (
            _sds((self._mu_k, self._vr2_dim), jnp.float32)
            if self._use_vr2_by_profile
            else _sds((self._vr2_dim,), jnp.float32)
        )
        has_vr3_extra_sds = bool(
            self._use_vr3_opp_cv4
            or self._use_vr3_draw_cv37
            or self._use_vr3_otb
            or self._use_vr3_oos_shrink
        )
        if has_vr3_extra_sds:
            vr2_tail: tuple[Any, ...] = (
                s_f32 if self._use_decoupled_gae_inter else None,
                _sds((n_steps, Bc, 4), jnp.int32) if self._use_vr2_by_profile else None,
                _sds((T, C * Bc, 4), jnp.float32) if self._use_vr3_opp_cv4 else None,
                _sds((T, C * Bc, 4, 2), jnp.float32) if self._use_vr3_draw_cv37 else None,
                _sds((n_grp_total, B_micro), jnp.float32) if self._use_vr3_otb else None,
                _sds((11,), jnp.float32) if self._use_vr3_otb else None,
                s_f32 if self._use_vr3_oos_shrink else None,
                s_f32 if self._use_vr3_oos_shrink else None,
            )
        else:
            vr2_tail = (
                (
                    s_f32 if self._use_decoupled_gae_inter else None,
                    _sds((n_steps, Bc, 4), jnp.int32),
                )
                if self._use_vr2_by_profile
                else ((s_f32,) if self._use_decoupled_gae_inter else ())
            )
        vr2_args: tuple[Any, ...] = (
            _sds((n_grp_total, B_micro), jnp.float32),
            pkts_all_sds,
            ch_all_sds,
            old_all_sds,
            old_all_sds,
            hero_all_sds,
            _sds((n_steps, Bc), jnp.bool_),
            _sds((n_steps, Bc), jnp.bool_),
            _sds((C, T, Bc, 4, self._aivat_base_ch), jnp.float32),
            vr2_w_sds,
            s_f32,
            _sds((4,), jnp.float32),
            _sds((n_steps, Bc), jnp.int32) if rl_cfg.crn_group == 4 else None,
            s_f32 if rl_cfg.crn_group == 4 else None,
            _sds((C, T, Bc, 4), jnp.float32) if self._use_imag_deal else None,
            _sds((n_steps, Bc, 4, 4), jnp.float32) if rl_cfg.use_vgrp else None,
        ) + vr2_tail
        lowered_jobs.append(
            (
                "vr2_apply_and_gram",
                self._vr2_apply_and_gram.lower(*vr2_args),
            )
        )
        if can_skip_priv_wu:
            vr2_args_nopriv = (vr2_args[0], pkts_all_sds_nopriv) + vr2_args[2:]
            lowered_jobs.append(
                (
                    "vr2_apply_and_gram_nopriv",
                    self._vr2_apply_and_gram.lower(*vr2_args_nopriv),
                )
            )
        if self._use_imag_deal and self._imag_deal_val_chunk is not None:
            cb = self._imag_chunk_b
            imag_tail: tuple[Any, ...] = (
                (
                    _sds((cb, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
                    _sds((cb, 4, 4), jnp.float32),
                )
                if self._use_multi_utility
                else ((_sds((cb, 39, TOK_EXT_COLS_V73), jnp.uint16),) if has_tok_ext else ())
            )
            lowered_jobs.append(
                (
                    "imag_deal_val_chunk",
                    self._imag_deal_val_chunk.lower(
                        q_boot_sds,
                        _sds((cb, 39, 128), jnp.uint16),
                        _sds((cb, 39, PRIV_EXTRA_COLS), jnp.uint16),
                        _sds((cb, max_ev), jnp.uint32),
                        _sds((cb,), jnp.int32),
                        _sds((cb,), jnp.int32),
                        *imag_tail,
                    ),
                )
            )
            if self._imag_ch20_scatter_add is not None:
                lowered_jobs.append(
                    (
                        "imag_ch20_scatter_add",
                        self._imag_ch20_scatter_add.lower(
                            _sds((C, T, Bc, 4), jnp.float32),
                            _sds((cb, 4), jnp.float32),
                            _sds((cb,), jnp.int32),
                            _sds((cb,), jnp.float32),
                        ),
                    )
                )
            if self._imag_ch20_std is not None:
                lowered_jobs.append(
                    (
                        "imag_ch20_std",
                        self._imag_ch20_std.lower(
                            _sds((C, T, Bc, 4), jnp.float32),
                            s_f32,
                        ),
                    )
                )

    if include_tv_unif_eval and self._tv_ring is not None:
        B_u = 512
        if self._use_multi_utility:
            tv_eval_tail: tuple[Any, ...] = (
                _sds((B_u, 39, TOK_EXT_COLS_V73), jnp.bfloat16) if has_tok_ext else None,
                _sds((B_u, CAND_FEAT_COLS_V73), jnp.bfloat16) if has_cand_feat else None,
                _sds((B_u, 4), jnp.float32),
            )
        elif has_cand_feat:
            tv_eval_tail = (
                _sds((B_u, 39, TOK_EXT_COLS_V73), jnp.bfloat16),
                _sds((B_u, CAND_FEAT_COLS_V73), jnp.bfloat16),
            )
        elif has_tok_ext:
            tv_eval_tail = (_sds((B_u, 39, TOK_EXT_COLS_V73), jnp.bfloat16),)
        else:
            tv_eval_tail = ()
        tv_eval_tok_sds: Any = (
            (
                _sds((B_u, _TOK_TILE_U32_COLS), jnp.uint32),
                _sds((B_u, _TOK_META_ROWS, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
            )
            if self._packed_tok_pub
            else _sds((B_u, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16)
        )
        lowered_jobs.append(
            (
                "tv_unif_eval",
                self._tv_unif_eval.lower(
                    q_ro_sds,
                    tv_eval_tok_sds,
                    _sds((B_u, 39, PRIV_EXTRA_COLS), jnp.bfloat16),
                    _sds((B_u, max_ev), jnp.uint32),
                    _sds((B_u,), jnp.int32),
                    _sds((B_u, 16), jnp.int8),
                    _sds((B_u,), jnp.float32),
                    _sds((B_u, 4, 4), jnp.float32),
                    *tv_eval_tail,
                ),
            )
        )
