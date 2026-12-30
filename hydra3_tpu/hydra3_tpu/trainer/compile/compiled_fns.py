"""Typed trainer compile inputs and the final compiled trainer attribute bundle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompileInputs:
    """Read-only trainer attributes consumed while building compiled JIT closures."""

    actor_cfg: Any
    privq_cfg: Any
    rl_cfg: Any
    u4: Any
    kernel_ops: dict[str, Any]
    rollout_kernel_ops: dict[str, Any]
    pack_steps: int
    _actor_l2_init_wd: float
    _can_compact_crit_78: bool
    _can_compact_ema: bool
    _core_muon_lr_mult: float
    _crit_n_grp_total: int
    _critic_l2_init_wd: float
    _ema_compact_groups: int
    _ema_compact_groups_sp: int
    _has_fork_feature: bool
    _has_kickstart: bool
    _has_opd: bool
    _has_opd_buffer: bool
    _has_tok_ext: bool
    _has_tv_feature: bool
    _kickstart_temp: float
    _ks_scorer_weights: Any
    _ks_teacher_cfg: Any
    _ks_teacher_params: Any
    _ks_use_pallas: bool
    _ks_vmem_weights: Any
    _league_eff_opp_frac: float
    _loop_kd_weight: float
    _max_events: int
    _mu_k: int
    _mu_u4_table_d: Any
    _opd_mode: str
    _packed_tok_pub: bool
    _q_beh_commit_floor: float
    _sharding: Any
    _si_cfg: Any
    _skip_belief_targets: bool
    _static_league_opp_weights: Any
    _tv_bs: int
    _tv_min_fill: int
    _tv_ring: Any
    _use_actor_qpub: bool
    _use_actor_vh_priv: bool
    _use_draw_cv37: bool
    _use_imag_deal: bool
    _use_multi_utility: bool
    _use_privq_tql: bool
    _use_q_beh: bool
    _use_qboost_4seat: bool
    _use_reading_target: bool
    _use_single_interv: bool
    _use_vr2: bool
    _use_vr2_by_profile: bool
    _use_vr3_aux: bool
    _use_vr3_opp_cv4: bool
    _use_vr3_otb: bool


@dataclass
class CompiledFns:
    """All compiled trainer attributes applied onto the trainer at the end of `_compile_fns`."""

    _actor_apply_accum_opt: Any
    _actor_grad_add: Any
    _actor_grad_only: Any
    _actor_mb_step: Any
    _actor_opd_buf_step: Any
    _b_hero: int
    _b_hero_3: int
    _b_opp: int
    _b_opp_3: int
    _b_opp_3_caps: tuple[int, int, int]
    _b_strag: int
    _can_hoist_actor_bb: bool
    _can_hoist_privq_bb: bool
    _can_pack_a: bool
    _can_pack_q: bool
    _compute_opd_1ply_targets: Any
    _critic_mb_step: Any
    _desc_i8_fmt: Any
    _diag_weight_canaries: Any
    _ema_fn: Any
    _flat_league_total_rows: int
    _fork_actor_step: Any
    _fork_boot_val: Any
    _fork_grad_fn: Any
    _fork_privq_root: Any
    _gather_asi_cand: Any
    _gather_boot_lp: Any
    _has_extra_grad_input: bool
    _imag_ch20_scatter_add: Any
    _imag_ch20_std: Any
    _imag_deal_val_chunk: Any
    _inv_ngrp: Any
    _ks_teacher_compact_fn: Any
    _ks_teacher_compact_sp_fn: Any
    _ks_teacher_full_fn: Any
    _make_actor_apply_accum_opt_phase: Any
    _make_actor_mb_step_phase: Any
    _make_actor_opd_buf_step_phase: Any
    _make_critic_mb_step_phase: Any
    _make_sweep_and_gae_fn: Any
    _mega: Any
    _ovf_merge_slot: Any
    _ovf_pad_lp: Any
    _pack_actor_infer: Any
    _pack_actor_ro: Any
    _pack_out_s: Any
    _pack_out_s_nopriv: Any
    _pack_out_s_packed: Any
    _pack_out_s_packed_nopriv: Any
    _pack_privq_boot_infer: Any
    _pack_privq_infer: Any
    _pack_privq_ro: Any
    _pack_s35: Any
    _part_to_raw_step: Any
    _pkts_all_out_s: Any
    _pkts_all_packed_out_s: Any
    _pure_v_sweep: bool
    _rollout_step_league: Any
    _rollout_step_league_full_w8: Any
    _rollout_step_league_full_w8_si: Any
    _rollout_step_league_part_compact: Any
    _rollout_step_league_part_compact_si: Any
    _rollout_step_w8: Any
    _rollout_step_w8_si: Any
    _scale_ds4_pts: Any
    _skip_q_pub_kw: dict[str, Any]
    _stack_and_pack_part_rollout: Any
    _stack_and_pack_raw_groups: Any
    _stack_and_pack_raw_groups_both_lp: Any
    _stack_and_pack_raw_rollout: Any
    _sweep_and_gae: Any
    _sweep_and_gae_compact: Any
    _sweep_and_gae_ema_compact: Any
    _sweep_and_gae_ema_compact_sp: Any
    _sweep_and_gae_full: Any
    _sweep_and_gae_no_ema: Any
    _sweep_b_act: int
    _sweep_noslab_cache: dict[tuple[bool, int], Any]
    _tok_row4_fmt: Any
    _tv_b_sub: int
    _tv_separate_grad_fn: Any
    _tv_unif_eval: Any
    _tv_unif_eval_append: Any
    _u32_3d_fmt: Any
    _use_compact_ema: bool
    _use_contig_tv: bool
    _use_separate_tv: bool
    _use_unified_tv: bool
    _vr2_apply_and_gram: Any

    def apply_to(self, target: Any) -> None:
        target._actor_apply_accum_opt = self._actor_apply_accum_opt
        target._actor_grad_add = self._actor_grad_add
        target._actor_grad_only = self._actor_grad_only
        target._actor_mb_step = self._actor_mb_step
        target._actor_opd_buf_step = self._actor_opd_buf_step
        target._b_hero = self._b_hero
        target._b_hero_3 = self._b_hero_3
        target._b_opp = self._b_opp
        target._b_opp_3 = self._b_opp_3
        target._b_opp_3_caps = self._b_opp_3_caps
        target._b_strag = self._b_strag
        target._can_hoist_actor_bb = self._can_hoist_actor_bb
        target._can_hoist_privq_bb = self._can_hoist_privq_bb
        target._can_pack_a = self._can_pack_a
        target._can_pack_q = self._can_pack_q
        target._compute_opd_1ply_targets = self._compute_opd_1ply_targets
        target._critic_mb_step = self._critic_mb_step
        target._desc_i8_fmt = self._desc_i8_fmt
        target._diag_weight_canaries = self._diag_weight_canaries
        target._ema_fn = self._ema_fn
        target._flat_league_total_rows = self._flat_league_total_rows
        target._fork_actor_step = self._fork_actor_step
        target._fork_boot_val = self._fork_boot_val
        target._fork_grad_fn = self._fork_grad_fn
        target._fork_privq_root = self._fork_privq_root
        target._gather_asi_cand = self._gather_asi_cand
        target._gather_boot_lp = self._gather_boot_lp
        target._has_extra_grad_input = self._has_extra_grad_input
        target._imag_ch20_scatter_add = self._imag_ch20_scatter_add
        target._imag_ch20_std = self._imag_ch20_std
        target._imag_deal_val_chunk = self._imag_deal_val_chunk
        target._inv_ngrp = self._inv_ngrp
        target._ks_teacher_compact_fn = self._ks_teacher_compact_fn
        target._ks_teacher_compact_sp_fn = self._ks_teacher_compact_sp_fn
        target._ks_teacher_full_fn = self._ks_teacher_full_fn
        target._make_actor_apply_accum_opt_phase = self._make_actor_apply_accum_opt_phase
        target._make_actor_mb_step_phase = self._make_actor_mb_step_phase
        target._make_actor_opd_buf_step_phase = self._make_actor_opd_buf_step_phase
        target._make_critic_mb_step_phase = self._make_critic_mb_step_phase
        target._make_sweep_and_gae_fn = self._make_sweep_and_gae_fn
        target._mega = self._mega
        target._ovf_merge_slot = self._ovf_merge_slot
        target._ovf_pad_lp = self._ovf_pad_lp
        target._pack_actor_infer = self._pack_actor_infer
        target._pack_actor_ro = self._pack_actor_ro
        target._pack_out_s = self._pack_out_s
        target._pack_out_s_nopriv = self._pack_out_s_nopriv
        target._pack_out_s_packed = self._pack_out_s_packed
        target._pack_out_s_packed_nopriv = self._pack_out_s_packed_nopriv
        target._pack_privq_boot_infer = self._pack_privq_boot_infer
        target._pack_privq_infer = self._pack_privq_infer
        target._pack_privq_ro = self._pack_privq_ro
        target._pack_s35 = self._pack_s35
        target._part_to_raw_step = self._part_to_raw_step
        target._pkts_all_out_s = self._pkts_all_out_s
        target._pkts_all_packed_out_s = self._pkts_all_packed_out_s
        target._pure_v_sweep = self._pure_v_sweep
        target._rollout_step_league = self._rollout_step_league
        target._rollout_step_league_full_w8 = self._rollout_step_league_full_w8
        target._rollout_step_league_full_w8_si = self._rollout_step_league_full_w8_si
        target._rollout_step_league_part_compact = self._rollout_step_league_part_compact
        target._rollout_step_league_part_compact_si = self._rollout_step_league_part_compact_si
        target._rollout_step_w8 = self._rollout_step_w8
        target._rollout_step_w8_si = self._rollout_step_w8_si
        target._scale_ds4_pts = self._scale_ds4_pts
        target._skip_q_pub_kw = self._skip_q_pub_kw
        target._stack_and_pack_part_rollout = self._stack_and_pack_part_rollout
        target._stack_and_pack_raw_groups = self._stack_and_pack_raw_groups
        target._stack_and_pack_raw_groups_both_lp = self._stack_and_pack_raw_groups_both_lp
        target._stack_and_pack_raw_rollout = self._stack_and_pack_raw_rollout
        target._sweep_and_gae = self._sweep_and_gae
        target._sweep_and_gae_compact = self._sweep_and_gae_compact
        target._sweep_and_gae_ema_compact = self._sweep_and_gae_ema_compact
        target._sweep_and_gae_ema_compact_sp = self._sweep_and_gae_ema_compact_sp
        target._sweep_and_gae_full = self._sweep_and_gae_full
        target._sweep_and_gae_no_ema = self._sweep_and_gae_no_ema
        target._sweep_b_act = self._sweep_b_act
        target._sweep_noslab_cache = self._sweep_noslab_cache
        target._tok_row4_fmt = self._tok_row4_fmt
        target._tv_b_sub = self._tv_b_sub
        target._tv_separate_grad_fn = self._tv_separate_grad_fn
        target._tv_unif_eval = self._tv_unif_eval
        target._tv_unif_eval_append = self._tv_unif_eval_append
        target._u32_3d_fmt = self._u32_3d_fmt
        target._use_compact_ema = self._use_compact_ema
        target._use_contig_tv = self._use_contig_tv
        target._use_separate_tv = self._use_separate_tv
        target._use_unified_tv = self._use_unified_tv
        target._vr2_apply_and_gram = self._vr2_apply_and_gram
