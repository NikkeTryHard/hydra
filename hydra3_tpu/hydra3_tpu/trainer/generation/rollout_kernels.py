from __future__ import annotations

import numpy as np

from ...credit_exposure_diag import theoretical_equal_rate_exposure
from ...eval_tpu import _call_slices_fn, _flat_total_words
from ..boot_capability_helpers import (
    _supports_encode_belief,
    _supports_packed_select_tv_uniform_into,
    _supports_skip_compact_cached,
    _supports_tick_meta,
)
from ..exposure_helpers import _effective_league_table_probs
from ..raw_unpack_k_views import _build_raw_k_slot_views
from .state import GenerationState


def configure_rollout_kernels(self, ctx: GenerationState) -> None:
    ctx.flat_rollout_3opp_split_si_fn = (
        self._get_rollout_step_league_3opp_flat_split_bf16_fn(ctx.part4_slices, with_si=True)
        if (self._use_single_interv and ctx.use_split_flat_3opp and ctx.part4_slices is not None)
        else None
    )
    ctx.flat_rollout_3opp_fn = (
        self._get_rollout_step_league_3opp_flat_u32_fn(ctx.part4_slices)
        if (
            ctx.use_flat_rollout_league
            and ctx.has_flat_3opp_pack
            and (ctx.part4_slices is not None)
            and (not ctx.use_split_flat_3opp)
        )
        else None
    )
    ctx.flat_rollout_3opp_si_fn = (
        self._get_rollout_step_league_3opp_flat_u32_fn(ctx.part4_slices, with_si=True)
        if (
            self._use_single_interv
            and ctx.use_flat_rollout_league
            and ctx.has_flat_3opp_pack
            and (ctx.part4_slices is not None)
            and (not ctx.use_split_flat_3opp)
        )
        else None
    )
    ctx.has_3opp_rollout_fn = (ctx.flat_rollout_3opp_split_fn is not None) or (
        ctx.flat_rollout_3opp_fn is not None
    )
    ctx.has_flat_eval_pack = hasattr(ctx.pool, "pack_eval_step_flat_u32")
    ctx.strag_scatter_fn = (
        self._get_rollout_step_strag_scatter_u32_fn(
            self._b_strag,
            _call_slices_fn(ctx.fps_fn, self._b_strag, 0, wire_version=ctx.wire_v),
        )
        if (
            ctx.use_flat_rollout_league
            and ctx.has_flat_eval_pack
            and (ctx.fps_fn is not None)
            and (self._b_strag > 0)
        )
        else None
    )
    ctx.flat_selfplay_fn = (
        self._get_rollout_step_selfplay_raw1_fn(ctx.eff_raw1_slices)
        if (ctx.use_flat_rollout_selfplay and ctx.eff_raw1_slices is not None)
        else None
    )
    ctx.flat_selfplay_si_fn = (
        self._get_rollout_step_selfplay_raw1_fn(ctx.eff_raw1_slices, with_si=True)
        if (
            self._use_single_interv
            and ctx.use_flat_rollout_selfplay
            and ctx.eff_raw1_slices is not None
        )
        else None
    )
    ctx.unpart_lp_chunk_fn = (
        self._get_unpart_both_lp_chunk_fn(ctx.K_stage) if ctx.use_chunked_old_lp else None
    )
    ctx.n_raw_k_slots_per_c = min(self._raw_k_slots_per_cohort, max(1, 64 // max(1, ctx.C)))
    ctx.raw_k_slot_views = None
    if ctx.use_flat_raw_k and ctx.eff_raw_k_slices is not None and ctx.has_init_raw_k:
        ctx.pool.init_raw_k_staging(ctx.K_stage, ctx.n_raw_k_slots_per_c * ctx.C)
        ctx.exp_rk_words = _flat_total_words(ctx.eff_raw_k_slices)
        ctx.rk0_u32 = ctx.pool.get_raw_k_flat_u32(0)
        if int(ctx.rk0_u32.size) < ctx.exp_rk_words:
            raise ValueError(
                f"Pool raw_k_flat_u32 size ({int(ctx.rk0_u32.size)} words) < expected "
                f"flat_raw_k_slices total_words ({ctx.exp_rk_words}, wire_version={ctx.wire_v}, "
                f"packed_tok_pub={self._packed_tok_pub})"
            )
        if not ctx.use_cpp_fused_pack_stage:
            ctx.raw_k_slot_views = []
            for _omp_loop_1 in range(ctx.n_raw_k_slots_per_c * ctx.C):
                ctx.slot_i = _omp_loop_1
                ctx.rk_u32 = ctx.pool.get_raw_k_flat_u32(ctx.slot_i)
                ctx.raw_k_slot_views.append(
                    (
                        ctx.rk_u32,
                        _build_raw_k_slot_views(
                            ctx.rk_u32,
                            ctx.eff_raw_k_slices,
                            ctx.K_stage,
                            ctx.Bc,
                            wire_version=ctx.wire_v,
                            skip_belief_targets=ctx.skip_belief_targets,
                        ),
                    )
                )
    ctx.raw1_host_views_c = (
        [
            (
                ctx._get_views(c)["raw1_u32"][: ctx.s_tail_raw1].view(ctx.bf16_np_dtype),
                ctx._get_views(c)["raw1_u32"][ctx.s_tail_raw1 : ctx.lean_end_raw1],
            )
            for c in range(ctx.C)
        ]
        if (ctx.use_flat_rollout_selfplay and ctx.is_native_pool)
        else None
    )
    ctx.raw1_lean_seat_copy_c = (
        [
            (
                ctx._get_views(c)["raw1_u32"][ctx.lean_seat_start_raw1 : ctx.lean_end_raw1],
                ctx._get_views(c)["raw1_u32"][
                    ctx.orig_seat_start_raw1 : ctx.orig_seat_start_raw1 + ctx.seat_span_raw1
                ],
            )
            for c in range(ctx.C)
        ]
        if (ctx.use_flat_rollout_selfplay and ctx.is_native_pool and ctx.can_lean_raw1)
        else None
    )
    self._configure_pool_vr3(ctx.pool)
    if self._use_vr2:
        ctx.has_aivat_delta28 = bool(
            getattr(ctx.rl_cfg, "aivat_v28", False) and ("aivat_delta28" in ctx.sample_v0)
        )
        if (not ctx.has_aivat_delta28) and ("aivat_step_delta" not in ctx.sample_v0):
            raise RuntimeError(
                "aivat_in_rl=True requires a MahCuTpuPool constructed with "
                "enable_aivat_vr2=True exposing views(c)['aivat_step_delta']."
            )
        if self._use_imag_deal and not (
            hasattr(ctx.pool, "clear_imag_deals")
            and hasattr(ctx.pool, "capture_imag_deals")
            and hasattr(ctx.pool, "materialize_captured_imag_deals")
        ):
            raise RuntimeError(
                "aivat_in_rl=True with imag_deal_m > 0 requires MahCuTpuPool with "
                "clear_imag_deals / capture_imag_deals / materialize_captured_imag_deals."
            )
    else:
        ctx.has_aivat_delta28 = False
    ctx.use_skip_compact_rollout = (
        _supports_skip_compact_cached(ctx.pool)
        and ("cand_action_id_bk" in ctx.sample_v0)
        and ("desc_bk" in ctx.sample_v0)
    )
    ctx.step_belief_kw = (
        {"encode_belief": False}
        if (ctx.skip_belief_targets and _supports_encode_belief(ctx.pool))
        else {}
    )
    ctx.has_cpp_tv_select = hasattr(ctx.pool, "select_tv_capture")
    ctx.use_cpp_tv_uniform_into = bool(
        (self._tv_ring is not None)
        and (
            (not self._packed_tok_pub)
            or (self._tv_ring._cpp_bridge is not None)
            or _supports_packed_select_tv_uniform_into(ctx.pool)
        )
        and self._tv_ring.uniform_train
        and hasattr(ctx.pool, "select_tv_uniform_into")
        and (getattr(ctx.pool, "max_events", self._tv_ring.max_events) == self._tv_ring.max_events)
        and (getattr(ctx.pool, "batch_per_cohort", ctx.Bc) == ctx.Bc)
        and (
            getattr(ctx.pool, "wire_version", self._tv_ring.wire_version)
            == self._tv_ring.wire_version
        )
    )
    self.last_league_slot_stats = {}
    ctx.league_slot_sum = {}
    ctx.league_slot_cnt = {}
    ctx.deficit_arr = (
        np.asarray(ctx.league_slot_deficit, dtype=np.float64)
        if (
            ctx.league_slot_deficit is not None
            and len(ctx.league_slot_deficit) == len(ctx.opp_list)
        )
        else None
    )
    if ctx.use_league:
        self._ensure_persistent_league_state(
            len(ctx.opp_list),
            opp_weights=ctx.opp_w_norm,
            deficit=ctx.deficit_arr,
            opp_mass=ctx.opp_mass,
        )
        assert self._seat_hero_mask is not None and self._seat_opp_slot is not None
        ctx.rot_g = max(0, int(ctx.rl_cfg.league_rotate_gens))
        ctx.all_overdue = ctx.rot_g > 0 and all(
            (ctx.gen - self._cohort_last_rot_gen[c]) >= ctx.rot_g for c in range(ctx.C)
        )
        ctx.all_slot0 = all(bool(np.all(self._seat_opp_slot[c] <= 0)) for c in range(ctx.C))
        ctx.all_cur0 = all(all(int(s) == 0 for s in p) for p in self._cohort_palette)
        ctx.transitioned_on = (not self._league_was_active) and ctx.all_cur0
        if (
            ctx.rot_g > 0
            and ctx.C > 1
            and ctx.all_overdue
            and (ctx.transitioned_on or ctx.all_slot0)
        ):
            self._cohort_last_rot_gen = [ctx.gen - (c * ctx.rot_g) // ctx.C for c in range(ctx.C)]
        self._league_was_active = True
        ctx.n_opp_len = len(ctx.opp_list)
        if len(self._cohort_palette_probs) != ctx.C:
            self._cohort_palette_probs = [(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) for _ in range(ctx.C)]
        ctx.act_set_small = None
        if ctx.opp_w_norm is not None:
            ctx.act_idx_live = np.flatnonzero(ctx.opp_w_norm > 1.0e-12)
            if 1 <= ctx.act_idx_live.size <= 3:
                ctx.act_set_small = {int(x) for x in ctx.act_idx_live.tolist()}
        for _omp_loop_2 in range(ctx.C):
            ctx.c = _omp_loop_2
            ctx.pal_c = self._cohort_palette[ctx.c]
            self._cohort_palette[ctx.c] = (
                int(ctx.pal_c[0]) % ctx.n_opp_len,
                int(ctx.pal_c[1]) % ctx.n_opp_len,
                int(ctx.pal_c[2]) % ctx.n_opp_len,
            )
            ctx.sos_c = self._seat_opp_slot[ctx.c]
            ctx.live_m = ctx.sos_c >= 0
            if bool(np.any(ctx.live_m & (ctx.sos_c >= ctx.n_opp_len))):
                ctx.sos_c[ctx.live_m] = np.mod(ctx.sos_c[ctx.live_m], ctx.n_opp_len)
            ctx.sent_m = ctx.sos_c <= -2
            if bool(np.any(ctx.sent_m)):
                for _omp_loop_3 in np.unique(ctx.sos_c[ctx.sent_m]).tolist():
                    ctx.s_neg = _omp_loop_3
                    if int(ctx.s_neg) not in self._evicted_straggler_pool:
                        ctx.sos_c[ctx.sos_c == int(ctx.s_neg)] = self._cohort_palette[ctx.c][0]
            self._seat_hero_mask[ctx.c] = ctx.sos_c == -1
            if ctx.n_opp_len <= 1:
                self._cohort_palette[ctx.c] = (0, 0, 0)
                self._cohort_palette_probs[ctx.c] = (1.0, 0.0, 0.0)
            elif (
                ctx.rl_cfg.league_rotate_gens > 0
                and (ctx.gen - self._cohort_last_rot_gen[ctx.c]) >= ctx.rl_cfg.league_rotate_gens
            ):
                self._cohort_palette[ctx.c], self._cohort_palette_probs[ctx.c] = (
                    self._draw_cohort_palette(
                        ctx.n_opp_len, opp_weights=ctx.opp_w_norm, deficit=ctx.deficit_arr
                    )
                )
                self._cohort_last_rot_gen[ctx.c] = int(ctx.gen)
            elif (
                ctx.act_set_small is not None
                and set(self._cohort_palette[ctx.c]) == ctx.act_set_small
            ) or ((not self._cohort_palette_probs_restored) and (ctx.opp_w_norm is not None)):
                self._cohort_palette[ctx.c], self._cohort_palette_probs[ctx.c] = (
                    self._draw_cohort_palette(
                        ctx.n_opp_len, opp_weights=ctx.opp_w_norm, deficit=ctx.deficit_arr
                    )
                )
            self._cohort_cur_opp_slot[ctx.c] = int(self._cohort_palette[ctx.c][0])
        if ctx.opp_w_norm is not None:
            self._cohort_palette_probs_restored = True
        ctx.probs_eff_gen = _effective_league_table_probs(self._league_probs4, ctx.opp_mass)
        if not self._solo_exposure_warned:
            ctx.theo_eff_solo = (
                self._league_theo_solo_share
                if ctx.probs_eff_gen is self._league_probs4
                else float(theoretical_equal_rate_exposure(ctx.probs_eff_gen)[3])
            )
            self._maybe_warn_solo_exposure_dilution(
                probs4=ctx.probs_eff_gen,
                theo_solo_share=ctx.theo_eff_solo,
                gen=ctx.gen,
            )
    else:
        self._league_was_active = False
        ctx.probs_eff_gen = self._league_probs4
    ctx.use_crn_key = ctx.rl_cfg.crn_group == 4
    ctx.use_vgrp = bool(ctx.rl_cfg.use_vgrp and self._vgrp_oracle is not None)
    ctx.fork_rng = np.random.default_rng(self.seed + ctx.gen * 1009)
    ctx.fork_schedule = {}
    ctx.fork_sel_map = {}
    ctx.fork_n_per_wave = 0
    ctx.fork_unif_mask = np.zeros((max(1, ctx.rl_cfg.fork_max_count),), dtype=np.bool_)
    ctx.fork_ref_action_ids = np.full((max(1, ctx.rl_cfg.fork_max_count),), -1, dtype=np.int32)
    ctx.fork_prof_seat_np = None
    ctx.use_asi_ppi = bool(ctx.do_forks and ctx.rl_cfg.fork_asi_ppi and self._asi_cand_cap > 0)
    ctx.use_tick_meta = _supports_tick_meta(ctx.pool)
    ctx.asi_flat_idx = np.zeros((max(1, self._asi_cand_cap),), dtype=np.int32)
    ctx.asi_lc = np.zeros((max(1, self._asi_cand_cap),), dtype=np.int32)
    ctx.asi_riichi = np.zeros((max(1, self._asi_cand_cap),), dtype=np.uint8)
    ctx.asi_call = np.zeros((max(1, self._asi_cand_cap),), dtype=np.uint8)
    ctx.asi_exec_act = np.full((max(1, self._asi_cand_cap),), -1, dtype=np.int32)
    ctx.asi_count = 0
    ctx.asi_wave_targets = []
    ctx.fork_asi_ess = 0.0
    if ctx.do_forks:
        ctx.n_waves = min(max(1, ctx.rl_cfg.fork_waves), ctx.N_steps)
        ctx.actual_pairs, _, _ = self._fork_shapes(use_2c=(ctx.pool.num_cohorts >= 4))
        if ctx.use_asi_ppi:
            if hasattr(ctx.pool, "clear_fork_snaps"):
                ctx.pool.clear_fork_snaps()
            ctx.base_w = self._asi_cand_cap // ctx.n_waves
            ctx.rem_w = self._asi_cand_cap % ctx.n_waves
            ctx.asi_wave_targets = [
                ctx.base_w + (1 if wi < ctx.rem_w else 0) for wi in range(ctx.n_waves)
            ]
            if self._use_multi_utility:
                ctx.fork_prof_seat_np = np.zeros((max(1, self._asi_cand_cap), 4), dtype=np.int32)
        else:
            ctx.fork_n_per_wave = max(1, ctx.actual_pairs // ctx.n_waves)
            ctx.actual_pairs = ctx.n_waves * ctx.fork_n_per_wave
            if self._use_multi_utility:
                ctx.fork_prof_seat_np = np.zeros((ctx.actual_pairs, 4), dtype=np.int32)
        ctx.fork_unif_mask = np.zeros((ctx.actual_pairs,), dtype=np.bool_)
        ctx.fork_ref_action_ids = np.full((ctx.actual_pairs,), -1, dtype=np.int32)
        ctx.ticks = ctx.fork_rng.choice(ctx.N_steps, size=ctx.n_waves, replace=False)
        for _omp_loop_4 in enumerate(sorted(int(x) for x in ctx.ticks)):
            (ctx.w_idx, ctx.tk) = _omp_loop_4
            ctx.fork_schedule[(ctx.tk // ctx.C, ctx.tk % ctx.C)] = ctx.w_idx
    else:
        ctx.actual_pairs = 0
    ctx.bc_ar = np.arange(ctx.Bc, dtype=np.int32)
    ctx.ar_maj = np.arange(self._b_hero, dtype=np.int32)
    ctx.ar_min = np.arange(self._b_opp, dtype=np.int32) + self._b_hero
    ctx.ar_both = np.arange(self._flat_league_total_rows, dtype=np.int32)
    ctx.zeros_bc_bool = np.zeros((ctx.Bc,), dtype=np.bool_)
    ctx.use_open_win_bonus = float(ctx.rl_cfg.open_win_bonus) != 0.0
    ctx.use_dama_win_bonus = float(getattr(ctx.rl_cfg, "dama_win_bonus", 0.0)) != 0.0
    ctx.use_riichi_penalty = float(ctx.rl_cfg.riichi_penalty) != 0.0
    ctx.seat_bit_shifts = (
        np.arange(4, dtype=np.uint8)[None, :]
        if (ctx.use_open_win_bonus or ctx.use_dama_win_bonus)
        else None
    )
    ctx.stage_bufs = (
        self._get_host_stage_bufs()
        if (ctx.use_host_staged_groups and not ctx.use_flat_raw_k)
        else None
    )
    ctx.stage_tick_c = [0] * ctx.C
    ctx.prep_tick_c = [0] * ctx.C
    ctx.out_tick_c = [0] * ctx.C
    ctx.raw_groups_c = [[] for _ in range(ctx.C)]
    ctx.raw_groups_flat_c = (
        [[None] * ctx.n_stage_c for _ in range(ctx.C)]
        if ctx.use_flat_raw_k
        else [[] for _ in range(ctx.C)]
    )
    ctx.raw_groups_bf16_c = (
        [[None] * ctx.n_stage_c for _ in range(ctx.C)]
        if ctx.use_flat_raw_k
        else [[] for _ in range(ctx.C)]
    )
    ctx.raw_groups_tail_c = (
        [[None] * ctx.n_stage_c for _ in range(ctx.C)]
        if ctx.use_flat_raw_k
        else [[] for _ in range(ctx.C)]
    )
    ctx.raw1_bf16_c = [[] for _ in range(ctx.C)]
    ctx.raw1_tail_c = [[] for _ in range(ctx.C)]
    ctx.stage_fut_by_c = [None] * ctx.C
    ctx.raw_h2d_exec = self._raw_h2d_exec
    ctx.raw_h2d_fut_slot = [[None] * ctx.n_raw_k_slots_per_c for _ in range(ctx.C)]
    ctx.raw_h2d_dev_slot = [[None] * ctx.n_raw_k_slots_per_c for _ in range(ctx.C)]
    ctx.raw_h2d_fut_by_p = (
        [[None] * ctx.n_stage_c for _ in range(ctx.C)]
        if ctx.use_flat_raw_k
        else [[] for _ in range(ctx.C)]
    )
    ctx.old_lp_chunks_c = (
        [[None] * ctx.n_stage_c for _ in range(ctx.C)]
        if ctx.use_chunked_old_lp
        else [[] for _ in range(ctx.C)]
    )
    ctx.t_roll_host_d2h_s = 0.0
    ctx.t_roll_host_tv_s = 0.0
    ctx.t_roll_host_stage_join_s = 0.0
    ctx.t_roll_host_step_cpp_s = 0.0
    ctx.t_roll_host_pack_cpp_s = 0.0
    ctx.t_roll_host_h2d_submit_s = 0.0
    ctx.lc_all_host = np.empty((ctx.C, ctx.T, ctx.Bc), dtype=np.int32)
    ctx.hero_all_host = np.empty((ctx.C, ctx.T, ctx.Bc), dtype=np.bool_)
    ctx.table_type_all_host = (
        np.empty((ctx.C, ctx.T, ctx.Bc), dtype=np.uint8)
        if (ctx.use_league and self._seat_hero_mask is not None)
        else None
    )
    ctx.table_type_cur_c = (
        [np.sum(~self._seat_hero_mask[c], axis=-1, dtype=np.uint8) for c in range(ctx.C)]
        if (ctx.use_league and self._seat_hero_mask is not None)
        else None
    )
    ctx.prof_seat_all_host = (
        np.empty((ctx.C, ctx.T, ctx.Bc, 4), dtype=np.int32) if self._use_multi_utility else None
    )
    ctx.boot_prof_seat_host = (
        np.empty((ctx.C, ctx.Bc, 4), dtype=np.int32) if self._use_multi_utility else None
    )
    ctx.outs_td = np.zeros((ctx.C, ctx.T, ctx.Bc), dtype=np.bool_)
    ctx.outs_kd = np.zeros((ctx.C, ctx.T, ctx.Bc), dtype=np.bool_)
    ctx.outs_rk4 = np.zeros((ctx.C, ctx.T, ctx.Bc, 4), dtype=np.int32)
    ctx.outs_ds4 = np.empty((ctx.C, ctx.T, ctx.Bc, 4), dtype=np.float32)
    ctx.outs_open_win4 = (
        np.zeros((ctx.C, ctx.T, ctx.Bc, 4), dtype=np.bool_) if ctx.use_open_win_bonus else None
    )
    ctx.outs_dama_win4 = (
        np.zeros((ctx.C, ctx.T, ctx.Bc, 4), dtype=np.bool_) if ctx.use_dama_win_bonus else None
    )
    ctx.outs_riichi_decl4 = (
        np.empty((ctx.C, ctx.T, ctx.Bc, 4), dtype=np.bool_) if ctx.use_riichi_penalty else None
    )
    ctx.ch_all_host = (
        np.empty((ctx.C, ctx.T, ctx.Bc), dtype=np.int32) if ctx.use_flat_rollout_league else None
    )
    ctx.comb_all_host = (
        np.empty((ctx.C, ctx.T, ctx.Bc), dtype=np.int32) if ctx.use_flat_rollout_league else None
    )
    ctx.crn_key_all_host = (
        np.empty((ctx.C, ctx.T, ctx.Bc), dtype=np.int32) if ctx.use_crn_key else None
    )
    ctx.crn_tmp_buf = np.empty((ctx.Bc,), dtype=np.int32) if ctx.use_crn_key else None
    ctx.is_1v3_by_c = (
        [np.sum(self._seat_hero_mask[c], axis=-1) == 1 for c in range(ctx.C)]
        if (ctx.use_crn_key and ctx.use_league and self._seat_hero_mask is not None)
        else None
    )
    ctx.is_1v3_any_by_c = (
        [bool(np.any(m)) for m in ctx.is_1v3_by_c]
        if ctx.is_1v3_by_c is not None
        else [False] * ctx.C
    )
    ctx.has_cand_action_id_bk = "cand_action_id_bk" in ctx.sample_v0
    ctx.has_step_stats = "step_stats_u32" in ctx.sample_v0
