from __future__ import annotations

import os
import time
from typing import Any

import jax
import numpy as np

from ...config import VR2_AIVAT_CHANNELS
from ..boot_capability_helpers import _supports_encode_belief
from ..init_state import _get_desc_bk_np, _get_tok_pad128_u16
from ..league_metrics_helpers import _put_one, _put_tuple
from ..packets import RolloutRawStep
from .state import GenerationState


def configure_rollout_buffers(self, ctx: GenerationState) -> None:
    ctx.has_step_stats_ext = bool(
        ("step_stats_ext_u32" in ctx.sample_v0)
        and (getattr(ctx.pool, "max_events", self._max_events) == self._max_events)
    )
    ctx.has_quad_round = ("quad_gen" in ctx.sample_v0) and ("round_key" in ctx.sample_v0)
    ctx.disable_1barrier = os.environ.get(
        "HYDRA3_DISABLE_1BARRIER_STEP_PACK", "0"
    ).strip().lower() in ("1", "true", "yes", "on")
    ctx.has_cpp_1barrier_step_pack = hasattr(ctx.pool, "step_encode_and_pack_flat_split")
    ctx.has_cpp_1barrier_3opp_step_pack = hasattr(ctx.pool, "step_encode_and_pack_flat_3opp_split")
    ctx.use_pre_repl_league = bool(ctx.use_league)
    ctx.crn_quad_repl = bool(
        ctx.use_pre_repl_league
        and (ctx.rl_cfg.crn_group == 4)
        and (ctx.Bc % 4 == 0)
        and ctx.has_quad_round
    )
    ctx.can_use_1barrier_1opp_gen = bool(
        (not ctx.disable_1barrier)
        and ctx.use_pre_repl_league
        and (len(ctx.opp_list) == 1)
        and (not self._evicted_straggler_pool)
        and ctx.use_cpp_fused_pack_stage
        and ctx.use_split_flat_1opp
        and ctx.has_cpp_1barrier_step_pack
        and (not self._use_multi_utility)
        and ctx.has_cand_action_id_bk
    )
    ctx.can_use_1barrier_3opp_gen = bool(
        (not ctx.disable_1barrier)
        and ctx.use_pre_repl_league
        and (len(ctx.opp_list) >= 2)
        and ctx.use_cpp_fused_pack_stage
        and ctx.use_split_flat_3opp
        and ctx.has_3opp_rollout_fn
        and ctx.has_cpp_1barrier_3opp_step_pack
        and (not self._use_multi_utility)
        and ctx.has_cand_action_id_bk
    )
    ctx.step_encode_belief = not (ctx.skip_belief_targets and _supports_encode_belief(ctx.pool))
    ctx.used_1barrier_this_gen = False
    ctx.used_1barrier_3opp_this_gen = False
    ctx.pre_bucket_id_u8_scratch = (
        np.empty((ctx.Bc,), dtype=np.uint8) if ctx.can_use_1barrier_3opp_gen else None
    )
    ctx.pre_seat_slot_i32_scratch = (
        np.empty((ctx.Bc,), dtype=np.int32) if ctx.can_use_1barrier_3opp_gen else None
    )
    if ctx.use_pre_repl_league:
        assert self._seat_hero_mask is not None and self._seat_opp_slot is not None
        if self._seat_repl_rng is not self._league_rng:
            self._seat_repl_hero_mask = None
            self._seat_repl_opp_slot = None
            self._seat_repl_minor_u8 = None
            self._seat_repl_sig = []
            self._crn_quad_pending_masks.clear()
            self._seat_repl_rng = self._league_rng
        self._seat_minor_u8 = []
        for _omp_loop_5 in range(ctx.C):
            ctx.c_m = _omp_loop_5
            ctx.hm_cm = np.ascontiguousarray(self._seat_hero_mask[ctx.c_m], dtype=np.bool_)
            self._seat_hero_mask[ctx.c_m] = ctx.hm_cm
            self._seat_opp_slot[ctx.c_m] = np.ascontiguousarray(
                self._seat_opp_slot[ctx.c_m], dtype=np.int32
            )
            self._seat_minor_u8.append(np.ascontiguousarray(~ctx.hm_cm, dtype=np.uint8))
        if (
            self._seat_repl_hero_mask is None
            or self._seat_repl_opp_slot is None
            or self._seat_repl_minor_u8 is None
            or len(self._seat_repl_hero_mask) != ctx.C
            or len(self._seat_repl_sig) != ctx.C
        ):
            self._seat_repl_hero_mask = [
                np.empty((ctx.Bc, 4), dtype=np.bool_) for _ in range(ctx.C)
            ]
            self._seat_repl_opp_slot = [np.empty((ctx.Bc, 4), dtype=np.int32) for _ in range(ctx.C)]
            self._seat_repl_minor_u8 = [np.empty((ctx.Bc, 4), dtype=np.uint8) for _ in range(ctx.C)]
            self._seat_repl_sig = [None] * ctx.C
        for _omp_loop_6 in range(ctx.C):
            ctx.c_r = _omp_loop_6
            ctx.sig_cr = (
                self._cohort_palette[ctx.c_r],
                tuple(round(float(x), 9) for x in self._cohort_palette_probs[ctx.c_r]),
                round(float(ctx.opp_mass), 9),
                len(ctx.opp_list),
                ctx.crn_quad_repl,
            )
            if ctx.crn_quad_repl:
                if self._seat_repl_sig[ctx.c_r] != ctx.sig_cr and self._crn_quad_pending_masks:
                    self._crn_quad_pending_masks = {
                        qk: qv
                        for qk, qv in self._crn_quad_pending_masks.items()
                        if (qk[0] != ctx.c_r) or (qv[2] > 0)
                    }
                ctx.qgen_cr = np.asarray(ctx._get_views(ctx.c_r)["quad_gen"], dtype=np.int32)
                ctx.r_hm_c = self._seat_repl_hero_mask[ctx.c_r]
                ctx.r_sos_c = self._seat_repl_opp_slot[ctx.c_r]
                ctx.r_min_c = self._seat_repl_minor_u8[ctx.c_r]
                for _omp_loop_7 in range(ctx.Bc):
                    ctx.g_r = _omp_loop_7
                    ctx.q_id_r = ctx.g_r >> 2
                    ctx.k_ln_r = ctx.g_r & 3
                    ctx.next_qg_r = (int(ctx.qgen_cr[ctx.g_r]) + 1) & 0x7FFFFFFF
                    ctx.q_key_r = (ctx.c_r, ctx.q_id_r, ctx.next_qg_r)
                    ctx.q_ent_r = self._crn_quad_pending_masks.get(ctx.q_key_r)
                    if ctx.q_ent_r is None:
                        ctx.hm4_r, ctx.sos4_r = self._sample_league_tables(
                            4,
                            len(ctx.opp_list),
                            palette=self._cohort_palette[ctx.c_r],
                            palette_probs=self._cohort_palette_probs[ctx.c_r],
                            opp_weights=ctx.opp_w_norm,
                            opp_mass=ctx.opp_mass,
                            crn_quad_aligned=True,
                        )
                        self._crn_quad_pending_masks[ctx.q_key_r] = (
                            ctx.hm4_r,
                            ctx.sos4_r,
                            0,
                        )
                    else:
                        ctx.hm4_r, ctx.sos4_r, _ = ctx.q_ent_r
                    ctx.r_hm_c[ctx.g_r] = ctx.hm4_r[ctx.k_ln_r]
                    ctx.r_sos_c[ctx.g_r] = ctx.sos4_r[ctx.k_ln_r]
                np.logical_not(ctx.r_hm_c, out=ctx.r_min_c.view(np.bool_))
                self._seat_repl_sig[ctx.c_r] = ctx.sig_cr
            elif self._seat_repl_sig[ctx.c_r] != ctx.sig_cr:
                ctx.r_hm_c, ctx.r_sos_c = self._sample_league_tables(
                    ctx.Bc,
                    len(ctx.opp_list),
                    palette=self._cohort_palette[ctx.c_r],
                    palette_probs=self._cohort_palette_probs[ctx.c_r],
                    opp_weights=ctx.opp_w_norm,
                    opp_mass=ctx.opp_mass,
                    crn_quad_aligned=False,
                )
                self._seat_repl_hero_mask[ctx.c_r] = np.ascontiguousarray(
                    ctx.r_hm_c, dtype=np.bool_
                )
                self._seat_repl_opp_slot[ctx.c_r] = np.ascontiguousarray(
                    ctx.r_sos_c, dtype=np.int32
                )
                self._seat_repl_minor_u8[ctx.c_r] = np.ascontiguousarray(
                    ~ctx.r_hm_c, dtype=np.uint8
                )
                self._seat_repl_sig[ctx.c_r] = ctx.sig_cr
    else:
        if self._crn_quad_pending_masks:
            self._crn_quad_pending_masks = {
                qk: qv for qk, qv in self._crn_quad_pending_masks.items() if qv[2] > 0
            }
        self._seat_repl_hero_mask = None
        self._seat_repl_opp_slot = None
        self._seat_repl_minor_u8 = None
        self._seat_minor_u8 = None
        self._seat_repl_sig = []
    ctx.has_actor_seat = "actor_seat" in ctx.sample_v0
    ctx.has_event_lens = "event_lens" in ctx.sample_v0
    ctx.has_desc_bk = "desc_bk" in ctx.sample_v0
    ctx.has_tok_ext_v0 = bool(self._has_tok_ext and ("tok_ext_u16" in ctx.sample_v0))
    ctx.has_cand_feat_v0 = bool(self._has_cand_feat and ("cand_feat_u16" in ctx.sample_v0))
    ctx.has_step_riichi_ch = "step_riichi_ch" in ctx.sample_v0
    ctx.has_step_win_chosen = "step_win_chosen" in ctx.sample_v0
    ctx.has_step_call_chosen = "step_call_chosen" in ctx.sample_v0
    ctx.has_step_ron = "step_ron" in ctx.sample_v0
    ctx.has_kyoku_dama_win_mask = "kyoku_dama_win_mask" in ctx.sample_v0
    ctx.has_kyoku_open_win_mask = "kyoku_open_win_mask" in ctx.sample_v0
    ctx.has_scores4 = "scores4" in ctx.sample_v0
    ctx.has_round_key = "round_key" in ctx.sample_v0
    ctx.has_kyotaku = "kyotaku" in ctx.sample_v0
    ctx.has_init_dealer = "init_dealer" in ctx.sample_v0
    ctx.has_kyoku_open_mask = "kyoku_open_mask" in ctx.sample_v0
    ctx.kd_dama_tail = (
        tuple(ctx.sample_v0["kyoku_dama_win_mask"].shape[1:]) if ctx.has_kyoku_dama_win_mask else ()
    )
    ctx.kd_ron_dtype = ctx.sample_v0["step_ron"].dtype if ctx.has_step_ron else np.dtype(np.uint8)
    ctx.kd_open_dtype = (
        ctx.sample_v0["kyoku_open_mask"].dtype if ctx.has_kyoku_open_mask else np.dtype(np.uint8)
    )
    ctx.kd_dama_dtype = (
        ctx.sample_v0["kyoku_dama_win_mask"].dtype
        if ctx.has_kyoku_dama_win_mask
        else np.dtype(np.uint8)
    )
    if self._kd_scratch_shape != (ctx.C, ctx.T, ctx.Bc):
        self._kd_scratch_shape = (ctx.C, ctx.T, ctx.Bc)
        self._kd_ron_host = None
        self._kd_open_host = None
        self._kd_dama_host = None
        self._kd_hm_host = None
    if ctx.has_step_ron:
        if self._kd_ron_host is None or self._kd_ron_host.dtype != ctx.kd_ron_dtype:
            self._kd_ron_host = np.empty((ctx.C, ctx.T, ctx.Bc), dtype=ctx.kd_ron_dtype)
        ctx.kd_ron_host = self._kd_ron_host
    else:
        ctx.kd_ron_host = None
    if ctx.has_kyoku_open_mask:
        if self._kd_open_host is None or self._kd_open_host.dtype != ctx.kd_open_dtype:
            self._kd_open_host = np.empty((ctx.C, ctx.T, ctx.Bc), dtype=ctx.kd_open_dtype)
        ctx.kd_open_host = self._kd_open_host
    else:
        ctx.kd_open_host = None
    if ctx.has_kyoku_dama_win_mask:
        ctx.exp_dama_sh = (ctx.C, ctx.T, ctx.Bc) + ctx.kd_dama_tail
        if (
            self._kd_dama_host is None
            or self._kd_dama_host.shape != ctx.exp_dama_sh
            or self._kd_dama_host.dtype != ctx.kd_dama_dtype
        ):
            self._kd_dama_host = np.empty(ctx.exp_dama_sh, dtype=ctx.kd_dama_dtype)
        ctx.kd_dama_host = self._kd_dama_host
    else:
        ctx.kd_dama_host = None
    if ctx.use_league:
        if self._kd_hm_host is None:
            self._kd_hm_host = np.empty((ctx.C, ctx.T, ctx.Bc, 4), dtype=np.bool_)
        ctx.kd_hm_host = self._kd_hm_host
    else:
        ctx.kd_hm_host = None
    if self._use_vr2:
        ctx.aivat_ch_live = 28 if ctx.has_aivat_delta28 else VR2_AIVAT_CHANNELS
        if self._aivat_delta20_host is None or self._aivat_delta20_host.shape != (
            ctx.C,
            ctx.T,
            ctx.Bc,
            4,
            ctx.aivat_ch_live,
        ):
            self._aivat_delta20_host = np.empty(
                (ctx.C, ctx.T, ctx.Bc, 4, ctx.aivat_ch_live), dtype=np.float32
            )
        ctx.aivat_delta20_host = self._aivat_delta20_host
    else:
        ctx.aivat_delta20_host = None
    ctx.has_draw_cv37_views = bool(
        self._use_draw_cv37
        and ("draw_obs_tile37" in ctx.sample_v0)
        and ("draw_u37_u8" in ctx.sample_v0)
        and ("draw_is_new" in ctx.sample_v0)
        and ("draw_seat" in ctx.sample_v0)
    )
    if ctx.has_draw_cv37_views:
        if self._draw_obs_tile37_host is None or self._draw_obs_tile37_host.shape != (
            ctx.C,
            ctx.T,
            ctx.Bc,
        ):
            self._draw_obs_tile37_host = np.full((ctx.C, ctx.T, ctx.Bc), -1, dtype=np.int8)
            self._draw_u37_host = np.zeros((ctx.C, ctx.T, ctx.Bc, 37), dtype=np.uint8)
            self._draw_is_new_host = np.zeros((ctx.C, ctx.T, ctx.Bc), dtype=np.uint8)
            self._draw_seat_host = np.zeros((ctx.C, ctx.T, ctx.Bc), dtype=np.uint8)
        ctx.draw_obs_host = self._draw_obs_tile37_host
        ctx.draw_u37_host = self._draw_u37_host
        ctx.draw_is_new_host = self._draw_is_new_host
        ctx.draw_seat_host = self._draw_seat_host
    else:
        ctx.draw_obs_host = None
        ctx.draw_u37_host = None
        ctx.draw_is_new_host = None
        ctx.draw_seat_host = None
    ctx.s34_replayed_gen = 0
    if self._use_imag_deal:
        ctx.pool.clear_imag_deals()
    ctx.part_unused_tail = (
        self._get_part_unused_tail()
        if (ctx.use_host_staged_groups and not ctx.use_flat_rollout_any)
        else None
    )

    def _join_stage_cohort(cohort_idx: int) -> None:
        """Guarantee cohort `cohort_idx`'s background host copy finished before C++ overwrite or pack."""

        fut = ctx.stage_fut_by_c[cohort_idx]
        if fut is not None:
            t_sj0 = time.perf_counter()
            fut.result()
            ctx.stage_fut_by_c[cohort_idx] = None
            ctx.t_roll_host_stage_join_s += time.perf_counter() - t_sj0

    ctx._join_stage_cohort = _join_stage_cohort

    def _h2d_raw_slot(cohort_idx: int, p_idx: int, raw_u32: np.ndarray) -> Any:
        """Decoupled PCIe H2D of one completed `K_stage` flat slab on `_raw_h2d_exec`."""
        if ctx.can_split_raw_k:
            tail_slice = (
                raw_u32[ctx.s_tail_raw_k : ctx.lean_end_raw_k]
                if ctx.can_lean_raw_k
                else raw_u32[ctx.s_tail_raw_k :]
            )
            bf16_d, tail_d = _put_tuple(
                (raw_u32[: ctx.s_tail_raw_k].view(ctx.bf16_np_dtype), tail_slice),
                self._sharding,
                is_cpu=ctx.is_cpu_dev,
            )
            ctx.raw_groups_bf16_c[cohort_idx][p_idx] = bf16_d
            ctx.raw_groups_tail_c[cohort_idx][p_idx] = tail_d
            return (bf16_d, tail_d)
        raw_slice = raw_u32[: ctx.lean_end_raw_k] if ctx.can_lean_raw_k else raw_u32
        raw_d = _put_one(raw_slice, self._sharding, is_cpu=ctx.is_cpu_dev)
        ctx.raw_groups_flat_c[cohort_idx][p_idx] = raw_d
        return raw_d

    ctx._h2d_raw_slot = _h2d_raw_slot

    def _dispatch_raw_h2d_slot(cohort_idx: int, p_idx: int, raw_u32: np.ndarray) -> None:
        slot_bit = p_idx % ctx.n_raw_k_slots_per_c
        if ctx.raw_h2d_exec is not None:
            fut = ctx.raw_h2d_exec.submit(ctx._h2d_raw_slot, cohort_idx, p_idx, raw_u32)
            ctx.raw_h2d_fut_slot[cohort_idx][slot_bit] = fut
            ctx.raw_h2d_fut_by_p[cohort_idx][p_idx] = fut
        else:
            ctx.raw_h2d_dev_slot[cohort_idx][slot_bit] = ctx._h2d_raw_slot(
                cohort_idx, p_idx, raw_u32
            )

    ctx._dispatch_raw_h2d_slot = _dispatch_raw_h2d_slot

    def _h2d_raw_slot_split(
        cohort_idx: int, p_idx: int, bf16_arr: np.ndarray, tail_arr: np.ndarray
    ) -> tuple[jax.Array, jax.Array]:
        """Decoupled PCIe H2D of one zero-copy C++ split `(bf16, tail_u32)` raw-K slab."""
        bf16_d, tail_d = _put_tuple((bf16_arr, tail_arr), self._sharding, is_cpu=ctx.is_cpu_dev)
        ctx.raw_groups_bf16_c[cohort_idx][p_idx] = bf16_d
        ctx.raw_groups_tail_c[cohort_idx][p_idx] = tail_d
        return (bf16_d, tail_d)

    ctx._h2d_raw_slot_split = _h2d_raw_slot_split

    def _dispatch_raw_h2d_slot_split(
        cohort_idx: int, p_idx: int, bf16_arr: np.ndarray, tail_arr: np.ndarray
    ) -> None:
        slot_bit = p_idx % ctx.n_raw_k_slots_per_c
        if ctx.raw_h2d_exec is not None:
            fut = ctx.raw_h2d_exec.submit(
                ctx._h2d_raw_slot_split, cohort_idx, p_idx, bf16_arr, tail_arr
            )
            ctx.raw_h2d_fut_slot[cohort_idx][slot_bit] = fut
            ctx.raw_h2d_fut_by_p[cohort_idx][p_idx] = fut
        else:
            ctx.raw_h2d_dev_slot[cohort_idx][slot_bit] = ctx._h2d_raw_slot_split(
                cohort_idx, p_idx, bf16_arr, tail_arr
            )

    ctx._dispatch_raw_h2d_slot_split = _dispatch_raw_h2d_slot_split

    def _stage_tick_bg_flat(
        cohort_idx: int, p_idx: int, buf_slot: int, k_slot: int, v_c: dict[str, Any]
    ) -> None:
        """Background GIL-releasing host copy into pre-sliced `raw_k` views; hands off H2D on `k_slot == K_stage - 1`.

        NEVER runs blocking PCIe `device_put` on `_stage_worker` and NEVER touches `MahCuTpuPool::WorkPool`,
        so `_join_stage_cohort` only awaits fast L3/DDR memcpy while `_raw_h2d_exec` transfers asynchronously.
        """
        assert ctx.raw_k_slot_views is not None
        raw_u32, dst = ctx.raw_k_slot_views[buf_slot]
        np.copyto(dst[0][k_slot], _get_tok_pad128_u16(v_c))
        np.copyto(dst[1][k_slot], v_c["priv_extra_u16"])
        np.copyto(dst[2][k_slot], v_c["events_u32"])
        np.copyto(dst[3][k_slot], np.asarray(v_c["event_lens"], dtype=np.int32))
        np.copyto(dst[4][k_slot], _get_desc_bk_np(v_c))
        np.copyto(dst[5][k_slot], np.asarray(v_c["legal_counts"], dtype=np.int32))
        if not ctx.skip_belief_targets:
            np.copyto(dst[6][k_slot], v_c["b1_cd1_u8"])
            np.copyto(dst[7][k_slot], v_c["b2_wait_u64"].view(np.uint32).reshape(ctx.Bc, 6))
            np.copyto(dst[8][k_slot], v_c["b2_danger_u64"].view(np.uint32).reshape(ctx.Bc, 6))
        np.copyto(dst[9][k_slot], np.asarray(v_c["actor_seat"], dtype=np.int32))
        if len(dst) >= 11 and ("tok_ext_u16" in v_c):
            np.copyto(dst[10][k_slot], v_c["tok_ext_u16"])
        if len(dst) >= 12 and ("cand_feat_u16" in v_c):
            np.copyto(dst[11][k_slot], v_c["cand_feat_u16"])
        if k_slot == ctx.K_stage - 1:
            ctx._dispatch_raw_h2d_slot(cohort_idx, p_idx, raw_u32)

    ctx._stage_tick_bg_flat = _stage_tick_bg_flat

    def _stage_tick_bg_py(cohort_idx: int, g_idx: int, k_slot: int, v_c: dict[str, Any]) -> None:
        assert ctx.stage_bufs is not None
        buf = ctx.stage_bufs[cohort_idx][g_idx & 1]
        np.copyto(buf[0][k_slot], _get_tok_pad128_u16(v_c))
        np.copyto(buf[1][k_slot], v_c["priv_extra_u16"])
        np.copyto(buf[2][k_slot], v_c["events_u32"])
        buf[3][k_slot] = np.asarray(v_c["event_lens"], dtype=np.int32)
        np.copyto(buf[4][k_slot], _get_desc_bk_np(v_c))
        buf[5][k_slot] = np.asarray(v_c["legal_counts"], dtype=np.int32)
        if not ctx.skip_belief_targets:
            np.copyto(buf[6][k_slot], v_c["b1_cd1_u8"])
            np.copyto(buf[7][k_slot], v_c["b2_wait_u64"].view(np.uint32).reshape(ctx.Bc, 3, 2))
            np.copyto(buf[8][k_slot], v_c["b2_danger_u64"].view(np.uint32).reshape(ctx.Bc, 3, 2))
        buf[9][k_slot] = np.asarray(v_c["actor_seat"], dtype=np.int32)
        if len(buf) >= 11 and ("tok_ext_u16" in v_c):
            np.copyto(buf[10][k_slot], v_c["tok_ext_u16"])
        if len(buf) >= 12 and ("cand_feat_u16" in v_c):
            np.copyto(buf[11][k_slot], v_c["cand_feat_u16"])
        if k_slot == ctx.K - 1:
            if ctx.dummy_belief_dev is not None:
                live_idx = (0, 1, 2, 3, 4, 5, 9) + tuple(range(10, len(buf)))
                grp_views = tuple(
                    buf[idx_b].reshape((ctx.B_micro,) + buf[idx_b].shape[2:]) for idx_b in live_idx
                )
                d_live = _put_tuple(grp_views, self._sharding, is_cpu=ctx.is_cpu_dev)
                ctx.raw_groups_c[cohort_idx].append(
                    RolloutRawStep(*d_live[:6], *ctx.dummy_belief_dev, d_live[6], *d_live[7:])
                )
            else:
                grp_views = tuple(arr.reshape((ctx.B_micro,) + arr.shape[2:]) for arr in buf)
                ctx.raw_groups_c[cohort_idx].append(
                    RolloutRawStep(*_put_tuple(grp_views, self._sharding, is_cpu=ctx.is_cpu_dev))
                )

    ctx._stage_tick_bg_py = _stage_tick_bg_py
