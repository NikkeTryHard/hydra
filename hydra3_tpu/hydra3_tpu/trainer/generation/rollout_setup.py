from __future__ import annotations

import time
from typing import Any

import jax.numpy as jnp
import numpy as np

from ...eval_tpu import (
    _call_slices_fn,
    _flat_slice_span,
    _flat_slice_start,
    _flat_total_words,
    _get_flat_part_slices_fn,
)
from ...optim import generation_schedule
from ..raw_unpack_k_views import _flat_raw_k_split_bounds, _get_flat_raw_k_slices_fn
from ..raw_unpack_part import (
    _flat_part4_split_bounds,
    _flat_part_split_bounds,
    _get_flat_part4_slices_fn,
)
from ..raw_unpack_split import _make_lean_raw1_slices, _make_lean_raw_k_slices
from ..raw_views import _call_raw_k_slices_fn
from .state import GenerationState


def setup_rollout_state(self, ctx: GenerationState) -> None:
    ctx.t_gen0 = time.perf_counter()
    ctx.state = self._ensure_opt_state_compat(ctx.state)
    if self._init_dw1_d is None and ("event_gru.dw1_w" in ctx.state.actor):
        self.set_init_event_gru_dw(ctx.state.actor)
    if self._critic_l2_init_wd > 0.0:
        self.privq_init_params = self._prepare_l2_init_params(
            self.privq_init_params, ctx.state.privq
        )
    if self._actor_l2_init_wd > 0.0:
        self.actor_init_params = self._prepare_l2_init_params(
            self.actor_init_params, ctx.state.actor
        )
    ctx.rl_cfg = self.rl_cfg
    ctx.C = ctx.rl_cfg.num_cohorts
    ctx.T = ctx.rl_cfg.horizon
    ctx.Bc = ctx.rl_cfg.batch_per_cohort
    ctx.K = self.pack_steps
    ctx.B_micro = ctx.K * ctx.Bc
    ctx.n_mb = ctx.rl_cfg.num_minibatches
    ctx.N_steps = ctx.C * ctx.T
    ctx.n_grp_total = ctx.N_steps // ctx.K
    ctx.sched = generation_schedule(ctx.gen, ctx.rl_cfg)
    ctx.stage_gen = int(ctx.sched.get("stage_gen", ctx.gen))
    if ctx.rl_cfg.nap_every > 0 and ctx.stage_gen > ctx.rl_cfg.nap_start_gen:
        if ctx.rl_cfg.nap_target in ("actor", "both"):
            self._actor_nap_init_norms = self._ensure_nap_init_norms(
                self._actor_nap_init_norms, ctx.state.actor
            )
        if ctx.rl_cfg.nap_target in ("critic", "both"):
            self._privq_nap_init_norms = self._ensure_nap_init_norms(
                self._privq_nap_init_norms, ctx.state.privq
            )
    ctx.opp_list = (
        list(ctx.league_pool)
        if (ctx.league_pool is not None and len(ctx.league_pool) > 0)
        else ([ctx.league_opp] if ctx.league_opp is not None else [])
    )
    ctx.use_league = (len(ctx.opp_list) > 0) and (self._league_eff_opp_frac > 0.0)
    ctx.opp_w_norm = None
    ctx.opp_mass = 1.0
    if (
        len(ctx.opp_list) > 0
        and ctx.league_opp_weights is not None
        and len(ctx.league_opp_weights) == len(ctx.opp_list)
    ):
        ctx.w_arr = np.maximum(np.asarray(ctx.league_opp_weights, dtype=np.float64), 0.0)
        ctx.w_sum = float(np.sum(ctx.w_arr))
        ctx.opp_mass = min(1.0, max(0.0, ctx.w_sum))
        if len(ctx.opp_list) > 1 and ctx.w_sum > 0.0:
            ctx.opp_w_norm = ctx.w_arr / ctx.w_sum
    ctx.is_native_pool = type(ctx.pool).__module__ == "_mahcu_tpu_ext"
    ctx.cached_views = {c: ctx.pool.views(c) for c in range(ctx.C)} if ctx.is_native_pool else {}

    def _get_views(c: int) -> dict[str, Any]:
        return ctx.cached_views[c] if ctx.is_native_pool else ctx.pool.views(c)

    ctx._get_views = _get_views
    ctx.sample_v0 = ctx._get_views(0)
    ctx.pool_packed_attr = getattr(ctx.pool, "packed_tok_pub", None)
    if ctx.pool_packed_attr is not None:
        ctx.pool_is_packed = bool(ctx.pool_packed_attr)
    elif "packed_tok_pub" in ctx.sample_v0:
        ctx.pool_is_packed = bool(ctx.sample_v0["packed_tok_pub"])
    elif ("tok_tile_u32" in ctx.sample_v0) or ("tok_meta_u16" in ctx.sample_v0):
        ctx.pool_is_packed = True
    elif ("tok_pub_u16" in ctx.sample_v0) or ("tok_pub_pad128_u16" in ctx.sample_v0):
        ctx.pool_is_packed = False
    else:
        ctx.pool_is_packed = None
    if ctx.pool_is_packed is not None and ctx.pool_is_packed != self._packed_tok_pub:
        raise ValueError(
            f"Pool/trainer packed_tok_pub mismatch: trainer has packed_tok_pub={self._packed_tok_pub} "
            f"but pool exposes packed_tok_pub={ctx.pool_is_packed} "
            "(construct MahCuTpuPool(..., packed_tok_pub=rl_cfg.packed_tok_pub))"
        )
    if self._packed_tok_pub and not (
        ("tok_tile_u32" in ctx.sample_v0) and ("tok_meta_u16" in ctx.sample_v0)
    ):
        raise ValueError(
            "packed_tok_pub=True requires pool.views(c) to expose 'tok_tile_u32' and 'tok_meta_u16'"
        )
    ctx.fps_fn = _get_flat_part_slices_fn(ctx.pool)
    ctx.fp4_fn = _get_flat_part4_slices_fn(ctx.pool)
    ctx.frk_fn = _get_flat_raw_k_slices_fn(ctx.pool)
    ctx.wire_v = self._wire_version
    ctx.raw1_slices = (
        _call_raw_k_slices_fn(
            ctx.frk_fn,
            1,
            ctx.Bc,
            wire_version=ctx.wire_v,
            packed_tok_pub=self._packed_tok_pub,
        )
        if ((ctx.frk_fn is not None) and ("raw1_u32" in ctx.sample_v0) and (ctx.Bc >= 64))
        else None
    )
    if ctx.raw1_slices is not None:
        ctx.raw1_arr0 = ctx.sample_v0["raw1_u32"]
        ctx.exp_raw1_words = _flat_total_words(ctx.raw1_slices)
        if int(ctx.raw1_arr0.size) < ctx.exp_raw1_words:
            raise ValueError(
                f"Pool raw1_u32 size ({int(ctx.raw1_arr0.size)} words) < expected flat_raw_k_slices "
                f"total_words ({ctx.exp_raw1_words}, wire_version={ctx.wire_v}, "
                f"packed_tok_pub={self._packed_tok_pub})"
            )
    ctx.raw1_writeable = bool(
        ("raw1_u32" in ctx.sample_v0)
        and isinstance(ctx.sample_v0["raw1_u32"], np.ndarray)
        and ctx.sample_v0["raw1_u32"].flags.writeable
    )
    if ctx.raw1_slices is not None and self._skip_belief_targets and ctx.raw1_writeable:
        (
            ctx.can_lean_raw1,
            ctx.eff_raw1_slices,
            ctx.lean_end_raw1,
            ctx.orig_seat_start_raw1,
            ctx.lean_seat_start_raw1,
            ctx.seat_span_raw1,
        ) = _make_lean_raw1_slices(ctx.raw1_slices, ctx.Bc)
    elif ctx.raw1_slices is not None:
        ctx.can_lean_raw1 = False
        ctx.eff_raw1_slices = ctx.raw1_slices
        ctx.lean_end_raw1 = _flat_total_words(ctx.raw1_slices)
        ctx.orig_seat_start_raw1 = _flat_slice_start(ctx.raw1_slices, "actor_seat")
        ctx.lean_seat_start_raw1 = ctx.orig_seat_start_raw1
        ctx.seat_span_raw1 = _flat_slice_span(ctx.raw1_slices, "actor_seat")
    else:
        ctx.can_lean_raw1 = False
        ctx.eff_raw1_slices = None
        ctx.lean_end_raw1 = 0
        ctx.orig_seat_start_raw1 = 0
        ctx.lean_seat_start_raw1 = 0
        ctx.seat_span_raw1 = 0
    ctx.can_split_raw1, _, _, _, _, ctx.s_tail_raw1 = (
        _flat_raw_k_split_bounds(ctx.eff_raw1_slices, ctx.Bc)
        if ctx.eff_raw1_slices is not None
        else (False, 0, 0, 0, 0, 0)
    )
    ctx.has_flat_rollout = (
        (ctx.fps_fn is not None)
        and hasattr(ctx.pool, "pack_rollout_step_flat_u32")
        and (ctx.Bc >= 64)
    )
    ctx.has_flat_3opp_pack = (
        (ctx.fp4_fn is not None)
        and hasattr(ctx.pool, "pack_rollout_step_flat_3opp_u32")
        and (ctx.Bc >= 64)
    )
    ctx.has_flat_selfplay = (ctx.eff_raw1_slices is not None) and ctx.can_split_raw1
    ctx.has_host_part = (
        ctx.has_flat_rollout
        or ctx.has_flat_selfplay
        or (hasattr(ctx.pool, "pack_partitioned_step") and (ctx.Bc >= 64))
    )
    ctx.use_host_part_league = ctx.use_league and ctx.has_host_part
    ctx.use_flat_rollout_league = ctx.use_league and ctx.has_flat_rollout
    ctx.use_flat_rollout_selfplay = (not ctx.use_league) and ctx.has_flat_selfplay
    if self._packed_tok_pub:
        if ctx.use_league:
            raise ValueError(
                "packed_tok_pub=True currently requires self-play raw1_selfplay mode "
                "(frozen league opponents are not yet supported with packed_tok_pub)"
            )
        if not ctx.use_flat_rollout_selfplay:
            raise ValueError(
                "packed_tok_pub=True requires native raw1_selfplay mode "
                "(batch_per_cohort >= 64 and pool exposing packed raw1_u32 + flat_raw_k_slices)"
            )
    ctx.use_flat_rollout_any = ctx.use_flat_rollout_league or ctx.use_flat_rollout_selfplay
    ctx.use_host_staged_groups = ctx.use_host_part_league and (ctx.T % ctx.K == 0)
    ctx.use_flat_raw_k = (
        ctx.use_host_staged_groups
        and (ctx.frk_fn is not None)
        and hasattr(ctx.pool, "stage_raw_tick")
        and hasattr(ctx.pool, "get_raw_k_flat_u32")
    )
    ctx.fork_start_gen = int(getattr(ctx.rl_cfg, "fork_start_gen", 0))
    ctx.fork_ramp_gens = max(0, int(getattr(ctx.rl_cfg, "fork_ramp_gens", 0)))
    ctx.fork_min_critic_ev = float(getattr(ctx.rl_cfg, "fork_min_critic_ev", 0.0))
    ctx.fork_gate_gen_ok = ctx.stage_gen >= ctx.fork_start_gen
    ctx.fork_gate_ev_ok = (ctx.fork_min_critic_ev <= 0.0) or (
        self._last_critic_ev >= ctx.fork_min_critic_ev
    )
    ctx.do_forks = (
        (ctx.rl_cfg.fork_max_count > 0)
        and (ctx.pool.num_cohorts >= 3)
        and ctx.fork_gate_gen_ok
        and ctx.fork_gate_ev_ok
    )
    if ctx.do_forks and ctx.fork_ramp_gens > 0:
        ctx.ramp_origin = max(1, ctx.fork_start_gen)
        ctx.fork_ramp_scale = min(
            1.0,
            max(0.0, float(ctx.stage_gen - ctx.ramp_origin + 1) / float(ctx.fork_ramp_gens)),
        )
    else:
        ctx.fork_ramp_scale = 1.0 if ctx.do_forks else 0.0
    ctx.eff_fork_pair_weight = float(ctx.rl_cfg.fork_pair_weight) * ctx.fork_ramp_scale
    ctx.do_opd_hybrid = (
        (self._opd_mode == "hybrid_4ply")
        and (not ctx.sched["critic_only"])
        and hasattr(ctx.pool, "get_state_bytes")
    )
    ctx.opd_captured_roots = []
    ctx.opd_cap_budget = max(1, int(ctx.rl_cfg.opd_max_roots) * 4) if ctx.do_opd_hybrid else 0
    if ctx.do_opd_hybrid:
        ctx.raw_opd_stride = max(1, ctx.N_steps // 16)
        ctx.opd_wave_stride = (
            (ctx.raw_opd_stride - 1)
            if (ctx.raw_opd_stride > 1 and (ctx.raw_opd_stride % 2 == 0))
            else ctx.raw_opd_stride
        )
        ctx.opd_wave_phase = int(ctx.gen) % ctx.opd_wave_stride
        ctx.n_opd_waves = max(1, (ctx.N_steps - 1 - ctx.opd_wave_phase) // ctx.opd_wave_stride + 1)
        ctx.opd_per_wave = max(1, (ctx.opd_cap_budget + ctx.n_opd_waves - 1) // ctx.n_opd_waves)
    else:
        ctx.opd_wave_stride = 1
        ctx.opd_wave_phase = 0
        ctx.opd_per_wave = 0
    ctx.want_league_warm = (not self._packed_tok_pub) and (
        ctx.use_league or (self._league_eff_opp_frac > 0.0)
    )
    ctx.use_flat_rollout_warm = ctx.use_flat_rollout_any or (
        ctx.want_league_warm and ctx.has_flat_rollout
    )
    ctx.use_flat_raw_k_warm = ctx.use_flat_raw_k or (
        ctx.want_league_warm
        and ctx.has_host_part
        and (ctx.T % ctx.K == 0)
        and (ctx.frk_fn is not None)
        and hasattr(ctx.pool, "stage_raw_tick")
        and hasattr(ctx.pool, "get_raw_k_flat_u32")
    )
    ctx.has_init_raw_k = hasattr(ctx.pool, "init_raw_k_staging")
    ctx.has_cpp_fused_pack = hasattr(ctx.pool, "pack_and_stage_flat_u32")
    ctx.has_cpp_fused_pack_split = hasattr(ctx.pool, "pack_and_stage_flat_split")
    ctx.has_cpp_fused_3opp = bool(
        ctx.has_flat_3opp_pack and hasattr(ctx.pool, "pack_and_stage_flat_3opp_u32")
    )
    ctx.has_cpp_fused_3opp_split = bool(
        ctx.has_flat_3opp_pack and hasattr(ctx.pool, "pack_and_stage_flat_3opp_split")
    )
    ctx.has_raw_k_split_view = hasattr(ctx.pool, "get_raw_k_split_u16_u32")
    ctx.skip_belief_targets = self._skip_belief_targets
    ctx.dummy_belief_dev = self._dummy_belief_dev if ctx.skip_belief_targets else None
    if self.auto_warmup_compile and (not self._warmed_up) and self.device.platform == "tpu":
        self.warmup_compile(
            ctx.state,
            league_opp=(
                ctx.opp_list[0]
                if ctx.use_league
                else (ctx.state.actor if ctx.want_league_warm else None)
            ),
            use_host_partition=ctx.has_host_part,
            use_2cohort_forks=(ctx.pool.num_cohorts >= 4),
            use_flat_rollout=ctx.use_flat_rollout_warm,
            use_flat_raw_k=ctx.use_flat_raw_k_warm,
            flat_part_slices_fn=ctx.fps_fn,
            flat_part4_slices_fn=ctx.fp4_fn,
            flat_raw_k_slices_fn=ctx.frk_fn,
            has_raw_k_slot_views=ctx.has_init_raw_k,
            use_flat_rollout_split=bool(ctx.use_flat_rollout_warm and ctx.has_cpp_fused_pack_split),
        )
    ctx.is_cpu_dev = self._is_cpu
    ctx.can_pipe_base = bool(
        self._enable_pipelined_sweep
        and self._pure_v_sweep
        and (not self._use_q_beh)
        and (ctx.T % ctx.K == 0)
    )
    ctx.K_stage = (
        self._resolve_pipe_k(can_pipeline=ctx.can_pipe_base, pipe_mode="flat_split_bf16")
        if (ctx.use_flat_raw_k and ctx.frk_fn is not None)
        else ctx.K
    )
    ctx.B_stage = ctx.K_stage * ctx.Bc
    ctx.n_stage_c = (ctx.T // ctx.K_stage) if (ctx.T % ctx.K_stage == 0) else 0
    ctx.use_chunked_old_lp = bool(
        ctx.use_host_staged_groups
        and ctx.use_flat_rollout_league
        and ctx.use_flat_raw_k
        and (ctx.n_stage_c > 0)
    )
    ctx.raw_k_slices = (
        _call_raw_k_slices_fn(
            ctx.frk_fn,
            ctx.K_stage,
            ctx.Bc,
            wire_version=ctx.wire_v,
            packed_tok_pub=self._packed_tok_pub,
        )
        if (ctx.use_flat_raw_k and ctx.frk_fn is not None)
        else None
    )
    if ctx.raw_k_slices is not None and ctx.skip_belief_targets and ctx.has_init_raw_k:
        ctx.can_lean_raw_k, ctx.eff_raw_k_slices, ctx.lean_end_raw_k = _make_lean_raw_k_slices(
            ctx.raw_k_slices, ctx.B_stage
        )
    elif ctx.raw_k_slices is not None:
        ctx.can_lean_raw_k = False
        ctx.eff_raw_k_slices = ctx.raw_k_slices
        ctx.lean_end_raw_k = _flat_total_words(ctx.raw_k_slices)
    else:
        ctx.can_lean_raw_k = False
        ctx.eff_raw_k_slices = None
        ctx.lean_end_raw_k = 0
    ctx.can_split_raw_k, _, _, _, _, ctx.s_tail_raw_k = (
        _flat_raw_k_split_bounds(ctx.eff_raw_k_slices, ctx.B_stage)
        if ctx.eff_raw_k_slices is not None
        else (False, 0, 0, 0, 0, 0)
    )
    ctx.bf16_np_dtype = np.dtype(jnp.bfloat16)
    ctx.part_slices = (
        _call_slices_fn(ctx.fps_fn, self._b_hero, self._b_opp, wire_version=ctx.wire_v)
        if (ctx.use_flat_rollout_league and ctx.fps_fn is not None)
        else None
    )
    ctx.can_split_part, ctx.s_tail_part = (
        _flat_part_split_bounds(ctx.part_slices, self._b_hero, self._b_opp)
        if ctx.part_slices is not None
        else (False, 0)
    )
    ctx.b_o0_3, ctx.b_o1_3, ctx.b_o2_3 = self._b_opp_3_caps
    ctx.part4_slices = (
        _call_slices_fn(
            ctx.fp4_fn,
            self._b_hero_3,
            ctx.b_o0_3,
            ctx.b_o1_3,
            ctx.b_o2_3,
            wire_version=ctx.wire_v,
        )
        if (ctx.use_flat_rollout_league and ctx.has_flat_3opp_pack and ctx.fp4_fn is not None)
        else None
    )
    ctx.can_split_part4, _ = (
        _flat_part4_split_bounds(
            ctx.part4_slices,
            self._b_hero_3,
            ctx.b_o0_3,
            ctx.b_o1_3,
            ctx.b_o2_3,
        )
        if ctx.part4_slices is not None
        else (False, 0)
    )
    ctx.use_split_flat_1opp = bool(
        ctx.use_flat_rollout_league
        and (ctx.part_slices is not None)
        and ctx.can_split_part
        and ctx.has_cpp_fused_pack_split
    )
    ctx.use_split_flat_3opp = bool(
        ctx.use_flat_rollout_league
        and ctx.has_flat_3opp_pack
        and (ctx.part4_slices is not None)
        and ctx.can_split_part4
        and ctx.has_cpp_fused_3opp_split
    )
    ctx.use_cpp_fused_pack_stage = bool(
        ctx.use_flat_raw_k
        and (ctx.eff_raw_k_slices is not None)
        and ctx.has_init_raw_k
        and ctx.use_flat_rollout_league
        and ctx.has_cpp_fused_pack
        and ctx.has_raw_k_split_view
    )
    ctx.flat_rollout_split_fn = (
        self._get_rollout_step_league_flat_split_bf16_fn(ctx.part_slices)
        if (ctx.use_split_flat_1opp and ctx.part_slices is not None)
        else None
    )
    ctx.flat_rollout_split_si_fn = (
        self._get_rollout_step_league_flat_split_bf16_fn(ctx.part_slices, with_si=True)
        if (self._use_single_interv and ctx.use_split_flat_1opp and ctx.part_slices is not None)
        else None
    )
    ctx.flat_rollout_fn = (
        self._get_rollout_step_league_flat_u32_fn(ctx.part_slices)
        if (
            ctx.use_flat_rollout_league
            and (ctx.part_slices is not None)
            and (not ctx.use_split_flat_1opp)
        )
        else None
    )
    ctx.flat_rollout_si_fn = (
        self._get_rollout_step_league_flat_u32_fn(ctx.part_slices, with_si=True)
        if (
            self._use_single_interv
            and ctx.use_flat_rollout_league
            and (ctx.part_slices is not None)
            and (not ctx.use_split_flat_1opp)
        )
        else None
    )
    ctx.flat_rollout_3opp_split_fn = (
        self._get_rollout_step_league_3opp_flat_split_bf16_fn(ctx.part4_slices)
        if (ctx.use_split_flat_3opp and ctx.part4_slices is not None)
        else None
    )
