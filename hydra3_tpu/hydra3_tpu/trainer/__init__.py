"""Hydra3 v7.2 TPU Pure Zero-RL Trainer package facade with lazy symbol re-exports.

Wave-8 SOL + fast-compile architecture:
- Two-cohort ping-pong host MahCuTpuPool overlapped with zero-transpose H2D, host
  AVX-512 league partitioning, and dense host-preformatted ``desc_bk``.
- 7-game-packed VMEM Pallas EditScorer, hoisted backbone weight stacks outside
  ``lax.scan``/``lax.fori_loop``, unified replay + G1-TV critic loop with a separate
  co-accumulated fork gradient function, and 2-cohort CRN forks.
- Serial ``.lower()`` followed by concurrent ``ThreadPoolExecutor`` ``.compile()``
  warmup for steady-state zero-recompile execution.
- Mixed-self frozen league, on-HBM shuffled critic replay ring, delayed terminal-
  verified critic ring, rollout-wide cross-kyoku CRN forks, and full combat-style,
  ``ep0_init_kl``, grad-norm, and nonfinite telemetry.
"""

from __future__ import annotations

from importlib import import_module as _import_module
from re import findall as _findall
from typing import Any

from ._build_opd_hybrid_targets_method import _BuildOpdTargetsMethodMixin
from ._compile_fns_method import _CompileFnsMethodMixin
from ._init_method import _InitMethodMixin
from ._run_crn_forks_method import _RunCrnForksMethodMixin
from ._run_generation_body_method import _RunGenerationBodyMethodMixin
from ._warmup_compile_method import _WarmupCompileMethodMixin
from .buffers_mixin import _BuffersMixin
from .crn_fork_helpers import _CrnForkHelpersMixin
from .crn_root_prepare import _CrnRootPrepareMixin
from .init_params_mixin import _InitParamsMixin
from .jit_finalize_getters import _JitFinalizeGettersMixin
from .jit_league_getters import _JitLeagueGettersMixin
from .jit_league_rollout_getters import _JitLeagueRolloutGettersMixin
from .jit_pack_fork_getters import _JitPackForkGettersMixin
from .jit_pack_groups_getters import _JitPackGroupsGettersMixin
from .jit_pipe_ema_getter import _JitPipeEmaGetterMixin
from .jit_pipe_privq_getter import _JitPipePrivqGetterMixin
from .jit_raw1_getters import _JitRaw1GettersMixin
from .jit_step_getters import _JitStepGettersMixin
from .league_access_mixin import _LeagueAccessMixin
from .league_mixin import _LeagueMixin
from .state_io_mixin import _StateIOMixin
from .state_restore_mixin import _StateRestoreMixin
from .state_views_mixin import _StateViewsMixin

_MODULE_VALUES = {
    "contextlib": "contextlib",
    "gc": "gc",
    "inspect": "inspect",
    "itertools": "itertools",
    "jax": "jax",
    "jnp": "jax.numpy",
    "logging": "logging",
    "math": "math",
    "np": "numpy",
    "os": "os",
    "re": "re",
    "threading": "threading",
    "time": "time",
}
_RENAMED_EXPORTS = {
    "_TOK_META_ROWS": ("hydra3_tpu.kernels.stem_pack_3g_packed_vmem", "TOK_META_ROWS"),
    "_TOK_TILE_U32_COLS": ("hydra3_tpu.kernels.stem_pack_3g_packed_vmem", "TOK_TILE_U32_COLS"),
    "_model_mod": ("hydra3_tpu", "model"),
    "_rl_loss_mod": ("hydra3_tpu", "rl_loss"),
}
_EXTERNAL_EXPORTS = {
    "collections": "deque",
    "collections.abc": "Iterator Mapping Sequence",
    "concurrent.futures": "Future ThreadPoolExecutor",
    "hydra3_tpu.config": "CAND_FEAT_COLS_V73 PRIV_EXTRA_COLS PUBLIC_WIRE_WIDTH SCORE_UNIT_PTS SEQ_LEN TOK_EXT_COLS_V73 VR2_AIVAT_CHANNELS VR2_RIDGE_DIM WIRE_VERSION_V8 WIRE_VERSION_V72 WIRE_VERSION_V73 V72ModelConfig V72RlConfig parse_multi_utility_mix payoff_vector supports_vertical_vmem_backbone",
    "hydra3_tpu.credit_exposure_diag": "compute_learner_exposure_ledger theoretical_equal_rate_exposure",
    "hydra3_tpu.decoupled_hlgauss_nap": "apply_nap_and_readout_cap_jax apply_singular_clip_jax extract_frob_norms_jax safe_frob_norm_jax",
    "hydra3_tpu.eval_tpu": "_EVENT_GRU_KEYS _NON_BACKBONE_PREFIXES _PL120_U EvalInferParams _call_slices_fn _flat_slice_max_events _flat_slice_span _flat_slice_start _flat_slices_cache_key _flat_total_words _get_flat_part_slices_fn _supports_skip_compact _try_import_mext compact_partition_sizes eval_infer_params_to_dict unpack_flat_part_u32 unpack_flat_part_v73_u32",
    "hydra3_tpu.kernels.stem_pack_3g_packed_vmem": "unpack_tok_pub_packed_jax",
    "hydra3_tpu.model": "ParamsDict event_gru_forward forward_model reprice_q4_rel_from_rank4",
    "hydra3_tpu.opd_buffer": "OpdShardBuffer",
    "hydra3_tpu.optim": "OptState edm2_power_ema_beta edm2_sigma_rel_to_gamma generation_schedule init_opt_state optimizer_step recover_gpa_primal_x region_a_slice_counts resolve_opt_mode scheduled_kl_ema_beta update_ema",
    "hydra3_tpu.rl_loss": "H3GrpOracle SingleIntervActorBatch actor_minibatch_loss apply_crn_group_loo compute_draw_cv37_trace compute_semimdp_gae compute_vr2_trace_and_gram opd_buffer_minibatch_loss privq_fork_pair_loss privq_minibatch_loss privq_tv_loss sample_gumbel_actions_dense_bk split_draw_cv37_own_opp",
    "hydra3_tpu.s3_symmetry": "S3_COMPOSE S3_NUM_PERMS S3_TILE37_GATHER S3_TILE37_LUT permute_privq_batch permute_tok_pub_packed project_s3_equiv_params",
    "hydra3_tpu.safetensors_io": "BOARDMIX_BASE_KEYS CAND_DIRECT_KEY CAND_TARGET_KEYS READING_HEAD_KEYS RETRO_RESIDUAL_KEYS ensure_cand_target_params ensure_reading_head_params ensure_retro_residual_params ensure_v73_wire_params muon_slice_map v73_wire_param_specs",
    "hydra3_tpu.single_interv": "SingleIntervConfig TableExplorationState begin_rollout_segment compute_segment_weights_and_rb_psi init_table_exploration_state reset_completed_tables sample_single_intervention_dense_bk",
    "hydra3_tpu.tpu_buffers": "ContiguousCriticReplayRing CriticReplayGroup TerminalVerifiedRing Vr2AivatEstimator _FastSerialWorker _SlotFuture crit_slab_out_shardings fast_put_one fast_put_tuple get_slab_update_slot_jit solve_vr2_ridge_by_profile tpu_desc_bk_i8_format tpu_tok_bf16_format tpu_u32_3d_format",
    "jax": "lax",
    "pathlib": "Path",
    "typing": "Any Literal NamedTuple Self overload",
}
_LAZY_EXPORTS = {
    ".boot_capability_helpers": "_POOL_CAP_CACHE _put_boot_packet _supports_compute_aivat _supports_encode_belief _supports_packed_select_tv_uniform_into _supports_per_seat_draw_queues _supports_skip_compact_cached _supports_stop_at_kyoku _supports_tick_meta",
    ".constants_sampling": "ACTOR_QPUB_KEYS DRAW_CV37_KEYS SingleIntervRawAll SingleIntervStepRec _EDM2_STEP_SNAP_RE _EXPOSURE_SOLO_WARN_THRESHOLD _FN_KWARG_CACHE _LOG _V71_SEAT_61_63_MASK_NP _fn_accepts_kwarg _sample_single_interv_hero_step _si_f32_to_json _si_json_to_f32 _tok_pub_v73_to_v71_bf16 ensure_actor_qpub_params ensure_draw_cv37_params prune_edm2_step_snapshots",
    ".exposure_helpers": "_DEVICE_IS_CPU_CACHE _EMPTY_I32_ARR _LEAGUE_PREBATCH_ROWS _PERM3_6 _PERM4_24 _ROLL4_IDX _SEAT_BIT_SHIFTS_4 _SLOT0_I32_ARR _accumulate_hero_kyoku_outcomes _active_opp_slots_tick _assign_3opp_buckets_u8 _block_if_not_ready _compute_b1_mis_ll_batch_np _effective_league_table_probs _extract_opd_genbutsu_u8 _is_cpu_device _resolve_opd_defensive_count _split_rng_key_raw_compat _wait_all_futures _waterfill_palette_probs compute_3opp_bucket_caps",
    ".infer_params": "BootValInferParams _CRITIC_HEAD_KEYS _CRITIC_HEAD_KEYS_PERM24 _as_params_dict _rollout_to_eval_infer boot_val_infer_params_to_dict pack_boot_val_infer_params",
    ".init_state": "_ensure_opt_cand_target_keys _ensure_opt_extra_rb_keys _ensure_opt_reading_keys _ensure_opt_v73_keys _extract_call_riichi_opp _get_desc_bk_np _get_tok_pad128_u16 _part_to_league_step_np _views_to_boot_np _views_to_packet_np _views_to_raw_step_np make_initial_train_state",
    ".league_metrics_helpers": "_put_one _put_packet _put_part_league_step _put_raw_step _put_tuple _sample_league_tables_batch_vec compute_generation_exposure_metrics",
    ".misc_helpers": "_actor_minibatch_group_indices _aggregate_actor_aux_host _extract_cert_top_mask _kl_cov_needs_ema _kl_ema_for_gen _needs_actor_ema_sweep _pack_k_packets _project_v4_constant_sum _reset_opt_first_moments eval_ema_warmup_beta madow_systematic_pps",
    ".packets": "BootRawPacket CohortPacket OpdTargetsAll PackedRolloutGroup PartitionedLeagueStep RolloutRawStep StepOutcome TrainState _pkt_tokens_args",
    ".raw_unpack_k": "_build_batched_vgrp_rp _build_ema_compact_indices _unpack_flat_raw_k_batch _unpack_one_flat_raw_k_split_bf16 _unpack_one_flat_raw_k_u32",
    ".raw_unpack_k_views": "_build_raw_k_slot_views _flat_raw_k_split_bounds _flat_raw_k_v73_bf16_bounds _get_flat_raw_k_slices_fn _unpack_flat_raw_k_split_bf16",
    ".raw_unpack_part": "_flat4_total_words _flat_part4_split_bounds _flat_part_split_bounds _get_flat_part4_slices_fn _unpack_flat_part4_u32 _unpack_flat_part4_v73_u32 _unpack_flat_part_split_bf16 _unpack_flat_part_v73_split_bf16",
    ".raw_unpack_split": "_compute_ema_compact_groups _decode_win_mask4 _fast_p95 _make_lean_raw1_slices _make_lean_raw_k_slices _prefetch_d2h _suspend_cyclic_gc _unpack_flat_part4_split_bf16 _unpack_flat_part4_v73_split_bf16 _unpack_flat_raw1_actor_packed_split_bf16 _unpack_flat_raw1_actor_split_bf16 _unpack_flat_raw1_actor_v73_split_bf16 _unpack_flat_slice_actor_u32 _unpack_flat_slice_actor_v73_u32",
    ".raw_views": "RolloutInferParams _BACKBONE_S01_KEYS _backbone_s01_keys _build_otb_phi_state_tb _build_rollout_infer_from_packed _call_raw_k_slices_fn _extract_packed_col112_f32 _has_qboost4_params _is_packed_raw_slices _pack_scorer_shared_35 pack_rollout_infer_params rollout_infer_params_to_dict stamp_delta_u4",
    ".replay_archive": "S34OorasuReplayArchive",
    ".sampling_helpers": "_DESC_COL_DECLARE_RIICHI _DESC_COL_KIND _DESC_COL_PRIMARY_FACE _KIND_ANKAN _KIND_CHI _KIND_DAIMINKAN _KIND_DISCARD _KIND_KAKAN _KIND_PASS _KIND_PON _KIND_RIICHI_DISCARD _KIND_RON _KIND_TSUMO _KIND_TSUMOGIRI _select_prism_bifurcation_slots build_commitment_gate_q_beh_bk sample_gumbel_with_commit_floor_dense_bk",
}
_EXTERNAL_BY_NAME = {
    name: mod for mod, group in _EXTERNAL_EXPORTS.items() for name in _findall(r"\S+", group)
}
_EXPORTS_BY_NAME = {
    name: mod for mod, group in _LAZY_EXPORTS.items() for name in _findall(r"\S+", group)
}


def __getattr__(name: str) -> Any:
    if name in _MODULE_VALUES:
        return _import_module(_MODULE_VALUES[name])
    if name in _RENAMED_EXPORTS:
        mod, attr = _RENAMED_EXPORTS[name]
        return getattr(_import_module(mod), attr)
    mod = _EXPORTS_BY_NAME.get(name)
    if mod is not None:
        return getattr(_import_module(mod, __name__), name)
    mod = _EXTERNAL_BY_NAME.get(name)
    if mod is not None:
        return getattr(_import_module(mod), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | set(_EXPORTS_BY_NAME)
        | set(_EXTERNAL_BY_NAME)
        | set(_RENAMED_EXPORTS)
        | set(_MODULE_VALUES)
    )


__all__ = tuple(
    sorted(
        set(_EXPORTS_BY_NAME) | set(_EXTERNAL_BY_NAME) | set(_RENAMED_EXPORTS) | set(_MODULE_VALUES)
    )
)


class Hydra3TpuTrainer(
    _BuffersMixin,
    _LeagueMixin,
    _LeagueAccessMixin,
    _InitParamsMixin,
    _StateIOMixin,
    _StateRestoreMixin,
    _StateViewsMixin,
    _JitLeagueGettersMixin,
    _JitLeagueRolloutGettersMixin,
    _JitRaw1GettersMixin,
    _JitPackForkGettersMixin,
    _JitFinalizeGettersMixin,
    _JitPackGroupsGettersMixin,
    _JitPipePrivqGetterMixin,
    _JitPipeEmaGetterMixin,
    _CrnForkHelpersMixin,
    _CrnRootPrepareMixin,
    _JitStepGettersMixin,
    _InitMethodMixin,
    _CompileFnsMethodMixin,
    _WarmupCompileMethodMixin,
    _RunCrnForksMethodMixin,
    _BuildOpdTargetsMethodMixin,
    _RunGenerationBodyMethodMixin,
):
    """Ping-pong TPU v6e Pure Zero-RL Trainer with Replay, Frozen League, G1-TV, & CRN Forks."""
