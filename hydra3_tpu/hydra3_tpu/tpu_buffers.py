"""Production TPU Critic Replay (On-HBM) & Delayed Terminal-Verified Critic Ring (Host RAM).

- CriticReplayRing: Stores compact critic-only training microbatches directly in TPU HBM
  (~540 MB/gen -> 4 gens = 2.16 GiB / 8 gens = 4.32 GiB out of 31.25 GiB v6e HBM).
  Performs SplitMix64-seeded Fisher-Yates group shuffling across past generations for
  decorrelated asymmetric critic replay (Miai C / Stage-2 recipe).
- TerminalVerifiedRing (Commit D.1 + E): Maintains S=4 pending snapshots per live lane
  in host Genoa RAM (slot 0 = exact uniform reservoir; slots 1..3 = strategic priority
  reservoir for Riichi/meld/Oorasu states). Stamps exact ground-truth 4-seat terminal
  ranks on `term_done == 1` with zero extra rollouts, providing co-accumulated TV
  batches + unbiased read-only EMA uniform evaluation batches.
"""

from __future__ import annotations

from .buffers import (
    _BF16_NP_DTYPE,
    _DEFAULT_REPLAY_MAX_HBM_BYTES,
    _DTYPE_F32,
    _DTYPE_I8,
    _DTYPE_I32,
    _FAST_PUT_DTYPES,
    _LIVE_TV_RING_REFS,
    _PIN_TOK3D_JIT_CACHE,
    _SHAPED_ARRAY_CACHE,
    _SINGLE_DEV_PUT_CACHE,
    _SLAB_UPDATE_JIT_CACHE,
    _TV_RING_BATCH_JIT_CACHE,
    _WORKER_STOP,
    _XC_BATCHED_DEVICE_PUT,
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    VR2_AIVAT_CHANNELS,
    VR3_AIVAT_V28_CHANNELS,
    VR3_MAX_RIDGE_DIM,
    VR3_OTB_STATE_DIM,
    AbcDistillBuffers,
    Any,
    ContiguousCriticReplayRing,
    CriticReplayGroup,
    CriticReplayRing,
    Format,
    Layout,
    Mapping,
    NamedTuple,
    Self,
    Sequence,
    TerminalVerifiedRing,
    Vr2AivatEstimator,
    Vr3HostBuffers,
    _close_all_tv_rings_atexit,
    _fallback_is_cpu,
    _fast_put_np_cached,
    _FastSerialWorker,
    _MahCuTpuPool,
    _mext,
    _prefault_zero,
    _resolve_single_dev_put,
    _slab_update_slot_jit,
    _SlotFuture,
    _trace_state_clean,
    _tv_ring_update_chunk_jit,
    _tv_ring_update_chunk_packed_jit,
    _TvHostRingBridge,
    _xc,
    atexit,
    contextlib,
    crit_slab_out_shardings,
    default_max_events_for_wire,
    fast_put_one,
    fast_put_tuple,
    get_pin_tok_3d_jit,
    get_slab_update_slot_jit,
    get_tv_ring_update_blocks_jit,
    jax,
    jnp,
    lax,
    math,
    np,
    queue,
    solve_vr2_ridge_by_profile,
    solve_vr2_ridge_corr,
    threading,
    tpu_desc_bk_i8_format,
    tpu_tok16_bf16_format,
    tpu_tok_bf16_3d_format,
    tpu_tok_bf16_format,
    tpu_u32_3d_format,
    weakref,
    wire_has_cand_feat,
    wire_has_tok_ext,
)

__all__ = ["CAND_FEAT_COLS_V73", "AbcDistillBuffers", "Any", "ContiguousCriticReplayRing"]
__all__ += ["CriticReplayGroup", "CriticReplayRing", "Format", "Layout", "Mapping", "NamedTuple"]
__all__ += ["PRIV_EXTRA_COLS", "PUBLIC_WIRE_WIDTH", "SEQ_LEN", "Self", "Sequence"]
__all__ += ["TOK_EXT_COLS_V73", "TOK_META_ROWS", "TOK_TILE_U32_COLS", "TerminalVerifiedRing"]
__all__ += ["VR2_AIVAT_CHANNELS", "VR3_AIVAT_V28_CHANNELS", "VR3_MAX_RIDGE_DIM"]
__all__ += ["VR3_OTB_STATE_DIM", "_BF16_NP_DTYPE", "Vr2AivatEstimator", "Vr3HostBuffers"]
__all__ += ["_DEFAULT_REPLAY_MAX_HBM_BYTES", "_DTYPE_F32", "_DTYPE_I8", "_DTYPE_I32"]
__all__ += ["_FAST_PUT_DTYPES", "_LIVE_TV_RING_REFS", "_FastSerialWorker", "_MahCuTpuPool"]
__all__ += ["_SHAPED_ARRAY_CACHE", "_SINGLE_DEV_PUT_CACHE", "_SLAB_UPDATE_JIT_CACHE", "_SlotFuture"]
__all__ += ["_PIN_TOK3D_JIT_CACHE", "_TV_RING_BATCH_JIT_CACHE"]
__all__ += ["_WORKER_STOP", "_XC_BATCHED_DEVICE_PUT", "_TvHostRingBridge"]
__all__ += ["_close_all_tv_rings_atexit", "_fallback_is_cpu", "_fast_put_np_cached", "_mext"]
__all__ += ["_prefault_zero", "_resolve_single_dev_put", "_slab_update_slot_jit"]
__all__ += ["_trace_state_clean", "_tv_ring_update_chunk_jit", "_tv_ring_update_chunk_packed_jit"]
__all__ += ["_xc", "atexit", "contextlib", "crit_slab_out_shardings", "default_max_events_for_wire"]
__all__ += ["fast_put_one", "fast_put_tuple", "get_pin_tok_3d_jit", "get_slab_update_slot_jit"]
__all__ += ["get_tv_ring_update_blocks_jit", "jax", "jnp", "lax"]
__all__ += ["math", "np", "queue", "solve_vr2_ridge_by_profile", "solve_vr2_ridge_corr"]
__all__ += ["threading", "tpu_desc_bk_i8_format", "tpu_tok16_bf16_format", "tpu_tok_bf16_3d_format"]
__all__ += ["tpu_tok_bf16_format", "tpu_u32_3d_format"]
__all__ += ["weakref", "wire_has_cand_feat", "wire_has_tok_ext"]
