"""Shared data types and configuration for the Hydra3 Human BC trainer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax

from hydra3_tpu.config import (
    MAX_EVENTS_V72,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    TpuKernelConfig,
    UtilityMode,
)
from hydra3_tpu.model import ParamsDict
from hydra3_tpu.optim import OptState

K_MAX: int = 32


@dataclass(frozen=True)
class BcTrainConfig:
    """Complete Hydra3 v7.2/v7.3/v7.4 Human BC optimization & loss configuration."""

    preset: str = "5m_clean"
    critic_preset: str = "auto"
    wire_version: int = WIRE_VERSION_V72
    max_events: int = MAX_EVENTS_V72
    privq_factorization_a: bool = True
    retro_event_residual: bool = False
    critic_assign4x4: bool = False
    enable_scorer_pre_rmsnorm: bool = False
    scorer_fp32_head: bool = False

    batch_size: int = 2048
    grad_accum: int = 4

    opt_mode: str = "adamw"  # "adamw" | "muon" | "pion"
    actor_lr: float = 3.0e-4
    critic_lr: float = 3.0e-4
    lr_min_ratio: float = 0.10
    warmup_frac: float = 0.05
    wsd_stable_frac: float = 0.80
    wsd_decay_start_frac: float = -1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_wd: float = 0.01
    muon_lr_ratio: float = 2.0
    muon_wd: float = 0.01
    muon_beta1: float = 0.95
    muon_bf16_ns: bool = False
    critic_wd: float = 0.02
    critic_muon_wd: float = 0.02
    max_grad_norm: float = 1.0
    event_gru_dw_lr_mult: float = 1.0
    ema_beta: float = 0.995
    privq_ema_beta: float = 0.99

    label_smoothing: float = 0.0
    label_smoothing_end: float = -1.0
    b1_weight: float = 0.0
    b2_weight: float = 0.0
    b2_pos_weight: float = 4.0
    b2_mean_weight: bool = False
    cand_target_weight: float = 0.0
    cand_target_stop_grad: bool = True
    cand_target_all_rows: bool = False
    actor_rank4_weight: float = 0.0
    actor_hlgauss_weight: float = 0.0
    actor_vh_all_rows: bool = False
    hlgauss_mode: str = "legacy_24k"

    train_privq: bool = True
    q_rk4_weight: float = 1.0
    q_mse_weight: float = 0.50
    q_huber_delta: float = 0.0
    critic_rank4_weight: float = 0.50
    critic_hlgauss_weight: float = 0.15
    utility_mode: UtilityMode = "arena"
    uma_lambda: float = 8.5

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.grad_accum <= 0:
            raise ValueError(f"grad_accum must be > 0, got {self.grad_accum}")
        if int(self.wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
            raise ValueError(f"wire_version must be 6, 7, or 8, got {self.wire_version}")
        if self.max_events <= 0:
            raise ValueError(f"max_events must be > 0, got {self.max_events}")
        mode = str(self.opt_mode).strip().lower()
        if mode not in ("adamw", "muon", "pion"):
            raise ValueError(f"opt_mode must be 'adamw', 'muon', or 'pion', got {self.opt_mode!r}")
        if not (0.0 <= self.label_smoothing <= 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1], got {self.label_smoothing}")
        lse = float(self.label_smoothing_end)
        if not math.isfinite(lse) or lse > 1.0:
            raise ValueError(
                f"label_smoothing_end must be < 0 (disabled) or in [0, 1], got {self.label_smoothing_end}"
            )
        dsf = float(self.wsd_decay_start_frac)
        if not math.isfinite(dsf):
            raise ValueError(
                f"wsd_decay_start_frac must be finite, got {self.wsd_decay_start_frac}"
            )
        if dsf > 0.0 and not (float(self.warmup_frac) < dsf < 1.0):
            raise ValueError(
                f"wsd_decay_start_frac must be in (warmup_frac={self.warmup_frac}, 1.0) "
                f"when > 0, got {dsf}"
            )
        hlg_mode = str(self.hlgauss_mode).strip().lower()
        if hlg_mode not in ("legacy_24k", "open_tail_10k"):
            raise ValueError(
                f"hlgauss_mode must be 'legacy_24k' or 'open_tail_10k', got {self.hlgauss_mode!r}"
            )
        if not bool(self.privq_factorization_a):
            raise ValueError(
                "privq_factorization_a=False is forbidden in Human BC: "
                "populate_unseen_pool_and_dora fills the unseen deck in sorted tile order 0..36, "
                "which corrupts the split live/dead-wall bag under Factorization-B."
            )
        if not (0.0 < self.adam_beta2 < 1.0):
            raise ValueError(f"adam_beta2 must be in (0, 1), got {self.adam_beta2}")

    @property
    def global_batch(self) -> int:
        return int(self.batch_size) * int(self.grad_accum)

    @property
    def pure_v_mode(self) -> bool:
        return self.q_rk4_weight <= 0.0 and self.q_mse_weight <= 0.0

    @property
    def need_priv_extra(self) -> bool:
        return bool(self.train_privq)

    @property
    def need_b1(self) -> bool:
        return self.b1_weight > 0.0

    @property
    def need_b2(self) -> bool:
        return self.b2_weight > 0.0

    @property
    def need_cand_target(self) -> bool:
        return self.cand_target_weight > 0.0

    @property
    def need_actor_value_head(self) -> bool:
        return self.actor_rank4_weight > 0.0 or self.actor_hlgauss_weight > 0.0

    @property
    def need_critic_value_head(self) -> bool:
        return self.critic_rank4_weight > 0.0 or self.critic_hlgauss_weight > 0.0

    @property
    def need_final_rank4(self) -> bool:
        return bool(self.train_privq or self.actor_rank4_weight > 0.0)

    @property
    def need_kyoku_dpts(self) -> bool:
        return bool(
            (self.train_privq and self.critic_hlgauss_weight > 0.0)
            or self.cand_target_weight > 0.0
            or self.actor_hlgauss_weight > 0.0
        )

    @property
    def need_critic_mask(self) -> bool:
        need_ct = self.cand_target_weight > 0.0 and (not self.cand_target_all_rows)
        need_avh = self.need_actor_value_head and (not self.actor_vh_all_rows)
        return bool(self.train_privq or need_ct or need_avh)


class BcBatch(NamedTuple):
    """Device batch PyTree (`[G, ...]` before reshape or `[grad_accum, B_micro, ...]` inside JIT)."""

    tok_pub_u16: jax.Array  # uint16 [..., 39, 128]
    priv_extra_u16: jax.Array | None  # uint16 [..., 39, 16]
    tok_ext_u16: jax.Array | None  # uint16 [..., 39, 16] (wire_version=7)
    cand_feat_u16: jax.Array | None  # uint16 [..., 32, 16] (wire_version=7)
    events_u32: jax.Array | None  # uint32 [..., max_events]
    event_lens_i32: jax.Array | None  # int32 [...]
    cand_desc_i8: jax.Array  # int8 [..., 32, 16]
    cand_mask_u8: jax.Array  # uint8 [..., 32]
    chosen_idx_i32: jax.Array  # int32 [...]
    actor_weight_f32: jax.Array  # float32 [...]
    forced_u8: jax.Array | None  # uint8 [...] (optional; 0=non-forced, 1=forced)
    final_rank4_u8: jax.Array | None  # uint8 [..., 4]
    kyoku_dpts_f32: jax.Array | None  # float32 [...]
    critic_mask_f32: jax.Array | None  # float32 [...]
    b1_target_u8: jax.Array | None  # uint8 [..., 4, 37] (or [..., 3, 34] fallback)
    b2_wait_u8: jax.Array | None  # uint8 [..., 3, 34]
    b2_danger_u8: jax.Array | None  # uint8 [..., 3, 34]


class BcPrivqDeviceBatch(NamedTuple):
    """Compacted dense device batch for standalone PrivQCritic step (`[B_pq, ...]`)."""

    tok_pub_u16: jax.Array  # uint16 [B_pq, 39, 128]
    priv_extra_u16: jax.Array  # uint16 [B_pq, 39, 16]
    tok_ext_u16: jax.Array | None  # uint16 [B_pq, 39, 16] (wire_version=7)
    cand_feat_u16: jax.Array | None  # uint16 [B_pq, 32, 16] (wire_version=7)
    events_u32: jax.Array | None  # uint32 [B_pq, max_events]
    event_lens_i32: jax.Array | None  # int32 [B_pq]
    cand_desc_i8: jax.Array  # int8 [B_pq, 32, 16]
    cand_mask_u8: jax.Array  # uint8 [B_pq, 32]
    chosen_idx_i32: jax.Array  # int32 [B_pq]
    final_rank4_u8: jax.Array  # uint8 [B_pq, 4]
    kyoku_dpts_f32: jax.Array | None  # float32 [B_pq]
    critic_mask_f32: jax.Array  # float32 [B_pq]


class BcGlobalDenoms(NamedTuple):
    """Exact global active weight/count denominators across all `grad_accum` microbatches."""

    pol_w: jax.Array
    aux_n: jax.Array
    b1_n: jax.Array
    ct_n: jax.Array
    actor_v_seat_n: jax.Array
    actor_hlg_w: jax.Array
    q_w: jax.Array
    v_seat_w: jax.Array
    hlg_w: jax.Array


class BcTrainState(NamedTuple):
    """Donated training state for Actor + optional inline PrivQCritic."""

    actor_params: ParamsDict
    actor_ema: ParamsDict
    actor_opt: OptState
    privq_params: ParamsDict | None
    privq_ema: ParamsDict | None
    privq_opt: OptState | None


class BcPrivqTrainState(NamedTuple):
    """Donated standalone training state for Dense Compacted PrivQCritic."""

    step: jax.Array  # scalar int32
    privq_params: ParamsDict
    privq_ema: ParamsDict
    privq_opt: OptState


class _PrefetchedActorBatch(NamedTuple):
    """Host-prefetched Actor (or joint inline) device batch plus pipeline telemetry."""

    batch: BcBatch
    slot_id: int
    valid_count: int
    dropped_forced: int
    mismatches: int
    rust_ms: float
    encode_ms: float
    h2d_ms: float
    host_wait_ms: float
    ev_trunc_count: int = 0
    cand_overflow_count: int = 0


class BcRuntimeComponents(NamedTuple):
    """Initialized device, kernels, model states, and JIT step functions for a BC run."""

    backend: str
    kcfg: TpuKernelConfig
    device: jax.Device
    git_sha: str
    eff_privq_bs: int
    compact_privq: bool
    actor_bc_cfg: BcTrainConfig
    state: BcTrainState
    privq_state: BcPrivqTrainState | None
    train_step_fn: Any
    privq_step_fn: Any
    eval_step_fn: Any
