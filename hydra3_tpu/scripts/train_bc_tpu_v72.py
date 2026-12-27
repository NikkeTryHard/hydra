"""Hydra3 v7.2/v7.3/v7.4 Human Behavioral Cloning (BC) Trainer on TPU v6e-1.

Achieves >= 90% silicon SOL with 0 VMEM spills on TPU v6e-1 via:
- Single fused `@jax.jit(donate_argnums=(0,))` step running `jax.lax.scan` over
  `grad_accum` microbatches with hoisted `stack_weights`/`unstack_dweights` for
  Tier-2 vertical VMEM Pallas backbones (`5m_clean`, `5m`, `4m`, `6m`, `14m`, etc.).
- On-device uint16 -> bf16 bitcast + zero-copy split-stem (`tok_pub` + `priv_extra`),
  cutting H2D bandwidth by ~47% without host concatenation.
- Exact global-denominator gradient accumulation across `grad_accum` microbatches so
  accumulated gradients match full-batch gradients identically even with padding or
  non-uniform `actor_weight_f32` / `critic_mask_f32`.
- Zero-scatter chosen-action EditScorer for PrivQCritic (~25x less work) and full
  Pure-V Skip when `q_rk4_weight <= 0 and q_mse_weight <= 0`.
- 2-slot overlapped async H2D double-buffering over `_mahcu_tpu_ext.BcTpuPrefetcher`.
- 100% CUDA/TPU-compatible F32 safetensors checkpoints (`actor.best`, `actor.ema`,
  `privq.best`, `privq.ema`, plus `*.latest`) with full v7.2/v7.3 `__metadata__`.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

_DEFAULT_SCOPED_VMEM_KIB = 98304
_scoped_vmem_kib = str(_DEFAULT_SCOPED_VMEM_KIB)
for _arg_idx, _arg in enumerate(sys.argv[1:], start=1):
    if _arg.startswith("--scoped-vmem-kib="):
        _scoped_vmem_kib = _arg.split("=", 1)[1]
    elif _arg == "--scoped-vmem-kib" and _arg_idx + 1 < len(sys.argv):
        _scoped_vmem_kib = sys.argv[_arg_idx + 1]
_cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
if "xla_tpu_scoped_vmem_limit_kib" not in _cur_libtpu:
    os.environ["LIBTPU_INIT_ARGS"] = (
        _cur_libtpu + f" --xla_tpu_scoped_vmem_limit_kib={_scoped_vmem_kib}"
    ).strip()

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
_TPU_BUILD_DIR = _REPO_ROOT / "build" / "hydra3-tpu"
if _TPU_BUILD_DIR.is_dir() and str(_TPU_BUILD_DIR) not in sys.path:
    sys.path.append(str(_TPU_BUILD_DIR))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    PRESETS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    READOUT_MODE_EDIT,
    READOUT_MODE_PER_TILE,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    KernelBackend,
    UtilityMode,
    V72ModelConfig,
    V72RlConfig,
    detect_tpu_kernel_config,
    payoff_vector,
    supports_vertical_vmem_backbone,
    wire_has_cand_feat,
    wire_has_tok_ext,
)
from hydra3_tpu.kernels.attn_s39_packed import unpack_games_3_3d
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import (
    ParamsDict,
    _fn_accepts_kwarg,
    b1_cd1_fused_kl_loss,
    cand_target_head_forward,
    forward_model,
)
from hydra3_tpu.optim import OptState, init_opt_state, optimizer_step
from hydra3_tpu.rl_loss import (
    critic_assign4x4_ce_loss,
    critic_perm24_ce_loss,
    hlgauss_target_probs,
    unpack_b2_bits,
)
from hydra3_tpu.s3_symmetry import project_s3_equiv_params
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    count_params,
    ensure_cand_target_params,
    get_git_sha,
    init_model_params,
    init_privq_from_actor,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import _backbone_s01_keys
from jax import lax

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

    batch_size: int = 2048
    grad_accum: int = 4

    opt_mode: str = "adamw"  # "adamw" | "muon" | "pion"
    actor_lr: float = 3.0e-4
    critic_lr: float = 3.0e-4
    lr_min_ratio: float = 0.10
    warmup_frac: float = 0.05
    wsd_stable_frac: float = 0.80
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
    b1_weight: float = 0.0
    b2_weight: float = 0.0
    b2_pos_weight: float = 4.0
    cand_target_weight: float = 0.0
    cand_target_stop_grad: bool = True
    actor_rank4_weight: float = 0.0
    actor_hlgauss_weight: float = 0.0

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
        return bool(self.train_privq or self.cand_target_weight > 0.0 or self.need_actor_value_head)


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


def _resolve_git_sha() -> str:
    env_sha = os.environ.get("HYDRA3_GIT_SHA", "").strip()
    if env_sha and env_sha.lower() != "unknown":
        return env_sha
    sha = get_git_sha()
    if sha and sha.lower() != "unknown":
        return sha
    for cwd_cand in (_REPO_ROOT, Path.cwd()):
        try:
            out = subprocess.check_output(
                ["git", "rev-parse", "--short=12", "HEAD"],
                cwd=str(cwd_cand),
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            got = out.decode("utf-8", errors="ignore").strip()
            if got:
                return got
        except (OSError, subprocess.SubprocessError):
            continue
    return "unknown"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=False) + "\n")
        f.flush()


def wsd_lr_bc(
    base_lr: float,
    min_ratio: float,
    warmup_frac: float,
    stable_frac: float,
    step: int,
    total_steps: int,
) -> float:
    """Exact Warmup-Stable-Decay (WSD) schedule matching CUDA `v72_bc_trainer.cu:wsd_lr_bc`."""
    tot = float(max(1, int(total_steps)))
    wf = min(0.5, max(0.0, float(warmup_frac)))
    sf = min(1.0, max(0.0, float(stable_frac)))
    warmup_steps = max(0.0, math.floor(wf * tot))
    s = float(max(1, int(step)))
    if warmup_steps >= 1.0 and s <= warmup_steps:
        return float(base_lr) * min(1.0, max(0.01, s / warmup_steps))
    mr = min(1.0, max(0.0, float(min_ratio)))
    if mr >= 0.9999:
        return float(base_lr)
    post_warmup = max(1.0, tot - warmup_steps)
    decay_start = warmup_steps + sf * post_warmup
    if s <= decay_start:
        return float(base_lr)
    decay_len = max(1.0, tot - decay_start)
    tau = min(1.0, max(0.0, (s - decay_start) / decay_len))
    mult = mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * tau))
    return float(base_lr) * mult


def estimate_sched_total_steps(
    *,
    train_games: int,
    epochs: int,
    global_batch: int,
    max_steps: int = 0,
    sched_total_steps: int = 0,
    drop_forced: bool = True,
) -> int:
    """Compute WSD schedule total steps using empirical dec/game (590 drop-forced, 620 raw)."""
    if int(sched_total_steps) > 0:
        return int(sched_total_steps)
    if int(max_steps) > 0:
        return int(max_steps)
    dec_per_game = 590 if bool(drop_forced) else 620
    est_decs = max(1, int(train_games)) * dec_per_game * max(1, int(epochs))
    return max(1, est_decs // max(1, int(global_batch)))


def build_model_configs(
    *,
    preset: str = "5m_clean",
    critic_preset: str = "auto",
    wire_version: int | None = None,
    enable_s3_equiv: bool | None = None,
    directed_graph_bias: bool | None = None,
    enable_cand_direct: bool | None = None,
    readout_mode: str | None = None,
    readout_tile_slots: int | None = None,
    retro_event_pool: bool = False,
    retro_event_residual: bool = False,
    critic_perm24: bool = False,
    critic_assign4x4: bool = False,
) -> tuple[V72ModelConfig, V72ModelConfig]:
    """Construct aligned Actor and PrivQCritic `V72ModelConfig`s for Human BC."""
    if bool(critic_perm24) and bool(critic_assign4x4):
        raise ValueError("--critic-perm24 and --critic-assign4x4 are mutually exclusive.")
    actor_base = V72ModelConfig.from_preset(
        preset,
        is_priv_qcritic=False,
        wire_version=wire_version,
        enable_s3_equiv=enable_s3_equiv,
        directed_graph_bias=directed_graph_bias,
        enable_cand_direct=enable_cand_direct,
        readout_mode=readout_mode,
        readout_tile_slots=readout_tile_slots,
        retro_event_pool=bool(retro_event_pool),
        retro_event_residual=bool(retro_event_residual),
    )
    eff_cand_direct = bool(
        actor_base.enable_cand_direct
        and actor_base.has_cand_feat
        and (not actor_base.uses_per_tile_readout)
    )
    actor_cfg = (
        dataclasses.replace(actor_base, enable_cand_direct=eff_cand_direct)
        if actor_base.enable_cand_direct != eff_cand_direct
        else actor_base
    )

    c_preset = preset if str(critic_preset).strip().lower() in ("", "auto") else str(critic_preset)
    privq_cfg = V72ModelConfig.from_preset(
        c_preset,
        is_priv_qcritic=True,
        wire_version=actor_cfg.wire_version,
        enable_s3_equiv=actor_cfg.enable_s3_equiv,
        directed_graph_bias=actor_cfg.directed_graph_bias,
        enable_cand_direct=False,
        critic_perm24=bool(critic_perm24),
        critic_assign4x4=bool(critic_assign4x4),
        retro_event_pool=bool(actor_cfg.retro_event_pool),
        retro_event_residual=bool(actor_cfg.retro_event_residual),
    )
    return actor_cfg, privq_cfg


def build_rl_opt_config(bc_cfg: BcTrainConfig, *, is_privq: bool) -> V72RlConfig:
    """Create `V72RlConfig` adapter reusing `optim.init_opt_state` and `optim.optimizer_step`."""
    opt_mode = str(bc_cfg.opt_mode).strip().lower()
    use_muon = opt_mode in ("muon", "pion")
    return V72RlConfig(
        utility_mode=bc_cfg.utility_mode,
        lambda_4th=float(bc_cfg.uma_lambda),
        use_muon=use_muon,
        opt_mode=opt_mode,
        cautious_adam_mask=False,
        cautious_wd=False,
        enable_hyperball=False,
        actor_lr=float(bc_cfg.actor_lr),
        critic_lr=float(bc_cfg.critic_lr),
        muon_lr_ratio=float(bc_cfg.muon_lr_ratio),
        muon_wd=float(bc_cfg.critic_muon_wd if is_privq else bc_cfg.muon_wd),
        critic_muon_wd=float(bc_cfg.critic_muon_wd),
        muon_beta1=float(bc_cfg.muon_beta1),
        muon_ns_iters=5,
        muon_rms_scale=0.2,
        muon_bf16_ns=bool(bc_cfg.muon_bf16_ns),
        adam_beta1=float(bc_cfg.adam_beta1),
        adam_beta2=float(bc_cfg.adam_beta2),
        adam_eps=1.0e-8,
        event_gru_dw_lr_mult=float(bc_cfg.event_gru_dw_lr_mult),
        region_b_wd=float(bc_cfg.critic_wd if is_privq else bc_cfg.adam_wd),
        critic_wd=float(bc_cfg.critic_wd),
        max_grad_norm=float(bc_cfg.max_grad_norm),
        wire_version=int(bc_cfg.wire_version),
    )


def build_bc_ckpt_metadata(
    *,
    cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    git_sha: str,
    step: int,
    total_decisions: int,
    is_ema: bool,
    ema_kind: str,
    has_cand_target: bool = False,
    canary_hash: str = "",
) -> dict[str, str]:
    """Build full v7.2/v7.3/v7.4 safetensors `__metadata__` compatible with TPU & CUDA loaders."""
    opt_mode = str(bc_cfg.opt_mode).strip().lower()
    use_muon = opt_mode in ("muon", "pion")
    privq_fa = bool(bc_cfg.privq_factorization_a) if cfg.is_priv_qcritic else False
    meta: dict[str, str] = {
        "arch": cfg.preset,
        "wire_version": str(int(cfg.wire_version)),
        "max_events": str(int(bc_cfg.max_events)),
        "enable_event_gru": "true" if cfg.enable_event_gru else "false",
        "enable_attn_res": "true" if cfg.enable_attn_res else "false",
        "enable_s3_equiv": "true" if cfg.enable_s3_equiv else "false",
        "directed_graph_bias": "true" if cfg.directed_graph_bias else "false",
        "enable_cand_direct": "true" if cfg.enable_cand_direct else "false",
        "privq_factorization_a": "true" if privq_fa else "false",
        "enable_dist_q_rank4": "true"
        if (cfg.is_priv_qcritic and cfg.enable_dist_q_rank4)
        else "false",
        "backend": "tpu",
        "git_sha": git_sha,
        "utility_mode": str(bc_cfg.utility_mode),
        "opt_mode": opt_mode,
        "use_muon": "true" if use_muon else "false",
        "is_ema": "true" if is_ema else "false",
        "ema_kind": str(ema_kind),
        "step": str(int(step)),
        "gen": str(int(step)),
        "total_decisions": str(int(total_decisions)),
        "wire_features_v2": "true",
        "b1_norm_unseen": "true",
        "b1_norm_90": "exact_n_unseen",
        "b2_pos_weight": str(float(bc_cfg.b2_pos_weight)),
    }
    if cfg.uses_per_tile_readout:
        meta["readout_mode"] = str(cfg.readout_mode)
        meta["readout_tile_slots"] = str(int(cfg.readout_tile_slots))
    if cfg.is_priv_qcritic and cfg.critic_perm24:
        meta["critic_perm24"] = "1"
    if cfg.uses_critic_assign4x4:
        meta["critic_assign4x4"] = "true"
    if cfg.retro_event_pool:
        meta["retro_event_pool"] = "true"
    if cfg.retro_event_residual:
        meta["retro_event_residual"] = "true"
    if (not cfg.is_priv_qcritic) and has_cand_target:
        meta["enable_cand_target"] = "true"
    if canary_hash:
        meta["canary_logit_hash"] = canary_hash
    return meta


def save_bc_checkpoint(
    path: Path,
    params: ParamsDict,
    cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    *,
    git_sha: str,
    step: int,
    total_decisions: int,
    is_ema: bool,
    ema_kind: str,
    compute_canary: bool = True,
) -> str:
    """Atomically write F32 safetensors checkpoint with full v7.2/v7.3 metadata and canary hash."""
    np_dict = params_to_numpy_f32(params)
    canary = compute_canary_logit_hash(np_dict, cfg) if compute_canary else ""
    meta = build_bc_ckpt_metadata(
        cfg=cfg,
        bc_cfg=bc_cfg,
        git_sha=git_sha,
        step=step,
        total_decisions=total_decisions,
        is_ema=is_ema,
        ema_kind=ema_kind,
        has_cand_target=("cand_target.w" in np_dict),
        canary_hash=canary,
    )
    privq_fa = bool(bc_cfg.privq_factorization_a) if cfg.is_priv_qcritic else False
    # Preserve explicit max_events override when it differs from cfg.max_events.
    cfg_for_save = cfg if int(bc_cfg.max_events) == int(cfg.max_events) else None
    save_safetensors_numpy(
        path,
        np_dict,
        metadata=meta,
        privq_factorization_a=privq_fa,
        cfg=cfg_for_save,
    )
    return canary


def _as_bf16_u16(arr: jax.Array) -> jax.Array:
    if arr.dtype == jnp.uint16:
        return lax.bitcast_convert_type(arr, jnp.bfloat16)
    return arr.astype(jnp.bfloat16)


def _as_bf16_opt(arr: jax.Array | None) -> jax.Array | None:
    if arr is None:
        return None
    return _as_bf16_u16(arr)


def _huber_loss(diff: jax.Array, delta: float) -> jax.Array:
    abs_d = jnp.abs(diff)
    d = jnp.float32(delta)
    return jnp.where(abs_d <= d, jnp.float32(0.5) * diff * diff, d * (abs_d - jnp.float32(0.5) * d))


def _bce_elem_with_logits(x: jax.Array, y: jax.Array, pos_weight: float = 1.0) -> jax.Array:
    xf = x.astype(jnp.float32)
    yf = y.astype(jnp.float32)
    pw = float(pos_weight)
    log1p_exp = jnp.log1p(jnp.exp(-jnp.abs(xf)))
    if abs(pw - 1.0) <= 1.0e-7:
        return jnp.maximum(xf, jnp.float32(0.0)) - xf * yf + log1p_exp
    neg_log_p = jnp.maximum(-xf, jnp.float32(0.0)) + log1p_exp
    neg_log_1mp = jnp.maximum(xf, jnp.float32(0.0)) + log1p_exp
    return (jnp.float32(pw) * yf) * neg_log_p + (jnp.float32(1.0) - yf) * neg_log_1mp


def _decode_b1_target_4x37(b1_raw: jax.Array) -> jax.Array:
    """Normalize B1 target counts to float32 `[..., 4, 37]` (accepts `[..., 4, 37]` or `[..., 3, 34]`)."""
    shape_tail = tuple(int(d) for d in b1_raw.shape[-2:])
    if shape_tail == (4, 37):
        return b1_raw.astype(jnp.float32)
    if shape_tail == (3, 34):
        pad_cfg = [(0, 0)] * (b1_raw.ndim - 2) + [(0, 1), (0, 3)]
        return jnp.pad(b1_raw.astype(jnp.float32), pad_cfg)
    raise ValueError(f"Expected b1_target_u8 trailing shape (4, 37) or (3, 34), got {b1_raw.shape}")


def _decode_b2_target_3x34(b2_raw: jax.Array) -> jax.Array:
    """Normalize B2 wait/danger targets to float32 `[..., 3, 34]`."""
    if b2_raw.ndim >= 3 and int(b2_raw.shape[-2]) == 3 and int(b2_raw.shape[-1]) == 34:
        return (b2_raw != 0).astype(jnp.float32)
    return unpack_b2_bits(b2_raw)


def _row_masks_from_batch(
    cand_mask_u8: jax.Array,
    chosen_idx_i32: jax.Array,
    actor_weight_f32: jax.Array,
    forced_u8: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute exact legal, policy-active, and actor-aux-active row masks for leading shape `[...]`."""
    valid_bk = cand_mask_u8 != 0  # [..., 32]
    lc = jnp.sum(valid_bk.astype(jnp.int32), axis=-1)  # [...]
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)
    any_valid = jnp.any(valid_bk, axis=-1)
    lc_for_fwd = jnp.where(
        any_valid,
        jnp.max(jnp.where(valid_bk, slot_k + jnp.int32(1), jnp.int32(0)), axis=-1),
        jnp.int32(0),
    )
    ch_i32 = chosen_idx_i32.astype(jnp.int32)
    ch_in_bounds = (ch_i32 >= 0) & (ch_i32 < K_MAX)
    ch_safe = jnp.clip(ch_i32, 0, K_MAX - 1)
    ch_is_legal = jnp.any(valid_bk & (slot_k == ch_safe[..., None]), axis=-1)
    not_forced = (
        (forced_u8 == 0) if forced_u8 is not None else jnp.ones(ch_i32.shape, dtype=jnp.bool_)
    )
    raw_w = jnp.maximum(actor_weight_f32.astype(jnp.float32), jnp.float32(0.0))
    aux_valid = (raw_w > 0.0) & ch_in_bounds & ch_is_legal
    active_pol = aux_valid & (lc > 1) & not_forced
    w_pol = jnp.where(active_pol, raw_w, jnp.float32(0.0))
    return valid_bk, lc, lc_for_fwd, ch_safe, aux_valid, active_pol, w_pol


def compute_privq_denoms(mb: BcPrivqDeviceBatch | BcBatch) -> BcGlobalDenoms:
    """Compute exact active critic denominators for a compacted or inline PrivQ batch."""
    zero = jnp.float32(0.0)
    if mb.critic_mask_f32 is None:
        return BcGlobalDenoms(zero, zero, zero, zero, zero, zero, zero, zero, zero)
    crit_w = jnp.maximum(mb.critic_mask_f32.astype(jnp.float32), zero)
    crit_valid = crit_w > 0.0
    if mb.final_rank4_u8 is not None:
        rk4_i32 = mb.final_rank4_u8.astype(jnp.int32)
        rk4_in_range = (rk4_i32 >= 0) & (rk4_i32 < 4)
        hero_rk_ok = rk4_in_range[..., 0]
    else:
        rk4_in_range = jnp.zeros((*mb.chosen_idx_i32.shape, 4), dtype=jnp.bool_)
        hero_rk_ok = jnp.zeros(mb.chosen_idx_i32.shape, dtype=jnp.bool_)
    ch_i32 = mb.chosen_idx_i32.astype(jnp.int32)
    ch_in_bounds = (ch_i32 >= 0) & (ch_i32 < K_MAX)
    ch_safe = jnp.clip(ch_i32, 0, K_MAX - 1)
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)
    ch_is_legal = jnp.any((mb.cand_mask_u8 != 0) & (slot_k == ch_safe[..., None]), axis=-1)
    q_valid = crit_valid & ch_in_bounds & ch_is_legal & hero_rk_ok
    q_w = jnp.sum(jnp.where(q_valid, crit_w, zero))
    v_seat_valid = crit_valid[..., None] & rk4_in_range
    v_seat_w = jnp.sum(jnp.where(v_seat_valid, crit_w[..., None], zero))
    hlg_w = jnp.sum(jnp.where(crit_valid, crit_w, zero))
    return BcGlobalDenoms(
        pol_w=zero,
        aux_n=zero,
        b1_n=zero,
        ct_n=zero,
        actor_v_seat_n=zero,
        actor_hlg_w=zero,
        q_w=q_w,
        v_seat_w=v_seat_w,
        hlg_w=hlg_w,
    )


def compute_global_denoms(batch: BcBatch, bc_cfg: BcTrainConfig) -> BcGlobalDenoms:
    """Compute exact global active weights/counts across all rows of `batch` (before `lax.scan`)."""
    _, _, _, _, aux_valid, _, w_pol = _row_masks_from_batch(
        batch.cand_mask_u8,
        batch.chosen_idx_i32,
        batch.actor_weight_f32,
        batch.forced_u8,
    )
    pol_w = jnp.sum(w_pol)
    aux_n = jnp.sum(aux_valid.astype(jnp.float32))

    if bc_cfg.need_b1 and batch.b1_target_u8 is not None:
        b1_tgt = _decode_b1_target_4x37(batch.b1_target_u8)
        b1_has_unseen = jnp.sum(b1_tgt, axis=(-2, -1)) > 0.0
        b1_n = jnp.sum((aux_valid & b1_has_unseen).astype(jnp.float32))
    else:
        b1_n = jnp.float32(0.0)

    if batch.critic_mask_f32 is not None:
        crit_w = jnp.maximum(batch.critic_mask_f32.astype(jnp.float32), jnp.float32(0.0))
        crit_valid = crit_w > 0.0
    else:
        crit_w = jnp.zeros(batch.chosen_idx_i32.shape, dtype=jnp.float32)
        crit_valid = jnp.zeros(batch.chosen_idx_i32.shape, dtype=jnp.bool_)

    ct_n = (
        jnp.sum((aux_valid & crit_valid).astype(jnp.float32))
        if bc_cfg.need_cand_target
        else jnp.float32(0.0)
    )

    if batch.final_rank4_u8 is not None:
        rk4_i32 = batch.final_rank4_u8.astype(jnp.int32)
        rk4_in_range = (rk4_i32 >= 0) & (rk4_i32 < 4)
        hero_rk_ok = rk4_in_range[..., 0]
    else:
        rk4_in_range = jnp.zeros((*batch.chosen_idx_i32.shape, 4), dtype=jnp.bool_)
        hero_rk_ok = jnp.zeros(batch.chosen_idx_i32.shape, dtype=jnp.bool_)

    if bc_cfg.actor_rank4_weight > 0.0:
        act_v_valid = (aux_valid & crit_valid)[..., None] & rk4_in_range
        actor_v_seat_n = jnp.sum(act_v_valid.astype(jnp.float32))
    else:
        actor_v_seat_n = jnp.float32(0.0)

    if bc_cfg.actor_hlgauss_weight > 0.0:
        actor_hlg_w = jnp.sum(jnp.where(aux_valid & crit_valid, crit_w, jnp.float32(0.0)))
    else:
        actor_hlg_w = jnp.float32(0.0)

    if bc_cfg.train_privq:
        ch_i32 = batch.chosen_idx_i32.astype(jnp.int32)
        ch_in_bounds = (ch_i32 >= 0) & (ch_i32 < K_MAX)
        ch_safe = jnp.clip(ch_i32, 0, K_MAX - 1)
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)
        ch_is_legal = jnp.any((batch.cand_mask_u8 != 0) & (slot_k == ch_safe[..., None]), axis=-1)
        q_valid = crit_valid & ch_in_bounds & ch_is_legal & hero_rk_ok
        q_w = jnp.sum(jnp.where(q_valid, crit_w, jnp.float32(0.0)))
        v_seat_valid = crit_valid[..., None] & rk4_in_range
        v_seat_w = jnp.sum(jnp.where(v_seat_valid, crit_w[..., None], jnp.float32(0.0)))
        hlg_w = jnp.sum(jnp.where(crit_valid, crit_w, jnp.float32(0.0)))
    else:
        q_w = jnp.float32(0.0)
        v_seat_w = jnp.float32(0.0)
        hlg_w = jnp.float32(0.0)

    return BcGlobalDenoms(
        pol_w=pol_w,
        aux_n=aux_n,
        b1_n=b1_n,
        ct_n=ct_n,
        actor_v_seat_n=actor_v_seat_n,
        actor_hlg_w=actor_hlg_w,
        q_w=q_w,
        v_seat_w=v_seat_w,
        hlg_w=hlg_w,
    )


def actor_bc_microbatch_loss(
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    mb: BcBatch,
    denoms: BcGlobalDenoms | None = None,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute exact masked Actor BC loss (Policy CE + optional B1/B2/CandTarget/VH) for 1 microbatch."""
    B = int(mb.tok_pub_u16.shape[0])
    eff_denoms = compute_global_denoms(mb, bc_cfg) if denoms is None else denoms

    valid_bk, lc, lc_for_fwd, ch_safe, aux_valid, active_pol, w_pol = _row_masks_from_batch(
        mb.cand_mask_u8,
        mb.chosen_idx_i32,
        mb.actor_weight_f32,
        mb.forced_u8,
    )
    tok_pub_bf16 = _as_bf16_u16(mb.tok_pub_u16)
    tok_ext_bf16 = _as_bf16_opt(mb.tok_ext_u16) if actor_cfg.has_tok_ext else None
    cand_feat_bf16 = _as_bf16_opt(mb.cand_feat_u16) if actor_cfg.has_cand_feat else None
    ev_u32 = mb.events_u32 if actor_cfg.enable_event_gru else None
    ev_lens = mb.event_lens_i32 if actor_cfg.enable_event_gru else None

    out = forward_model(
        actor_params,
        actor_cfg,
        tok_pub_bf16,
        tokens_ext_bf16=tok_ext_bf16,
        events_u32=ev_u32,
        event_lens=ev_lens,
        desc_bk=mb.cand_desc_i8,
        cand_feat_bf16=cand_feat_bf16,
        legal_counts=lc_for_fwd,
        return_dense_bk=True,
        skip_value_head=not bc_cfg.need_actor_value_head,
        skip_belief_heads=not (bc_cfg.need_b1 or bc_cfg.need_b2),
        skip_q_pub_head=True,
        kernel_ops=kernel_ops,
    )
    assert out.action_logits is not None

    # Masked FP32 policy CE, win-masked label smoothing, top1/top3, entropy (pure VPU, zero SparseCore)
    logits_f = out.action_logits.astype(jnp.float32)
    masked_logits = jnp.where(valid_bk, logits_f, jnp.float32(-1.0e9))
    log_p = jax.nn.log_softmax(masked_logits, axis=-1)
    p = jnp.where(valid_bk, jax.nn.softmax(masked_logits, axis=-1), jnp.float32(0.0))

    ch_oh = jax.nn.one_hot(ch_safe, K_MAX, dtype=jnp.float32)
    ce_hard_row = -jnp.sum(ch_oh * log_p, axis=-1)
    ls = float(bc_cfg.label_smoothing)
    if ls > 0.0:
        kind_bk = mb.cand_desc_i8[:, :, 1].astype(jnp.int32)
        has_win = jnp.any(valid_bk & ((kind_bk == 9) | (kind_bk == 10)), axis=-1)
        eps_row = jnp.where(
            (lc > 2) & (~has_win),
            jnp.float32(min(ls, 1.0)),
            jnp.float32(0.0),
        )
        mean_valid_logp = jnp.sum(
            jnp.where(valid_bk, log_p, jnp.float32(0.0)), axis=-1
        ) / jnp.maximum(lc.astype(jnp.float32), jnp.float32(1.0))
        ce_loss_row = (jnp.float32(1.0) - eps_row) * ce_hard_row - eps_row * mean_valid_logp
    else:
        ce_loss_row = ce_hard_row

    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    z_ch = jnp.sum(ch_oh * lax.stop_gradient(masked_logits), axis=-1)[:, None]
    better_mask = (
        valid_bk
        & (slot_k != ch_safe[:, None])
        & ((masked_logits > z_ch) | ((masked_logits == z_ch) & (slot_k < ch_safe[:, None])))
    )
    n_better = jnp.sum(better_mask.astype(jnp.int32), axis=-1)
    top1_row = (n_better == 0).astype(jnp.float32)
    top3_row = (n_better < 3).astype(jnp.float32)
    ent_row = -jnp.sum(jnp.where(valid_bk, p * log_p, jnp.float32(0.0)), axis=-1)

    inv_pol_w = jnp.where(
        eff_denoms.pol_w > 0.0,
        jnp.float32(1.0) / jnp.maximum(eff_denoms.pol_w, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )
    sum_w_ce_hard = jnp.sum(jnp.where(active_pol, w_pol * ce_hard_row, jnp.float32(0.0)))
    sum_w_ce_smooth = jnp.sum(jnp.where(active_pol, w_pol * ce_loss_row, jnp.float32(0.0)))
    sum_w_top1 = jnp.sum(jnp.where(active_pol, w_pol * top1_row, jnp.float32(0.0)))
    sum_w_top3 = jnp.sum(jnp.where(active_pol, w_pol * top3_row, jnp.float32(0.0)))
    sum_w_ent = jnp.sum(jnp.where(active_pol, w_pol * ent_row, jnp.float32(0.0)))
    sum_w_pol = jnp.sum(w_pol)

    l_pol = sum_w_ce_smooth * inv_pol_w
    total_loss = l_pol

    # B1_CD1 belief auxiliary loss
    l_b1 = jnp.float32(0.0)
    if bc_cfg.need_b1 and (mb.b1_target_u8 is not None) and (out.b1_logits is not None):
        b1_raw = _decode_b1_target_4x37(mb.b1_target_u8)
        b1_tgt = jnp.where(aux_valid[:, None, None], b1_raw, jnp.float32(0.0))
        b1_row = jnp.sum(b1_tgt, axis=-1)
        b1_col = jnp.sum(b1_tgt, axis=-2)
        b1_row_act = aux_valid & (jnp.sum(b1_row, axis=-1) > 0.0)
        micro_b1_n = jnp.sum(b1_row_act.astype(jnp.float32))
        l_b1_micro = b1_cd1_fused_kl_loss(
            out.b1_logits,
            b1_tgt,
            b1_row,
            b1_col,
            valid_mask=b1_row_act.astype(jnp.float32),
        )
        b1_scale = jnp.where(
            eff_denoms.b1_n > 0.0,
            micro_b1_n / jnp.maximum(eff_denoms.b1_n, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        l_b1 = l_b1_micro * b1_scale
        total_loss = total_loss + jnp.float32(bc_cfg.b1_weight) * l_b1

    # B2a wait & B2b danger auxiliary losses
    l_b2a = jnp.float32(0.0)
    l_b2b = jnp.float32(0.0)
    if (
        bc_cfg.need_b2
        and (mb.b2_wait_u8 is not None)
        and (mb.b2_danger_u8 is not None)
        and (out.b2_wait_logits is not None)
        and (out.b2_danger_logits is not None)
    ):
        aux_f = aux_valid.astype(jnp.float32)
        inv_b2_denom = jnp.where(
            eff_denoms.aux_n > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.aux_n * jnp.float32(102.0), jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        b2w_tgt = _decode_b2_target_3x34(mb.b2_wait_u8)
        b2d_tgt = _decode_b2_target_3x34(mb.b2_danger_u8)
        e_w = _bce_elem_with_logits(out.b2_wait_logits, b2w_tgt, pos_weight=bc_cfg.b2_pos_weight)
        e_d = _bce_elem_with_logits(out.b2_danger_logits, b2d_tgt, pos_weight=bc_cfg.b2_pos_weight)
        l_b2a = jnp.sum(e_w * aux_f[:, None, None]) * inv_b2_denom
        l_b2b = jnp.sum(e_d * aux_f[:, None, None]) * inv_b2_denom
        total_loss = (
            total_loss
            + jnp.float32(bc_cfg.b2_weight) * l_b2a
            + jnp.float32(bc_cfg.b2_weight) * l_b2b
        )

    # Optional Actor CandidateTarget auxiliary head
    l_ct = jnp.float32(0.0)
    if (
        bc_cfg.need_cand_target
        and ("cand_target.w" in actor_params)
        and (mb.kyoku_dpts_f32 is not None)
        and (mb.critic_mask_f32 is not None)
    ):
        enc_b39 = (
            unpack_games_3_3d(out.encoded, int(out.encoded.shape[0]), B)
            if int(out.encoded.shape[1]) != SEQ_LEN
            else out.encoded
        )
        b_ar = jnp.arange(B, dtype=jnp.int32)
        chosen_desc_b = mb.cand_desc_i8[b_ar, ch_safe]
        chosen_cf_b = cand_feat_bf16[b_ar, ch_safe] if cand_feat_bf16 is not None else None
        ct_logits = cand_target_head_forward(
            actor_params,
            actor_cfg,
            enc_b39,
            chosen_desc_b,
            chosen_cand_feat_bf16=chosen_cf_b,
            stop_grad_scorer=bool(bc_cfg.cand_target_stop_grad),
        )
        h_f = lax.stop_gradient(mb.kyoku_dpts_f32.astype(jnp.float32))
        t_gain = (h_f >= 1000.0).astype(jnp.float32)
        t_bigwin = (h_f >= 3900.0).astype(jnp.float32)
        t_loss = (h_f <= -2000.0).astype(jnp.float32)
        t_dpts = jnp.clip(h_f / jnp.float32(8000.0), jnp.float32(-3.0), jnp.float32(3.0))
        per_row_ct = jnp.float32(0.25) * (
            _bce_elem_with_logits(ct_logits[:, 0], t_gain)
            + _bce_elem_with_logits(ct_logits[:, 1], t_bigwin)
            + _bce_elem_with_logits(ct_logits[:, 2], t_loss)
            + _huber_loss(ct_logits[:, 3] - t_dpts, 1.0)
        )
        ct_valid = aux_valid & (mb.critic_mask_f32.astype(jnp.float32) > 0.0)
        inv_ct = jnp.where(
            eff_denoms.ct_n > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.ct_n, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        l_ct = jnp.sum(jnp.where(ct_valid, per_row_ct, jnp.float32(0.0))) * inv_ct
        total_loss = total_loss + jnp.float32(bc_cfg.cand_target_weight) * l_ct

    # Optional Actor ValueHead (off by default in BC)
    if (
        bc_cfg.actor_rank4_weight > 0.0
        and (out.rank4_logits is not None)
        and (mb.final_rank4_u8 is not None)
        and (mb.critic_mask_f32 is not None)
    ):
        rk4_i32 = mb.final_rank4_u8.astype(jnp.int32)
        act_v_valid = (
            (aux_valid & (mb.critic_mask_f32.astype(jnp.float32) > 0.0))[:, None]
            & (rk4_i32 >= 0)
            & (rk4_i32 < 4)
        )
        rk4_oh = jax.nn.one_hot(jnp.clip(rk4_i32, 0, 3), 4, dtype=jnp.float32)
        log_pv = jax.nn.log_softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        v_ce_b4 = -jnp.sum(rk4_oh * log_pv, axis=-1)
        inv_av = jnp.where(
            eff_denoms.actor_v_seat_n > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.actor_v_seat_n, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        l_av = jnp.sum(jnp.where(act_v_valid, v_ce_b4, jnp.float32(0.0))) * inv_av
        total_loss = total_loss + jnp.float32(bc_cfg.actor_rank4_weight) * l_av

    if (
        bc_cfg.actor_hlgauss_weight > 0.0
        and (out.hlgauss_logits is not None)
        and (mb.kyoku_dpts_f32 is not None)
        and (mb.critic_mask_f32 is not None)
    ):
        crit_w = jnp.maximum(mb.critic_mask_f32.astype(jnp.float32), jnp.float32(0.0))
        ah_valid = aux_valid & (crit_w > 0.0)
        p_hlg = hlgauss_target_probs(mb.kyoku_dpts_f32)
        log_ph = jax.nn.log_softmax(out.hlgauss_logits.astype(jnp.float32), axis=-1)
        hlg_b = -jnp.sum(p_hlg * log_ph, axis=-1)
        inv_ah = jnp.where(
            eff_denoms.actor_hlg_w > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.actor_hlg_w, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        l_ah = jnp.sum(jnp.where(ah_valid, crit_w * hlg_b, jnp.float32(0.0))) * inv_ah
        total_loss = total_loss + jnp.float32(bc_cfg.actor_hlgauss_weight) * l_ah

    aux = {
        "actor_loss": total_loss,
        "sum_w_ce_hard": sum_w_ce_hard,
        "sum_w_ce_smooth": sum_w_ce_smooth,
        "sum_w_top1": sum_w_top1,
        "sum_w_top3": sum_w_top3,
        "sum_w_ent": sum_w_ent,
        "sum_w_pol": sum_w_pol,
        "l_b1": l_b1,
        "l_b2": jnp.float32(0.5) * (l_b2a + l_b2b),
        "l_cand_target": l_ct,
    }
    return total_loss, aux


def privq_bc_microbatch_loss(
    privq_params: ParamsDict,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    mb: BcBatch | BcPrivqDeviceBatch,
    u4: jax.Array,
    denoms: BcGlobalDenoms | None = None,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute exact masked PrivQCritic BC loss (chosen Q_rk4/Q_mse + V_rk4 + HL-Gauss) with Pure-V Skip."""
    B = int(mb.tok_pub_u16.shape[0])
    eff_denoms = compute_privq_denoms(mb) if denoms is None else denoms

    tok_pub_bf16 = _as_bf16_u16(mb.tok_pub_u16)
    priv_extra_bf16 = _as_bf16_opt(mb.priv_extra_u16)
    tok_ext_bf16 = _as_bf16_opt(mb.tok_ext_u16) if privq_cfg.has_tok_ext else None
    cand_feat_bf16 = _as_bf16_opt(mb.cand_feat_u16) if privq_cfg.has_cand_feat else None
    ev_u32 = mb.events_u32 if privq_cfg.enable_event_gru else None
    ev_lens = mb.event_lens_i32 if privq_cfg.enable_event_gru else None

    ch_i32 = mb.chosen_idx_i32.astype(jnp.int32)
    ch_in_bounds = (ch_i32 >= 0) & (ch_i32 < K_MAX)
    ch_safe = jnp.clip(ch_i32, 0, K_MAX - 1)
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    ch_is_legal = jnp.any((mb.cand_mask_u8 != 0) & (slot_k == ch_safe[:, None]), axis=-1)

    pure_v = bc_cfg.pure_v_mode
    if pure_v:
        chosen_desc_b = None
        chosen_cf_b = None
    else:
        b_ar = jnp.arange(B, dtype=jnp.int32)
        chosen_desc_b = mb.cand_desc_i8[b_ar, ch_safe]
        chosen_cf_b = None if cand_feat_bf16 is None else cand_feat_bf16[b_ar, ch_safe]

    out = forward_model(
        privq_params,
        privq_cfg,
        tok_pub_bf16,
        tokens_priv_extra_bf16=priv_extra_bf16,
        tokens_ext_bf16=tok_ext_bf16,
        events_u32=ev_u32,
        event_lens=ev_lens,
        chosen_desc_i8=chosen_desc_b,
        chosen_cand_feat_bf16=chosen_cf_b,
        u4=u4,
        skip_value_head=not bc_cfg.need_critic_value_head,
        skip_belief_heads=True,
        skip_q_pub_head=True,
        fix_qmse_jacobian=True,
        kernel_ops=kernel_ops,
    )

    assert mb.critic_mask_f32 is not None and mb.final_rank4_u8 is not None
    crit_w = jnp.maximum(mb.critic_mask_f32.astype(jnp.float32), jnp.float32(0.0))
    crit_valid = crit_w > 0.0
    rk4_i32 = mb.final_rank4_u8.astype(jnp.int32)
    rk4_in_range = (rk4_i32 >= 0) & (rk4_i32 < 4)
    rk4_safe = jnp.clip(rk4_i32, 0, 3)
    rk4_oh = jax.nn.one_hot(rk4_safe, 4, dtype=jnp.float32)  # [B, 4, 4]

    total_loss = jnp.float32(0.0)
    l_q_ce = jnp.float32(0.0)
    l_q_mse = jnp.float32(0.0)
    sum_w_q_ce = jnp.float32(0.0)
    sum_w_q_mse = jnp.float32(0.0)
    sum_w_q = jnp.float32(0.0)

    if not pure_v:
        assert out.q_rank4_logits is not None and out.action_logits is not None
        q_valid = crit_valid & ch_in_bounds & ch_is_legal & rk4_in_range[:, 0]
        q_w = jnp.where(q_valid, crit_w, jnp.float32(0.0))
        inv_q_w = jnp.where(
            eff_denoms.q_w > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.q_w, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        log_pq = jax.nn.log_softmax(out.q_rank4_logits.astype(jnp.float32), axis=-1)
        q_ce_b = -jnp.sum(rk4_oh[:, 0, :] * log_pq, axis=-1)
        sum_w_q_ce = jnp.sum(jnp.where(q_valid, q_w * q_ce_b, jnp.float32(0.0)))
        l_q_ce = sum_w_q_ce * inv_q_w

        u4_f = u4.astype(jnp.float32)
        u_tgt = u4_f[rk4_safe[:, 0]]
        q_u = out.action_logits.astype(jnp.float32)
        err = q_u - u_tgt
        q_huber = float(bc_cfg.q_huber_delta)
        q_err_b = _huber_loss(err, q_huber) if q_huber > 0.0 else (jnp.float32(0.5) * err * err)
        sum_w_q_mse = jnp.sum(jnp.where(q_valid, q_w * q_err_b, jnp.float32(0.0)))
        l_q_mse = sum_w_q_mse * inv_q_w
        sum_w_q = jnp.sum(q_w)

        if bc_cfg.q_rk4_weight > 0.0:
            total_loss = total_loss + jnp.float32(bc_cfg.q_rk4_weight) * l_q_ce
        if bc_cfg.q_mse_weight > 0.0:
            total_loss = total_loss + jnp.float32(bc_cfg.q_mse_weight) * l_q_mse

    l_v_ce = jnp.float32(0.0)
    sum_w_v_ce = jnp.float32(0.0)
    sum_w_v_seat = jnp.float32(0.0)
    if bc_cfg.critic_rank4_weight > 0.0 and (out.rank4_logits is not None):
        v_valid = crit_valid[:, None] & rk4_in_range
        v_w = jnp.where(v_valid, crit_w[:, None], jnp.float32(0.0))
        inv_v_w = jnp.where(
            eff_denoms.v_seat_w > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.v_seat_w, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        sum_w_v_seat = jnp.sum(v_w)
        if privq_cfg.uses_critic_perm24 and (out.perm24_logits is not None):
            rk4_tgt_masked = jnp.where(v_valid[..., None], rk4_oh, jnp.float32(0.0))
            l_v_ce_micro = critic_perm24_ce_loss(
                out.rank4_logits,
                out.perm24_logits,
                rk4_tgt_masked,
            )
            sum_w_v_ce = l_v_ce_micro * sum_w_v_seat
            l_v_ce = sum_w_v_ce * inv_v_w
        elif privq_cfg.uses_critic_assign4x4 and (out.assign4x4_logits is not None):
            rk4_tgt_masked = jnp.where(v_valid[..., None], rk4_oh, jnp.float32(0.0))
            l_v_ce_micro = critic_assign4x4_ce_loss(
                out.assign4x4_logits,
                rk4_tgt_masked,
            )
            sum_w_v_ce = l_v_ce_micro * sum_w_v_seat
            l_v_ce = sum_w_v_ce * inv_v_w
        else:
            log_pv = jax.nn.log_softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
            v_ce_b4 = -jnp.sum(rk4_oh * log_pv, axis=-1)
            sum_w_v_ce = jnp.sum(jnp.where(v_valid, v_w * v_ce_b4, jnp.float32(0.0)))
            l_v_ce = sum_w_v_ce * inv_v_w
        total_loss = total_loss + jnp.float32(bc_cfg.critic_rank4_weight) * l_v_ce

    l_v_hlg = jnp.float32(0.0)
    sum_w_hlg = jnp.float32(0.0)
    sum_hlg_w = jnp.float32(0.0)
    if (
        bc_cfg.critic_hlgauss_weight > 0.0
        and (out.hlgauss_logits is not None)
        and (mb.kyoku_dpts_f32 is not None)
    ):
        p_hlg = hlgauss_target_probs(mb.kyoku_dpts_f32)
        log_ph = jax.nn.log_softmax(out.hlgauss_logits.astype(jnp.float32), axis=-1)
        hlg_b = -jnp.sum(p_hlg * log_ph, axis=-1)
        inv_hlg_w = jnp.where(
            eff_denoms.hlg_w > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.hlg_w, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        sum_w_hlg = jnp.sum(jnp.where(crit_valid, crit_w * hlg_b, jnp.float32(0.0)))
        sum_hlg_w = jnp.sum(jnp.where(crit_valid, crit_w, jnp.float32(0.0)))
        l_v_hlg = sum_w_hlg * inv_hlg_w
        total_loss = total_loss + jnp.float32(bc_cfg.critic_hlgauss_weight) * l_v_hlg

    aux = {
        "critic_loss": total_loss,
        "sum_w_q_ce": sum_w_q_ce,
        "sum_w_q_mse": sum_w_q_mse,
        "sum_w_q": sum_w_q,
        "sum_w_v_ce": sum_w_v_ce,
        "sum_w_v_seat": sum_w_v_seat,
        "sum_w_hlg": sum_w_hlg,
        "sum_hlg_w": sum_hlg_w,
    }
    return total_loss, aux


def _reshape_batch_ga(batch: BcBatch, grad_accum: int, batch_size: int) -> BcBatch:
    """Reshape `[grad_accum * B_micro, ...]` device batch to `[grad_accum, B_micro, ...]` on TPU."""

    def _r(x: jax.Array | None) -> jax.Array | None:
        if x is None:
            return None
        return x.reshape((grad_accum, batch_size, *x.shape[1:]))

    return BcBatch(*(_r(field) for field in batch))


def _can_hoist_bb(cfg: V72ModelConfig, kops: dict[str, Any]) -> bool:
    bb_vert_op = kops.get("backbone_vert_train") or kops.get("backbone_vert_fn")
    return bool(
        bb_vert_op is not None
        and hasattr(bb_vert_op, "stack_weights")
        and hasattr(bb_vert_op, "unstack_dweights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )


def _stack_bb(params: ParamsDict, cfg: V72ModelConfig, kops: dict[str, Any]) -> Any:
    bb_vert_op = kops.get("backbone_vert_train") or kops.get("backbone_vert_fn")
    assert bb_vert_op is not None
    if _fn_accepts_kwarg(bb_vert_op.stack_weights, "cfg"):
        return bb_vert_op.stack_weights(params, cfg=cfg)
    return bb_vert_op.stack_weights(params)


def _unstack_bb(dw_stacked: Any, cfg: V72ModelConfig, kops: dict[str, Any]) -> ParamsDict:
    bb_vert_op = kops.get("backbone_vert_train") or kops.get("backbone_vert_fn")
    assert bb_vert_op is not None
    if _fn_accepts_kwarg(bb_vert_op.unstack_dweights, "cfg"):
        return bb_vert_op.unstack_dweights(dw_stacked, cfg=cfg)
    return bb_vert_op.unstack_dweights(dw_stacked)


def accumulate_bc_grads_scan(
    actor_params: ParamsDict,
    privq_params: ParamsDict | None,
    batch_flat: BcBatch,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig | None,
    bc_cfg: BcTrainConfig,
    u4: jax.Array,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[ParamsDict, ParamsDict | None, dict[str, jax.Array]]:
    """Accumulate exact FP32 gradients across `grad_accum` microbatches via `jax.lax.scan`.

    Hoists vertical-VMEM backbone weight stacking/unstacking ONCE outside `lax.scan` on TPU
    so `grad_accum` microsteps incur zero repeated weight transposes or graph-bias expands.
    """
    kops = kernel_ops or {}
    ga = int(bc_cfg.grad_accum)
    b_micro = int(bc_cfg.batch_size)
    batch_ga = _reshape_batch_ga(batch_flat, ga, b_micro)
    denoms = compute_global_denoms(batch_ga, bc_cfg)

    hoist_a = _can_hoist_bb(actor_cfg, kops)
    actor_bb_keys = frozenset(_backbone_s01_keys(actor_cfg)) if hoist_a else frozenset()
    if hoist_a:
        sw_a = _stack_bb(actor_params, actor_cfg, kops)
        nbb_a = {k: v for k, v in actor_params.items() if k not in actor_bb_keys}
        a_init: Any = (
            jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), sw_a),
            jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), nbb_a),
        )
    else:
        sw_a = None
        nbb_a = None
        a_init = jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), actor_params)

    run_q = bool(bc_cfg.train_privq and privq_params is not None and privq_cfg is not None)
    hoist_q = bool(run_q and privq_cfg is not None and _can_hoist_bb(privq_cfg, kops))
    privq_bb_keys = (
        frozenset(_backbone_s01_keys(privq_cfg))
        if (hoist_q and privq_cfg is not None)
        else frozenset()
    )
    if run_q:
        assert privq_params is not None and privq_cfg is not None
        if hoist_q:
            sw_q = _stack_bb(privq_params, privq_cfg, kops)
            nbb_q = {k: v for k, v in privq_params.items() if k not in privq_bb_keys}
            q_init: Any = (
                jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), sw_q),
                jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), nbb_q),
            )
        else:
            sw_q = None
            nbb_q = None
            q_init = jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), privq_params)
    else:
        sw_q = None
        nbb_q = None
        q_init = None

    def _scan_body(carry: tuple[Any, Any], mb: BcBatch) -> tuple[tuple[Any, Any], dict[str, Any]]:
        g_a_acc, g_q_acc = carry
        if hoist_a:
            assert nbb_a is not None

            def _a_loss_hoisted(
                sw_arg: Any, nbb_arg: ParamsDict
            ) -> tuple[jax.Array, dict[str, jax.Array]]:
                return actor_bc_microbatch_loss(
                    {**nbb_arg, "_stacked_backbone_w": sw_arg},
                    actor_cfg,
                    bc_cfg,
                    mb,
                    denoms,
                    kernel_ops=kops,
                )

            (_, a_aux), (g_sw_a, g_nbb_a) = jax.value_and_grad(
                _a_loss_hoisted, argnums=(0, 1), has_aux=True
            )(sw_a, nbb_a)
            g_a_new: Any = (
                jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_a_acc[0], g_sw_a),
                jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_a_acc[1], g_nbb_a),
            )
        else:
            (_, a_aux), g_a = jax.value_and_grad(
                lambda p: actor_bc_microbatch_loss(
                    p, actor_cfg, bc_cfg, mb, denoms, kernel_ops=kops
                ),
                has_aux=True,
            )(actor_params)
            g_a_new = jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_a_acc, g_a)

        if run_q:
            assert privq_params is not None and privq_cfg is not None
            if hoist_q:
                assert nbb_q is not None

                def _q_loss_hoisted(
                    sw_arg: Any, nbb_arg: ParamsDict
                ) -> tuple[jax.Array, dict[str, jax.Array]]:
                    return privq_bc_microbatch_loss(
                        {**nbb_arg, "_stacked_backbone_w": sw_arg},
                        privq_cfg,
                        bc_cfg,
                        mb,
                        u4,
                        denoms,
                        kernel_ops=kops,
                    )

                (_, q_aux), (g_sw_q, g_nbb_q) = jax.value_and_grad(
                    _q_loss_hoisted, argnums=(0, 1), has_aux=True
                )(sw_q, nbb_q)
                g_q_new: Any = (
                    jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_q_acc[0], g_sw_q),
                    jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_q_acc[1], g_nbb_q),
                )
            else:
                (_, q_aux), g_q = jax.value_and_grad(
                    lambda p: privq_bc_microbatch_loss(
                        p, privq_cfg, bc_cfg, mb, u4, denoms, kernel_ops=kops
                    ),
                    has_aux=True,
                )(privq_params)
                g_q_new = jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_q_acc, g_q)
            step_aux = {**a_aux, **q_aux}
        else:
            g_q_new = None
            step_aux = a_aux

        return (g_a_new, g_q_new), step_aux

    (g_a_final, g_q_final), aux_stack = lax.scan(_scan_body, (a_init, q_init), batch_ga)

    if hoist_a:
        g_bb_a = _unstack_bb(g_a_final[0], actor_cfg, kops)
        if len(g_bb_a) != len(actor_bb_keys):
            g_bb_a = {k: g_bb_a[k] for k in actor_bb_keys}
        g_actor: ParamsDict = {**g_a_final[1], **g_bb_a}
    else:
        g_actor = g_a_final

    g_privq: ParamsDict | None
    if run_q:
        assert privq_cfg is not None
        if hoist_q:
            g_bb_q = _unstack_bb(g_q_final[0], privq_cfg, kops)
            if len(g_bb_q) != len(privq_bb_keys):
                g_bb_q = {k: g_bb_q[k] for k in privq_bb_keys}
            g_privq = {**g_q_final[1], **g_bb_q}
        else:
            g_privq = g_q_final
    else:
        g_privq = None

    # Aggregate exact global metrics from per-microbatch sums
    pol_w_tot = jnp.sum(aux_stack["sum_w_pol"])
    inv_pol_w = jnp.where(
        pol_w_tot > 0.0,
        jnp.float32(1.0) / jnp.maximum(pol_w_tot, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )
    metrics: dict[str, jax.Array] = {
        "actor_loss": jnp.sum(aux_stack["actor_loss"]),
        "ce": jnp.sum(aux_stack["sum_w_ce_hard"]) * inv_pol_w,
        "smooth_ce": jnp.sum(aux_stack["sum_w_ce_smooth"]) * inv_pol_w,
        "top1": jnp.sum(aux_stack["sum_w_top1"]) * inv_pol_w,
        "top3": jnp.sum(aux_stack["sum_w_top3"]) * inv_pol_w,
        "ent": jnp.sum(aux_stack["sum_w_ent"]) * inv_pol_w,
        "b1": jnp.sum(aux_stack["l_b1"]),
        "b2": jnp.sum(aux_stack["l_b2"]),
        "cand_target": jnp.sum(aux_stack["l_cand_target"]),
        "pol_w_sum": pol_w_tot,
    }
    if run_q:
        q_w_tot = jnp.sum(aux_stack["sum_w_q"])
        inv_q_w = jnp.where(
            q_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(q_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        v_w_tot = jnp.sum(aux_stack["sum_w_v_seat"])
        inv_v_w = jnp.where(
            v_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(v_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        hlg_w_tot = jnp.sum(aux_stack["sum_hlg_w"])
        inv_hlg_w = jnp.where(
            hlg_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(hlg_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        metrics["critic_loss"] = jnp.sum(aux_stack["critic_loss"])
        metrics["q_ce"] = jnp.sum(aux_stack["sum_w_q_ce"]) * inv_q_w
        metrics["q_mse"] = jnp.sum(aux_stack["sum_w_q_mse"]) * inv_q_w
        metrics["v_ce"] = jnp.sum(aux_stack["sum_w_v_ce"]) * inv_v_w
        metrics["v_hlg"] = jnp.sum(aux_stack["sum_w_hlg"]) * inv_hlg_w
        metrics["crit_w_sum"] = v_w_tot
    else:
        metrics["critic_loss"] = jnp.float32(0.0)
        metrics["q_ce"] = jnp.float32(0.0)
        metrics["q_mse"] = jnp.float32(0.0)
        metrics["v_ce"] = jnp.float32(0.0)
        metrics["v_hlg"] = jnp.float32(0.0)
        metrics["crit_w_sum"] = jnp.float32(0.0)

    return g_actor, g_privq, metrics


def _ema_beta_bias_corrected(beta_cap: jax.Array, step_i32: jax.Array) -> jax.Array:
    """Compute cold-start bias-corrected EMA decay `min(beta_cap, (step + 1) / (step + 10))`."""
    step_f = step_i32.astype(jnp.float32)
    return jnp.minimum(beta_cap, (step_f + jnp.float32(1.0)) / (step_f + jnp.float32(10.0)))


def _update_ema_safe(
    ema_p: ParamsDict, new_p: ParamsDict, beta: jax.Array, nonfinite: jax.Array
) -> ParamsDict:
    one_m = jnp.float32(1.0) - beta
    return jax.tree.map(
        lambda e, m: jnp.where(nonfinite, e, beta * e + one_m * m),
        ema_p,
        new_p,
    )


def make_bc_train_step_fn(
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig | None,
    bc_cfg: BcTrainConfig,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> Any:
    """Build single fused `@jax.jit(donate_argnums=(0,))` scan + optimizer + EMA BC step."""
    u4 = jnp.asarray(payoff_vector(bc_cfg.utility_mode, bc_cfg.uma_lambda), dtype=jnp.float32)
    rl_actor = build_rl_opt_config(bc_cfg, is_privq=False)
    rl_privq = build_rl_opt_config(bc_cfg, is_privq=True)
    ema_a_beta = jnp.float32(bc_cfg.ema_beta)
    ema_q_beta = jnp.float32(bc_cfg.privq_ema_beta)

    @jax.jit(donate_argnums=(0,))
    def _train_step(
        state: BcTrainState,
        batch: BcBatch,
        actor_lr: jax.Array | np.floating[Any],
        critic_lr: jax.Array | np.floating[Any],
    ) -> tuple[BcTrainState, dict[str, jax.Array]]:
        g_actor, g_privq, metrics = accumulate_bc_grads_scan(
            state.actor_params,
            state.privq_params,
            batch,
            actor_cfg,
            privq_cfg,
            bc_cfg,
            u4,
            kernel_ops=kernel_ops,
        )

        new_ap, new_aopt, a_om = optimizer_step(
            state.actor_params,
            g_actor,
            state.actor_opt,
            actor_cfg,
            lr=jnp.asarray(actor_lr, dtype=jnp.float32),
            region_b_wd=float(bc_cfg.adam_wd),
            rl_cfg=rl_actor,
            muon_wd=float(bc_cfg.muon_wd),
        )
        a_beta_eff = _ema_beta_bias_corrected(ema_a_beta, new_aopt.step)
        new_aema = _update_ema_safe(state.actor_ema, new_ap, a_beta_eff, a_om.nonfinite)
        metrics["actor_gn"] = a_om.grad_norm_total
        metrics["actor_nf"] = a_om.nonfinite.astype(jnp.float32)

        if (
            bc_cfg.train_privq
            and privq_cfg is not None
            and state.privq_params is not None
            and state.privq_ema is not None
            and state.privq_opt is not None
            and g_privq is not None
        ):
            new_qp, new_qopt, q_om = optimizer_step(
                state.privq_params,
                g_privq,
                state.privq_opt,
                privq_cfg,
                lr=jnp.asarray(critic_lr, dtype=jnp.float32),
                region_b_wd=float(bc_cfg.critic_wd),
                rl_cfg=rl_privq,
                muon_wd=float(bc_cfg.critic_muon_wd),
            )
            q_beta_eff = _ema_beta_bias_corrected(ema_q_beta, new_qopt.step)
            new_qema = _update_ema_safe(state.privq_ema, new_qp, q_beta_eff, q_om.nonfinite)
            metrics["critic_gn"] = q_om.grad_norm_total
            metrics["critic_nf"] = q_om.nonfinite.astype(jnp.float32)
        else:
            new_qp = state.privq_params
            new_qema = state.privq_ema
            new_qopt = state.privq_opt
            metrics["critic_gn"] = jnp.float32(0.0)
            metrics["critic_nf"] = jnp.float32(0.0)

        new_state = BcTrainState(
            actor_params=new_ap,
            actor_ema=new_aema,
            actor_opt=new_aopt,
            privq_params=new_qp,
            privq_ema=new_qema,
            privq_opt=new_qopt,
        )
        return new_state, metrics

    return _train_step


def make_bc_privq_step_fn(
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> Any:
    """Build standalone fused `@jax.jit(donate_argnums=(0,))` dense compacted PrivQ BC step."""
    kops = kernel_ops or {}
    u4 = jnp.asarray(payoff_vector(bc_cfg.utility_mode, bc_cfg.uma_lambda), dtype=jnp.float32)
    rl_privq = build_rl_opt_config(bc_cfg, is_privq=True)
    ema_q_beta = jnp.float32(bc_cfg.privq_ema_beta)
    hoist_q = _can_hoist_bb(privq_cfg, kops)
    privq_bb_keys = frozenset(_backbone_s01_keys(privq_cfg)) if hoist_q else frozenset()

    @jax.jit(donate_argnums=(0,))
    def _privq_step(
        pq_state: BcPrivqTrainState,
        pq_batch: BcPrivqDeviceBatch,
        critic_lr: jax.Array | np.floating[Any],
    ) -> tuple[BcPrivqTrainState, dict[str, jax.Array]]:
        denoms = compute_privq_denoms(pq_batch)
        if hoist_q:
            sw_q = _stack_bb(pq_state.privq_params, privq_cfg, kops)
            nbb_q = {k: v for k, v in pq_state.privq_params.items() if k not in privq_bb_keys}

            def _q_loss_hoisted(
                sw_arg: Any, nbb_arg: ParamsDict
            ) -> tuple[jax.Array, dict[str, jax.Array]]:
                return privq_bc_microbatch_loss(
                    {**nbb_arg, "_stacked_backbone_w": sw_arg},
                    privq_cfg,
                    bc_cfg,
                    pq_batch,
                    u4,
                    denoms,
                    kernel_ops=kops,
                )

            (_, q_aux), (g_sw_q, g_nbb_q) = jax.value_and_grad(
                _q_loss_hoisted, argnums=(0, 1), has_aux=True
            )(sw_q, nbb_q)
            g_bb_q = _unstack_bb(
                jax.tree.map(lambda g: g.astype(jnp.float32), g_sw_q),
                privq_cfg,
                kops,
            )
            if len(g_bb_q) != len(privq_bb_keys):
                g_bb_q = {k: g_bb_q[k] for k in privq_bb_keys}
            g_privq: ParamsDict = {
                **jax.tree.map(lambda g: g.astype(jnp.float32), g_nbb_q),
                **g_bb_q,
            }
        else:
            (_, q_aux), g_raw = jax.value_and_grad(
                lambda p: privq_bc_microbatch_loss(
                    p, privq_cfg, bc_cfg, pq_batch, u4, denoms, kernel_ops=kops
                ),
                has_aux=True,
            )(pq_state.privq_params)
            g_privq = jax.tree.map(lambda g: g.astype(jnp.float32), g_raw)

        new_qp, new_qopt, q_om = optimizer_step(
            pq_state.privq_params,
            g_privq,
            pq_state.privq_opt,
            privq_cfg,
            lr=jnp.asarray(critic_lr, dtype=jnp.float32),
            region_b_wd=float(bc_cfg.critic_wd),
            rl_cfg=rl_privq,
            muon_wd=float(bc_cfg.critic_muon_wd),
        )
        new_step = jnp.where(q_om.nonfinite, pq_state.step, pq_state.step + jnp.int32(1))
        pq_beta_eff = _ema_beta_bias_corrected(ema_q_beta, new_step)
        new_qema = _update_ema_safe(pq_state.privq_ema, new_qp, pq_beta_eff, q_om.nonfinite)

        q_w_tot = q_aux["sum_w_q"]
        inv_q_w = jnp.where(
            q_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(q_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        v_w_tot = q_aux["sum_w_v_seat"]
        inv_v_w = jnp.where(
            v_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(v_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        hlg_w_tot = q_aux["sum_hlg_w"]
        inv_hlg_w = jnp.where(
            hlg_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(hlg_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        metrics: dict[str, jax.Array] = {
            "critic_loss": q_aux["critic_loss"],
            "q_ce": q_aux["sum_w_q_ce"] * inv_q_w,
            "q_mse": q_aux["sum_w_q_mse"] * inv_q_w,
            "v_ce": q_aux["sum_w_v_ce"] * inv_v_w,
            "v_hlg": q_aux["sum_w_hlg"] * inv_hlg_w,
            "crit_w_sum": v_w_tot,
            "critic_gn": q_om.grad_norm_total,
            "critic_nf": q_om.nonfinite.astype(jnp.float32),
        }
        new_pq_state = BcPrivqTrainState(
            step=new_step,
            privq_params=new_qp,
            privq_ema=new_qema,
            privq_opt=new_qopt,
        )
        return new_pq_state, metrics

    return _privq_step


def make_bc_eval_step_fn(
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig | None,
    bc_cfg: BcTrainConfig,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> Any:
    """Build fused `@jax.jit` validation step evaluating `actor_ema` + optional `privq_ema`."""
    kops = kernel_ops or {}
    u4 = jnp.asarray(payoff_vector(bc_cfg.utility_mode, bc_cfg.uma_lambda), dtype=jnp.float32)
    ga = int(bc_cfg.grad_accum)
    b_micro = int(bc_cfg.batch_size)
    rollout_mega = kops.get("rollout_mega_6l")
    can_pack_a = bool(
        rollout_mega is not None
        and hasattr(rollout_mega, "pack_weights")
        and supports_vertical_vmem_backbone(actor_cfg)
        and actor_cfg.enable_graph_bias
    )
    can_pack_q = bool(
        bc_cfg.train_privq
        and privq_cfg is not None
        and rollout_mega is not None
        and hasattr(rollout_mega, "pack_weights")
        and supports_vertical_vmem_backbone(privq_cfg)
        and privq_cfg.enable_graph_bias
    )
    eval_bc_cfg = dataclasses.replace(
        bc_cfg,
        label_smoothing=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        cand_target_weight=0.0,
        actor_rank4_weight=0.0,
        actor_hlgauss_weight=0.0,
    )

    @jax.jit
    def _eval_step(
        actor_ema: ParamsDict,
        privq_ema: ParamsDict | None,
        batch_flat: BcBatch,
    ) -> dict[str, jax.Array]:
        batch_ga = _reshape_batch_ga(batch_flat, ga, b_micro)
        denoms = compute_global_denoms(batch_ga, eval_bc_cfg)
        ap_eval = (
            {**actor_ema, "_stacked_rollout_w": rollout_mega.pack_weights(actor_ema, actor_cfg)}
            if can_pack_a
            else actor_ema
        )
        run_q = bool(bc_cfg.train_privq and privq_cfg is not None and privq_ema is not None)
        qp_eval = (
            {**privq_ema, "_stacked_rollout_w": rollout_mega.pack_weights(privq_ema, privq_cfg)}
            if (run_q and can_pack_q and privq_ema is not None and privq_cfg is not None)
            else privq_ema
        )

        def _body(_carry: None, mb: BcBatch) -> tuple[None, dict[str, jax.Array]]:
            _, a_aux = actor_bc_microbatch_loss(
                ap_eval, actor_cfg, eval_bc_cfg, mb, denoms, kernel_ops=kops
            )
            out_m: dict[str, jax.Array] = {
                "sum_w_ce_hard": a_aux["sum_w_ce_hard"],
                "sum_w_top1": a_aux["sum_w_top1"],
                "sum_w_top3": a_aux["sum_w_top3"],
                "sum_w_ent": a_aux["sum_w_ent"],
                "sum_w_pol": a_aux["sum_w_pol"],
            }
            if run_q and qp_eval is not None and privq_cfg is not None:
                _, q_aux = privq_bc_microbatch_loss(
                    qp_eval, privq_cfg, eval_bc_cfg, mb, u4, denoms, kernel_ops=kops
                )
                out_m["sum_w_q_ce"] = q_aux["sum_w_q_ce"]
                out_m["sum_w_q_mse"] = q_aux["sum_w_q_mse"]
                out_m["sum_w_q"] = q_aux["sum_w_q"]
                out_m["sum_w_v_ce"] = q_aux["sum_w_v_ce"]
                out_m["sum_w_v_seat"] = q_aux["sum_w_v_seat"]
                out_m["sum_w_hlg"] = q_aux["sum_w_hlg"]
                out_m["sum_hlg_w"] = q_aux["sum_hlg_w"]
            else:
                out_m["sum_w_q_ce"] = jnp.float32(0.0)
                out_m["sum_w_q_mse"] = jnp.float32(0.0)
                out_m["sum_w_q"] = jnp.float32(0.0)
                out_m["sum_w_v_ce"] = jnp.float32(0.0)
                out_m["sum_w_v_seat"] = jnp.float32(0.0)
                out_m["sum_w_hlg"] = jnp.float32(0.0)
                out_m["sum_hlg_w"] = jnp.float32(0.0)
            return None, out_m

        _, stack_m = lax.scan(_body, None, batch_ga)
        return {k: jnp.sum(v, axis=0) for k, v in stack_m.items()}

    return _eval_step


def host_dict_to_device_batch(
    raw: dict[str, Any],
    device: jax.Device,
    actor_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    *,
    for_eval: bool = False,
) -> BcBatch:
    """Transfer ONLY required arrays of a host batch dict to `device` (cutting H2D by ~47%)."""
    is_cpu = device.platform == "cpu"

    def _put(arr: np.ndarray | None) -> jax.Array | None:
        if arr is None:
            return None
        return jax.device_put(np.array(arr, copy=True) if is_cpu else arr, device)

    need_tok_ext = actor_cfg.has_tok_ext
    need_cand_feat = actor_cfg.has_cand_feat
    need_ev = actor_cfg.enable_event_gru
    need_priv = bc_cfg.need_priv_extra
    need_b1 = (not for_eval) and bc_cfg.need_b1
    need_b2 = (not for_eval) and bc_cfg.need_b2
    need_rk4 = bc_cfg.need_final_rank4
    need_dpts = bc_cfg.need_kyoku_dpts
    need_cmask = bc_cfg.need_critic_mask

    raw_tuple = (
        raw["tok_pub_u16"],
        raw.get("priv_extra_u16") if need_priv else None,
        raw.get("tok_ext_u16") if need_tok_ext else None,
        raw.get("cand_feat_u16") if need_cand_feat else None,
        raw.get("events_u32") if need_ev else None,
        raw.get("event_lens_i32") if need_ev else None,
        raw["cand_desc_i8"],
        raw["cand_mask_u8"],
        raw["chosen_idx_i32"],
        raw["actor_weight_f32"],
        raw.get("forced_u8"),
        raw.get("final_rank4_u8") if need_rk4 else None,
        raw.get("kyoku_dpts_f32") if need_dpts else None,
        raw.get("critic_mask_f32") if need_cmask else None,
        raw.get("b1_target_u8") if need_b1 else None,
        raw.get("b2_wait_u8") if need_b2 else None,
        raw.get("b2_danger_u8") if need_b2 else None,
    )
    if is_cpu:
        return BcBatch(*(_put(x) for x in raw_tuple))
    return BcBatch(*jax.device_put(raw_tuple, device))


def host_privq_dict_to_device_batch(
    raw: dict[str, Any],
    device: jax.Device,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
) -> BcPrivqDeviceBatch:
    """Transfer ONLY required arrays of a compacted host PrivQ batch dict to `device`."""
    is_cpu = device.platform == "cpu"

    def _put(arr: np.ndarray | None) -> jax.Array | None:
        if arr is None:
            return None
        return jax.device_put(np.array(arr, copy=True) if is_cpu else arr, device)

    need_tok_ext = privq_cfg.has_tok_ext
    need_cand_feat = privq_cfg.has_cand_feat
    need_ev = privq_cfg.enable_event_gru
    need_dpts = bc_cfg.critic_hlgauss_weight > 0.0

    raw_tuple = (
        raw["tok_pub_u16"],
        raw["priv_extra_u16"],
        raw.get("tok_ext_u16") if need_tok_ext else None,
        raw.get("cand_feat_u16") if need_cand_feat else None,
        raw.get("events_u32") if need_ev else None,
        raw.get("event_lens_i32") if need_ev else None,
        raw["cand_desc_i8"],
        raw["cand_mask_u8"],
        raw["chosen_idx_i32"],
        raw["final_rank4_u8"],
        raw.get("kyoku_dpts_f32") if need_dpts else None,
        raw["critic_mask_f32"],
    )
    if is_cpu:
        return BcPrivqDeviceBatch(*(_put(x) for x in raw_tuple))  # type: ignore[arg-type]
    return BcPrivqDeviceBatch(*jax.device_put(raw_tuple, device))  # type: ignore[arg-type]


def make_synthetic_batch_np(
    rng: np.random.Generator,
    global_batch: int,
    *,
    wire_version: int = WIRE_VERSION_V72,
    max_events: int = MAX_EVENTS_V72,
    include_forced: bool = True,
    pad_tail: int = 0,
) -> dict[str, Any]:
    """Generate a valid synthetic Mahjong BC host batch matching `BcTpuPrefetcher.pop_batch()`."""
    G = int(global_batch)
    n_valid = max(0, G - max(0, int(pad_tail)))
    # Random BF16 tokens encoded directly as uint16 via float32 upper-16 bit-shift.
    tok_f32 = rng.normal(0.0, 0.25, size=(G, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_pub_u16 = (tok_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    priv_f32 = rng.normal(0.0, 0.25, size=(G, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)
    priv_extra_u16 = (priv_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)

    tok_ext_u16: np.ndarray | None = None
    cand_feat_u16: np.ndarray | None = None
    if wire_has_tok_ext(wire_version):
        ext_f32 = rng.normal(0.0, 0.25, size=(G, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32)
        tok_ext_u16 = (ext_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    if wire_has_cand_feat(wire_version):
        cf_f32 = rng.normal(0.0, 0.25, size=(G, K_MAX, CAND_FEAT_COLS_V73)).astype(np.float32)
        cand_feat_u16 = (cf_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)

    events_u32 = np.zeros((G, max_events), dtype=np.uint32)
    event_lens_i32 = rng.integers(4, min(max_events, 48) + 1, size=(G,), dtype=np.int32)
    for b in range(n_valid):
        el = int(event_lens_i32[b])
        seats = rng.integers(0, 4, size=(el,), dtype=np.uint32)
        kinds = rng.integers(1, 9, size=(el,), dtype=np.uint32)
        tiles = rng.integers(0, 37, size=(el,), dtype=np.uint32)
        turns = rng.integers(0, 8, size=(el,), dtype=np.uint32)
        events_u32[b, :el] = seats | (kinds << 2) | (tiles << 6) | (turns << 13)

    cand_desc_i8 = np.full((G, K_MAX, 16), -1, dtype=np.int8)
    cand_mask_u8 = np.zeros((G, K_MAX), dtype=np.uint8)
    chosen_idx_i32 = np.full((G,), -1, dtype=np.int32)
    actor_weight_f32 = np.zeros((G,), dtype=np.float32)
    forced_u8 = np.zeros((G,), dtype=np.uint8)
    final_rank4_u8 = np.full((G, 4), 255, dtype=np.uint8)
    kyoku_dpts_f32 = np.zeros((G,), dtype=np.float32)
    critic_mask_f32 = np.zeros((G,), dtype=np.float32)
    b1_target_u8 = np.zeros((G, 4, 37), dtype=np.uint8)
    b2_wait_u8 = np.zeros((G, 3, 34), dtype=np.uint8)
    b2_danger_u8 = np.zeros((G, 3, 34), dtype=np.uint8)

    lcs = rng.integers(2, 15, size=(n_valid,), dtype=np.int32)
    for b in range(n_valid):
        lc = int(lcs[b])
        cand_mask_u8[b, :lc] = 1
        for k in range(lc):
            face = (b + k * 3) % 34
            cand_desc_i8[b, k, 0] = np.int8(face)
            cand_desc_i8[b, k, 1] = np.int8(1)  # discard
            cand_desc_i8[b, k, 3] = np.int8(face)
            cand_desc_i8[b, k, 7] = np.int8(face)
        chosen_idx_i32[b] = int(rng.integers(0, lc))
        actor_weight_f32[b] = float(rng.uniform(0.5, 2.0))
        final_rank4_u8[b] = rng.permutation(4).astype(np.uint8)
        kyoku_dpts_f32[b] = float(rng.normal(0.0, 4000.0))
        critic_mask_f32[b] = 1.0
        # Valid unseen tile counts across 4 zones (3 opponents + wall) x 37 tiles.
        b1_target_u8[b, 0, :13] = 1
        b1_target_u8[b, 1, 13:26] = 1
        b1_target_u8[b, 2, 26:34] = 1
        b1_target_u8[b, 2, 34:37] = 1
        b1_target_u8[b, 3, :20] = 1
        b2_wait_u8[b, 0, (b % 34)] = 1
        b2_danger_u8[b, 0, (b % 34)] = 1

    if pad_tail > 0:
        event_lens_i32[n_valid:] = 0

    out: dict[str, Any] = {
        "slot_id": 0,
        "valid_count": n_valid,
        "dropped_forced": 0,
        "mismatches": 0,
        "rust_ms": 0.0,
        "encode_ms": 0.0,
        "tok_pub_u16": tok_pub_u16,
        "priv_extra_u16": priv_extra_u16,
        "tok_ext_u16": tok_ext_u16,
        "cand_feat_u16": cand_feat_u16,
        "events_u32": events_u32,
        "event_lens_i32": event_lens_i32,
        "cand_desc_i8": cand_desc_i8,
        "cand_mask_u8": cand_mask_u8,
        "chosen_idx_i32": chosen_idx_i32,
        "actor_weight_f32": actor_weight_f32,
        "final_rank4_u8": final_rank4_u8,
        "kyoku_dpts_f32": kyoku_dpts_f32,
        "critic_mask_f32": critic_mask_f32,
        "b1_target_u8": b1_target_u8,
        "b2_wait_u8": b2_wait_u8,
        "b2_danger_u8": b2_danger_u8,
    }
    if include_forced:
        out["forced_u8"] = forced_u8
    return out


def select_privq_val_metric(
    bc_cfg: BcTrainConfig, *, val_q_ce: float, val_v_ce: float, val_q_mse: float = 0.0
) -> float:
    """Return canonical best-checkpoint selection metric for PrivQCritic.

    - Pure-V Skip (`q_rk4_weight <= 0 and q_mse_weight <= 0`): `val_v_ce`.
    - Distributional Q (`q_rk4_weight > 0`): `val_q_ce + 0.5 * val_v_ce`.
    - Scalar Q-MSE only (`q_rk4_weight <= 0 and q_mse_weight > 0`): `val_q_mse + 0.5 * val_v_ce`.
    """
    if bc_cfg.pure_v_mode:
        return float(val_v_ce)
    if bc_cfg.q_rk4_weight > 0.0:
        return float(val_q_ce) + 0.5 * float(val_v_ce)
    return float(val_q_mse) + 0.5 * float(val_v_ce)


def _split_dir_args(items: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    if not items:
        return out
    for raw in items:
        for tok in str(raw).split(","):
            s = tok.strip()
            if s:
                out.append(s)
    return out


def _parse_profile_steps(spec: str) -> tuple[int, int] | None:
    s = str(spec).strip()
    if not s:
        return None
    parts = [tok.strip() for tok in s.split(",") if tok.strip()]
    if len(parts) != 2:
        raise ValueError(f"--profile-steps expects 'start,end' (e.g. '20,26'), got {spec!r}")
    start_s, end_s = int(parts[0]), int(parts[1])
    if start_s < 1 or end_s < start_s:
        raise ValueError(f"--profile-steps requires 1 <= start <= end, got {(start_s, end_s)}")
    return (start_s, end_s)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hydra3 v7.2/v7.3/v7.4 Human BC Trainer on TPU v6e-1")

    # Data & I/O
    p.add_argument("--tables-dir", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    p.add_argument("--train-dirs", "--dirs", dest="train_dirs", nargs="+", default=None)
    p.add_argument("--val-dirs", dest="val_dirs", nargs="+", default=None)
    p.add_argument("--manifest-cache", default="")
    p.add_argument("--out-dir", default="v7/v7.2/runs/bc_tpu_v72")
    p.add_argument(
        "--no-write-exitcode",
        action="store_true",
        default=False,
        help=(
            "Skip writing <out-dir>/train.exitcode in finally: "
            "(used when an outer multi-stage wrapper owns the exit marker)."
        ),
    )
    p.add_argument("--init-actor", default="")
    p.add_argument("--init-privq", default="")
    p.add_argument(
        "--init-privq-from-actor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm-start PrivQ from --init-actor when --init-privq is omitted.",
    )

    # Architecture
    p.add_argument("--preset", "--arch", dest="preset", default="5m_clean", choices=sorted(PRESETS))
    p.add_argument("--critic-preset", "--critic-arch", dest="critic_preset", default="auto")
    p.add_argument("--wire-version", type=int, default=None, choices=(6, 7, 8))
    p.add_argument("--max-events", type=int, default=0, help="0=auto (72 v6/v8, 96 v7)")
    p.add_argument("--s3-equiv", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--directed-graph-bias", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--cand-direct", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--critic-perm24",
        action="store_true",
        default=False,
        help="Replace PrivQ ValueHead rank4 [16, W] with standalone 24-perm Birkhoff head [24, W].",
    )
    p.add_argument(
        "--critic-assign4x4",
        action="store_true",
        default=False,
        help=(
            "Use 4x4 assignment-family permanent PrivQ ValueHead over critic.{w,b}_rank4 "
            "(Lean 4 Thm 90)."
        ),
    )
    p.add_argument(
        "--retro-event-pool",
        action="store_true",
        default=False,
        help="Enable Breakthrough #4 Retrospective Event Pooling on Event-GRU tile tokens 0..33.",
    )
    p.add_argument(
        "--retro-event-residual",
        action="store_true",
        default=False,
        help=(
            "Enable residual retro_alpha + right-censoring w_censor Event-GRU pooling "
            "(Report #5 §7.1-7.2)."
        ),
    )
    p.add_argument(
        "--readout-mode",
        default=READOUT_MODE_EDIT,
        choices=(READOUT_MODE_EDIT, READOUT_MODE_PER_TILE),
        help="Actor action readout head: 'edit_scorer' (default) or 'per_tile' (Mikiri shared readout).",
    )
    p.add_argument(
        "--readout-tile-slots",
        type=int,
        default=20,
        choices=(16, 20),
        help="Per-tile readout slot count K_tile when --readout-mode=per_tile (16 or 20).",
    )
    p.add_argument(
        "--augment-mode",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help="0=Off, 1=MpOnly 2x, 2=Ryuuiisou-guarded S3 6x",
    )
    p.add_argument("--privq-factorization-a", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--backend", default="tier2", choices=("tier2", "tier15", "xla"))
    p.add_argument("--scoped-vmem-kib", type=int, default=_DEFAULT_SCOPED_VMEM_KIB)

    # Batch, Prefetcher & Schedule
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument(
        "--privq-batch-size",
        type=int,
        default=2048,
        help=(
            "Dense compacted PrivQ batch size when train_privq and critic_subsample_kyoku are "
            "enabled (<=0 falls back to legacy inline mode)."
        ),
    )
    p.add_argument(
        "--drop-forced",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop forced (lc <= 1) zero-gradient rows in training prefetcher (never in val).",
    )
    p.add_argument(
        "--sched-total-steps",
        type=int,
        default=0,
        help="Explicit WSD schedule total steps override (0=auto from --max-steps or corpus).",
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--val-max-decisions", type=int, default=262144)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--reservoir-decisions", type=int, default=2097152)
    p.add_argument("--chunk-decisions", type=int, default=65536)
    p.add_argument(
        "--rust-workers",
        type=int,
        default=6,
        help="Rust replay worker threads (default 6; <=0 auto-tunes reserving 6 vCPUs for PJRT + main).",
    )
    p.add_argument(
        "--encode-workers",
        type=int,
        default=10,
        help="C++ feature encode worker threads (default 10; <=0 auto-tunes reserving 6 vCPUs for PJRT + main).",
    )
    p.add_argument("--tenhou-00a9-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--critic-subsample-kyoku", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=742026)

    # Optimizer & LR
    p.add_argument("--opt-mode", default="adamw", choices=("adamw", "muon", "pion"))
    p.add_argument("--actor-lr", type=float, default=3.0e-4)
    p.add_argument("--critic-lr", type=float, default=3.0e-4)
    p.add_argument("--lr-min-ratio", type=float, default=0.10)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--wsd-stable-frac", type=float, default=0.80)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.95)
    p.add_argument("--adam-wd", type=float, default=0.01)
    p.add_argument("--muon-lr-ratio", type=float, default=2.0)
    p.add_argument("--muon-wd", type=float, default=0.01)
    p.add_argument("--muon-beta1", type=float, default=0.95)
    p.add_argument("--muon-bf16-ns", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--critic-wd", type=float, default=0.02)
    p.add_argument("--critic-muon-wd", type=float, default=0.02)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--event-gru-dw-lr-mult", type=float, default=1.0)
    p.add_argument("--ema-beta", type=float, default=0.995)
    p.add_argument("--privq-ema-beta", type=float, default=0.99)

    # Losses
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--b1-weight", type=float, default=0.0)
    p.add_argument("--b2-weight", type=float, default=0.0)
    p.add_argument("--b2-pos-weight", type=float, default=4.0)
    p.add_argument("--cand-target-weight", type=float, default=0.0)
    p.add_argument("--cand-target-stop-grad", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--actor-rank4-weight", type=float, default=0.0)
    p.add_argument("--actor-hlgauss-weight", type=float, default=0.0)

    p.add_argument("--train-privq", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--q-rk4-weight", type=float, default=1.0)
    p.add_argument("--q-mse-weight", type=float, default=0.50)
    p.add_argument("--q-huber-delta", type=float, default=0.0)
    p.add_argument("--critic-rank4-weight", type=float, default=0.50)
    p.add_argument("--critic-hlgauss-weight", type=float, default=0.15)
    p.add_argument(
        "--utility-mode",
        default="arena",
        choices=("arena", "tenhou", "mean_rank"),
    )
    p.add_argument("--uma-lambda", type=float, default=8.5)

    # Profiling & Synthetic Benchmark
    p.add_argument(
        "--profile-steps", default="", help="Optional XProf window 'start,end' (e.g. 20,26)"
    )
    p.add_argument("--synthetic-bench", action="store_true")
    args = p.parse_args(argv)
    if bool(args.critic_perm24) and bool(args.critic_assign4x4):
        raise ValueError("--critic-perm24 and --critic-assign4x4 are mutually exclusive.")
    if (
        float(args.cand_target_weight) > 0.0
        and str(args.readout_mode).strip().lower() == READOUT_MODE_PER_TILE
    ):
        raise ValueError(
            "--cand-target-weight > 0 is incompatible with --readout-mode per_tile "
            "(CandTarget requires EditScorer candidate features)."
        )
    return args


def init_bc_train_state(
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig | None,
    bc_cfg: BcTrainConfig,
    *,
    seed: int,
    device: jax.Device,
    init_actor_path: str = "",
    init_privq_path: str = "",
    init_privq_from_actor_flag: bool = True,
) -> BcTrainState:
    """Initialize (or warm-start) Actor + optional inline PrivQCritic params, EMA, and opt state."""
    want_ct = bc_cfg.need_cand_target
    if init_actor_path:
        ap = load_safetensors_params(
            init_actor_path,
            actor_cfg,
            strict=True,
            include_cand_target_head=want_ct,
        )
        if want_ct:
            ap = ensure_cand_target_params(ap, actor_cfg)
    else:
        ap = init_model_params(
            actor_cfg,
            seed=int(seed),
            include_cand_target_head=want_ct,
            zero_init_v73=False,
        )
    if actor_cfg.enable_s3_equiv:
        ap = project_s3_equiv_params(ap)
    ap = jax.device_put(ap, device)
    ap_ema = jax.tree.map(lambda x: jnp.array(x, dtype=jnp.float32, copy=True), ap)

    opt_mode = str(bc_cfg.opt_mode).strip().lower()
    use_muon = opt_mode in ("muon", "pion")
    a_opt = jax.device_put(
        init_opt_state(ap, actor_cfg, use_muon=use_muon, opt_mode=opt_mode),
        device,
    )

    qp: ParamsDict | None = None
    qp_ema: ParamsDict | None = None
    q_opt: OptState | None = None
    if bc_cfg.train_privq and privq_cfg is not None:
        if init_privq_path:
            qp = load_safetensors_params(init_privq_path, privq_cfg, strict=True)
        elif init_actor_path and init_privq_from_actor_flag:
            qp = init_privq_from_actor(ap, privq_cfg, actor_cfg=actor_cfg, seed=int(seed) + 1)
        else:
            qp = init_model_params(privq_cfg, seed=int(seed) + 1, zero_init_v73=False)
        if privq_cfg.enable_s3_equiv:
            qp = project_s3_equiv_params(qp)
        qp = jax.device_put(qp, device)
        qp_ema = jax.tree.map(lambda x: jnp.array(x, dtype=jnp.float32, copy=True), qp)
        q_opt = jax.device_put(
            init_opt_state(qp, privq_cfg, use_muon=use_muon, opt_mode=opt_mode),
            device,
        )

    return BcTrainState(
        actor_params=ap,
        actor_ema=ap_ema,
        actor_opt=a_opt,
        privq_params=qp,
        privq_ema=qp_ema,
        privq_opt=q_opt,
    )


def init_bc_privq_state(
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    *,
    seed: int,
    device: jax.Device,
    actor_params: ParamsDict | None = None,
    actor_cfg: V72ModelConfig | None = None,
    init_privq_path: str = "",
    init_privq_from_actor_flag: bool = True,
) -> BcPrivqTrainState:
    """Initialize (or warm-start) standalone compacted PrivQCritic params, EMA, and opt state."""
    if init_privq_path:
        qp = load_safetensors_params(init_privq_path, privq_cfg, strict=True)
    elif actor_params is not None and init_privq_from_actor_flag:
        qp = init_privq_from_actor(actor_params, privq_cfg, actor_cfg=actor_cfg, seed=int(seed) + 1)
    else:
        qp = init_model_params(privq_cfg, seed=int(seed) + 1, zero_init_v73=False)
    if privq_cfg.enable_s3_equiv:
        qp = project_s3_equiv_params(qp)
    qp = jax.device_put(qp, device)
    qp_ema = jax.tree.map(lambda x: jnp.array(x, dtype=jnp.float32, copy=True), qp)
    opt_mode = str(bc_cfg.opt_mode).strip().lower()
    use_muon = opt_mode in ("muon", "pion")
    q_opt = jax.device_put(
        init_opt_state(qp, privq_cfg, use_muon=use_muon, opt_mode=opt_mode),
        device,
    )
    return BcPrivqTrainState(
        step=jax.device_put(jnp.int32(0), device),
        privq_params=qp,
        privq_ema=qp_ema,
        privq_opt=q_opt,
    )


def create_bc_train_prefetcher(
    prefetcher_cls: Any,
    *,
    augment_mode: int = 0,
    **kwargs: Any,
) -> Any:
    """Construct train-stream `BcTpuPrefetcher` forwarding `augment_mode` with legacy fallback."""
    aug_m = int(augment_mode)
    if bool(kwargs.get("is_val", False)) and aug_m != 0:
        raise ValueError("Validation BcTpuPrefetcher must never enable augment_mode > 0")
    try:
        return prefetcher_cls(**kwargs, augment_mode=aug_m)
    except TypeError as exc:
        msg = str(exc)
        missing_kwarg = (
            ("augment_mode" in msg)
            or ("incompatible function arguments" in msg)
            or ("unexpected keyword" in msg)
        )
        if not missing_kwarg:
            raise
        if aug_m > 0:
            raise RuntimeError(
                f"--augment-mode={aug_m} requires a _mahcu_tpu_ext build supporting "
                "BcTpuPrefetcher(..., augment_mode=...); rebuild hydra3_tpu/cpp."
            ) from exc
        return prefetcher_cls(**kwargs)


def _resolve_bc_worker_counts(
    rust_workers: int,
    encode_workers: int,
    *,
    cpu_count: int | None = None,
) -> tuple[int, int]:
    """Resolve BC host worker counts, auto-tuning when `<= 0` without oversubscribing PJRT."""
    n_cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 22)))
    reserve = 6 if n_cpus >= 16 else max(2, n_cpus // 4)
    budget = max(2, min(30, n_cpus - reserve))
    auto_rust = max(1, (budget * 6 + 8) // 16)
    auto_encode = max(1, budget - auto_rust)
    eff_rust = int(rust_workers) if int(rust_workers) > 0 else auto_rust
    eff_encode = int(encode_workers) if int(encode_workers) > 0 else auto_encode
    return max(1, eff_rust), max(1, eff_encode)


def run_validation(
    eval_step_fn: Any,
    state: BcTrainState,
    actor_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    device: jax.Device,
    *,
    privq_ema: ParamsDict | None = None,
    prefetcher_cls: Any,
    tables_dir: str,
    train_dirs: list[str],
    val_dirs: list[str],
    manifest_cache: str,
    rust_workers: int,
    encode_workers: int,
    tenhou_00a9_only: bool,
    val_max_decisions: int,
    seed: int,
) -> dict[str, float] | None:
    """Run held-out validation over `actor_ema` + `privq_ema` with overlapped H2D."""
    if val_max_decisions <= 0:
        return None
    eff_privq_ema = privq_ema if privq_ema is not None else state.privq_ema
    val_pf = prefetcher_cls(
        tables_dir=tables_dir,
        train_dirs=train_dirs,
        val_dirs=val_dirs,
        manifest_cache=manifest_cache,
        batch_size=bc_cfg.global_batch,
        wire_version=bc_cfg.wire_version,
        max_events=bc_cfg.max_events,
        max_cands=K_MAX,
        reservoir_decisions=0,
        chunk_decisions=min(65536, max(bc_cfg.global_batch, val_max_decisions)),
        rust_workers=max(1, int(rust_workers)),
        encode_workers=max(1, int(encode_workers)),
        seed=int(seed),
        tenhou_00a9_only=bool(tenhou_00a9_only),
        privq_factorization_a=bool(bc_cfg.privq_factorization_a),
        critic_subsample_kyoku=False,
        drop_forced=False,
        privq_batch_size=0,
        is_val=True,
        epochs=1,
    )
    acc = {
        "sum_w_ce_hard": 0.0,
        "sum_w_top1": 0.0,
        "sum_w_top3": 0.0,
        "sum_w_ent": 0.0,
        "sum_w_pol": 0.0,
        "sum_w_q_ce": 0.0,
        "sum_w_q_mse": 0.0,
        "sum_w_q": 0.0,
        "sum_w_v_ce": 0.0,
        "sum_w_v_seat": 0.0,
        "sum_w_hlg": 0.0,
        "sum_hlg_w": 0.0,
    }
    decs_seen = 0
    try:
        cur_host = val_pf.pop_batch()
        if cur_host is None:
            return None
        cur_dev = host_dict_to_device_batch(cur_host, device, actor_cfg, bc_cfg, for_eval=True)
        cur_slot = int(cur_host["slot_id"])
        cur_valid = int(cur_host["valid_count"])
        pending_out: dict[str, jax.Array] | None = None

        while True:
            out_m = eval_step_fn(state.actor_ema, eff_privq_ema, cur_dev)
            jax.block_until_ready(cur_dev)
            val_pf.release_slot(cur_slot)
            decs_seen += cur_valid

            if pending_out is not None:
                host_prev = jax.device_get(pending_out)
                for k in acc:
                    acc[k] += float(host_prev[k])
            pending_out = out_m

            if decs_seen >= val_max_decisions:
                break
            nxt_host = val_pf.pop_batch()
            if nxt_host is None:
                break
            cur_dev = host_dict_to_device_batch(nxt_host, device, actor_cfg, bc_cfg, for_eval=True)
            cur_slot = int(nxt_host["slot_id"])
            cur_valid = int(nxt_host["valid_count"])

        if pending_out is not None:
            host_last = jax.device_get(pending_out)
            for k in acc:
                acc[k] += float(host_last[k])
    finally:
        val_pf.close()

    if acc["sum_w_pol"] <= 0.0:
        return None
    val_ce = acc["sum_w_ce_hard"] / acc["sum_w_pol"]
    val_top1 = acc["sum_w_top1"] / acc["sum_w_pol"]
    val_top3 = acc["sum_w_top3"] / acc["sum_w_pol"]
    val_ent = acc["sum_w_ent"] / acc["sum_w_pol"]
    val_q_ce = (acc["sum_w_q_ce"] / acc["sum_w_q"]) if acc["sum_w_q"] > 0.0 else 0.0
    val_q_mse = (acc["sum_w_q_mse"] / acc["sum_w_q"]) if acc["sum_w_q"] > 0.0 else 0.0
    val_v_ce = (acc["sum_w_v_ce"] / acc["sum_w_v_seat"]) if acc["sum_w_v_seat"] > 0.0 else 0.0
    val_v_hlg = (acc["sum_w_hlg"] / acc["sum_hlg_w"]) if acc["sum_hlg_w"] > 0.0 else 0.0
    val_critic_score = (
        select_privq_val_metric(bc_cfg, val_q_ce=val_q_ce, val_v_ce=val_v_ce, val_q_mse=val_q_mse)
        if bc_cfg.train_privq
        else 0.0
    )
    return {
        "val_ce": val_ce,
        "val_top1": val_top1,
        "val_top3": val_top3,
        "val_ent": val_ent,
        "val_q_ce": val_q_ce,
        "val_q_mse": val_q_mse,
        "val_v_ce": val_v_ce,
        "val_v_hlg": val_v_hlg,
        "val_critic_score": val_critic_score,
        "val_decisions": float(decs_seen),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    exitcode_path = out_dir / "train.exitcode"

    exit_code = 1
    profiler_active = False
    pf: Any = None
    try:
        train_dirs = _split_dir_args(args.train_dirs)
        val_dirs = _split_dir_args(args.val_dirs)
        if (not args.synthetic_bench) and (not train_dirs):
            raise ValueError("Pass --train-dirs <dir...> or --synthetic-bench")

        actor_cfg, privq_cfg = build_model_configs(
            preset=args.preset,
            critic_preset=args.critic_preset,
            wire_version=args.wire_version,
            enable_s3_equiv=args.s3_equiv,
            directed_graph_bias=args.directed_graph_bias,
            enable_cand_direct=args.cand_direct,
            readout_mode=args.readout_mode,
            readout_tile_slots=int(args.readout_tile_slots),
            retro_event_pool=bool(args.retro_event_pool),
            retro_event_residual=bool(args.retro_event_residual),
            critic_perm24=bool(args.critic_perm24),
            critic_assign4x4=bool(args.critic_assign4x4),
        )
        if actor_cfg.uses_per_tile_readout and float(args.cand_target_weight) > 0.0:
            raise ValueError(
                "--cand-target-weight > 0 is incompatible with readout_mode='per_tile'."
            )
        eff_max_events = (
            int(args.max_events) if int(args.max_events) > 0 else int(actor_cfg.max_events)
        )
        bc_cfg = BcTrainConfig(
            preset=actor_cfg.preset,
            critic_preset=privq_cfg.preset,
            wire_version=actor_cfg.wire_version,
            max_events=eff_max_events,
            privq_factorization_a=bool(args.privq_factorization_a),
            retro_event_residual=bool(actor_cfg.retro_event_residual),
            critic_assign4x4=bool(privq_cfg.critic_assign4x4),
            batch_size=int(args.batch_size),
            grad_accum=int(args.grad_accum),
            opt_mode=str(args.opt_mode),
            actor_lr=float(args.actor_lr),
            critic_lr=float(args.critic_lr),
            lr_min_ratio=float(args.lr_min_ratio),
            warmup_frac=float(args.warmup_frac),
            wsd_stable_frac=float(args.wsd_stable_frac),
            adam_beta1=float(args.adam_beta1),
            adam_beta2=float(args.adam_beta2),
            adam_wd=float(args.adam_wd),
            muon_lr_ratio=float(args.muon_lr_ratio),
            muon_wd=float(args.muon_wd),
            muon_beta1=float(args.muon_beta1),
            muon_bf16_ns=bool(args.muon_bf16_ns),
            critic_wd=float(args.critic_wd),
            critic_muon_wd=float(args.critic_muon_wd),
            max_grad_norm=float(args.max_grad_norm),
            event_gru_dw_lr_mult=float(args.event_gru_dw_lr_mult),
            ema_beta=float(args.ema_beta),
            privq_ema_beta=float(args.privq_ema_beta),
            label_smoothing=float(args.label_smoothing),
            b1_weight=float(args.b1_weight),
            b2_weight=float(args.b2_weight),
            b2_pos_weight=float(args.b2_pos_weight),
            cand_target_weight=float(args.cand_target_weight),
            cand_target_stop_grad=bool(args.cand_target_stop_grad),
            actor_rank4_weight=float(args.actor_rank4_weight),
            actor_hlgauss_weight=float(args.actor_hlgauss_weight),
            train_privq=bool(args.train_privq),
            q_rk4_weight=float(args.q_rk4_weight),
            q_mse_weight=float(args.q_mse_weight),
            q_huber_delta=float(args.q_huber_delta),
            critic_rank4_weight=float(args.critic_rank4_weight),
            critic_hlgauss_weight=float(args.critic_hlgauss_weight),
            utility_mode=args.utility_mode,
            uma_lambda=float(args.uma_lambda),
        )
        profile_window = _parse_profile_steps(args.profile_steps)

        backend: KernelBackend = args.backend
        kcfg = detect_tpu_kernel_config(backend)
        if kcfg.platform != "tpu":
            backend = "xla"
        device = jax.devices()[0]
        git_sha = _resolve_git_sha()
        tr_ops, ro_ops = make_kernel_ops(backend, directed_graph_bias=actor_cfg.directed_graph_bias)

        eff_privq_bs = (
            int(args.privq_batch_size)
            if (
                bc_cfg.train_privq
                and bool(args.critic_subsample_kyoku)
                and int(args.privq_batch_size) > 0
            )
            else 0
        )
        compact_privq = eff_privq_bs > 0
        actor_bc_cfg = dataclasses.replace(bc_cfg, train_privq=False) if compact_privq else bc_cfg

        state = init_bc_train_state(
            actor_cfg,
            None if compact_privq else privq_cfg,
            actor_bc_cfg,
            seed=int(args.seed),
            device=device,
            init_actor_path=str(args.init_actor),
            init_privq_path="" if compact_privq else str(args.init_privq),
            init_privq_from_actor_flag=bool(args.init_privq_from_actor),
        )
        privq_state: BcPrivqTrainState | None = (
            init_bc_privq_state(
                privq_cfg,
                bc_cfg,
                seed=int(args.seed),
                device=device,
                actor_params=state.actor_params if args.init_actor else None,
                actor_cfg=actor_cfg,
                init_privq_path=str(args.init_privq),
                init_privq_from_actor_flag=bool(args.init_privq_from_actor),
            )
            if compact_privq
            else None
        )
        train_step_fn = make_bc_train_step_fn(
            actor_cfg,
            None if compact_privq else privq_cfg,
            actor_bc_cfg,
            kernel_ops=tr_ops,
        )
        privq_step_fn = (
            make_bc_privq_step_fn(privq_cfg, bc_cfg, kernel_ops=tr_ops) if compact_privq else None
        )
        eval_step_fn = make_bc_eval_step_fn(actor_cfg, privq_cfg, bc_cfg, kernel_ops=ro_ops)

        preempt_requested = False

        def _handle_signal(_signum: int, _frame: Any) -> None:
            nonlocal preempt_requested
            preempt_requested = True

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        mext: Any = None
        train_games = 0
        val_games = 0
        eff_rust_workers, eff_encode_workers = _resolve_bc_worker_counts(
            int(args.rust_workers), int(args.encode_workers)
        )
        if args.synthetic_bench:
            max_steps = int(args.max_steps) if int(args.max_steps) > 0 else 40
            sched_total_steps = (
                int(args.sched_total_steps) if int(args.sched_total_steps) > 0 else max_steps
            )
        else:
            import _mahcu_tpu_ext as mext_mod

            mext = mext_mod
            pf = create_bc_train_prefetcher(
                mext.BcTpuPrefetcher,
                tables_dir=str(args.tables_dir),
                train_dirs=train_dirs,
                val_dirs=val_dirs,
                manifest_cache=str(args.manifest_cache),
                batch_size=bc_cfg.global_batch,
                wire_version=bc_cfg.wire_version,
                max_events=bc_cfg.max_events,
                max_cands=K_MAX,
                reservoir_decisions=int(args.reservoir_decisions),
                chunk_decisions=int(args.chunk_decisions),
                rust_workers=eff_rust_workers,
                encode_workers=eff_encode_workers,
                seed=int(args.seed),
                tenhou_00a9_only=bool(args.tenhou_00a9_only),
                privq_factorization_a=bool(bc_cfg.privq_factorization_a),
                critic_subsample_kyoku=bool(args.critic_subsample_kyoku),
                drop_forced=bool(args.drop_forced),
                privq_batch_size=int(eff_privq_bs),
                is_val=False,
                epochs=max(1, int(args.epochs)),
                augment_mode=int(args.augment_mode),
            )
            msum = pf.manifest_summary()
            train_games = int(msum.get("train_games", 0))
            val_games = int(msum.get("val_games", 0))
            if train_games <= 0:
                raise RuntimeError("BcTpuPrefetcher manifest contains 0 training games")
            max_steps = int(args.max_steps)
            sched_total_steps = estimate_sched_total_steps(
                train_games=train_games,
                epochs=max(1, int(args.epochs)),
                global_batch=bc_cfg.global_batch,
                max_steps=max_steps,
                sched_total_steps=int(args.sched_total_steps),
                drop_forced=bool(args.drop_forced),
            )

        init_privq_p = privq_state.privq_params if privq_state is not None else state.privq_params
        n_actor_params = count_params(state.actor_params)
        n_privq_params = count_params(init_privq_p) if init_privq_p is not None else 0
        print(
            f"[bc-tpu-v72] platform={kcfg.platform} chip={kcfg.chip_name} backend={backend} "
            f"actor={actor_cfg.preset}({n_actor_params}) "
            f"privq={privq_cfg.preset if bc_cfg.train_privq else 'off'}({n_privq_params}) "
            f"wire=v{bc_cfg.wire_version} ev={bc_cfg.max_events} "
            f"B={bc_cfg.batch_size}x{bc_cfg.grad_accum}={bc_cfg.global_batch} "
            f"compact_privq={int(compact_privq)} privq_B={eff_privq_bs} "
            f"drop_forced={int(bool(args.drop_forced))} "
            f"opt={bc_cfg.opt_mode} pure_v={int(bc_cfg.pure_v_mode)} "
            f"s3={int(actor_cfg.enable_s3_equiv)} dgb={int(actor_cfg.directed_graph_bias)} "
            f"cd={int(actor_cfg.enable_cand_direct)} "
            f"retro={int(actor_cfg.retro_event_pool)} "
            f"retro_res={int(actor_cfg.retro_event_residual)} "
            f"assign4x4={int(privq_cfg.uses_critic_assign4x4)} "
            f"readout={actor_cfg.readout_mode}({actor_cfg.readout_tile_slots}) "
            f"aug={int(args.augment_mode)} fact_a={int(bc_cfg.privq_factorization_a)} "
            f"workers={eff_rust_workers}+{eff_encode_workers} "
            f"train_games={train_games} val_games={val_games} sched_steps={sched_total_steps}",
            flush=True,
        )

        # Prime first batch into device HBM (2-slot overlapped async H2D double buffer)
        synth_dev_slots: list[BcBatch] = []
        synth_ev_trunc_counts: list[int] = []
        synth_pq_slots: list[BcPrivqDeviceBatch] = []
        if args.synthetic_bench:
            rng_s = np.random.default_rng(int(args.seed))
            for _ in range(2):
                h_syn = make_synthetic_batch_np(
                    rng_s,
                    bc_cfg.global_batch,
                    wire_version=bc_cfg.wire_version,
                    max_events=bc_cfg.max_events,
                )
                synth_ev_trunc_counts.append(
                    int(np.count_nonzero(h_syn["event_lens_i32"] >= bc_cfg.max_events))
                )
                synth_dev_slots.append(
                    host_dict_to_device_batch(
                        h_syn, device, actor_cfg, actor_bc_cfg, for_eval=False
                    )
                )
            jax.block_until_ready(synth_dev_slots)
            if compact_privq:
                for _ in range(2):
                    h_pq_syn = make_synthetic_batch_np(
                        rng_s,
                        eff_privq_bs,
                        wire_version=bc_cfg.wire_version,
                        max_events=bc_cfg.max_events,
                    )
                    synth_pq_slots.append(
                        host_privq_dict_to_device_batch(h_pq_syn, device, privq_cfg, bc_cfg)
                    )
                jax.block_until_ready(synth_pq_slots)

        def _fetch_next_device_batch(step_idx_0: int) -> _PrefetchedActorBatch | None:
            if args.synthetic_bench:
                if max_steps > 0 and step_idx_0 >= max_steps:
                    return None
                return _PrefetchedActorBatch(
                    batch=synth_dev_slots[step_idx_0 & 1],
                    slot_id=-1,
                    valid_count=bc_cfg.global_batch,
                    dropped_forced=0,
                    mismatches=0,
                    rust_ms=0.0,
                    encode_ms=0.0,
                    h2d_ms=0.0,
                    host_wait_ms=0.0,
                    ev_trunc_count=synth_ev_trunc_counts[step_idx_0 & 1],
                )
            assert pf is not None
            t_wait0 = time.perf_counter()
            h_batch = pf.pop_batch()
            host_wait_ms = (time.perf_counter() - t_wait0) * 1.0e3
            if h_batch is None:
                return None
            valid_n = int(h_batch["valid_count"])
            ev_lens_h = h_batch.get("event_lens_i32")
            ev_trunc_count = (
                int(np.count_nonzero(np.asarray(ev_lens_h)[:valid_n] >= bc_cfg.max_events))
                if (ev_lens_h is not None and valid_n > 0)
                else 0
            )
            t_h2d0 = time.perf_counter()
            d_batch = host_dict_to_device_batch(
                h_batch, device, actor_cfg, actor_bc_cfg, for_eval=False
            )
            h2d_ms = (time.perf_counter() - t_h2d0) * 1.0e3
            return _PrefetchedActorBatch(
                batch=d_batch,
                slot_id=int(h_batch["slot_id"]),
                valid_count=valid_n,
                dropped_forced=int(h_batch.get("dropped_forced", 0)),
                mismatches=int(h_batch.get("mismatches", 0)),
                rust_ms=float(h_batch.get("rust_ms", 0.0)),
                encode_ms=float(h_batch.get("encode_ms", 0.0)),
                h2d_ms=h2d_ms,
                host_wait_ms=host_wait_ms,
                ev_trunc_count=ev_trunc_count,
            )

        cur_pkt = _fetch_next_device_batch(0)
        best_val_ce = float("inf")
        best_val_critic = float("inf")
        total_decisions = 0
        total_raw_decisions = 0
        total_mismatches = 0
        pq_mismatches = 0
        privq_steps_done = 0
        window_decisions = 0
        window_raw_decisions = 0
        window_mismatches = 0
        window_ev_trunc = 0
        window_rust_ms = 0.0
        window_encode_ms = 0.0
        window_h2d_ms = 0.0
        window_host_wait_ms = 0.0
        window_steps = 0
        step = 0

        _pq_metric_keys = ("q_ce", "q_mse", "v_ce", "v_hlg", "critic_gn", "critic_nf")
        last_pq_metrics_dev: dict[str, jax.Array] | None = None
        last_pq_host: dict[str, float] = dict.fromkeys(_pq_metric_keys, 0.0)
        pending_log: (
            tuple[dict[str, Any], dict[str, jax.Array], dict[str, jax.Array] | None] | None
        ) = None

        t_run_start = time.perf_counter()
        t_window_start = t_run_start
        prev_metrics_dev: dict[str, jax.Array] | None = None

        def _drain_ready_privq(*, cur_q_lr: float, wait_eof: bool = False) -> None:
            nonlocal privq_state, last_pq_metrics_dev, privq_steps_done, pq_mismatches
            if (not compact_privq) or pf is None:
                return
            assert privq_state is not None and privq_step_fn is not None
            while True:
                pq_raw = pf.pop_privq_batch(wait=bool(wait_eof))
                if pq_raw is None:
                    break
                pq_slot = int(pq_raw["slot_id"])
                pq_valid = int(pq_raw.get("valid_count", 0))
                pq_mismatches += int(pq_raw.get("mismatches", 0))
                if pq_valid <= 0:
                    pf.release_privq_slot(pq_slot)
                    continue
                pq_dev = host_privq_dict_to_device_batch(pq_raw, device, privq_cfg, bc_cfg)
                privq_state, last_pq_metrics_dev = privq_step_fn(
                    privq_state,
                    pq_dev,
                    np.float32(cur_q_lr),
                )
                jax.block_until_ready(pq_dev)
                pf.release_privq_slot(pq_slot)
                privq_steps_done += 1

        def _materialize_metrics(
            m_dev: dict[str, jax.Array], pq_m_dev: dict[str, jax.Array] | None
        ) -> dict[str, float]:
            if compact_privq and pq_m_dev is not None:
                m_raw, pq_raw_m = jax.device_get((m_dev, pq_m_dev))
                m_host = {k: float(v) for k, v in m_raw.items()}
                for pk in _pq_metric_keys:
                    if pk in pq_raw_m:
                        last_pq_host[pk] = float(pq_raw_m[pk])
            else:
                m_host = {k: float(v) for k, v in jax.device_get(m_dev).items()}
            if compact_privq:
                for pk in _pq_metric_keys:
                    m_host[pk] = last_pq_host[pk]
            return m_host

        def _emit_log_record(
            ctx: dict[str, Any],
            m_host: dict[str, float],
            val_res: dict[str, float] | None,
            *,
            now: float,
        ) -> None:
            elapsed_s = max(now - t_run_start, 1.0e-6)
            win_s = max(now - t_window_start, 1.0e-6)
            win_steps_f = float(max(1, int(ctx["window_steps"])))
            overall_dps = float(ctx["total_decisions"]) / elapsed_s
            win_dps = float(ctx["window_decisions"]) / win_s
            raw_win_dps = float(ctx["window_raw_decisions"]) / win_s
            step_ms = (win_s * 1.0e3) / win_steps_f
            avg_rust_ms = float(ctx["window_rust_ms"]) / win_steps_f
            avg_enc_ms = float(ctx["window_encode_ms"]) / win_steps_f
            avg_h2d_ms = float(ctx["window_h2d_ms"]) / win_steps_f
            avg_host_wait_ms = float(ctx["window_host_wait_ms"]) / win_steps_f
            mm_rate = (
                float(ctx["window_mismatches"]) / float(ctx["window_decisions"])
                if int(ctx["window_decisions"]) > 0
                else 0.0
            )
            ev_trunc_rate = (
                float(ctx["window_ev_trunc"]) / float(ctx["window_decisions"])
                if int(ctx["window_decisions"]) > 0
                else 0.0
            )
            val_str = ""
            if val_res is not None:
                val_str = (
                    f" | val_ce={val_res['val_ce']:.4f} val_top1={val_res['val_top1']:.3f} "
                    f"val_q_ce={val_res['val_q_ce']:.4f} val_v_ce={val_res['val_v_ce']:.4f}"
                )
            print(
                f"[bc-tpu step={ctx['step']}] dec={ctx['total_decisions']} "
                f"({win_dps:.0f} win / {overall_dps:.0f} avg dec/s, "
                f"raw={raw_win_dps:.0f}/s, {step_ms:.1f}ms/step) "
                f"hw={avg_host_wait_ms:.2f}ms pq_st={ctx['privq_steps_done']} "
                f"ce={m_host['ce']:.4f} top1={m_host['top1']:.3f} top3={m_host['top3']:.3f} "
                f"ent={m_host['ent']:.3f} q_ce={m_host['q_ce']:.4f} v_ce={m_host['v_ce']:.4f} "
                f"b1={m_host['b1']:.4f} b2={m_host['b2']:.4f} mm={mm_rate:.5f} "
                f"gn={m_host['actor_gn']:.2f}/{m_host['critic_gn']:.2f} "
                f"lr={ctx['cur_a_lr']:.2e}{val_str}",
                flush=True,
            )
            rec: dict[str, Any] = {
                "step": int(ctx["step"]),
                "decisions": int(ctx["total_decisions"]),
                "raw_decisions": int(ctx["total_raw_decisions"]),
                "decisions_per_sec": round(overall_dps, 2),
                "window_dec_per_sec": round(win_dps, 2),
                "raw_window_dec_per_sec": round(raw_win_dps, 2),
                "step_ms": round(step_ms, 3),
                "rust_ms": round(avg_rust_ms, 3),
                "encode_ms": round(avg_enc_ms, 3),
                "h2d_ms": round(avg_h2d_ms, 3),
                "host_wait_ms": round(avg_host_wait_ms, 3),
                "privq_steps": int(ctx["privq_steps_done"]),
                "privq_mismatches": int(ctx["pq_mismatches"]),
                "actor_lr": float(ctx["cur_a_lr"]),
                "critic_lr": float(ctx["cur_q_lr"]),
                "train_ce": m_host["ce"],
                "train_smooth_ce": m_host["smooth_ce"],
                "train_top1": m_host["top1"],
                "train_top3": m_host["top3"],
                "train_ent": m_host["ent"],
                "train_b1": m_host["b1"],
                "train_b2": m_host["b2"],
                "train_cand_target": m_host["cand_target"],
                "train_q_ce": m_host["q_ce"],
                "train_q_mse": m_host["q_mse"],
                "train_v_ce": m_host["v_ce"],
                "train_v_hlg": m_host["v_hlg"],
                "action_mismatches": int(ctx["total_mismatches"]),
                "action_mismatch_rate": mm_rate,
                "ev_trunc_rate": ev_trunc_rate,
                "actor_grad_norm": m_host["actor_gn"],
                "critic_grad_norm": m_host["critic_gn"],
                "actor_nonfinite": m_host["actor_nf"],
                "critic_nonfinite": m_host["critic_nf"],
                "val_ce": val_res["val_ce"] if val_res is not None else None,
                "val_top1": val_res["val_top1"] if val_res is not None else None,
                "val_top3": val_res["val_top3"] if val_res is not None else None,
                "val_ent": val_res["val_ent"] if val_res is not None else None,
                "val_q_ce": val_res["val_q_ce"] if val_res is not None else None,
                "val_q_mse": val_res["val_q_mse"] if val_res is not None else None,
                "val_v_ce": val_res["val_v_ce"] if val_res is not None else None,
                "val_v_hlg": val_res["val_v_hlg"] if val_res is not None else None,
                "val_critic_score": (val_res["val_critic_score"] if val_res is not None else None),
            }
            _append_jsonl(metrics_path, rec)

        def _flush_pending_log() -> bool:
            nonlocal pending_log, t_window_start
            if pending_log is None:
                return False
            ctx, p_m_dev, p_pq_m_dev = pending_log
            pending_log = None
            m_host = _materialize_metrics(p_m_dev, p_pq_m_dev)
            now = time.perf_counter()
            _emit_log_record(ctx, m_host, None, now=now)
            t_window_start = now
            return True

        while cur_pkt is not None and not preempt_requested:
            if max_steps > 0 and step >= max_steps:
                if cur_pkt.slot_id >= 0 and pf is not None:
                    jax.block_until_ready(cur_pkt.batch)
                    pf.release_slot(cur_pkt.slot_id)
                cur_pkt = None
                break

            step += 1
            cur_a_lr = wsd_lr_bc(
                bc_cfg.actor_lr,
                bc_cfg.lr_min_ratio,
                bc_cfg.warmup_frac,
                bc_cfg.wsd_stable_frac,
                step,
                sched_total_steps,
            )
            cur_q_lr = wsd_lr_bc(
                bc_cfg.critic_lr,
                bc_cfg.lr_min_ratio,
                bc_cfg.warmup_frac,
                bc_cfg.wsd_stable_frac,
                step,
                sched_total_steps,
            )

            if profile_window is not None and step == profile_window[0]:
                _flush_pending_log()
                if prev_metrics_dev is not None:
                    jax.block_until_ready(prev_metrics_dev)
                if last_pq_metrics_dev is not None:
                    jax.block_until_ready(last_pq_metrics_dev)
                xprof_dir = out_dir / "xprof"
                xprof_dir.mkdir(parents=True, exist_ok=True)
                jax.profiler.start_trace(str(xprof_dir))
                profiler_active = True

            # Dispatch fused TPU Actor (or joint inline) step asynchronously with host np.float32 LRs
            state, cur_metrics_dev = train_step_fn(
                state,
                cur_pkt.batch,
                np.float32(cur_a_lr),
                np.float32(cur_q_lr),
            )

            # Free host prefetcher slot as soon as H2D DMA of cur_pkt.batch finishes
            if cur_pkt.slot_id >= 0 and pf is not None:
                jax.block_until_ready(cur_pkt.batch)
                pf.release_slot(cur_pkt.slot_id)

            # Drain ready compacted PrivQ batches right after each Actor step
            if compact_privq:
                if args.synthetic_bench:
                    if step == 1 or (step % 16) == 0:
                        assert privq_state is not None and privq_step_fn is not None
                        privq_state, last_pq_metrics_dev = privq_step_fn(
                            privq_state,
                            synth_pq_slots[privq_steps_done & 1],
                            np.float32(cur_q_lr),
                        )
                        privq_steps_done += 1
                else:
                    _drain_ready_privq(cur_q_lr=cur_q_lr, wait_eof=False)
            elif bc_cfg.train_privq:
                privq_steps_done = step

            # Materialize & emit any deferred pure-log step AFTER step `step` is queued on TPU
            flushed_prev_log = _flush_pending_log()

            raw_cur = cur_pkt.valid_count + cur_pkt.dropped_forced
            total_decisions += cur_pkt.valid_count
            total_raw_decisions += raw_cur
            total_mismatches += cur_pkt.mismatches
            window_decisions += cur_pkt.valid_count
            window_raw_decisions += raw_cur
            window_mismatches += cur_pkt.mismatches
            window_ev_trunc += cur_pkt.ev_trunc_count
            window_rust_ms += cur_pkt.rust_ms
            window_encode_ms += cur_pkt.encode_ms
            window_h2d_ms += cur_pkt.h2d_ms
            window_host_wait_ms += cur_pkt.host_wait_ms
            window_steps += 1

            is_last = (max_steps > 0 and step >= max_steps) or preempt_requested
            want_val = (
                (not args.synthetic_bench)
                and val_games > 0
                and int(args.val_every) > 0
                and int(args.val_max_decisions) > 0
                and ((step % int(args.val_every)) == 0 or is_last)
            )
            want_save = int(args.save_every) > 0 and ((step % int(args.save_every)) == 0)
            want_log = (
                step == 1
                or is_last
                or want_val
                or (int(args.log_every) > 0 and (step % int(args.log_every)) == 0)
            )
            want_prof_end = profile_window is not None and step == profile_window[1]

            # Overlap next batch fetch + H2D transfer WHILE TPU executes `train_step_fn`!
            corpus_eof = False
            if not is_last:
                nxt_pkt = _fetch_next_device_batch(step)
                if nxt_pkt is None and (not args.synthetic_bench):
                    corpus_eof = True
            else:
                nxt_pkt = None

            # Drain ready compacted PrivQ batches again after prefetching next Actor batch
            # (and block-drain the final partial PrivQ batch at natural corpus EOF before val/save).
            if compact_privq and (not args.synthetic_bench):
                _drain_ready_privq(cur_q_lr=cur_q_lr, wait_eof=corpus_eof)

            if nxt_pkt is None:
                is_last = True
                want_log = True
                if (
                    (not args.synthetic_bench)
                    and val_games > 0
                    and int(args.val_every) > 0
                    and int(args.val_max_decisions) > 0
                ):
                    want_val = True

            pure_log_only = (
                want_log
                and (not want_val)
                and (not want_save)
                and (not is_last)
                and (not want_prof_end)
            )

            # Keep max 2 steps in flight on TPU HBM; full sync only on val/save/last/profile-end.
            if want_prof_end:
                jax.block_until_ready((state, cur_metrics_dev))
                if privq_state is not None:
                    jax.block_until_ready(privq_state)
                if last_pq_metrics_dev is not None:
                    jax.block_until_ready(last_pq_metrics_dev)
                if profiler_active:
                    jax.profiler.stop_trace()
                    profiler_active = False
            elif (
                prev_metrics_dev is not None
                and (not flushed_prev_log)
                and (not want_val)
                and (not want_save)
                and (not is_last)
            ):
                jax.block_until_ready(prev_metrics_dev)
            prev_metrics_dev = cur_metrics_dev

            if pure_log_only:
                pending_log = (
                    {
                        "step": step,
                        "total_decisions": total_decisions,
                        "total_raw_decisions": total_raw_decisions,
                        "total_mismatches": total_mismatches,
                        "pq_mismatches": pq_mismatches,
                        "privq_steps_done": privq_steps_done,
                        "window_decisions": window_decisions,
                        "window_raw_decisions": window_raw_decisions,
                        "window_mismatches": window_mismatches,
                        "window_ev_trunc": window_ev_trunc,
                        "window_rust_ms": window_rust_ms,
                        "window_encode_ms": window_encode_ms,
                        "window_h2d_ms": window_h2d_ms,
                        "window_host_wait_ms": window_host_wait_ms,
                        "window_steps": window_steps,
                        "cur_a_lr": cur_a_lr,
                        "cur_q_lr": cur_q_lr,
                    },
                    cur_metrics_dev,
                    last_pq_metrics_dev,
                )
                last_pq_metrics_dev = None
                window_decisions = 0
                window_raw_decisions = 0
                window_mismatches = 0
                window_ev_trunc = 0
                window_rust_ms = 0.0
                window_encode_ms = 0.0
                window_h2d_ms = 0.0
                window_host_wait_ms = 0.0
                window_steps = 0
            elif want_log or want_val or want_save:
                m_host = _materialize_metrics(cur_metrics_dev, last_pq_metrics_dev)
                last_pq_metrics_dev = None
                now = time.perf_counter()
                cur_privq_params = (
                    privq_state.privq_params if privq_state is not None else state.privq_params
                )
                cur_privq_ema = (
                    privq_state.privq_ema if privq_state is not None else state.privq_ema
                )

                val_res: dict[str, float] | None = None
                if want_val and mext is not None:
                    val_res = run_validation(
                        eval_step_fn,
                        state,
                        actor_cfg,
                        bc_cfg,
                        device,
                        privq_ema=cur_privq_ema,
                        prefetcher_cls=mext.BcTpuPrefetcher,
                        tables_dir=str(args.tables_dir),
                        train_dirs=train_dirs,
                        val_dirs=val_dirs,
                        manifest_cache=str(args.manifest_cache),
                        rust_workers=eff_rust_workers,
                        encode_workers=eff_encode_workers,
                        tenhou_00a9_only=bool(args.tenhou_00a9_only),
                        val_max_decisions=int(args.val_max_decisions),
                        seed=int(args.seed),
                    )
                    if val_res is not None:
                        if val_res["val_ce"] < best_val_ce:
                            best_val_ce = val_res["val_ce"]
                            save_bc_checkpoint(
                                out_dir / "actor.best.safetensors",
                                state.actor_ema,
                                actor_cfg,
                                bc_cfg,
                                git_sha=git_sha,
                                step=step,
                                total_decisions=total_decisions,
                                is_ema=True,
                                ema_kind="best",
                            )
                        if (
                            bc_cfg.train_privq
                            and cur_privq_ema is not None
                            and 0.0 < val_res["val_critic_score"] < best_val_critic
                        ):
                            best_val_critic = val_res["val_critic_score"]
                            save_bc_checkpoint(
                                out_dir / "privq.best.safetensors",
                                cur_privq_ema,
                                privq_cfg,
                                bc_cfg,
                                git_sha=git_sha,
                                step=step,
                                total_decisions=total_decisions,
                                is_ema=True,
                                ema_kind="best",
                            )

                if want_save:
                    save_bc_checkpoint(
                        out_dir / "actor.latest.safetensors",
                        state.actor_params,
                        actor_cfg,
                        bc_cfg,
                        git_sha=git_sha,
                        step=step,
                        total_decisions=total_decisions,
                        is_ema=False,
                        ema_kind="latest",
                    )
                    save_bc_checkpoint(
                        out_dir / "actor.ema.safetensors",
                        state.actor_ema,
                        actor_cfg,
                        bc_cfg,
                        git_sha=git_sha,
                        step=step,
                        total_decisions=total_decisions,
                        is_ema=True,
                        ema_kind="ema",
                    )
                    if (
                        bc_cfg.train_privq
                        and cur_privq_params is not None
                        and cur_privq_ema is not None
                    ):
                        save_bc_checkpoint(
                            out_dir / "privq.latest.safetensors",
                            cur_privq_params,
                            privq_cfg,
                            bc_cfg,
                            git_sha=git_sha,
                            step=step,
                            total_decisions=total_decisions,
                            is_ema=False,
                            ema_kind="latest",
                        )
                        save_bc_checkpoint(
                            out_dir / "privq.ema.safetensors",
                            cur_privq_ema,
                            privq_cfg,
                            bc_cfg,
                            git_sha=git_sha,
                            step=step,
                            total_decisions=total_decisions,
                            is_ema=True,
                            ema_kind="ema",
                        )

                if want_log:
                    sync_ctx = {
                        "step": step,
                        "total_decisions": total_decisions,
                        "total_raw_decisions": total_raw_decisions,
                        "total_mismatches": total_mismatches,
                        "pq_mismatches": pq_mismatches,
                        "privq_steps_done": privq_steps_done,
                        "window_decisions": window_decisions,
                        "window_raw_decisions": window_raw_decisions,
                        "window_mismatches": window_mismatches,
                        "window_ev_trunc": window_ev_trunc,
                        "window_rust_ms": window_rust_ms,
                        "window_encode_ms": window_encode_ms,
                        "window_h2d_ms": window_h2d_ms,
                        "window_host_wait_ms": window_host_wait_ms,
                        "window_steps": window_steps,
                        "cur_a_lr": cur_a_lr,
                        "cur_q_lr": cur_q_lr,
                    }
                    _emit_log_record(sync_ctx, m_host, val_res, now=now)

                # Reset window stats AFTER validation/save so next window measures pure training speed.
                t_window_start = time.perf_counter()
                window_decisions = 0
                window_raw_decisions = 0
                window_mismatches = 0
                window_ev_trunc = 0
                window_rust_ms = 0.0
                window_encode_ms = 0.0
                window_h2d_ms = 0.0
                window_host_wait_ms = 0.0
                window_steps = 0

            cur_pkt = nxt_pkt

        # Flush any deferred pure-log step and release any prefetched slot on early exit/preemption
        _flush_pending_log()
        if cur_pkt is not None and cur_pkt.slot_id >= 0 and pf is not None:
            jax.block_until_ready(cur_pkt.batch)
            pf.release_slot(cur_pkt.slot_id)

        final_privq_params = (
            privq_state.privq_params if privq_state is not None else state.privq_params
        )
        final_privq_ema = privq_state.privq_ema if privq_state is not None else state.privq_ema

        # Final flush of latest & EMA checkpoints (+ fallback *.best if no val ran)
        save_bc_checkpoint(
            out_dir / "actor.latest.safetensors",
            state.actor_params,
            actor_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=False,
            ema_kind="latest",
        )
        save_bc_checkpoint(
            out_dir / "actor.ema.safetensors",
            state.actor_ema,
            actor_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=True,
            ema_kind="ema",
        )
        if not (out_dir / "actor.best.safetensors").exists():
            save_bc_checkpoint(
                out_dir / "actor.best.safetensors",
                state.actor_ema,
                actor_cfg,
                bc_cfg,
                git_sha=git_sha,
                step=step,
                total_decisions=total_decisions,
                is_ema=True,
                ema_kind="best",
            )
        if bc_cfg.train_privq and final_privq_params is not None and final_privq_ema is not None:
            save_bc_checkpoint(
                out_dir / "privq.latest.safetensors",
                final_privq_params,
                privq_cfg,
                bc_cfg,
                git_sha=git_sha,
                step=step,
                total_decisions=total_decisions,
                is_ema=False,
                ema_kind="latest",
            )
            save_bc_checkpoint(
                out_dir / "privq.ema.safetensors",
                final_privq_ema,
                privq_cfg,
                bc_cfg,
                git_sha=git_sha,
                step=step,
                total_decisions=total_decisions,
                is_ema=True,
                ema_kind="ema",
            )
            if not (out_dir / "privq.best.safetensors").exists():
                save_bc_checkpoint(
                    out_dir / "privq.best.safetensors",
                    final_privq_ema,
                    privq_cfg,
                    bc_cfg,
                    git_sha=git_sha,
                    step=step,
                    total_decisions=total_decisions,
                    is_ema=True,
                    ema_kind="best",
                )

        total_sec = max(time.perf_counter() - t_run_start, 1.0e-6)
        raw_overall_dps = float(total_raw_decisions) / total_sec
        print(
            f"[bc-tpu DONE] steps={step} dec={total_decisions} "
            f"({float(total_decisions) / total_sec:.0f} dec/s) "
            f"raw_dec={total_raw_decisions} ({raw_overall_dps:.0f} raw/s) "
            f"pq_st={privq_steps_done} mismatches={total_mismatches} "
            f"pq_mismatches={pq_mismatches} "
            f"best_val_ce={best_val_ce if math.isfinite(best_val_ce) else 0.0:.4f} "
            f"best_val_critic={best_val_critic if math.isfinite(best_val_critic) else 0.0:.4f}",
            flush=True,
        )
        exit_code = 0
    finally:
        if profiler_active:
            with contextlib.suppress(RuntimeError, OSError):
                jax.profiler.stop_trace()
        if pf is not None:
            with contextlib.suppress(RuntimeError, OSError):
                pf.close()
        if not bool(args.no_write_exitcode):
            with contextlib.suppress(OSError):
                _atomic_write_text(exitcode_path, f"{exit_code}\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
