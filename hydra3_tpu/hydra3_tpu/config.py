"""Configuration, presets, static Mahjong graph topology, and TPU capability detection.

Matches hydra3_cpp/include/hydra3/v72/v72_config.hpp, v72_model.hpp, and
v8_attn_common.cuh bit-for-bit.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

# Core architectural constants (v72_config.hpp:12-28, v72_model.hpp:19-22)
SEQ_LEN: int = 39
PUBLIC_WIRE_WIDTH: int = 128
PRIV_EXTRA_COLS: int = 16
PRIV_WIRE_WIDTH: int = PUBLIC_WIRE_WIDTH + PRIV_EXTRA_COLS  # 144
LEGACY_V5_PUBLIC_WIRE_WIDTH: int = 112
LEGACY_V5_PRIV_WIRE_WIDTH: int = LEGACY_V5_PUBLIC_WIRE_WIDTH + PRIV_EXTRA_COLS  # 128
LEGACY_PUBLIC_WIRE_WIDTH: int = 96
LEGACY_PRIV_EXTRA_COLS: int = 8
LEGACY_PRIV_WIRE_WIDTH: int = LEGACY_PUBLIC_WIRE_WIDTH + LEGACY_PRIV_EXTRA_COLS  # 104
MAX_EVENTS: int = 72
WIRE_VERSION_V72: int = 6
WIRE_VERSION_V73: int = 7
MAX_EVENTS_V72: int = 72
MAX_EVENTS_V73: int = 96
TOK_EXT_COLS_V73: int = 16
CAND_FEAT_COLS_V73: int = 16
EVENT_DIM: int = 128
EVENT_CONV_KERNEL: int = 5
EVENT_EMB_ROWS: int = 66
GRAPH_EDGE_TYPES: int = 16
GRAPH_EDGE_TYPES_DIRECTED: int = 24
BOARDMIX_CHANNELS: int = 64
CAND_TARGET_DIM: int = 4
HEAD_DIM: int = 64
BELIEF_RANK: int = 128
PMA_SEEDS: int = 4
HL_GAUSS_BINS: int = 21
HL_GAUSS_MIN: float = -24000.0
HL_GAUSS_MAX: float = 24000.0
HL_GAUSS_SIGMA: float = 1800.0
SCORE_UNIT_PTS: float = 100.0
ACTION_KIND_COUNT: int = 13
SCALAR_FLAG_COUNT: int = 14
K_SUBS_PER_BLK: int = 4
MAX_ATTNRES_SOURCES: int = 8
RED5_FACES: tuple[int, int, int] = (4, 13, 22)
VR2_AIVAT_CHANNELS: int = 20
VR2_RIDGE_DIM: int = 21

# Exact 5-step Polar Express Remez coefficients (opt_muon_v72.cu:22-28)
POLAR_EXPRESS_5: tuple[tuple[float, float, float], ...] = (
    (8.013236, -22.925757, 16.599415),
    (3.607024, -2.648598, 0.511924),
    (2.653628, -1.939234, 0.435039),
    (1.949647, -1.317431, 0.371711),
    (1.877922, -1.255627, 0.377704),
)

# Exact Pion High-Pass NS coefficients (arXiv:2605.19282 Eqs. 7-8, strictly P-then-S order)
PION_PROMO: tuple[float, float, float] = (1.875, -1.25, 0.375)
PION_SUPP: tuple[float, float, float] = (0.0, 2.5, -1.5)

UtilityMode = Literal["arena", "tenhou", "mean_rank", "chase1", "avoid4"]
KernelBackend = Literal["xla", "tier15", "tier2"]


def payoff_vector(mode: UtilityMode = "arena", lambda_4th: float = 8.5) -> np.ndarray:
    """Return exact 4-place payoff vector u4 (v72_config.hpp:29-56)."""
    if mode == "arena":
        # Exact affine normalization 1.2 * (s_h + 1/12) of equal-field PL score
        return np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    if mode == "tenhou":
        return np.array([1.0, 0.5, 0.0, -float(lambda_4th) / 6.0], dtype=np.float32)
    if mode == "mean_rank":
        return np.array([1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0], dtype=np.float32)
    if mode == "chase1":
        return np.array([1.35, 0.35, -0.35, -1.35], dtype=np.float32)
    if mode == "avoid4":
        return np.array([0.85, 0.55, 0.15, -1.55], dtype=np.float32)
    raise ValueError(f"Unknown utility mode: {mode!r}")


@dataclass(frozen=True)
class V72ModelConfig:
    """Exact Hydra3 v7.2 model configuration matching V72ModelConfig in C++."""

    preset: str = "14m"
    width: int = 384
    depth: int = 6
    heads: int = 6
    ff_dim: int = 1024
    is_priv_qcritic: bool = False
    enable_event_gru: bool = True
    enable_attn_res: bool = True
    enable_graph_bias: bool = True
    enable_dist_q_rank4: bool = True
    enable_qboost_4seat: bool = False
    rec_core_start: int = 0
    rec_core_len: int = 0
    rec_loops: int = 1
    logit_softcap: float = 18.0
    rms_eps: float = 1.0e-6
    wire_version: int = 6
    enable_s3_equiv: bool = False
    directed_graph_bias: bool = False
    enable_boardmix: bool = False
    enable_cand_direct: bool = False

    def __post_init__(self) -> None:
        if int(self.wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73):
            raise ValueError(
                f"Unsupported wire_version={self.wire_version!r}; expected 6 (v7.2) or 7 (v7.3)"
            )

    @property
    def graph_edge_types(self) -> int:
        return GRAPH_EDGE_TYPES_DIRECTED if self.directed_graph_bias else GRAPH_EDGE_TYPES

    @property
    def wire_width(self) -> int:
        return PRIV_WIRE_WIDTH if self.is_priv_qcritic else PUBLIC_WIRE_WIDTH

    @property
    def max_events(self) -> int:
        return MAX_EVENTS_V73 if self.wire_version >= WIRE_VERSION_V73 else MAX_EVENTS_V72

    @property
    def tok_ext_cols(self) -> int:
        return TOK_EXT_COLS_V73 if self.wire_version >= WIRE_VERSION_V73 else 0

    @property
    def cand_feat_cols(self) -> int:
        return CAND_FEAT_COLS_V73 if self.wire_version >= WIRE_VERSION_V73 else 0

    @property
    def is_v73_wire(self) -> bool:
        return self.wire_version >= WIRE_VERSION_V73

    @property
    def head_dim(self) -> int:
        assert self.width == self.heads * HEAD_DIM
        return HEAD_DIM

    @property
    def eff_depth(self) -> int:
        if self.rec_core_len > 0 and self.rec_loops > 1:
            return self.depth + (self.rec_loops - 1) * self.rec_core_len
        return self.depth

    @property
    def num_attnres_queries(self) -> int:
        return 2 * self.eff_depth + 1

    def phys_layer_for_exec(self, exec_l: int) -> int:
        if self.rec_core_len <= 0 or self.rec_loops <= 1:
            return exec_l
        if exec_l < self.rec_core_start:
            return exec_l
        rec_end = self.rec_core_start + self.rec_loops * self.rec_core_len
        if exec_l < rec_end:
            return self.rec_core_start + ((exec_l - self.rec_core_start) % self.rec_core_len)
        return self.rec_core_start + self.rec_core_len + (exec_l - rec_end)

    def loop_pass_for_exec(self, exec_l: int) -> int:
        if self.rec_core_len <= 0 or self.rec_loops <= 1:
            return 0
        rec_end = self.rec_core_start + self.rec_loops * self.rec_core_len
        if self.rec_core_start <= exec_l < rec_end:
            return (exec_l - self.rec_core_start) // self.rec_core_len
        return 0

    def is_loop_pass_entry(self, exec_l: int) -> bool:
        lp = self.loop_pass_for_exec(exec_l)
        return lp >= 1 and ((exec_l - self.rec_core_start) % self.rec_core_len) == 0

    @classmethod
    def from_preset(
        cls,
        name: str,
        *,
        is_priv_qcritic: bool = False,
        enable_qboost_4seat: bool = False,
        enable_graph_bias: bool = True,
        wire_version: int = 6,
        enable_s3_equiv: bool = False,
        directed_graph_bias: bool = False,
        enable_boardmix: bool = False,
        enable_cand_direct: bool = False,
    ) -> V72ModelConfig:
        presets: dict[str, dict] = {
            "14m": {"width": 384, "depth": 6, "heads": 6, "ff_dim": 1024},
            "mvp": {"width": 384, "depth": 6, "heads": 6, "ff_dim": 1024},
            "14m_rec": {
                "width": 384,
                "depth": 6,
                "heads": 6,
                "ff_dim": 1024,
                "rec_core_start": 2,
                "rec_core_len": 3,
                "rec_loops": 2,
            },
            "18m": {"width": 384, "depth": 8, "heads": 6, "ff_dim": 1024},
            "21m": {"width": 512, "depth": 6, "heads": 8, "ff_dim": 1024},
            "27m": {"width": 512, "depth": 8, "heads": 8, "ff_dim": 1024},
            "54m": {"width": 640, "depth": 10, "heads": 10, "ff_dim": 1280},
            "fast12m": {
                "width": 384,
                "depth": 6,
                "heads": 6,
                "ff_dim": 1024,
                "enable_attn_res": False,
            },
            "5m": {
                "width": 256,
                "depth": 6,
                "heads": 4,
                "ff_dim": 512,
                "enable_attn_res": True,
            },
            "5m_clean": {
                "width": 256,
                "depth": 6,
                "heads": 4,
                "ff_dim": 512,
                "enable_attn_res": False,
            },
            "6m": {
                "width": 256,
                "depth": 6,
                "heads": 4,
                "ff_dim": 768,
                "enable_attn_res": False,
            },
            "4m": {
                "width": 256,
                "depth": 4,
                "heads": 4,
                "ff_dim": 512,
                "enable_attn_res": False,
            },
            "4m_nogru": {
                "width": 256,
                "depth": 4,
                "heads": 4,
                "ff_dim": 512,
                "enable_attn_res": False,
                "enable_event_gru": False,
            },
        }
        if name not in presets:
            raise ValueError(f"Unknown v7.2 preset {name!r}; valid={sorted(presets)}")
        return cls(
            preset=name,
            is_priv_qcritic=is_priv_qcritic,
            enable_qboost_4seat=enable_qboost_4seat,
            enable_graph_bias=enable_graph_bias,
            wire_version=int(wire_version),
            enable_s3_equiv=bool(enable_s3_equiv),
            directed_graph_bias=bool(directed_graph_bias),
            enable_boardmix=bool(enable_boardmix),
            enable_cand_direct=bool(enable_cand_direct),
            **presets[name],
        )


def supports_vertical_vmem_backbone(cfg: V72ModelConfig) -> bool:
    """Return True iff `cfg` matches the vertical VMEM Pallas backbone kernel contract."""
    return bool(
        (cfg.depth == 6 or (cfg.depth == 4 and not cfg.enable_attn_res))
        and cfg.rec_core_len == 0
        and cfg.width % 128 == 0
        and cfg.ff_dim % 128 == 0
        and cfg.heads % 2 == 0
        and cfg.width == cfg.heads * 64
        and cfg.ff_dim >= cfg.width
    )


def infer_preset_from_ckpt(
    keys: Collection[str],
    shapes: Mapping[str, tuple[int, ...]],
) -> str | None:
    """Infer a canonical V72ModelConfig preset name from checkpoint tensor keys and shapes."""
    stem_shape = shapes.get("stem.w")
    w_down_shape = shapes.get("layers.0.w_down")
    if not stem_shape or w_down_shape is None or len(w_down_shape) < 2:
        return None
    width = int(stem_shape[0])
    ff_dim = int(w_down_shape[1])

    key_set = set(keys)
    max_layer_idx = -1
    for k in key_set:
        if k.startswith("layers.") and k.endswith(".w_down"):
            mid = k[len("layers.") : -len(".w_down")]
            if mid.isdigit():
                max_layer_idx = max(max_layer_idx, int(mid))
    if max_layer_idx < 0:
        return None
    depth = max_layer_idx + 1

    has_ar = "attnres.q.0" in key_set
    has_gru = "event_gru.emb_table" in key_set
    has_rec = any(k.startswith(("rec.loop_emb.", "rec_pass_emb")) for k in key_set)

    if has_rec:
        if (width, depth, ff_dim) == (384, 6, 1024) and has_ar:
            return "14m_rec"
        return None

    if (width, depth, ff_dim) == (512, 6, 1024) and has_ar:
        return "21m"
    if (width, depth, ff_dim) == (512, 8, 1024) and has_ar:
        return "27m"
    if (width, depth, ff_dim) == (384, 6, 1024):
        return "14m" if has_ar else "fast12m"
    if (width, depth, ff_dim) == (384, 8, 1024) and has_ar:
        return "18m"
    if (width, depth, ff_dim) == (640, 10, 1280) and has_ar:
        return "54m"
    if (width, depth, ff_dim) == (256, 6, 512):
        return "5m" if has_ar else "5m_clean"
    if (width, depth, ff_dim) == (256, 6, 768) and not has_ar:
        return "6m"
    if (width, depth, ff_dim) == (256, 4, 512) and not has_ar:
        return "4m" if has_gru else "4m_nogru"
    return None


def infer_model_cfg_from_ckpt(
    keys: Collection[str],
    shapes: Mapping[str, tuple[int, ...]],
    *,
    preset: str = "auto",
    is_priv_qcritic: bool = False,
    wire_version: int | None = None,
    enable_s3_equiv: bool | None = None,
    enable_qboost_4seat: bool | None = None,
    enable_graph_bias: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> V72ModelConfig:
    """Reconstruct a complete `V72ModelConfig` from checkpoint keys, tensor shapes, and metadata."""
    key_set = set(keys)
    preset_norm = str(preset).strip()
    explicit_preset = preset_norm not in ("", "auto")
    if not explicit_preset:
        inferred = infer_preset_from_ckpt(key_set, shapes)
        if inferred is None:
            raise ValueError(
                "Could not infer V72ModelConfig preset from checkpoint keys/shapes "
                f"(stem.w={shapes.get('stem.w')!r}, layers.0.w_down={shapes.get('layers.0.w_down')!r}, "
                f"has_ar={'attnres.q.0' in key_set}, has_gru={'event_gru.emb_table' in key_set}); "
                "pass an explicit preset name."
            )
        preset_eff = inferred
    else:
        preset_eff = preset_norm

    has_gru = "event_gru.emb_table" in key_set
    has_ar = "attnres.q.0" in key_set
    wire_v = (
        int(wire_version)
        if wire_version is not None
        else (WIRE_VERSION_V73 if "stem.w_ext" in key_set else WIRE_VERSION_V72)
    )
    bg_sh = shapes.get("layers.0.b_graph")
    directed_gb = bool(
        bg_sh is not None and len(bg_sh) >= 2 and int(bg_sh[-1]) == GRAPH_EDGE_TYPES_DIRECTED
    )
    has_bm = "stem.bm_in" in key_set
    has_cd = "scorer.w_cand_direct" in key_set
    qb4 = (
        bool(enable_qboost_4seat)
        if enable_qboost_4seat is not None
        else ("scorer.w_q_rank4_opp" in key_set)
    )
    if enable_s3_equiv is not None:
        s3_eq = bool(enable_s3_equiv)
    elif metadata is not None:
        s3_eq = str(metadata.get("enable_s3_equiv", "")).strip().lower() in ("1", "true", "yes")
    else:
        s3_eq = False

    base = V72ModelConfig.from_preset(
        preset_eff,
        is_priv_qcritic=is_priv_qcritic,
        enable_qboost_4seat=qb4,
        enable_graph_bias=enable_graph_bias,
        wire_version=wire_v,
    )
    overrides: dict[str, Any] = {}
    if base.enable_event_gru != has_gru:
        overrides["enable_event_gru"] = has_gru
    if explicit_preset and (not has_ar) and base.enable_attn_res:
        overrides["enable_attn_res"] = False
    if base.enable_s3_equiv != s3_eq:
        overrides["enable_s3_equiv"] = s3_eq
    if base.directed_graph_bias != directed_gb:
        overrides["directed_graph_bias"] = directed_gb
    if base.enable_boardmix != has_bm:
        overrides["enable_boardmix"] = has_bm
    if base.enable_cand_direct != has_cd:
        overrides["enable_cand_direct"] = has_cd
    return replace(base, **overrides) if overrides else base


@dataclass(frozen=True)
class TpuKernelConfig:
    """Hardware-capability descriptor for portable v6e/v5e/CPU kernel dispatch."""

    platform: str
    chip_name: str
    generation: int
    mxu_dim: int
    vmem_bytes: int
    has_sparsecore: bool
    sc_num_cores: int
    sc_num_subcores: int
    sc_num_lanes: int
    backend: KernelBackend = "xla"


def detect_tpu_kernel_config(backend: KernelBackend = "xla") -> TpuKernelConfig:
    """Inspect active JAX backend and TPU Mosaic capabilities safely."""
    dev = jax.devices()[0]
    platform = dev.platform
    if platform != "tpu":
        return TpuKernelConfig(
            platform=platform,
            chip_name=getattr(dev, "device_kind", platform),
            generation=0,
            mxu_dim=128,
            vmem_bytes=0,
            has_sparsecore=False,
            sc_num_cores=0,
            sc_num_subcores=0,
            sc_num_lanes=0,
            backend="xla",
        )
    try:
        from jax.experimental.pallas import tpu as pltpu  # jax 0.11.2
    except ImportError:
        from jax.pallas import tpu as pltpu  # jax 0.12+
    info = pltpu.get_tpu_info()
    gen = int(getattr(info, "generation", 5))
    mxu_dim = 256 if gen >= 6 else 128
    vmem_bytes = int(
        getattr(info, "vmem_capacity_bytes", 128 * 1024 * 1024 if gen >= 6 else 32 * 1024 * 1024)
    )
    sc = getattr(info, "sparse_core", None)
    has_sc = sc is not None
    return TpuKernelConfig(
        platform="tpu",
        chip_name=str(getattr(info, "chip_version", dev.device_kind)),
        generation=gen,
        mxu_dim=mxu_dim,
        vmem_bytes=vmem_bytes,
        has_sparsecore=has_sc,
        sc_num_cores=int(getattr(sc, "num_cores", 0)) if has_sc else 0,
        sc_num_subcores=int(getattr(sc, "num_subcores", 0)) if has_sc else 0,
        sc_num_lanes=int(getattr(sc, "num_lanes", 0)) if has_sc else 0,
        backend=backend,
    )


@dataclass(frozen=True)
class V72RlConfig:
    """Exact Hydra3 v7.2 Pure Zero-RL hyperparameters (v72_rl.hpp:635-700)."""

    gens: int = 1280
    batch_per_cohort: int = 512
    num_cohorts: int = 2
    horizon: int = 64
    tc_mult: int = 16
    utility_mode: UtilityMode = "arena"
    lambda_4th: float = 8.5

    # Optimization (Pion / MuonV72 / Clean AdamW / optional Cautious-AdamW + optional Hyperball)
    use_muon: bool = True
    opt_mode: str = "auto"  # "auto", "pion", "muon", "adamw", "clean_adamw", "cautious_adamw"
    cautious_adam_mask: bool = False
    cautious_wd: bool | None = None
    skip_actor_value_head: bool = True
    pion_start_gen: int = 0  # >0 => Clean AdamW warmup for gens 1..pion_start_gen, then Pion
    enable_hyperball: bool = False
    hyperball_start_gen: int = 0  # >0 => snapshot target R_l once after hyperball_start_gen
    hyperball_muon_lr_ratio: float = 4.2  # Region-A Pion LR ratio when Soft-Hyperball is active
    hyperball_lr_scale: float = 0.2
    actor_lr: float = 1.0e-4
    critic_lr: float = 1.0e-4
    critic_lr_exp: float = (
        1.0  # 1.0 => matched critic decay (v7.2.1); 0.5 => legacy two-timescale (actor_ratio^0.5)
    )
    lr_min_ratio: float = 0.25
    lr_warmup_gens: int = 40
    critic_warmup_gens: int = 15
    critic_warmup_lr: float = 0.0
    muon_lr_ratio: float = 3.0
    muon_wd: float = 0.01
    critic_muon_wd: float = 0.03  # <0 => inherit muon_wd; >=0 => PrivQ Region-A WD
    muon_beta1: float = 0.95
    muon_ns_iters: int = 5
    muon_rms_scale: float = 0.2
    muon_bf16_ns: bool = False  # FP32 NS default (eliminates 9.5%-12.6% spiked-RL BF16 error)
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1.0e-8
    event_gru_dw_lr_mult: float = 5.0  # Fan-in-matched Region-B AdamW LR mult on dw1_w/dw2_w
    actor_anchor_wd: float = 0.0  # Pure Zero-RL anchor decay (--from-scratch => 0.0)
    region_b_wd: float = 0.01  # Decoupled Actor Region-B / full-AdamW WD (--adam-wd)
    critic_wd: float = 0.03
    max_grad_norm: float = 0.5
    nap_w_out_cap: float = 0.0  # >0 => SwiGLU-safe NaP 1-sided L2 ball cap on actor scorer.w_out
    nap_gamma_decay: float = 0.0  # >0 => soft RMSNorm gamma_* decay toward 1.0 past drift thr
    nap_gamma_drift_thr: float = 0.03  # RMS drift threshold before NaP gamma decay triggers
    pion_s1_guard_beta: float = (
        0.0  # >0 => 2-step power-iter leading-singular-value guard on w_o/w_down
    )

    # PPO / Coupled-Clipping DR / VRPO
    ppo_epochs: int = 1
    critic_epochs: int = (
        0  # 0 => match ppo_epochs; >0 => independent critic epoch count (CUDA parity)
    )
    num_minibatches: int = 1
    rollout_accum_gens: int = 1
    actor_accum_gens: int = 1  # >1 => accumulate exact 1-step on-policy actor grads across K gens
    clip_lo: float = 0.20
    clip_hi: float = 0.28
    decay_clip: bool = False  # VRPO v2 decaying clip proportional to actor_lr / base_actor_lr
    clip_power: float = 0.0  # >0 => Ataraxos independent post-warmup power-law clip decay
    clip_min: float = 0.015  # Minimum clip floor for decay_clip / clip_power (legacy default 0.015)
    dual_clip: float = 2.0
    adv_clip: float = 5.0
    adv_fixed_scale: float = 0.0  # >0.0 (e.g. 0.24) => divide adv_td & a_q by fixed physical scale
    dr_control_variate: bool = True
    alpha_q_start: float = 0.0
    alpha_q_end: float = 1.0
    alpha_q_warmup_gens: int = 40
    kl_ema_beta: float = 0.005
    kl_ema_end: float = -1.0  # >= 0.0 => cosine-anneal kl_ema_beta -> kl_ema_end over stage gens
    kl_ema_power: float = (
        0.0  # >0 => Ataraxos post-warmup power-law kl_ema decay (floored at kl_ema_end)
    )
    kl_ema_forward: bool = True  # Forward-KL EMAgnet (arXiv:2606.23995); False => legacy Reverse-KL
    kl_bc_beta: float = 0.0  # Pure Zero-RL
    kl_old_beta: float = 0.0
    kl_unif_beta: float = 0.0
    kl_unif_end: float = -1.0
    ent_scale_start: float = 1.0
    ent_scale_end: float = 1.0
    ent_cat_weights: tuple[float, float, float, float] = (4.0e-4, 4.0e-4, 6.0e-4, 2.0e-4)
    # Opt-in win-masked Forward-KL KL(U || pi) per category (disc, riichi, meld, other);
    # bounded non-vanishing gradient (pi_a - 1/K) revives collapsed meld/dama actions (P2-NEW-01).
    kl_unif_fwd_cat_weights: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    kl_unif_fwd_scale_end: float = (
        1.0  # != 1.0 => anneal Forward-KL category multiplier 1.0 -> kl_unif_fwd_scale_end
    )
    # Conditional log-space binary Tenpai-Dama-vs-Riichi FKL (exact 0.0 grad on junk folds/wins)
    kl_riichi_dama_beta: float = 0.0
    p_dama_target: float = 0.25
    kl_riichi_dama_one_sided: bool = (
        False  # True => gate on dama_yaku_live_frac >= 0.5 + one-sided relu(log(p_t) - log_p_d)
    )
    dr_p_gate_p0: float = (
        0.0  # >0 (e.g. 0.05) => symmetric per-action DR weight min(1, p_old_bk / dr_p_gate_p0)
    )
    q_beh_commit_floor: float = (
        0.0  # >0 (e.g. 0.025) => decoupled off-policy q_beh commitment-gate exploration floor
    )

    # GAE / Q-Boosting / CRN Wall-Luck LOO / Stationary Kyoku-End V_GRP
    gamma: float = 1.0
    gae_lambda: float = 0.95
    gae_lam_inter_start: float = 0.98
    gae_lam_inter_end: float = 0.98
    gae_lam_inter_anneal_gens: int = 320
    use_q_boost: bool = True
    score_shaping_weight: float = 0.0
    open_win_bonus: float = (
        0.0  # Per-kyoku bonus for open (fuuro) agari (0.0 => off, zero overhead)
    )
    dama_win_bonus: float = 0.0  # Per-kyoku bonus for closed non-riichi (dama) agari
    riichi_penalty: float = (
        0.0  # Zero-sum actor-only penalty per Riichi decl (0.0 => off; Dama-Sniper exploiter)
    )
    crn_group: int = 1  # 1 = independent games; 4 = 4-lane CRN quads with exact LOO subtraction
    crn_loo_shrink: bool = (
        True  # True = optimal clipped cov/var shrinkage in [0, 1]; False = exact 1.0 LOO
    )
    use_vgrp: bool = False  # Stationary kyoku-end V_GRP bootstrap for GAE & leak-free kyoku forks
    vgrp_for_forks: bool = (
        False  # Decoupled fork-leaf V_GRP valuation (keeps online rollout GAE/VR-2 pure)
    )
    vgrp_min_round: int = 0  # Minimum grand_kyoku round (0..15) for online GAE V_GRP truncation
    vgrp_ckpt: str = ""  # Optional path to H3GRP1 binary (e.g. v7/v7.1/assets/grp_v71.bin)
    vgrp_blend: float = (
        1.0  # Blend weight for kyoku-end V_GRP (1.0 = full stationary kyoku truncation)
    )

    # Auxiliary & PrivQCritic loss weights
    b1_weight: float = 0.10
    b2_weight: float = 0.05
    b2_pos_weight: float = 4.0  # Positive-class BCE weight for sparse b2_wait/b2_danger targets
    rank4_weight: float = 0.25
    hlgauss_weight: float = 0.15
    actor_rank4_weight: float = -1.0
    actor_hlgauss_weight: float = -1.0
    cand_target_weight: float = 0.0
    q_rk4_weight: float = 0.25
    q_mse_weight: float = 1.50
    fork_pair_weight: float = 0.25
    regret_head: bool = False
    regret_weight: float = 1.0
    regret_huber_delta: float = 1.0
    regret_gauge_weight: float = 0.05
    privq_tql_attn_ent_beta: float = (
        0.0  # TQL attention-entropy control weight on PrivQ L2..L5 (arXiv:2602.01439v1)
    )
    privq_tql_attn_ent_target: float = 0.45  # Target normalized attention entropy H_l / ln(39)
    privq_tql_batch_size: int = 64  # Subsample batch size for pure-JAX PrivQ TQL probe
    reading_target_weight: float = (
        0.0  # Actor ReadingTarget aux head loss weight (zero inference cost)
    )
    reading_target_end: float = (
        -1.0  # >= 0.0 => cosine-anneal reading_target_weight -> reading_target_end over stage gens
    )

    # EMA
    ema_beta: float = 0.995
    eval_ema_beta: float = 0.0  # >0.0 (e.g. 0.996) => decoupled slow eval/checkpoint EMA
    privq_ema_beta: float = 0.95
    ref_reset_every: int = 0
    enable_edm2_ema: bool = False  # EDM2 dual power-function EMA profiles (arXiv:2312.02696)
    edm2_sigmas: tuple[float, ...] = (0.05, 0.10)

    # Post-Round-2.5 Production Features (Replay, Frozen League, CRN Forks, G1-TV)
    critic_replay_gens: int = 0  # 0 = off; 4..8 = on-HBM shuffled critic replay ring
    critic_replay_passes: int = 1  # Active iff critic_replay_gens > 0 (v7.2.1 1/1 critic)
    s3_privq_replay: bool = (
        False  # Option S3-B: multi-view online S_3 suit symmetry on PrivQ pass/replay
    )
    frozen_league_frac: float = (
        0.0  # 0.0 = pure self-play; 0.25 = 1/4 frozen opponent seat (Commit-A)
    )
    league_table_mix: tuple[float, float, float, float] | None = (
        None  # (4x-self, 3v1, 2v2, 1v3) hanchan mix
    )
    league_rotate_gens: int = (
        64  # Gens between drain-gated PFSP cohort opponent slot draws (drains at term_done)
    )
    league_pfsp_mode: str = "adaptive"  # "adaptive" (EB-shrunk PL120 hard-first) or "static"
    league_mixed_table_frac: float = 0.50
    league_pfsp_prior_n: float = 50.0
    league_pfsp_eff_n_cap: float = 600.0
    league_pfsp_t_pl: float = 5.5
    league_pfsp_power: float = 3.0
    league_pfsp_c_ucb: float = 0.25
    league_pfsp_lam_shor_start: float = 0.80
    league_pfsp_lam_shor_end: float = 0.55
    league_min_anchor_weight: float = 0.04
    league_min_dynamic_weight: float = 0.02
    league_deficit_draw_prob: float = 0.50
    fork_max_count: int = 0  # 0 = off; 256 = rollout-wide cross-kyoku CRN paired forks (Commit-B+E)
    fork_horizon: int = 16  # Continuation steps per fork branch
    fork_waves: int = 8  # Number of rollout waves across horizon to sample fork roots
    fork_start_gen: int = 0
    fork_ramp_gens: int = 0
    fork_min_critic_ev: float = 0.0
    fork_ban_rii_dama: bool = True
    tv_critic_slots: int = 0  # 0 = off; 4 = G1-TV pending snapshots/lane (1 unif + 3 priority)
    tv_critic_cap: int = 16384  # Verified terminal ring capacity in host RAM
    tv_batch_size: int = 2048  # Fixed TV microbatch size, strictly decoupled from pack_steps!
    tv_min_fill: int = 2048  # Fixed TV activation threshold, strictly decoupled from pack_steps!
    tv_critic_weight: float = 0.25  # Co-accumulated gradient weight before optimizer
    tv_critic_passes: int = 1  # Co-accumulated microbatches per critic minibatch
    tv_p_calib: float = 0.0075  # Held-out (g&7)==0 constant-p horizon-independent Bernoulli rate
    tv_c_train: float = (
        0.0012  # Training stratified Bernoulli base rate p_t = min(1, c_tv * w_t), w in [1,8]
    )

    # Wave-9 Algorithmic Breakthrough Pack (VR-1 Core + Bet #1 4D Δp Fork + Ataraxos §2.3/§2.4)
    privq_factorization_a: bool = False
    live_vpi: bool = False
    kuba_baseline: bool = False
    adaptive_dr_cstar: bool = False
    fix_qmse_jacobian: bool = False
    unify_trunc_head: bool = False
    fork_delta_p: bool = False
    fork_prism_regime_splits: bool = False
    fork_delta_p_weight: float = 1.0
    fork_delta_u_weight: float = 0.5
    fork_triangle_k3: bool = False
    fork_stop_at_kyoku: bool = False
    fork_asi_ppi: bool = False
    fork_asi_cand_cap: int = 1024
    fork_asi_unif_frac: float = 0.25
    schedule_mode: str = "cosine"  # "cosine", "powerlaw", or "wsd"
    stage_start_gen: int = 0  # Stage-relative WSD clock start gen (P2-08)
    stage_target_gens: int = 0  # Stage-relative WSD duration (0 => fall back to gens)
    wsd_stable_frac: float = 0.82  # Fraction of post-warmup WSD stage held at peak LR
    lr_power: float = 0.5
    kl_unif_power: float = 0.3
    adv_spread_filter_q: float = (
        0.0  # 0.0 => disabled; e.g. 0.50 => mask bottom 50% S_spread in l_pg ONLY
    )
    adv_spread_filter_floor: float = 0.0  # weight floor for masked states (0.0 or 0.1)
    adv_spread_min: float = 0.0

    # VR-2 21x21 Correlation-Cholesky AIVAT-in-RL + Opening-Deal Reshuffle + Per-Seat Fork Queues
    aivat_in_rl: bool = False
    imag_deal_m: int = 4  # 0 disables Ch 20 opening-deal reshuffle; active iff aivat_in_rl=True
    aivat_ridge: float = 0.002  # Exact CUDA v72_solve_vr2_ridge_corr default correlation ridge
    aivat_ema_beta: float = 0.85  # Exact CUDA v72_rl_trainer.cu Gram EMA decay
    aivat_max_abs_w: float = 4.0  # Exact CUDA v72_solve_vr2_ridge_corr weight clamp
    fork_per_seat_draw_queues: bool = True  # Call-resilient per-seat draw queues on CRN forks

    # Phase 4C Online K=1 On-Policy Distillation (OPD) — 0 overhead when opd_mode == "off"
    opd_mode: str = "off"  # "off", "1ply", or "hybrid_4ply"
    allow_biased_1ply_opd: bool = (
        False  # P0-07: opt-in guard for biased 1ply OPD (tests/debug only)
    )
    opd_ts_override_fkl: bool = True  # Optional TS-OPD override Forward-KL knob
    opd_lambda: float = 0.70  # Hard-turn blend: (1-lam)*DR-PPO + lam*w_surp*(0.85 SRKL + 0.15 SKL)
    opd_loss_scale: float = (
        0.04  # P0-02: advantage-matched OPD loss scale (||g_opd|| / ||g_pg|| in [0.3, 1.0])
    )
    opd_tau: float = 0.10  # Dual-KL God Equation tau_opd
    opd_beta_eq: float = 0.02  # Dual-KL equilibrium anchor beta_eq
    opd_c_q: float = 0.45  # Dual-KL God Equation c_q multiplier
    opd_hard_margin_thr: float = 1.40  # Strictly public VoI top-2 logit margin threshold
    opd_k_worlds: int = 32  # Belief-sampled worlds per hard root in hybrid_4ply
    opd_shortlist_m: int = 4  # Stage-2 shortlist width in hybrid_4ply
    opd_rollout_depth: int = 4  # Stage-2 paired-CRN rollout depth in hybrid_4ply
    opd_purif_z0: float = 1.25  # Obscuro soft margin purification welch_z0
    opd_max_roots: int = 256  # Hard-root cap per generation in hybrid_4ply
    opd_defensive_anchor_frac: float = 0.15  # Minimum defensive anchor fraction during OPD
    opd_srkl_weight: float = 0.85  # Skew Reverse KL weight
    opd_skl_weight: float = 0.15  # Skew Forward KL weight
    opd_skew_alpha: float = 0.10  # Skew KL mixture alpha
    bnet_ckpt: str = ""  # Optional B-Net v7.3 checkpoint path for hybrid_4ply

    # Stage S3 Periodic-Refresh Semi-Online Buffer-OPD consumer knobs (0 overhead when dir == "")
    opd_buffer_dir: str = ""
    opd_buffer_batch_size: int = 512
    opd_buffer_override_frac: float = 0.50
    opd_buffer_max_passes: float = 5.5
    opd_buffer_anchor_weight: float = 0.35
    opd_buffer_grad_ratio_target: float = 0.35
    opd_buffer_lr_scale: float = 1.0

    # Stage S4 Zero-Init v7.3 wire & new-layer LR warmup knobs (0 overhead when wire_version == 6)
    wire_version: int = 6
    v73_new_layer_lr_mult: float = 1.0
    v73_new_layer_warmup_gens: int = 320

    def __post_init__(self) -> None:
        if int(self.wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73):
            raise ValueError(
                f"Unsupported wire_version={self.wire_version!r}; expected 6 (v7.2) or 7 (v7.3)"
            )
        if self.enable_hyperball and int(self.wire_version) >= WIRE_VERSION_V73:
            raise ValueError(
                "enable_hyperball=True is incompatible with wire_version >= 7: Soft-Hyperball "
                "snapshots R = 1e-6 on zero-init scorer.w_hero_seat and freezes it permanently."
            )
        if float(self.v73_new_layer_lr_mult) <= 0.0:
            raise ValueError(
                f"v73_new_layer_lr_mult must be > 0.0, got {self.v73_new_layer_lr_mult!r}"
            )
        if int(self.v73_new_layer_warmup_gens) < 0:
            raise ValueError(
                f"v73_new_layer_warmup_gens must be >= 0, got {self.v73_new_layer_warmup_gens!r}"
            )
        for _fname in ("clip_power", "clip_min", "kl_ema_power", "kl_unif_fwd_scale_end"):
            _fval = float(getattr(self, _fname))
            if (not math.isfinite(_fval)) or _fval < 0.0:
                raise ValueError(
                    f"{_fname} must be finite and >= 0.0, got {getattr(self, _fname)!r}"
                )
        opd_m = str(self.opd_mode).strip().lower()
        if opd_m not in ("off", "1ply", "hybrid_4ply"):
            raise ValueError(
                f"Unsupported opd_mode={self.opd_mode!r}; expected off|1ply|hybrid_4ply"
            )
        object.__setattr__(self, "opd_mode", opd_m)
        mode = str(self.opt_mode).strip().lower()
        if mode == "clean_adamw":
            object.__setattr__(self, "opt_mode", "adamw")
            object.__setattr__(self, "use_muon", False)
        elif mode == "cautious_adamw":
            object.__setattr__(self, "opt_mode", "adamw")
            object.__setattr__(self, "use_muon", False)
            object.__setattr__(self, "cautious_adam_mask", True)
            if self.cautious_wd is None:
                object.__setattr__(self, "cautious_wd", True)
        elif mode == "adamw":
            object.__setattr__(self, "opt_mode", "adamw")
            object.__setattr__(self, "use_muon", False)
        elif mode in ("muon", "pion"):
            object.__setattr__(self, "opt_mode", mode)
            object.__setattr__(self, "use_muon", True)
        elif mode == "auto":
            object.__setattr__(self, "opt_mode", "auto")
        if self.cautious_wd is None:
            object.__setattr__(self, "cautious_wd", False)
        sigmas = tuple(float(s) for s in self.edm2_sigmas)
        for s in sigmas:
            if (not math.isfinite(s)) or not (0.0 < s < EDM2_MAX_SIGMA_REL):
                raise ValueError(
                    f"edm2_sigmas entries must be finite and in (0, sqrt(1/12)≈{EDM2_MAX_SIGMA_REL:.6f}), "
                    f"got {self.edm2_sigmas!r}"
                )
        if self.enable_edm2_ema and len(sigmas) != 2:
            raise ValueError(
                f"enable_edm2_ema requires exactly 2 live EDM2 slots in trainer.py, got {len(sigmas)} "
                f"({sigmas!r}); synthesize additional target sigmas post-hoc with scripts/make_edm2_v72.py"
            )
        object.__setattr__(self, "edm2_sigmas", sigmas)


EDM2_MAX_SIGMA_REL: float = math.sqrt(1.0 / 12.0)


def edm2_key_for_sigma(sigma: float) -> str:
    """Format canonical EDM2 profile key (e.g. 0.03->edm2_003, 0.075->edm2_0075, 0.10->edm2_010)."""
    s = float(sigma)
    if (not math.isfinite(s)) or not (0.0 < s < EDM2_MAX_SIGMA_REL):
        raise ValueError(
            f"EDM2 sigma_rel must be finite and in (0, sqrt(1/12)≈{EDM2_MAX_SIGMA_REL:.6f}), got {sigma!r}"
        )
    scaled = s * 100.0
    if abs(scaled - round(scaled)) < 1.0e-6:
        return f"edm2_{round(scaled):03d}"
    return f"edm2_{f'{s:.4f}'.rstrip('0').replace('.', '')}"


def parse_edm2_sigmas(spec: str, *, expected_count: int | None = 2) -> tuple[float, ...]:
    """Parse comma-separated EDM2 sigma_rel CLI string into validated tuple[float, ...]."""
    parts = [tok.strip() for tok in str(spec).split(",") if tok.strip()]
    if not parts:
        raise ValueError(f"--edm2-sigmas must be a comma-separated list of floats, got {spec!r}")
    sigmas = tuple(float(tok) for tok in parts)
    for s in sigmas:
        if (not math.isfinite(s)) or not (0.0 < s < EDM2_MAX_SIGMA_REL):
            raise ValueError(
                f"--edm2-sigmas values must be in (0, sqrt(1/12)≈{EDM2_MAX_SIGMA_REL:.6f}), got {spec!r}"
            )
    if len({round(s, 9) for s in sigmas}) != len(sigmas):
        raise ValueError(f"--edm2-sigmas must contain distinct values, got {spec!r}")
    if expected_count is not None and len(sigmas) != expected_count:
        raise ValueError(
            f"--edm2-sigmas currently requires exactly {expected_count} live slots for trainer.py, "
            f"got {len(sigmas)} ({spec!r}); use scripts/make_edm2_v72.py for post-hoc synthesis"
        )
    return sigmas


def resolve_default_vgrp_ckpt(
    *,
    preset: str,
    opd_mode: str = "off",
    repo_root: Path | None = None,
    colab_assets_dir: Path | None = None,
) -> str:
    """Resolve default V_GRP binary for TPU training without loading H3GRP1 under hybrid_4ply.

    For ``21m``, checks ``vgrp_h3grp2_v2_21m_s1.bin`` in ``/content/assets/`` and
    ``v7/v7.2/assets/`` before falling back to legacy ``vgrp_h3grp2.bin``. Never returns
    ``H3GRP1`` ``grp_v71.bin`` when ``opd_mode == "hybrid_4ply"``.
    """
    root = Path(__file__).resolve().parents[2] if repo_root is None else Path(repo_root)
    colab_dir = Path("/content/assets") if colab_assets_dir is None else Path(colab_assets_dir)
    v72_dir = root / "v7" / "v7.2" / "assets"
    v71_dir = root / "v7" / "v7.1" / "assets"
    preset_norm = str(preset).strip().lower()
    is_hybrid_opd = str(opd_mode).strip().lower() == "hybrid_4ply"

    candidates: list[Path] = []
    if preset_norm == "21m":
        candidates.extend(
            [
                colab_dir / "vgrp_h3grp2_v2_21m_s1.bin",
                v72_dir / "vgrp_h3grp2_v2_21m_s1.bin",
            ]
        )
    candidates.extend(
        [
            colab_dir / "vgrp_h3grp2.bin",
            v72_dir / "vgrp_h3grp2.bin",
        ]
    )
    if not is_hybrid_opd:
        candidates.append(v71_dir / "grp_v71.bin")

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return ""


def build_edge_type_39x39() -> np.ndarray:
    """Exact replica of hydra3::kernels::v8::detail::graph_edge_type_39x39.

    Verified symmetric edge counts (sum = 1521):
    [39, 48, 42, 36, 90, 54, 96, 12, 12, 6, 108, 68, 204, 68, 12, 626].
    """
    edge = np.empty((SEQ_LEN, SEQ_LEN), dtype=np.int32)
    for i in range(SEQ_LEN):
        for j in range(SEQ_LEN):
            if i == j:
                e = 0
            else:
                i_tile = i < 34
                j_tile = j < 34
                if i_tile != j_tile:
                    other = j if i_tile else i
                    if other == 34:
                        e = 11
                    elif other <= 37:
                        e = 12
                    else:
                        e = 13
                elif not i_tile:
                    e = 14 if (i <= 37 and j <= 37) else 15
                else:
                    i_suited = i < 27
                    j_suited = j < 27
                    if i_suited and j_suited:
                        si, sj = i // 9, j // 9
                        ri, rj = i - si * 9, j - sj * 9
                        dr = abs(ri - rj)
                        if si == sj:
                            e = 1 if dr == 1 else (2 if dr == 2 else (3 if dr == 3 else 4))
                        else:
                            if dr == 0:
                                e = 5
                            elif dr == 1:
                                e = 6
                            elif (ri in (0, 8)) and (rj in (0, 8)):
                                e = 7
                            else:
                                e = 15
                    elif (not i_suited) and (not j_suited):
                        i_wind = i <= 30
                        j_wind = j <= 30
                        if i_wind and j_wind:
                            e = 8
                        elif (not i_wind) and (not j_wind):
                            e = 9
                        else:
                            e = 10
                    else:
                        suited = i if i_suited else j
                        rank = suited % 9
                        e = 10 if (rank in (0, 8)) else 15
            edge[i, j] = e
    return edge


def build_edge_type_39x39_directed() -> np.ndarray:
    """Build exact 24-type directed, S_3 suit-equivariant 39x39 Mahjong graph edge matrix."""
    edge = np.empty((SEQ_LEN, SEQ_LEN), dtype=np.int32)
    for i in range(SEQ_LEN):
        for j in range(SEQ_LEN):
            if i == j:
                e = 0
            elif i < 27 and j < 27:
                si, ri = divmod(i, 9)
                sj, rj = divmod(j, 9)
                if si == sj:
                    diff = rj - ri
                    if diff == 1:
                        e = 1
                    elif diff == -1:
                        e = 2
                    elif diff == 2:
                        e = 3
                    elif diff == -2:
                        e = 4
                    elif abs(diff) == 3:
                        e = 5
                    else:
                        e = 6
                else:
                    if ri == rj:
                        e = 7
                    elif abs(ri - rj) == 1:
                        e = 8
                    elif (ri in (0, 8)) and (rj in (0, 8)):
                        e = 9
                    else:
                        e = 10
            elif 27 <= i <= 33 and 27 <= j <= 33:
                if i <= 30 and j <= 30:
                    e = 11
                elif i >= 31 and j >= 31:
                    e = 12
                else:
                    e = 13
            elif i < 27 and 27 <= j <= 33:
                e = 14 if (i % 9) in (0, 8) else 16
            elif 27 <= i <= 33 and j < 27:
                e = 15 if (j % 9) in (0, 8) else 16
            elif i < 34 and j >= 34:
                if j == 34:
                    e = 17
                elif j <= 37:
                    e = 19
                else:
                    e = 21
            elif i >= 34 and j < 34:
                if i == 34:
                    e = 18
                elif i <= 37:
                    e = 20
                else:
                    e = 22
            else:
                e = 23
            edge[i, j] = e
    return edge


def attnres_source_slots(sub: int, eff_d: int) -> list[int]:
    """Exact replica of attnres_source_slots(sub, eff_d) (v72_gemm_detail.cuh:469-492)."""
    slots = [0]
    if sub == 2 * eff_d:
        for s in range(K_SUBS_PER_BLK, 2 * eff_d, K_SUBS_PER_BLK):
            if len(slots) < MAX_ATTNRES_SOURCES:
                slots.append(s)
        if len(slots) < MAX_ATTNRES_SOURCES and (2 * eff_d) > 0:
            slots.append(2 * eff_d)
        return slots
    blk = sub // K_SUBS_PER_BLK
    for k in range(1, blk + 1):
        if len(slots) < MAX_ATTNRES_SOURCES:
            slots.append(k * K_SUBS_PER_BLK)
    if (sub % K_SUBS_PER_BLK) != 0 and len(slots) < MAX_ATTNRES_SOURCES:
        slots.append(sub)
    return slots


def hlgauss_bin_edges() -> jax.Array:
    """Return exact 22 bin edges for 21-bin HL-Gauss on [-24000, +24000]."""
    bw = (HL_GAUSS_MAX - HL_GAUSS_MIN) / float(HL_GAUSS_BINS)
    edges = np.array(
        [HL_GAUSS_MIN + k * bw for k in range(HL_GAUSS_BINS)] + [HL_GAUSS_MAX],
        dtype=np.float32,
    )
    return jnp.asarray(edges, dtype=jnp.float32)
