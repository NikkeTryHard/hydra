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

from .single_interv import SingleIntervConfig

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
WIRE_VERSION_V8: int = 8
MAX_EVENTS_V72: int = 72
MAX_EVENTS_V73: int = 96
MAX_EVENTS_V8: int = MAX_EVENTS_V72
TOK_EXT_COLS_V73: int = 16
TOK_EXT_COLS_V8: int = 16
CAND_FEAT_COLS_V73: int = 16


def wire_has_tok_ext(wire_version: int) -> bool:
    """Return True iff `wire_version` carries the 16-col `[39, 16]` `tok_ext` split-stem slab."""
    return int(wire_version) in (WIRE_VERSION_V73, WIRE_VERSION_V8)


def wire_has_cand_feat(wire_version: int) -> bool:
    """Return True iff `wire_version` carries v7.3 per-candidate `[32, 16]` `cand_feat`."""
    return int(wire_version) == WIRE_VERSION_V73


def default_max_events_for_wire(wire_version: int) -> int:
    """Return default Event-GRU sequence length (`96` for v7.3, `72` for v7.2 and v8)."""
    return MAX_EVENTS_V73 if int(wire_version) == WIRE_VERSION_V73 else MAX_EVENTS_V72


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
READOUT_GLOB_SLOTS: int = 4
READOUT_MODE_EDIT: str = "edit_scorer"
READOUT_MODE_PER_TILE: str = "per_tile"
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


def payoff_vector_f64(
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
    entropic_risk_beta: float = 0.0,
) -> np.ndarray:
    """Return exact FP64 4-place payoff vector u4 with optional entropic risk tilt.

    Matches v72_config.hpp:29-56 untouched when `abs(entropic_risk_beta) < 1e-7`. For
    non-zero `entropic_risk_beta` in `[-5.0, 5.0]`, applies the Lean #158
    (`entropic_risk_tilt_order_and_avoid4_monotone` / Fei & Xu arXiv:2405.02724)
    exponential tilt `raw = expm1(beta * u0) / beta` followed by positive affine
    mean+std matching to `u0`.
    """
    beta = float(entropic_risk_beta)
    if (not math.isfinite(beta)) or abs(beta) > 5.0:
        raise ValueError(
            f"entropic_risk_beta must be finite and in [-5.0, 5.0], got {entropic_risk_beta!r}"
        )
    if mode == "arena":
        # Exact affine normalization 1.2 * (s_h + 1/12) of equal-field PL score
        u0 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64)
    elif mode == "tenhou":
        u0 = np.array([1.0, 0.5, 0.0, -float(lambda_4th) / 6.0], dtype=np.float64)
    elif mode == "mean_rank":
        u0 = np.array([1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0], dtype=np.float64)
    elif mode == "chase1":
        u0 = np.array([1.35, 0.35, -0.35, -1.35], dtype=np.float64)
    elif mode == "avoid4":
        u0 = np.array([0.85, 0.55, 0.15, -1.55], dtype=np.float64)
    else:
        raise ValueError(f"Unknown utility mode: {mode!r}")
    if abs(beta) < 1.0e-7:
        return u0
    raw = np.expm1(beta * u0) / beta
    u_beta = u0.mean() + (raw - raw.mean()) * (u0.std() / raw.std())
    return np.asarray(u_beta, dtype=np.float64)


def payoff_vector(
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
    entropic_risk_beta: float = 0.0,
) -> np.ndarray:
    """Return exact 4-place payoff vector u4 (v72_config.hpp:29-56)."""
    return payoff_vector_f64(
        mode=mode,
        lambda_4th=lambda_4th,
        entropic_risk_beta=entropic_risk_beta,
    ).astype(np.float32)


# Wave-3 mean+var-matched (mean=+0.10, std=0.83066239) multi-utility training profiles
MULTI_UTILITY_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "arena": (1.0, 0.6, 0.0, -1.2),
    "miai_a": (1.432023, 0.100000, -0.344008, -0.788015),
    "miai_b": (1.214451, 0.471484, -0.271484, -1.014451),
    "avoid4": (0.579565, 0.579565, 0.579565, -1.338695),
}


def parse_multi_utility_mix(spec: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Parse multi-utility profile mix spec (e.g. 'arena:0.5,miai_a:0.2,miai_b:0.15,avoid4:0.15').

    Returns `(names, probs_f64[K], u4_table_f32[K, 4])`, or empty arrays when `spec.strip() == ""`.
    """
    s = str(spec).strip()
    if not s:
        return (
            [],
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 4), dtype=np.float32),
        )
    names: list[str] = []
    weights: list[float] = []
    seen: set[str] = set()
    for raw_tok in s.split(","):
        tok = raw_tok.strip()
        if not tok:
            raise ValueError(f"Empty entry in multi_utility_mix={spec!r}")
        if ":" in tok:
            raw_name, raw_w = tok.split(":", 1)
        elif "=" in tok:
            raw_name, raw_w = tok.split("=", 1)
        else:
            raise ValueError(
                f"Invalid multi_utility_mix entry {tok!r} in {spec!r}; expected 'name:weight'"
            )
        name = raw_name.strip().lower()
        if name not in MULTI_UTILITY_PROFILES:
            raise ValueError(
                f"Unknown multi-utility profile {name!r}; valid={sorted(MULTI_UTILITY_PROFILES)}"
            )
        if name in seen:
            raise ValueError(f"Duplicate multi-utility profile {name!r} in {spec!r}")
        seen.add(name)
        try:
            w = float(raw_w.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid weight {raw_w!r} for profile {name!r} in {spec!r}") from exc
        if (not math.isfinite(w)) or w <= 0.0:
            raise ValueError(
                f"Weight for multi-utility profile {name!r} must be finite and > 0.0, got {w!r}"
            )
        names.append(name)
        weights.append(w)
    probs = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(probs))
    if abs(w_sum - 1.0) > 1.0e-5:
        raise ValueError(
            f"multi_utility_mix weights must sum to 1.0 (within 1e-5), got {w_sum:.8f} from {spec!r}"
        )
    probs = probs / w_sum
    u4_table = np.asarray([MULTI_UTILITY_PROFILES[nm] for nm in names], dtype=np.float32)
    return names, probs, u4_table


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
    untie_loop_norms: bool = False
    attnres_max_sources: int = MAX_ATTNRES_SOURCES
    pin_prelude_attnres: bool = False
    logit_softcap: float = 18.0
    rms_eps: float = 1.0e-6
    wire_version: int = 6
    enable_s3_equiv: bool = False
    directed_graph_bias: bool = False
    enable_boardmix: bool = False
    enable_cand_direct: bool = False
    enable_actor_q_pub_rank4: bool = False  # ABC-1b: Actor [4, W] on-policy Q_pub rank4 aux head
    enable_draw_cv37_head: bool = False  # VR-3 A6c: PrivQ detached 37-tile next-draw CV head
    critic_perm24: bool = False  # Opt-in PrivQ standalone 24-perm Birkhoff doubly-stochastic V head
    critic_assign4x4: bool = (
        False  # Opt-in PrivQ 4x4 assignment-family permanent critic (Lean 4 Thm 90)
    )
    retro_event_pool: bool = (
        False  # Breakthrough #4: Retrospective Event Pooling on tile tokens 0..33
    )
    retro_event_residual: bool = (
        False  # Report #5 §7.1-7.2: Residual retro_alpha + right-censoring C_f * w_censor
    )
    readout_mode: str = READOUT_MODE_EDIT  # "edit_scorer" or "per_tile" (Mikiri shared readout)
    readout_tile_slots: int = 20  # Supported values: 16 or 20

    def __post_init__(self) -> None:
        if int(self.wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
            raise ValueError(
                f"Unsupported wire_version={self.wire_version!r}; "
                "expected 6 (v7.2), 7 (v7.3), or 8 (v6_ext16)"
            )
        if self.retro_event_residual and (not self.enable_event_gru):
            raise ValueError("retro_event_residual=True requires enable_event_gru=True")
        if self.critic_perm24 and self.critic_assign4x4:
            raise ValueError("critic_perm24=True and critic_assign4x4=True are mutually exclusive")
        if int(self.attnres_max_sources) < 2:
            raise ValueError(f"attnres_max_sources must be >= 2, got {self.attnres_max_sources!r}")
        rm = str(self.readout_mode).strip().lower()
        if rm not in (READOUT_MODE_EDIT, READOUT_MODE_PER_TILE):
            raise ValueError(
                f"Unsupported readout_mode={self.readout_mode!r}; "
                f"expected {READOUT_MODE_EDIT!r} or {READOUT_MODE_PER_TILE!r}"
            )
        if rm != self.readout_mode:
            object.__setattr__(self, "readout_mode", rm)
        if int(self.readout_tile_slots) not in (16, 20):
            raise ValueError(
                f"Unsupported readout_tile_slots={self.readout_tile_slots!r}; expected 16 or 20"
            )

    @property
    def uses_per_tile_readout(self) -> bool:
        return (not self.is_priv_qcritic) and (self.readout_mode == READOUT_MODE_PER_TILE)

    @property
    def uses_critic_perm24(self) -> bool:
        return bool(self.is_priv_qcritic and self.critic_perm24)

    @property
    def uses_critic_assign4x4(self) -> bool:
        return bool(self.is_priv_qcritic and self.critic_assign4x4)

    @property
    def graph_edge_types(self) -> int:
        return GRAPH_EDGE_TYPES_DIRECTED if self.directed_graph_bias else GRAPH_EDGE_TYPES

    @property
    def wire_width(self) -> int:
        return PRIV_WIRE_WIDTH if self.is_priv_qcritic else PUBLIC_WIRE_WIDTH

    @property
    def has_tok_ext(self) -> bool:
        return self.wire_version in (WIRE_VERSION_V73, WIRE_VERSION_V8)

    @property
    def has_cand_feat(self) -> bool:
        return self.wire_version == WIRE_VERSION_V73

    @property
    def uses_v73_scorer(self) -> bool:
        return self.wire_version == WIRE_VERSION_V73

    @property
    def default_max_events(self) -> int:
        return MAX_EVENTS_V73 if self.wire_version == WIRE_VERSION_V73 else MAX_EVENTS_V72

    @property
    def max_events(self) -> int:
        return self.default_max_events

    @property
    def tok_ext_cols(self) -> int:
        return TOK_EXT_COLS_V8 if self.has_tok_ext else 0

    @property
    def cand_feat_cols(self) -> int:
        return CAND_FEAT_COLS_V73 if self.has_cand_feat else 0

    @property
    def is_v73_wire(self) -> bool:
        return self.wire_version == WIRE_VERSION_V73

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

    def norm_key_for_exec(self, exec_l: int, field: str) -> str:
        """Return RMSNorm/QK-Norm parameter key for execution layer `exec_l` (2-regime stationary)."""
        if self.untie_loop_norms and self.loop_pass_for_exec(exec_l) >= 1:
            local_l = (exec_l - self.rec_core_start) % self.rec_core_len
            return f"rec.exec.1.{local_l}.{field}"
        return f"layers.{self.phys_layer_for_exec(exec_l)}.{field}"

    def loop_emb_key_for_exec(
        self,
        exec_l: int,
        available_keys: Collection[str] | None = None,
    ) -> str | None:
        """Return loop-entry embedding key for `exec_l` (clamping to highest trained `k >= 1` for K_test > K_train)."""
        if not self.is_loop_pass_entry(exec_l):
            return None
        lp = self.loop_pass_for_exec(exec_l)
        key = f"rec.loop_emb.{lp}"
        if available_keys is None or key in available_keys:
            return key
        best_le = 0
        best_any = 0
        for k_name in available_keys:
            if k_name.startswith("rec.loop_emb."):
                suf = k_name[len("rec.loop_emb.") :]
                if suf.isdigit():
                    ki = int(suf)
                    if ki >= 1:
                        if ki <= lp and ki > best_le:
                            best_le = ki
                        best_any = max(best_any, ki)
        chosen = best_le if best_le >= 1 else best_any
        return f"rec.loop_emb.{chosen}" if chosen >= 1 else None

    def attnres_q_key_for_exec(
        self,
        sub: int,
        available_keys: Collection[str] | None = None,
    ) -> str:
        """Return AttnRes query key for sublayer `sub` (semantically clamped when K_test != K_train)."""
        if available_keys is None:
            return f"attnres.q.{sub}"
        eff_d = self.eff_depth
        max_q_sub = -1
        for k_name in available_keys:
            if k_name.startswith("attnres.q."):
                suf = k_name[len("attnres.q.") :]
                if suf.isdigit():
                    max_q_sub = max(max_q_sub, int(suf))
        if max_q_sub < 0 or max_q_sub == 2 * eff_d:
            return f"attnres.q.{sub}"
        if sub == 2 * eff_d:
            return f"attnres.q.{max_q_sub}"
        if self.rec_core_len <= 0:
            return f"attnres.q.{min(sub, max_q_sub)}"
        eff_train = max_q_sub // 2
        k_train = max(1, 1 + (eff_train - self.depth) // self.rec_core_len)
        k_test = max(1, self.rec_loops)
        exec_l = sub // 2
        sub_off = sub % 2
        rec_start = self.rec_core_start
        rec_len = self.rec_core_len
        test_rec_end = rec_start + k_test * rec_len
        if exec_l < rec_start:
            mapped_exec = exec_l
        elif exec_l < test_rec_end:
            lp = (exec_l - rec_start) // rec_len
            local_l = (exec_l - rec_start) % rec_len
            mapped_exec = rec_start + min(lp, k_train - 1) * rec_len + local_l
        else:
            coda_idx = exec_l - test_rec_end
            mapped_exec = rec_start + k_train * rec_len + coda_idx
        mapped_sub = min(2 * mapped_exec + sub_off, max_q_sub)
        return f"attnres.q.{mapped_sub}"

    def with_rec_loops(self, k_loops: int) -> V72ModelConfig:
        """Return config with `rec_loops=k_loops` when recurrent, else `self` unchanged."""
        k = int(k_loops)
        if k <= 0 or self.rec_core_len <= 0 or k == self.rec_loops:
            return self
        return replace(self, rec_loops=k)

    def loop_boundary_stage(self, loop_pass: int = 0) -> int | None:
        """Return 2-layer stage index finishing `loop_pass` (`0 <= loop_pass < rec_loops - 1`) if stage-aligned."""
        if (
            self.rec_core_len > 0
            and self.rec_loops > 1
            and (self.rec_core_start % 2) == 0
            and (self.rec_core_len % 2) == 0
            and 0 <= loop_pass < (self.rec_loops - 1)
        ):
            return (self.rec_core_start + (loop_pass + 1) * self.rec_core_len) // 2 - 1
        return None

    @classmethod
    def from_preset(
        cls,
        name: str,
        *,
        is_priv_qcritic: bool = False,
        enable_qboost_4seat: bool = False,
        enable_graph_bias: bool = True,
        wire_version: int | None = None,
        enable_s3_equiv: bool | None = None,
        directed_graph_bias: bool | None = None,
        enable_boardmix: bool = False,
        enable_cand_direct: bool | None = None,
        enable_actor_q_pub_rank4: bool = False,
        enable_draw_cv37_head: bool = False,
        critic_perm24: bool = False,
        critic_assign4x4: bool = False,
        retro_event_pool: bool | None = None,
        retro_event_residual: bool | None = None,
        untie_loop_norms: bool | None = None,
        attnres_max_sources: int | None = None,
        pin_prelude_attnres: bool | None = None,
        readout_mode: str | None = None,
        readout_tile_slots: int | None = None,
    ) -> V72ModelConfig:
        if name not in PRESETS:
            raise ValueError(f"Unknown v7.2 preset {name!r}; valid={sorted(PRESETS)}")
        spec: dict[str, Any] = dict(PRESETS[name])
        if wire_version is not None:
            spec["wire_version"] = int(wire_version)
        else:
            spec.setdefault("wire_version", WIRE_VERSION_V72)
        if enable_s3_equiv is not None:
            spec["enable_s3_equiv"] = bool(enable_s3_equiv)
        if directed_graph_bias is not None:
            spec["directed_graph_bias"] = bool(directed_graph_bias)
        if readout_mode is not None:
            spec["readout_mode"] = str(readout_mode)
        if readout_tile_slots is not None:
            spec["readout_tile_slots"] = int(readout_tile_slots)
        eff_per_tile = (not is_priv_qcritic) and (
            str(spec.get("readout_mode", READOUT_MODE_EDIT)).strip().lower()
            == READOUT_MODE_PER_TILE
        )
        if enable_cand_direct is not None:
            spec["enable_cand_direct"] = bool(enable_cand_direct)
        elif is_priv_qcritic or eff_per_tile:
            spec["enable_cand_direct"] = False
        if untie_loop_norms is not None:
            spec["untie_loop_norms"] = bool(untie_loop_norms)
        if attnres_max_sources is not None:
            spec["attnres_max_sources"] = int(attnres_max_sources)
        if pin_prelude_attnres is not None:
            spec["pin_prelude_attnres"] = bool(pin_prelude_attnres)
        if retro_event_pool is not None:
            spec["retro_event_pool"] = bool(retro_event_pool)
        if retro_event_residual is not None:
            spec["retro_event_residual"] = bool(retro_event_residual)
        return cls(
            preset=name,
            is_priv_qcritic=is_priv_qcritic,
            enable_qboost_4seat=enable_qboost_4seat,
            enable_graph_bias=enable_graph_bias,
            enable_boardmix=bool(enable_boardmix),
            enable_actor_q_pub_rank4=bool(enable_actor_q_pub_rank4),
            enable_draw_cv37_head=bool(enable_draw_cv37_head),
            critic_perm24=bool(critic_perm24),
            critic_assign4x4=bool(critic_assign4x4),
            **spec,
        )


PRESETS: dict[str, dict[str, Any]] = {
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
    "5m_rec": {
        "width": 256,
        "depth": 4,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": True,
        "enable_event_gru": True,
        "rec_core_start": 1,
        "rec_core_len": 2,
        "rec_loops": 2,
    },
    "5m_loop222": {
        "width": 256,
        "depth": 6,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": True,
        "enable_event_gru": True,
        "wire_version": WIRE_VERSION_V73,
        "directed_graph_bias": True,
        "enable_s3_equiv": True,
        "enable_cand_direct": True,
        "rec_core_start": 2,
        "rec_core_len": 2,
        "rec_loops": 2,
        "untie_loop_norms": True,
        "attnres_max_sources": 4,
        "pin_prelude_attnres": True,
    },
    "w384_loop220": {
        "width": 384,
        "depth": 4,
        "heads": 6,
        "ff_dim": 768,
        "enable_attn_res": True,
        "enable_event_gru": True,
        "wire_version": WIRE_VERSION_V73,
        "directed_graph_bias": True,
        "enable_s3_equiv": True,
        "enable_cand_direct": True,
        "rec_core_start": 2,
        "rec_core_len": 2,
        "rec_loops": 2,
        "untie_loop_norms": True,
        "attnres_max_sources": 4,
        "pin_prelude_attnres": True,
    },
    "5m_d8": {
        "width": 256,
        "depth": 8,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": True,
        "enable_event_gru": True,
        "wire_version": WIRE_VERSION_V73,
        "directed_graph_bias": True,
        "enable_s3_equiv": True,
        "enable_cand_direct": True,
        "rec_core_start": 0,
        "rec_core_len": 0,
        "rec_loops": 1,
        "untie_loop_norms": False,
        "attnres_max_sources": 4,
        "pin_prelude_attnres": True,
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


def make_v72_model_config(name: str, **kwargs: Any) -> V72ModelConfig:
    """Convenience factory delegating to `V72ModelConfig.from_preset(name, **kwargs)`."""
    return V72ModelConfig.from_preset(name, **kwargs)


def supports_vertical_vmem_backbone(cfg: V72ModelConfig) -> bool:
    """Return True iff `cfg` matches the vertical VMEM Pallas backbone kernel contract."""
    shape_ok = (
        cfg.width % 128 == 0
        and cfg.ff_dim % 128 == 0
        and cfg.heads % 2 == 0
        and cfg.width == cfg.heads * 64
        and cfg.ff_dim >= cfg.width
    )
    if not shape_ok:
        return False
    if cfg.enable_attn_res:
        eff_d = cfg.eff_depth
        return bool(
            eff_d in (4, 6) or (eff_d >= 8 and eff_d % 2 == 0 and cfg.attnres_max_sources <= 4)
        )
    return bool(cfg.depth in (4, 6) and cfg.rec_loops <= 1)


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
        if (width, depth, ff_dim) == (256, 4, 512) and has_ar:
            return "5m_rec"
        if (width, depth, ff_dim) == (256, 6, 512) and has_ar:
            return "5m_loop222"
        if (width, depth, ff_dim) == (384, 4, 768) and has_ar:
            return "w384_loop220"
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
    if (width, depth, ff_dim) == (256, 8, 512) and has_ar:
        return "5m_d8"
    if (width, depth, ff_dim) == (256, 6, 512):
        return "5m" if has_ar else "5m_clean"
    if (width, depth, ff_dim) == (256, 6, 768) and not has_ar:
        return "6m"
    if (width, depth, ff_dim) == (256, 4, 512) and not has_ar:
        return "4m" if has_gru else "4m_nogru"
    return None


def _ckpt_matches_preset(
    preset_name: str,
    key_set: set[str],
    shapes: Mapping[str, tuple[int, ...]],
    *,
    is_priv_qcritic: bool = False,
) -> bool:
    """Return True iff `preset_name` matches checkpoint `stem.w`, `layers.0.w_down`, depth, and AttnRes queries."""
    if preset_name not in PRESETS:
        return False
    stem_shape = shapes.get("stem.w")
    w_down_shape = shapes.get("layers.0.w_down")
    if not stem_shape or w_down_shape is None or len(w_down_shape) < 2:
        return False
    max_layer_idx = -1
    ar_q_count = 0
    for k in key_set:
        if k.startswith("layers.") and k.endswith(".w_down"):
            mid = k[len("layers.") : -len(".w_down")]
            if mid.isdigit():
                max_layer_idx = max(max_layer_idx, int(mid))
        elif k.startswith("attnres.q.") and k[len("attnres.q.") :].isdigit():
            ar_q_count += 1
    if max_layer_idx < 0:
        return False
    cand = V72ModelConfig.from_preset(preset_name, is_priv_qcritic=is_priv_qcritic)
    if int(stem_shape[0]) != cand.width or int(w_down_shape[1]) != cand.ff_dim:
        return False
    if (max_layer_idx + 1) != cand.depth:
        return False
    expected_ar_q = cand.num_attnres_queries if cand.enable_attn_res else 0
    return ar_q_count == expected_ar_q


def infer_model_cfg_from_ckpt(
    keys: Collection[str],
    shapes: Mapping[str, tuple[int, ...]],
    *,
    preset: str = "auto",
    is_priv_qcritic: bool = False,
    wire_version: int | None = None,
    enable_s3_equiv: bool | None = None,
    enable_qboost_4seat: bool | None = None,
    critic_perm24: bool | None = None,
    critic_assign4x4: bool | None = None,
    retro_event_pool: bool | None = None,
    retro_event_residual: bool | None = None,
    enable_graph_bias: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> V72ModelConfig:
    """Reconstruct a complete `V72ModelConfig` from checkpoint keys, tensor shapes, and metadata."""
    key_set = set(keys)
    preset_norm = str(preset).strip()
    explicit_preset = preset_norm not in ("", "auto")
    if not explicit_preset:
        meta_arch = str(metadata.get("arch", "")).strip() if metadata is not None else ""
        if meta_arch and _ckpt_matches_preset(
            meta_arch, key_set, shapes, is_priv_qcritic=is_priv_qcritic
        ):
            preset_eff = meta_arch
        else:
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
    if wire_version is not None:
        wire_v = int(wire_version)
    else:
        meta_wv_raw = (
            str(metadata.get("wire_version", "") or "").strip() if metadata is not None else ""
        )
        has_v73_scorer_keys = (
            ("scorer.w_cand_feat" in key_set)
            or ("scorer.w_hero_seat" in key_set)
            or ("scorer.chi_geom_emb" in key_set)
        )
        has_stem_ext = "stem.w_ext" in key_set
        if has_v73_scorer_keys:
            wire_v = WIRE_VERSION_V73
        elif has_stem_ext:
            wire_v = WIRE_VERSION_V73 if meta_wv_raw == str(WIRE_VERSION_V73) else WIRE_VERSION_V8
        elif meta_wv_raw.isdigit() and int(meta_wv_raw) in (
            WIRE_VERSION_V72,
            WIRE_VERSION_V73,
            WIRE_VERSION_V8,
        ):
            wire_v = int(meta_wv_raw)
        else:
            wire_v = WIRE_VERSION_V72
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
    has_perm24_key = "critic.w_perm24" in key_set
    meta_perm24 = metadata is not None and str(
        metadata.get("critic_perm24", "")
    ).strip().lower() in ("1", "true", "yes")
    perm24_eff = (
        bool(critic_perm24)
        if critic_perm24 is not None
        else bool(has_perm24_key or (is_priv_qcritic and meta_perm24))
    )
    meta_assign4x4 = metadata is not None and str(
        metadata.get("critic_assign4x4", "")
    ).strip().lower() in ("1", "true", "yes")
    assign4x4_eff = (
        bool(critic_assign4x4)
        if critic_assign4x4 is not None
        else bool(is_priv_qcritic and meta_assign4x4)
    )
    s3_eq_override: bool | None
    if enable_s3_equiv is not None:
        s3_eq_override = bool(enable_s3_equiv)
    elif metadata is not None and "enable_s3_equiv" in metadata:
        s3_eq_override = str(metadata.get("enable_s3_equiv", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
    else:
        s3_eq_override = None

    retro_override: bool | None
    if retro_event_pool is not None:
        retro_override = bool(retro_event_pool)
    elif metadata is not None and "retro_event_pool" in metadata:
        retro_override = str(metadata.get("retro_event_pool", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
    else:
        retro_override = None

    has_retro_res_keys = ("event_gru.retro_alpha" in key_set) or ("event_gru.w_censor" in key_set)
    retro_res_override: bool | None
    if retro_event_residual is not None:
        retro_res_override = bool(retro_event_residual)
    elif has_retro_res_keys:
        retro_res_override = True
    elif metadata is not None and "retro_event_residual" in metadata:
        retro_res_override = str(metadata.get("retro_event_residual", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
    else:
        retro_res_override = None

    base = V72ModelConfig.from_preset(
        preset_eff,
        is_priv_qcritic=is_priv_qcritic,
        enable_qboost_4seat=qb4,
        enable_graph_bias=enable_graph_bias,
        wire_version=wire_v,
        critic_perm24=perm24_eff,
        critic_assign4x4=assign4x4_eff,
    )
    overrides: dict[str, Any] = {}
    if base.enable_event_gru != has_gru:
        overrides["enable_event_gru"] = has_gru
    if explicit_preset and (not has_ar) and base.enable_attn_res:
        overrides["enable_attn_res"] = False
    if s3_eq_override is not None and base.enable_s3_equiv != s3_eq_override:
        overrides["enable_s3_equiv"] = s3_eq_override
    if retro_override is not None and base.retro_event_pool != retro_override:
        overrides["retro_event_pool"] = retro_override
    if retro_res_override is not None and base.retro_event_residual != retro_res_override:
        overrides["retro_event_residual"] = retro_res_override
    if base.directed_graph_bias != directed_gb:
        overrides["directed_graph_bias"] = directed_gb
    if base.enable_boardmix != has_bm:
        overrides["enable_boardmix"] = has_bm
    if base.enable_cand_direct != has_cd:
        overrides["enable_cand_direct"] = has_cd
    meta_rm = str(metadata.get("readout_mode", "")).strip().lower() if metadata is not None else ""
    if (not is_priv_qcritic) and (
        ("readout.w_tile" in key_set) or (meta_rm == READOUT_MODE_PER_TILE)
    ):
        overrides["readout_mode"] = READOUT_MODE_PER_TILE
        wt_sh = shapes.get("readout.w_tile")
        if wt_sh is not None and len(wt_sh) >= 1:
            overrides["readout_tile_slots"] = int(wt_sh[0])
        elif metadata is not None:
            raw_rts = str(metadata.get("readout_tile_slots", "")).strip()
            if raw_rts.isdigit():
                overrides["readout_tile_slots"] = int(raw_rts)
    has_untie_norms = any(k.startswith("rec.exec.1.") for k in key_set)
    if base.rec_core_len > 0 and base.rec_loops > 1 and base.untie_loop_norms != has_untie_norms:
        overrides["untie_loop_norms"] = has_untie_norms
    if metadata is not None:
        raw_max_src = str(metadata.get("attnres_max_sources", "")).strip()
        if raw_max_src.isdigit():
            ms_i = int(raw_max_src)
            if ms_i >= 2 and base.attnres_max_sources != ms_i:
                overrides["attnres_max_sources"] = ms_i
        if "pin_prelude_attnres" in metadata:
            pin_b = str(metadata.get("pin_prelude_attnres", "")).strip().lower() in (
                "1",
                "true",
                "yes",
            )
            if base.pin_prelude_attnres != pin_b:
                overrides["pin_prelude_attnres"] = pin_b
        if "untie_loop_norms" in metadata and not has_untie_norms:
            un_b = str(metadata.get("untie_loop_norms", "")).strip().lower() in (
                "1",
                "true",
                "yes",
            )
            if not un_b and base.untie_loop_norms:
                overrides["untie_loop_norms"] = False
        if "logit_softcap" in metadata:
            raw_sc = str(metadata.get("logit_softcap", "")).strip()
            if raw_sc:
                try:
                    sc_f = float(raw_sc)
                except ValueError:
                    sc_f = None
                if (
                    sc_f is not None
                    and math.isfinite(sc_f)
                    and sc_f >= 0.0
                    and abs(float(base.logit_softcap) - sc_f) > 1.0e-9
                ):
                    overrides["logit_softcap"] = sc_f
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
    entropic_risk_beta: float = 0.0
    multi_utility_mix: str = ""
    ctde_priv_u4: bool = True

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
    critic_l2_init_wd: float = (
        0.0  # >0 => decoupled L2-Init decay toward privq_init (exempts w_sb1/2)
    )
    actor_l2_init_wd: float = 0.0  # >0 => decoupled L2-Init decay toward actor_init
    max_grad_norm: float = 0.5
    nap_w_out_cap: float = 0.0  # >0 => SwiGLU-safe NaP 1-sided L2 ball cap on actor scorer.w_out
    nap_gamma_decay: float = 0.0  # >0 => soft RMSNorm gamma_* decay toward 1.0 past drift thr
    nap_gamma_drift_thr: float = 0.03  # RMS drift threshold before NaP gamma decay triggers
    nap_every: int = 0  # >0 => periodic NaP 2D trunk Frobenius projection every K gens pre-EOG
    nap_target: str = "actor"  # "actor" | "critic" | "both"
    nap_shrink_beta: float = 0.0  # [0, 1) => optional Soft Shrink-and-Perturb during NaP
    nap_start_gen: int = 0  # >=0 => delay NaP norm snapshot & projection until stage_gen > start
    singular_clip_every: int = (
        0  # >0 => periodic SVD SingularClip every K gens pre-EOG (arXiv:2608.18319)
    )
    singular_clip_cmax: float = 2.0  # >=1.0 => clamp singular values into [1/c_max, c_max]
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
    cispo_weight: float = 0.0  # [0, 1] => 0.0 pure PPO/DAPO, 1.0 pure CISPO, (0, 1) blend
    cispo_eps_lo: float = -1.0  # <0 => inherit clip_lo; >=0 => strict (0, 1) CISPO lower clip
    cispo_eps_hi: float = -1.0  # <0 => inherit clip_hi; >=0 => CISPO upper clip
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
    kl_ema_g0: float = (
        0.0  # >0 (with kl_ema_power > 0) => v8 power-law alpha_0 / (1 + g_post / g_0)^p
    )
    kl_ema_forward: bool = True  # Forward-KL EMAgnet (arXiv:2606.23995); False => legacy Reverse-KL
    kl_ref_frozen_bc: bool = (
        False  # True => permanently lock KL ref to frozen BC ckpt (Reverse-KL only)
    )
    kl_bc_beta: float = 0.0  # Pure Zero-RL
    kl_old_beta: float = 0.0
    # Opt-in KL-Cov / Clip-Cov surgical entropy-collapse guard (Cui et al., May 2025, arXiv:2505.22617).
    # Active iff BOTH kl_cov_frac > 0.0 and kl_cov_coef > 0.0 (0.00% overhead when disabled).
    # Penalty/damping is normalized by pg_denom in actor_minibatch_loss (matching l_pg and l_reg).
    kl_cov_frac: float = 0.0
    kl_cov_coef: float = 0.0
    kl_cov_mode: str = "clip_cov"  # "clip_cov" (1-step PG damping), "ema" (D_KL(pi_ema||pi)), or "old" (multi-mb D_KL(pi_old||pi))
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

    # Single-Intervention Pure-V PPO & Natural-Gradient RB Gate (Report #5 §§2-5, default OFF)
    single_interv_eps: float = 0.0
    single_interv_eps_cats: tuple[float, float, float, float] | None = None
    single_interv_hazards: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.50)
    single_interv_min_gate_mass: float = 0.05
    single_interv_min_arm_prob: float = 1.0e-4
    single_interv_require_dama_yaku: bool = True
    single_interv_push_late_only: bool = False
    rb_gate_kappa: float = 0.0
    rb_gate_c_scale: float = 0.25
    rb_gate_delta_z_max: float = 0.25

    # GAE / Q-Boosting / CRN Wall-Luck LOO / Stationary Kyoku-End V_GRP
    gamma: float = 1.0
    gae_lambda: float = 0.95
    gae_lambda_critic: float = 1.0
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
    q_huber_delta: float = 0.0  # >0 => smooth Huber(delta) on Q MSE (0.0 => exact 0.5 * err^2)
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
    ref_reset_early_every: int = 0
    ref_reset_early_until_gen: int = 0
    enable_edm2_ema: bool = False  # EDM2 dual power-function EMA profiles (arXiv:2312.02696)
    edm2_sigmas: tuple[float, ...] = (0.05, 0.10)
    edm2_snap_every: int = 0  # MRG-0: >0 => persist step-tagged EDM2 snapshots for post-hoc synth
    edm2_max_snaps: int = 16  # MRG-0: ring cap on step-tagged EDM2 snapshots

    # Wave-4 Swarm Cleared Upgrades (all default-OFF => 100% bit-identical to A1c..A5 when unset)
    # ABC-1b / ABC-2: Zero-eval-tax Actor-Critic coupling
    actor_qpub_rank4_weight: float = 0.0  # >0 (e.g. 0.05) => ABC-1b Q_pub_rank4 off w_head_8[1:5]
    actor_qpub_p0: float = 0.05  # Soft behavior tail gate min(1, pi_old / p0)
    actor_qpub_mode: str = "beh_p0"  # "beh_p0" (Rao-Blackwellized) | "taken_only"
    actor_vh_priv_blend: float = 0.0  # >0 (e.g. 0.50) => ABC-2 soft PrivV_ema blend into ActorVH
    # VR-3: Strictly zero-bias variance/luck reduction stack (A6a / A6b / A6c)
    imag_deal_anti: bool = (
        False  # 68-swap antithetic paired opening-deal reshuffle (M=8 -> M_eff~11)
    )
    aivat_v28: bool = False  # Pruned collinear 7d/Mr + 9 O(37) Red-5/shanten-neutral/genbutsu cols
    aivat_use_vgrp: bool = False  # Strictly G^-_k-measurable H3GRP2 dV_grp/d_pts Oorasu Jacobian
    aivat_vgrp_ckpt: str = ""  # Optional path to H3GRP2 binary for aivat_use_vgrp
    aivat_oos_shrink: bool = False  # Split lagged OOS shrinkage gate (gamma_chance vs gamma_state)
    vr3_opp_cv_4cat: bool = False  # 4-category joint score-weighted opp_cv inside VR-2 Ridge
    vr3_otb_baseline: bool = False  # Opt-in OTB (2602.07078) post-scan state/Kuba baseline
    draw_cv37_weight: float = 0.0  # >0 (e.g. 0.25) => A6c DrawCV-37 detached next-draw CV head
    draw_cv37_lr_mult: float = 2.0  # Region-B LR mult on detached DrawCV-37 head
    # D3: South-3/4 Oorasu start-state replay (non-heldout lanes, crn_group == 1)
    s34_reset_prob: float = 0.0  # >0 (e.g. 0.50) => seed completed non-heldout lanes from S3/4 pool
    s34_archive_cap: int = 8192
    # MRG-2: Smooth GPA outer Nesterov momentum wrapping Pion (arXiv:2512.17131 Eq. 12)
    actor_gpa_mu_x: float = (
        0.0  # >0 (e.g. 0.9866) => Smooth GPA active iff both mu_x, mu_y in (0,1)
    )
    actor_gpa_mu_y: float = 0.0  # >0 (e.g. 0.65)
    # D2: Coupled asymmetric Huber-bounded SPO (mb >= 2) + dynamic ema_beta ramp
    use_hbspo: bool = False
    hbspo_eps_mult: float = 1.4
    hbspo_r_max: float = 2.0
    ema_beta_start: float = -1.0  # >=0 (e.g. 0.9606) => ramp actor ema_beta_start -> ema_beta
    ema_beta_ramp_gens: int = 640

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
    league_pfsp_lam_shor_start: float = 0.75
    league_pfsp_lam_shor_end: float = 0.95
    league_min_anchor_weight: float = 0.04
    league_min_dynamic_weight: float = 0.0
    league_deficit_draw_prob: float = 0.50
    fork_max_count: int = 0  # 0 = off; 256 = rollout-wide cross-kyoku CRN paired forks (Commit-B+E)
    fork_horizon: int = 16  # Continuation steps per fork branch
    fork_waves: int = 8  # Number of rollout waves across horizon to sample fork roots
    fork_start_gen: int = 0
    fork_ramp_gens: int = 0
    fork_min_critic_ev: float = 0.0
    fork_ban_rii_dama: bool = False
    critic_rollout_weight: float = (
        1.0  # Weight on rollout critic slab once TV is active (0.0 => pure TV terminal critic!)
    )
    tv_every_mb: bool = False  # Run TV terminal critic grad on every (ep, mb), not just last mb
    tv_uniform_train: bool = (
        False  # Uniform p=c_tv training ring capture (zero stratification skew)
    )
    cand_target_stop_grad: bool = False  # Stop-grad CandidateTarget before EditScorer trunk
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
    packed_tok_pub: bool = False  # Opt-in Wave-145 bit-packed tok_pub wire (wire_version in (6, 8))
    v73_new_layer_lr_mult: float = 1.0
    v73_new_layer_warmup_gens: int = 320

    # Frontier Looped Transformer RLTT self-distillation & tied-core Muon LR scaling (default-OFF)
    core_muon_lr_mult: float = 0.0  # 0.0 => auto 1/sqrt(rec_loops) when looped, else 1.0
    loop_kd_weight: float = (
        0.0  # >0 => RLTT intermediate loop self-distillation KL(sg(pi^K) || pi^k)
    )

    # Online Forward-KL Kickstarting from frozen Hydra 7.1.1 teacher (0 overhead when off)
    kickstart_teacher_ckpt: str = ""
    kickstart_beta_start: float = 0.0
    kickstart_temp: float = 1.75
    kickstart_decay_gens: int = 1280
    kickstart_schedule: str = "linear"  # "linear" or "cosine"
    kickstart_suppress_kl_ema: bool = True

    def __post_init__(self) -> None:
        if int(self.wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
            raise ValueError(
                f"Unsupported wire_version={self.wire_version!r}; "
                "expected 6 (v7.2), 7 (v7.3), or 8 (v6_ext16)"
            )
        if self.packed_tok_pub and int(self.wire_version) not in (
            WIRE_VERSION_V72,
            WIRE_VERSION_V8,
        ):
            raise ValueError(
                f"packed_tok_pub=True requires wire_version in (6, 8), got {self.wire_version!r}"
            )
        if self.packed_tok_pub and (
            float(self.frozen_league_frac) > 0.0
            or (
                self.league_table_mix is not None
                and sum(max(float(x), 0.0) for x in self.league_table_mix[1:4]) > 0.0
            )
        ):
            raise ValueError(
                "packed_tok_pub=True does not support frozen league "
                "(set frozen_league_frac=0.0 and league_table_mix=None)"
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
        for _fname in (
            "clip_power",
            "clip_min",
            "kl_ema_power",
            "kl_ema_g0",
            "kl_unif_fwd_scale_end",
            "critic_l2_init_wd",
            "actor_l2_init_wd",
            "q_huber_delta",
            "core_muon_lr_mult",
            "loop_kd_weight",
            "kickstart_beta_start",
        ):
            _fval = float(getattr(self, _fname))
            if (not math.isfinite(_fval)) or _fval < 0.0:
                raise ValueError(
                    f"{_fname} must be finite and >= 0.0, got {getattr(self, _fname)!r}"
                )
        if int(self.ref_reset_every) < 0:
            raise ValueError(f"ref_reset_every must be >= 0, got {self.ref_reset_every!r}")
        if int(self.ref_reset_early_every) < 0:
            raise ValueError(
                f"ref_reset_early_every must be >= 0, got {self.ref_reset_early_every!r}"
            )
        if int(self.ref_reset_early_until_gen) < 0:
            raise ValueError(
                f"ref_reset_early_until_gen must be >= 0, got {self.ref_reset_early_until_gen!r}"
            )
        if self.kl_ref_frozen_bc:
            if self.kl_ema_forward:
                raise ValueError(
                    "kl_ref_frozen_bc=True requires kl_ema_forward=False (Reverse-KL only; "
                    "Forward-KL to BC was empirically falsified at -9.67 PL120 in F5)"
                )
            if int(self.ref_reset_every) > 0 or int(self.ref_reset_early_every) > 0:
                raise ValueError(
                    "kl_ref_frozen_bc=True is mutually exclusive with ref_reset_every > 0 "
                    f"(got ref_reset_every={self.ref_reset_every}, "
                    f"ref_reset_early_every={self.ref_reset_early_every})"
                )
        ks_temp = float(self.kickstart_temp)
        if (not math.isfinite(ks_temp)) or ks_temp <= 0.0:
            raise ValueError(
                f"kickstart_temp must be finite and > 0.0, got {self.kickstart_temp!r}"
            )
        if int(self.kickstart_decay_gens) < 0:
            raise ValueError(
                f"kickstart_decay_gens must be >= 0, got {self.kickstart_decay_gens!r}"
            )
        ks_sched = str(self.kickstart_schedule).strip().lower()
        if ks_sched not in ("linear", "cosine"):
            raise ValueError(
                f"Unsupported kickstart_schedule={self.kickstart_schedule!r}; expected linear|cosine"
            )
        object.__setattr__(self, "kickstart_schedule", ks_sched)
        if (
            float(self.kickstart_beta_start) > 0.0
            and int(self.kickstart_decay_gens) > 0
            and not str(self.kickstart_teacher_ckpt).strip()
        ):
            raise ValueError(
                "kickstart_teacher_ckpt must be non-empty when kickstart_beta_start > 0.0 "
                "and kickstart_decay_gens > 0"
            )
        kl_cov_f = float(self.kl_cov_frac)
        if (not math.isfinite(kl_cov_f)) or kl_cov_f < 0.0 or kl_cov_f > 1.0:
            raise ValueError(
                f"kl_cov_frac must be finite and in [0.0, 1.0], got {self.kl_cov_frac!r}"
            )
        kl_cov_c = float(self.kl_cov_coef)
        if (not math.isfinite(kl_cov_c)) or kl_cov_c < 0.0:
            raise ValueError(f"kl_cov_coef must be finite and >= 0.0, got {self.kl_cov_coef!r}")
        kl_cov_m = str(self.kl_cov_mode).strip().lower()
        if kl_cov_m not in ("clip_cov", "ema", "old"):
            raise ValueError(
                f"Unsupported kl_cov_mode={self.kl_cov_mode!r}; expected clip_cov|ema|old"
            )
        object.__setattr__(self, "kl_cov_mode", kl_cov_m)
        if kl_cov_m == "clip_cov" and kl_cov_c > 1.0:
            raise ValueError(
                f"kl_cov_coef must be in [0.0, 1.0] when kl_cov_mode='clip_cov', "
                f"got {self.kl_cov_coef!r}"
            )
        if (
            kl_cov_m == "old"
            and kl_cov_f > 0.0
            and kl_cov_c > 0.0
            and int(self.ppo_epochs) == 1
            and int(self.num_minibatches) == 1
        ):
            raise ValueError(
                "kl_cov_mode='old' with kl_cov_frac > 0 and kl_cov_coef > 0 is a no-op when "
                "ppo_epochs == 1 and num_minibatches == 1 (grad D_KL(pi_old || pi_new) == 0 at "
                "theta == theta_old); use kl_cov_mode='clip_cov' or 'ema', or set "
                "ppo_epochs > 1 / num_minibatches > 1"
            )
        er_beta = float(self.entropic_risk_beta)
        if (not math.isfinite(er_beta)) or abs(er_beta) > 5.0:
            raise ValueError(
                f"entropic_risk_beta must be finite and in [-5.0, 5.0], "
                f"got {self.entropic_risk_beta!r}"
            )
        if str(self.multi_utility_mix).strip():
            if abs(er_beta) > 0.0:
                raise ValueError(
                    "entropic_risk_beta != 0.0 is mutually exclusive with non-empty "
                    f"multi_utility_mix (got entropic_risk_beta={self.entropic_risk_beta!r}, "
                    f"multi_utility_mix={self.multi_utility_mix!r})"
                )
            parse_multi_utility_mix(self.multi_utility_mix)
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

        si_eps = float(self.single_interv_eps)
        if (not math.isfinite(si_eps)) or si_eps < 0.0 or si_eps >= 0.99:
            raise ValueError(
                f"single_interv_eps must be finite and in [0.0, 0.99), got {self.single_interv_eps!r}"
            )
        if si_eps > 0.0 and float(self.q_beh_commit_floor) > 0.0:
            raise ValueError(
                "single_interv_eps > 0.0 and q_beh_commit_floor > 0.0 are mutually exclusive "
                "(Single-Intervention Pure-V PPO replaces legacy commit-floor V-trace)"
            )
        rb_kappa = float(self.rb_gate_kappa)
        if (not math.isfinite(rb_kappa)) or rb_kappa < 0.0:
            raise ValueError(f"rb_gate_kappa must be finite and >= 0.0, got {self.rb_gate_kappa!r}")
        if rb_kappa > 0.0 and si_eps <= 0.0:
            raise ValueError(
                f"rb_gate_kappa={rb_kappa} requires single_interv_eps > 0.0 (got {si_eps})"
            )
        if rb_kappa > 0.0 and bool(self.kl_ema_forward):
            raise ValueError(
                "rb_gate_kappa > 0.0 requires Reverse-KL (kl_ema_forward=False): "
                "Theorem 87 K_gate is exact ONLY for Reverse-KL"
            )
        if rb_kappa > 0.0:
            aq_s = float(self.alpha_q_start)
            aq_e = float(self.alpha_q_end)
            if (
                bool(self.use_q_boost)
                or (not math.isfinite(aq_s))
                or aq_s > 0.0
                or (not math.isfinite(aq_e))
                or aq_e > 0.0
                or bool(self.adaptive_dr_cstar)
                or bool(self.kuba_baseline)
            ):
                raise ValueError(
                    "rb_gate_kappa > 0.0 requires Pure-V PPO "
                    "(use_q_boost=False, alpha_q_start=0.0, alpha_q_end=0.0, "
                    "adaptive_dr_cstar=False, kuba_baseline=False, dr_control_variate=False) "
                    "per Theorem 87: "
                    f"got use_q_boost={self.use_q_boost!r}, alpha_q_start={self.alpha_q_start!r}, "
                    f"alpha_q_end={self.alpha_q_end!r}, "
                    f"adaptive_dr_cstar={self.adaptive_dr_cstar!r}, "
                    f"kuba_baseline={self.kuba_baseline!r}"
                )
            if bool(self.dr_control_variate):
                # Theorem 87 requires Pure-V PPO (alpha_q == 0, no DR Q-critic term).
                # `dr_control_variate` defaults to True on V72RlConfig and is not exposed
                # as a CLI flag in train_tpu_v72.py; normalize it to False once Pure-V is verified.
                object.__setattr__(self, "dr_control_variate", False)
        if si_eps > 0.0:
            _ = self.to_single_interv_config()

        gae_lc = float(self.gae_lambda_critic)
        if (not math.isfinite(gae_lc)) or gae_lc < 0.0 or gae_lc > 1.0:
            raise ValueError(
                f"gae_lambda_critic must be finite and in [0.0, 1.0], got {self.gae_lambda_critic!r}"
            )
        cispo_w = float(self.cispo_weight)
        if (not math.isfinite(cispo_w)) or cispo_w < 0.0 or cispo_w > 1.0:
            raise ValueError(
                f"cispo_weight must be finite and in [0.0, 1.0], got {self.cispo_weight!r}"
            )
        cispo_elo = float(self.cispo_eps_lo)
        if not math.isfinite(cispo_elo):
            raise ValueError(f"cispo_eps_lo must be finite, got {self.cispo_eps_lo!r}")
        if cispo_elo >= 0.0 and not (0.0 < cispo_elo < 1.0):
            raise ValueError(
                f"cispo_eps_lo must be < 0.0 (inherit clip_lo) or in (0.0, 1.0), "
                f"got {self.cispo_eps_lo!r}"
            )
        cispo_ehi = float(self.cispo_eps_hi)
        if not math.isfinite(cispo_ehi):
            raise ValueError(f"cispo_eps_hi must be finite, got {self.cispo_eps_hi!r}")
        if cispo_w > 0.0 and bool(self.use_hbspo):
            raise ValueError("cispo_weight > 0.0 is mutually exclusive with use_hbspo=True")
        if int(self.nap_every) < 0:
            raise ValueError(f"nap_every must be >= 0, got {self.nap_every!r}")
        nap_tgt = str(self.nap_target).strip().lower()
        if nap_tgt not in ("actor", "critic", "both"):
            raise ValueError(
                f"Unsupported nap_target={self.nap_target!r}; expected actor|critic|both"
            )
        object.__setattr__(self, "nap_target", nap_tgt)
        nap_beta = float(self.nap_shrink_beta)
        if (not math.isfinite(nap_beta)) or nap_beta < 0.0 or nap_beta >= 1.0:
            raise ValueError(
                f"nap_shrink_beta must be finite and in [0.0, 1.0), got {self.nap_shrink_beta!r}"
            )
        if int(self.nap_start_gen) < 0:
            raise ValueError(f"nap_start_gen must be >= 0, got {self.nap_start_gen!r}")
        if int(self.singular_clip_every) < 0:
            raise ValueError(f"singular_clip_every must be >= 0, got {self.singular_clip_every!r}")
        sc_cmax = float(self.singular_clip_cmax)
        if (not math.isfinite(sc_cmax)) or sc_cmax < 1.0:
            raise ValueError(
                f"singular_clip_cmax must be finite and >= 1.0, got {self.singular_clip_cmax!r}"
            )
        if int(self.nap_every) > 0:
            if bool(self.enable_hyperball):
                raise ValueError(
                    "nap_every > 0 is mutually exclusive with enable_hyperball=True "
                    "(conflicting sphere constraints)"
                )
            if float(self.actor_gpa_mu_x) > 0.0 and float(self.actor_gpa_mu_y) > 0.0:
                raise ValueError(
                    "nap_every > 0 is mutually exclusive with Smooth GPA "
                    "(actor_gpa_mu_x > 0 and actor_gpa_mu_y > 0) in Stage-1"
                )
        if int(self.singular_clip_every) > 0:
            if bool(self.enable_hyperball):
                raise ValueError(
                    "singular_clip_every > 0 is mutually exclusive with enable_hyperball=True"
                )
            if float(self.actor_gpa_mu_x) > 0.0 and float(self.actor_gpa_mu_y) > 0.0:
                raise ValueError(
                    "singular_clip_every > 0 is mutually exclusive with Smooth GPA "
                    "(actor_gpa_mu_x > 0 and actor_gpa_mu_y > 0) in Stage-1"
                )

    def to_single_interv_config(self) -> SingleIntervConfig | None:
        """Build validated `SingleIntervConfig` when `single_interv_eps > 0.0`, else `None`."""
        si_eps = float(self.single_interv_eps)
        if si_eps <= 0.0:
            return None
        if self.single_interv_eps_cats is not None:
            ec = tuple(float(e) for e in self.single_interv_eps_cats)
            if len(ec) != 4:
                raise ValueError(
                    f"single_interv_eps_cats must have length 4, got {self.single_interv_eps_cats!r}"
                )
            eps_cats: tuple[float, float, float, float] = (ec[0], ec[1], ec[2], ec[3])
        else:
            scale = si_eps / 0.25
            eps_cats = (0.080 * scale, 0.080 * scale, 0.065 * scale, 0.025 * scale)
        hz = tuple(float(h) for h in self.single_interv_hazards)
        if len(hz) != 4:
            raise ValueError(
                f"single_interv_hazards must have length 4, got {self.single_interv_hazards!r}"
            )
        hazards: tuple[float, float, float, float] = (hz[0], hz[1], hz[2], hz[3])
        return SingleIntervConfig(
            eps_cats=eps_cats,
            hazards=hazards,
            min_gate_mass=float(self.single_interv_min_gate_mass),
            min_arm_prob=float(self.single_interv_min_arm_prob),
            require_dama_yaku=bool(self.single_interv_require_dama_yaku),
            push_require_south_or_oorasu=bool(self.single_interv_push_late_only),
            rb_kappa=float(self.rb_gate_kappa),
            rb_c_scale=float(self.rb_gate_c_scale),
            rb_delta_z_max=float(self.rb_gate_delta_z_max),
        )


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


def attnres_stage_base_slots(
    stage_idx: int,
    max_sources: int = MAX_ATTNRES_SOURCES,
    *,
    pin_prelude: bool = False,
) -> tuple[int, ...]:
    """Return bounded Block-AttnRes base source slots for 2-layer stage `stage_idx`."""
    if stage_idx <= 0:
        return (0,)
    blks = [K_SUBS_PER_BLK * k for k in range(1, stage_idx + 1)]
    max_blks = max(0, int(max_sources) - 2)
    if pin_prelude and max_blks >= 2 and len(blks) > max_blks:
        kept = [K_SUBS_PER_BLK, *blks[-(max_blks - 1) :]]
    elif len(blks) > max_blks:
        kept = blks[-max_blks:] if max_blks > 0 else []
    else:
        kept = blks
    return (0, *kept)


def attnres_source_slots(
    sub: int,
    eff_d: int,
    *,
    max_sources: int = MAX_ATTNRES_SOURCES,
    pin_prelude: bool = False,
) -> list[int]:
    """Return Block-AttnRes source slots (100% bit-identical to legacy when max_sources=8, pin_prelude=False)."""
    if sub == 2 * eff_d:
        blks = list(range(K_SUBS_PER_BLK, 2 * eff_d + 1, K_SUBS_PER_BLK))
        if (2 * eff_d) > 0 and ((2 * eff_d) % K_SUBS_PER_BLK) != 0:
            blks.append(2 * eff_d)
        tail_cap = max(0, int(max_sources) - 1)
        if (
            pin_prelude
            and int(max_sources) >= 4
            and len(blks) > tail_cap
            and K_SUBS_PER_BLK in blks
        ):
            kept = [K_SUBS_PER_BLK, *blks[-(tail_cap - 1) :]]
        elif len(blks) > tail_cap:
            kept = blks[-tail_cap:] if tail_cap > 0 else []
        else:
            kept = blks
        return [0, *kept]
    base = list(
        attnres_stage_base_slots(
            sub // K_SUBS_PER_BLK, max_sources=max_sources, pin_prelude=pin_prelude
        )
    )
    if (sub % K_SUBS_PER_BLK) != 0 and len(base) < int(max_sources):
        base.append(sub)
    return base


def hlgauss_bin_edges() -> jax.Array:
    """Return exact 22 bin edges for 21-bin HL-Gauss on [-24000, +24000]."""
    bw = (HL_GAUSS_MAX - HL_GAUSS_MIN) / float(HL_GAUSS_BINS)
    edges = np.array(
        [HL_GAUSS_MIN + k * bw for k in range(HL_GAUSS_BINS)] + [HL_GAUSS_MAX],
        dtype=np.float32,
    )
    return jnp.asarray(edges, dtype=jnp.float32)
