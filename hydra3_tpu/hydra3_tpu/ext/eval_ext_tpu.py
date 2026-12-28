"""Unified Double-Buffered Ping/Pong Canonical 8,192g TPU External Evaluator (ADR-V72-054).

Supports all 4 canonical opponents natively on TPU v6e-1 with zero local RTX 5070 dependency:
  - `mortal0308` (FP32 default, or TF32/BF16) via `hydra3_tpu.ext.mortal_net`
  - `epsilon760` (TF32 default, or FP32/BF16) via `hydra3_tpu.ext.epsilon_net`
  - `v71`        (Hydra 7.1.1 BF16 default, or TF32/FP32) via `hydra3_tpu.ext.hydra711_net`
  - `v72`        (Hydra 7.2 BF16 Pallas Tier-2) via `hydra3_tpu.model` / `eval_tpu`

Provides:
  - Exact 1:1 CUDA statistical certification (`v72_eval_stats.cpp` + `v72_eval_stats_aivat.cpp`):
    K=8 cross-fitted simplex-preserving zero-intercept 20-ch AIVAT ridge with Sherman-Morrison
    LOO-PRESS, exact Student-t 95% CIs, Welch-Satterthwaite bidirectional df, Anytime-Valid
    AsympCS 95% bounds, Delta-Method Stable Dan SEs, Hotelling T^2 omnibus zero-bias guard,
    Hausman drift z, pure 1v3 `combat` + `combat_3v1` + `combat_all`, and 100% ClearML-compatible
    JSON output (`scripts/v72_clearml_eval_log.py` / `v7/v7.2/infra/clearml_v72_tailer.py`).
  - Double-buffered 2-cohort CPU||TPU ping-pong engine overlapping multi-threaded C++ host
    step/obs/SP encoding (`ThreadPoolExecutor(max_workers=1)`) with async TPU JIT execution.
  - Fixed static `B_nn` buckets (`128 / 256 / 384 / 512 / 576|640 / 1024`) for zero XLA recompiles.
  - Optional steady-state XProf capture (`profile_xprof_dir`).
"""

from __future__ import annotations

import contextlib
import functools
import gc
import importlib
import inspect
import json
import math
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open

from ..config import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    KernelBackend,
    V72ModelConfig,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
    wire_has_cand_feat,
    wire_has_tok_ext,
)
from ..eval_tpu import (
    EvalInferParams,
    eval_infer_params_to_dict,
    pack_eval_infer_params,
)
from ..kernels.dispatch import make_kernel_ops
from ..model import ParamsDict, forward_model
from ..safetensors_io import ensure_v73_wire_params, init_model_params, load_safetensors_params
from .hydra711_net import (
    V71_ACTION_WIDTH,
    V71_MAX_LEGAL_CANDS,
    V71_SEQ_LEN,
    V71_TOKEN_WIDTH,
    hydra711_forward_batch,
    load_hydra711_params_and_config,
    pack_hydra711_params,
)
from .hydra711_rollout_vmem import (
    V711_DEPTH,
    V711_FF,
    V711_HEADS,
    V711_WIDTH,
    Hydra711ScorerVmemWeights,
    Hydra711VmemWeights,
    pack_hydra711_scorer_vmem_weights,
    pack_hydra711_vmem_weights,
)
from .mortal_net import (
    MORTAL_ACT_SPACE,
    MORTAL_IN_CH,
    MORTAL_PACKED_BIN_WORDS,
    MORTAL_PACKED_CONT_CH,
    MORTAL_SEQ_LEN,
)
from .replay_logger import ReplayLogger

# Exact constants matching hydra3_cpp/src/v72_eval_stats_internal.hpp
AIVAT_CHANNELS: int = 20
AIVAT_MIN_QUADS_PER_DIR: int = 64
K_Z95: float = 1.9599639845400542
K_HOTELLING_BIAS_FAIL_P: float = 1.0e-4
K_PL_NORM_W: np.ndarray = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64)
K_PL_RAW_W: np.ndarray = np.array([0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0], dtype=np.float64)
K_MR_W: np.ndarray = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
K_PT7D_W: np.ndarray = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float64)
K_PT9D_W: np.ndarray = np.array([90.0, 45.0, 0.0, -165.0], dtype=np.float64)
K_RIDGE_GAMMAS: tuple[float, ...] = (
    0.003,
    0.01,
    0.03,
    0.1,
    0.3,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
)
K_EVAL_COMBAT_SLOTS: int = 31

VALID_OPP_TYPES: frozenset[str] = frozenset({"mortal0308", "epsilon760", "v71", "v72"})


@runtime_checkable
class ExtEvalPool(Protocol):
    """Exact nanobind C++ host pool contract to wire in `hydra3_tpu/cpp/mahcu_tpu_nb.cpp`.

    All `step_and_prepare_*` and `prepare_cohort_initial` methods MUST release the Python GIL
    while running multi-threaded C++ MahCu stepping, AIVAT accumulation, combat telemetry,
    continuous refill, and opponent-specific feature/SP encoding on the specified `cohort` slab.
    Because cohorts 0 and 1 own strictly disjoint C++ state/output slabs, the background host
    thread safely processes Cohort B while TPU executes JAX JIT inference on Cohort A.
    """

    @property
    def batch_per_cohort(self) -> int: ...

    @property
    def num_cohorts(self) -> int: ...

    def reset_ext_eval(
        self,
        seed: int,
        total_games: int,
        bidirectional: bool = True,
        indep_dir_seeds: bool = True,
        use_aivat: bool = True,
        opp_type: str = "mortal0308",
        hero_wire_version: int | None = None,
        opp_wire_version: int | None = None,
    ) -> None: ...

    def prepare_cohort_initial(
        self,
        cohort: int,
        b_hero_buckets: Sequence[int],
        b_opp_buckets: Sequence[int],
    ) -> dict[str, Any]: ...

    def check_mortal_pass2(
        self,
        cohort: int,
        opp_act46_p1: np.ndarray,
        b_p2_buckets: Sequence[int],
    ) -> dict[str, Any]: ...

    def step_and_prepare_mortal(
        self,
        cohort: int,
        hero_cand_idx: np.ndarray | None,
        opp_act46_p1: np.ndarray | None,
        opp_act46_p2: np.ndarray | None,
        b_hero_buckets: Sequence[int],
        b_opp_buckets: Sequence[int],
    ) -> dict[str, Any]: ...

    def step_and_prepare_epsilon(
        self,
        cohort: int,
        hero_cand_idx: np.ndarray | None,
        opp_cand_idx: np.ndarray | None,
        b_hero_buckets: Sequence[int],
        b_opp_buckets: Sequence[int],
    ) -> dict[str, Any]: ...

    def step_and_prepare_v71(
        self,
        cohort: int,
        hero_cand_idx: np.ndarray | None,
        opp_cand_idx: np.ndarray | None,
        b_hero_buckets: Sequence[int],
        b_opp_buckets: Sequence[int],
    ) -> dict[str, Any]: ...

    def step_and_prepare_v72(
        self,
        cohort: int,
        hero_cand_idx: np.ndarray | None,
        opp_cand_idx: np.ndarray | None,
        b_hero_buckets: Sequence[int],
        b_opp_buckets: Sequence[int],
    ) -> dict[str, Any]: ...

    def get_finished_quad_aivat_and_combat(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ExtEvalConfig:
    """Configuration for canonical TPU external evaluation matching CUDA `V72EvalConfig`."""

    cand_ckpt: str
    opp_type: str
    opp_ckpt: str
    cand_arch: str = "14m"
    cand_type: str = "v72"
    cand_prec: str = "bf16"
    opp_arch: str = "14m"
    opp_prec: str = "auto"
    opp_fp32: bool = False
    tables_dir: str = "mahcu/assets"
    games: int = 8192
    cohort_batch: int = 1024
    nn_buckets: tuple[int, ...] = ()
    p2_buckets: tuple[int, ...] = (32, 128)
    seed: int = 91000
    bidirectional: bool = True
    indep_dir_seeds: bool = True
    use_aivat: bool = True
    uma_lambda: float = 8.5
    utility_mode: str = "arena"
    kernel_backend: KernelBackend = "tier2"
    num_threads: int = 0
    max_ticks: int = 0
    json_out: str = ""
    profile_xprof_dir: str = ""
    profile_xprof_start_tick: int = 20
    profile_xprof_ticks: int = 40
    cand_temp: float = 0.0
    opp_temp: float = 0.0
    cand_wire_version: int = WIRE_VERSION_V72
    opp_wire_version: int = WIRE_VERSION_V72
    warmup_on_cpu: bool = False
    dump_replays_out: str = ""
    dump_replays_games: int = 0
    enable_agari_certified: bool = False
    dual_agari_report: bool = False
    cand_rec_loops: int = 0
    cand_ckpts: tuple[str, ...] = ()
    ktest_diag_json: str = ""

    def resolve_opp_prec(self) -> tuple[str, bool]:
        """Resolve `(opp_prec_str, opp_fp32_bool)` matching CUDA `v72_eval.cu` defaults.

        Defaults:
          - `mortal0308`: `"fp32"` (strictly certified FP32 unless explicitly overridden)
          - `epsilon760`: `"tf32"` (99.7% FP32 parity at ~3.7x faster GEMM)
          - `v71` / `v72`: `"bf16"` (native BF16 MXU)
        """
        ot = str(self.opp_type).strip().lower()
        p = str(self.opp_prec).strip().lower() or "auto"
        if p not in ("auto", "fp32", "tf32", "bf16"):
            raise ValueError(f"Unsupported opp_prec={self.opp_prec!r} for opp_type={ot!r}")
        if self.opp_fp32:
            if p not in ("auto", "fp32"):
                raise ValueError(
                    f"Conflicting opp_fp32=True and opp_prec={self.opp_prec!r}; "
                    "pass opp_prec='fp32' or 'auto' when setting opp_fp32=True"
                )
            p = "fp32"
        elif p == "auto":
            if ot == "mortal0308":
                p = "fp32"
            elif ot == "epsilon760":
                p = "tf32"
            else:
                p = "bf16"
        if ot == "v72" and p != "bf16":
            raise ValueError(
                f"Unsupported opp_prec={p!r} for opp_type='v72' on TPU (only 'bf16' is supported)"
            )
        return p, (p == "fp32")

    def resolve_buckets(self, cohort_batch: int | None = None) -> tuple[int, ...]:
        """Return ascending static `B_nn` capacities guaranteeing zero mid-eval XLA recompiles."""
        b_c = int(cohort_batch if cohort_batch is not None else self.cohort_batch)
        if b_c <= 0:
            raise ValueError(f"cohort_batch must be positive, got {b_c}")
        if self.nn_buckets:
            vals = [int(x) for x in self.nn_buckets]
            if any(v <= 0 for v in vals):
                raise ValueError(
                    f"nn_buckets entries must be positive integers, got {self.nn_buckets!r}"
                )
            raw = sorted(set(vals))
            if raw[-1] < b_c:
                raw.append(b_c)
            return tuple(raw)
        return default_nn_buckets(b_c, self.opp_type)

    def resolve_p2_buckets(self) -> tuple[int, ...]:
        """Validate and return ascending positive Pass-2 batch capacities for Mortal."""
        vals = [int(x) for x in self.p2_buckets]
        if not vals or any(v <= 0 for v in vals):
            raise ValueError(
                f"p2_buckets must be a non-empty sequence of positive integers, "
                f"got {self.p2_buckets!r}"
            )
        return tuple(sorted(set(vals)))

    def validate(self) -> None:
        """Fail closed on unsupported non-default CLI/config knobs before running evaluation."""
        ot = str(self.opp_type).strip().lower()
        if ot not in VALID_OPP_TYPES:
            raise ValueError(
                f"Unsupported opp_type={self.opp_type!r}; valid={sorted(VALID_OPP_TYPES)}"
            )
        ct = str(self.cand_type).strip().lower()
        if ct != "v72":
            raise ValueError(
                f"Unsupported cand_type={self.cand_type!r} on TPU (only 'v72' is supported)"
            )
        cp = str(self.cand_prec).strip().lower()
        if cp != "bf16":
            raise ValueError(
                f"Unsupported cand_prec={self.cand_prec!r} on TPU (only 'bf16' is supported)"
            )
        c_temp = float(self.cand_temp)
        if (not math.isfinite(c_temp)) or c_temp < 0.0 or c_temp > 1.0e-4:
            raise ValueError(
                f"Unsupported cand_temp={self.cand_temp!r} on TPU "
                "(only greedy evaluation with cand_temp <= 1e-4 is supported)"
            )
        o_temp = float(self.opp_temp)
        if (not math.isfinite(o_temp)) or o_temp < 0.0 or o_temp > 1.0e-4:
            raise ValueError(
                f"Unsupported opp_temp={self.opp_temp!r} on TPU "
                "(only greedy evaluation with opp_temp <= 1e-4 is supported)"
            )
        if int(self.games) <= 0:
            raise ValueError(f"games must be positive, got {self.games}")
        if int(self.cohort_batch) <= 0:
            raise ValueError(f"cohort_batch must be positive, got {self.cohort_batch}")
        if int(self.max_ticks) < 0:
            raise ValueError(f"max_ticks must be >= 0 (0=auto-scale), got {self.max_ticks}")
        if int(self.dump_replays_games) < 0:
            raise ValueError(
                f"dump_replays_games must be >= 0 (0=disabled), got {self.dump_replays_games}"
            )
        if int(self.cand_rec_loops) < 0:
            raise ValueError(
                f"cand_rec_loops must be >= 0 (0=checkpoint K_train), got {self.cand_rec_loops}"
            )
        if int(self.cand_wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
            raise ValueError(
                f"cand_wire_version must be {WIRE_VERSION_V72}, {WIRE_VERSION_V73}, or "
                f"{WIRE_VERSION_V8}, got {self.cand_wire_version}"
            )
        if int(self.opp_wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
            raise ValueError(
                f"opp_wire_version must be {WIRE_VERSION_V72}, {WIRE_VERSION_V73}, or "
                f"{WIRE_VERSION_V8}, got {self.opp_wire_version}"
            )
        um = str(self.utility_mode).strip().lower()
        if um not in ("arena", "tenhou", "mean_rank"):
            raise ValueError(
                f"Unsupported utility_mode={self.utility_mode!r}; "
                "valid=('arena', 'tenhou', 'mean_rank')"
            )
        self.resolve_opp_prec()
        self.resolve_buckets()
        self.resolve_p2_buckets()


def default_nn_buckets(cohort_batch: int, opp_type: str = "") -> tuple[int, ...]:
    """Static `B_nn` buckets covering `[1, cohort_batch]` with tight 32/64 and 384/576/640 steps."""
    b = max(1, int(cohort_batch))
    ot = str(opp_type).strip().lower()
    if b >= 1024:
        mid = 640 if ot == "mortal0308" else 576
        base = [32, 64, 128, 256, 384, 512, mid, 1024]
        if b > 1024:
            base.append(b)
        return tuple(base)
    if b >= 512:
        if b == 512:
            return (32, 64, 128, 256, 384, 512)
        mid = 640 if ot == "mortal0308" else 576
        if b > mid:
            return (32, 64, 128, 256, 384, 512, mid, b)
        return (32, 64, 128, 256, 384, 512, b)
    if b >= 256:
        return (32, 64, 128, 256) if b == 256 else (32, 64, 128, 256, b)
    if b >= 128:
        return (32, 64, 128) if b == 128 else (32, 64, 128, b)
    return (b,)


@dataclass
class QuadEvalRecord:
    """One 4-seat duplicate-deal CRN quad observation (`v72_eval_stats.hpp:27-31`)."""

    p: np.ndarray  # float64[4] finish rates (sum == 1.0)
    mean_score: float = 25000.0
    cv: np.ndarray = field(default_factory=lambda: np.zeros(AIVAT_CHANNELS, dtype=np.float64))


@dataclass
class EvalAivatFitDiag:
    """Out-of-fold AIVAT ridge diagnostics (`v72_eval.hpp:71-74`)."""

    oof_r2: float = 0.0
    best_lambda: float = -1.0


@dataclass
class EvalCombatCounts:
    """31 exact kyoku/hanchan combat, Oorasu, and Report #6 §18.5 Avoid4 counters."""

    kyokus: int = 0
    wins: int = 0
    tsumos: int = 0
    dealins: int = 0
    riichis: int = 0
    calls: int = 0
    dama_wins: int = 0
    win_pts_sum: int = 0
    dealin_pts_sum: int = 0
    oorasu_4th_wins: int = 0
    cert_bottom_wins: int = 0
    s1_2nd_count: int = 0
    s1_2nd_to_4th_count: int = 0
    s4_4th_count: int = 0
    s4_4th_escape_count: int = 0
    # Deep Report #6 §18.5 — 5-Bucket Avoid4 Diagnostic (slots 15..30; Bucket 2 uses 13..14)
    s1_3rd_count: int = 0
    s1_3rd_to_4th_count: int = 0
    kyoku_2nd3rd_count: int = 0
    kyoku_2nd3rd_to_4th_count: int = 0
    s4_2nd3rd_count: int = 0
    s4_2nd3rd_to_4th_count: int = 0
    non1st_wins: int = 0
    win_no_rank_improve: int = 0
    oorasu_non1st_wins: int = 0
    oorasu_win_no_rank_improve: int = 0
    dealer_kyokus: int = 0
    dealer_ext: int = 0
    dealer_4th_kyokus: int = 0
    dealer_4th_ext: int = 0
    dealin_rank_drop: int = 0
    dealin_drop_to_4th: int = 0

    @classmethod
    def from_array(cls, raw: Sequence[int] | np.ndarray | None) -> EvalCombatCounts:
        if raw is None:
            return cls()
        arr = [int(x) for x in raw]
        if len(arr) < K_EVAL_COMBAT_SLOTS:
            arr.extend([0] * (K_EVAL_COMBAT_SLOTS - len(arr)))
        return cls(
            kyokus=arr[0],
            wins=arr[1],
            tsumos=arr[2],
            dealins=arr[3],
            riichis=arr[4],
            calls=arr[5],
            dama_wins=arr[6],
            win_pts_sum=arr[7],
            dealin_pts_sum=arr[8],
            oorasu_4th_wins=arr[9],
            cert_bottom_wins=arr[10],
            s1_2nd_count=arr[11],
            s1_2nd_to_4th_count=arr[12],
            s4_4th_count=arr[13],
            s4_4th_escape_count=arr[14],
            s1_3rd_count=arr[15],
            s1_3rd_to_4th_count=arr[16],
            kyoku_2nd3rd_count=arr[17],
            kyoku_2nd3rd_to_4th_count=arr[18],
            s4_2nd3rd_count=arr[19],
            s4_2nd3rd_to_4th_count=arr[20],
            non1st_wins=arr[21],
            win_no_rank_improve=arr[22],
            oorasu_non1st_wins=arr[23],
            oorasu_win_no_rank_improve=arr[24],
            dealer_kyokus=arr[25],
            dealer_ext=arr[26],
            dealer_4th_kyokus=arr[27],
            dealer_4th_ext=arr[28],
            dealin_rank_drop=arr[29],
            dealin_drop_to_4th=arr[30],
        )

    def __add__(self, other: EvalCombatCounts) -> EvalCombatCounts:
        return EvalCombatCounts(
            kyokus=self.kyokus + other.kyokus,
            wins=self.wins + other.wins,
            tsumos=self.tsumos + other.tsumos,
            dealins=self.dealins + other.dealins,
            riichis=self.riichis + other.riichis,
            calls=self.calls + other.calls,
            dama_wins=self.dama_wins + other.dama_wins,
            win_pts_sum=self.win_pts_sum + other.win_pts_sum,
            dealin_pts_sum=self.dealin_pts_sum + other.dealin_pts_sum,
            oorasu_4th_wins=self.oorasu_4th_wins + other.oorasu_4th_wins,
            cert_bottom_wins=self.cert_bottom_wins + other.cert_bottom_wins,
            s1_2nd_count=self.s1_2nd_count + other.s1_2nd_count,
            s1_2nd_to_4th_count=self.s1_2nd_to_4th_count + other.s1_2nd_to_4th_count,
            s4_4th_count=self.s4_4th_count + other.s4_4th_count,
            s4_4th_escape_count=self.s4_4th_escape_count + other.s4_4th_escape_count,
            s1_3rd_count=self.s1_3rd_count + other.s1_3rd_count,
            s1_3rd_to_4th_count=self.s1_3rd_to_4th_count + other.s1_3rd_to_4th_count,
            kyoku_2nd3rd_count=self.kyoku_2nd3rd_count + other.kyoku_2nd3rd_count,
            kyoku_2nd3rd_to_4th_count=(
                self.kyoku_2nd3rd_to_4th_count + other.kyoku_2nd3rd_to_4th_count
            ),
            s4_2nd3rd_count=self.s4_2nd3rd_count + other.s4_2nd3rd_count,
            s4_2nd3rd_to_4th_count=self.s4_2nd3rd_to_4th_count + other.s4_2nd3rd_to_4th_count,
            non1st_wins=self.non1st_wins + other.non1st_wins,
            win_no_rank_improve=self.win_no_rank_improve + other.win_no_rank_improve,
            oorasu_non1st_wins=self.oorasu_non1st_wins + other.oorasu_non1st_wins,
            oorasu_win_no_rank_improve=(
                self.oorasu_win_no_rank_improve + other.oorasu_win_no_rank_improve
            ),
            dealer_kyokus=self.dealer_kyokus + other.dealer_kyokus,
            dealer_ext=self.dealer_ext + other.dealer_ext,
            dealer_4th_kyokus=self.dealer_4th_kyokus + other.dealer_4th_kyokus,
            dealer_4th_ext=self.dealer_4th_ext + other.dealer_4th_ext,
            dealin_rank_drop=self.dealin_rank_drop + other.dealin_rank_drop,
            dealin_drop_to_4th=self.dealin_drop_to_4th + other.dealin_drop_to_4th,
        )


def combat_counts_to_dict(c: EvalCombatCounts) -> dict[str, Any]:
    """Convert `EvalCombatCounts` to exact CUDA `write_eval_json` `combat` dictionary."""

    def _div(num: int, den: int) -> float:
        return (float(num) / float(den)) if den > 0 else 0.0

    riichi_r = _div(c.riichis, c.kyokus)
    call_r = _div(c.calls, c.kyokus)
    s1_2nd3rd = int(c.s1_2nd_count) + int(c.s1_3rd_count)
    s1_2nd3rd_to_4th = int(c.s1_2nd_to_4th_count) + int(c.s1_3rd_to_4th_count)
    dealin_non_rank_drop = max(0, int(c.dealins) - int(c.dealin_rank_drop))
    return {
        "rate_basis": "per_kyoku",
        "kyokus": int(c.kyokus),
        "wins": int(c.wins),
        "tsumos": int(c.tsumos),
        "dealins": int(c.dealins),
        "riichis": int(c.riichis),
        "calls": int(c.calls),
        "dama_wins": int(c.dama_wins),
        "oorasu_4th_wins": int(c.oorasu_4th_wins),
        "cert_bottom_wins": int(c.cert_bottom_wins),
        "s1_2nd_count": int(c.s1_2nd_count),
        "s1_2nd_to_4th_count": int(c.s1_2nd_to_4th_count),
        "s4_4th_count": int(c.s4_4th_count),
        "s4_4th_escape_count": int(c.s4_4th_escape_count),
        "win_rate": _div(c.wins, c.kyokus),
        "tsumo_rate": _div(c.tsumos, c.kyokus),
        "dealin_rate": _div(c.dealins, c.kyokus),
        "riichi_rate": riichi_r,
        "riichi_per_kyoku": riichi_r,
        "call_rate": call_r,
        "fuuro_per_kyoku": call_r,
        "dama_rate": _div(c.dama_wins, c.wins),
        "avg_win_pts": _div(c.win_pts_sum, c.wins),
        "avg_dealin_pts": _div(c.dealin_pts_sum, c.dealins),
        "cert_bottom_win_share": _div(c.cert_bottom_wins, c.oorasu_4th_wins),
        "s1_2nd_to_4th_rate": _div(c.s1_2nd_to_4th_count, c.s1_2nd_count),
        "s4_4th_escape_rate": _div(c.s4_4th_escape_count, c.s4_4th_count),
        "avoid4_buckets": {
            "b1_entry_4th": {
                "s1_2nd_count": int(c.s1_2nd_count),
                "s1_2nd_to_4th_count": int(c.s1_2nd_to_4th_count),
                "s1_2nd_to_4th_rate": _div(c.s1_2nd_to_4th_count, c.s1_2nd_count),
                "s1_3rd_count": int(c.s1_3rd_count),
                "s1_3rd_to_4th_count": int(c.s1_3rd_to_4th_count),
                "s1_3rd_to_4th_rate": _div(c.s1_3rd_to_4th_count, c.s1_3rd_count),
                "s1_2nd3rd_count": s1_2nd3rd,
                "s1_2nd3rd_to_4th_count": s1_2nd3rd_to_4th,
                "s1_2nd3rd_to_4th_rate": _div(s1_2nd3rd_to_4th, s1_2nd3rd),
                "kyoku_2nd3rd_count": int(c.kyoku_2nd3rd_count),
                "kyoku_2nd3rd_to_4th_count": int(c.kyoku_2nd3rd_to_4th_count),
                "kyoku_2nd3rd_to_4th_rate": _div(c.kyoku_2nd3rd_to_4th_count, c.kyoku_2nd3rd_count),
                "s4_2nd3rd_count": int(c.s4_2nd3rd_count),
                "s4_2nd3rd_to_4th_count": int(c.s4_2nd3rd_to_4th_count),
                "s4_2nd3rd_to_4th_rate": _div(c.s4_2nd3rd_to_4th_count, c.s4_2nd3rd_count),
            },
            "b2_oorasu_escape": {
                "s4_4th_count": int(c.s4_4th_count),
                "s4_4th_escape_count": int(c.s4_4th_escape_count),
                "s4_4th_escape_rate": _div(c.s4_4th_escape_count, c.s4_4th_count),
                "oorasu_4th_wins": int(c.oorasu_4th_wins),
                "cert_bottom_wins": int(c.cert_bottom_wins),
                "cert_bottom_win_share": _div(c.cert_bottom_wins, c.oorasu_4th_wins),
            },
            "b3_wins_no_rank_gain": {
                "non1st_wins": int(c.non1st_wins),
                "win_no_rank_improve": int(c.win_no_rank_improve),
                "win_no_rank_improve_rate": _div(c.win_no_rank_improve, c.non1st_wins),
                "oorasu_non1st_wins": int(c.oorasu_non1st_wins),
                "oorasu_win_no_rank_improve": int(c.oorasu_win_no_rank_improve),
                "oorasu_win_no_rank_improve_rate": _div(
                    c.oorasu_win_no_rank_improve, c.oorasu_non1st_wins
                ),
            },
            "b4_dealer_extension": {
                "dealer_kyokus": int(c.dealer_kyokus),
                "dealer_ext": int(c.dealer_ext),
                "dealer_ext_rate": _div(c.dealer_ext, c.dealer_kyokus),
                "dealer_4th_kyokus": int(c.dealer_4th_kyokus),
                "dealer_4th_ext": int(c.dealer_4th_ext),
                "dealer_4th_ext_rate": _div(c.dealer_4th_ext, c.dealer_4th_kyokus),
            },
            "b5_dealin_rank_impact": {
                "dealins": int(c.dealins),
                "dealin_rank_drop": int(c.dealin_rank_drop),
                "dealin_non_rank_drop": dealin_non_rank_drop,
                "dealin_drop_to_4th": int(c.dealin_drop_to_4th),
                "dealin_rank_drop_share": _div(c.dealin_rank_drop, c.dealins),
                "dealin_non_rank_drop_share": _div(dealin_non_rank_drop, c.dealins),
                "dealin_drop_to_4th_share": _div(c.dealin_drop_to_4th, c.dealins),
                "dealin_rank_drop_per_kyoku": _div(c.dealin_rank_drop, c.kyokus),
                "dealin_drop_to_4th_per_kyoku": _div(c.dealin_drop_to_4th, c.kyokus),
            },
        },
    }


def decompose_pl120_thresholds(rank_rates: Sequence[float]) -> dict[str, float]:
    """Exact 3-threshold PL120 decomposition (Deep Report #5 §1.1, Lean 4 Theorem 89).

    Given 4-element rank probabilities `p = [p1, p2, p3, p4]` summing to 1:
      - `pl120_first  =   40.0 * (p1 - 0.25)`
      - `pl120_top2   =   60.0 * ((p1 + p2) - 0.50)`
      - `pl120_avoid4 = -120.0 * (p4 - 0.25)`
      - `pl120_total  = pl120_first + pl120_top2 + pl120_avoid4`
                      == 90*p1 + 50*p2 - 10*p3 - 130*p4 == 120 * (K_PL_RAW_W @ p).
    """
    if isinstance(rank_rates, (str, bytes, bytearray)):
        raise TypeError("rank_rates must be a 4-element numeric sequence, not str/bytes")
    try:
        items = list(rank_rates)
    except TypeError as exc:
        raise TypeError(
            f"rank_rates must be a 4-element sequence, got {type(rank_rates).__name__}"
        ) from exc
    if len(items) != 4:
        raise ValueError(f"Expected 4-element rank_rates, got length {len(items)}")

    probs: list[float] = []
    for idx, raw_val in enumerate(items):
        if isinstance(raw_val, bool):
            raise TypeError(f"rank_rates[{idx}] must be a real number, got bool")
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"rank_rates[{idx}] is not a scalar float: {raw_val!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"rank_rates[{idx}] is non-finite: {val!r}")
        probs.append(val)

    p1, p2, p3, p4 = probs
    pl120_first = 40.0 * (p1 - 0.25)
    pl120_top2 = 60.0 * ((p1 + p2) - 0.50)
    pl120_avoid4 = -120.0 * (p4 - 0.25)
    pl120_total = pl120_first + pl120_top2 + pl120_avoid4
    pl120_direct = 90.0 * p1 + 50.0 * p2 - 10.0 * p3 - 130.0 * p4
    identity_abs_err = abs(pl120_total - pl120_direct)

    def _clean_zero(v: float) -> float:
        return 0.0 if v == 0.0 else float(v)

    return {
        "pl120_first": _clean_zero(pl120_first),
        "pl120_top2": _clean_zero(pl120_top2),
        "pl120_avoid4": _clean_zero(pl120_avoid4),
        "pl120_total": _clean_zero(pl120_total),
        "identity_abs_err": _clean_zero(identity_abs_err),
    }


@dataclass
class EvalMetricsBlock:
    """Exact mirror of `hydra3::v72::EvalMetricsBlock` (`v72_eval_stats.hpp:33-91`)."""

    quads_completed: int = 0
    games_completed: int = 0
    mean_rank: float = 2.5
    mean_rank_se: float = 0.0
    mean_pt: float = 0.0
    mean_pt_se: float = 0.0
    pt_7d: float = 0.0
    pt_7d_se: float = 0.0
    pt_9d: float = -7.5
    pt_9d_rel: float = 0.0
    pt_9d_se: float = 0.0
    stable_dan_houou: float = 7.0
    stable_dan_houou_se: float = 0.0
    stable_dan_tokujou: float = 5.0
    stable_dan_tokujou_se: float = 0.0
    arena_pl_norm: float = 0.1
    arena_pl_norm_se: float = 0.0
    arena_pl_raw: float = 0.0
    arena_pl_raw_se: float = 0.0
    mean_score: float = 25000.0
    rank_rates: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])

    arena_pl_raw_ci95_lo: float = 0.0
    arena_pl_raw_ci95_hi: float = 0.0
    arena_pl120_cs95_lo: float = 0.0
    arena_pl120_cs95_hi: float = 0.0
    arena_pl_raw_p05: float = 0.0
    arena_pl_raw_p95: float = 0.0
    pt_7d_ci95_lo: float = 0.0
    pt_7d_ci95_hi: float = 0.0
    pt_7d_p05: float = 0.0
    pt_7d_p95: float = 0.0
    pt_9d_rel_ci95_lo: float = 0.0
    pt_9d_rel_ci95_hi: float = 0.0
    mean_rank_ci95_lo: float = 2.5
    mean_rank_ci95_hi: float = 2.5
    mean_rank_p05: float = 2.5
    mean_rank_p95: float = 2.5

    aivat_applied: bool = False
    aivat_k_folds: int = 0
    aivat_active_channels: int = 0
    aivat_worst_channel: int = -1
    aivat_max_abs_z: float = 0.0
    aivat_channel_z: list[float] = field(default_factory=lambda: [0.0] * AIVAT_CHANNELS)
    aivat_hotelling_t2: float = 0.0
    aivat_hotelling_p: float = 1.0
    aivat_hausman_z: float = 0.0
    aivat_vr_factor: float = 1.0
    raw_mean_rank: float = 2.5
    raw_mean_rank_se: float = 0.0
    raw_pt_7d: float = 0.0
    raw_pt_7d_se: float = 0.0
    raw_arena_pl_raw: float = 0.0
    raw_arena_pl_raw_se: float = 0.0
    raw_rank_rates: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])

    def to_json_dict(self, diag: EvalAivatFitDiag) -> dict[str, Any]:
        pl120_decomp = decompose_pl120_thresholds(self.rank_rates)
        raw_pl120_decomp = decompose_pl120_thresholds(self.raw_rank_rates)
        return {
            "games": int(self.games_completed),
            "quads": int(self.quads_completed),
            "mean_rank": float(self.mean_rank),
            "mean_rank_se": float(self.mean_rank_se),
            "pt_7d": float(self.pt_7d),
            "pt_7d_se": float(self.pt_7d_se),
            "pt_9d": float(self.pt_9d),
            "pt_9d_rel": float(self.pt_9d_rel),
            "pt_9d_se": float(self.pt_9d_se),
            "stable_dan_houou": float(self.stable_dan_houou),
            "stable_dan_houou_se": float(self.stable_dan_houou_se),
            "stable_dan_tokujou": float(self.stable_dan_tokujou),
            "stable_dan_tokujou_se": float(self.stable_dan_tokujou_se),
            "arena_pl_norm": float(self.arena_pl_norm),
            "arena_pl_norm_se": float(self.arena_pl_norm_se),
            "arena_pl_raw": float(self.arena_pl_raw),
            "arena_pl_raw_se": float(self.arena_pl_raw_se),
            "arena_pl_raw_ci95_lo": float(self.arena_pl_raw_ci95_lo),
            "arena_pl_raw_ci95_hi": float(self.arena_pl_raw_ci95_hi),
            "arena_pl120_cs95_lo": float(self.arena_pl120_cs95_lo),
            "arena_pl120_cs95_hi": float(self.arena_pl120_cs95_hi),
            "arena_pl_raw_p05": float(self.arena_pl_raw_p05),
            "arena_pl_raw_p95": float(self.arena_pl_raw_p95),
            "pt_7d_ci95_lo": float(self.pt_7d_ci95_lo),
            "pt_7d_ci95_hi": float(self.pt_7d_ci95_hi),
            "pt_7d_p05": float(self.pt_7d_p05),
            "pt_7d_p95": float(self.pt_7d_p95),
            "pt_9d_rel_ci95_lo": float(self.pt_9d_rel_ci95_lo),
            "pt_9d_rel_ci95_hi": float(self.pt_9d_rel_ci95_hi),
            "mean_rank_ci95_lo": float(self.mean_rank_ci95_lo),
            "mean_rank_ci95_hi": float(self.mean_rank_ci95_hi),
            "mean_rank_p05": float(self.mean_rank_p05),
            "mean_rank_p95": float(self.mean_rank_p95),
            "mean_score": float(self.mean_score),
            "rank_rates": [float(x) for x in self.rank_rates],
            "pl120_decomp": pl120_decomp,
            "aivat_applied": bool(self.aivat_applied),
            "aivat_k_folds": int(self.aivat_k_folds),
            "aivat_active_channels": int(self.aivat_active_channels),
            "aivat_worst_channel": int(self.aivat_worst_channel),
            "aivat_max_abs_z": float(self.aivat_max_abs_z),
            "aivat_hotelling_t2": float(self.aivat_hotelling_t2),
            "aivat_hotelling_p": float(self.aivat_hotelling_p),
            "aivat_hausman_z": float(self.aivat_hausman_z),
            "aivat_vr_factor": float(self.aivat_vr_factor),
            "aivat_oof_r2": float(diag.oof_r2),
            "aivat_best_lambda": float(diag.best_lambda),
            "raw_mean_rank": float(self.raw_mean_rank),
            "raw_mean_rank_se": float(self.raw_mean_rank_se),
            "raw_pt_7d": float(self.raw_pt_7d),
            "raw_pt_7d_se": float(self.raw_pt_7d_se),
            "raw_arena_pl_raw": float(self.raw_arena_pl_raw),
            "raw_arena_pl_raw_se": float(self.raw_arena_pl_raw_se),
            "raw_rank_rates": [float(x) for x in self.raw_rank_rates],
            "raw_pl120_decomp": raw_pl120_decomp,
        }


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for `I_x(a, b)` (`v72_eval_stats_aivat.cpp:17-60`)."""
    tiny = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        dm = float(m)
        m2 = 2.0 * dm
        aa = dm * (b - dm) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3.0e-12:
            break
    return h


def reg_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta `I_x(a, b)` accurate to `< 1e-11` (`v72_eval_stats_aivat.cpp`)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, val))


def student_t_two_sided_tail(t: float, df: float) -> float:
    if t <= 0.0:
        return 1.0
    x = df / (df + t * t)
    return reg_incomplete_beta(x, 0.5 * df, 0.5)


def student_t_pdf(t: float, df: float) -> float:
    log_c = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
    return math.exp(log_c - 0.5 * (df + 1.0) * math.log1p((t * t) / df))


def student_t_crit95(df: float) -> float:
    """Exact two-sided 95% Student-t critical value (`v72_eval_stats.cpp:271-319`)."""
    if not (df > 0.0) or not math.isfinite(df) or df > 1.0e6:
        return K_Z95
    if abs(df - 1.0) < 1.0e-12:
        return 12.706204736432095
    lo = K_Z95
    hi = 12.706205 if df >= 1.0 else 1000.0
    while student_t_two_sided_tail(hi, df) > 0.05 and hi < 1.0e8:
        hi *= 2.0
    z = K_Z95
    z2 = z * z
    inv_df = 1.0 / df
    g1 = (z2 + 1.0) * z * 0.25
    g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
    g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
    t = z + inv_df * (g1 + inv_df * (g2 + inv_df * g3))
    if math.isnan(t) or t <= lo or t >= hi:
        t = 0.5 * (lo + hi)
    for _ in range(24):
        f = student_t_two_sided_tail(t, df) - 0.05
        if abs(f) < 1.0e-12:
            break
        if f > 0.0:
            lo = t
        else:
            hi = t
        deriv = -2.0 * student_t_pdf(t, df)
        next_t = 0.5 * (lo + hi)
        if abs(deriv) > 1.0e-15:
            cand = t - f / deriv
            if lo < cand < hi:
                next_t = cand
        step = abs(next_t - t)
        t = next_t
        if step < 1.0e-11:
            break
    return t


def asymp_cs95_multiplier(n_quads: float) -> float:
    """Waudby-Smith et al. (2024) Robbins normal-mixture 95% AsympCS (`v72_eval_stats.cpp:321`)."""
    if not (n_quads > 1.0) or not math.isfinite(n_quads):
        return K_Z95
    alpha = 0.05
    q_opt = 256.0
    neg2_log_a = -2.0 * math.log(alpha)
    rho_sq = (neg2_log_a + math.log1p(neg2_log_a)) / q_opt
    q_rho2 = n_quads * rho_sq
    m_cs = math.sqrt(2.0 * (1.0 + 1.0 / q_rho2) * math.log(math.sqrt(q_rho2 + 1.0) / alpha))
    return max(m_cs, student_t_crit95(n_quads - 1.0))


def _quad_form_4(g: np.ndarray, cov: np.ndarray) -> float:
    return max(0.0, float(g @ cov @ g))


def _compute_mean_and_cov4(rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nq = int(rates.shape[0])
    if nq == 0:
        return np.zeros(4, dtype=np.float64), np.zeros((4, 4), dtype=np.float64)
    p_mean = np.mean(rates, axis=0)
    if nq <= 1:
        return p_mean, np.zeros((4, 4), dtype=np.float64)
    diff = rates - p_mean[None, :]
    cov_mean = (diff.T @ diff) / float((nq - 1) * nq)
    return p_mean, cov_mean


def _welch_df(
    w: np.ndarray,
    cov1: np.ndarray,
    df1: float,
    cov3: np.ndarray,
    df3: float,
) -> float:
    v1 = _quad_form_4(w, cov1)
    v3 = _quad_form_4(w, cov3)
    denom = ((v1 * v1) / df1 if df1 > 0.0 else 0.0) + ((v3 * v3) / df3 if df3 > 0.0 else 0.0)
    if denom <= 1.0e-30:
        return max(1.0, df1 + df3)
    s = v1 + v3
    return max(1.0, (s * s) / denom)


def _populate_metrics_from_mean_cov(
    p_mean: np.ndarray,
    cov_mean: np.ndarray,
    df_pl: float,
    df_7d: float,
    df_9d: float,
    df_mr: float,
    n_quads_cs: float,
    quantile_rates: np.ndarray,
    mean_score: float,
    uma_lambda: float,
) -> EvalMetricsBlock:
    out = EvalMetricsBlock()
    nq = int(quantile_rates.shape[0])
    out.quads_completed = nq
    out.games_completed = nq * 4
    out.mean_score = float(mean_score)
    if nq == 0:
        return out

    out.rank_rates = [float(p_mean[i]) for i in range(4)]
    pt_uma_w = np.array([90.0, 45.0, 0.0, -15.0 * float(uma_lambda)], dtype=np.float64)

    out.mean_rank = float(K_MR_W @ p_mean)
    out.mean_rank_se = math.sqrt(_quad_form_4(K_MR_W, cov_mean))
    out.mean_pt = float(pt_uma_w @ p_mean)
    out.mean_pt_se = math.sqrt(_quad_form_4(pt_uma_w, cov_mean))
    out.pt_7d = float(K_PT7D_W @ p_mean)
    out.pt_7d_se = math.sqrt(_quad_form_4(K_PT7D_W, cov_mean))
    out.pt_9d = float(K_PT9D_W @ p_mean)
    out.pt_9d_rel = out.pt_9d + 7.5
    out.pt_9d_se = math.sqrt(_quad_form_4(K_PT9D_W, cov_mean))
    out.arena_pl_norm = float(K_PL_NORM_W @ p_mean)
    out.arena_pl_norm_se = math.sqrt(_quad_form_4(K_PL_NORM_W, cov_mean))
    out.arena_pl_raw = float(K_PL_RAW_W @ p_mean)
    out.arena_pl_raw_se = math.sqrt(_quad_form_4(K_PL_RAW_W, cov_mean))

    t_pl = student_t_crit95(df_pl)
    t_7d = student_t_crit95(df_7d)
    t_9d = student_t_crit95(df_9d)
    t_mr = student_t_crit95(df_mr)
    out.arena_pl_raw_ci95_lo = out.arena_pl_raw - t_pl * out.arena_pl_raw_se
    out.arena_pl_raw_ci95_hi = out.arena_pl_raw + t_pl * out.arena_pl_raw_se
    m_cs = max(asymp_cs95_multiplier(n_quads_cs), t_pl)
    out.arena_pl120_cs95_lo = 120.0 * (out.arena_pl_raw - m_cs * out.arena_pl_raw_se)
    out.arena_pl120_cs95_hi = 120.0 * (out.arena_pl_raw + m_cs * out.arena_pl_raw_se)
    out.pt_7d_ci95_lo = out.pt_7d - t_7d * out.pt_7d_se
    out.pt_7d_ci95_hi = out.pt_7d + t_7d * out.pt_7d_se
    out.pt_9d_rel_ci95_lo = out.pt_9d_rel - t_9d * out.pt_9d_se
    out.pt_9d_rel_ci95_hi = out.pt_9d_rel + t_9d * out.pt_9d_se
    out.mean_rank_ci95_lo = out.mean_rank - t_mr * out.mean_rank_se
    out.mean_rank_ci95_hi = out.mean_rank + t_mr * out.mean_rank_se

    def _quantiles(w: np.ndarray) -> tuple[float, float]:
        vals = np.sort(quantile_rates @ w)
        i05 = min(nq - 1, math.floor(0.05 * float(nq - 1)))
        i95 = min(nq - 1, math.ceil(0.95 * float(nq - 1)))
        return float(vals[i05]), float(vals[i95])

    out.arena_pl_raw_p05, out.arena_pl_raw_p95 = _quantiles(K_PL_RAW_W)
    out.pt_7d_p05, out.pt_7d_p95 = _quantiles(K_PT7D_W)
    out.mean_rank_p05, out.mean_rank_p95 = _quantiles(K_MR_W)

    if p_mean[3] > 1.0e-9:
        inv_p4 = 1.0 / float(p_mean[3])
        out.stable_dan_houou = (6.0 * float(p_mean[0]) + 3.0 * float(p_mean[1])) * inv_p4 - 2.0
        gh = np.array(
            [6.0 * inv_p4, 3.0 * inv_p4, 0.0, -(out.stable_dan_houou + 2.0) * inv_p4],
            dtype=np.float64,
        )
        out.stable_dan_houou_se = math.sqrt(_quad_form_4(gh, cov_mean))

        out.stable_dan_tokujou = (5.0 * float(p_mean[0]) + 2.0 * float(p_mean[1])) * inv_p4 - 2.0
        gt = np.array(
            [5.0 * inv_p4, 2.0 * inv_p4, 0.0, -(out.stable_dan_tokujou + 2.0) * inv_p4],
            dtype=np.float64,
        )
        out.stable_dan_tokujou_se = math.sqrt(_quad_form_4(gt, cov_mean))
    else:
        out.stable_dan_houou = 0.0
        out.stable_dan_houou_se = 0.0
        out.stable_dan_tokujou = 0.0
        out.stable_dan_tokujou_se = 0.0
    return out


def _compute_metrics_from_rates(
    rates: np.ndarray,
    mean_score: float,
    uma_lambda: float,
) -> EvalMetricsBlock:
    p_mean, cov_mean = _compute_mean_and_cov4(rates)
    nq = float(rates.shape[0])
    df = max(0.0, nq - 1.0)
    return _populate_metrics_from_mean_cov(
        p_mean, cov_mean, df, df, df, df, nq, rates, mean_score, uma_lambda
    )


def _compute_pl_oof_ss(raw_rates: np.ndarray, adj_rates: np.ndarray) -> tuple[float, float]:
    nq = min(int(raw_rates.shape[0]), int(adj_rates.shape[0]))
    if nq < 2:
        return 0.0, 0.0
    raw_pl = raw_rates[:nq] @ K_PL_RAW_W
    adj_pl = adj_rates[:nq] @ K_PL_RAW_W
    raw_mean = float(np.mean(raw_pl))
    sst = float(np.sum((raw_pl - raw_mean) ** 2))
    sse = float(np.sum((adj_pl - raw_mean) ** 2))
    return sst, sse


def _compute_pl_delta_stats(adj_rates: np.ndarray, raw_rates: np.ndarray) -> tuple[float, float]:
    nq = min(int(adj_rates.shape[0]), int(raw_rates.shape[0]))
    if nq == 0:
        return 0.0, 0.0
    delta = (adj_rates[:nq] - raw_rates[:nq]) @ K_PL_RAW_W
    mean_d = float(np.mean(delta))
    if nq <= 1:
        return mean_d, 0.0
    var_mean = float(np.sum((delta - mean_d) ** 2)) / float((nq - 1) * nq)
    return mean_d, var_mean


def compute_zero_bias_diagnostics(cv_mat: np.ndarray, out: EvalMetricsBlock) -> None:
    """Exact 20-ch zero-mean z-audit + Hotelling T^2 (`v72_eval_stats_aivat.cpp:334-442`)."""
    nq = int(cv_mat.shape[0])
    if nq < 4:
        return
    dn = float(nq)
    act_cols: list[int] = []
    means: list[float] = []
    stds: list[float] = []
    for c in range(AIVAT_CHANNELS):
        col = cv_mat[:, c]
        m = float(np.mean(col))
        sd = float(np.sqrt(np.sum((col - m) ** 2) / (dn - 1.0)))
        se = sd / math.sqrt(dn)
        if sd > 1.0e-5 and se > 1.0e-7:
            out.aivat_active_channels += 1
            z = m / se
            out.aivat_channel_z[c] = z
            az = abs(z)
            if az > out.aivat_max_abs_z:
                out.aivat_max_abs_z = az
                out.aivat_worst_channel = c
            act_cols.append(c)
            means.append(m)
            stds.append(sd)

    p = len(act_cols)
    if p > 0 and nq >= p + 2:
        m_arr = np.asarray(means, dtype=np.float64)
        inv_sd = 1.0 / np.asarray(stds, dtype=np.float64)
        z_mat = (cv_mat[:, act_cols] - m_arr[None, :]) * inv_sd[None, :]
        corr = (z_mat.T @ z_mat) / (dn - 1.0)
        corr[np.diag_indices(p)] += 1.0e-4
        v = m_arr * inv_sd
        try:
            l_chol = np.linalg.cholesky(corr)
            y = np.linalg.solve(l_chol, v)
            w = np.linalg.solve(l_chol.T, y)
            quad_v = float(v @ w)
            t2 = max(0.0, dn * quad_v)
            out.aivat_hotelling_t2 = t2
            d1 = float(p)
            d2 = dn - d1
            f_stat = (d2 / (d1 * (dn - 1.0))) * t2
            if f_stat > 0.0:
                out.aivat_hotelling_p = reg_incomplete_beta(
                    d2 / (d2 + d1 * f_stat), 0.5 * d2, 0.5 * d1
                )
            else:
                out.aivat_hotelling_p = 1.0
        except np.linalg.LinAlgError:
            pass


def _fit_fold_ridge_with_lambda(
    p_mat: np.ndarray,
    cv_mat: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[float, list[int], np.ndarray, np.ndarray | None]:
    """Exact Sherman-Morrison LOO-PRESS simplex-preserving ridge (`v72_eval_stats_aivat.cpp:165`)."""
    n_tr = int(train_idx.size)
    if n_tr < 8:
        return -1.0, [], np.empty(0, dtype=np.float64), None

    dn_tr = float(n_tr)
    y_tr = p_mat[train_idx]  # [n_tr, 4]
    cv_tr = cv_mat[train_idx]  # [n_tr, 20]
    y_mean = np.mean(y_tr, axis=0)
    yc = y_tr - y_mean[None, :]
    y_pl = yc @ K_PL_RAW_W
    sse_null = float(np.sum(y_pl * y_pl))

    rms = np.sqrt(np.mean(cv_tr * cv_tr, axis=0))
    active_cols = [c for c in range(AIVAT_CHANNELS) if float(rms[c]) > 1.0e-9]
    k = len(active_cols)
    if k == 0:
        return -1.0, [], np.empty(0, dtype=np.float64), None

    invs = 1.0 / rms[active_cols]
    x_mat = cv_tr[:, active_cols] * invs[None, :]  # [n_tr, k]
    xtx = x_mat.T @ x_mat  # [k, k]
    xty = x_mat.T @ yc  # [k, 4]
    eye_k = np.eye(k, dtype=np.float64)

    best_lambda = -1.0
    best_press = sse_null
    for gamma in K_RIDGE_GAMMAS:
        lam = gamma * dn_tr
        a_mat = xtx + lam * eye_k
        try:
            l_chol = np.linalg.cholesky(a_mat)
        except np.linalg.LinAlgError:
            continue
        # Solve (L L^T) b = xty and (L L^T) inv_a = I
        b_work = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, xty))
        b_pl = b_work @ K_PL_RAW_W
        inv_l = np.linalg.solve(l_chol, eye_k)
        inv_a = np.linalg.solve(l_chol.T, inv_l)

        pred = x_mat @ b_pl
        hii = np.sum((x_mat @ inv_a) * x_mat, axis=1)
        denom = 1.0 - hii
        if bool(np.any(denom <= 1.0e-3)):
            continue
        loo_err = (y_pl - pred) / denom
        press = float(np.sum(loo_err * loo_err))
        if press < best_press:
            best_press = press
            best_lambda = lam

    if best_lambda < 0.0:
        return -1.0, active_cols, invs, np.zeros((k, 4), dtype=np.float64)

    a_best = xtx + best_lambda * eye_k
    try:
        l_best = np.linalg.cholesky(a_best)
        beta = np.linalg.solve(l_best.T, np.linalg.solve(l_best, xty))
    except np.linalg.LinAlgError:
        return -1.0, active_cols, invs, None
    return best_lambda, active_cols, invs, beta


def summarize_eval_quads_with_diag(
    p_mat: np.ndarray,
    scores: np.ndarray,
    cv_mat: np.ndarray,
    *,
    uma_lambda: float = 8.5,
    use_aivat: bool = True,
) -> tuple[EvalMetricsBlock, np.ndarray, EvalAivatFitDiag]:
    """Exact 1:1 port of `hydra3::v72::summarize_eval_quads_with_diag` (`v72_eval_stats.cpp:337`)."""
    p_arr = np.asarray(p_mat, dtype=np.float64).reshape(-1, 4)
    sc_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    cv_arr = np.asarray(cv_mat, dtype=np.float64).reshape(-1, AIVAT_CHANNELS)
    nq = int(p_arr.shape[0])
    diag = EvalAivatFitDiag()
    if nq == 0:
        return EvalMetricsBlock(), np.empty((0, 4), dtype=np.float64), diag

    mean_score = float(np.mean(sc_arr)) if sc_arr.size > 0 else 25000.0
    raw = _compute_metrics_from_rates(p_arr, mean_score, uma_lambda)
    out = _compute_metrics_from_rates(p_arr, mean_score, uma_lambda)
    out.raw_mean_rank = raw.mean_rank
    out.raw_mean_rank_se = raw.mean_rank_se
    out.raw_pt_7d = raw.pt_7d
    out.raw_pt_7d_se = raw.pt_7d_se
    out.raw_arena_pl_raw = raw.arena_pl_raw
    out.raw_arena_pl_raw_se = raw.arena_pl_raw_se
    out.raw_rank_rates = list(raw.rank_rates)

    if use_aivat:
        compute_zero_bias_diagnostics(cv_arr, out)

    if (not use_aivat) or (nq < AIVAT_MIN_QUADS_PER_DIR) or (out.aivat_active_channels == 0):
        return out, p_arr.copy(), diag

    if out.aivat_hotelling_p < K_HOTELLING_BIAS_FAIL_P:
        return out, p_arr.copy(), diag

    k_folds = 8 if nq >= 32 else (4 if nq >= 16 else 2)
    adj_rates = p_arr.copy()
    all_idx = np.arange(nq, dtype=np.int64)
    lambda_sum = 0.0
    lambda_cnt = 0
    for f in range(k_folds):
        train_idx = all_idx[(all_idx % k_folds) != f]
        test_idx = all_idx[(all_idx % k_folds) == f]
        fold_lam, cols, invs, beta = _fit_fold_ridge_with_lambda(p_arr, cv_arr, train_idx)
        if beta is None:
            return out, p_arr.copy(), diag
        if fold_lam >= 0.0:
            lambda_sum += fold_lam
            lambda_cnt += 1
        x_test = cv_arr[test_idx][:, cols] * invs[None, :]
        adj_rates[test_idx] -= x_test @ beta

    adj = _compute_metrics_from_rates(adj_rates, mean_score, uma_lambda)
    adj.aivat_applied = True
    adj.aivat_k_folds = k_folds
    adj.aivat_active_channels = out.aivat_active_channels
    adj.aivat_worst_channel = out.aivat_worst_channel
    adj.aivat_max_abs_z = out.aivat_max_abs_z
    adj.aivat_channel_z = list(out.aivat_channel_z)
    adj.aivat_hotelling_t2 = out.aivat_hotelling_t2
    adj.aivat_hotelling_p = out.aivat_hotelling_p

    d_mean, d_var = _compute_pl_delta_stats(adj_rates, p_arr)
    d_se = math.sqrt(max(0.0, d_var))
    adj.aivat_hausman_z = (d_mean / d_se) if d_se > 1.0e-12 else 0.0

    adj.raw_mean_rank = raw.mean_rank
    adj.raw_mean_rank_se = raw.mean_rank_se
    adj.raw_pt_7d = raw.pt_7d
    adj.raw_pt_7d_se = raw.pt_7d_se
    adj.raw_arena_pl_raw = raw.arena_pl_raw
    adj.raw_arena_pl_raw_se = raw.arena_pl_raw_se
    adj.raw_rank_rates = list(raw.rank_rates)
    if adj.arena_pl_raw_se > 1.0e-12 and raw.arena_pl_raw_se > 1.0e-12:
        ratio = raw.arena_pl_raw_se / adj.arena_pl_raw_se
        adj.aivat_vr_factor = ratio * ratio
    else:
        adj.aivat_vr_factor = 1.0

    sst, sse = _compute_pl_oof_ss(p_arr, adj_rates)
    diag.oof_r2 = (1.0 - sse / sst) if sst > 1.0e-18 else 0.0
    diag.best_lambda = (lambda_sum / float(lambda_cnt)) if lambda_cnt > 0 else -1.0
    return adj, adj_rates, diag


def _combine_bidirectional_quads_with_dir_rates(
    p_1v3: np.ndarray,
    score_1v3: np.ndarray,
    cv_1v3: np.ndarray,
    p_3v1_opp: np.ndarray,
    score_3v1_opp: np.ndarray,
    cv_3v1_opp: np.ndarray,
    *,
    uma_lambda: float = 8.5,
    use_aivat: bool = True,
    indep_directions: bool = True,
) -> tuple[
    EvalMetricsBlock,
    EvalMetricsBlock,
    EvalMetricsBlock,
    np.ndarray,
    np.ndarray,
    EvalAivatFitDiag,
    EvalAivatFitDiag,
    EvalAivatFitDiag,
    np.ndarray,
    np.ndarray,
]:
    """Bidirectional combiner returning per-direction adjusted quad rates alongside net metrics."""
    r1_raw = np.asarray(p_1v3, dtype=np.float64).reshape(-1, 4)
    r3_raw = np.asarray(p_3v1_opp, dtype=np.float64).reshape(-1, 4)
    sc1 = np.asarray(score_1v3, dtype=np.float64).reshape(-1)
    sc3 = np.asarray(score_3v1_opp, dtype=np.float64).reshape(-1)

    s1, adj_1v3_dir, d1_diag = summarize_eval_quads_with_diag(
        r1_raw, sc1, cv_1v3, uma_lambda=uma_lambda, use_aivat=use_aivat
    )
    s3, adj_3v1_dir, d3_diag = summarize_eval_quads_with_diag(
        r3_raw, sc3, cv_3v1_opp, uma_lambda=uma_lambda, use_aivat=use_aivat
    )

    adj_1v3 = adj_1v3_dir
    adj_3v1 = adj_3v1_dir
    min_hotelling_p = min(s1.aivat_hotelling_p, s3.aivat_hotelling_p)
    bias_tripped = use_aivat and (min_hotelling_p < K_HOTELLING_BIAS_FAIL_P)
    if bias_tripped:
        adj_1v3 = r1_raw.copy()
        adj_3v1 = r3_raw.copy()

    n1 = int(r1_raw.shape[0])
    n3 = int(r3_raw.shape[0])
    nq = min(int(adj_1v3.shape[0]), int(adj_3v1.shape[0]))
    raw_sym = 0.25 + 0.5 * (r1_raw[:nq] - r3_raw[:nq])
    adj_sym = 0.25 + 0.5 * (adj_1v3[:nq] - adj_3v1[:nq])
    mean_score = float(np.mean(25000.0 + 0.5 * (sc1[:nq] - sc3[:nq]))) if nq > 0 else 25000.0

    def _summarize_indep(r1: np.ndarray, r3: np.ndarray, q_rates: np.ndarray) -> EvalMetricsBlock:
        m1, c1 = _compute_mean_and_cov4(r1)
        m3, c3 = _compute_mean_and_cov4(r3)
        m_net = 0.25 + 0.5 * (m1 - m3)
        c_net = 0.25 * (c1 + c3)
        df1 = max(0.0, float(r1.shape[0]) - 1.0)
        df3 = max(0.0, float(r3.shape[0]) - 1.0)
        return _populate_metrics_from_mean_cov(
            m_net,
            c_net,
            _welch_df(K_PL_RAW_W, c1, df1, c3, df3),
            _welch_df(K_PT7D_W, c1, df1, c3, df3),
            _welch_df(K_PT9D_W, c1, df1, c3, df3),
            _welch_df(K_MR_W, c1, df1, c3, df3),
            float(nq),
            q_rates,
            mean_score,
            uma_lambda,
        )

    if indep_directions and n1 > 0 and n3 > 0:
        raw_net = _summarize_indep(r1_raw, r3_raw, raw_sym)
        net = _summarize_indep(adj_1v3, adj_3v1, adj_sym)
    else:
        raw_net = _compute_metrics_from_rates(raw_sym, mean_score, uma_lambda)
        net = _compute_metrics_from_rates(adj_sym, mean_score, uma_lambda)

    net.quads_completed = s1.quads_completed + s3.quads_completed
    net.games_completed = s1.games_completed + s3.games_completed
    net.aivat_applied = (not bias_tripped) and (s1.aivat_applied or s3.aivat_applied)
    net.aivat_k_folds = max(s1.aivat_k_folds, s3.aivat_k_folds) if net.aivat_applied else 0
    net.aivat_active_channels = max(s1.aivat_active_channels, s3.aivat_active_channels)
    if s1.aivat_max_abs_z >= s3.aivat_max_abs_z:
        net.aivat_max_abs_z = s1.aivat_max_abs_z
        net.aivat_worst_channel = s1.aivat_worst_channel
    else:
        net.aivat_max_abs_z = s3.aivat_max_abs_z
        net.aivat_worst_channel = s3.aivat_worst_channel
    net.aivat_channel_z = [
        s1.aivat_channel_z[c]
        if abs(s1.aivat_channel_z[c]) >= abs(s3.aivat_channel_z[c])
        else s3.aivat_channel_z[c]
        for c in range(AIVAT_CHANNELS)
    ]
    net.aivat_hotelling_p = min_hotelling_p
    net.aivat_hotelling_t2 = (
        s1.aivat_hotelling_t2
        if s1.aivat_hotelling_p <= s3.aivat_hotelling_p
        else s3.aivat_hotelling_t2
    )
    if net.aivat_applied:
        if indep_directions:
            dm1, dv1 = _compute_pl_delta_stats(adj_1v3, r1_raw)
            dm3, dv3 = _compute_pl_delta_stats(adj_3v1, r3_raw)
            d_mean = 0.5 * (dm1 - dm3)
            d_se = 0.5 * math.sqrt(max(0.0, dv1 + dv3))
            net.aivat_hausman_z = (d_mean / d_se) if d_se > 1.0e-12 else 0.0
        else:
            d_mean, d_var = _compute_pl_delta_stats(adj_sym, raw_sym)
            d_se = math.sqrt(max(0.0, d_var))
            net.aivat_hausman_z = (d_mean / d_se) if d_se > 1.0e-12 else 0.0
    else:
        net.aivat_hausman_z = 0.0

    net.raw_mean_rank = raw_net.mean_rank
    net.raw_mean_rank_se = raw_net.mean_rank_se
    net.raw_pt_7d = raw_net.pt_7d
    net.raw_pt_7d_se = raw_net.pt_7d_se
    net.raw_arena_pl_raw = raw_net.arena_pl_raw
    net.raw_arena_pl_raw_se = raw_net.arena_pl_raw_se
    net.raw_rank_rates = list(raw_net.rank_rates)
    if net.arena_pl_raw_se > 1.0e-12 and raw_net.arena_pl_raw_se > 1.0e-12:
        ratio = raw_net.arena_pl_raw_se / net.arena_pl_raw_se
        net.aivat_vr_factor = ratio * ratio
    else:
        net.aivat_vr_factor = 1.0

    net_diag = EvalAivatFitDiag()
    if net.aivat_applied:
        if d1_diag.best_lambda >= 0.0 and d3_diag.best_lambda >= 0.0:
            net_diag.best_lambda = 0.5 * (d1_diag.best_lambda + d3_diag.best_lambda)
        elif d1_diag.best_lambda >= 0.0:
            net_diag.best_lambda = d1_diag.best_lambda
        elif d3_diag.best_lambda >= 0.0:
            net_diag.best_lambda = d3_diag.best_lambda
        if indep_directions:
            sst1, sse1 = _compute_pl_oof_ss(r1_raw, adj_1v3)
            sst3, sse3 = _compute_pl_oof_ss(r3_raw, adj_3v1)
            sst = sst1 + sst3
            net_diag.oof_r2 = (1.0 - (sse1 + sse3) / sst) if sst > 1.0e-18 else 0.0
        else:
            sst, sse = _compute_pl_oof_ss(raw_sym, adj_sym)
            net_diag.oof_r2 = (1.0 - sse / sst) if sst > 1.0e-18 else 0.0
    return (
        net,
        s1,
        s3,
        adj_sym,
        raw_sym,
        net_diag,
        d1_diag,
        d3_diag,
        adj_1v3_dir,
        adj_3v1_dir,
    )


def combine_bidirectional_quads_with_diag(
    p_1v3: np.ndarray,
    score_1v3: np.ndarray,
    cv_1v3: np.ndarray,
    p_3v1_opp: np.ndarray,
    score_3v1_opp: np.ndarray,
    cv_3v1_opp: np.ndarray,
    *,
    uma_lambda: float = 8.5,
    use_aivat: bool = True,
    indep_directions: bool = True,
) -> tuple[
    EvalMetricsBlock,
    EvalMetricsBlock,
    EvalMetricsBlock,
    np.ndarray,
    np.ndarray,
    EvalAivatFitDiag,
    EvalAivatFitDiag,
    EvalAivatFitDiag,
]:
    """Exact 1:1 port of `combine_bidirectional_quads_with_diag` (`v72_eval_stats.cpp:511`)."""
    net, s1, s3, adj_sym, raw_sym, net_diag, d1_diag, d3_diag, _, _ = (
        _combine_bidirectional_quads_with_dir_rates(
            p_1v3,
            score_1v3,
            cv_1v3,
            p_3v1_opp,
            score_3v1_opp,
            cv_3v1_opp,
            uma_lambda=uma_lambda,
            use_aivat=use_aivat,
            indep_directions=indep_directions,
        )
    )
    return net, s1, s3, adj_sym, raw_sym, net_diag, d1_diag, d3_diag


def build_eval_json_summary(
    cfg: ExtEvalConfig,
    *,
    quads_1v3_p: np.ndarray,
    quads_1v3_score: np.ndarray,
    quads_1v3_cv: np.ndarray,
    quads_3v1_p: np.ndarray,
    quads_3v1_score: np.ndarray,
    quads_3v1_cv: np.ndarray,
    combat_1v3: EvalCombatCounts,
    combat_3v1: EvalCombatCounts,
    eval_wall_s: float,
    games_timed_out: int = 0,
    eff_batch_games: int = 0,
    tpu_chip: str = "unknown",
    nn_buckets: Sequence[int] = (),
) -> dict[str, Any]:
    """Assemble exact CUDA `eval-v72` + ClearML-compatible JSON summary dictionary."""
    opp_prec_out, opp_fp32_out = cfg.resolve_opp_prec()
    combat_all = combat_1v3 + combat_3v1
    c1_dict = combat_counts_to_dict(combat_1v3)
    c3_dict = combat_counts_to_dict(combat_3v1)
    call_dict = combat_counts_to_dict(combat_all)

    pl120_w = 120.0 * K_PL_RAW_W
    r1_arr = np.asarray(quads_1v3_p, dtype=np.float64).reshape(-1, 4)

    if cfg.bidirectional:
        net, s1, s3, adj_net, raw_net, net_diag, d1_diag, d3_diag, adj_1v3, adj_3v1 = (
            _combine_bidirectional_quads_with_dir_rates(
                quads_1v3_p,
                quads_1v3_score,
                quads_1v3_cv,
                quads_3v1_p,
                quads_3v1_score,
                quads_3v1_cv,
                uma_lambda=cfg.uma_lambda,
                use_aivat=cfg.use_aivat,
                indep_directions=cfg.indep_dir_seeds,
            )
        )
        r3_arr = np.asarray(quads_3v1_p, dtype=np.float64).reshape(-1, 4)
        quad_pl120_net = [float(x) for x in (adj_net @ pl120_w)]
        quad_raw_pl120_net = [float(x) for x in (raw_net @ pl120_w)]
        quad_pl120_1v3 = [float(x) for x in (adj_1v3 @ pl120_w)]
        quad_raw_pl120_1v3 = [float(x) for x in (r1_arr @ pl120_w)]
        quad_pl120_3v1_opp = [float(x) for x in (adj_3v1 @ pl120_w)]
        quad_raw_pl120_3v1_opp = [float(x) for x in (r3_arr @ pl120_w)]
    else:
        net, adj_1v3, net_diag = summarize_eval_quads_with_diag(
            quads_1v3_p,
            quads_1v3_score,
            quads_1v3_cv,
            uma_lambda=cfg.uma_lambda,
            use_aivat=cfg.use_aivat,
        )
        s1 = net
        s3 = EvalMetricsBlock()
        d1_diag = net_diag
        d3_diag = EvalAivatFitDiag()
        quad_pl120_net = [float(x) for x in (adj_1v3 @ pl120_w)]
        quad_raw_pl120_net = [float(x) for x in (r1_arr @ pl120_w)]
        quad_pl120_1v3 = list(quad_pl120_net)
        quad_raw_pl120_1v3 = list(quad_raw_pl120_net)
        quad_pl120_3v1_opp = []
        quad_raw_pl120_3v1_opp = []

    wall_s = max(float(eval_wall_s), 1.0e-9)
    gps = float(net.games_completed) / wall_s
    pl120 = 120.0 * net.arena_pl_raw
    pl120_se = 120.0 * net.arena_pl_raw_se
    pl120_decomp = decompose_pl120_thresholds(net.rank_rates)
    raw_pl120_decomp = decompose_pl120_thresholds(net.raw_rank_rates)

    rec: dict[str, Any] = {
        "backend": "tpu",
        "tpu_chip": str(tpu_chip),
        "cand_type": str(cfg.cand_type),
        "cand_arch": str(cfg.cand_arch),
        "cand_prec": str(cfg.cand_prec),
        "cand_temp": float(cfg.cand_temp),
        "cand_wire_version": int(cfg.cand_wire_version),
        "cand_ckpt": str(cfg.cand_ckpt),
        "opp_type": str(cfg.opp_type),
        "opp_prec": str(opp_prec_out),
        "opp_fp32": bool(opp_fp32_out),
        "opp_temp": float(cfg.opp_temp),
        "opp_wire_version": int(cfg.opp_wire_version),
        "opp_ckpt": str(cfg.opp_ckpt),
        "continuous_refill": True,
        "eff_batch_games": int(eff_batch_games or cfg.cohort_batch * 2),
        "cohort_batch": int(cfg.cohort_batch),
        "nn_buckets": [int(x) for x in nn_buckets],
        "fused_v72_mirror": False,
        "utility_mode": str(cfg.utility_mode),
        "seed": int(cfg.seed),
        "search_rung": 0,
        "search_worlds": 0,
        "search_depth": 0,
        "search_tau": 0.0,
        "bidirectional": bool(cfg.bidirectional),
        "indep_dir_seeds": bool(cfg.indep_dir_seeds),
        "use_aivat": bool(cfg.use_aivat),
        "agari_certified": bool(cfg.enable_agari_certified),
        "games": int(cfg.games),
        "games_completed": int(net.games_completed),
        "games_timed_out": int(games_timed_out),
        "quads_completed": int(net.quads_completed),
        "wall_sec": float(eval_wall_s),
        "eval_wall_s": float(eval_wall_s),
        "games_per_sec": float(gps),
        "mean_rank": float(net.mean_rank),
        "mean_rank_se": float(net.mean_rank_se),
        "mean_pt": float(net.mean_pt),
        "mean_pt_se": float(net.mean_pt_se),
        "pt_7d": float(net.pt_7d),
        "pt_7d_se": float(net.pt_7d_se),
        "pt_9d": float(net.pt_9d),
        "pt_9d_rel": float(net.pt_9d_rel),
        "pt_9d_se": float(net.pt_9d_se),
        "stable_dan_houou": float(net.stable_dan_houou),
        "stable_dan_houou_se": float(net.stable_dan_houou_se),
        "stable_dan_tokujou": float(net.stable_dan_tokujou),
        "stable_dan_tokujou_se": float(net.stable_dan_tokujou_se),
        "arena_pl_norm": float(net.arena_pl_norm),
        "arena_pl_norm_se": float(net.arena_pl_norm_se),
        "arena_pl_raw": float(net.arena_pl_raw),
        "arena_pl_raw_se": float(net.arena_pl_raw_se),
        "arena_pl120": float(pl120),
        "arena_pl120_se": float(pl120_se),
        "aivat_arena_pl120": float(pl120),
        "aivat_arena_pl120_se": float(pl120_se),
        "arena_pl_raw_ci95_lo": float(net.arena_pl_raw_ci95_lo),
        "arena_pl_raw_ci95_hi": float(net.arena_pl_raw_ci95_hi),
        "arena_pl120_cs95_lo": float(net.arena_pl120_cs95_lo),
        "arena_pl120_cs95_hi": float(net.arena_pl120_cs95_hi),
        "arena_pl_raw_p05": float(net.arena_pl_raw_p05),
        "arena_pl_raw_p95": float(net.arena_pl_raw_p95),
        "pt_7d_ci95_lo": float(net.pt_7d_ci95_lo),
        "pt_7d_ci95_hi": float(net.pt_7d_ci95_hi),
        "pt_7d_p05": float(net.pt_7d_p05),
        "pt_7d_p95": float(net.pt_7d_p95),
        "pt_9d_rel_ci95_lo": float(net.pt_9d_rel_ci95_lo),
        "pt_9d_rel_ci95_hi": float(net.pt_9d_rel_ci95_hi),
        "mean_rank_ci95_lo": float(net.mean_rank_ci95_lo),
        "mean_rank_ci95_hi": float(net.mean_rank_ci95_hi),
        "mean_rank_p05": float(net.mean_rank_p05),
        "mean_rank_p95": float(net.mean_rank_p95),
        "mean_score": float(net.mean_score),
        "rank_rates": [float(x) for x in net.rank_rates],
        "pl120_first": float(pl120_decomp["pl120_first"]),
        "pl120_top2": float(pl120_decomp["pl120_top2"]),
        "pl120_avoid4": float(pl120_decomp["pl120_avoid4"]),
        "pl120_decomp": pl120_decomp,
        "aivat_applied": bool(net.aivat_applied),
        "aivat_k_folds": int(net.aivat_k_folds),
        "aivat_active_channels": int(net.aivat_active_channels),
        "aivat_worst_channel": int(net.aivat_worst_channel),
        "aivat_max_abs_z": float(net.aivat_max_abs_z),
        "aivat_hotelling_t2": float(net.aivat_hotelling_t2),
        "aivat_hotelling_p": float(net.aivat_hotelling_p),
        "aivat_hausman_z": float(net.aivat_hausman_z),
        "aivat_channel_z": [float(x) for x in net.aivat_channel_z],
        "aivat_vr_factor": float(net.aivat_vr_factor),
        "aivat_oof_r2": float(net_diag.oof_r2),
        "aivat_best_lambda": float(net_diag.best_lambda),
        "combat_kyokus": int(combat_1v3.kyokus),
        "combat_wins": int(combat_1v3.wins),
        "combat_tsumos": int(combat_1v3.tsumos),
        "combat_dealins": int(combat_1v3.dealins),
        "combat_riichis": int(combat_1v3.riichis),
        "combat_calls": int(combat_1v3.calls),
        "combat_dama_wins": int(combat_1v3.dama_wins),
        "combat_oorasu_4th_wins": int(combat_1v3.oorasu_4th_wins),
        "combat_cert_bottom_wins": int(combat_1v3.cert_bottom_wins),
        "combat_s1_2nd_count": int(combat_1v3.s1_2nd_count),
        "combat_s1_2nd_to_4th_count": int(combat_1v3.s1_2nd_to_4th_count),
        "combat_s4_4th_count": int(combat_1v3.s4_4th_count),
        "combat_s4_4th_escape_count": int(combat_1v3.s4_4th_escape_count),
        "win_rate": float(c1_dict["win_rate"]),
        "tsumo_rate": float(c1_dict["tsumo_rate"]),
        "dealin_rate": float(c1_dict["dealin_rate"]),
        "riichi_rate": float(c1_dict["riichi_rate"]),
        "call_rate": float(c1_dict["call_rate"]),
        "dama_rate": float(c1_dict["dama_rate"]),
        "avg_win_pts": float(c1_dict["avg_win_pts"]),
        "avg_dealin_pts": float(c1_dict["avg_dealin_pts"]),
        "cert_bottom_win_share": float(c1_dict["cert_bottom_win_share"]),
        "s1_2nd_to_4th_rate": float(c1_dict["s1_2nd_to_4th_rate"]),
        "s4_4th_escape_rate": float(c1_dict["s4_4th_escape_rate"]),
        "search_calls": 0,
        "search_overrides": 0,
        "search_override_rate": 0.0,
        "search_voi_skips": 0,
        "search_voi_skip_rate": 0.0,
        "search_oorasu_calls": 0,
        "search_oorasu_rate": 0.0,
        "search_stratified_calls": 0,
        "search_stratified_rate": 0.0,
        "search_cont_policy_fracs": [0.0, 0.0, 0.0],
        "search_ms_mean": 0.0,
        "search_ms_p95": 0.0,
        "search_ms_max": 0.0,
        "search_confirm_eb_mean": 0.0,
        "search_sparta_z_mean": 0.0,
        "raw_mean_rank": float(net.raw_mean_rank),
        "raw_mean_rank_se": float(net.raw_mean_rank_se),
        "raw_pt_7d": float(net.raw_pt_7d),
        "raw_pt_7d_se": float(net.raw_pt_7d_se),
        "raw_arena_pl_raw": float(net.raw_arena_pl_raw),
        "raw_arena_pl_raw_se": float(net.raw_arena_pl_raw_se),
        "raw_rank_rates": [float(x) for x in net.raw_rank_rates],
        "raw_pl120_decomp": raw_pl120_decomp,
        "dir_1v3": s1.to_json_dict(d1_diag),
        "dir_3v1_opp": s3.to_json_dict(d3_diag),
        "combat": c1_dict,
    }
    if cfg.bidirectional:
        rec["combat_3v1"] = c3_dict
        rec["combat_all"] = call_dict
    if quad_pl120_net:
        rec["quad_pl120_net"] = quad_pl120_net
    if quad_raw_pl120_net:
        rec["quad_raw_pl120_net"] = quad_raw_pl120_net
    if quad_pl120_1v3:
        rec["quad_pl120_1v3"] = quad_pl120_1v3
    if quad_raw_pl120_1v3:
        rec["quad_raw_pl120_1v3"] = quad_raw_pl120_1v3
    if quad_pl120_3v1_opp:
        rec["quad_pl120_3v1_opp"] = quad_pl120_3v1_opp
    if quad_raw_pl120_3v1_opp:
        rec["quad_raw_pl120_3v1_opp"] = quad_raw_pl120_3v1_opp
    if cfg.profile_xprof_dir:
        rec["profile_xprof_dir"] = str(cfg.profile_xprof_dir)
    return rec


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with fsync + rename so live tailers never see partial files."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    try:
        text = json.dumps(payload, indent=2) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def _inspect_safetensors_header(
    ckpt_path: str | Path,
) -> tuple[list[str], dict[str, tuple[int, ...]], dict[str, str]]:
    """Read tensor keys, shapes, and `__metadata__` from a safetensors header without loading payloads."""
    with st_safe_open(str(ckpt_path), framework="numpy") as fh:
        keys = list(fh.keys())
        shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
        raw_meta = fh.metadata()
        metadata = dict(raw_meta) if raw_meta else {}
    return keys, shapes, metadata


def _resolve_v72_cfg_from_ckpt(
    ckpt_path: str,
    arch: str,
    *,
    wire_version: int = WIRE_VERSION_V72,
) -> V72ModelConfig:
    """Resolve full `V72ModelConfig` (preset, Event-GRU, 24-edge, BoardMix, cand_direct, S3) from ckpt."""
    wv_i = int(wire_version)
    if ckpt_path == "__synthetic__":
        eff_arch = "14m" if str(arch).strip().lower() == "auto" else str(arch)
        return V72ModelConfig.from_preset(eff_arch, wire_version=wv_i)
    keys, shapes, metadata = _inspect_safetensors_header(ckpt_path)
    wv_override = wv_i if wv_i != WIRE_VERSION_V72 else None
    return infer_model_cfg_from_ckpt(
        keys,
        shapes,
        preset=str(arch),
        is_priv_qcritic=False,
        wire_version=wv_override,
        metadata=metadata,
    )


def _apply_rec_loops_override(cfg_base: V72ModelConfig, cand_rec_loops: int) -> V72ModelConfig:
    """Apply optional `K_test` override AFTER loading checkpoint params with `K_train`."""
    k_req = int(cand_rec_loops)
    if k_req <= 0 or cfg_base.rec_core_len <= 0 or k_req == cfg_base.rec_loops:
        return cfg_base
    with_fn = getattr(cfg_base, "with_rec_loops", None)
    if callable(with_fn):
        return with_fn(k_req)
    return replace(cfg_base, rec_loops=k_req)


def _load_v72_infer_params(
    ckpt_path: str,
    arch: str,
    rkops: dict[str, Any],
    device: jax.Device,
    *,
    seed: int = 42,
    wire_version: int = WIRE_VERSION_V72,
    cfg_override: V72ModelConfig | None = None,
    cand_rec_loops: int = 0,
    pack_weights_jit: Any = None,
    pack_infer_jit: Any = None,
) -> tuple[V72ModelConfig, EvalInferParams]:
    ckpt_cfg = (
        cfg_override
        if cfg_override is not None
        else _resolve_v72_cfg_from_ckpt(ckpt_path, arch, wire_version=int(wire_version))
    )
    if ckpt_path == "__synthetic__":
        params: ParamsDict = init_model_params(ckpt_cfg, seed=seed)
    else:
        params = load_safetensors_params(ckpt_path, ckpt_cfg)
    cfg = _apply_rec_loops_override(ckpt_cfg, cand_rec_loops)
    sh = jax.sharding.SingleDeviceSharding(device)
    params_d = jax.device_put(params, sh)
    mega = rkops.get("rollout_mega_6l")
    use_mega = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    if use_mega:
        pw_fn = (
            pack_weights_jit
            if pack_weights_jit is not None
            else jax.jit(lambda p: mega.pack_weights(p, cfg))
        )
        stacked = pw_fn(params_d)
    else:
        stacked = None
    pi_fn = (
        pack_infer_jit
        if pack_infer_jit is not None
        else jax.jit(lambda p, sw: pack_eval_infer_params(p, cfg, sw))
    )
    inf = pi_fn(params_d, stacked)
    return cfg, inf


def _run_ktest_diagnostics(
    *,
    hero_params_raw: ParamsDict,
    hero_ckpt_cfg: V72ModelConfig,
    hero_rkops: dict[str, Any],
    hero_jit: Callable[..., Any],
    hero_inf: EvalInferParams,
    opp_adapter: Any,
    opp_type: str,
    eval_pool: ExtEvalPool,
    buckets: tuple[int, ...],
    p2_buckets: tuple[int, ...],
    device: jax.Device,
    is_cpu: bool,
    diag_out_path: str,
    eff_cand_wv: int,
    eff_opp_wv: int,
    max_turns: int = 4096,
    probe_seed: int = 81000,
) -> dict[str, Any]:
    """Run stratified `k in {1, 2, 3, 4}` loop convergence diagnostics on up to 4,096 turns."""
    sh = jax.sharding.SingleDeviceSharding(device)
    cohort_b = int(eval_pool.batch_per_cohort)
    probe_games = max(4, min(cohort_b, 256))
    reset_need_v73 = eff_cand_wv != WIRE_VERSION_V72 or eff_opp_wv != WIRE_VERSION_V72
    if reset_need_v73:
        try:
            eval_pool.reset_ext_eval(
                seed=int(probe_seed),
                total_games=int(probe_games),
                bidirectional=False,
                indep_dir_seeds=True,
                use_aivat=False,
                opp_type=opp_type,
                hero_wire_version=eff_cand_wv,
                opp_wire_version=eff_opp_wv,
            )
        except TypeError:
            eval_pool.reset_ext_eval(
                seed=int(probe_seed),
                total_games=int(probe_games),
                bidirectional=False,
                indep_dir_seeds=True,
                use_aivat=False,
                opp_type=opp_type,
            )
    else:
        eval_pool.reset_ext_eval(
            seed=int(probe_seed),
            total_games=int(probe_games),
            bidirectional=False,
            indep_dir_seeds=True,
            use_aivat=False,
            opp_type=opp_type,
        )

    tok_chunks: list[np.ndarray] = []
    ev_chunks: list[np.ndarray] = []
    el_chunks: list[np.ndarray] = []
    db_chunks: list[np.ndarray] = []
    lc_chunks: list[np.ndarray] = []
    ext_chunks: list[np.ndarray] = []
    cf_chunks: list[np.ndarray] = []
    collected = 0
    has_tok_ext = hero_ckpt_cfg.has_tok_ext
    has_cand_feat = hero_ckpt_cfg.has_cand_feat
    max_per_tick = 128

    prep = eval_pool.prepare_cohort_initial(0, buckets, buckets)
    has_async_opp = hasattr(opp_adapter, "stage_to_device") and hasattr(
        opp_adapter, "launch_staged"
    )
    probe_ticks = 0
    while (
        (not bool(prep.get("cohort_done", False))) and collected < max_turns and probe_ticks < 2048
    ):
        n_hero = int(prep.get("n_hero", 0))
        h_np: np.ndarray | None = None
        if n_hero > 0:
            tok_h = np.asarray(prep["hero_tok_pad128_u16"])
            ev_h = np.asarray(prep["hero_events_u32"])
            el_h = np.asarray(prep["hero_event_lens"], dtype=np.int32)
            db_h = np.asarray(prep["hero_desc_bk"])
            lc_h = np.asarray(prep["hero_legal_counts"], dtype=np.int32)
            act_ids = np.flatnonzero(lc_h[:n_hero] >= 2)
            if act_ids.size > 0:
                rem = max_turns - collected
                take_n = min(int(act_ids.size), max_per_tick, rem)
                if take_n < int(act_ids.size):
                    stride_idx = np.linspace(0, int(act_ids.size) - 1, take_n, dtype=np.int32)
                    pick = act_ids[stride_idx]
                else:
                    pick = act_ids[:take_n]
                tok_chunks.append(np.array(tok_h[pick], copy=True))
                ev_chunks.append(np.array(ev_h[pick], copy=True))
                el_chunks.append(np.array(el_h[pick], copy=True))
                db_chunks.append(np.array(db_h[pick], copy=True))
                lc_chunks.append(np.array(lc_h[pick], copy=True))
                if has_tok_ext and ("hero_tok_ext_u16" in prep):
                    ext_chunks.append(
                        np.array(np.asarray(prep["hero_tok_ext_u16"])[pick], copy=True)
                    )
                if has_cand_feat and ("hero_cand_feat_u16" in prep):
                    cf_chunks.append(
                        np.array(np.asarray(prep["hero_cand_feat_u16"])[pick], copy=True)
                    )
                collected += int(pick.size)
            h_host: tuple[np.ndarray, ...] = (
                np.array(tok_h, copy=True).reshape(-1) if is_cpu else tok_h.reshape(-1),
                np.array(ev_h, copy=True) if is_cpu else ev_h,
                np.array(el_h, copy=True) if is_cpu else el_h,
                np.array(db_h, copy=True) if is_cpu else db_h,
                np.array(lc_h, copy=True) if is_cpu else lc_h,
            )
            if has_tok_ext and ("hero_tok_ext_u16" in prep):
                te_h = np.asarray(prep["hero_tok_ext_u16"])
                h_host = h_host + (
                    np.array(te_h, copy=True).reshape(-1) if is_cpu else te_h.reshape(-1),
                )
                if has_cand_feat and ("hero_cand_feat_u16" in prep):
                    cf_h = np.asarray(prep["hero_cand_feat_u16"])
                    h_host = h_host + (
                        np.array(cf_h, copy=True).reshape(-1) if is_cpu else cf_h.reshape(-1),
                    )
            h_out = hero_jit(hero_inf, *jax.device_put(h_host, sh))
            h_best_d = h_out[0] if isinstance(h_out, tuple) else h_out
            h_np = np.asarray(jax.device_get(h_best_d), dtype=np.int32)

        o_np: np.ndarray | None = None
        p2_np: np.ndarray | None = None
        if int(prep.get("n_opp", 0)) > 0:
            if has_async_opp:
                o_d = opp_adapter.launch_staged(opp_adapter.stage_to_device(prep, is_cpu))
            else:
                o_d = opp_adapter.put_and_launch(prep, is_cpu)
            if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
                _, a0_d, n0, a1_d, n1 = o_d
                a0_r, a1_r = jax.device_get((a0_d, a1_d))
                o_np = np.concatenate(
                    (
                        np.asarray(a0_r, dtype=np.int32)[: int(n0)],
                        np.asarray(a1_r, dtype=np.int32)[: int(n1)],
                    ),
                    axis=0,
                )
            else:
                o_np = np.asarray(jax.device_get(o_d), dtype=np.int32)
            if opp_type == "mortal0308":
                p2 = eval_pool.check_mortal_pass2(0, o_np, p2_buckets)
                if int(p2.get("n_pass2", 0)) > 0:
                    p2_np = opp_adapter.launch_mortal_p2(p2, is_cpu)

        if opp_type == "mortal0308":
            prep = eval_pool.step_and_prepare_mortal(0, h_np, o_np, p2_np, buckets, buckets)
        elif opp_type == "epsilon760":
            prep = eval_pool.step_and_prepare_epsilon(0, h_np, o_np, buckets, buckets)
        elif opp_type == "v71":
            prep = eval_pool.step_and_prepare_v71(0, h_np, o_np, buckets, buckets)
        else:
            prep = eval_pool.step_and_prepare_v72(0, h_np, o_np, buckets, buckets)
        probe_ticks += 1

    if collected == 0:
        payload: dict[str, Any] = {
            "preset": hero_ckpt_cfg.preset,
            "k_train": int(hero_ckpt_cfg.rec_loops),
            "probe_seed": int(probe_seed),
            "num_turns": 0,
            "per_k": {},
            "transitions": {},
            "overthinking_flag": False,
            "dead_loop_flag": False,
        }
        atomic_write_json(diag_out_path, payload)
        return payload

    tok_all = np.concatenate(tok_chunks, axis=0)
    ev_all = np.concatenate(ev_chunks, axis=0)
    el_all = np.concatenate(el_chunks, axis=0)
    db_all = np.concatenate(db_chunks, axis=0)
    lc_all = np.concatenate(lc_chunks, axis=0)
    ext_all = np.concatenate(ext_chunks, axis=0) if ext_chunks else None
    cf_all = np.concatenate(cf_chunks, axis=0) if cf_chunks else None

    params_d = jax.device_put(hero_params_raw, sh)
    mega = hero_rkops.get("rollout_mega_6l")
    chunk_sz = min(512, collected)
    k_vals = (1, 2, 3, 4)
    logits_by_k: dict[int, np.ndarray] = {}
    for k_val in k_vals:
        cfg_k = _apply_rec_loops_override(hero_ckpt_cfg, k_val)
        use_mega_k = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and supports_vertical_vmem_backbone(cfg_k)
            and cfg_k.enable_graph_bias
        )
        sw_k = (
            jax.jit(lambda p, _c=cfg_k: mega.pack_weights(p, _c))(params_d) if use_mega_k else None
        )
        inf_k = jax.jit(lambda p, sw, _c=cfg_k: pack_eval_infer_params(p, _c, sw))(params_d, sw_k)
        jit_k = _make_v72_greedy_with_logits_jit(cfg_k, hero_rkops, apply_agari_certified=False)
        lg_parts: list[np.ndarray] = []
        for s_idx in range(0, collected, chunk_sz):
            e_idx = min(collected, s_idx + chunk_sz)
            cur_n = e_idx - s_idx
            pad_n = chunk_sz - cur_n
            if pad_n > 0:
                t_c = np.pad(tok_all[s_idx:e_idx], ((0, pad_n), (0, 0), (0, 0)))
                ev_c = np.pad(ev_all[s_idx:e_idx], ((0, pad_n), (0, 0)))
                el_c = np.pad(el_all[s_idx:e_idx], ((0, pad_n),))
                db_c = np.pad(db_all[s_idx:e_idx], ((0, pad_n), (0, 0), (0, 0)), constant_values=-1)
                lc_c = np.pad(lc_all[s_idx:e_idx], ((0, pad_n),), constant_values=1)
                ext_c = (
                    np.pad(ext_all[s_idx:e_idx], ((0, pad_n), (0, 0), (0, 0)))
                    if ext_all is not None
                    else None
                )
                cf_c = (
                    np.pad(cf_all[s_idx:e_idx], ((0, pad_n), (0, 0), (0, 0)))
                    if cf_all is not None
                    else None
                )
            else:
                t_c = tok_all[s_idx:e_idx]
                ev_c = ev_all[s_idx:e_idx]
                el_c = el_all[s_idx:e_idx]
                db_c = db_all[s_idx:e_idx]
                lc_c = lc_all[s_idx:e_idx]
                ext_c = ext_all[s_idx:e_idx] if ext_all is not None else None
                cf_c = cf_all[s_idx:e_idx] if cf_all is not None else None
            c_in: tuple[np.ndarray, ...] = (t_c.reshape(-1), ev_c, el_c, db_c, lc_c)
            if ext_c is not None:
                c_in = c_in + (ext_c.reshape(-1),)
                if cf_c is not None:
                    c_in = c_in + (cf_c.reshape(-1),)
            _, lg_d = jit_k(inf_k, *jax.device_put(c_in, sh))
            lg_parts.append(np.asarray(jax.device_get(lg_d), dtype=np.float32)[:cur_n])
        logits_by_k[k_val] = np.concatenate(lg_parts, axis=0)

    valid = np.arange(32, dtype=np.int32)[None, :] < lc_all[:, None]
    per_k_stats: dict[str, dict[str, float]] = {}
    probs_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k_val in k_vals:
        lg = logits_by_k[k_val].astype(np.float64)
        masked = np.where(valid, lg, -1.0e30)
        mx = np.max(masked, axis=-1, keepdims=True)
        shifted = np.where(valid, masked - mx, -1.0e30)
        ex = np.where(valid, np.exp(np.maximum(shifted, -80.0)), 0.0)
        se = np.maximum(np.sum(ex, axis=-1, keepdims=True), 1.0e-30)
        log_p = np.where(valid, shifted - np.log(se), -1.0e30)
        p = np.where(valid, ex / se, 0.0)
        top1 = np.argmax(masked, axis=-1).astype(np.int32)
        ent = -np.sum(np.where(valid, p * log_p, 0.0), axis=-1)
        probs_by_k[k_val] = (p, log_p, top1)
        per_k_stats[str(k_val)] = {
            "entropy_mean": float(np.mean(ent)),
            "entropy_median": float(np.median(ent)),
            "entropy_p90": float(np.percentile(ent, 90)),
        }

    transitions: dict[str, dict[str, float]] = {}
    for k_cur in (2, 3, 4):
        k_prev = k_cur - 1
        p_prev, lp_prev, t1_prev = probs_by_k[k_prev]
        _, lp_cur, t1_cur = probs_by_k[k_cur]
        d_kl = np.maximum(np.sum(np.where(valid, p_prev * (lp_prev - lp_cur), 0.0), axis=-1), 0.0)
        transitions[f"{k_prev}->{k_cur}"] = {
            "kl_mean": float(np.mean(d_kl)),
            "kl_median": float(np.median(d_kl)),
            "kl_p90": float(np.percentile(d_kl, 90)),
            "p_flip": float(np.mean(t1_prev != t1_cur)),
            "early_exit_1e3_rate": float(np.mean(d_kl < 1.0e-3)),
        }

    kl_12 = transitions["1->2"]["kl_mean"]
    kl_23 = transitions["2->3"]["kl_mean"]
    kl_34 = transitions["3->4"]["kl_mean"]
    pf_12 = transitions["1->2"]["p_flip"]
    pf_34 = transitions["3->4"]["p_flip"]
    dead_loop_flag = bool(hero_ckpt_cfg.rec_loops >= 2 and kl_12 < 1.0e-3 and pf_12 < 0.01)
    overthinking_flag = bool(
        (kl_23 > 1.5 * max(kl_12, 1.0e-4)) or (kl_34 > 1.5 * max(kl_23, 1.0e-4)) or (pf_34 > 0.25)
    )
    payload = {
        "preset": hero_ckpt_cfg.preset,
        "k_train": int(hero_ckpt_cfg.rec_loops),
        "probe_seed": int(probe_seed),
        "num_turns": int(collected),
        "per_k": per_k_stats,
        "transitions": transitions,
        "overthinking_flag": overthinking_flag,
        "dead_loop_flag": dead_loop_flag,
    }
    atomic_write_json(diag_out_path, payload)
    return payload


def _select_v72_greedy_action(
    logits_bk: jax.Array,
    desc_bk: jax.Array,
    lcs_i32: jax.Array,
    tok_3d: jax.Array,
    *,
    apply_agari_certified: bool = False,
) -> jax.Array:
    """Select greedy legal action index `[B]` i32 with optional RC-7 AgariOrder.CERTIFIED mask."""
    lc = lcs_i32.astype(jnp.int32)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid = slot_k < lc[:, None]
    lg_f32 = logits_bk.astype(jnp.float32)
    if (not apply_agari_certified) or int(tok_3d.shape[-1]) < 117:
        return jnp.argmax(jnp.where(valid, lg_f32, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)
    from ..search_opd_tpu import extract_public_turn_flags

    flags = extract_public_turn_flags(desc_bk, lc, tok_3d)
    raw_cb = flags.cert_bottom_mask & valid & (lc[:, None] >= 2)
    suppress_cb = raw_cb & jnp.any(valid & (~raw_cb), axis=-1, keepdims=True)
    act_ok = valid & (~suppress_cb)
    ct_ok = flags.cert_top_mask & valid
    has_ct = jnp.any(ct_ok, axis=-1, keepdims=True)
    eff_mask = jnp.where(has_ct, ct_ok, act_ok)
    return jnp.argmax(jnp.where(eff_mask, lg_f32, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)


def _make_v72_greedy_jit(
    cfg: V72ModelConfig,
    rkops: dict[str, Any],
    *,
    apply_agari_certified: bool = False,
) -> Callable[..., jax.Array]:
    rkops_frozen = dict(rkops)
    use_cert = bool(apply_agari_certified)

    @jax.jit
    def _step(
        inf: EvalInferParams,
        tok_pad128_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        desc_bk: jax.Array,
        lcs_i32: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> jax.Array:
        tok_3d = tok_pad128_u16.reshape(-1, 39, 128) if tok_pad128_u16.ndim == 1 else tok_pad128_u16
        tok_ext_3d = (
            (
                tok_ext_u16.reshape(-1, 39, TOK_EXT_COLS_V73)
                if tok_ext_u16.ndim == 1
                else tok_ext_u16
            )
            if tok_ext_u16 is not None
            else None
        )
        cf_3d = (
            (
                cand_feat_u16.reshape(-1, 32, CAND_FEAT_COLS_V73)
                if cand_feat_u16.ndim == 1
                else cand_feat_u16
            )
            if cand_feat_u16 is not None
            else None
        )
        p_dict = eval_infer_params_to_dict(inf)
        logits = forward_model(
            p_dict,
            cfg,
            tok_3d,
            tokens_ext_bf16=tok_ext_3d,
            events_u32=ev_u32,
            event_lens=el_i32,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_3d,
            legal_counts=lcs_i32,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops_frozen,
        ).action_logits
        assert logits is not None
        return _select_v72_greedy_action(
            logits, desc_bk, lcs_i32, tok_3d, apply_agari_certified=use_cert
        )

    return _step


def _make_v72_greedy_with_logits_jit(
    cfg: V72ModelConfig,
    rkops: dict[str, Any],
    *,
    apply_agari_certified: bool = False,
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    rkops_frozen = dict(rkops)
    use_cert = bool(apply_agari_certified)

    @jax.jit
    def _step(
        inf: EvalInferParams,
        tok_pad128_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        desc_bk: jax.Array,
        lcs_i32: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        tok_3d = tok_pad128_u16.reshape(-1, 39, 128) if tok_pad128_u16.ndim == 1 else tok_pad128_u16
        tok_ext_3d = (
            (
                tok_ext_u16.reshape(-1, 39, TOK_EXT_COLS_V73)
                if tok_ext_u16.ndim == 1
                else tok_ext_u16
            )
            if tok_ext_u16 is not None
            else None
        )
        cf_3d = (
            (
                cand_feat_u16.reshape(-1, 32, CAND_FEAT_COLS_V73)
                if cand_feat_u16.ndim == 1
                else cand_feat_u16
            )
            if cand_feat_u16 is not None
            else None
        )
        p_dict = eval_infer_params_to_dict(inf)
        logits = forward_model(
            p_dict,
            cfg,
            tok_3d,
            tokens_ext_bf16=tok_ext_3d,
            events_u32=ev_u32,
            event_lens=el_i32,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_3d,
            legal_counts=lcs_i32,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops_frozen,
        ).action_logits
        assert logits is not None
        lg_f32 = logits.astype(jnp.float32)
        best = _select_v72_greedy_action(
            lg_f32, desc_bk, lcs_i32, tok_3d, apply_agari_certified=use_cert
        )
        return best, lg_f32

    return _step


def _extract_best_idx(out: Any) -> jax.Array:
    """Normalize opponent forward output `(logits, best_idx)` or `logits` into `best_idx [B]`."""
    if isinstance(out, tuple):
        if len(out) >= 2 and out[1] is not None:
            return jnp.asarray(out[1], dtype=jnp.int32)
        return jnp.argmax(jnp.asarray(out[0], dtype=jnp.float32), axis=-1).astype(jnp.int32)
    arr = jnp.asarray(out)
    if arr.ndim == 1:
        return arr.astype(jnp.int32)
    return jnp.argmax(arr.astype(jnp.float32), axis=-1).astype(jnp.int32)


def _call_with_optional_precision(fn: Callable[..., Any], *args: Any, precision: str) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, precision=precision)
    if "precision" in sig.parameters:
        return fn(*args, precision=precision)
    return fn(*args)


def _align128_elems(n: int) -> int:
    return (n + 127) & ~127


def _eps_flat_layout(
    bsz: int,
    max_ev: int,
    max_tr: int,
    max_act: int,
    rel_attr_only: bool,
) -> tuple[
    tuple[tuple[str, int, int, tuple[int, ...]], ...],
    int,
    tuple[tuple[str, int, int, tuple[int, ...]], ...],
    int,
    tuple[str, int, int, tuple[int, ...]],
    int,
]:
    """Exact 128-element-aligned flat 1D layout matching C++ `compute_eps_flat_layout`."""
    s_len = 39 + max_ev
    i32_specs: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("round_cat", (bsz, 21)),
        ("seat_cat", (bsz, 4, 21)),
        ("tile_cat", (bsz, 34, 18)),
        ("event_cat", (bsz, max_ev, 12)),
        ("n_events", (bsz,)),
        ("trans_cat", (bsz, max_tr, 18)),
        ("trans_code", (bsz, max_tr, 39)),
        ("n_trans", (bsz,)),
        ("action_col", (bsz, max_act, 6)),
        ("n_actions", (bsz,)),
    )
    f32_specs: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("round_scalar", (bsz, 1)),
        ("seat_scalar", (bsz, 4, 2)),
        ("event_scalar", (bsz, max_ev, 1)),
        ("trans_scalar", (bsz, max_tr, 6)),
        ("discard_exact", (bsz, max_tr, 8)),
        ("action_exact", (bsz, max_act, 10)),
        ("prior", (bsz, max_act)),
    )

    def _pack_slices(
        specs: tuple[tuple[str, tuple[int, ...]], ...],
    ) -> tuple[tuple[tuple[str, int, int, tuple[int, ...]], ...], int]:
        cur = 0
        out: list[tuple[str, int, int, tuple[int, ...]]] = []
        for name, shp in specs:
            numel = 1
            for dim in shp:
                numel *= dim
            out.append((name, cur, cur + numel, shp))
            cur += _align128_elems(numel)
        return tuple(out), cur

    i32_slices, total_i32 = _pack_slices(i32_specs)
    f32_slices, total_f32 = _pack_slices(f32_specs)
    if rel_attr_only:
        rel_name = "rel_attr"
        rel_shp: tuple[int, ...] = (bsz, s_len, 9)
        rel_numel = bsz * s_len * 9
    else:
        rel_name = "rel_codes"
        rel_shp = (bsz, s_len, s_len, 2)
        rel_numel = bsz * s_len * s_len * 2
    rel_slice = (rel_name, 0, rel_numel, rel_shp)
    total_i16 = _align128_elems(rel_numel)
    return i32_slices, total_i32, f32_slices, total_f32, rel_slice, total_i16


def _pack_eps_dict_to_flat(batch: dict[str, Any]) -> dict[str, Any]:
    """Pack a legacy 18-key Epsilon dict into 3 dtype-pure 128-aligned flat 1D NumPy arrays."""
    bsz = int(batch["round_cat"].shape[0])
    max_ev = int(batch["event_cat"].shape[1])
    max_tr = int(batch["trans_cat"].shape[1])
    max_act = int(batch["action_col"].shape[1])
    rel_attr_only = "rel_attr" in batch

    i32_slices, total_i32, f32_slices, total_f32, rel_slice, total_i16 = _eps_flat_layout(
        bsz, max_ev, max_tr, max_act, rel_attr_only
    )
    flat_i32 = np.zeros((total_i32,), dtype=np.int32)
    for name, s, e, _ in i32_slices:
        if e > s:
            flat_i32[s:e] = np.asarray(batch[name], dtype=np.int32).reshape(-1)
    flat_f32 = np.zeros((total_f32,), dtype=np.float32)
    for name, s, e, _ in f32_slices:
        if e > s:
            flat_f32[s:e] = np.asarray(batch[name], dtype=np.float32).reshape(-1)
    flat_i16 = np.zeros((total_i16,), dtype=np.int16)
    rel_name, rs, re, _ = rel_slice
    if re > rs:
        flat_i16[rs:re] = np.asarray(batch[rel_name], dtype=np.int16).reshape(-1)
    return {
        "flat_i32": flat_i32,
        "flat_f32": flat_f32,
        "flat_i16": flat_i16,
        "bsz": bsz,
        "max_ev": max_ev,
        "max_tr": max_tr,
        "max_act": max_act,
        "rel_attr_only": rel_attr_only,
    }


def _unpack_eps_flat(
    flat_i32: jax.Array,
    flat_f32: jax.Array,
    flat_i16: jax.Array,
    spec: tuple[int, int, int, int, bool],
) -> dict[str, jax.Array]:
    """Static-slice unpack of 3 flat 1D Epsilon device arrays back into the exact 18-key dict."""
    bsz, max_ev, max_tr, max_act, rel_attr_only = spec
    i32_slices, _, f32_slices, _, rel_slice, _ = _eps_flat_layout(
        bsz, max_ev, max_tr, max_act, rel_attr_only
    )
    out: dict[str, jax.Array] = {}
    for name, s, e, shp in i32_slices:
        out[name] = flat_i32[s:e].reshape(shp)
    for name, s, e, shp in f32_slices:
        out[name] = flat_f32[s:e].reshape(shp)
    rel_name, rs, re, rshp = rel_slice
    out[rel_name] = flat_i16[rs:re].reshape(rshp)
    return out


def _pick_bucket_ext(n_items: int, buckets: Sequence[int]) -> int:
    """Return smallest ascending static bucket >= `n_items` (clamped to `buckets[-1]`)."""
    n_i = int(n_items)
    for b in buckets:
        bi = int(b)
        if n_i <= bi:
            return bi
    return int(buckets[-1])


def _concat_pad_axis0(
    a0: np.ndarray,
    n0: int,
    a1: np.ndarray,
    n1: int,
    b_pad: int,
    pad_val: float = 0,
) -> np.ndarray:
    """Concatenate `a0[:n0]` and `a1[:n1]` along axis 0 and pad up to `b_pad`."""
    arr0 = np.asarray(a0)
    arr1 = np.asarray(a1)
    out = np.empty((int(b_pad), *arr0.shape[1:]), dtype=arr0.dtype)
    if n0 > 0:
        out[:n0] = arr0[:n0]
    if n1 > 0:
        out[n0 : n0 + n1] = arr1[:n1]
    if n0 + n1 < int(b_pad):
        out[n0 + n1 :] = pad_val
    return out


def _resolve_tail_merge_alive_cap(
    buckets: Sequence[int],
    cfg_cohort_batch: int,
    cohort_b: int,
    *,
    has_merged_hero_selector: bool,
) -> int:
    """Resolve `n_alive_0 + n_alive_1` threshold for dual-cohort lockstep tail merging.

    0-ply evaluation (and selectors without `select_merged_cohort_actions`) keeps the
    conservative `256` cap so 0-ply ping-pong overlap stays untouched. Search mode with
    a merged dual-cohort selector merges up to `min(2 * buckets[-1], 2 * cfg_cohort_batch,
    2 * cohort_b)` (e.g. `2048` when `cohort_b=1024, buckets[-1]=1024`), because in
    bidirectional `1v3`/`3v1` evaluation `n_hero ~= 0.5 * n_alive` and
    `n_opp ~= 0.5 * n_alive`; `_can_merge_hero_counts(..., max_bucket)` and
    `_can_merge_opp_preps(..., max_bucket)` strictly enforce `<= max_bucket` on both
    neural batches so zero new XLA compiles can ever be triggered.
    """
    if not has_merged_hero_selector:
        return min(256, int(cfg_cohort_batch), int(cohort_b))
    max_bucket = int(buckets[-1])
    return min(2 * max_bucket, 2 * int(cfg_cohort_batch), 2 * int(cohort_b))


def _resolve_eps_search_opp_buckets(
    buckets: Sequence[int],
    cohort_b: int,
    *,
    explicit_nn_buckets: bool = False,
) -> tuple[int, ...]:
    """Return compact per-cohort opp buckets for Epsilon-760 lockstep search mode.

    In search mode, Epsilon-760 opponent inference stays unmerged per cohort (`n_opp <=
    cohort_b`, `<1.5%` of tick wall time), while each Pallas `(bsz, max_ev, max_tr, max_act)`
    graph takes `~8.6s` to compile. Pairing C++ `epsilon_force_max_bucket=True` (single
    `(112, 96, 48)` shape) with coarse `(64, 256, 512, 1024)` buckets (clamped to `cohort_b`)
    cuts cold warmup from `24 -> 4` compiles (`~206.5s -> ~35s`) with zero mid-eval recompiles
    because C++ receives the exact same `opp_buckets`.
    """
    bc = max(1, int(cohort_b))
    base = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
    if bc < 128 or (explicit_nn_buckets and base and len(base) <= 4):
        small = tuple(b for b in base if b <= bc)
        if not small:
            return (bc,)
        return small if small[-1] >= bc else (*small, bc)
    coarse = [b for b in (64, 256, 512, 1024) if b <= bc]
    if (not coarse) or coarse[-1] < bc:
        coarse.append(bc)
    return tuple(coarse)


def _resolve_eps_warmup_plan(
    opp_buckets: Sequence[int],
    *,
    force_max_bucket: bool,
) -> tuple[tuple[int, ...], tuple[tuple[int, int, int], ...]]:
    """Return `(warmup_bsz_buckets, warmup_ev_tr_act_shapes)` for Epsilon-760 cold warmup."""
    b_set = {int(b) for b in opp_buckets if int(b) > 0}
    if force_max_bucket:
        return tuple(sorted(b_set)), ((112, 96, 48),)
    if b_set and max(b_set) >= 128:
        b_set.add(64)
    return tuple(sorted(b_set)), ((32, 48, 48), (64, 64, 48), (112, 96, 48))


def _resolve_merged_opp_buckets(
    buckets: Sequence[int],
    cohort_b: int,
    opp_type: str,
    *,
    has_merged_hero_selector: bool,
    explicit_nn_buckets: bool,
    has_opp_adapter_override: bool,
) -> tuple[int, ...]:
    """Resolve merged-opponent buckets, adding `max_b + 128` headroom in default search mode.

    At `cohort_b >= 1024` in bidirectional `1v3`/`3v1` search (`n_alive = 2048`), `n_opp`
    fluctuates in `1025..1060` on ticks `1..25`. Extending only the internal merged-opponent
    bucket ladder with `max_b + 128` (`1152`, exact 128-lane TPU MXU tile multiple) when
    `opp_type in ("mortal0308", "v71", "v72")` eliminates `n_opp` unmerge blips without
    mutating `default_nn_buckets` or clashing with `search_v8_tpu.py` `hero_buckets`.
    """
    base = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
    if (
        has_merged_hero_selector
        and (not explicit_nn_buckets)
        and (not has_opp_adapter_override)
        and opp_type in ("mortal0308", "v71", "v72")
        and int(cohort_b) >= 1024
        and base
        and base[-1] == int(cohort_b)
        and (base[-1] % 128) == 0
    ):
        return (*base, base[-1] + 128)
    return base


def _can_merge_hero_counts(
    prep0: dict[str, Any],
    prep1: dict[str, Any],
    max_bucket: int,
) -> bool:
    """Return True iff combined dual-cohort hero decisions fit within `max_bucket`."""
    return int(prep0.get("n_hero", 0)) + int(prep1.get("n_hero", 0)) <= int(max_bucket)


def _opp_preps_structurally_mergeable(
    prep0: dict[str, Any],
    prep1: dict[str, Any],
    opp_type: str,
) -> bool:
    """Check structural opponent key compatibility for tail merging (bucket-independent)."""
    n0 = int(prep0.get("n_opp", 0))
    n1 = int(prep1.get("n_opp", 0))
    for p, n in ((prep0, n0), (prep1, n1)):
        if n <= 0:
            continue
        if opp_type == "mortal0308":
            has_obs = ("opp_obs_bin" in p and "opp_obs_cont" in p) or ("opp_obs" in p)
            if not (has_obs and "opp_mask46" in p):
                return False
        elif opp_type == "v71":
            if not ("opp_tokens" in p and "opp_cands" in p and "opp_n_legal" in p):
                return False
        elif opp_type == "v72":
            req = (
                "opp_tok_pad128_u16",
                "opp_events_u32",
                "opp_event_lens",
                "opp_desc_bk",
                "opp_legal_counts",
            )
            if not all(k in p for k in req):
                return False
        else:
            return False
    return not (
        opp_type == "mortal0308"
        and n0 > 0
        and n1 > 0
        and ("opp_obs_bin" in prep0) != ("opp_obs_bin" in prep1)
    )


def _can_merge_opp_preps(
    prep0: dict[str, Any],
    prep1: dict[str, Any],
    opp_type: str,
    max_bucket: int,
) -> bool:
    """Check whether two cohort preps expose compatible opponent arrays for tail merging."""
    n0 = int(prep0.get("n_opp", 0))
    n1 = int(prep1.get("n_opp", 0))
    if n0 + n1 > int(max_bucket):
        return False
    return _opp_preps_structurally_mergeable(prep0, prep1, opp_type)


def _merge_opp_preps(
    prep0: dict[str, Any],
    prep1: dict[str, Any],
    opp_type: str,
    buckets: Sequence[int],
) -> tuple[dict[str, Any] | None, int, int]:
    """Merge opponent Pass-1 arrays from cohorts 0 and 1 into one bucket-padded prep dict."""
    n0 = int(prep0.get("n_opp", 0))
    n1 = int(prep1.get("n_opp", 0))
    if n0 <= 0 and n1 <= 0:
        return None, 0, 0
    if n0 > 0 and n1 <= 0:
        return prep0, n0, 0
    if n0 <= 0 and n1 > 0:
        return prep1, 0, n1

    n_tot = n0 + n1
    b_o = _pick_bucket_ext(n_tot, buckets)
    if opp_type == "mortal0308":
        if "opp_obs_bin" in prep0 and "opp_obs_bin" in prep1:
            return (
                {
                    "n_opp": n_tot,
                    "b_opp": b_o,
                    "opp_obs_bin": _concat_pad_axis0(
                        prep0["opp_obs_bin"], n0, prep1["opp_obs_bin"], n1, b_o, 0
                    ),
                    "opp_obs_cont": _concat_pad_axis0(
                        prep0["opp_obs_cont"], n0, prep1["opp_obs_cont"], n1, b_o, 0.0
                    ),
                    "opp_mask46": _concat_pad_axis0(
                        prep0["opp_mask46"], n0, prep1["opp_mask46"], n1, b_o, 1
                    ),
                },
                n0,
                n1,
            )
        return (
            {
                "n_opp": n_tot,
                "b_opp": b_o,
                "opp_obs": _concat_pad_axis0(prep0["opp_obs"], n0, prep1["opp_obs"], n1, b_o, 0.0),
                "opp_mask46": _concat_pad_axis0(
                    prep0["opp_mask46"], n0, prep1["opp_mask46"], n1, b_o, 1
                ),
            },
            n0,
            n1,
        )

    if opp_type == "v71":
        merged_v71: dict[str, Any] = {
            "n_opp": n_tot,
            "b_opp": b_o,
            "opp_tokens": _concat_pad_axis0(
                prep0["opp_tokens"], n0, prep1["opp_tokens"], n1, b_o, 0
            ),
            "opp_cands": _concat_pad_axis0(prep0["opp_cands"], n0, prep1["opp_cands"], n1, b_o, -1),
            "opp_n_legal": _concat_pad_axis0(
                prep0["opp_n_legal"], n0, prep1["opp_n_legal"], n1, b_o, 1
            ),
        }
        if "v71_cand_words_u32" in prep0 and "v71_cand_words_u32" in prep1:
            cw0 = np.asarray(prep0["v71_cand_words_u32"])
            cw1 = np.asarray(prep1["v71_cand_words_u32"])
            cw_out = np.zeros((cw0.shape[0], b_o, cw0.shape[2]), dtype=cw0.dtype)
            cw_out[:, :n0, :] = cw0[:, :n0, :]
            cw_out[:, n0:n_tot, :] = cw1[:, :n1, :]
            merged_v71["v71_cand_words_u32"] = cw_out
        return merged_v71, n0, n1

    merged_v72: dict[str, Any] = {
        "n_opp": n_tot,
        "b_opp": b_o,
        "opp_tok_pad128_u16": _concat_pad_axis0(
            prep0["opp_tok_pad128_u16"], n0, prep1["opp_tok_pad128_u16"], n1, b_o, 0
        ),
        "opp_events_u32": _concat_pad_axis0(
            prep0["opp_events_u32"], n0, prep1["opp_events_u32"], n1, b_o, 0
        ),
        "opp_event_lens": _concat_pad_axis0(
            prep0["opp_event_lens"], n0, prep1["opp_event_lens"], n1, b_o, 0
        ),
        "opp_desc_bk": _concat_pad_axis0(
            prep0["opp_desc_bk"], n0, prep1["opp_desc_bk"], n1, b_o, -1
        ),
        "opp_legal_counts": _concat_pad_axis0(
            prep0["opp_legal_counts"], n0, prep1["opp_legal_counts"], n1, b_o, 1
        ),
    }
    if "opp_tok_ext_u16" in prep0 and "opp_tok_ext_u16" in prep1:
        merged_v72["opp_tok_ext_u16"] = _concat_pad_axis0(
            prep0["opp_tok_ext_u16"], n0, prep1["opp_tok_ext_u16"], n1, b_o, 0
        )
    if "opp_cand_feat_u16" in prep0 and "opp_cand_feat_u16" in prep1:
        merged_v72["opp_cand_feat_u16"] = _concat_pad_axis0(
            prep0["opp_cand_feat_u16"], n0, prep1["opp_cand_feat_u16"], n1, b_o, 0
        )
    return merged_v72, n0, n1


def _merge_mortal_p2_dicts(
    p2_0: dict[str, Any],
    p2_1: dict[str, Any],
    p2_buckets: Sequence[int],
) -> dict[str, Any]:
    """Concatenate and pad two non-empty Mortal Pass-2 dicts into one `p2_buckets` launch."""
    n0 = int(p2_0.get("n_pass2", 0))
    n1 = int(p2_1.get("n_pass2", 0))
    n_tot = n0 + n1
    b_p2 = _pick_bucket_ext(n_tot, p2_buckets)
    if "obs_bin" in p2_0 and "obs_bin" in p2_1:
        return {
            "n_pass2": n_tot,
            "b_pass2": b_p2,
            "obs_bin": _concat_pad_axis0(p2_0["obs_bin"], n0, p2_1["obs_bin"], n1, b_p2, 0),
            "obs_cont": _concat_pad_axis0(p2_0["obs_cont"], n0, p2_1["obs_cont"], n1, b_p2, 0.0),
            "mask46": _concat_pad_axis0(p2_0["mask46"], n0, p2_1["mask46"], n1, b_p2, 1),
        }
    return {
        "n_pass2": n_tot,
        "b_pass2": b_p2,
        "obs": _concat_pad_axis0(p2_0["obs"], n0, p2_1["obs"], n1, b_p2, 0.0),
        "mask46": _concat_pad_axis0(p2_0["mask46"], n0, p2_1["mask46"], n1, b_p2, 1),
    }


@dataclass(frozen=True)
class _StagedCohort:
    """Device-resident inputs for one cohort, staged asynchronously off the main TPU thread."""

    cohort_done: bool
    hero_args: tuple[jax.Array, ...] | None = None
    opp_staged: Any = None
    opp_raw_prep: dict[str, Any] | None = None
    hero_prep_raw: dict[str, Any] | None = None
    cohort_idx: int = 0
    replay_prep: dict[str, Any] | None = None
    n_alive: int = 0
    raw_prep: dict[str, Any] | None = None


@dataclass
class _TwoStageHandle:
    """Two-stage H2D handle signaling as soon as Hero H2D finishes so Hero(cur) launches
    immediately while heavy opponent H2D (`mortal0308`/`epsilon760`) completes asynchronously
    on a dedicated `h2d_exec`."""

    hero_ev: threading.Event = field(default_factory=threading.Event)
    ok: bool = False
    cohort_done: bool = False
    hero_args: tuple[jax.Array, ...] | None = None
    opp_prep: dict[str, Any] | None = None
    opp_fut: Future[Any] | None = None
    step_fut: Future[None] | None = None
    n_alive: int = 0
    raw_prep: dict[str, Any] | None = None


class _OpponentAdapter:
    """Unified TPU-side opponent dispatcher for `mortal0308`, `epsilon760`, `v71`, `v72`."""

    def __init__(
        self,
        opp_type: str,
        opp_ckpt: str,
        opp_arch: str,
        opp_prec: str,
        rkops: dict[str, Any],
        device: jax.Device,
        *,
        use_packed_mortal: bool = True,
        use_pallas: bool | None = None,
        opp_wire_version: int = WIRE_VERSION_V72,
        opp_v72_cfg_override: V72ModelConfig | None = None,
    ) -> None:
        self.opp_type = opp_type
        self.opp_prec = opp_prec
        self.opp_wire_version = int(opp_wire_version)
        self.opp_v72_cfg: V72ModelConfig | None = opp_v72_cfg_override
        self.device = device
        self.sharding = jax.sharding.SingleDeviceSharding(device)
        self.use_packed_mortal = bool(use_packed_mortal)
        self.use_pallas = (
            (device.platform == "tpu")
            if use_pallas is None
            else (bool(use_pallas) and device.platform == "tpu")
        )
        self.params: Any = None
        self.jit_fn: Callable[..., jax.Array]
        self._load(opp_ckpt, opp_arch, rkops)

    def _load(self, opp_ckpt: str, opp_arch: str, rkops: dict[str, Any]) -> None:
        ot = self.opp_type
        self.vmem_weights: Any = None
        self.v71_scorer_weights: Hydra711ScorerVmemWeights | None = None
        self.v71_jit_packed: Callable[..., jax.Array] | None = None
        self.use_v71_cand_words: bool = False
        self.mortal_jit_nlc: Callable[..., jax.Array] | None = None
        self.mortal_jit_nchw: Callable[..., jax.Array] | None = None
        self.mortal_jit_packed: Callable[..., jax.Array] | None = None
        self.eps_jit_2d: Callable[..., jax.Array] | None = None
        self.eps_jit_flat: Callable[..., jax.Array] | None = None
        if ot == "v71":
            p_f32, v71_cfg = load_hydra711_params_and_config(opp_ckpt, precision="fp32")
            self.params = pack_hydra711_params(p_f32, self.opp_prec, device=self.device)
            prec = self.opp_prec
            v71_softcap = float(v71_cfg.logit_softcap)
            v71_rms_eps = float(v71_cfg.rms_eps)
            can_pallas_v71 = (
                self.use_pallas
                and prec == "bf16"
                and self.params.blk_qgkv_w.shape == (V711_DEPTH, 4 * V711_WIDTH, V711_WIDTH)
                and self.params.blk_ff0_w.shape == (V711_DEPTH, V711_FF, V711_WIDTH)
                and self.params.blk_q_norm.shape
                == (V711_DEPTH, V711_HEADS, V711_WIDTH // V711_HEADS)
            )
            if can_pallas_v71:
                self.vmem_weights = jax.device_put(
                    pack_hydra711_vmem_weights(self.params), self.sharding
                )
                self.v71_scorer_weights = jax.device_put(
                    pack_hydra711_scorer_vmem_weights(self.params), self.sharding
                )

            v71_net_mod = importlib.import_module("hydra3_tpu.ext.hydra711_net")
            v71_vmem_mod = importlib.import_module("hydra3_tpu.ext.hydra711_rollout_vmem")
            fwd_pallas: Callable[..., Any] | None = getattr(
                v71_net_mod, "hydra711_forward_pallas", None
            ) or getattr(v71_vmem_mod, "hydra711_forward_pallas", None)
            fwd_batch: Callable[..., Any] = hydra711_forward_batch
            fwd_active: Callable[..., Any] = (
                fwd_pallas if (can_pallas_v71 and fwd_pallas is not None) else fwd_batch
            )

            def _resolve_v71_sig(
                fn: Callable[..., Any],
            ) -> tuple[str | None, str | None, bool, bool, bool, bool, bool, bool, bool]:
                sig_params = inspect.signature(fn).parameters
                vm_kw = (
                    "packed_vmem_weights"
                    if "packed_vmem_weights" in sig_params
                    else ("vmem_weights" if "vmem_weights" in sig_params else None)
                )
                sc_kw = (
                    "packed_scorer_weights"
                    if "packed_scorer_weights" in sig_params
                    else ("scorer_weights" if "scorer_weights" in sig_params else None)
                )
                return (
                    vm_kw,
                    sc_kw,
                    "cand_words_u32" in sig_params,
                    "precision" in sig_params,
                    "use_pallas" in sig_params,
                    "cands" in sig_params,
                    "n_legal" in sig_params,
                    "logit_softcap" in sig_params,
                    "rms_eps" in sig_params,
                )

            (
                batch_vm_kw,
                batch_sc_kw,
                _,
                batch_has_prec,
                batch_has_pal,
                _,
                _,
                batch_has_softcap,
                batch_has_eps,
            ) = _resolve_v71_sig(fwd_batch)
            (
                act_vm_kw,
                act_sc_kw,
                act_has_cw,
                act_has_prec,
                act_has_pal,
                act_has_cands,
                act_has_n_leg,
                act_has_softcap,
                act_has_eps,
            ) = _resolve_v71_sig(fwd_active)
            use_pallas_flag = self.use_pallas
            self.use_v71_cand_words = can_pallas_v71 and act_has_cw

            @jax.jit
            def _v71_step(
                p: Any,
                vw: Hydra711VmemWeights | None,
                sw: Hydra711ScorerVmemWeights | None,
                tok: jax.Array,
                cands: jax.Array,
                n_leg: jax.Array,
            ) -> jax.Array:
                tok_3d = tok.reshape(-1, V71_SEQ_LEN, V71_TOKEN_WIDTH) if tok.ndim == 1 else tok
                cands_3d = (
                    cands.reshape(-1, V71_MAX_LEGAL_CANDS, V71_ACTION_WIDTH)
                    if cands.ndim == 1
                    else cands
                )
                kw: dict[str, Any] = {}
                if batch_has_prec:
                    kw["precision"] = prec
                if batch_has_pal:
                    kw["use_pallas"] = use_pallas_flag
                if batch_has_softcap:
                    kw["logit_softcap"] = v71_softcap
                if batch_has_eps:
                    kw["rms_eps"] = v71_rms_eps
                if batch_vm_kw is not None and vw is not None:
                    kw[batch_vm_kw] = vw
                if batch_sc_kw is not None and sw is not None:
                    kw[batch_sc_kw] = sw
                return _extract_best_idx(fwd_batch(p, tok_3d, cands_3d, n_leg, **kw))

            self.jit_fn = _v71_step

            if self.use_v71_cand_words:

                @jax.jit
                def _v71_step_packed(
                    p: Any,
                    vw: Hydra711VmemWeights | None,
                    sw: Hydra711ScorerVmemWeights | None,
                    tok: jax.Array,
                    cand_words_u32: jax.Array,
                    n_leg: jax.Array,
                ) -> jax.Array:
                    tok_3d = tok.reshape(-1, V71_SEQ_LEN, V71_TOKEN_WIDTH) if tok.ndim == 1 else tok
                    cw_3d = (
                        cand_words_u32.reshape(4, -1, V71_MAX_LEGAL_CANDS)
                        if cand_words_u32.ndim == 1
                        else cand_words_u32
                    )
                    kw: dict[str, Any] = {"cand_words_u32": cw_3d}
                    if act_has_prec:
                        kw["precision"] = prec
                    if act_has_pal:
                        kw["use_pallas"] = use_pallas_flag
                    if act_has_softcap:
                        kw["logit_softcap"] = v71_softcap
                    if act_has_eps:
                        kw["rms_eps"] = v71_rms_eps
                    if act_vm_kw is not None and vw is not None:
                        kw[act_vm_kw] = vw
                    if act_sc_kw is not None and sw is not None:
                        kw[act_sc_kw] = sw
                    if act_has_cands:
                        kw["cands"] = None
                    if act_has_n_leg:
                        kw["n_legal"] = n_leg
                    return _extract_best_idx(fwd_active(p, tok_3d, **kw))

                self.v71_jit_packed = _v71_step_packed
            return

        if ot == "v72":
            opp_cfg, opp_inf = _load_v72_infer_params(
                opp_ckpt,
                opp_arch,
                rkops,
                self.device,
                wire_version=self.opp_wire_version,
                cfg_override=self.opp_v72_cfg,
            )
            self.opp_v72_cfg = opp_cfg
            self.opp_wire_version = int(opp_cfg.wire_version)
            self.params = opp_inf
            self.jit_fn = _make_v72_greedy_jit(opp_cfg, rkops)
            return

        if ot == "mortal0308":
            mod = importlib.import_module("hydra3_tpu.ext.mortal_net")
            loader = getattr(mod, "load_mortal_v4_params", None) or getattr(
                mod, "load_mortal_params", None
            )
            synth_loader = getattr(mod, "make_synthetic_mortal_v4_params", None)
            fwd = getattr(mod, "mortal_v4_forward", None) or getattr(
                mod, "mortal_forward_batch", None
            )
            fwd_packed = getattr(mod, "mortal_v4_forward_packed", None)
            if loader is None or fwd is None:
                raise AttributeError(
                    "hydra3_tpu.ext.mortal_net must export load_mortal_v4_params and "
                    "mortal_v4_forward"
                )
            if opp_ckpt == "__synthetic__" and synth_loader is not None:
                p_raw = synth_loader()
            else:
                p_raw = _call_with_optional_precision(loader, opp_ckpt, precision=self.opp_prec)
            self.params = jax.device_put(p_raw, self.sharding)
            if self.use_pallas:
                try:
                    vmem_mod = importlib.import_module("hydra3_tpu.ext.mortal_b54_vmem")
                    pack_vmem = getattr(vmem_mod, "pack_mortal_b54_vmem_weights", None)
                    if pack_vmem is not None:
                        self.vmem_weights = jax.device_put(
                            pack_vmem(p_raw, precision=self.opp_prec), self.sharding
                        )
                except ImportError:
                    self.vmem_weights = None
            prec = self.opp_prec
            use_pallas = self.use_pallas
            fwd_sig = inspect.signature(fwd)
            has_nlc = "nlc" in fwd_sig.parameters
            has_vmem = "vmem_weights" in fwd_sig.parameters
            has_pallas = "use_pallas" in fwd_sig.parameters

            def _make_mortal_jit(nlc_flag: bool) -> Callable[..., jax.Array]:
                @jax.jit
                def _mortal_step(
                    p: Any,
                    vw: Any,
                    obs: jax.Array,
                    mask46: jax.Array,
                ) -> jax.Array:
                    kw: dict[str, Any] = {}
                    if "precision" in fwd_sig.parameters:
                        kw["precision"] = prec
                    if has_nlc:
                        kw["nlc"] = nlc_flag
                    if has_pallas:
                        kw["use_pallas"] = use_pallas
                    if has_vmem:
                        kw["vmem_weights"] = vw
                    return _extract_best_idx(fwd(p, obs, mask46, **kw))

                return _mortal_step

            self.mortal_jit_nlc = _make_mortal_jit(True)
            self.mortal_jit_nchw = _make_mortal_jit(False)
            if fwd_packed is not None:

                @jax.jit
                def _mortal_step_packed(
                    p: Any,
                    vw: Any,
                    obs_bin: jax.Array,
                    obs_cont: jax.Array,
                    mask46: jax.Array,
                ) -> jax.Array:
                    return _extract_best_idx(
                        fwd_packed(
                            p,
                            obs_bin,
                            obs_cont,
                            mask46,
                            precision=prec,
                            use_pallas=use_pallas,
                            vmem_weights=vw,
                        )
                    )

                self.mortal_jit_packed = _mortal_step_packed
            self.jit_fn = self.mortal_jit_nlc
            return

        if ot == "epsilon760":
            mod = importlib.import_module("hydra3_tpu.ext.epsilon_net")
            loader = getattr(mod, "load_epsilon_params", None) or getattr(
                mod, "load_epsilon_weights", None
            )
            fwd = getattr(mod, "epsilon_forward_batch", None) or getattr(
                mod, "epsilon_prism_forward", None
            )
            if loader is None or fwd is None:
                raise AttributeError(
                    "hydra3_tpu.ext.epsilon_net must export load_epsilon_params and "
                    "epsilon_forward_batch"
                )
            p_raw = _call_with_optional_precision(loader, opp_ckpt, precision=self.opp_prec)
            self.params = jax.device_put(p_raw, self.sharding)
            prec = self.opp_prec
            fwd_sig = inspect.signature(fwd)
            pos_params = [
                nm
                for nm, pr in fwd_sig.parameters.items()
                if pr.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            takes_batch_dict = len(pos_params) <= 2

            use_pallas = self.use_pallas
            has_prec = "precision" in fwd_sig.parameters
            has_use_pallas = "use_pallas" in fwd_sig.parameters

            def _eps_kw() -> dict[str, Any]:
                kw: dict[str, Any] = {}
                if has_prec:
                    kw["precision"] = prec
                if has_use_pallas:
                    kw["use_pallas"] = use_pallas
                return kw

            def _eps_step_impl(p: Any, batch: Any) -> jax.Array:
                kw = _eps_kw()
                if takes_batch_dict or not isinstance(batch, dict):
                    return _extract_best_idx(fwd(p, batch, **kw))
                return _extract_best_idx(fwd(p, **batch, **kw))

            @functools.partial(jax.jit, static_argnums=(4,))
            def _eps_step_flat_impl(
                p: Any,
                flat_i32: jax.Array,
                flat_f32: jax.Array,
                flat_i16: jax.Array,
                spec: tuple[int, int, int, int, bool],
            ) -> jax.Array:
                batch = _unpack_eps_flat(flat_i32, flat_f32, flat_i16, spec)
                kw = _eps_kw()
                if takes_batch_dict:
                    return _extract_best_idx(fwd(p, batch, **kw))
                return _extract_best_idx(fwd(p, **batch, **kw))

            self.jit_fn = jax.jit(_eps_step_impl)
            self.eps_jit_flat = _eps_step_flat_impl
            if self.use_pallas:

                @functools.partial(jax.jit, static_argnums=(4,))
                def _eps_step_2d_impl(
                    p: Any,
                    i32_2d: jax.Array,
                    f32_2d: jax.Array,
                    i16_2d: jax.Array,
                    spec_2d: tuple[int, int, int, int],
                ) -> jax.Array:
                    bsz, max_ev, max_tr, max_act = spec_2d
                    batch_2d: dict[str, Any] = {
                        "eps_i32_2d": i32_2d,
                        "eps_f32_2d": f32_2d,
                        "eps_i16_2d": i16_2d,
                        "bsz": bsz,
                        "max_ev": max_ev,
                        "max_tr": max_tr,
                        "max_act": max_act,
                    }
                    return _extract_best_idx(fwd(p, batch_2d, **_eps_kw()))

                self.eps_jit_2d = _eps_step_2d_impl
            return

        raise ValueError(f"Unsupported opp_type={ot!r}; valid={sorted(VALID_OPP_TYPES)}")

    def _run_mortal_obs(self, obs_d: jax.Array, mask46_d: jax.Array) -> jax.Array:
        is_nlc = obs_d.ndim == 3 and obs_d.shape[1] == MORTAL_SEQ_LEN
        fn = self.mortal_jit_nlc if is_nlc else self.mortal_jit_nchw
        assert fn is not None
        return fn(self.params, self.vmem_weights, obs_d, mask46_d)

    def _prep_host_arr(self, arr: np.ndarray, is_cpu: bool, *, flatten: bool = False) -> np.ndarray:
        src = np.array(arr, copy=True) if is_cpu else arr
        return src.reshape(-1) if flatten else src

    def _copy_dict_if_cpu(self, raw_b: dict[str, Any], is_cpu: bool) -> dict[str, Any]:
        if not is_cpu:
            return raw_b
        return {
            k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
            for k, v in raw_b.items()
        }

    def stage_to_device(self, prep: dict[str, Any], is_cpu: bool) -> Any:
        """Stage opponent host arrays to TPU HBM (safe to execute in background thread)."""
        if int(prep.get("n_opp", 0)) <= 0:
            return None

        ot = self.opp_type
        if ot == "mortal0308":
            if "opp_obs_bin" in prep and self.mortal_jit_packed is not None:
                host_tuple = (
                    self._prep_host_arr(prep["opp_obs_bin"], is_cpu, flatten=True),
                    self._prep_host_arr(prep["opp_obs_cont"], is_cpu, flatten=True),
                    self._prep_host_arr(prep["opp_mask46"], is_cpu),
                )
                return ("packed", jax.device_put(host_tuple, self.sharding))
            host_unpacked = (
                self._prep_host_arr(prep["opp_obs"], is_cpu),
                self._prep_host_arr(prep["opp_mask46"], is_cpu),
            )
            return ("unpacked", jax.device_put(host_unpacked, self.sharding))

        if ot == "epsilon760":
            n_main = int(prep.get("n_opp_main", prep.get("n_opp", 0)))
            n_strag = int(prep.get("n_opp_strag", 0))
            b2d_main = prep.get("opp_batch_2d")
            if isinstance(b2d_main, dict) and self.eps_jit_2d is not None:
                spec_main_2d = (
                    int(b2d_main["bsz"]),
                    int(b2d_main["max_ev"]),
                    int(b2d_main["max_tr"]),
                    int(b2d_main["max_act"]),
                )
                host_2d_main = (
                    self._prep_host_arr(b2d_main["eps_i32_2d"], is_cpu),
                    self._prep_host_arr(b2d_main["eps_f32_2d"], is_cpu),
                    self._prep_host_arr(b2d_main["eps_i16_2d"], is_cpu),
                )
                b2d_strag = prep.get("opp_batch_strag_2d")
                if isinstance(b2d_strag, dict) and n_strag > 0:
                    spec_strag_2d = (
                        int(b2d_strag["bsz"]),
                        int(b2d_strag["max_ev"]),
                        int(b2d_strag["max_tr"]),
                        int(b2d_strag["max_act"]),
                    )
                    host_2d_strag = (
                        self._prep_host_arr(b2d_strag["eps_i32_2d"], is_cpu),
                        self._prep_host_arr(b2d_strag["eps_f32_2d"], is_cpu),
                        self._prep_host_arr(b2d_strag["eps_i16_2d"], is_cpu),
                    )
                    dev_main, dev_strag = jax.device_put(
                        (host_2d_main, host_2d_strag), self.sharding
                    )
                    return (
                        "split_2d",
                        dev_main,
                        spec_main_2d,
                        n_main,
                        dev_strag,
                        spec_strag_2d,
                        n_strag,
                    )
                return ("single_2d", jax.device_put(host_2d_main, self.sharding), spec_main_2d)

            flat_main = prep.get("opp_batch_flat")
            if isinstance(flat_main, dict) and self.eps_jit_flat is not None:
                spec_main = (
                    int(flat_main["bsz"]),
                    int(flat_main["max_ev"]),
                    int(flat_main["max_tr"]),
                    int(flat_main["max_act"]),
                    bool(flat_main["rel_attr_only"]),
                )
                host_flat_main = (
                    self._prep_host_arr(flat_main["flat_i32"], is_cpu),
                    self._prep_host_arr(flat_main["flat_f32"], is_cpu),
                    self._prep_host_arr(flat_main["flat_i16"], is_cpu),
                )
                flat_strag = prep.get("opp_batch_strag_flat")
                if isinstance(flat_strag, dict) and n_strag > 0:
                    spec_strag = (
                        int(flat_strag["bsz"]),
                        int(flat_strag["max_ev"]),
                        int(flat_strag["max_tr"]),
                        int(flat_strag["max_act"]),
                        bool(flat_strag["rel_attr_only"]),
                    )
                    host_flat_strag = (
                        self._prep_host_arr(flat_strag["flat_i32"], is_cpu),
                        self._prep_host_arr(flat_strag["flat_f32"], is_cpu),
                        self._prep_host_arr(flat_strag["flat_i16"], is_cpu),
                    )
                    dev_main, dev_strag = jax.device_put(
                        (host_flat_main, host_flat_strag), self.sharding
                    )
                    return (
                        "split_flat",
                        dev_main,
                        spec_main,
                        n_main,
                        dev_strag,
                        spec_strag,
                        n_strag,
                    )
                return ("single_flat", jax.device_put(host_flat_main, self.sharding), spec_main)

            host_main = self._copy_dict_if_cpu(prep["opp_batch"], is_cpu)
            raw_strag = prep.get("opp_batch_strag")
            if raw_strag is not None and n_strag > 0:
                host_strag = self._copy_dict_if_cpu(raw_strag, is_cpu)
                dev_main, dev_strag = jax.device_put((host_main, host_strag), self.sharding)
                return ("split", dev_main, n_main, dev_strag, n_strag)
            return ("single", jax.device_put(host_main, self.sharding))

        if ot == "v71":
            b_opp = int(prep.get("b_opp", prep["opp_n_legal"].shape[0]))
            if (
                self.use_v71_cand_words
                and self.v71_jit_packed is not None
                and "v71_cand_words_u32" in prep
                and (b_opp % 16) == 0
            ):
                host_v71_packed = (
                    self._prep_host_arr(prep["opp_tokens"], is_cpu, flatten=True),
                    self._prep_host_arr(prep["v71_cand_words_u32"], is_cpu, flatten=True),
                    self._prep_host_arr(prep["opp_n_legal"], is_cpu),
                )
                return ("packed", jax.device_put(host_v71_packed, self.sharding))
            host_v71 = (
                self._prep_host_arr(prep["opp_tokens"], is_cpu, flatten=True),
                self._prep_host_arr(prep["opp_cands"], is_cpu, flatten=True),
                self._prep_host_arr(prep["opp_n_legal"], is_cpu),
            )
            return ("raw", jax.device_put(host_v71, self.sharding))

        host_v72: tuple[np.ndarray, ...] = (
            self._prep_host_arr(prep["opp_tok_pad128_u16"], is_cpu, flatten=True),
            self._prep_host_arr(prep["opp_events_u32"], is_cpu),
            self._prep_host_arr(prep["opp_event_lens"], is_cpu),
            self._prep_host_arr(prep["opp_desc_bk"], is_cpu),
            self._prep_host_arr(prep["opp_legal_counts"], is_cpu),
        )
        if wire_has_tok_ext(self.opp_wire_version) and ("opp_tok_ext_u16" in prep):
            host_v72 = host_v72 + (
                self._prep_host_arr(prep["opp_tok_ext_u16"], is_cpu, flatten=True),
            )
            if wire_has_cand_feat(self.opp_wire_version) and ("opp_cand_feat_u16" in prep):
                host_v72 = host_v72 + (
                    self._prep_host_arr(prep["opp_cand_feat_u16"], is_cpu, flatten=True),
                )
        return jax.device_put(host_v72, self.sharding)

    def launch_staged(self, staged: Any) -> Any:
        """Asynchronously enqueue opponent JIT compute from pre-staged device arrays."""
        if staged is None:
            return None

        ot = self.opp_type
        if ot == "mortal0308":
            mode, dev_tuple = staged
            if mode == "packed":
                assert self.mortal_jit_packed is not None
                obs_bin_d, obs_cont_d, mask46_d = dev_tuple
                return self.mortal_jit_packed(
                    self.params, self.vmem_weights, obs_bin_d, obs_cont_d, mask46_d
                )
            obs_d, mask46_d = dev_tuple
            return self._run_mortal_obs(obs_d, mask46_d)

        if ot == "epsilon760":
            if isinstance(staged, tuple) and len(staged) >= 2 and isinstance(staged[0], str):
                mode = staged[0]
                if mode == "split_2d":
                    assert self.eps_jit_2d is not None
                    _, dev_main, spec_main, n_main, dev_strag, spec_strag, n_strag = staged
                    act0 = self.eps_jit_2d(self.params, *dev_main, spec_main)
                    act1 = self.eps_jit_2d(self.params, *dev_strag, spec_strag)
                    return ("split", act0, n_main, act1, n_strag)
                if mode == "single_2d":
                    assert self.eps_jit_2d is not None
                    _, dev_main, spec_main = staged
                    return self.eps_jit_2d(self.params, *dev_main, spec_main)
                if mode == "split_flat":
                    assert self.eps_jit_flat is not None
                    _, dev_main, spec_main, n_main, dev_strag, spec_strag, n_strag = staged
                    act0 = self.eps_jit_flat(self.params, *dev_main, spec_main)
                    act1 = self.eps_jit_flat(self.params, *dev_strag, spec_strag)
                    return ("split", act0, n_main, act1, n_strag)
                if mode == "single_flat":
                    assert self.eps_jit_flat is not None
                    _, dev_main, spec_main = staged
                    return self.eps_jit_flat(self.params, *dev_main, spec_main)
                if mode == "split":
                    _, dev_main, n_main, dev_strag, n_strag = staged
                    act0 = self.jit_fn(self.params, dev_main)
                    act1 = self.jit_fn(self.params, dev_strag)
                    return ("split", act0, n_main, act1, n_strag)
                return self.jit_fn(self.params, staged[1])
            return self.jit_fn(self.params, staged)

        if ot == "v71":
            mode, dev_tuple = staged
            if mode == "packed":
                assert self.v71_jit_packed is not None
                tok_d, cw_d, n_leg_d = dev_tuple
                return self.v71_jit_packed(
                    self.params, self.vmem_weights, self.v71_scorer_weights, tok_d, cw_d, n_leg_d
                )
            tok_d, cands_d, n_leg_d = dev_tuple
            return self.jit_fn(
                self.params, self.vmem_weights, self.v71_scorer_weights, tok_d, cands_d, n_leg_d
            )

        return self.jit_fn(self.params, *staged)

    def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> Any:
        return self.launch_staged(self.stage_to_device(prep, is_cpu))

    def launch_mortal_p2_async(self, p2: dict[str, Any], is_cpu: bool) -> jax.Array:
        if "obs_bin" in p2 and self.mortal_jit_packed is not None:
            host_p2 = (
                self._prep_host_arr(p2["obs_bin"], is_cpu, flatten=True),
                self._prep_host_arr(p2["obs_cont"], is_cpu, flatten=True),
                self._prep_host_arr(p2["mask46"], is_cpu),
            )
            obs_bin_d, obs_cont_d, m46_d = jax.device_put(host_p2, self.sharding)
            return self.mortal_jit_packed(
                self.params, self.vmem_weights, obs_bin_d, obs_cont_d, m46_d
            )

        obs = self._prep_host_arr(p2["obs"], is_cpu)
        m46 = self._prep_host_arr(p2["mask46"], is_cpu)
        obs_d, m46_d = jax.device_put((obs, m46), self.sharding)
        return self._run_mortal_obs(obs_d, m46_d)

    def launch_mortal_p2(self, p2: dict[str, Any], is_cpu: bool) -> np.ndarray:
        return np.asarray(jax.device_get(self.launch_mortal_p2_async(p2, is_cpu)), dtype=np.int32)

    def warmup_buckets(self, buckets: Sequence[int], p2_buckets: Sequence[int]) -> None:
        ot = self.opp_type
        use_packed = (
            ot == "mortal0308" and self.use_packed_mortal and self.mortal_jit_packed is not None
        )

        def _warmup_mortal_b(bi: int) -> None:
            if use_packed:
                assert self.mortal_jit_packed is not None
                obs_bin_d, obs_cont_d, m46_d = jax.device_put(
                    (
                        np.zeros((bi * MORTAL_SEQ_LEN * MORTAL_PACKED_BIN_WORDS,), dtype=np.uint32),
                        np.zeros((bi * MORTAL_SEQ_LEN * MORTAL_PACKED_CONT_CH,), dtype=np.float32),
                        np.ones((bi, MORTAL_ACT_SPACE), dtype=np.uint8),
                    ),
                    self.sharding,
                )
                self.mortal_jit_packed(
                    self.params, self.vmem_weights, obs_bin_d, obs_cont_d, m46_d
                ).block_until_ready()
            else:
                obs_d, m46_d = jax.device_put(
                    (
                        np.zeros((bi, MORTAL_SEQ_LEN, MORTAL_IN_CH), dtype=np.float32),
                        np.ones((bi, MORTAL_ACT_SPACE), dtype=np.uint8),
                    ),
                    self.sharding,
                )
                self._run_mortal_obs(obs_d, m46_d).block_until_ready()

        for b in buckets:
            bi = int(b)
            if ot == "mortal0308":
                _warmup_mortal_b(bi)
            elif ot == "v71":
                if self.use_v71_cand_words and self.v71_jit_packed is not None and (bi % 16) == 0:
                    tok_d, cw_d, n_leg_d = jax.device_put(
                        (
                            np.zeros((bi * V71_SEQ_LEN * V71_TOKEN_WIDTH,), dtype=np.uint16),
                            np.zeros((4 * bi * V71_MAX_LEGAL_CANDS,), dtype=np.uint32),
                            np.ones((bi,), dtype=np.int32),
                        ),
                        self.sharding,
                    )
                    self.v71_jit_packed(
                        self.params,
                        self.vmem_weights,
                        self.v71_scorer_weights,
                        tok_d,
                        cw_d,
                        n_leg_d,
                    ).block_until_ready()
                else:
                    tok_d, cands_d, n_leg_d = jax.device_put(
                        (
                            np.zeros((bi * V71_SEQ_LEN * V71_TOKEN_WIDTH,), dtype=np.uint16),
                            np.full(
                                (bi * V71_MAX_LEGAL_CANDS * V71_ACTION_WIDTH,), -1, dtype=np.int8
                            ),
                            np.ones((bi,), dtype=np.int32),
                        ),
                        self.sharding,
                    )
                    self.jit_fn(
                        self.params,
                        self.vmem_weights,
                        self.v71_scorer_weights,
                        tok_d,
                        cands_d,
                        n_leg_d,
                    ).block_until_ready()
            elif ot == "v72":
                opp_max_ev = self.opp_v72_cfg.max_events if self.opp_v72_cfg is not None else 72
                opp_w_raw: tuple[np.ndarray, ...] = (
                    np.zeros((bi * 39 * 128,), dtype=np.uint16),
                    np.zeros((bi, opp_max_ev), dtype=np.uint32),
                    np.zeros((bi,), dtype=np.int32),
                    np.full((bi, 32, 16), -1, dtype=np.int8),
                    np.ones((bi,), dtype=np.int32),
                )
                if wire_has_tok_ext(self.opp_wire_version):
                    opp_w_raw = opp_w_raw + (
                        np.zeros((bi * 39 * TOK_EXT_COLS_V73,), dtype=np.uint16),
                    )
                    if wire_has_cand_feat(self.opp_wire_version):
                        opp_w_raw = opp_w_raw + (
                            np.zeros((bi * 32 * CAND_FEAT_COLS_V73,), dtype=np.uint16),
                        )
                opp_w_dev = jax.device_put(opp_w_raw, self.sharding)
                self.jit_fn(self.params, *opp_w_dev).block_until_ready()
            # Note: epsilon760 warmup is performed on the first live prepared batch schema
            # because its exact bucket triple `(max_ev, max_tr, max_act)` is driven by C++.
        if ot == "mortal0308":
            for bp2 in p2_buckets:
                bi = int(bp2)
                if bi in buckets:
                    continue
                _warmup_mortal_b(bi)


def create_ext_eval_pool(cfg: ExtEvalConfig, *, is_cpu: bool = False) -> ExtEvalPool:
    """Instantiate the native nanobind `ExtEvalPool` from `_mahcu_tpu_ext`."""
    try:
        mext = importlib.import_module("_mahcu_tpu_ext")
    except ImportError as exc:
        raise ImportError(
            "Native `_mahcu_tpu_ext` extension not found; build `hydra3_tpu/cpp` first."
        ) from exc
    pool_cls = getattr(mext, "ExtEvalPool", None)
    if pool_cls is None:
        raise AttributeError(
            "`_mahcu_tpu_ext.ExtEvalPool` is not bound yet; wire `ExtEvalPool` in "
            "`hydra3_tpu/cpp/mahcu_tpu_nb.cpp` matching the protocol in `eval_ext_tpu.py`."
        )
    del is_cpu
    opp_norm = str(cfg.opp_type).strip().lower()
    req_threads = int(cfg.num_threads)
    if req_threads <= 0:
        n_cpus = os.cpu_count() or 0
        if n_cpus > 0:
            if opp_norm == "mortal0308":
                # ExtWorkPool uses clean 256-iter spin + atomic::wait with no preemption cliff,
                # and Mortal sh==3 tree search is cache-latency-bound where Zen-4 2-way SMT
                # excels: 34 threads on 44-vCPU Colab v6e-1 leaves 10 vCPUs free for PJRT H2D
                # and concurrent Pass-2 encoding.
                req_threads = min(n_cpus, 34, max(4, n_cpus - 8))
            elif opp_norm == "epsilon760":
                # Epsilon-760 host SP + 2D packing benefits from Zen-4 SMT while preserving 16
                # free vCPUs on 44-vCPU Colab v6e-1 for PJRT 2-stage H2D overlap.
                req_threads = min(n_cpus, 28, max(4, n_cpus - 12))
            else:
                # Lighter v71/v72 wire encoding: empirical 12-16 thread ExtWorkPool sweet
                # spot avoids barrier/cache-line contention on large multi-core hosts.
                req_threads = min(n_cpus, 16, max(4, n_cpus // 2))
    base_kw: dict[str, Any] = {
        "tables_dir": str(cfg.tables_dir),
        "batch_per_cohort": int(cfg.cohort_batch),
        "num_cohorts": 2,
        "num_threads": req_threads,
        "opp_type": str(cfg.opp_type),
    }
    wv_kw: dict[str, Any] = {
        "hero_wire_version": int(cfg.cand_wire_version),
        "opp_wire_version": int(cfg.opp_wire_version),
    }
    need_v73 = (
        int(cfg.cand_wire_version) != WIRE_VERSION_V72
        or int(cfg.opp_wire_version) != WIRE_VERSION_V72
    )
    if opp_norm == "mortal0308":
        try:
            return pool_cls(**base_kw, **wv_kw, packed_mortal=True)
        except TypeError:
            if not need_v73:
                try:
                    return pool_cls(**base_kw, packed_mortal=True)
                except TypeError:
                    pass
    if opp_norm == "epsilon760":
        try:
            return pool_cls(**base_kw, **wv_kw, epsilon_rel_attr=True)
        except TypeError:
            if not need_v73:
                try:
                    return pool_cls(**base_kw, epsilon_rel_attr=True)
                except TypeError:
                    pass
    try:
        return pool_cls(**base_kw, **wv_kw)
    except TypeError:
        if need_v73:
            raise
    return pool_cls(**base_kw)


def evaluate_ext_tpu(
    cfg: ExtEvalConfig,
    pool: ExtEvalPool | None = None,
    *,
    device: jax.Device | None = None,
    hero_params_override: ParamsDict | None = None,
    hero_cfg_override: V72ModelConfig | None = None,
    opp_adapter_override: Any = None,
    hero_action_selector: Callable[[int, dict[str, Any]], np.ndarray] | None = None,
    replay_search_meta_fn: Callable[[], dict[str, np.ndarray] | None] | None = None,
) -> dict[str, Any]:
    """Run double-buffered ping/pong canonical external evaluation on TPU v6e-1 (or CPU tests).

    Overlaps C++ multi-threaded host step + obs/SP encoding on Cohort B via a dedicated
    `ThreadPoolExecutor(max_workers=1)` strictly in parallel with async TPU JIT execution of
    Hero v7.2 + Opponent (`mortal0308` / `epsilon760` / `v71` / `v72`) on Cohort A.
    """
    cfg.validate()
    opp_type = str(cfg.opp_type).strip().lower()
    opp_prec, _ = cfg.resolve_opp_prec()

    dev = device or jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    tpu_info = detect_tpu_kernel_config("xla" if is_cpu else cfg.kernel_backend)
    eff_backend: KernelBackend = "xla" if is_cpu else cfg.kernel_backend
    rkops_by_directed: dict[bool, dict[str, Any]] = {}

    def _get_rkops(directed: bool) -> dict[str, Any]:
        key = bool(directed)
        ops = rkops_by_directed.get(key)
        if ops is None:
            _, ops = make_kernel_ops(eff_backend, directed_graph_bias=key)
            rkops_by_directed[key] = ops
        return ops

    # 1. Load Hero v7.2/v7.3 Actor EMA (slim EvalInferParams + vertical stacked rollout weights)
    multi_ckpts = tuple(str(p).strip() for p in cfg.cand_ckpts if str(p).strip())
    first_ckpt = multi_ckpts[0] if (multi_ckpts and hero_params_override is None) else cfg.cand_ckpt
    want_ktest_diag = bool(str(cfg.ktest_diag_json).strip())
    hero_params_raw_for_diag: ParamsDict | None = None
    pack_hero_weights_jit: Any = None
    pack_hero_infer_jit: Any = None
    if hero_params_override is not None:
        if hero_cfg_override is not None:
            hero_ckpt_cfg = hero_cfg_override
        else:
            override_keys = [k for k in hero_params_override if not k.startswith("_")]
            override_shapes = {
                k: tuple(int(d) for d in hero_params_override[k].shape) for k in override_keys
            }
            cand_wv_override = (
                int(cfg.cand_wire_version)
                if int(cfg.cand_wire_version) != WIRE_VERSION_V72
                else None
            )
            hero_ckpt_cfg = infer_model_cfg_from_ckpt(
                override_keys,
                override_shapes,
                preset=str(cfg.cand_arch),
                is_priv_qcritic=False,
                wire_version=cand_wv_override,
            )
        hero_cfg = _apply_rec_loops_override(hero_ckpt_cfg, cfg.cand_rec_loops)
        hero_rkops = _get_rkops(hero_cfg.directed_graph_bias)
        hero_src = (
            ensure_v73_wire_params(hero_params_override, hero_ckpt_cfg)
            if hero_ckpt_cfg.has_tok_ext
            else hero_params_override
        )
        if want_ktest_diag and hero_ckpt_cfg.rec_core_len > 0:
            hero_params_raw_for_diag = hero_src
        hero_d = jax.device_put(hero_src, sh)
        mega = hero_rkops.get("rollout_mega_6l")
        use_mega = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and supports_vertical_vmem_backbone(hero_cfg)
            and hero_cfg.enable_graph_bias
        )
        pack_hero_weights_jit = (
            jax.jit(lambda p: mega.pack_weights(p, hero_cfg)) if use_mega else None
        )
        pack_hero_infer_jit = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))
        stacked = pack_hero_weights_jit(hero_d) if pack_hero_weights_jit is not None else None
        hero_inf = pack_hero_infer_jit(hero_d, stacked)
    else:
        hero_ckpt_cfg = _resolve_v72_cfg_from_ckpt(
            first_ckpt,
            cfg.cand_arch,
            wire_version=cfg.cand_wire_version,
        )
        hero_cfg = _apply_rec_loops_override(hero_ckpt_cfg, cfg.cand_rec_loops)
        hero_rkops = _get_rkops(hero_cfg.directed_graph_bias)
        mega = hero_rkops.get("rollout_mega_6l")
        use_mega = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and supports_vertical_vmem_backbone(hero_cfg)
            and hero_cfg.enable_graph_bias
        )
        pack_hero_weights_jit = (
            jax.jit(lambda p: mega.pack_weights(p, hero_cfg)) if use_mega else None
        )
        pack_hero_infer_jit = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))
        if want_ktest_diag and hero_ckpt_cfg.rec_core_len > 0:
            hero_params_raw_for_diag = (
                init_model_params(hero_ckpt_cfg, seed=42)
                if first_ckpt == "__synthetic__"
                else load_safetensors_params(first_ckpt, hero_ckpt_cfg)
            )
            hero_d = jax.device_put(hero_params_raw_for_diag, sh)
            stacked = pack_hero_weights_jit(hero_d) if pack_hero_weights_jit is not None else None
            hero_inf = pack_hero_infer_jit(hero_d, stacked)
        else:
            hero_cfg, hero_inf = _load_v72_infer_params(
                first_ckpt,
                cfg.cand_arch,
                hero_rkops,
                dev,
                wire_version=cfg.cand_wire_version,
                cfg_override=hero_ckpt_cfg,
                cand_rec_loops=cfg.cand_rec_loops,
                pack_weights_jit=pack_hero_weights_jit,
                pack_infer_jit=pack_hero_infer_jit,
            )
    replay_enabled = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
    dual_agari = bool(cfg.dual_agari_report) and (hero_action_selector is None)
    first_pass_cert = False if dual_agari else bool(cfg.enable_agari_certified)

    def _build_hero_jit(apply_cert: bool, *, with_logits: bool) -> Callable[..., Any]:
        return (
            _make_v72_greedy_with_logits_jit(hero_cfg, hero_rkops, apply_agari_certified=apply_cert)
            if with_logits
            else _make_v72_greedy_jit(hero_cfg, hero_rkops, apply_agari_certified=apply_cert)
        )

    hero_jit: Callable[..., Any] = _build_hero_jit(
        first_pass_cert, with_logits=(replay_enabled and hero_action_selector is None)
    )

    # 2. Load Opponent TPU adapter (separate directed_graph_bias rollout_ops if v72 models differ)
    if opp_adapter_override is not None:
        opp_adapter = opp_adapter_override
    elif opp_type == "v72":
        opp_cfg = _resolve_v72_cfg_from_ckpt(
            cfg.opp_ckpt,
            cfg.opp_arch,
            wire_version=cfg.opp_wire_version,
        )
        opp_rkops = _get_rkops(opp_cfg.directed_graph_bias)
        opp_adapter = _OpponentAdapter(
            opp_type,
            cfg.opp_ckpt,
            cfg.opp_arch,
            opp_prec,
            opp_rkops,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=opp_cfg.wire_version,
            opp_v72_cfg_override=opp_cfg,
        )
    else:
        opp_adapter = _OpponentAdapter(
            opp_type,
            cfg.opp_ckpt,
            cfg.opp_arch,
            opp_prec,
            hero_rkops,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=cfg.opp_wire_version,
        )

    eff_cand_wv = int(hero_cfg.wire_version)
    eff_opp_wv = (
        int(opp_adapter.opp_wire_version)
        if (opp_type == "v72" and isinstance(opp_adapter, _OpponentAdapter))
        else int(cfg.opp_wire_version)
    )
    eff_cand_arch = hero_cfg.preset
    eff_opp_arch = (
        opp_adapter.opp_v72_cfg.preset
        if (
            opp_type == "v72"
            and isinstance(opp_adapter, _OpponentAdapter)
            and opp_adapter.opp_v72_cfg is not None
        )
        else cfg.opp_arch
    )
    eff_cfg = (
        replace(
            cfg,
            cand_arch=eff_cand_arch,
            opp_arch=eff_opp_arch,
            cand_wire_version=eff_cand_wv,
            opp_wire_version=eff_opp_wv,
        )
        if (
            eff_cand_arch != cfg.cand_arch
            or eff_opp_arch != cfg.opp_arch
            or eff_cand_wv != int(cfg.cand_wire_version)
            or eff_opp_wv != int(cfg.opp_wire_version)
        )
        else cfg
    )

    # 3. Initialize C++ ExtEvalPool & reset canonical duplicate-deal queue
    eval_pool = pool if pool is not None else create_ext_eval_pool(eff_cfg, is_cpu=is_cpu)
    cohort_b = int(eval_pool.batch_per_cohort)
    n_cohorts = min(2, int(eval_pool.num_cohorts))
    buckets = cfg.resolve_buckets(cohort_b)
    p2_buckets = cfg.resolve_p2_buckets()
    merged_hero_selector = (
        getattr(hero_action_selector, "select_merged_cohort_actions", None)
        if hero_action_selector is not None
        else None
    )
    has_merged_hero_selector = hero_action_selector is not None and merged_hero_selector is not None
    eps_unmerged_opp_lockstep = (opp_type == "epsilon760") and has_merged_hero_selector
    pool_opp_buckets = (
        _resolve_eps_search_opp_buckets(
            buckets,
            cohort_b,
            explicit_nn_buckets=bool(cfg.nn_buckets),
        )
        if eps_unmerged_opp_lockstep
        else buckets
    )
    merged_opp_buckets = _resolve_merged_opp_buckets(
        buckets,
        cohort_b,
        opp_type,
        has_merged_hero_selector=has_merged_hero_selector,
        explicit_nn_buckets=bool(cfg.nn_buckets),
        has_opp_adapter_override=(opp_adapter_override is not None),
    )

    # Exact target game count matching C++ ExtEvalPool::reset_ext_eval quad rounding.
    dir_games = max(4, (int(cfg.games) + 1) // 2) if cfg.bidirectional else max(1, int(cfg.games))
    dir_quads = max(1, (dir_games + 3) // 4)
    expected_games = dir_quads * (2 if cfg.bidirectional else 1) * 4
    replay_logger: ReplayLogger | None = (
        ReplayLogger(
            out_path=str(cfg.dump_replays_out).strip(),
            max_games=int(cfg.dump_replays_games),
            opp_type=opp_type,
            expected_1v3_games=dir_quads * 4,
            expected_3v1_games=(dir_quads * 4 if cfg.bidirectional else 0),
        )
        if replay_enabled
        else None
    )
    n_waves = max(1, (expected_games + cohort_b * n_cohorts - 1) // (cohort_b * n_cohorts))
    auto_max_ticks = max(16384, n_cohorts * n_waves * 4096)
    req_max_ticks = int(cfg.max_ticks)
    if req_max_ticks == 0:
        eff_max_ticks = auto_max_ticks
    elif req_max_ticks >= 16384:
        eff_max_ticks = max(req_max_ticks, auto_max_ticks)
    else:
        eff_max_ticks = req_max_ticks

    # Enable lossless bit-packed Mortal observations and compact Epsilon rel_attr + 2-way split.
    # In Epsilon-760 search mode, also enable C++ `epsilon_force_max_bucket=True` so cold warmup
    # compiles only the 1 canonical `(112, 96, 48)` shape across `pool_opp_buckets` (4 graphs vs
    # 24), leaving 0-ply Epsilon eval 100% untouched.
    eval_pool_any: Any = eval_pool
    if opp_type == "mortal0308" and hasattr(eval_pool_any, "packed_mortal"):
        eval_pool_any.packed_mortal = True
    if opp_type == "epsilon760" and hasattr(eval_pool_any, "epsilon_rel_attr"):
        eval_pool_any.epsilon_rel_attr = True
    if opp_type == "epsilon760" and hasattr(eval_pool_any, "epsilon_2d_pack"):
        eval_pool_any.epsilon_2d_pack = bool(
            isinstance(opp_adapter, _OpponentAdapter) and opp_adapter.use_pallas
        )
    if eps_unmerged_opp_lockstep and hasattr(eval_pool_any, "epsilon_force_max_bucket"):
        eval_pool_any.epsilon_force_max_bucket = True
    eps_force_max_bucket = opp_type == "epsilon760" and bool(
        getattr(eval_pool_any, "epsilon_force_max_bucket", False)
    )
    use_packed_mortal = opp_type == "mortal0308" and bool(
        getattr(eval_pool_any, "packed_mortal", False)
    )
    if isinstance(opp_adapter, _OpponentAdapter):
        opp_adapter.use_packed_mortal = use_packed_mortal

    reset_need_v73 = eff_cand_wv != WIRE_VERSION_V72 or eff_opp_wv != WIRE_VERSION_V72
    opp_warmed = False
    eps_warmed = False
    warmed_hero_jits: set[int] = set()

    def _reset_pool_for_pass() -> None:
        if reset_need_v73:
            try:
                eval_pool.reset_ext_eval(
                    seed=int(cfg.seed),
                    total_games=int(cfg.games),
                    bidirectional=bool(cfg.bidirectional),
                    indep_dir_seeds=bool(cfg.indep_dir_seeds),
                    use_aivat=bool(cfg.use_aivat),
                    opp_type=opp_type,
                    hero_wire_version=eff_cand_wv,
                    opp_wire_version=eff_opp_wv,
                )
            except TypeError:
                eval_pool.reset_ext_eval(
                    seed=int(cfg.seed),
                    total_games=int(cfg.games),
                    bidirectional=bool(cfg.bidirectional),
                    indep_dir_seeds=bool(cfg.indep_dir_seeds),
                    use_aivat=bool(cfg.use_aivat),
                    opp_type=opp_type,
                )
        else:
            eval_pool.reset_ext_eval(
                seed=int(cfg.seed),
                total_games=int(cfg.games),
                bidirectional=bool(cfg.bidirectional),
                indep_dir_seeds=bool(cfg.indep_dir_seeds),
                use_aivat=bool(cfg.use_aivat),
                opp_type=opp_type,
            )

    def _run_eval_pass(
        pass_hero_jit: Callable[..., Any],
        pass_hero_inf: EvalInferParams,
        pass_cfg: ExtEvalConfig,
        pass_replay_logger: ReplayLogger | None,
        pass_xprof_dir: str,
    ) -> dict[str, Any]:
        nonlocal opp_warmed, eps_warmed
        _reset_pool_for_pass()
        if (not is_cpu) or cfg.warmup_on_cpu:
            if (hero_action_selector is None) and (id(pass_hero_jit) not in warmed_hero_jits):
                for b in buckets:
                    bi = int(b)
                    hero_w_raw: tuple[np.ndarray, ...] = (
                        np.zeros((bi * 39 * 128,), dtype=np.uint16),
                        np.zeros((bi, hero_cfg.max_events), dtype=np.uint32),
                        np.zeros((bi,), dtype=np.int32),
                        np.full((bi, 32, 16), -1, dtype=np.int8),
                        np.ones((bi,), dtype=np.int32),
                    )
                    if hero_cfg.has_tok_ext:
                        hero_w_raw = hero_w_raw + (
                            np.zeros((bi * 39 * TOK_EXT_COLS_V73,), dtype=np.uint16),
                        )
                        if hero_cfg.has_cand_feat:
                            hero_w_raw = hero_w_raw + (
                                np.zeros((bi * 32 * CAND_FEAT_COLS_V73,), dtype=np.uint16),
                            )
                    hero_w_dev = jax.device_put(hero_w_raw, sh)
                    jax.block_until_ready(pass_hero_jit(pass_hero_inf, *hero_w_dev))
                warmed_hero_jits.add(id(pass_hero_jit))
            if not opp_warmed:
                opp_adapter.warmup_buckets(merged_opp_buckets, p2_buckets)
                opp_warmed = True

        active_replay_prep: list[dict[str, Any] | None] = [None] * n_cohorts

        def _stage_prep_pass(
            prep: dict[str, Any], *, defer_opp_stage: bool = False, cohort_idx: int = 0
        ) -> _StagedCohort:
            if bool(prep.get("cohort_done", False)):
                return _StagedCohort(cohort_done=True, cohort_idx=cohort_idx, n_alive=0)

            hero_args = None if hero_action_selector is not None else _stage_hero_only(prep)
            hero_prep_raw = (
                prep
                if (hero_action_selector is not None and int(prep.get("n_hero", 0)) > 0)
                else None
            )

            opp_staged: Any = None
            opp_raw_prep: dict[str, Any] | None = None
            if int(prep.get("n_opp", 0)) > 0:
                if has_async_opp_stage and (not defer_opp_stage):
                    opp_staged = opp_adapter.stage_to_device(prep, is_cpu)
                else:
                    opp_raw_prep = prep
            n_alive_v = int(prep.get("n_alive", cohort_b + 1))
            return _StagedCohort(
                cohort_done=False,
                hero_args=hero_args,
                opp_staged=opp_staged,
                opp_raw_prep=opp_raw_prep,
                hero_prep_raw=hero_prep_raw,
                cohort_idx=cohort_idx,
                replay_prep=prep if pass_replay_logger is not None else None,
                n_alive=n_alive_v,
                raw_prep=prep,
            )

        def _launch_hero_staged_pass(staged: _StagedCohort) -> Any:
            if pass_replay_logger is not None:
                active_replay_prep[staged.cohort_idx] = staged.replay_prep
            if hero_action_selector is not None:
                if staged.hero_prep_raw is None:
                    return None
                h_out = np.asarray(
                    hero_action_selector(staged.cohort_idx, staged.hero_prep_raw), dtype=np.int32
                )
                if pass_replay_logger is not None:
                    s_meta = replay_search_meta_fn() if replay_search_meta_fn is not None else None
                    pass_replay_logger.on_hero_actions(
                        staged.cohort_idx, staged.replay_prep, h_out, search_meta=s_meta
                    )
                return h_out
            return (
                pass_hero_jit(pass_hero_inf, *staged.hero_args)
                if staged.hero_args is not None
                else None
            )

        def _launch_staged_pass(staged: _StagedCohort) -> tuple[Any, Any]:
            return _launch_hero_staged_pass(staged), _launch_opp_staged(staged)

        def _step_and_stage_pass(
            cohort: int,
            hero_idx: np.ndarray | None,
            opp_act: np.ndarray | None,
            opp_p2: np.ndarray | None,
        ) -> _StagedCohort:
            prep = _submit_step(cohort, hero_idx, opp_act, opp_p2)
            return _stage_prep_pass(prep, defer_opp_stage=defer_mortal_opp_h2d, cohort_idx=cohort)

        def _finish_mortal_p2_and_stage_pass(
            cohort: int,
            p1_fut: Future[None],
            opp_p2: np.ndarray,
        ) -> _StagedCohort:
            p1_fut.result()
            assert _pool_step_mortal_p2 is not None
            prep = _pool_step_mortal_p2(cohort, opp_p2, buckets, buckets)
            return _stage_prep_pass(prep, defer_opp_stage=defer_mortal_opp_h2d, cohort_idx=cohort)

        def _d2h_with_replay_logits_pass(
            cohort: int,
            pend: tuple[Any, Any],
        ) -> tuple[np.ndarray | None, np.ndarray | None]:
            assert pass_replay_logger is not None
            h_d, o_d = pend
            if h_d is None:
                pass_replay_logger.clear_pending_hero_slots(cohort)
                return _d2h_pair((None, o_d))
            best_d, lg_d = h_d
            if not pass_replay_logger.has_pending_hero_slots(cohort):
                return _d2h_pair((best_d, o_d))
            if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
                _, act0_d, n0, act1_d, n1 = o_d
                h_raw, lg_raw, a0_raw, a1_raw = jax.device_get((best_d, lg_d, act0_d, act1_d))
                h_np = np.asarray(h_raw, dtype=np.int32)
                lg_np = np.asarray(lg_raw, dtype=np.float32)
                o_np: np.ndarray | None = np.concatenate(
                    (
                        np.asarray(a0_raw, dtype=np.int32)[: int(n0)],
                        np.asarray(a1_raw, dtype=np.int32)[: int(n1)],
                    ),
                    axis=0,
                )
            elif o_d is not None:
                h_raw, lg_raw, o_raw = jax.device_get((best_d, lg_d, o_d))
                h_np = np.asarray(h_raw, dtype=np.int32)
                lg_np = np.asarray(lg_raw, dtype=np.float32)
                o_np = np.asarray(o_raw, dtype=np.int32)
            else:
                h_raw, lg_raw = jax.device_get((best_d, lg_d))
                h_np = np.asarray(h_raw, dtype=np.int32)
                lg_np = np.asarray(lg_raw, dtype=np.float32)
                o_np = None
            pass_replay_logger.on_hero_actions(
                cohort, active_replay_prep[cohort], h_np, logits_np=lg_np
            )
            return h_np, o_np

        def _d2h_and_resolve_p2_pass(
            cohort: int,
            pend: tuple[Any, Any],
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            h_np, o_np = (
                _d2h_with_replay_logits_pass(cohort, pend)
                if (pass_replay_logger is not None and hero_action_selector is None)
                else _d2h_pair(pend)
            )
            p2_np: np.ndarray | None = None
            if opp_type == "mortal0308" and o_np is not None:
                p2 = eval_pool.check_mortal_pass2(cohort, o_np, p2_buckets)
                if int(p2.get("n_pass2", 0)) > 0:
                    p2_np = opp_adapter.launch_mortal_p2(p2, is_cpu)
            return h_np, o_np, p2_np

        initial_preps = [
            eval_pool.prepare_cohort_initial(c, buckets, pool_opp_buckets) for c in range(n_cohorts)
        ]
        sample_ob: dict[str, Any] | None = next(
            (p["opp_batch"] for p in initial_preps if isinstance(p.get("opp_batch"), dict)),
            None,
        )
        use_2d_eps_warmup = (
            any(isinstance(p.get("opp_batch_2d"), dict) for p in initial_preps)
            and isinstance(opp_adapter, _OpponentAdapter)
            and opp_adapter.eps_jit_2d is not None
        )
        use_flat_eps_warmup = (not use_2d_eps_warmup) and any(
            isinstance(p.get("opp_batch_flat"), dict) for p in initial_preps
        )
        if (
            (not eps_warmed)
            and opp_type == "epsilon760"
            and ((not is_cpu) or cfg.warmup_on_cpu)
            and opp_adapter_override is None
            and sample_ob is not None
        ):
            pack_eps_2d_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None
            if use_2d_eps_warmup:
                vmem_mod = importlib.import_module("hydra3_tpu.ext.epsilon_vmem")
                pack_eps_2d_fn = vmem_mod.pack_eps_dict_to_2d
            eps_warmup_buckets, eps_warmup_shapes = _resolve_eps_warmup_plan(
                pool_opp_buckets, force_max_bucket=eps_force_max_bucket
            )
            for bi in eps_warmup_buckets:
                for ev_m, tr_m, act_m in eps_warmup_shapes:
                    w_batch: dict[str, Any] = {}
                    for k, v in sample_ob.items():
                        if not isinstance(v, np.ndarray):
                            w_batch[k] = v
                            continue
                        shp = list(v.shape)
                        shp[0] = int(bi)
                        if k in ("event_cat", "event_scalar"):
                            shp[1] = ev_m
                        elif k == "rel_codes":
                            shp[1] = 39 + ev_m
                            shp[2] = 39 + ev_m
                        elif k == "rel_attr":
                            shp[1] = 39 + ev_m
                            shp[2] = 9
                        elif k in (
                            "trans_cat",
                            "trans_scalar",
                            "trans_code",
                            "trans_flags",
                            "discard_exact",
                        ):
                            shp[1] = tr_m
                        elif k in ("action_col", "action_exact", "prior"):
                            shp[1] = act_m
                        arr = np.zeros(tuple(shp), dtype=v.dtype)
                        if k == "n_events":
                            arr[:] = ev_m
                        elif k == "n_actions":
                            arr[:] = min(act_m, 14)
                        elif k == "rel_attr":
                            arr[:, 0, 2] = ev_m + 1
                        w_batch[k] = arr
                    w_prep: dict[str, Any] = {"n_opp": int(bi), "opp_batch": w_batch}
                    if pack_eps_2d_fn is not None:
                        w_prep["opp_batch_2d"] = pack_eps_2d_fn(w_batch)
                    elif use_flat_eps_warmup:
                        w_prep["opp_batch_flat"] = _pack_eps_dict_to_flat(w_batch)
                    out_w = opp_adapter.put_and_launch(w_prep, False)
                    if out_w is not None:
                        out_w.block_until_ready()
            eps_warmed = True

        ready: list[_StagedCohort | None] = [
            _stage_prep_pass(p, cohort_idx=ci) for ci, p in enumerate(initial_preps)
        ]
        cohort_done: list[bool] = [r.cohort_done if r is not None else True for r in ready]
        if pass_replay_logger is not None:
            for ci, p in enumerate(initial_preps):
                pass_replay_logger.on_cohort_prepared(ci, eval_pool, None if cohort_done[ci] else p)

        xprof_active = False
        xprof_dir = str(pass_xprof_dir).strip()
        xprof_start = max(0, int(cfg.profile_xprof_start_tick))
        xprof_end = xprof_start + max(1, int(cfg.profile_xprof_ticks))

        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.collect()
            gc.disable()

        t0 = time.perf_counter()
        eval_wall_s = 0.0
        ticks = 0
        _accum_step_fn: Any = (
            getattr(hero_action_selector, "step_or_accumulate_merged", None)
            if hero_action_selector is not None
            else None
        )
        _accum_flush_fn: Any = (
            getattr(hero_action_selector, "flush_pending_hard_actions", None)
            if hero_action_selector is not None
            else None
        )
        _pool_unpause_fn: Any = getattr(eval_pool, "unpause_lanes_with_actions", None)
        use_hard_accum = (
            (pass_replay_logger is None)
            and (replay_search_meta_fn is None)
            and (hero_action_selector is not None)
            and (_pool_unpause_fn is not None)
            and (_accum_step_fn is not None)
            and (_accum_flush_fn is not None)
            and bool(getattr(hero_action_selector, "hard_root_accum_enabled", False))
        )

        def _launch_unmerged_opp(prep: dict[str, Any]) -> Any:
            if int(prep.get("n_opp", 0)) <= 0:
                return None
            if hasattr(opp_adapter, "put_and_launch"):
                if not has_async_opp_stage:
                    raw_strag = prep.get("opp_batch_strag")
                    n_strag = int(prep.get("n_opp_strag", 0))
                    if raw_strag is not None and n_strag > 0:
                        n_main = int(prep.get("n_opp_main", prep.get("n_opp", 0)))
                        act0 = opp_adapter.put_and_launch(prep, is_cpu)
                        act1 = opp_adapter.put_and_launch(
                            {"n_opp": n_strag, "opp_batch": raw_strag}, is_cpu
                        )
                        return ("split", act0, n_main, act1, n_strag)
                return opp_adapter.put_and_launch(prep, is_cpu)
            return opp_adapter.launch_staged(opp_adapter.stage_to_device(prep, is_cpu))

        def _d2h_opp_single(o_d: Any, n_o: int) -> np.ndarray | None:
            if o_d is None or n_o <= 0:
                return None
            if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
                _, act0_d, n0_s, act1_d, n1_s = o_d
                a0_raw, a1_raw = jax.device_get((act0_d, act1_d))
                out_s = np.concatenate(
                    (
                        np.asarray(a0_raw, dtype=np.int32)[: int(n0_s)],
                        np.asarray(a1_raw, dtype=np.int32)[: int(n1_s)],
                    ),
                    axis=0,
                )
                return np.ascontiguousarray(out_s[:n_o], dtype=np.int32)
            return np.ascontiguousarray(
                np.asarray(jax.device_get(o_d), dtype=np.int32)[:n_o], dtype=np.int32
            )

        def _d2h_unmerged_opp_pair(
            o_d_0: Any,
            n_o0: int,
            o_d_1: Any,
            n_o1: int,
        ) -> tuple[np.ndarray | None, np.ndarray | None]:
            is_split_0 = isinstance(o_d_0, tuple) and len(o_d_0) == 5 and o_d_0[0] == "split"
            is_split_1 = isinstance(o_d_1, tuple) and len(o_d_1) == 5 and o_d_1[0] == "split"
            if (
                (o_d_0 is not None)
                and (o_d_1 is not None)
                and n_o0 > 0
                and n_o1 > 0
                and (not is_split_0)
                and (not is_split_1)
            ):
                r0_raw, r1_raw = jax.device_get((o_d_0, o_d_1))
                return (
                    np.ascontiguousarray(np.asarray(r0_raw, dtype=np.int32)[:n_o0], dtype=np.int32),
                    np.ascontiguousarray(np.asarray(r1_raw, dtype=np.int32)[:n_o1], dtype=np.int32),
                )
            return _d2h_opp_single(o_d_0, n_o0), _d2h_opp_single(o_d_1, n_o1)

        def _apply_unpause_map(unpause_map: Mapping[int, tuple[Any, Any]] | None) -> None:
            if not unpause_map:
                return
            for u_c_raw, (u_lanes_raw, u_acts_raw) in unpause_map.items():
                u_lanes = np.ascontiguousarray(u_lanes_raw, dtype=np.int32)
                if u_lanes.size <= 0:
                    continue
                _pool_unpause_fn(
                    int(u_c_raw),
                    u_lanes,
                    np.ascontiguousarray(u_acts_raw, dtype=np.int32),
                )

        def _flush_pending_hard_into_cohorts(
            cohort_preps: list[dict[str, Any] | None],
            cohort_n_alive_ref: list[int] | None,
        ) -> None:
            """Deadlock guard #2: flush paused hard roots and step each cohort to `n_paused==0`."""
            nonlocal ticks, xprof_active
            if (not use_hard_accum) or (_accum_flush_fn is None):
                return
            unpause_exit = _accum_flush_fn()
            if not unpause_exit:
                return
            for c_idx_raw, (lanes_raw, acts_raw) in unpause_exit.items():
                c_idx = int(c_idx_raw)
                lanes_arr = np.ascontiguousarray(lanes_raw, dtype=np.int32)
                if lanes_arr.size <= 0:
                    continue
                if c_idx < 0 or c_idx >= len(cohort_done) or cohort_done[c_idx]:
                    continue
                prep_c = cohort_preps[c_idx]
                h_fl: np.ndarray | None = None
                o_fl: np.ndarray | None = None
                p2_fl: np.ndarray | None = None
                if prep_c is not None:
                    n_h_fl = int(prep_c.get("n_hero", 0))
                    n_o_fl = int(prep_c.get("n_opp", 0))
                    o_d_fl = _launch_unmerged_opp(prep_c) if n_o_fl > 0 else None
                    if n_h_fl > 0:
                        assert hero_action_selector is not None
                        h_fl = np.ascontiguousarray(
                            hero_action_selector(c_idx, prep_c), dtype=np.int32
                        )
                    if o_d_fl is not None:
                        o_fl = _d2h_opp_single(o_d_fl, n_o_fl)
                    if opp_type == "mortal0308" and o_fl is not None:
                        p2_dict_fl = eval_pool.check_mortal_pass2(c_idx, o_fl, p2_buckets)
                        n_p2_fl = int(p2_dict_fl.get("n_pass2", 0))
                        if n_p2_fl > 0:
                            p2_fl = np.ascontiguousarray(
                                opp_adapter.launch_mortal_p2(p2_dict_fl, is_cpu)[:n_p2_fl],
                                dtype=np.int32,
                            )
                _pool_unpause_fn(c_idx, lanes_arr, np.ascontiguousarray(acts_raw, dtype=np.int32))
                next_prep = _submit_step(c_idx, h_fl, o_fl, p2_fl)
                cohort_preps[c_idx] = next_prep
                cohort_done[c_idx] = bool(next_prep.get("cohort_done", False))
                if cohort_n_alive_ref is not None:
                    cohort_n_alive_ref[c_idx] = (
                        0 if cohort_done[c_idx] else int(next_prep.get("n_alive", cohort_b + 1))
                    )
                ticks += 1
                if xprof_active and ticks >= xprof_end:
                    jax.profiler.stop_trace()
                    xprof_active = False

        def _run_single_cohort_accum_loop(
            live_c: int,
            init_prep: dict[str, Any],
            cohort_n_alive_ref: list[int] | None,
        ) -> dict[str, Any] | None:
            """Drain one active cohort with Hard-Root Accumulation + mandatory exit flush."""
            nonlocal ticks, xprof_active
            prep_c: dict[str, Any] | None = init_prep
            while (not cohort_done[live_c]) and ticks < eff_max_ticks and prep_c is not None:
                if xprof_dir and (not xprof_active) and ticks == xprof_start:
                    Path(xprof_dir).mkdir(parents=True, exist_ok=True)
                    jax.profiler.start_trace(xprof_dir)
                    xprof_active = True

                n_o_c = int(prep_c.get("n_opp", 0))
                o_d_c = _launch_unmerged_opp(prep_c) if n_o_c > 0 else None

                n_h_c = int(prep_c.get("n_hero", 0))
                n_p_c = int(prep_c.get("n_paused", 0))
                all_paused_1c = (n_h_c == 0) and (n_o_c == 0) and (n_p_c > 0)
                force_flush_1c = (ticks + 1 >= eff_max_ticks) or all_paused_1c
                h_np_c: np.ndarray | None = None
                unpause_1c: Mapping[int, tuple[Any, Any]] | None = None
                if n_h_c > 0 or force_flush_1c:
                    res_h_1c, unpause_1c = _accum_step_fn(
                        [(live_c, prep_c)],
                        force_flush=force_flush_1c,
                        allow_pause=(not force_flush_1c),
                    )
                    if n_h_c > 0:
                        h_np_c = np.ascontiguousarray(res_h_1c[0], dtype=np.int32)

                o_np_c = _d2h_opp_single(o_d_c, n_o_c) if o_d_c is not None else None
                p2_np_c: np.ndarray | None = None
                if opp_type == "mortal0308" and o_np_c is not None:
                    p2_c = eval_pool.check_mortal_pass2(live_c, o_np_c, p2_buckets)
                    n_p2_c = int(p2_c.get("n_pass2", 0))
                    if n_p2_c > 0:
                        p2_np_c = np.ascontiguousarray(
                            opp_adapter.launch_mortal_p2(p2_c, is_cpu)[:n_p2_c],
                            dtype=np.int32,
                        )

                _apply_unpause_map(unpause_1c)
                prep_c = _submit_step(live_c, h_np_c, o_np_c, p2_np_c, allow_pause_neg1=True)
                cohort_done[live_c] = bool(prep_c.get("cohort_done", False))
                if cohort_n_alive_ref is not None:
                    cohort_n_alive_ref[live_c] = (
                        0 if cohort_done[live_c] else int(prep_c.get("n_alive", cohort_b + 1))
                    )
                ticks += 1
                if xprof_active and ticks >= xprof_end:
                    jax.profiler.stop_trace()
                    xprof_active = False

            if not cohort_done[live_c]:
                tail_preps: list[dict[str, Any] | None] = [None] * n_cohorts
                tail_preps[live_c] = prep_c
                _flush_pending_hard_into_cohorts(tail_preps, cohort_n_alive_ref)
                prep_c = tail_preps[live_c]
            elif _accum_flush_fn is not None:
                _accum_flush_fn()
            return None if cohort_done[live_c] else prep_c

        try:
            if n_cohorts == 2:
                tpu_pending: list[tuple[Any, Any] | None] = [None, None]
                host_future: list[Future[_StagedCohort] | None] = [None, None]
                staged_handle: list[_TwoStageHandle | None] = [None, None]
                use_2stage = (
                    (hero_action_selector is None)
                    and (pass_replay_logger is None)
                    and (opp_type in ("mortal0308", "epsilon760"))
                    and has_async_opp_stage
                )

                with (
                    ThreadPoolExecutor(max_workers=1) as host_exec,
                    ThreadPoolExecutor(max_workers=1) as h2d_exec,
                ):
                    cohort_n_alive: list[int] = [
                        0
                        if cohort_done[ci]
                        else (ready[ci].n_alive if ready[ci] is not None else cohort_b + 1)
                        for ci in range(2)
                    ]
                    merge_alive_cap = _resolve_tail_merge_alive_cap(
                        buckets,
                        int(cfg.cohort_batch),
                        cohort_b,
                        has_merged_hero_selector=has_merged_hero_selector,
                    )
                    can_tail_merge = (
                        (opp_type in ("mortal0308", "v71", "v72")) or eps_unmerged_opp_lockstep
                    ) and (replay_search_meta_fn is None)
                    tail_merge_disabled = False

                    def _can_enter_tail_merge() -> bool:
                        return (
                            can_tail_merge
                            and (not tail_merge_disabled)
                            and (not cohort_done[0])
                            and (not cohort_done[1])
                            and (cohort_n_alive[0] + cohort_n_alive[1] <= merge_alive_cap)
                        )

                    def _stage_merged_hero_only(
                        p0: dict[str, Any], p1: dict[str, Any], n0: int, n1: int
                    ) -> tuple[jax.Array, ...]:
                        b_h = _pick_bucket_ext(n0 + n1, buckets)
                        hero_host: tuple[np.ndarray, ...] = (
                            _concat_pad_axis0(
                                p0["hero_tok_pad128_u16"], n0, p1["hero_tok_pad128_u16"], n1, b_h, 0
                            ).reshape(-1),
                            _concat_pad_axis0(
                                p0["hero_events_u32"], n0, p1["hero_events_u32"], n1, b_h, 0
                            ),
                            _concat_pad_axis0(
                                p0["hero_event_lens"], n0, p1["hero_event_lens"], n1, b_h, 0
                            ),
                            _concat_pad_axis0(
                                p0["hero_desc_bk"], n0, p1["hero_desc_bk"], n1, b_h, -1
                            ),
                            _concat_pad_axis0(
                                p0["hero_legal_counts"], n0, p1["hero_legal_counts"], n1, b_h, 1
                            ),
                        )
                        if (
                            hero_cfg.has_tok_ext
                            and ("hero_tok_ext_u16" in p0)
                            and ("hero_tok_ext_u16" in p1)
                        ):
                            hero_host = hero_host + (
                                _concat_pad_axis0(
                                    p0["hero_tok_ext_u16"], n0, p1["hero_tok_ext_u16"], n1, b_h, 0
                                ).reshape(-1),
                            )
                            if (
                                hero_cfg.has_cand_feat
                                and ("hero_cand_feat_u16" in p0)
                                and ("hero_cand_feat_u16" in p1)
                            ):
                                hero_host = hero_host + (
                                    _concat_pad_axis0(
                                        p0["hero_cand_feat_u16"],
                                        n0,
                                        p1["hero_cand_feat_u16"],
                                        n1,
                                        b_h,
                                        0,
                                    ).reshape(-1),
                                )
                        return jax.device_put(hero_host, sh)

                    def _publish_2stage(prep: dict[str, Any], handle: _TwoStageHandle) -> None:
                        if bool(prep.get("cohort_done", False)):
                            handle.cohort_done = True
                            handle.n_alive = 0
                            return
                        handle.n_alive = int(prep.get("n_alive", cohort_b + 1))
                        handle.raw_prep = prep
                        handle.hero_args = _stage_hero_only(prep)
                        if int(prep.get("n_opp", 0)) > 0:
                            handle.opp_prep = prep

                    def _step_and_stage_2stage(
                        cohort: int,
                        hero_idx: np.ndarray | None,
                        opp_act: np.ndarray | None,
                        opp_p2: np.ndarray | None,
                        handle: _TwoStageHandle,
                    ) -> None:
                        try:
                            prep = _submit_step(cohort, hero_idx, opp_act, opp_p2)
                            _publish_2stage(prep, handle)
                            handle.ok = True
                        finally:
                            handle.hero_ev.set()

                    def _finish_mortal_p2_and_stage_2stage(
                        cohort: int,
                        p1_fut: Future[None],
                        opp_p2: np.ndarray,
                        handle: _TwoStageHandle,
                    ) -> None:
                        try:
                            p1_fut.result()
                            assert _pool_step_mortal_p2 is not None
                            prep = _pool_step_mortal_p2(cohort, opp_p2, buckets, buckets)
                            _publish_2stage(prep, handle)
                            handle.ok = True
                        finally:
                            handle.hero_ev.set()

                    def _submit_2stage_full(
                        cohort: int,
                        hero_idx: np.ndarray | None,
                        opp_act: np.ndarray | None,
                        opp_p2: np.ndarray | None,
                    ) -> None:
                        if use_2stage:
                            h = _TwoStageHandle()
                            staged_handle[cohort] = h
                            h.step_fut = host_exec.submit(
                                _step_and_stage_2stage, cohort, hero_idx, opp_act, opp_p2, h
                            )
                        else:
                            host_future[cohort] = host_exec.submit(
                                _step_and_stage_pass, cohort, hero_idx, opp_act, opp_p2
                            )

                    def _submit_mortal_p2_finish(
                        cohort: int,
                        p1_fut: Future[None],
                        opp_p2: np.ndarray,
                    ) -> None:
                        if use_2stage:
                            h = _TwoStageHandle()
                            staged_handle[cohort] = h
                            h.step_fut = host_exec.submit(
                                _finish_mortal_p2_and_stage_2stage, cohort, p1_fut, opp_p2, h
                            )
                        else:
                            host_future[cohort] = host_exec.submit(
                                _finish_mortal_p2_and_stage_pass, cohort, p1_fut, opp_p2
                            )

                    if (
                        (not _can_enter_tail_merge())
                        and (not cohort_done[0])
                        and ready[0] is not None
                    ):
                        if hero_action_selector is not None:
                            staged0_init = ready[0]
                            ready[0] = None
                            o0_d = _launch_opp_staged(staged0_init)
                            h0_d = _launch_hero_staged_pass(staged0_init)
                            tpu_pending[0] = (h0_d, o0_d)
                        else:
                            tpu_pending[0] = _launch_staged_pass(ready[0])
                            ready[0] = None

                    cur = 1
                    while (
                        (not (cohort_done[0] and cohort_done[1]))
                        or (tpu_pending[0] is not None)
                        or (tpu_pending[1] is not None)
                        or (host_future[0] is not None)
                        or (host_future[1] is not None)
                        or (staged_handle[0] is not None)
                        or (staged_handle[1] is not None)
                    ) and ticks < eff_max_ticks:
                        if _can_enter_tail_merge():
                            for c_i in (0, 1):
                                h_dr = staged_handle[c_i]
                                if h_dr is not None:
                                    staged_handle[c_i] = None
                                    h_dr.hero_ev.wait()
                                    if h_dr.step_fut is not None:
                                        h_dr.step_fut.result()
                                    if h_dr.opp_fut is not None:
                                        h_dr.opp_fut.result()
                                    cohort_done[c_i] = h_dr.cohort_done
                                    cohort_n_alive[c_i] = 0 if cohort_done[c_i] else h_dr.n_alive
                                    ready[c_i] = (
                                        None
                                        if cohort_done[c_i]
                                        else _StagedCohort(
                                            cohort_done=False,
                                            hero_args=h_dr.hero_args,
                                            opp_raw_prep=h_dr.opp_prep,
                                            cohort_idx=c_i,
                                            n_alive=h_dr.n_alive,
                                            raw_prep=h_dr.raw_prep,
                                        )
                                    )
                                fut_dr = host_future[c_i]
                                if fut_dr is not None:
                                    res_dr = fut_dr.result()
                                    host_future[c_i] = None
                                    cohort_done[c_i] = res_dr.cohort_done
                                    cohort_n_alive[c_i] = 0 if cohort_done[c_i] else res_dr.n_alive
                                    ready[c_i] = None if cohort_done[c_i] else res_dr
                                    if pass_replay_logger is not None:
                                        pass_replay_logger.on_cohort_prepared(
                                            c_i,
                                            eval_pool,
                                            None if cohort_done[c_i] else res_dr.replay_prep,
                                        )

                            for c_i in (0, 1):
                                pend_dr = tpu_pending[c_i]
                                if pend_dr is not None:
                                    tpu_pending[c_i] = None
                                    h_dr_np, o_dr_np, p2_dr_np = _d2h_and_resolve_p2_pass(
                                        c_i, pend_dr
                                    )
                                    prep_dr = _submit_step(c_i, h_dr_np, o_dr_np, p2_dr_np)
                                    done_dr = bool(prep_dr.get("cohort_done", False))
                                    cohort_done[c_i] = done_dr
                                    cohort_n_alive[c_i] = (
                                        0 if done_dr else int(prep_dr.get("n_alive", cohort_b + 1))
                                    )
                                    ready[c_i] = (
                                        None
                                        if done_dr
                                        else _StagedCohort(
                                            cohort_done=False,
                                            cohort_idx=c_i,
                                            replay_prep=(
                                                prep_dr if pass_replay_logger is not None else None
                                            ),
                                            n_alive=cohort_n_alive[c_i],
                                            raw_prep=prep_dr,
                                        )
                                    )
                                    if pass_replay_logger is not None:
                                        pass_replay_logger.on_cohort_prepared(
                                            c_i, eval_pool, None if done_dr else prep_dr
                                        )

                            max_hero_bucket = int(buckets[-1])
                            max_opp_bucket = int(merged_opp_buckets[-1])
                            r0_dr = ready[0]
                            r1_dr = ready[1]
                            p0_dr = r0_dr.raw_prep if r0_dr is not None else None
                            p1_dr = r1_dr.raw_prep if r1_dr is not None else None
                            opp_struct_ok = (
                                (not cohort_done[0])
                                and (not cohort_done[1])
                                and p0_dr is not None
                                and p1_dr is not None
                                and (
                                    eps_unmerged_opp_lockstep
                                    or _opp_preps_structurally_mergeable(p0_dr, p1_dr, opp_type)
                                )
                            )
                            can_lockstep = (
                                opp_struct_ok
                                and p0_dr is not None
                                and p1_dr is not None
                                and (cohort_n_alive[0] + cohort_n_alive[1] <= merge_alive_cap)
                                and _can_merge_hero_counts(p0_dr, p1_dr, max_hero_bucket)
                                and (
                                    eps_unmerged_opp_lockstep
                                    or _can_merge_opp_preps(p0_dr, p1_dr, opp_type, max_opp_bucket)
                                )
                            )
                            if can_lockstep:
                                assert p0_dr is not None and p1_dr is not None
                                prep0 = p0_dr
                                prep1 = p1_dr
                                ready[0] = None
                                ready[1] = None
                                while (
                                    (not cohort_done[0])
                                    and (not cohort_done[1])
                                    and (cohort_n_alive[0] + cohort_n_alive[1] <= merge_alive_cap)
                                    and ticks < eff_max_ticks
                                    and _can_merge_hero_counts(prep0, prep1, max_hero_bucket)
                                    and (
                                        eps_unmerged_opp_lockstep
                                        or _can_merge_opp_preps(
                                            prep0, prep1, opp_type, max_opp_bucket
                                        )
                                    )
                                ):
                                    if xprof_dir and (not xprof_active) and ticks == xprof_start:
                                        Path(xprof_dir).mkdir(parents=True, exist_ok=True)
                                        jax.profiler.start_trace(xprof_dir)
                                        xprof_active = True

                                    o_d_m: Any = None
                                    o_d_0: Any = None
                                    o_d_1: Any = None
                                    if eps_unmerged_opp_lockstep:
                                        n_o0 = int(prep0.get("n_opp", 0))
                                        n_o1 = int(prep1.get("n_opp", 0))
                                        o_d_0 = _launch_unmerged_opp(prep0) if n_o0 > 0 else None
                                        o_d_1 = _launch_unmerged_opp(prep1) if n_o1 > 0 else None
                                    else:
                                        merged_opp, n_o0, n_o1 = _merge_opp_preps(
                                            prep0, prep1, opp_type, merged_opp_buckets
                                        )
                                        if merged_opp is not None:
                                            if hasattr(opp_adapter, "put_and_launch"):
                                                o_d_m = opp_adapter.put_and_launch(
                                                    merged_opp, is_cpu
                                                )
                                            else:
                                                o_d_m = opp_adapter.launch_staged(
                                                    opp_adapter.stage_to_device(merged_opp, is_cpu)
                                                )

                                    n_h0 = int(prep0.get("n_hero", 0))
                                    n_h1 = int(prep1.get("n_hero", 0))
                                    h_np_0: np.ndarray | None = None
                                    h_np_1: np.ndarray | None = None
                                    o_np_m: np.ndarray | None = None
                                    o_np_0: np.ndarray | None = None
                                    o_np_1: np.ndarray | None = None
                                    unpause_m: Mapping[int, tuple[Any, Any]] | None = None
                                    if hero_action_selector is not None:
                                        if use_hard_accum:
                                            n_p0 = int(prep0.get("n_paused", 0))
                                            n_p1 = int(prep1.get("n_paused", 0))
                                            all_paused_m = (
                                                (n_h0 == 0)
                                                and (n_h1 == 0)
                                                and (n_o0 == 0)
                                                and (n_o1 == 0)
                                                and ((n_p0 > 0) or (n_p1 > 0))
                                            )
                                            force_flush_m = (
                                                ticks + 1 >= eff_max_ticks
                                            ) or all_paused_m
                                            if n_h0 > 0 or n_h1 > 0 or force_flush_m:
                                                res_h_m, unpause_m = _accum_step_fn(
                                                    [(0, prep0), (1, prep1)],
                                                    force_flush=force_flush_m,
                                                    allow_pause=(not force_flush_m),
                                                )
                                                h_np_0 = (
                                                    np.ascontiguousarray(res_h_m[0], dtype=np.int32)
                                                    if n_h0 > 0
                                                    else None
                                                )
                                                h_np_1 = (
                                                    np.ascontiguousarray(res_h_m[1], dtype=np.int32)
                                                    if n_h1 > 0
                                                    else None
                                                )
                                        elif n_h0 > 0 or n_h1 > 0:
                                            if merged_hero_selector is not None:
                                                res_h_m = merged_hero_selector(
                                                    [(0, prep0), (1, prep1)]
                                                )
                                                h_np_0 = (
                                                    np.ascontiguousarray(res_h_m[0], dtype=np.int32)
                                                    if n_h0 > 0
                                                    else None
                                                )
                                                h_np_1 = (
                                                    np.ascontiguousarray(res_h_m[1], dtype=np.int32)
                                                    if n_h1 > 0
                                                    else None
                                                )
                                            else:
                                                if n_h0 > 0:
                                                    h_np_0 = np.ascontiguousarray(
                                                        hero_action_selector(0, prep0),
                                                        dtype=np.int32,
                                                    )
                                                if n_h1 > 0:
                                                    h_np_1 = np.ascontiguousarray(
                                                        hero_action_selector(1, prep1),
                                                        dtype=np.int32,
                                                    )
                                        if pass_replay_logger is not None:
                                            for c_i, p_c, h_c in (
                                                (0, prep0, h_np_0),
                                                (1, prep1, h_np_1),
                                            ):
                                                if h_c is not None:
                                                    pass_replay_logger.on_hero_actions(
                                                        c_i, p_c, h_c, search_meta=None
                                                    )
                                                else:
                                                    pass_replay_logger.clear_pending_hero_slots(c_i)
                                        if eps_unmerged_opp_lockstep:
                                            o_np_0, o_np_1 = _d2h_unmerged_opp_pair(
                                                o_d_0, n_o0, o_d_1, n_o1
                                            )
                                        elif o_d_m is not None:
                                            o_np_m = np.asarray(
                                                jax.device_get(o_d_m), dtype=np.int32
                                            )
                                    else:
                                        h_d_m: Any = None
                                        if n_h0 > 0 and n_h1 > 0 and (n_h0 + n_h1 <= buckets[-1]):
                                            h_args_m = _stage_merged_hero_only(
                                                prep0, prep1, n_h0, n_h1
                                            )
                                            h_d_m = pass_hero_jit(pass_hero_inf, *h_args_m)
                                        elif n_h0 > 0 and n_h1 == 0:
                                            h_args_0 = _stage_hero_only(prep0)
                                            assert h_args_0 is not None
                                            h_d_m = pass_hero_jit(pass_hero_inf, *h_args_0)
                                        elif n_h1 > 0 and n_h0 == 0:
                                            h_args_1 = _stage_hero_only(prep1)
                                            assert h_args_1 is not None
                                            h_d_m = pass_hero_jit(pass_hero_inf, *h_args_1)
                                        elif n_h0 > 0 and n_h1 > 0:
                                            h_args_0 = _stage_hero_only(prep0)
                                            h_args_1 = _stage_hero_only(prep1)
                                            assert h_args_0 is not None and h_args_1 is not None
                                            h_d_0 = pass_hero_jit(pass_hero_inf, *h_args_0)
                                            h_d_1 = pass_hero_jit(pass_hero_inf, *h_args_1)
                                            h_d_m = ("sep", h_d_0, h_d_1)

                                        if (
                                            isinstance(h_d_m, tuple)
                                            and len(h_d_m) == 3
                                            and h_d_m[0] == "sep"
                                        ):
                                            _, h_d_0, h_d_1 = h_d_m
                                            if pass_replay_logger is not None:
                                                active_replay_prep[0] = prep0
                                                active_replay_prep[1] = prep1
                                                h_np_0, _ = _d2h_with_replay_logits_pass(
                                                    0, (h_d_0, None)
                                                )
                                                h_np_1, o_np_m = _d2h_with_replay_logits_pass(
                                                    1, (h_d_1, o_d_m)
                                                )
                                            else:
                                                h_np_0, _ = _d2h_pair((h_d_0, None))
                                                h_np_1, o_np_m = _d2h_pair((h_d_1, o_d_m))
                                        elif pass_replay_logger is not None:
                                            if h_d_m is None:
                                                pass_replay_logger.clear_pending_hero_slots(0)
                                                pass_replay_logger.clear_pending_hero_slots(1)
                                                if o_d_m is not None:
                                                    o_np_m = np.asarray(
                                                        jax.device_get(o_d_m), dtype=np.int32
                                                    )
                                            else:
                                                best_d_m, lg_d_m = h_d_m
                                                if o_d_m is not None:
                                                    h_raw_m, lg_raw_m, o_raw_m = jax.device_get(
                                                        (best_d_m, lg_d_m, o_d_m)
                                                    )
                                                    o_np_m = np.asarray(o_raw_m, dtype=np.int32)
                                                else:
                                                    h_raw_m, lg_raw_m = jax.device_get(
                                                        (best_d_m, lg_d_m)
                                                    )
                                                h_all_m = np.asarray(h_raw_m, dtype=np.int32)
                                                lg_all_m = np.asarray(lg_raw_m, dtype=np.float32)
                                                if n_h0 > 0:
                                                    h_np_0 = np.ascontiguousarray(
                                                        h_all_m[:n_h0], dtype=np.int32
                                                    )
                                                    pass_replay_logger.on_hero_actions(
                                                        0, prep0, h_np_0, logits_np=lg_all_m[:n_h0]
                                                    )
                                                else:
                                                    pass_replay_logger.clear_pending_hero_slots(0)
                                                if n_h1 > 0:
                                                    h_np_1 = np.ascontiguousarray(
                                                        h_all_m[n_h0 : n_h0 + n_h1], dtype=np.int32
                                                    )
                                                    pass_replay_logger.on_hero_actions(
                                                        1,
                                                        prep1,
                                                        h_np_1,
                                                        logits_np=lg_all_m[n_h0 : n_h0 + n_h1],
                                                    )
                                                else:
                                                    pass_replay_logger.clear_pending_hero_slots(1)
                                        else:
                                            h_all_np, o_np_m = _d2h_pair((h_d_m, o_d_m))
                                            if h_all_np is not None:
                                                if n_h0 > 0:
                                                    h_np_0 = np.ascontiguousarray(
                                                        h_all_np[:n_h0], dtype=np.int32
                                                    )
                                                if n_h1 > 0:
                                                    h_np_1 = np.ascontiguousarray(
                                                        h_all_np[n_h0 : n_h0 + n_h1], dtype=np.int32
                                                    )

                                    if (not eps_unmerged_opp_lockstep) and (o_np_m is not None):
                                        if n_o0 > 0:
                                            o_np_0 = np.ascontiguousarray(
                                                o_np_m[:n_o0], dtype=np.int32
                                            )
                                        if n_o1 > 0:
                                            o_np_1 = np.ascontiguousarray(
                                                o_np_m[n_o0 : n_o0 + n_o1], dtype=np.int32
                                            )

                                    p2_np_0: np.ndarray | None = None
                                    p2_np_1: np.ndarray | None = None
                                    if opp_type == "mortal0308":
                                        p2_0 = (
                                            eval_pool.check_mortal_pass2(0, o_np_0, p2_buckets)
                                            if o_np_0 is not None
                                            else {"n_pass2": 0}
                                        )
                                        p2_1 = (
                                            eval_pool.check_mortal_pass2(1, o_np_1, p2_buckets)
                                            if o_np_1 is not None
                                            else {"n_pass2": 0}
                                        )
                                        n_p2_0 = int(p2_0.get("n_pass2", 0))
                                        n_p2_1 = int(p2_1.get("n_pass2", 0))
                                        n_p2_tot = n_p2_0 + n_p2_1
                                        if n_p2_tot > 0:
                                            if n_p2_0 > 0 and n_p2_1 == 0:
                                                p2_np_0 = np.ascontiguousarray(
                                                    opp_adapter.launch_mortal_p2(p2_0, is_cpu)[
                                                        :n_p2_0
                                                    ],
                                                    dtype=np.int32,
                                                )
                                            elif n_p2_1 > 0 and n_p2_0 == 0:
                                                p2_np_1 = np.ascontiguousarray(
                                                    opp_adapter.launch_mortal_p2(p2_1, is_cpu)[
                                                        :n_p2_1
                                                    ],
                                                    dtype=np.int32,
                                                )
                                            elif n_p2_tot <= p2_buckets[-1]:
                                                merged_p2 = _merge_mortal_p2_dicts(
                                                    p2_0, p2_1, p2_buckets
                                                )
                                                p2_all = opp_adapter.launch_mortal_p2(
                                                    merged_p2, is_cpu
                                                )
                                                p2_np_0 = np.ascontiguousarray(
                                                    p2_all[:n_p2_0], dtype=np.int32
                                                )
                                                p2_np_1 = np.ascontiguousarray(
                                                    p2_all[n_p2_0:n_p2_tot], dtype=np.int32
                                                )
                                            else:
                                                p2_np_0 = np.ascontiguousarray(
                                                    opp_adapter.launch_mortal_p2(p2_0, is_cpu)[
                                                        :n_p2_0
                                                    ],
                                                    dtype=np.int32,
                                                )
                                                p2_np_1 = np.ascontiguousarray(
                                                    opp_adapter.launch_mortal_p2(p2_1, is_cpu)[
                                                        :n_p2_1
                                                    ],
                                                    dtype=np.int32,
                                                )

                                    if use_hard_accum:
                                        _apply_unpause_map(unpause_m)

                                    # Keep cohort 0 and cohort 1 stepping strictly sequential here:
                                    # C++ `ExtEvalPool::step_and_prepare_{mortal,indexed}` locks a
                                    # single pool-wide `exec_mu_` (sharing the non-reentrant
                                    # `ExtWorkPool` that already fans out across `num_threads_`
                                    # plus pool-wide scratch buffers). Overlapping them on
                                    # `host_exec` yields zero C++ concurrency and introduces
                                    # non-deterministic refill queue ordering.
                                    prep0 = _submit_step(
                                        0,
                                        h_np_0,
                                        o_np_0,
                                        p2_np_0,
                                        allow_pause_neg1=use_hard_accum,
                                    )
                                    cohort_done[0] = bool(prep0.get("cohort_done", False))
                                    cohort_n_alive[0] = (
                                        0
                                        if cohort_done[0]
                                        else int(prep0.get("n_alive", cohort_b + 1))
                                    )
                                    if pass_replay_logger is not None:
                                        pass_replay_logger.on_cohort_prepared(
                                            0, eval_pool, None if cohort_done[0] else prep0
                                        )

                                    prep1 = _submit_step(
                                        1,
                                        h_np_1,
                                        o_np_1,
                                        p2_np_1,
                                        allow_pause_neg1=use_hard_accum,
                                    )
                                    cohort_done[1] = bool(prep1.get("cohort_done", False))
                                    cohort_n_alive[1] = (
                                        0
                                        if cohort_done[1]
                                        else int(prep1.get("n_alive", cohort_b + 1))
                                    )
                                    if pass_replay_logger is not None:
                                        pass_replay_logger.on_cohort_prepared(
                                            1, eval_pool, None if cohort_done[1] else prep1
                                        )

                                    ticks += 1
                                    if xprof_active and ticks >= xprof_end:
                                        jax.profiler.stop_trace()
                                        xprof_active = False

                                if use_hard_accum:
                                    exit_preps: list[dict[str, Any] | None] = [prep0, prep1]
                                    _flush_pending_hard_into_cohorts(exit_preps, cohort_n_alive)
                                    if exit_preps[0] is not None:
                                        prep0 = exit_preps[0]
                                    if exit_preps[1] is not None:
                                        prep1 = exit_preps[1]

                                if not cohort_done[0]:
                                    ready[0] = _stage_prep_pass(
                                        prep0, defer_opp_stage=defer_mortal_opp_h2d, cohort_idx=0
                                    )
                                if not cohort_done[1]:
                                    ready[1] = _stage_prep_pass(
                                        prep1, defer_opp_stage=defer_mortal_opp_h2d, cohort_idx=1
                                    )
                                if (not cohort_done[0]) and cohort_done[1]:
                                    cur = 0
                                elif (not cohort_done[1]) and cohort_done[0]:
                                    cur = 1
                                continue

                            # Only latch `tail_merge_disabled` on structural prep incompatibility
                            # (missing raw_prep or required opponent keys / packed mismatch).
                            # Transient `n_opp` or `n_hero` capacity spikes fall back to unmerged
                            # stepping for this tick and automatically resume lockstep next tick.
                            if (
                                (not cohort_done[0])
                                and (not cohort_done[1])
                                and (cohort_n_alive[0] + cohort_n_alive[1] <= merge_alive_cap)
                                and (not opp_struct_ok)
                            ):
                                tail_merge_disabled = True
                            for c_i in (0, 1):
                                rc = ready[c_i]
                                if (
                                    (not cohort_done[c_i])
                                    and rc is not None
                                    and rc.hero_args is None
                                    and rc.hero_prep_raw is None
                                    and rc.opp_staged is None
                                    and rc.opp_raw_prep is None
                                    and rc.raw_prep is not None
                                ):
                                    ready[c_i] = _stage_prep_pass(
                                        rc.raw_prep,
                                        defer_opp_stage=defer_mortal_opp_h2d,
                                        cohort_idx=c_i,
                                    )
                            if (not cohort_done[0]) and cohort_done[1]:
                                cur = 0
                            elif (not cohort_done[1]) and cohort_done[0]:
                                cur = 1

                        if use_hard_accum and (cohort_done[0] != cohort_done[1]):
                            for c_i in (0, 1):
                                h_dr = staged_handle[c_i]
                                if h_dr is not None:
                                    staged_handle[c_i] = None
                                    h_dr.hero_ev.wait()
                                    if h_dr.step_fut is not None:
                                        h_dr.step_fut.result()
                                    if h_dr.opp_fut is not None:
                                        h_dr.opp_fut.result()
                                    cohort_done[c_i] = h_dr.cohort_done
                                    cohort_n_alive[c_i] = 0 if cohort_done[c_i] else h_dr.n_alive
                                    ready[c_i] = (
                                        None
                                        if cohort_done[c_i]
                                        else _StagedCohort(
                                            cohort_done=False,
                                            hero_args=h_dr.hero_args,
                                            opp_raw_prep=h_dr.opp_prep,
                                            cohort_idx=c_i,
                                            n_alive=h_dr.n_alive,
                                            raw_prep=h_dr.raw_prep,
                                        )
                                    )
                                fut_dr = host_future[c_i]
                                if fut_dr is not None:
                                    res_dr = fut_dr.result()
                                    host_future[c_i] = None
                                    cohort_done[c_i] = res_dr.cohort_done
                                    cohort_n_alive[c_i] = 0 if cohort_done[c_i] else res_dr.n_alive
                                    ready[c_i] = None if cohort_done[c_i] else res_dr
                            for c_i in (0, 1):
                                pend_dr = tpu_pending[c_i]
                                if pend_dr is not None:
                                    tpu_pending[c_i] = None
                                    h_dr_np, o_dr_np, p2_dr_np = _d2h_and_resolve_p2_pass(
                                        c_i, pend_dr
                                    )
                                    prep_dr = _submit_step(c_i, h_dr_np, o_dr_np, p2_dr_np)
                                    done_dr = bool(prep_dr.get("cohort_done", False))
                                    cohort_done[c_i] = done_dr
                                    cohort_n_alive[c_i] = (
                                        0 if done_dr else int(prep_dr.get("n_alive", cohort_b + 1))
                                    )
                                    ready[c_i] = (
                                        None
                                        if done_dr
                                        else _StagedCohort(
                                            cohort_done=False,
                                            cohort_idx=c_i,
                                            n_alive=cohort_n_alive[c_i],
                                            raw_prep=prep_dr,
                                        )
                                    )
                            if cohort_done[0] != cohort_done[1]:
                                live_c = 0 if (not cohort_done[0]) else 1
                                r_live = ready[live_c]
                                if r_live is not None and r_live.raw_prep is not None:
                                    ready[live_c] = None
                                    rem_prep = _run_single_cohort_accum_loop(
                                        live_c, r_live.raw_prep, cohort_n_alive
                                    )
                                    if (not cohort_done[live_c]) and rem_prep is not None:
                                        ready[live_c] = _stage_prep_pass(
                                            rem_prep,
                                            defer_opp_stage=defer_mortal_opp_h2d,
                                            cohort_idx=live_c,
                                        )
                                    continue
                            elif cohort_done[0] and cohort_done[1]:
                                continue

                        if xprof_dir and (not xprof_active) and ticks == xprof_start:
                            Path(xprof_dir).mkdir(parents=True, exist_ok=True)
                            jax.profiler.start_trace(xprof_dir)
                            xprof_active = True

                        other = 1 - cur
                        pend_other = tpu_pending[other]

                        if hero_action_selector is not None:
                            fut_cur = host_future[cur]
                            if fut_cur is not None:
                                res_cur = fut_cur.result()
                                host_future[cur] = None
                                cohort_done[cur] = res_cur.cohort_done
                                cohort_n_alive[cur] = 0 if cohort_done[cur] else res_cur.n_alive
                                ready[cur] = None if cohort_done[cur] else res_cur
                                if pass_replay_logger is not None:
                                    pass_replay_logger.on_cohort_prepared(
                                        cur,
                                        eval_pool,
                                        None if cohort_done[cur] else res_cur.replay_prep,
                                    )

                            staged_cur_s: _StagedCohort | None = None
                            if (
                                (not cohort_done[cur])
                                and ready[cur] is not None
                                and tpu_pending[cur] is None
                            ):
                                staged_cur_s = ready[cur]
                                ready[cur] = None

                            cur_o_d_s: Any = None
                            opp_cur_launched = False
                            if pend_other is not None:
                                tpu_pending[other] = None
                                if opp_type == "mortal0308":
                                    h_np, o_np = _d2h_pair(pend_other)
                                    p2_d_s: jax.Array | None = None
                                    p2_np_s: np.ndarray | None = None
                                    p1_fut_s: Future[None] | None = None
                                    if o_np is not None:
                                        if has_mortal_split_p2:
                                            assert _pool_find_mortal_p2 is not None
                                            assert _pool_encode_mortal_p2 is not None
                                            assert _pool_step_mortal_p1 is not None
                                            n_p2 = int(_pool_find_mortal_p2(other, o_np))
                                            if n_p2 > 0:
                                                p1_fut_s = host_exec.submit(
                                                    _pool_step_mortal_p1, other, h_np, o_np
                                                )
                                                p2 = _pool_encode_mortal_p2(other, p2_buckets)
                                                p2_d_s = opp_adapter.launch_mortal_p2_async(
                                                    p2, is_cpu
                                                )
                                        else:
                                            p2 = eval_pool.check_mortal_pass2(
                                                other, o_np, p2_buckets
                                            )
                                            if int(p2.get("n_pass2", 0)) > 0:
                                                if has_async_mortal_p2:
                                                    if has_mortal_split_step:
                                                        assert _pool_step_mortal_p1 is not None
                                                        p1_fut_s = host_exec.submit(
                                                            _pool_step_mortal_p1, other, h_np, o_np
                                                        )
                                                    p2_d_s = opp_adapter.launch_mortal_p2_async(
                                                        p2, is_cpu
                                                    )
                                                else:
                                                    p2_np_s = opp_adapter.launch_mortal_p2(
                                                        p2, is_cpu
                                                    )

                                    if p2_d_s is None and p1_fut_s is None:
                                        _submit_2stage_full(other, h_np, o_np, p2_np_s)

                                    if staged_cur_s is not None:
                                        cur_o_d_s = _launch_opp_staged(staged_cur_s)
                                        opp_cur_launched = True

                                    if p2_d_s is not None:
                                        p2_np_s = np.asarray(jax.device_get(p2_d_s), dtype=np.int32)
                                        if p1_fut_s is not None:
                                            _submit_mortal_p2_finish(other, p1_fut_s, p2_np_s)
                                        else:
                                            _submit_2stage_full(other, h_np, o_np, p2_np_s)
                                else:
                                    h_np, o_np, p2_np_s = _d2h_and_resolve_p2_pass(
                                        other, pend_other
                                    )
                                    host_future[other] = host_exec.submit(
                                        _step_and_stage_pass, other, h_np, o_np, p2_np_s
                                    )

                            if staged_cur_s is not None:
                                if not opp_cur_launched:
                                    cur_o_d_s = _launch_opp_staged(staged_cur_s)
                                cur_h_d_s = _launch_hero_staged_pass(staged_cur_s)
                                tpu_pending[cur] = (cur_h_d_s, cur_o_d_s)
                        elif opp_type == "mortal0308" and pend_other is not None:
                            cur_handle = staged_handle[cur]
                            if cur_handle is not None:
                                staged_handle[cur] = None
                                cur_handle.hero_ev.wait()
                                if not cur_handle.ok:
                                    assert cur_handle.step_fut is not None
                                    cur_handle.step_fut.result()
                                cohort_done[cur] = cur_handle.cohort_done
                                cohort_n_alive[cur] = 0 if cohort_done[cur] else cur_handle.n_alive

                            fut_cur = host_future[cur]
                            if fut_cur is not None:
                                res_cur = fut_cur.result()
                                host_future[cur] = None
                                cohort_done[cur] = res_cur.cohort_done
                                cohort_n_alive[cur] = 0 if cohort_done[cur] else res_cur.n_alive
                                ready[cur] = None if cohort_done[cur] else res_cur
                                if pass_replay_logger is not None:
                                    pass_replay_logger.on_cohort_prepared(
                                        cur,
                                        eval_pool,
                                        None if cohort_done[cur] else res_cur.replay_prep,
                                    )

                            staged_cur: _StagedCohort | None = None
                            cur_h_d: Any = None
                            launch_cur_from_handle = False
                            if (not cohort_done[cur]) and tpu_pending[cur] is None:
                                if cur_handle is not None:
                                    launch_cur_from_handle = True
                                    cur_h_d = (
                                        pass_hero_jit(pass_hero_inf, *cur_handle.hero_args)
                                        if cur_handle.hero_args is not None
                                        else None
                                    )
                                    if cur_handle.opp_prep is not None:
                                        cur_handle.opp_fut = h2d_exec.submit(
                                            opp_adapter.stage_to_device, cur_handle.opp_prep, is_cpu
                                        )
                                        cur_handle.opp_prep = None
                                elif ready[cur] is not None:
                                    staged_cur = ready[cur]
                                    ready[cur] = None
                                    cur_h_d = _launch_hero_staged_pass(staged_cur)

                            tpu_pending[other] = None
                            h_np, o_np = (
                                _d2h_with_replay_logits_pass(other, pend_other)
                                if (pass_replay_logger is not None and hero_action_selector is None)
                                else _d2h_pair(pend_other)
                            )
                            p2_d: jax.Array | None = None
                            p2_np: np.ndarray | None = None
                            p1_fut: Future[None] | None = None
                            if o_np is not None:
                                if has_mortal_split_p2:
                                    assert _pool_find_mortal_p2 is not None
                                    assert _pool_encode_mortal_p2 is not None
                                    assert _pool_step_mortal_p1 is not None
                                    n_p2 = int(_pool_find_mortal_p2(other, o_np))
                                    if n_p2 > 0:
                                        p1_fut = host_exec.submit(
                                            _pool_step_mortal_p1, other, h_np, o_np
                                        )
                                        p2 = _pool_encode_mortal_p2(other, p2_buckets)
                                        p2_d = opp_adapter.launch_mortal_p2_async(p2, is_cpu)
                                else:
                                    p2 = eval_pool.check_mortal_pass2(other, o_np, p2_buckets)
                                    if int(p2.get("n_pass2", 0)) > 0:
                                        if has_async_mortal_p2:
                                            if has_mortal_split_step:
                                                assert _pool_step_mortal_p1 is not None
                                                p1_fut = host_exec.submit(
                                                    _pool_step_mortal_p1, other, h_np, o_np
                                                )
                                            p2_d = opp_adapter.launch_mortal_p2_async(p2, is_cpu)
                                        else:
                                            p2_np = opp_adapter.launch_mortal_p2(p2, is_cpu)

                            if p2_d is None and p1_fut is None:
                                _submit_2stage_full(other, h_np, o_np, p2_np)

                            if launch_cur_from_handle:
                                assert cur_handle is not None
                                cur_opp_staged = (
                                    cur_handle.opp_fut.result()
                                    if cur_handle.opp_fut is not None
                                    else None
                                )
                                cur_o_d = (
                                    opp_adapter.launch_staged(cur_opp_staged)
                                    if cur_opp_staged is not None
                                    else None
                                )
                                tpu_pending[cur] = (cur_h_d, cur_o_d)
                            elif staged_cur is not None:
                                cur_o_d = _launch_opp_staged(staged_cur)
                                tpu_pending[cur] = (cur_h_d, cur_o_d)

                            if p2_d is not None:
                                p2_np = np.asarray(jax.device_get(p2_d), dtype=np.int32)
                                if p1_fut is not None:
                                    _submit_mortal_p2_finish(other, p1_fut, p2_np)
                                else:
                                    _submit_2stage_full(other, h_np, o_np, p2_np)
                        elif opp_type == "epsilon760" and use_2stage and pend_other is not None:
                            cur_handle = staged_handle[cur]
                            if cur_handle is not None:
                                staged_handle[cur] = None
                                cur_handle.hero_ev.wait()
                                if not cur_handle.ok:
                                    assert cur_handle.step_fut is not None
                                    cur_handle.step_fut.result()
                                cohort_done[cur] = cur_handle.cohort_done
                                cohort_n_alive[cur] = 0 if cohort_done[cur] else cur_handle.n_alive

                            fut_cur = host_future[cur]
                            if fut_cur is not None:
                                res_cur = fut_cur.result()
                                host_future[cur] = None
                                cohort_done[cur] = res_cur.cohort_done
                                cohort_n_alive[cur] = 0 if cohort_done[cur] else res_cur.n_alive
                                ready[cur] = None if cohort_done[cur] else res_cur

                            cur_h_d_e: Any = None
                            launch_cur_from_handle_e = False
                            if (not cohort_done[cur]) and tpu_pending[cur] is None:
                                if cur_handle is not None:
                                    launch_cur_from_handle_e = True
                                    cur_h_d_e = (
                                        pass_hero_jit(pass_hero_inf, *cur_handle.hero_args)
                                        if cur_handle.hero_args is not None
                                        else None
                                    )
                                    if cur_handle.opp_prep is not None:
                                        cur_handle.opp_fut = h2d_exec.submit(
                                            opp_adapter.stage_to_device, cur_handle.opp_prep, is_cpu
                                        )
                                        cur_handle.opp_prep = None
                                elif ready[cur] is not None:
                                    staged_cur_e = ready[cur]
                                    ready[cur] = None
                                    tpu_pending[cur] = _launch_staged_pass(staged_cur_e)

                            tpu_pending[other] = None
                            h_np, o_np = _d2h_pair(pend_other)
                            _submit_2stage_full(other, h_np, o_np, None)

                            if launch_cur_from_handle_e:
                                assert cur_handle is not None
                                cur_opp_staged = (
                                    cur_handle.opp_fut.result()
                                    if cur_handle.opp_fut is not None
                                    else None
                                )
                                cur_o_d_e = (
                                    opp_adapter.launch_staged(cur_opp_staged)
                                    if cur_opp_staged is not None
                                    else None
                                )
                                tpu_pending[cur] = (cur_h_d_e, cur_o_d_e)
                        else:
                            cur_handle = staged_handle[cur]
                            if cur_handle is not None:
                                staged_handle[cur] = None
                                cur_handle.hero_ev.wait()
                                if not cur_handle.ok:
                                    assert cur_handle.step_fut is not None
                                    cur_handle.step_fut.result()
                                cohort_done[cur] = cur_handle.cohort_done
                                cohort_n_alive[cur] = 0 if cohort_done[cur] else cur_handle.n_alive
                                if cohort_done[cur]:
                                    ready[cur] = None
                                elif tpu_pending[cur] is None:
                                    cur_h_d = (
                                        pass_hero_jit(pass_hero_inf, *cur_handle.hero_args)
                                        if cur_handle.hero_args is not None
                                        else None
                                    )
                                    if cur_handle.opp_fut is not None:
                                        cur_opp_staged = cur_handle.opp_fut.result()
                                    elif cur_handle.opp_prep is not None:
                                        cur_opp_staged = opp_adapter.stage_to_device(
                                            cur_handle.opp_prep, is_cpu
                                        )
                                        cur_handle.opp_prep = None
                                    else:
                                        cur_opp_staged = None
                                    cur_o_d = (
                                        opp_adapter.launch_staged(cur_opp_staged)
                                        if cur_opp_staged is not None
                                        else None
                                    )
                                    tpu_pending[cur] = (cur_h_d, cur_o_d)
                                else:
                                    if cur_handle.opp_fut is not None:
                                        cur_opp_staged = cur_handle.opp_fut.result()
                                    elif cur_handle.opp_prep is not None:
                                        cur_opp_staged = opp_adapter.stage_to_device(
                                            cur_handle.opp_prep, is_cpu
                                        )
                                        cur_handle.opp_prep = None
                                    else:
                                        cur_opp_staged = None
                                    ready[cur] = _StagedCohort(
                                        cohort_done=False,
                                        hero_args=cur_handle.hero_args,
                                        opp_staged=cur_opp_staged,
                                        cohort_idx=cur,
                                        n_alive=cur_handle.n_alive,
                                        raw_prep=cur_handle.raw_prep,
                                    )

                            fut_cur = host_future[cur]
                            if fut_cur is not None:
                                res_cur = fut_cur.result()
                                host_future[cur] = None
                                cohort_done[cur] = res_cur.cohort_done
                                cohort_n_alive[cur] = 0 if cohort_done[cur] else res_cur.n_alive
                                ready[cur] = None if cohort_done[cur] else res_cur
                                if pass_replay_logger is not None:
                                    pass_replay_logger.on_cohort_prepared(
                                        cur,
                                        eval_pool,
                                        None if cohort_done[cur] else res_cur.replay_prep,
                                    )

                            if (
                                (not cohort_done[cur])
                                and ready[cur] is not None
                                and tpu_pending[cur] is None
                            ):
                                tpu_pending[cur] = _launch_staged_pass(ready[cur])
                                ready[cur] = None

                            if pend_other is not None:
                                tpu_pending[other] = None
                                h_np, o_np, p2_np = _d2h_and_resolve_p2_pass(other, pend_other)
                                host_future[other] = host_exec.submit(
                                    _step_and_stage_pass, other, h_np, o_np, p2_np
                                )

                        ticks += 1
                        if xprof_active and ticks >= xprof_end:
                            jax.profiler.stop_trace()
                            xprof_active = False

                        cur = other
            else:
                if (
                    use_hard_accum
                    and (not cohort_done[0])
                    and ready[0] is not None
                    and ready[0].raw_prep is not None
                ):
                    r0_init = ready[0]
                    assert r0_init is not None and r0_init.raw_prep is not None
                    ready[0] = None
                    rem0 = _run_single_cohort_accum_loop(0, r0_init.raw_prep, None)
                    if (not cohort_done[0]) and rem0 is not None:
                        ready[0] = _stage_prep_pass(
                            rem0, defer_opp_stage=defer_mortal_opp_h2d, cohort_idx=0
                        )
                else:
                    while (not cohort_done[0]) and ticks < eff_max_ticks:
                        if xprof_dir and (not xprof_active) and ticks == xprof_start:
                            Path(xprof_dir).mkdir(parents=True, exist_ok=True)
                            jax.profiler.start_trace(xprof_dir)
                            xprof_active = True
                        staged0 = ready[0]
                        assert staged0 is not None
                        pend0 = _launch_staged_pass(staged0)
                        h_np, o_np, p2_np = _d2h_and_resolve_p2_pass(0, pend0)
                        nxt = _step_and_stage_pass(0, h_np, o_np, p2_np)
                        cohort_done[0] = nxt.cohort_done
                        ready[0] = None if cohort_done[0] else nxt
                        if pass_replay_logger is not None:
                            pass_replay_logger.on_cohort_prepared(
                                0, eval_pool, None if cohort_done[0] else nxt.replay_prep
                            )
                        ticks += 1
                        if xprof_active and ticks >= xprof_end:
                            jax.profiler.stop_trace()
                            xprof_active = False
            eval_wall_s = time.perf_counter() - t0
        except BaseException:
            if (
                pass_replay_logger is not None
                and (not pass_replay_logger.finalized)
                and pass_replay_logger.num_tracked > 0
            ):
                pass_replay_logger.finalize()
            raise
        finally:
            if xprof_active:
                jax.profiler.stop_trace()
            if gc_was_enabled:
                gc.enable()
                gc.collect()

        harvest = eval_pool.get_finished_quad_aivat_and_combat()
        q1_p = np.asarray(harvest.get("quads_1v3_p", np.empty((0, 4))), dtype=np.float64)
        q1_sc = np.asarray(harvest.get("quads_1v3_score", np.empty((0,))), dtype=np.float64)
        q1_cv = np.asarray(
            harvest.get("quads_1v3_cv", np.zeros((q1_p.shape[0], AIVAT_CHANNELS))),
            dtype=np.float64,
        )
        q3_p = np.asarray(harvest.get("quads_3v1_p", np.empty((0, 4))), dtype=np.float64)
        q3_sc = np.asarray(harvest.get("quads_3v1_score", np.empty((0,))), dtype=np.float64)
        q3_cv = np.asarray(
            harvest.get("quads_3v1_cv", np.zeros((q3_p.shape[0], AIVAT_CHANNELS))),
            dtype=np.float64,
        )
        cc_1v3 = EvalCombatCounts.from_array(harvest.get("combat_1v3"))
        cc_3v1 = EvalCombatCounts.from_array(harvest.get("combat_3v1"))
        games_timed_out = int(harvest.get("games_timed_out", 0))
        n_q1 = int(q1_p.shape[0])
        n_q3 = int(q3_p.shape[0]) if cfg.bidirectional else 0
        quad_games_completed = (n_q1 + n_q3) * 4
        games_finished_raw = (
            int(harvest["games_finished"]) if "games_finished" in harvest else quad_games_completed
        )
        incomplete_cohorts = [i for i, done in enumerate(cohort_done) if not done]
        if (
            incomplete_cohorts
            or games_timed_out > 0
            or games_finished_raw != expected_games
            or quad_games_completed != expected_games
        ):
            if pass_replay_logger is not None and not pass_replay_logger.finalized:
                pass_replay_logger.finalize(harvest=harvest)
            raise RuntimeError(
                f"evaluate_ext_tpu incomplete/truncated eval after {ticks}/{eff_max_ticks} ticks: "
                f"incomplete_cohorts={incomplete_cohorts}, "
                f"games_finished={games_finished_raw}/{expected_games}, "
                f"quad_games_completed={quad_games_completed}/{expected_games}, "
                f"games_timed_out={games_timed_out}"
            )

        pass_summary = build_eval_json_summary(
            pass_cfg,
            quads_1v3_p=q1_p,
            quads_1v3_score=q1_sc,
            quads_1v3_cv=q1_cv,
            quads_3v1_p=q3_p,
            quads_3v1_score=q3_sc,
            quads_3v1_cv=q3_cv,
            combat_1v3=cc_1v3,
            combat_3v1=cc_3v1,
            eval_wall_s=eval_wall_s,
            games_timed_out=games_timed_out,
            eff_batch_games=cohort_b * n_cohorts,
            tpu_chip=tpu_info.chip_name,
            nn_buckets=buckets,
        )
        if pass_replay_logger is not None:
            pass_replay_logger.finalize(harvest=harvest, summary=pass_summary)
        return pass_summary

    has_async_opp_stage = hasattr(opp_adapter, "stage_to_device") and hasattr(
        opp_adapter, "launch_staged"
    )

    def _copy_if_cpu(arr: np.ndarray, *, flatten: bool = False) -> np.ndarray:
        src = np.array(arr, copy=True) if is_cpu else arr
        return src.reshape(-1) if flatten else src

    def _stage_hero_only(prep: dict[str, Any]) -> tuple[jax.Array, ...] | None:
        if int(prep.get("n_hero", 0)) <= 0:
            return None
        hero_host: tuple[np.ndarray, ...] = (
            _copy_if_cpu(prep["hero_tok_pad128_u16"], flatten=True),
            _copy_if_cpu(prep["hero_events_u32"]),
            _copy_if_cpu(prep["hero_event_lens"]),
            _copy_if_cpu(prep["hero_desc_bk"]),
            _copy_if_cpu(prep["hero_legal_counts"]),
        )
        if hero_cfg.has_tok_ext and ("hero_tok_ext_u16" in prep):
            hero_host = hero_host + (_copy_if_cpu(prep["hero_tok_ext_u16"], flatten=True),)
            if hero_cfg.has_cand_feat and ("hero_cand_feat_u16" in prep):
                hero_host = hero_host + (_copy_if_cpu(prep["hero_cand_feat_u16"], flatten=True),)
        return jax.device_put(hero_host, sh)

    def _launch_opp_staged(staged: _StagedCohort) -> Any:
        if has_async_opp_stage:
            if staged.opp_staged is not None:
                return opp_adapter.launch_staged(staged.opp_staged)
            if staged.opp_raw_prep is not None:
                return opp_adapter.launch_staged(
                    opp_adapter.stage_to_device(staged.opp_raw_prep, is_cpu)
                )
            return None
        if staged.opp_raw_prep is not None:
            raw_strag = staged.opp_raw_prep.get("opp_batch_strag")
            n_strag = int(staged.opp_raw_prep.get("n_opp_strag", 0))
            if raw_strag is not None and n_strag > 0:
                n_main = int(
                    staged.opp_raw_prep.get("n_opp_main", staged.opp_raw_prep.get("n_opp", 0))
                )
                act0 = opp_adapter.put_and_launch(staged.opp_raw_prep, is_cpu)
                act1 = opp_adapter.put_and_launch(
                    {"n_opp": n_strag, "opp_batch": raw_strag}, is_cpu
                )
                return ("split", act0, n_main, act1, n_strag)
            return opp_adapter.put_and_launch(staged.opp_raw_prep, is_cpu)
        return None

    has_async_mortal_p2 = hasattr(opp_adapter, "launch_mortal_p2_async")
    _pool_step_mortal_p1: Callable[..., None] | None = (
        getattr(eval_pool, "step_mortal_phase1_nonp2", None) if opp_type == "mortal0308" else None
    )
    _pool_step_mortal_p2: Callable[..., dict[str, Any]] | None = (
        getattr(eval_pool, "step_mortal_phase2_finish", None) if opp_type == "mortal0308" else None
    )
    _pool_find_mortal_p2: Callable[..., int] | None = (
        getattr(eval_pool, "find_mortal_pass2_lanes", None) if opp_type == "mortal0308" else None
    )
    _pool_encode_mortal_p2: Callable[..., dict[str, Any]] | None = (
        getattr(eval_pool, "encode_mortal_pass2_batch", None) if opp_type == "mortal0308" else None
    )
    has_mortal_split_step = (_pool_step_mortal_p1 is not None) and (
        _pool_step_mortal_p2 is not None
    )
    has_mortal_split_p2 = (
        (_pool_find_mortal_p2 is not None)
        and (_pool_encode_mortal_p2 is not None)
        and has_mortal_split_step
        and has_async_mortal_p2
    )

    if opp_type == "mortal0308":
        _pool_step_mortal: Any = eval_pool.step_and_prepare_mortal

        def _submit_step(
            cohort: int,
            hero_idx: np.ndarray | None,
            opp_act: np.ndarray | None,
            opp_p2: np.ndarray | None,
            *,
            allow_pause_neg1: bool = False,
        ) -> dict[str, Any]:
            if allow_pause_neg1:
                return _pool_step_mortal(
                    cohort,
                    hero_idx,
                    opp_act,
                    opp_p2,
                    buckets,
                    buckets,
                    allow_pause_neg1=True,
                )
            return _pool_step_mortal(cohort, hero_idx, opp_act, opp_p2, buckets, buckets)
    else:
        _pool_step_idx: Any = (
            eval_pool.step_and_prepare_epsilon
            if opp_type == "epsilon760"
            else (
                eval_pool.step_and_prepare_v71
                if opp_type == "v71"
                else eval_pool.step_and_prepare_v72
            )
        )

        def _submit_step(
            cohort: int,
            hero_idx: np.ndarray | None,
            opp_act: np.ndarray | None,
            opp_p2: np.ndarray | None,
            *,
            allow_pause_neg1: bool = False,
        ) -> dict[str, Any]:
            del opp_p2
            if allow_pause_neg1:
                return _pool_step_idx(
                    cohort,
                    hero_idx,
                    opp_act,
                    buckets,
                    pool_opp_buckets,
                    allow_pause_neg1=True,
                )
            return _pool_step_idx(cohort, hero_idx, opp_act, buckets, pool_opp_buckets)

    defer_mortal_opp_h2d = False

    def _d2h_pair(
        pend: tuple[Any, Any],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        h_d, o_d = pend
        h_is_np = isinstance(h_d, np.ndarray)
        if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
            _, act0_d, n0, act1_d, n1 = o_d
            if h_d is not None and (not h_is_np):
                h_raw, a0_raw, a1_raw = jax.device_get((h_d, act0_d, act1_d))
                h_np: np.ndarray | None = np.asarray(h_raw, dtype=np.int32)
            else:
                a0_raw, a1_raw = jax.device_get((act0_d, act1_d))
                h_np = h_d if h_is_np else None
            a0_np = np.asarray(a0_raw, dtype=np.int32)[: int(n0)]
            a1_np = np.asarray(a1_raw, dtype=np.int32)[: int(n1)]
            return h_np, np.concatenate((a0_np, a1_np), axis=0)
        if h_is_np:
            o_np = np.asarray(jax.device_get(o_d), dtype=np.int32) if o_d is not None else None
            return h_d, o_np
        if h_d is not None and o_d is not None:
            h_raw, o_raw = jax.device_get((h_d, o_d))
            return np.asarray(h_raw, dtype=np.int32), np.asarray(o_raw, dtype=np.int32)
        if h_d is not None:
            return np.asarray(jax.device_get(h_d), dtype=np.int32), None
        if o_d is not None:
            return None, np.asarray(jax.device_get(o_d), dtype=np.int32)
        return None, None

    first_pass_cfg = (
        replace(eff_cfg, enable_agari_certified=first_pass_cert)
        if bool(eff_cfg.enable_agari_certified) != first_pass_cert
        else eff_cfg
    )
    hero_jit_cert: Callable[..., Any] | None = (
        _build_hero_jit(True, with_logits=False) if dual_agari else None
    )

    def _eval_single_ckpt(
        cur_ckpt_path: str,
        cur_inf: EvalInferParams,
        cur_replay_logger: ReplayLogger | None,
        cur_xprof_dir: str,
    ) -> dict[str, Any]:
        cur_base_cfg = (
            replace(first_pass_cfg, cand_ckpt=cur_ckpt_path)
            if cur_ckpt_path != first_pass_cfg.cand_ckpt
            else first_pass_cfg
        )
        res = _run_eval_pass(hero_jit, cur_inf, cur_base_cfg, cur_replay_logger, cur_xprof_dir)
        res["cand_rec_loops"] = int(hero_cfg.rec_loops)
        res["cand_eff_depth"] = int(hero_cfg.eff_depth)
        if dual_agari and hero_jit_cert is not None:
            cert_cfg = replace(cur_base_cfg, enable_agari_certified=True, profile_xprof_dir="")
            cert_summary = _run_eval_pass(hero_jit_cert, cur_inf, cert_cfg, None, "")
            res["agari_certified_eval"] = cert_summary
            res["agari_certified_delta_pl120"] = float(cert_summary["aivat_arena_pl120"]) - float(
                res["aivat_arena_pl120"]
            )
            res["agari_certified_cert_bottom_win_share"] = float(
                cert_summary["cert_bottom_win_share"]
            )
        return res

    if multi_ckpts and hero_params_override is None:
        multi_results: list[dict[str, Any]] = []
        for idx, ckpt_p in enumerate(multi_ckpts):
            if idx == 0:
                cur_inf = hero_inf
            else:
                ckpt_i_raw_cfg = _resolve_v72_cfg_from_ckpt(
                    ckpt_p,
                    cfg.cand_arch,
                    wire_version=cfg.cand_wire_version,
                )
                ckpt_i_cfg = _apply_rec_loops_override(ckpt_i_raw_cfg, cfg.cand_rec_loops)
                if ckpt_i_cfg != hero_cfg:
                    raise ValueError(
                        f"--cand-ckpts entry {ckpt_p!r} resolved config {ckpt_i_cfg!r} != "
                        f"first checkpoint config {hero_cfg!r}; all --cand-ckpts must share one arch."
                    )
                _, cur_inf = _load_v72_infer_params(
                    ckpt_p,
                    cfg.cand_arch,
                    hero_rkops,
                    dev,
                    wire_version=cfg.cand_wire_version,
                    cfg_override=ckpt_i_raw_cfg,
                    cand_rec_loops=cfg.cand_rec_loops,
                    pack_weights_jit=pack_hero_weights_jit,
                    pack_infer_jit=pack_hero_infer_jit,
                )
            res_i = _eval_single_ckpt(
                ckpt_p,
                cur_inf,
                replay_logger if idx == 0 else None,
                str(cfg.profile_xprof_dir) if idx == 0 else "",
            )
            multi_results.append(res_i)
        summary = dict(multi_results[0])
        summary["multi_ckpt_results"] = multi_results
    else:
        summary = _eval_single_ckpt(
            first_ckpt,
            hero_inf,
            replay_logger,
            str(cfg.profile_xprof_dir),
        )

    if want_ktest_diag and hero_ckpt_cfg.rec_core_len > 0 and hero_params_raw_for_diag is not None:
        diag_payload = _run_ktest_diagnostics(
            hero_params_raw=hero_params_raw_for_diag,
            hero_ckpt_cfg=hero_ckpt_cfg,
            hero_rkops=hero_rkops,
            hero_jit=hero_jit,
            hero_inf=hero_inf,
            opp_adapter=opp_adapter,
            opp_type=opp_type,
            eval_pool=eval_pool,
            buckets=buckets,
            p2_buckets=p2_buckets,
            device=dev,
            is_cpu=is_cpu,
            diag_out_path=str(cfg.ktest_diag_json).strip(),
            eff_cand_wv=eff_cand_wv,
            eff_opp_wv=eff_opp_wv,
        )
        summary["ktest_diag_json"] = str(cfg.ktest_diag_json).strip()
        summary["ktest_diag"] = diag_payload

    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary
