"""Canonical TPU external evaluator configuration, constants, and record types."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from hydra3_tpu.config import (
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    KernelBackend,
)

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
