"""Pure-CPU unit tests for Fix #4 Compact 2-Slot League and Stage 2C TPU Forks.

Covers:
1. B_strag=96 zero-clobber in-place scatter math (n_dom=130, n_strag=5 in B_hero=432, B_opp=192)
   and real `_get_rollout_step_strag_scatter_u32_fn` execution.
2. Drain-gated cohort rotation (K <= 2 invariant), P2-NEW-05 restored slot persistence, and online
   zero-cost per-slot 1v3-equiv PL120 telemetry.
3. Adaptive EB-shrunk PL120 PFSP weighting: shrinkage, hard-first ordering, 0.04 anti-forgetting
   floor, tiered 0.65 -> 0.40 anchor relaxation above +25 PL120, and eviction sync.
4. Speed-Fuuro `open_win_bonus` gating (0 overhead when 0.0; open winners only when > 0.0).
5. Stage 2C `vgrp_for_forks` decoupling, `vgrp_min_round=7` `_build_batched_vgrp_rp` filtering,
   `kd_vgrp` guard in `compute_semimdp_gae`, and VR-2 Ch-20 preservation.
6. P1-16 fail-fast ValueError when `fork_stop_at_kyoku=True` without `use_vgrp` or `vgrp_for_forks`.
7. P1-15 routing of `fork_grad_fn` onto replay pass `rp_i == 0` under 1/1 critic + mb=1 + TV.
8. P1-19 `fork_unif_nz` all-tie emission in `privq_fork_pair_loss` and `_check_alerts` gating.
9. R2 `riichi_penalty` zero-sum actor-only advantage shaping (`-p` declarer, `+p/3` others, 0 PrivQ taint).
10. Stage 2C PRISM 4-regime forced bifurcation splits (`_select_prism_bifurcation_slots`, K=2 and K=3).
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_TPU_ROOT = _TESTS_DIR.parent
_SCRIPTS_DIR = _TPU_ROOT / "scripts"
for _p in (str(_TPU_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_tpu_v72 as tmod  # type: ignore[import-not-found]  # noqa: E402
from hydra3_tpu.config import (  # noqa: E402
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.rl_loss import (  # noqa: E402
    H3GrpOracle,
    compute_semimdp_gae,
    compute_vr2_trace_and_gram,
    privq_fork_pair_loss,
)
from hydra3_tpu.safetensors_io import init_model_params  # noqa: E402
from hydra3_tpu.trainer import (  # noqa: E402
    Hydra3TpuTrainer,
    _build_batched_vgrp_rp,
    _select_prism_bifurcation_slots,
    make_initial_train_state,
)


def _tiny_cfgs() -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        preset="tiny",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=True,
        enable_graph_bias=True,
    )
    q_cfg = V72ModelConfig(
        preset="tiny",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=True,
        enable_graph_bias=True,
    )
    return a_cfg, q_cfg


def _make_flat_part_slices(b_maj: int, b_min: int) -> dict[str, tuple[int, int]]:
    """Build exact 1D uint32 layout matching C++ `flat_part_slices(b_maj, b_min)`."""
    off = 0
    out: dict[str, tuple[int, int]] = {}

    def _alloc(name: str, n_words: int) -> None:
        nonlocal off
        out[name] = (off, off + n_words)
        off += n_words

    _alloc("maj_tok_u16", (b_maj * 39 * 128) // 2)
    _alloc("min_tok_u16", (b_min * 39 * 128) // 2)
    _alloc("maj_ev_u32", b_maj * 72)
    _alloc("min_ev_u32", b_min * 72)
    _alloc("maj_desc_bk_i8", (b_maj * 32 * 16) // 4)
    _alloc("min_desc_bk_i8", (b_min * 32 * 16) // 4)
    _alloc("meta_i32", 2 * b_maj + 2 * b_min)
    out["total_words"] = (0, off)
    return out


class _MockPool:
    """Lightweight deterministic mock pool for fast CPU trainer unit tests."""

    def __init__(
        self,
        num_cohorts: int,
        bc: int,
        *,
        term_steps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None = None,
        open_win_steps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]
        | None = None,
        riichi_steps: dict[tuple[int, int], np.ndarray] | None = None,
        next_actor_seat: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> None:
        self.num_cohorts = num_cohorts
        self.batch_per_cohort = bc
        self._term_steps = term_steps or {}
        self._open_win_steps = open_win_steps or {}
        self._riichi_steps = riichi_steps or {}
        self._next_actor_seat = next_actor_seat or {}
        self._step_cnt = [0] * num_cohorts
        self._bufs = [self._make_views(bc, c) for c in range(num_cohorts)]
        self._fork_snaps: dict[int, int] = {}

    @staticmethod
    def _make_views(bc: int, cohort_idx: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(100 + cohort_idx)
        desc_bk = np.zeros((bc, 32, 16), dtype=np.int8)
        desc_bk[:, 0, 1] = 1
        desc_bk[:, 1, 1] = 2
        desc_bk[:, 2, 1] = 3
        aids_bk = np.tile(np.arange(32, dtype=np.int32)[None, :], (bc, 1))
        return {
            "tok_pub_pad128_u16": np.zeros((bc, 39, 128), dtype=np.uint16),
            "tok_pub_u16": np.zeros((bc, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
            "priv_extra_u16": np.zeros((bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
            "events_u32": np.zeros((bc, 72), dtype=np.uint32),
            "event_lens": np.zeros((bc,), dtype=np.int32),
            "desc_bk": desc_bk,
            "cand_action_id_bk": aids_bk,
            "cand_offsets": np.arange(bc, dtype=np.int32) * 32,
            "cand_action_id": aids_bk.reshape(-1),
            "legal_counts": np.full((bc,), 3, dtype=np.int32),
            "b1_cd1_u8": np.zeros((bc, 4, 37), dtype=np.uint8),
            "b2_wait_u64": np.zeros((bc, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((bc, 3), dtype=np.uint64),
            "actor_seat": rng.integers(0, 4, size=(bc,), dtype=np.int32),
            "term_done": np.zeros((bc,), dtype=np.uint8),
            "kyoku_done": np.zeros((bc,), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int32)[None, :], (bc, 1)),
            "ds4_pts": np.zeros((bc, 4), dtype=np.float32),
            "scores4": np.full((bc, 4), 250, dtype=np.int32),
            "round_key": np.zeros((bc,), dtype=np.int32),
            "kyotaku": np.zeros((bc,), dtype=np.int32),
            "init_dealer": np.zeros((bc,), dtype=np.int32),
            "kyoku_open_mask": np.zeros((bc,), dtype=np.uint8),
            "step_call_opp": np.zeros((bc,), dtype=np.uint8),
            "step_call_chosen": np.zeros((bc,), dtype=np.uint8),
            "step_riichi_opp": np.zeros((bc,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((bc,), dtype=np.uint8),
            "step_win_legal": np.zeros((bc,), dtype=np.uint8),
            "step_win_chosen": np.zeros((bc,), dtype=np.uint8),
            "step_ron": np.zeros((bc,), dtype=np.uint8),
            "step_tsumo": np.zeros((bc,), dtype=np.uint8),
        }

    def views(self, cohort: int) -> dict[str, np.ndarray]:
        return self._bufs[cohort]

    def step_and_encode(
        self,
        cohort: int,
        actions: np.ndarray,
        auto_reset: bool = True,
        reset_if_term: bool = True,
        **kwargs: Any,
    ) -> None:
        del actions, auto_reset, reset_if_term, kwargs
        t_cur = self._step_cnt[cohort]
        self._step_cnt[cohort] = t_cur + 1
        v = self._bufs[cohort]
        v["term_done"].fill(0)
        v["kyoku_done"].fill(0)
        v["ds4_pts"].fill(0.0)
        v["kyoku_open_mask"].fill(0)
        v["step_win_chosen"].fill(0)
        v["step_riichi_ch"].fill(0)
        if (cohort, t_cur) in self._term_steps:
            td, rk4 = self._term_steps[(cohort, t_cur)]
            v["term_done"][:] = td.astype(np.uint8)
            v["kyoku_done"][:] = td.astype(np.uint8)
            v["term_rank4"][:] = rk4.astype(np.int32)
        if (cohort, t_cur) in self._open_win_steps:
            om, wch, ds4 = self._open_win_steps[(cohort, t_cur)]
            v["kyoku_open_mask"][:] = om.astype(np.uint8)
            v["step_win_chosen"][:] = wch.astype(np.uint8)
            v["ds4_pts"][:] = ds4.astype(np.float32)
            v["kyoku_done"][:] = np.maximum(v["kyoku_done"], (wch > 0).astype(np.uint8))
        if (cohort, t_cur) in self._riichi_steps:
            v["step_riichi_ch"][:] = self._riichi_steps[(cohort, t_cur)].astype(np.uint8)
        if (cohort, t_cur) in self._next_actor_seat:
            v["actor_seat"][:] = self._next_actor_seat[(cohort, t_cur)].astype(np.int32)

    def save_fork_snaps(self, cohort: int, sel: np.ndarray, dst_off: int) -> None:
        del cohort
        for i in range(int(sel.size)):
            self._fork_snaps[dst_off + i] = int(sel[i])

    def load_fork_snaps(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def materialize_crn_forks(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def encode_priv_only(self, cohort: int) -> None:
        del cohort


__all__ = [
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "_SCRIPTS_DIR",
    "_TESTS_DIR",
    "_TPU_ROOT",
    "Any",
    "H3GrpOracle",
    "Hydra3TpuTrainer",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_MockPool",
    "_build_batched_vgrp_rp",
    "_make_flat_part_slices",
    "_select_prism_bifurcation_slots",
    "_tiny_cfgs",
    "annotations",
    "compute_semimdp_gae",
    "compute_vr2_trace_and_gram",
    "init_model_params",
    "jax",
    "jnp",
    "make_initial_train_state",
    "np",
    "os",
    "payoff_vector",
    "privq_fork_pair_loss",
    "sys",
    "tmod",
]
