from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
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

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PUBLIC_WIRE_WIDTH,
    SCORE_UNIT_PTS,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing, _FastSerialWorker, _SlotFuture
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _accumulate_hero_kyoku_outcomes,
    _block_if_not_ready,
    _put_one,
    _put_tuple,
    make_initial_train_state,
)
from tests.test_wave52_sol_parity import _StampedFlatRawKPool


def _fast_cfgs(*, wire_version: int = 7) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode="edit_scorer",
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode="edit_scorer",
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    return a_cfg, q_cfg


def _reset_trainer_rng_counters(tr: Hydra3TpuTrainer, c_cnt: int) -> None:
    tr._seat_hero_mask = None
    tr._seat_opp_slot = None
    tr._league_rng = np.random.default_rng(tr.seed + 31337)
    tr._league_was_active = False
    tr._cohort_palette = [(0, 0, 0) for _ in range(c_cnt)]
    tr._cohort_cur_opp_slot = [0] * c_cnt
    tr.actor_opt_steps = 0
    tr.critic_opt_steps = 0
    tr.tv_opt_steps = 0
    tr.total_decisions = 0
    tr.hanchans_total = 0
    tr.kyokus_total = 0


class _Legacy2BarrierProxy:
    """Thin proxy hiding ONLY Wave-57A `step_encode_and_pack_flat_split` for exact 1b vs 2b parity."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name == "step_encode_and_pack_flat_split":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _prep_south4_pool(
    pool: Any,
    *,
    num_cohorts: int,
    batch_per_cohort: int,
    seed_base: int,
    warmup_steps: int,
) -> None:
    """Reset every cohort into South-4 with a >=30k leader and advance so term_done>0 fires fast."""
    bc = batch_per_cohort
    round_idx = np.full((bc,), 7, dtype=np.int32)
    honba = np.zeros((bc,), dtype=np.int32)
    riichi_sticks = np.zeros((bc,), dtype=np.int32)
    scores_4 = np.tile(np.array([[360, 260, 200, 180]], dtype=np.int32), (bc, 1))
    init_dealer = np.zeros((bc,), dtype=np.int32)
    bc_ar = np.arange(bc, dtype=np.int32)
    for c in range(num_cohorts):
        seeds = (np.arange(bc, dtype=np.uint64) + np.uint64(seed_base + c * 100003)) | np.uint64(1)
        pool.reset_cohort_from_kyoku_specs(
            c,
            round_idx,
            honba,
            riichi_sticks,
            scores_4,
            init_dealer,
            seeds,
            encode_priv=True,
            skip_compact=True,
            scores_in_pts=False,
        )
    for step_i in range(warmup_steps):
        for c in range(num_cohorts):
            v = pool.views(c)
            lc = np.maximum(np.asarray(v["legal_counts"], dtype=np.int32), 1)
            ch = ((bc_ar + step_i) % lc).astype(np.int32)
            act = np.asarray(v["cand_action_id_bk"][bc_ar, ch], dtype=np.int32)
            pool.step_and_encode(c, act, True, True, skip_compact=True)


def _assert_tv_rings_bit_exact(
    r_fast: TerminalVerifiedRing,
    r_ref: TerminalVerifiedRing,
    *,
    tag: str,
) -> None:
    assert r_fast.v_fill == r_ref.v_fill, f"[{tag}] v_fill {r_fast.v_fill} != {r_ref.v_fill}"
    assert r_fast.v_ptr == r_ref.v_ptr, f"[{tag}] v_ptr {r_fast.v_ptr} != {r_ref.v_ptr}"
    assert r_fast.v_committed_total == r_ref.v_committed_total, (
        f"[{tag}] v_committed_total {r_fast.v_committed_total} != {r_ref.v_committed_total}"
    )
    assert r_fast.u_fill == r_ref.u_fill, f"[{tag}] u_fill {r_fast.u_fill} != {r_ref.u_fill}"
    assert r_fast.u_ptr == r_ref.u_ptr, f"[{tag}] u_ptr {r_fast.u_ptr} != {r_ref.u_ptr}"
    assert r_fast.u_committed_total == r_ref.u_committed_total, (
        f"[{tag}] u_committed_total {r_fast.u_committed_total} != {r_ref.u_committed_total}"
    )
    assert r_fast.verified_total == r_ref.verified_total
    pairs: list[tuple[str, np.ndarray | None, np.ndarray | None]] = [
        ("v_tok_pub", r_fast.v_tok_pub, r_ref.v_tok_pub),
        ("v_priv_ex", r_fast.v_priv_ex, r_ref.v_priv_ex),
        ("v_events", r_fast.v_events, r_ref.v_events),
        ("v_ev_lens", r_fast.v_ev_lens, r_ref.v_ev_lens),
        ("v_ch_desc", r_fast.v_ch_desc, r_ref.v_ch_desc),
        ("v_ret", r_fast.v_ret, r_ref.v_ret),
        ("v_rk4", r_fast.v_rk4, r_ref.v_rk4),
        ("v_tok_ext", r_fast.v_tok_ext, r_ref.v_tok_ext),
        ("v_ch_cf", r_fast.v_ch_cf, r_ref.v_ch_cf),
        ("v_u4_act", r_fast.v_u4_act, r_ref.v_u4_act),
        ("u_tok_pub", r_fast.u_tok_pub, r_ref.u_tok_pub),
        ("u_priv_ex", r_fast.u_priv_ex, r_ref.u_priv_ex),
        ("u_events", r_fast.u_events, r_ref.u_events),
        ("u_ev_lens", r_fast.u_ev_lens, r_ref.u_ev_lens),
        ("u_ch_desc", r_fast.u_ch_desc, r_ref.u_ch_desc),
        ("u_ret", r_fast.u_ret, r_ref.u_ret),
        ("u_rk4", r_fast.u_rk4, r_ref.u_rk4),
        ("u_tok_ext", r_fast.u_tok_ext, r_ref.u_tok_ext),
        ("u_ch_cf", r_fast.u_ch_cf, r_ref.u_ch_cf),
        ("u_u4_act", r_fast.u_u4_act, r_ref.u_u4_act),
    ]
    for name, a, b in pairs:
        if a is None or b is None:
            assert a is None and b is None, f"[{tag}] {name} None mismatch"
            continue
        assert np.array_equal(a, b), f"[{tag}] {name} bitwise mismatch"


__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "SCORE_UNIT_PTS",
    "Any",
    "Hydra3TpuTrainer",
    "TerminalVerifiedRing",
    "ThreadPoolExecutor",
    "V72ModelConfig",
    "V72RlConfig",
    "_FastSerialWorker",
    "_Legacy2BarrierProxy",
    "_SlotFuture",
    "_StampedFlatRawKPool",
    "_accumulate_hero_kyoku_outcomes",
    "_assert_tv_rings_bit_exact",
    "_block_if_not_ready",
    "_fast_cfgs",
    "_prep_south4_pool",
    "_put_one",
    "_put_tuple",
    "_reset_trainer_rng_counters",
    "init_model_params",
    "jax",
    "jnp",
    "make_initial_train_state",
    "np",
    "os",
    "time",
]
