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


def test_strag_scatter_zero_clobber_math() -> None:
    """Verify B_strag=96 zero-clobber scatter math with n_dom=130, n_strag=5 in B_hero=432, B_opp=192."""
    B_hero, B_opp, B_strag = 432, 192, 96
    total_cap = B_hero + B_opp  # 624
    n_dom = 130
    n_strag = 5
    write_off = B_hero + n_dom  # 562; note 562 + 96 = 658 > 624!

    # 1. Pure scatter math check (proves zero overwrite of live s_dom rows [528..561])
    both_ch_init = jnp.arange(total_cap, dtype=jnp.int32) + jnp.int32(1000)
    both_lp_init = jnp.broadcast_to(
        jnp.arange(total_cap, dtype=jnp.float32)[:, None], (total_cap, 32)
    )
    s_ch_in = jnp.arange(B_strag, dtype=jnp.int32) + jnp.int32(9000)
    s_lp_in = jnp.full((B_strag, 32), -7.5, dtype=jnp.float32)

    ar_s = jnp.arange(B_strag, dtype=jnp.int32)
    dst = jnp.where(ar_s < jnp.int32(n_strag), jnp.int32(write_off) + ar_s, jnp.int32(total_cap))
    both_ch_out = both_ch_init.at[dst].set(s_ch_in, mode="drop")
    both_lp_out = both_lp_init.at[dst, :].set(s_lp_in, mode="drop")

    assert np.array_equal(np.asarray(both_ch_out[:B_hero]), np.asarray(both_ch_init[:B_hero]))
    assert np.array_equal(
        np.asarray(both_ch_out[B_hero:write_off]), np.asarray(both_ch_init[B_hero:write_off])
    )
    assert np.array_equal(
        np.asarray(both_ch_out[write_off : write_off + n_strag]), np.asarray(s_ch_in[:n_strag])
    )
    assert np.array_equal(
        np.asarray(both_ch_out[write_off + n_strag :]),
        np.asarray(both_ch_init[write_off + n_strag :]),
    )
    assert np.array_equal(
        np.asarray(both_lp_out[B_hero:write_off]), np.asarray(both_lp_init[B_hero:write_off])
    )
    assert np.allclose(np.asarray(both_lp_out[write_off : write_off + n_strag]), -7.5)
    assert np.array_equal(
        np.asarray(both_lp_out[write_off + n_strag :]),
        np.asarray(both_lp_init[write_off + n_strag :]),
    )

    # 2. Real trainer `_get_rollout_step_strag_scatter_u32_fn` JIT check with donated buffers
    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        frozen_league_frac=0.25,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=42, auto_warmup_compile=False)
    try:
        tr._b_hero = B_hero
        tr._b_opp = B_opp
        slices = _make_flat_part_slices(B_strag, 0)
        strag_fn = tr._get_rollout_step_strag_scatter_u32_fn(B_strag, slices)

        flat_u32 = np.zeros((slices["total_words"][1],), dtype=np.uint32)
        s_md = slices["maj_desc_bk_i8"][0]
        desc_buf = (
            flat_u32[s_md : s_md + (B_strag * 32 * 16) // 4].view(np.int8).reshape(B_strag, 32, 16)
        )
        desc_buf[:, 0, 1] = 1
        desc_buf[:, 1, 1] = 2
        desc_buf[:, 2, 1] = 3
        s_meta = slices["meta_i32"][0]
        meta_i32 = flat_u32[s_meta : s_meta + 2 * B_strag].view(np.int32)
        meta_i32[B_strag : B_strag + n_strag] = 3
        meta_i32[B_strag + n_strag : 2 * B_strag] = 1

        opp_p = init_model_params(a_cfg, seed=7)
        opp_inf = tr._with_actor_infer(opp_p)
        ch_in = jnp.array(both_ch_init, copy=True)
        lp_in = jnp.array(both_lp_init, copy=True)
        _, ch_res, lp_res = strag_fn(
            opp_inf,
            jnp.asarray(flat_u32),
            ch_in,
            lp_in,
            jnp.int32(write_off),
            jnp.int32(n_strag),
            jax.random.key(123),
            jnp.float32(1.0),
        )
        ch_np = np.asarray(ch_res)
        lp_np = np.asarray(lp_res)
        assert np.array_equal(ch_np[:write_off], np.asarray(both_ch_init[:write_off]))
        assert np.array_equal(
            ch_np[write_off + n_strag :], np.asarray(both_ch_init[write_off + n_strag :])
        )
        assert np.all(
            (ch_np[write_off : write_off + n_strag] >= 0)
            & (ch_np[write_off : write_off + n_strag] < 3)
        )
        assert np.array_equal(lp_np[:write_off], np.asarray(both_lp_init[:write_off]))
        assert np.allclose(
            np.sum(np.exp(lp_np[write_off : write_off + n_strag, :3]), axis=-1), 1.0, atol=1e-5
        )
    finally:
        tr.close()

    # 3. Verify compact `_b_strag` formula at production Bc=512 (both 0.25 and 0.375 league frac)
    rl_512 = V72RlConfig(
        gens=4,
        batch_per_cohort=512,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        frozen_league_frac=0.25,
    )
    tr_512 = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_512, pack_steps=2, seed=43, auto_warmup_compile=False
    )
    try:
        expected_strag = max(96, (((tr_512._b_opp // 2) + 23) // 24) * 24)
        assert tr_512._b_strag == expected_strag == 96
    finally:
        tr_512.close()


def test_drain_gated_rotation_p2_new_05_and_pl120_telemetry() -> None:
    """Verify Bucket-2 [Bc,4] palette persistence, T-L6 non-blocking rotation, T-L5 eviction, and per-seat PL120."""
    assert V72RlConfig().league_rotate_gens == 64 or V72RlConfig().league_rotate_gens == 24
    assert V72RlConfig().league_pfsp_mode == "adaptive"

    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=32,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        frozen_league_frac=0.25,
        league_rotate_gens=4,
        league_mixed_table_frac=0.0,
        league_deficit_draw_prob=0.0,
        kl_ema_beta=0.0,
    )
    tr1 = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=55, auto_warmup_compile=False)
    tr2 = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=56, auto_warmup_compile=False)
    try:
        tr1._cohort_palette = [(2, 2, 2), (3, 3, 3)]
        tr1._cohort_cur_opp_slot = [2, 3]
        tr1._cohort_last_rot_gen = [10, 12]
        exported = tr1.export_trainer_state()
        assert exported["cohort_cur_opp_slot"] == [2, 3]
        assert exported["cohort_palette"] == [[2, 2, 2], [3, 3, 3]]
        assert exported["cohort_last_rot_gen"] == [10, 12]

        tr2.restore_trainer_state(exported)
        assert tr2._cohort_slot_restored is True
        tr2._ensure_persistent_league_state(4)
        assert tr2._cohort_cur_opp_slot == [2, 3], "P2-NEW-05: restored slots overwritten!"
        assert tr2._seat_opp_slot is not None and tr2._seat_hero_mask is not None
        assert bool(np.all(tr2._seat_opp_slot[0][~tr2._seat_hero_mask[0]] == 2))
        assert bool(np.all(tr2._seat_opp_slot[1][~tr2._seat_hero_mask[1]] == 3))

        # Inject 1 undrained straggler table (slot 1) in cohort 0; T-L6 MUST still rotate cleanly!
        # Set exact [Bc, 4] seat_opp_slot rows on cohort 0 to test 1v3, 3v1, 2v2, and 4-self PL120 math
        sos0 = np.full((8, 4), -1, dtype=np.int32)
        sos0[0] = [-1, 1, 1, 1]  # straggler from prior slot 1
        sos0[1] = [-1, 2, 2, 2]  # 1v3: hero at seat 0
        sos0[2] = [-1, -1, -1, 2]  # 3v1: opp at seat 3
        sos0[3] = [-1, -1, 2, 2]  # 2v2: heroes at seats 0, 1
        sos0[4] = [-1, -1, -1, -1]  # 4-self: must be excluded
        tr2._seat_opp_slot[0] = sos0
        tr2._seat_hero_mask[0] = sos0 < 0

        td0 = np.zeros((8,), dtype=np.uint8)
        td0[[1, 2, 3, 4]] = 1
        rk4 = np.tile(np.array([0, 1, 2, 3], dtype=np.int32)[None, :], (8, 1))
        # Lane 1 (1v3, slot 2): hero seat 0 finishes 1st (+90) -> diff_pl120 = +90.0
        rk4[1] = [0, 1, 2, 3]
        # Lane 2 (3v1, slot 2): opp seat 3 finishes 4th (-130) -> diff_pl120 = +130.0
        rk4[2] = [0, 1, 2, 3]
        # Lane 3 (2v2, slot 2): heroes seats 0,1 finish 1st,2nd (+90,+50) -> 0.75*(70-(-70)) = +105.0
        rk4[3] = [0, 1, 2, 3]
        # Lane 4 (4-self): ignored
        rk4[4] = [3, 2, 1, 0]

        pool = _MockPool(2, 8, term_steps={(0, 0): (td0, rk4)})
        ap = init_model_params(a_cfg, seed=1)
        qp = init_model_params(q_cfg, seed=2)
        opps = [init_model_params(a_cfg, seed=10 + i) for i in range(4)]
        state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=3)

        state, _ = tr2.run_generation(
            state,
            pool,
            gen=20,
            league_pool=opps,
            league_opp_weights=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        )
        # T-L6: BOTH cohort 0 (despite live straggler at lane 0) and cohort 1 rotate at gen 20!
        assert tr2._cohort_cur_opp_slot[0] == 0
        assert tr2._cohort_last_rot_gen[0] == 20
        assert tr2._cohort_cur_opp_slot[1] == 0
        assert tr2._cohort_last_rot_gen[1] == 20
        # Verify exact online 1v3-equiv per-seat PL120 accumulation for slot 2 (90 + 130 + 105 = 325 over 3.0 games)
        assert 2 in tr2.last_league_slot_stats
        s2_sum, s2_cnt = tr2.last_league_slot_stats[2]
        assert abs(float(s2_cnt) - 3.0) < 1e-6, (
            f"Expected 3.0 mixed games for slot 2 (4-self excluded), got {s2_cnt}"
        )
        assert abs(s2_sum - 325.0) < 1e-6, f"Expected 325.0 PL120 sum, got {s2_sum}"

        # T-L5: evicting live straggler slot 1 preserves it under sentinel <= -2 instead of remapping!
        tr2.on_league_evict(1, 3, evicted_params=opps[1])
        assert int(tr2._seat_opp_slot[0][0, 1]) <= -2
        assert int(tr2._seat_opp_slot[0][0, 1]) in tr2._evicted_straggler_pool
    finally:
        tr1.close()
        tr2.close()


def test_adaptive_pfsp_shrinkage_floor_relaxation_and_eviction() -> None:
    """Verify SHOR-PSRO EB shrinkage, hard-first ordering, 0.04/0.02 floors, 0.65->0.40 relaxation, and 4D eviction."""
    # 1. Unseen slots (games=0) => pl_hat=0 => equal weights within each tier
    w_init = tmod._compute_pfsp_weights(
        5,
        anchor_weight=0.65,
        has_anchor=True,
        n_anchors=3,
        slot_pl_sum=[0.0] * 5,
        slot_games=[0.0] * 5,
        mode="adaptive",
    )
    assert abs(float(np.sum(w_init)) - 1.0) < 1e-12
    assert abs(float(np.sum(w_init[:3])) - 0.65) < 1e-9
    assert np.allclose(w_init[:3], 0.65 / 3.0, atol=1e-9)
    assert np.allclose(w_init[3:], 0.35 / 2.0, atol=1e-9)

    # 2. EB shrinkage: small N (50 games at +40) shrinks more than large N (2000 games at +40)
    w_eb = tmod._compute_pfsp_weights(
        2,
        anchor_weight=0.65,
        has_anchor=False,
        n_anchors=0,
        slot_pl_sum=[50 * 40.0, 2000 * 40.0],
        slot_games=[50.0, 2000.0],
        mode="adaptive",
    )
    assert w_eb[0] > w_eb[1], f"EB shrinkage failed: {w_eb}"

    # 3. Hard-first ordering + pinned anchor floor (0.04) + dominance-gated dynamic pruning (0.0 on +150 farm-bot)
    w_hard = tmod._compute_pfsp_weights(
        6,
        anchor_weight=0.65,
        has_anchor=True,
        n_anchors=3,
        slot_pl_sum=[-40 * 1000.0, 0.0, 150 * 1000.0, -20 * 1000.0, 0.0, 150 * 1000.0],
        slot_games=[1000.0] * 6,
        mode="adaptive",
    )
    assert abs(float(np.sum(w_hard)) - 1.0) < 1e-12
    assert abs(float(np.sum(w_hard[:3])) - 0.65) < 1e-9
    assert w_hard[0] > w_hard[1] > w_hard[2] >= 0.04 - 1e-9
    assert w_hard[3] > w_hard[4] > w_hard[5] == 0.0

    # 4. Tiered anchor mass linear auto-relaxation: 0.65 -> 0.40 when min(pl_hat[:k_anc]) > 25.0
    g_big = 100000.0
    w_mid = tmod._compute_pfsp_weights(
        5,
        anchor_weight=0.65,
        has_anchor=True,
        n_anchors=3,
        slot_pl_sum=[37.5 * (g_big + 50.0), 60.0 * g_big, 80.0 * g_big, 0.0, 0.0],
        slot_games=[g_big, g_big, g_big, 100.0, 100.0],
        mode="adaptive",
    )
    assert abs(float(np.sum(w_mid[:3])) - 0.525) < 1e-3, f"Expected ~0.525, got {np.sum(w_mid[:3])}"

    w_hi = tmod._compute_pfsp_weights(
        5,
        anchor_weight=0.65,
        has_anchor=True,
        n_anchors=3,
        slot_pl_sum=[70.0 * g_big, 80.0 * g_big, 90.0 * g_big, 0.0, 0.0],
        slot_games=[g_big, g_big, g_big, 100.0, 100.0],
        mode="adaptive",
    )
    assert abs(float(np.sum(w_hi[:3])) - 0.40) < 1e-9, f"Expected 0.40, got {np.sum(w_hi[:3])}"
    assert np.all(w_hi[:3] >= 0.04 - 1e-9) and np.all(w_hi[3:] >= 0.02 - 1e-9)

    # 5. Update window cap + eviction sync + 4D style nearest-neighbor eviction
    pl_sum = [100.0, 200.0, 300.0, 400.0]
    eff_n = [10.0, 20.0, 30.0, 40.0]
    games: list[float] = [10.0, 20.0, 30.0, 40.0]
    target_g = [10.0, 20.0, 30.0, 40.0]
    style4 = [
        [0.38, 0.14, 0.01, 0.14],  # pinned anchor 0 (Kagashi)
        [0.24, 0.22, 0.02, 0.13],  # dynamic 1 (clone of newest!)
        [0.20, 0.18, 0.12, 0.10],  # dynamic 2 (unique Dama style)
        [0.241, 0.221, 0.020, 0.130],  # newest slot 3 (excluded from eviction)
    ]
    assert tmod._select_4d_style_evict_idx(style4, n_pinned_anchors=1) == 1
    tmod._update_league_slot_stats(pl_sum, eff_n, games, {1: (9000.0, 900.0)}, max_eff_n=600.0)
    assert abs(eff_n[1] - 600.0) < 1e-9
    assert abs(games[1] - 920.0) < 1e-9
    assert abs(pl_sum[1] / eff_n[1] - (9200.0 / 920.0)) < 1e-9
    tmod._evict_league_slot_stats(pl_sum, eff_n, games, 1, target_g, style4)
    assert len(pl_sum) == len(eff_n) == len(games) == len(target_g) == len(style4) == 3
    assert games == [10.0, 30.0, 40.0]


def test_open_win_bonus_gating() -> None:
    """Verify open_win_bonus=0.0 has 0 effect and >0.0 rewards ONLY open winning seats."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_off = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        open_win_bonus=0.0,
    )
    rl_on = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        open_win_bonus=0.08,
    )
    tr_off = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_off, pack_steps=2, seed=71, auto_warmup_compile=False
    )
    tr_on = Hydra3TpuTrainer(a_cfg, q_cfg, rl_on, pack_steps=2, seed=71, auto_warmup_compile=False)
    try:
        ap = init_model_params(a_cfg, seed=11)
        qp = init_model_params(q_cfg, seed=12)
        st_off = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=13)
        st_on = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=13)

        # 4 lanes at step 0:
        # lane 0: open seat 0 wins (ds4[0]=+80, wch=1) -> +0.08 bonus!
        # lane 1: closed seat 0 wins (om=0, ds4[0]=+80, wch=1) -> 0.0 bonus
        # lane 2: open seat 0 loses (om=1, ds4[0]=-80, wch=1) -> 0.0 bonus
        # lane 3: open seat 0 draw tenpai payment (om=1, ds4[0]=+15, wch=0) -> 0.0 bonus
        om = np.array([0b0001, 0b0000, 0b0001, 0b0001], dtype=np.uint8)
        wch = np.array([1, 1, 1, 0], dtype=np.uint8)
        ds4 = np.array(
            [
                [80.0, -80.0, 0.0, 0.0],
                [80.0, -80.0, 0.0, 0.0],
                [-80.0, 80.0, 0.0, 0.0],
                [15.0, -15.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        # Pin actor_seat = 0 on all lanes so seat 0's return reflects exact step-0 reward!
        pool_off = _MockPool(1, 4, open_win_steps={(0, 0): (om, wch, ds4)})
        pool_on = _MockPool(1, 4, open_win_steps={(0, 0): (om, wch, ds4)})
        pool_off.views(0)["actor_seat"][:] = 0
        pool_on.views(0)["actor_seat"][:] = 0

        # P1-03: open_win_bonus is zero-sum (+b winner, -b/3 others) on Actor GAE advantage ONLY;
        # PrivQ placement targets (`out[6].returns`) remain 100% untainted (diff == 0.0).
        captured_ret: dict[str, np.ndarray] = {}
        captured_adv: dict[str, np.ndarray] = {}
        orig_sweep_off = tr_off._sweep_and_gae_no_ema
        orig_sweep_on = tr_on._sweep_and_gae_no_ema

        def _wrap(tag: str, fn: Any):
            def _wrapped(*args: Any, **kwargs: Any):
                out = fn(*args, **kwargs)
                outcomes_arg = args[6]
                if tag == "off":
                    assert outcomes_arg.open_win4 is None, "Expected open_win4=None when bonus=0.0!"
                else:
                    assert outcomes_arg.open_win4 is not None
                    ow = np.asarray(outcomes_arg.open_win4)
                    expected_t0 = np.zeros((4, 4), dtype=np.bool_)
                    expected_t0[0, 0] = True
                    assert np.array_equal(ow[0], expected_t0), f"Bad open_win4 mask: {ow[0]}"
                captured_ret[tag] = np.asarray(out[6].returns).reshape(2, 4).copy()
                captured_adv[tag] = np.asarray(out[2]).reshape(2, 4).copy()
                return out

            return _wrapped

        tr_off._sweep_and_gae_no_ema = _wrap("off", orig_sweep_off)
        tr_on._sweep_and_gae_no_ema = _wrap("on", orig_sweep_on)
        tr_off.run_generation(st_off, pool_off, gen=1)
        tr_on.run_generation(st_on, pool_on, gen=1)

        ret_diff = captured_ret["on"][0] - captured_ret["off"][0]
        assert np.allclose(ret_diff, 0.0, atol=1e-6), (
            f"P1-03: PrivQ returns must stay pure placement, got {ret_diff}"
        )
        adv_diff = captured_adv["on"][0] - captured_adv["off"][0]
        assert abs(float(adv_diff[0]) - 0.08) < 1e-5, (
            f"Expected +0.08 zero-sum actor advantage on open-win lane 0, got {adv_diff}"
        )
        assert np.allclose(adv_diff[1:], 0.0, atol=1e-6), (
            f"Expected 0.0 on non-open-win lanes: {adv_diff}"
        )
    finally:
        tr_off.close()
        tr_on.close()


def test_vgrp_for_forks_and_min_round_ch20_preservation() -> None:
    """Verify vgrp_for_forks decoupling, vgrp_min_round=7 filtering, kd_vgrp, and Ch-20 preservation."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_fk = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        use_vgrp=False,
        vgrp_for_forks=True,
        fork_stop_at_kyoku=True,
        vgrp_min_round=7,
    )
    tr_fk = Hydra3TpuTrainer(a_cfg, q_cfg, rl_fk, pack_steps=2, seed=81, auto_warmup_compile=False)
    try:
        assert tr_fk._vgrp_oracle is not None, "P0-05: vgrp_for_forks must load H3GrpOracle!"
    finally:
        tr_fk.close()

    # 1. `_build_batched_vgrp_rp` respects `min_round=7` (East-1..South-3 zeroed, South-4 populated)
    oracle = H3GrpOracle(None)
    sc_pts = np.array(
        [[35000.0, 25000.0, 22000.0, 18000.0], [31000.0, 27000.0, 23000.0, 19000.0]],
        dtype=np.float32,
    )
    rk_v = np.array([(3 << 8) | 0, (7 << 8) | 1], dtype=np.int32)  # East-4 (3) vs South-4 (7)
    kyo_v = np.zeros((2,), dtype=np.int32)
    idlr_v = np.zeros((2,), dtype=np.int32)
    k_idx = np.array([0, 1], dtype=np.int32)
    vgrp_req = [[(1, k_idx, sc_pts, rk_v, kyo_v, idlr_v)]]

    rp_min7 = _build_batched_vgrp_rp(oracle, vgrp_req, 1, 3, 2, min_round=7)
    assert float(np.sum(rp_min7[1, 0])) == 0.0, "round=3 (<7) must stay zeroed!"
    assert abs(float(np.sum(rp_min7[1, 1])) - 4.0) < 1e-5, (
        "round=7 (>=7) must be doubly-stochastic!"
    )

    # 2. `compute_semimdp_gae` with `kd_vgrp` never overwrites round<7 rows with 0.0
    T_g, B_g = 3, 2
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    actor_seat = jnp.zeros((T_g, B_g), dtype=jnp.int32)
    rewards4 = jnp.zeros((T_g, B_g, 4), dtype=jnp.float32)
    ds4_pts = jnp.zeros((T_g, B_g, 4), dtype=jnp.float32)
    term_done = jnp.zeros((T_g, B_g), dtype=jnp.bool_)
    kyoku_done = jnp.array([[False, False], [True, True], [False, False]], dtype=jnp.bool_)
    term_rk4 = jnp.zeros((T_g, B_g, 4), dtype=jnp.int32)
    v_exp = jnp.full((T_g, B_g), 0.1, dtype=jnp.float32)
    q_ch = jnp.full((T_g, B_g), 0.15, dtype=jnp.float32)
    boot_rp = jnp.broadcast_to(
        jnp.array(
            [
                [0.6, 0.2, 0.1, 0.1],
                [0.2, 0.5, 0.2, 0.1],
                [0.1, 0.2, 0.5, 0.2],
                [0.1, 0.1, 0.2, 0.6],
            ],
            dtype=jnp.float32,
        )[None, :, :],
        (B_g, 4, 4),
    )

    gae_no_vgrp = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rk4,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        kyoku_vgrp_rp_abs=None,
        vgrp_blend=1.0,
    )
    gae_min7 = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rk4,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        kyoku_vgrp_rp_abs=jnp.asarray(rp_min7),
        vgrp_blend=1.0,
    )
    # Lane 0 (round=3 < 7 => vgrp_rp zeroed): MUST match no-VGRP bit-exact!
    assert np.allclose(
        np.asarray(gae_min7.returns[:, 0]), np.asarray(gae_no_vgrp.returns[:, 0]), atol=1e-6
    )
    assert np.allclose(
        np.asarray(gae_min7.rank4_soft_tgt[:, 0]),
        np.asarray(gae_no_vgrp.rank4_soft_tgt[:, 0]),
        atol=1e-6,
    )
    # Lane 1 (round=7 >= 7 => vgrp_rp active): step 0/1 rank4_soft_tgt replaced by vgrp_rp!
    assert np.allclose(np.asarray(gae_min7.rank4_soft_tgt[1, 1]), rp_min7[1, 1], atol=1e-6)

    # 3. `compute_vr2_trace_and_gram` preserves VR-2 Ch-20 on round<7 and truncates on round>=7!
    delta_ch = jnp.zeros((T_g, B_g, 4, 21), dtype=jnp.float32)
    delta_ch = delta_ch.at[1, :, 0, 20].set(0.5)
    w_lag = jnp.zeros((21,), dtype=jnp.float32).at[20].set(1.0)
    hero_tb = jnp.ones((T_g, B_g), dtype=jnp.bool_)
    lc_tb = jnp.full((T_g, B_g), 2, dtype=jnp.int32)
    desc_bk_tb = jnp.zeros((T_g, B_g, 32, 16), dtype=jnp.int8)
    old_lp_tb = jnp.full((T_g, B_g, 32), -1e30, dtype=jnp.float32).at[:, :, :2].set(np.log(0.5))
    q_priv_tb = jnp.zeros((T_g, B_g, 32), dtype=jnp.float32)
    ch_local_tb = jnp.zeros((T_g, B_g), dtype=jnp.int32)
    adv_raw = jnp.zeros((T_g, B_g), dtype=jnp.float32)

    adv_no_vgrp, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=actor_seat,
        term_done_tb=term_done,
        kyoku_done_tb=kyoku_done,
        delta_ch_tb=delta_ch,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_bk_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_priv_tb,
        ch_local_tb=ch_local_tb,
        dr_control_variate=False,
        use_vgrp=False,
        vgrp_blend=0.0,
    )
    adv_min7, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=actor_seat,
        term_done_tb=term_done,
        kyoku_done_tb=kyoku_done,
        delta_ch_tb=delta_ch,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_bk_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_priv_tb,
        ch_local_tb=ch_local_tb,
        dr_control_variate=False,
        use_vgrp=True,
        vgrp_blend=1.0,
        kyoku_vgrp_rp_abs=jnp.asarray(rp_min7),
    )
    # Lane 0 (round < 7): Ch-20 100% preserved (+0.5 at step 1)!
    assert abs(float(adv_min7[1, 0]) - 0.5) < 1e-6
    assert np.allclose(np.asarray(adv_min7[:, 0]), np.asarray(adv_no_vgrp[:, 0]), atol=1e-6)
    # Lane 1 (round >= 7): Ch-20 truncated to 0.0 when vgrp_blend == 1.0!
    assert abs(float(adv_min7[1, 1])) < 1e-6


def test_p1_16_fail_fast_fork_stop_without_vgrp() -> None:
    """Verify P1-16 fail-fast ValueError in both Hydra3TpuTrainer.__init__ and CLI parse_args."""
    a_cfg, q_cfg = _tiny_cfgs()
    bad_rl = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        fork_stop_at_kyoku=True,
        use_vgrp=False,
        vgrp_for_forks=False,
    )
    raised = False
    try:
        Hydra3TpuTrainer(a_cfg, q_cfg, bad_rl, pack_steps=2, seed=91, auto_warmup_compile=False)
    except ValueError as exc:
        raised = "vgrp" in str(exc).lower()
    assert raised, "Expected fail-fast ValueError for fork_stop_at_kyoku without V_GRP!"

    # Valid with vgrp_for_forks=True
    ok_rl = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        fork_stop_at_kyoku=True,
        use_vgrp=False,
        vgrp_for_forks=True,
    )
    tr_ok = Hydra3TpuTrainer(a_cfg, q_cfg, ok_rl, pack_steps=2, seed=92, auto_warmup_compile=False)
    tr_ok.close()

    # CLI parse_args check + new Fix #4 / Stage 2C flags and defaults
    orig_argv = list(sys.argv)
    try:
        sys.argv = ["train_tpu_v72.py", "--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
        args_def = tmod.parse_args()
        assert args_def.league_rotate_gens == 24
        assert args_def.league_pfsp_mode == "adaptive"
        assert args_def.open_win_bonus == 0.0
        assert args_def.vgrp_for_forks is False
        assert args_def.vgrp_min_round == 0
        assert args_def.fork_waves == 8

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--fork-stop-at-kyoku",
        ]
        cli_raised = False
        try:
            tmod.parse_args()
        except ValueError:
            cli_raised = True
        assert cli_raised, "Expected CLI ValueError on --fork-stop-at-kyoku without V_GRP!"

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--fork-stop-at-kyoku",
            "--vgrp-for-forks",
            "--vgrp-min-round",
            "7",
            "--fork-waves",
            "9",
            "--open-win-bonus",
            "0.08",
            "--league-pfsp-mode",
            "static",
        ]
        args_ok = tmod.parse_args()
        assert args_ok.vgrp_for_forks is True
        assert args_ok.vgrp_min_round == 7
        assert args_ok.fork_waves == 9
        assert abs(args_ok.open_win_bonus - 0.08) < 1e-9
        assert args_ok.league_pfsp_mode == "static"
    finally:
        sys.argv = orig_argv


def test_p1_15_fork_routed_to_replay_pass_0() -> None:
    """Verify P1-15: 1/1 critic + mb=1 + tv_active + replay routes fork_grad_fn onto rp_i==0."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        tv_critic_slots=2,
        tv_critic_cap=32,
        tv_batch_size=4,
        tv_min_fill=4,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
        tv_c_train=1.0,
        tv_p_calib=0.0,
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.25,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=101, auto_warmup_compile=False)
    try:
        ap = init_model_params(a_cfg, seed=21)
        qp = init_model_params(q_cfg, seed=22)
        state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=23)

        td_all = np.ones((8,), dtype=np.uint8)
        rk4_all = np.tile(np.array([0, 1, 2, 3], dtype=np.int32)[None, :], (8, 1))
        pool = _MockPool(
            4,
            8,
            term_steps={(0, 2): (td_all, rk4_all), (1, 2): (td_all, rk4_all)},
        )

        # Gen 1 fills replay slot 0 and commits TV rows into tv_ring
        state, _ = tr.run_generation(state, pool, gen=1)
        assert tr._tv_ring is not None and tr._tv_ring.v_fill >= 4

        # Spy on critic_mb_step calls during Gen 2 (now replay_ring.num_gens == 2 and tv_active!)
        step_log: list[tuple[bool, bool]] = []
        orig_crit_step = tr._critic_mb_step

        def _spy_crit_step(*args: Any, **kwargs: Any):
            # arg 7 = tv_flag_in (unified TV), arg 12 = extra_flag_in (separate TV / Fork)
            tv_flag = bool(np.asarray(args[7]))
            extra_flag = bool(np.asarray(args[12]))
            step_log.append((tv_flag, extra_flag))
            return orig_crit_step(*args, **kwargs)

        fork_calls: list[int] = []
        orig_fork_grad = tr._fork_grad_fn

        def _spy_fork_grad(*args: Any, **kwargs: Any):
            fork_calls.append(len(step_log))
            return orig_fork_grad(*args, **kwargs)

        tr._critic_mb_step = _spy_crit_step
        tr._fork_grad_fn = _spy_fork_grad

        pool2 = _MockPool(
            4,
            8,
            term_steps={(0, 2): (td_all, rk4_all), (1, 2): (td_all, rk4_all)},
        )
        state, m2 = tr.run_generation(state, pool2, gen=2)
        assert m2["tv_active"] == 1.0
        assert len(step_log) == 2, f"Expected 1 online + 1 replay critic step, got {step_log}"
        # Fork must fire AFTER online step 0 (before replay step 1), NOT on step 0!
        assert fork_calls == [1], (
            f"P1-15 failed: fork_grad_fn ran before step {fork_calls} (expected [1])"
        )
        # Step 1 (replay rp_i == 0) must have extra_flag=True and tv_flag=False
        assert step_log[1] == (False, True), (
            f"Expected replay step (tv=False, extra=True), got {step_log[1]}"
        )
        assert "fork_loss" in m2 and "fork_unif_nz" in m2
    finally:
        tr.close()


def test_p1_19_fork_unif_nz_and_alert_gate() -> None:
    """Verify P1-19 `fork_unif_nz` emission on all-tie vs non-zero forks and alert suppression."""
    _, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(gens=4, batch_per_cohort=8, num_cohorts=2, horizon=4)
    qp = init_model_params(q_cfg, seed=31)
    P = 8
    tok = jnp.zeros((P, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16)
    priv = jnp.zeros((P, 39, PRIV_EXTRA_COLS), dtype=jnp.bfloat16)
    ev = jnp.zeros((P, 72), dtype=jnp.uint32)
    el = jnp.zeros((P,), dtype=jnp.int32)
    desc_ch = jnp.zeros((P, 16), dtype=jnp.int8).at[:, 1].set(1)
    desc_alt = jnp.zeros((P, 16), dtype=jnp.int8).at[:, 1].set(2)
    valid_p = jnp.ones((P,), dtype=jnp.bool_)
    unif_m = jnp.array([True, True, True, True, False, False, False, False], dtype=jnp.bool_)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    # All-tie batch: dg_target == 0 everywhere => fork_unif_nz == 0.0, fork_unif_valid == 4.0
    _, aux_tie = privq_fork_pair_loss(
        qp,
        q_cfg,
        rl_cfg,
        tokens_priv_bf16=tok,
        tokens_priv_extra_bf16=priv,
        events_u32=ev,
        event_lens=el,
        desc_ch_i8=desc_ch,
        desc_alt_i8=desc_alt,
        dg_target=jnp.zeros((P,), dtype=jnp.float32),
        valid_pair=valid_p,
        unif_mask=unif_m,
        u4=u4,
    )
    assert float(aux_tie["fork_unif_valid"]) == 4.0
    assert float(aux_tie["fork_unif_nz"]) == 0.0
    assert float(aux_tie["fork_sign_acc"]) == 0.0

    # Mixed batch: 3 non-zero uniform targets out of 4
    dg_mix = jnp.array([0.2, -0.3, 0.0, 0.4, 0.5, -0.5, 0.0, 0.0], dtype=jnp.float32)
    _, aux_mix = privq_fork_pair_loss(
        qp,
        q_cfg,
        rl_cfg,
        tokens_priv_bf16=tok,
        tokens_priv_extra_bf16=priv,
        events_u32=ev,
        event_lens=el,
        desc_ch_i8=desc_ch,
        desc_alt_i8=desc_alt,
        dg_target=dg_mix,
        valid_pair=valid_p,
        unif_mask=unif_m,
        u4=u4,
    )
    assert float(aux_mix["fork_unif_valid"]) == 4.0
    assert float(aux_mix["fork_unif_nz"]) == 3.0

    # `_check_alerts` must NOT alert on all-tie gens (`fork_unif_nz == 0.0`)
    base_tie = {
        "gen": 100.0,
        "actor_stepped": 1.0,
        "actor/entropy": 0.8,
        "fork_unif_valid": 32.0,
        "fork_unif_nz": 0.0,
        "fork_sign_acc": 0.0,
        "fork_gap_slope": -0.1,
    }
    hist_tie = [{**base_tie, "gen": float(95 + i)} for i in range(5)]
    al_tie = tmod._check_alerts(base_tie, hist_tie)
    fork_rules_tie = [a["rule"] for a in al_tie if "fork_sign" in a["rule"]]
    assert not fork_rules_tie, f"False fork alert fired on all-tie batch: {al_tie}"

    # `_check_alerts` MUST require the widened 20-gen window (>= 16 valid logs, >= 256 unif_nz
    # pairs, median slope < 0.0, and strat_fork_sign_acc < 0.50 confirmation when present)
    base_bad = {
        **base_tie,
        "fork_unif_nz": 16.0,
        "fork_sign_acc": 0.30,
        "fork_gap_slope": -0.25,
        "strat_fork_sign_acc": 0.42,
        "fork_strat_valid": 48.0,
    }
    # Short 5-gen window must NOT false-RED
    hist_short = [{**base_bad, "gen": float(95 + i)} for i in range(5)]
    al_short = tmod._check_alerts(base_bad, hist_short)
    assert not any(a["rule"] == "fork_sign_inverted" for a in al_short), (
        f"Unexpected RED fork_sign_inverted on short 5-gen window: {al_short}"
    )

    # Low total fork_unif_nz (< 256 pairs across 20 gens) must NOT false-RED
    base_low_n = {**base_bad, "fork_unif_nz": 8.0}
    hist_low_n = [{**base_low_n, "gen": float(81 + i)} for i in range(19)]
    al_low_n = tmod._check_alerts(base_low_n, hist_low_n)
    assert not any(a["rule"] == "fork_sign_inverted" for a in al_low_n), (
        f"Unexpected RED fork_sign_inverted with < 256 pairs: {al_low_n}"
    )

    # Full 20-gen window (>= 16 valid logs, 320 >= 256 unif_nz pairs, median slope < 0, strat < 0.50)
    hist_bad = [{**base_bad, "gen": float(81 + i)} for i in range(19)]
    al_bad = tmod._check_alerts(base_bad, hist_bad)
    assert any(a["level"] == "RED" and a["rule"] == "fork_sign_inverted" for a in al_bad), (
        f"Expected RED fork_sign_inverted alert, got {al_bad}"
    )

    # When strategic fork sign acc is healthy (>= 0.50), RED must NOT fire (YELLOW only)
    base_strat_ok = {**base_bad, "strat_fork_sign_acc": 0.55}
    hist_strat_ok = [{**base_strat_ok, "gen": float(81 + i)} for i in range(19)]
    al_strat_ok = tmod._check_alerts(base_strat_ok, hist_strat_ok)
    assert not any(a["rule"] == "fork_sign_inverted" for a in al_strat_ok), (
        f"Unexpected RED fork_sign_inverted when strat_fork_sign_acc >= 0.50: {al_strat_ok}"
    )
    assert any(a["level"] == "YELLOW" and a["rule"] == "fork_sign_low" for a in al_strat_ok), (
        f"Expected YELLOW fork_sign_low when strat_fork_sign_acc >= 0.50, got {al_strat_ok}"
    )


def test_riichi_penalty_zero_sum_actor_only() -> None:
    """Verify riichi_penalty=0.04 applies zero-sum (-0.04 / +0.04/3) to actor advantage only, leaving PrivQ untainted."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_off = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        gamma=1.0,
        gae_lambda=0.95,
        riichi_penalty=0.0,
    )
    rl_on = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        gamma=1.0,
        gae_lambda=0.95,
        riichi_penalty=0.04,
    )
    tr_off = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_off, pack_steps=2, seed=72, auto_warmup_compile=False
    )
    tr_on = Hydra3TpuTrainer(a_cfg, q_cfg, rl_on, pack_steps=2, seed=72, auto_warmup_compile=False)
    try:
        ap = init_model_params(a_cfg, seed=41)
        qp = init_model_params(q_cfg, seed=42)
        st_off = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=43)
        st_on = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=43)

        # Schedule seats 1 -> 2 -> 3 -> 0 across t=0..3 so all 4 seats act once before/at t=3.
        # At t=3, lane 0 seat 0 declares Riichi; lanes 1..3 do not declare Riichi.
        next_seat = {
            (0, 0): np.full((4,), 2, dtype=np.int32),
            (0, 1): np.full((4,), 3, dtype=np.int32),
            (0, 2): np.full((4,), 0, dtype=np.int32),
        }
        rii_steps = {(0, 3): np.array([1, 0, 0, 0], dtype=np.uint8)}
        pool_off = _MockPool(1, 4, riichi_steps=rii_steps, next_actor_seat=next_seat)
        pool_on = _MockPool(1, 4, riichi_steps=rii_steps, next_actor_seat=next_seat)
        pool_off.views(0)["actor_seat"][:] = 1
        pool_on.views(0)["actor_seat"][:] = 1

        captured_ret: dict[str, np.ndarray] = {}
        captured_adv: dict[str, np.ndarray] = {}
        orig_sweep_off = tr_off._sweep_and_gae_no_ema
        orig_sweep_on = tr_on._sweep_and_gae_no_ema

        def _wrap(tag: str, fn: Any):
            def _wrapped(*args: Any, **kwargs: Any):
                out = fn(*args, **kwargs)
                outcomes_arg = args[6]
                if tag == "off":
                    assert outcomes_arg.riichi_decl4 is None, (
                        "Expected riichi_decl4=None when riichi_penalty=0.0!"
                    )
                else:
                    assert outcomes_arg.riichi_decl4 is not None
                    rd = np.asarray(outcomes_arg.riichi_decl4)
                    expected = np.zeros((4, 4, 4), dtype=np.bool_)
                    expected[3, 0, 0] = True
                    assert np.array_equal(rd, expected), f"Bad riichi_decl4 mask: {rd}"
                captured_ret[tag] = np.asarray(out[6].returns).reshape(4, 4).copy()
                captured_adv[tag] = np.asarray(out[2]).reshape(4, 4).copy()
                return out

            return _wrapped

        tr_off._sweep_and_gae_no_ema = _wrap("off", orig_sweep_off)
        tr_on._sweep_and_gae_no_ema = _wrap("on", orig_sweep_on)
        tr_off.run_generation(st_off, pool_off, gen=1)
        tr_on.run_generation(st_on, pool_on, gen=1)

        ret_diff = captured_ret["on"] - captured_ret["off"]
        assert np.allclose(ret_diff, 0.0, atol=1e-6), (
            f"PrivQ returns must remain 100% untainted under riichi_penalty, got {ret_diff}"
        )
        adv_diff = captured_adv["on"] - captured_adv["off"]
        assert abs(float(adv_diff[3, 0]) - (-0.04)) < 1e-5, (
            f"Expected -0.04 on Riichi-declaring seat 0 at t=3, got {adv_diff[:, 0]}"
        )
        expected_other = 0.04 / 3.0
        for t_o in (0, 1, 2):
            assert abs(float(adv_diff[t_o, 0]) - expected_other) < 1e-5, (
                f"Expected +{expected_other:.6f} on non-declaring seat at t={t_o}, got {adv_diff[:, 0]}"
            )
        assert abs(float(np.sum(adv_diff[:, 0]))) < 1e-6, (
            f"Zero-sum conservation violated on lane 0: sum={float(np.sum(adv_diff[:, 0]))}"
        )
        assert np.allclose(adv_diff[:, 1:], 0.0, atol=1e-6), (
            f"Expected 0.0 on non-Riichi lanes 1..3, got {adv_diff[:, 1:]}"
        )
    finally:
        tr_off.close()
        tr_on.close()


def test_fork_prism_regime_splits_forces_call_riichi_kan() -> None:
    """Verify PRISM 4-regime bifurcation forces Call/Pass, Riichi/Dama, Kan/NoKan even at pi=1e-4."""
    P, K = 6, 32
    logits = np.full((P, K), -20.0, dtype=np.float32)
    qvals = np.zeros((P, K), dtype=np.float32)
    lcs = np.array([4, 3, 4, 4, 4, 1], dtype=np.int32)
    desc = np.zeros((P, K, 16), dtype=np.int8)
    aids = np.tile(np.arange(K, dtype=np.int32)[None, :], (P, 1))
    eps_logit = float(np.log(1.0e-4))

    # Row 0 (Regime 1: Call vs Pass, collapsed pi(call)=1e-4; PON at slot 2 beats CHI/DAIMINKAN)
    desc[0, 0, 1] = 0  # PASS
    desc[0, 1, 1] = 4  # CHI
    desc[0, 2, 1] = 5  # PON (best_call)
    desc[0, 3, 1] = 6  # DAIMINKAN
    logits[0, :4] = [0.0, eps_logit - 1.5, eps_logit, eps_logit - 0.7]

    # Row 1 (Regime 1: Call vs Pass, collapsed pi(pass)=1e-4; actor top-2 is CHI vs PON)
    desc[1, 0, 1] = 4  # CHI (best_call)
    desc[1, 1, 1] = 5  # PON
    desc[1, 2, 1] = 0  # PASS (collapsed)
    logits[1, :3] = [0.0, -0.4, eps_logit]

    # Row 2 (Regime 2: Riichi vs Dama, collapsed pi(dama)=1e-4; actor top-2 are both Riichi)
    desc[2, 0, 1], desc[2, 0, 6] = 3, 1  # RIICHI_DISCARD (best_riichi)
    desc[2, 1, 1], desc[2, 1, 6] = 3, 1  # RIICHI_DISCARD #2
    desc[2, 2, 1], desc[2, 2, 6] = 1, 0  # DISCARD (best_dama)
    desc[2, 3, 1], desc[2, 3, 6] = 2, 0  # TSUMOGIRI
    logits[2, :4] = [0.0, -0.2, eps_logit, eps_logit - 1.2]

    # Row 3 (Regime 3: Kan vs NoKan, collapsed pi(kan)=1e-4; actor top-2 are both discards)
    desc[3, 0, 1] = 1  # DISCARD (best_non_kan)
    desc[3, 1, 1] = 1  # DISCARD #2
    desc[3, 2, 1] = 7  # ANKAN
    desc[3, 3, 1] = 8  # KAKAN (best_kan)
    logits[3, :4] = [0.0, -0.1, eps_logit - 1.0, eps_logit]

    # Row 4 (Regime 4: Regular Discard -> exact fallback preserved)
    desc[4, :3, 1] = 1
    desc[4, 3, 1] = 2
    logits[4, :4] = [1.0, 0.5, -0.5, -1.0]

    # Row 5 (lc=1 edge case; invalid slot 1 has PON to prove valid_bk masking)
    desc[5, 0, 1] = 0
    desc[5, 1, 1] = 5
    logits[5, :2] = [0.0, 5.0]

    base_k0 = np.array([0, 0, 0, 0, 0, 0], dtype=np.int32)
    base_k1 = np.array([1, 1, 1, 1, 2, 0], dtype=np.int32)
    k0, k1, forced = _select_prism_bifurcation_slots(logits, lcs, desc, base_k0, base_k1)

    assert np.array_equal(forced, np.array([True, True, True, True, False, False]))
    assert (int(k0[0]), int(k1[0])) == (0, 2)
    assert (int(k0[1]), int(k1[1])) == (0, 2)
    assert (int(k0[2]), int(k1[2])) == (0, 2)
    assert (int(k0[3]), int(k1[3])) == (0, 3)
    assert (int(k0[4]), int(k1[4])) == (0, 2)
    assert (int(k0[5]), int(k1[5])) == (0, 0)
    assert bool(np.all(k0[:5] != k1[:5]))

    # Verify full trainer K=2 and K=3 selectors preserve distinctness and backward compatibility
    rng = np.random.default_rng(1234)
    aid0, aid1, _, _, valid_p, f_k2 = Hydra3TpuTrainer._select_fork_root_actions_vec(
        logits, qvals, lcs, aids, desc, rng, None, prism_regime_splits=True
    )
    assert np.array_equal(valid_p, np.array([True, True, True, True, True, False]))
    assert np.array_equal(f_k2, forced)
    assert bool(np.all(aid0[:5] != aid1[:5]))
    assert {int(aid0[0]), int(aid1[0])} == {0, 2}
    assert {int(aid0[1]), int(aid1[1])} == {0, 2}
    assert {int(aid0[2]), int(aid1[2])} == {0, 2}
    assert {int(aid0[3]), int(aid1[3])} == {0, 3}

    _, _, _, _, _, f_off = Hydra3TpuTrainer._select_fork_root_actions_vec(
        logits, qvals, lcs, aids, desc, rng, None, prism_regime_splits=False
    )
    assert not bool(np.any(f_off))

    a0_3, a1_3, a2_3, _, _, _, vp_3, va2_3, f_k3 = (
        Hydra3TpuTrainer._select_fork_root_actions_k3_vec(
            logits, qvals, lcs, aids, desc, rng, None, prism_regime_splits=True
        )
    )
    assert np.array_equal(f_k3, forced)
    assert np.array_equal(vp_3, np.array([True, True, True, True, True, False]))
    assert np.array_equal(va2_3, np.array([True, True, True, True, True, False]))
    for i in range(5):
        assert len({int(a0_3[i]), int(a1_3[i]), int(a2_3[i])}) == 3

    # Verify CLI defaults & flag wiring for both --riichi-penalty and --fork-prism-regime-splits
    orig_argv = list(sys.argv)
    try:
        sys.argv = ["train_tpu_v72.py", "--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
        args_def = tmod.parse_args()
        assert args_def.riichi_penalty == 0.0
        assert args_def.fork_prism_regime_splits is False

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--riichi-penalty",
            "0.04",
            "--fork-prism-regime-splits",
        ]
        args_on = tmod.parse_args()
        assert abs(args_on.riichi_penalty - 0.04) < 1e-9
        assert args_on.fork_prism_regime_splits is True
    finally:
        sys.argv = orig_argv


def main() -> None:
    tests = [
        test_strag_scatter_zero_clobber_math,
        test_drain_gated_rotation_p2_new_05_and_pl120_telemetry,
        test_adaptive_pfsp_shrinkage_floor_relaxation_and_eviction,
        test_open_win_bonus_gating,
        test_vgrp_for_forks_and_min_round_ch20_preservation,
        test_p1_16_fail_fast_fork_stop_without_vgrp,
        test_p1_15_fork_routed_to_replay_pass_0,
        test_p1_19_fork_unif_nz_and_alert_gate,
        test_riichi_penalty_zero_sum_actor_only,
        test_fork_prism_regime_splits_forces_call_riichi_kan,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} FIX4 + STAGE2C TPU UNIT TESTS PASSED.", flush=True)


if __name__ == "__main__":
    main()
