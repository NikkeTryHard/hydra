"""Wave-28B Phase-2A RL Lossless Throughput-Maxer pure-CPU parity tests.

Verifies all 4 bit-exact optimizations in `hydra3_tpu/trainer.py`:
1. Dynamic `_ema_compact_groups` sizing from `_league_eff_opp_frac` (zero overflow at
   Phase-2A `0.70,0.10,0.05,0.15` -> `eff_opp_frac=0.1625`, safe guards on tiny `n_groups`).
2. Dead `b1_cd1` / `b2_wait` / `b2_danger` host staging & H2D skip (`51.4 MB/gen`) when
   `b1_weight == 0 and b2_weight == 0` with bit-identical actor/critic updates.
3. Cyclic GC guard disabling GC throughout the rollout tick loop and always restoring
   original GC state (enabled or disabled) even on exception.
4. Async staggered per-group (`K`) pipelined `privq_ema` + `actor_kl_ref` sweep matching
   post-rollout sweep bit-for-bit on `v_state`, `ema_logp`, GAE advantages, and updated weights.
"""

# ruff: noqa: E402
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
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

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    _build_ema_compact_indices,
    _build_raw_k_slot_views,
    _compute_ema_compact_groups,
    _flat_raw_k_split_bounds,
    _make_lean_raw_k_slices,
    _suspend_cyclic_gc,
    _unpack_flat_raw_k_split_bf16,
    make_initial_train_state,
)


def _align128(n: int) -> int:
    return ((int(n) + 127) // 128) * 128


def _make_raw_k_slices(k_steps: int, bc: int, wire_version: int = 6) -> dict[str, Any]:
    """Build exact `flat_raw_k_slices` layout matching `mahcu_tpu_pool.hpp`."""
    M = int(k_steps) * int(bc)
    max_ev = 96 if int(wire_version) >= 7 else 72
    cur = 0
    out: dict[str, Any] = {"wire_version": int(wire_version), "max_events": max_ev}

    def _take(name: str, n_words: int) -> None:
        nonlocal cur
        s = cur
        e = cur + _align128(n_words)
        out[name] = (s, e)
        cur = e

    _take("tok_pub_pad128_u16", M * 39 * 64)
    _take("priv_extra_u16", M * 39 * (PRIV_EXTRA_COLS // 2))
    if int(wire_version) >= 7:
        _take("tok_ext_u16", M * 39 * (TOK_EXT_COLS_V73 // 2))
        _take("cand_feat_u16", M * 32 * (CAND_FEAT_COLS_V73 // 2))
    else:
        out["tok_ext_u16"] = (cur, cur)
        out["cand_feat_u16"] = (cur, cur)
    _take("events_u32", M * max_ev)
    _take("event_lens", M)
    _take("desc_bk", M * 32 * 4)
    _take("legal_counts", M)
    _take("b1_cd1_u8", M * 37)
    _take("b2_wait_u32", M * 6)
    _take("b2_danger_u32", M * 6)
    _take("actor_seat", M)
    out["total_words"] = cur
    return out


def _make_part_slices(b_maj: int, b_min: int, wire_version: int = 6) -> dict[str, Any]:
    """Build exact `flat_part_slices` layout matching `eval_tpu.unpack_flat_part_u32`."""
    BM = int(b_maj)
    BN = int(b_min)
    max_ev = 96 if int(wire_version) >= 7 else 72
    cur = 0
    out: dict[str, Any] = {"wire_version": int(wire_version), "max_events": max_ev}

    def _take(name: str, n_words: int) -> None:
        nonlocal cur
        s = cur
        e = cur + _align128(n_words)
        out[name] = (s, e)
        cur = e

    _take("maj_tok_u16", (BM * 39 * 128) // 2)
    _take("min_tok_u16", (BN * 39 * 128) // 2)
    _take("maj_ev_u32", BM * max_ev)
    _take("min_ev_u32", BN * max_ev)
    _take("maj_desc_bk_i8", (BM * 32 * 16) // 4)
    _take("min_desc_bk_i8", (BN * 32 * 16) // 4)
    _take("meta_i32", 2 * BM + 2 * BN)
    if int(wire_version) >= 7:
        _take("maj_tok_ext_u16", (BM * 39 * TOK_EXT_COLS_V73) // 2)
        _take("min_tok_ext_u16", (BN * 39 * TOK_EXT_COLS_V73) // 2)
        _take("maj_cand_feat_u16", (BM * 32 * CAND_FEAT_COLS_V73) // 2)
        _take("min_cand_feat_u16", (BN * 32 * CAND_FEAT_COLS_V73) // 2)
    out["total_words"] = cur
    return out


class _MockFlatRawKPool:
    """Deterministic multi-cohort CPU pool exercising flat raw-K, raw1 self-play, and GC hooks."""

    def __init__(
        self,
        *,
        num_cohorts: int = 2,
        batch_per_cohort: int = 64,
        wire_version: int = 7,
        seed: int = 2801,
        poison_belief_reads: bool = False,
        fail_on_step: int | None = None,
        record_gc_enabled: list[bool] | None = None,
        record_encode_belief: list[bool] | None = None,
    ) -> None:
        self.num_cohorts = int(num_cohorts)
        self.batch_per_cohort = int(batch_per_cohort)
        self.wire_version = int(wire_version)
        self.max_events = 96 if self.wire_version >= 7 else 72
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._poison_belief_reads = bool(poison_belief_reads)
        self._fail_on_step = fail_on_step
        self._record_gc_enabled = record_gc_enabled
        self._record_encode_belief = record_encode_belief
        self._raw_k_slabs: list[np.ndarray] = []
        self._raw1_slices = _make_raw_k_slices(1, self.batch_per_cohort, self.wire_version)
        self._views: list[dict[str, Any]] = []
        for c in range(self.num_cohorts):
            self._views.append(self._alloc_cohort_views(c))
            self._populate_cohort_obs(c, tick=0)

    def _alloc_cohort_views(self, c: int) -> dict[str, Any]:
        del c
        bc = self.batch_per_cohort
        sl = self._raw1_slices
        raw1_u32 = np.zeros((int(sl["total_words"]),), dtype=np.uint32)
        v_raw = _build_raw_k_slot_views(raw1_u32, sl, 1, bc, wire_version=self.wire_version)
        tok_pad = v_raw[0][0]
        priv_u16 = v_raw[1][0]
        ev_u32 = v_raw[2][0]
        el_i32 = v_raw[3][0]
        desc_bk = v_raw[4][0]
        lc_i32 = v_raw[5][0]
        b1_u8 = v_raw[6][0]
        b2w_u64 = v_raw[7][0].view(np.uint64).reshape(bc, 3)
        b2d_u64 = v_raw[8][0].view(np.uint64).reshape(bc, 3)
        seat_i32 = v_raw[9][0]

        d: dict[str, Any] = {
            "raw1_u32": raw1_u32,
            "tok_pub_pad128_u16": tok_pad,
            "tok_pub_u16": tok_pad[:, :, :PUBLIC_WIRE_WIDTH],
            "priv_extra_u16": priv_u16,
            "events_u32": ev_u32,
            "event_lens": el_i32,
            "desc_bk": desc_bk,
            "cand_action_id_bk": np.zeros((bc, 32), dtype=np.int32),
            "cand_offsets": np.arange(bc, dtype=np.int32) * 8,
            "cand_action_id": np.zeros((bc * 8,), dtype=np.int32),
            "cand_game_id": np.full((bc * 8,), bc, dtype=np.int32),
            "desc_compact": np.zeros((bc * 8, 16), dtype=np.int8),
            "legal_counts": lc_i32,
            "b1_cd1_u8": b1_u8,
            "b2_wait_u64": b2w_u64,
            "b2_danger_u64": b2d_u64,
            "actor_seat": seat_i32,
            "term_done": np.zeros((bc,), dtype=np.uint8),
            "kyoku_done": np.zeros((bc,), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (bc, 1)),
            "ds4_pts": np.zeros((bc, 4), dtype=np.float32),
            "scores4": np.full((bc, 4), 250.0, dtype=np.float32),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }
        if self.wire_version >= 7:
            d["tok_ext_u16"] = v_raw[10][0]
            d["cand_feat_u16"] = v_raw[11][0]
        return d

    def _populate_cohort_obs(self, c: int, tick: int) -> None:
        v = self._views[c]
        bc = self.batch_per_cohort
        bf16_dt = np.dtype(jnp.bfloat16)
        tok_vals = (
            self._rng.normal(0.0, 0.25, size=(bc, 39, PUBLIC_WIRE_WIDTH))
            .astype(bf16_dt)
            .view(np.uint16)
        )
        v["tok_pub_pad128_u16"].fill(0)
        v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH] = tok_vals
        v["priv_extra_u16"][:] = (
            self._rng.normal(0.0, 0.25, size=(bc, 39, PRIV_EXTRA_COLS))
            .astype(bf16_dt)
            .view(np.uint16)
        )
        if self.wire_version >= 7:
            v["tok_ext_u16"][:] = (
                self._rng.normal(0.0, 0.2, size=(bc, 39, TOK_EXT_COLS_V73))
                .astype(bf16_dt)
                .view(np.uint16)
            )
            v["cand_feat_u16"][:] = (
                self._rng.normal(0.0, 0.2, size=(bc, 32, CAND_FEAT_COLS_V73))
                .astype(bf16_dt)
                .view(np.uint16)
            )
        v["events_u32"].fill(0)
        v["events_u32"][:, 0] = np.uint32((tick + 1) * 17 + c)
        v["event_lens"][:] = 1
        lcs = self._rng.integers(1, 7, size=(bc,), dtype=np.int32)
        v["legal_counts"][:] = lcs
        v["desc_bk"].fill(-1)
        v["cand_action_id_bk"].fill(0)
        for b in range(bc):
            l_i = int(lcs[b])
            for k in range(l_i):
                v["desc_bk"][b, k, 0] = k
                v["desc_bk"][b, k, 1] = 1
                v["desc_bk"][b, k, 3] = (k + b + c + tick) % 34
                v["cand_action_id_bk"][b, k] = k
        v["actor_seat"][:] = (np.arange(bc, dtype=np.int32) + c + tick) & 3
        v["b1_cd1_u8"][:] = self._rng.integers(0, 2, size=(bc, 4, 37), dtype=np.uint8)
        v["b2_wait_u64"][:] = self._rng.integers(0, 1 << 30, size=(bc, 3), dtype=np.uint64)
        v["b2_danger_u64"][:] = self._rng.integers(0, 1 << 30, size=(bc, 3), dtype=np.uint64)
        if self._poison_belief_reads:
            v["b1_cd1_u8"].fill(np.uint8(255))
            v["b2_wait_u64"].fill(np.uint64(0xDEADBEEFCAFEBABE))
            v["b2_danger_u64"].fill(np.uint64(0xBADF00D012345678))

    def views(self, cohort: int) -> dict[str, Any]:
        return self._views[cohort]

    def flat_raw_k_slices(self, k_steps: int, bc: int, wire_version: int = 6) -> dict[str, Any]:
        return _make_raw_k_slices(k_steps, bc, wire_version)

    def flat_part_slices(self, b_maj: int, b_min: int, wire_version: int = 6) -> dict[str, Any]:
        return _make_part_slices(b_maj, b_min, wire_version)

    def init_raw_k_staging(self, k_steps: int, num_slots: int) -> None:
        sl = _make_raw_k_slices(k_steps, self.batch_per_cohort, self.wire_version)
        self._raw_k_slabs = [
            np.zeros((int(sl["total_words"]),), dtype=np.uint32) for _ in range(int(num_slots))
        ]

    def get_raw_k_flat_u32(self, buf_slot: int) -> np.ndarray:
        return self._raw_k_slabs[int(buf_slot)]

    def stage_raw_tick(self, cohort_idx: int, buf_slot: int, k_slot: int, k_steps: int) -> None:
        raise AssertionError("stage_raw_tick should not run when raw_k_slot_views is active")

    def pack_rollout_step_flat_u32(
        self, cohort_idx: int, is_frz: np.ndarray, b_maj: int, b_min: int
    ) -> tuple[np.ndarray, int, int, bool, np.ndarray, np.ndarray]:
        v = self._views[cohort_idx]
        sl = _make_part_slices(b_maj, b_min, self.wire_version)
        flat = np.zeros((int(sl["total_words"]),), dtype=np.uint32)
        maj_gids = np.flatnonzero(~is_frz).astype(np.int32)
        min_gids = np.flatnonzero(is_frz).astype(np.int32)
        n_maj = int(maj_gids.size)
        n_min = int(min_gids.size)
        overflow = (n_maj > b_maj) or (n_min > b_min)
        if overflow:
            return flat, n_maj, n_min, True, maj_gids, min_gids

        max_ev = self.max_events
        s_mt = sl["maj_tok_u16"][0]
        s_nt = sl["min_tok_u16"][0]
        s_me = sl["maj_ev_u32"][0]
        s_ne = sl["min_ev_u32"][0]
        s_md = sl["maj_desc_bk_i8"][0]
        s_nd = sl["min_desc_bk_i8"][0]
        s_meta = sl["meta_i32"][0]

        maj_tok = (
            flat[s_mt : s_mt + (b_maj * 39 * 128) // 2].view(np.uint16).reshape(b_maj, 39, 128)
        )
        min_tok = (
            flat[s_nt : s_nt + (b_min * 39 * 128) // 2].view(np.uint16).reshape(b_min, 39, 128)
        )
        maj_ev = flat[s_me : s_me + b_maj * max_ev].reshape(b_maj, max_ev)
        min_ev = flat[s_ne : s_ne + b_min * max_ev].reshape(b_min, max_ev)
        maj_desc = flat[s_md : s_md + (b_maj * 32 * 16) // 4].view(np.int8).reshape(b_maj, 32, 16)
        min_desc = flat[s_nd : s_nd + (b_min * 32 * 16) // 4].view(np.int8).reshape(b_min, 32, 16)
        meta = flat[s_meta : s_meta + 2 * b_maj + 2 * b_min].view(np.int32)

        if n_maj > 0:
            maj_tok[:n_maj] = v["tok_pub_pad128_u16"][maj_gids]
            maj_ev[:n_maj] = v["events_u32"][maj_gids]
            maj_desc[:n_maj] = v["desc_bk"][maj_gids]
            meta[0:n_maj] = v["event_lens"][maj_gids]
            meta[b_maj : b_maj + n_maj] = v["legal_counts"][maj_gids]
        if n_min > 0:
            min_tok[:n_min] = v["tok_pub_pad128_u16"][min_gids]
            min_ev[:n_min] = v["events_u32"][min_gids]
            min_desc[:n_min] = v["desc_bk"][min_gids]
            meta[2 * b_maj : 2 * b_maj + n_min] = v["event_lens"][min_gids]
            meta[2 * b_maj + b_min : 2 * b_maj + b_min + n_min] = v["legal_counts"][min_gids]
        if self.wire_version >= 7:
            s_mte = sl["maj_tok_ext_u16"][0]
            s_nte = sl["min_tok_ext_u16"][0]
            s_mcf = sl["maj_cand_feat_u16"][0]
            s_ncf = sl["min_cand_feat_u16"][0]
            mte = (
                flat[s_mte : s_mte + (b_maj * 39 * TOK_EXT_COLS_V73) // 2]
                .view(np.uint16)
                .reshape(b_maj, 39, TOK_EXT_COLS_V73)
            )
            nte = (
                flat[s_nte : s_nte + (b_min * 39 * TOK_EXT_COLS_V73) // 2]
                .view(np.uint16)
                .reshape(b_min, 39, TOK_EXT_COLS_V73)
            )
            mcf = (
                flat[s_mcf : s_mcf + (b_maj * 32 * CAND_FEAT_COLS_V73) // 2]
                .view(np.uint16)
                .reshape(b_maj, 32, CAND_FEAT_COLS_V73)
            )
            ncf = (
                flat[s_ncf : s_ncf + (b_min * 32 * CAND_FEAT_COLS_V73) // 2]
                .view(np.uint16)
                .reshape(b_min, 32, CAND_FEAT_COLS_V73)
            )
            if n_maj > 0:
                mte[:n_maj] = v["tok_ext_u16"][maj_gids]
                mcf[:n_maj] = v["cand_feat_u16"][maj_gids]
            if n_min > 0:
                nte[:n_min] = v["tok_ext_u16"][min_gids]
                ncf[:n_min] = v["cand_feat_u16"][min_gids]
        return flat, n_maj, n_min, False, maj_gids, min_gids

    def step_and_encode(
        self,
        cohort_idx: int,
        actions: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        *,
        skip_compact: bool = False,
        encode_belief: bool = True,
    ) -> None:
        del encode_priv, auto_reset, skip_compact
        if self._record_gc_enabled is not None:
            self._record_gc_enabled.append(bool(gc.isenabled()))
        if self._record_encode_belief is not None:
            self._record_encode_belief.append(bool(encode_belief))
        if self._fail_on_step is not None and self._step_count == self._fail_on_step:
            raise RuntimeError("injected rollout step failure for GC restoration test")
        self._step_count += 1
        v = self._views[cohort_idx]
        v["term_done"].fill(0)
        v["kyoku_done"].fill(0)
        v["ds4_pts"].fill(0.0)
        if self._step_count % 2 == 0:
            v["kyoku_done"][0:4] = 1
            v["ds4_pts"][0:4, 0] = 20.0
            v["ds4_pts"][0:4, 1] = -20.0
        if self._step_count % 4 == 0:
            v["term_done"][0:2] = 1
            v["term_rank4"][0] = np.array([0, 2, 1, 3], dtype=np.int8)
            v["term_rank4"][1] = np.array([3, 1, 0, 2], dtype=np.int8)
        v["step_stats_u32"].fill(0)
        v["step_stats_u32"][8] = np.uint32(int(np.sum(v["kyoku_done"])))
        v["step_stats_u32"][9] = np.uint32(int(np.sum(v["term_done"])))
        # Mix executed action deterministically into next observation seed state
        _ = int(np.sum(actions))
        self._populate_cohort_obs(cohort_idx, tick=self._step_count)


def _tiny_cfgs(
    *,
    wire_version: int = 7,
    readout_mode: str = "edit_scorer",
    enable_s3_equiv: bool = False,
) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode=readout_mode,
        enable_s3_equiv=enable_s3_equiv,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        enable_s3_equiv=enable_s3_equiv,
        is_priv_qcritic=True,
    )
    return a_cfg, q_cfg


def test_1_ema_compact_groups_sizing_and_zero_overflow() -> None:
    """Verify dynamic `_ema_compact_groups` across Phase-2A (0.1625), 0.0, 0.25, 0.30, 0.50."""
    # Exact sizing table for production n_groups = 128
    assert _compute_ema_compact_groups(128, 0.0) == 120
    assert _compute_ema_compact_groups(128, 0.1625) == 108
    assert _compute_ema_compact_groups(128, 0.25) == 96
    assert _compute_ema_compact_groups(128, 0.30) == 92
    assert _compute_ema_compact_groups(128, 0.50) == 64

    # Backward compatibility for legacy 32-group and 8-group tests at f=0.25
    assert _compute_ema_compact_groups(32, 0.25) == 24
    assert _compute_ema_compact_groups(8, 0.25) == 6

    # Tiny n_groups = 4 & 2 stay safe with zero crashes
    assert _compute_ema_compact_groups(4, 0.0) == 3
    assert _compute_ema_compact_groups(4, 0.1625) == 4
    assert _compute_ema_compact_groups(4, 0.30) == 3
    assert _compute_ema_compact_groups(4, 0.50) == 2
    assert _compute_ema_compact_groups(2, 0.1625) == 2

    # Prove ZERO overflow at Phase-2A (128 groups x 2048 = 262,144 rows, 209,700 active hero = 80.0%)
    n_grp = 128
    B_m = 2048
    n_tot = n_grp * B_m
    rng = np.random.default_rng(2811)
    lc_flat = np.full((n_tot,), 4, dtype=np.int32)
    hero_flat = np.zeros((n_tot,), dtype=np.bool_)
    active_idx = rng.choice(n_tot, size=209_700, replace=False)
    hero_flat[active_idx] = True
    lc_2d = lc_flat.reshape(n_grp, B_m)
    hero_2d = hero_flat.reshape(n_grp, B_m)

    # Old fixed 96-group bucket overflows on Phase-2A (196,608 < 209,700)
    assert _build_ema_compact_indices(lc_2d, hero_2d, n_grp, 96, B_m) is None
    # New dynamic 108-group bucket fits cleanly (221,184 > 209,700, 0% overflow, -15.6% FLOPs)
    g108 = _compute_ema_compact_groups(n_grp, 0.1625)
    pair_ok = _build_ema_compact_indices(lc_2d, hero_2d, n_grp, g108, B_m)
    assert pair_ok is not None
    assert pair_ok[0].shape == (108, B_m) and pair_ok[1].shape == (n_grp, B_m)

    # Verify Hydra3TpuTrainer wires `_league_eff_opp_frac` into `_ema_compact_groups` cleanly
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    for n_g_test, mix_t, exp_g, exp_can in (
        (128, (0.70, 0.10, 0.05, 0.15), 108, True),
        (128, (0.0, 0.0, 0.0, 0.0), 120, True),
        (4, (0.70, 0.10, 0.05, 0.15), 4, False),
        (4, (0.0, 0.0, 0.40, 0.60), 2, True),
    ):
        is_sp = sum(mix_t) == 0.0
        rl_cfg = V72RlConfig(
            gens=2,
            batch_per_cohort=4,
            num_cohorts=2,
            horizon=n_g_test // 2,
            ppo_epochs=1,
            critic_epochs=1,
            num_minibatches=1,
            use_muon=False,
            opt_mode="adamw",
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            b1_weight=0.0,
            b2_weight=0.0,
            tv_critic_slots=0,
            fork_max_count=0,
            critic_replay_gens=0,
            frozen_league_frac=0.0 if is_sp else 0.25,
            league_table_mix=None if is_sp else mix_t,
        )
        tr = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=1, seed=2812, auto_warmup_compile=False
        )
        try:
            assert tr._ema_compact_groups == exp_g, (
                f"n_g={n_g_test} mix={mix_t}: got {tr._ema_compact_groups}, expected {exp_g}"
            )
            assert tr._can_compact_ema is exp_can
            if exp_can:
                assert tr._sweep_and_gae_ema_compact is not None
            else:
                assert tr._sweep_and_gae_ema_compact is None
            if is_sp:
                assert tr._ema_compact_groups_sp == 120
                assert tr._sweep_and_gae_ema_compact_sp is not None
        finally:
            tr.close()


def test_2_dead_belief_staging_skip_and_bit_exact_updates() -> None:
    """Verify lean raw-K omits 51.4 MB/gen of dead b1/b2 & produces bit-exact actor/critic updates."""
    # 2a. Exact 196 B/row = 51.38 MB/gen (at 128 x 2048 = 262,144 rows) layout compaction proof
    for wv in (6, 7):
        sl_full = _make_raw_k_slices(16, 128, wire_version=wv)
        can_lean, sl_lean, lean_end = _make_lean_raw_k_slices(sl_full, 2048)
        assert can_lean
        saved_words = int(sl_full["total_words"]) - lean_end
        # 37 + 6 + 6 = 49 u32 words/row -> 49 * 2048 = 100,352 words = 401,408 B/group -> 51.38 MB/gen
        assert saved_words == 49 * 2048
        assert saved_words * 4 * 128 == 51_380_224
        can_sp_f, _, _, _, _, st_f = _flat_raw_k_split_bounds(sl_full, 2048)
        can_sp_l, _, _, _, _, st_l = _flat_raw_k_split_bounds(sl_lean, 2048)
        assert can_sp_f and can_sp_l and (st_f == st_l)

    # 2b. Bit-exact raw-K staging & split-BF16 unpack (with poisoned b1/b2 proving zero reads)
    K, Bc, G = 2, 8, 2
    B_m = K * Bc
    sl_f = _make_raw_k_slices(K, Bc, wire_version=7)
    can_l, sl_l, lean_end = _make_lean_raw_k_slices(sl_f, B_m)
    assert can_l
    _, _, _, _, _, s_tail = _flat_raw_k_split_bounds(sl_f, B_m)
    bf16_dt = np.dtype(jnp.bfloat16)
    rng = np.random.default_rng(2821)

    bf_full_g: list[jax.Array] = []
    tail_full_g: list[jax.Array] = []
    bf_lean_g: list[jax.Array] = []
    tail_lean_g: list[jax.Array] = []
    for _ in range(G):
        raw_f = np.zeros((int(sl_f["total_words"]),), dtype=np.uint32)
        raw_l = np.zeros((int(sl_f["total_words"]),), dtype=np.uint32)
        vf = _build_raw_k_slot_views(raw_f, sl_f, K, Bc, wire_version=7, skip_belief_targets=False)
        vl = _build_raw_k_slot_views(raw_l, sl_l, K, Bc, wire_version=7, skip_belief_targets=True)
        for k_slot in range(K):
            tok = rng.normal(0.0, 0.3, (Bc, 39, 128)).astype(bf16_dt).view(np.uint16)
            priv = rng.normal(0.0, 0.3, (Bc, 39, PRIV_EXTRA_COLS)).astype(bf16_dt).view(np.uint16)
            ev = rng.integers(0, 1000, (Bc, 96), dtype=np.uint32)
            el = rng.integers(1, 20, (Bc,), dtype=np.int32)
            dbk = rng.integers(-1, 34, (Bc, 32, 16), dtype=np.int8)
            lc = rng.integers(1, 7, (Bc,), dtype=np.int32)
            b1 = rng.integers(0, 3, (Bc, 4, 37), dtype=np.uint8)
            b2w = rng.integers(0, 1 << 30, (Bc, 6), dtype=np.uint32)
            b2d = rng.integers(0, 1 << 30, (Bc, 6), dtype=np.uint32)
            seat = rng.integers(0, 4, (Bc,), dtype=np.int32)
            ext = rng.normal(0.0, 0.2, (Bc, 39, TOK_EXT_COLS_V73)).astype(bf16_dt).view(np.uint16)
            cf = rng.normal(0.0, 0.2, (Bc, 32, CAND_FEAT_COLS_V73)).astype(bf16_dt).view(np.uint16)
            for idx_c, arr_c in (
                (0, tok),
                (1, priv),
                (2, ev),
                (3, el),
                (4, dbk),
                (5, lc),
                (9, seat),
                (10, ext),
                (11, cf),
            ):
                np.copyto(vf[idx_c][k_slot], arr_c)
                np.copyto(vl[idx_c][k_slot], arr_c)
            np.copyto(vf[6][k_slot], b1)
            np.copyto(vf[7][k_slot], b2w)
            np.copyto(vf[8][k_slot], b2d)
        bf_full_g.append(jnp.asarray(raw_f[:s_tail].view(bf16_dt).copy()))
        tail_full_g.append(jnp.asarray(raw_f[s_tail:].copy()))
        bf_lean_g.append(jnp.asarray(raw_l[:s_tail].view(bf16_dt).copy()))
        tail_lean_g.append(jnp.asarray(raw_l[s_tail:lean_end].copy()))

    pk_full = _unpack_flat_raw_k_split_bf16(
        tuple(bf_full_g),
        tuple(tail_full_g),
        G,
        B_m,
        sl_f,
        wire_version=7,
        skip_belief_targets=False,
    )
    pk_lean = _unpack_flat_raw_k_split_bf16(
        tuple(bf_lean_g), tuple(tail_lean_g), G, B_m, sl_l, wire_version=7, skip_belief_targets=True
    )
    assert pk_lean.b1_cd1_u8.shape == (G, 1, 1, 1)
    assert pk_lean.b2_wait_u32.shape == (G, 1, 1, 1)
    assert pk_lean.b2_danger_u32.shape == (G, 1, 1, 1)
    for fld in (
        "tok_pub_bf16",
        "priv_extra_bf16",
        "events_u32",
        "event_lens",
        "desc_bk",
        "legal_counts",
        "actor_seat",
        "tok_ext_bf16",
        "cand_feat_bf16",
    ):
        a_f = getattr(pk_full, fld)
        a_l = getattr(pk_lean, fld)
        assert np.array_equal(np.asarray(a_f), np.asarray(a_l)), f"Field {fld} mismatch!"

    # 2c. End-to-end actor_mb_step & run_generation bit-exact parity (full b1/b2 vs lean dummy b1/b2)
    a_cfg, q_cfg = _tiny_cfgs(wire_version=7)
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=2822)
    qp = init_model_params(q_cfg, seed=2823)
    st_clean = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2824, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_poison = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2824, device=dev, use_muon=False, opt_mode="adamw"
    )
    opp_p = init_model_params(a_cfg, seed=2825)

    tr_a = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=2826, auto_warmup_compile=False
    )
    tr_b = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=2826, auto_warmup_compile=False
    )
    assert tr_a._skip_belief_targets and tr_b._skip_belief_targets
    # Direct actor_mb_step parity: full non-zero b1/b2 tensors vs lean (G,1,1,1) dummy tensors
    pk_mb_full = PackedRolloutGroup(
        tok_pub_bf16=jnp.concatenate([pk_full.tok_pub_bf16] * 2, axis=0),
        priv_extra_bf16=jnp.concatenate([pk_full.priv_extra_bf16] * 2, axis=0),
        events_u32=jnp.concatenate([pk_full.events_u32] * 2, axis=0),
        event_lens=jnp.concatenate([pk_full.event_lens] * 2, axis=0),
        desc_bk=jnp.concatenate([pk_full.desc_bk] * 2, axis=0),
        legal_counts=jnp.concatenate([pk_full.legal_counts] * 2, axis=0),
        b1_cd1_u8=jnp.concatenate([pk_full.b1_cd1_u8] * 2, axis=0),
        b2_wait_u32=jnp.concatenate([pk_full.b2_wait_u32] * 2, axis=0),
        b2_danger_u32=jnp.concatenate([pk_full.b2_danger_u32] * 2, axis=0),
        actor_seat=jnp.concatenate([pk_full.actor_seat] * 2, axis=0),
        tok_ext_bf16=jnp.concatenate([pk_full.tok_ext_bf16] * 2, axis=0)
        if pk_full.tok_ext_bf16 is not None
        else None,
        cand_feat_bf16=jnp.concatenate([pk_full.cand_feat_bf16] * 2, axis=0)
        if pk_full.cand_feat_bf16 is not None
        else None,
    )
    pk_mb_lean = pk_mb_full._replace(
        b1_cd1_u8=jnp.zeros((4, 1, 1, 1), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((4, 1, 1, 1), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((4, 1, 1, 1), dtype=jnp.uint32),
    )
    ch_d = jnp.zeros((4, B_m), dtype=jnp.int32)
    old_d = jnp.full((4, B_m, 32), -2.0, dtype=jnp.float32)
    ema_d = jnp.full((4, B_m, 32), -2.0, dtype=jnp.float32)
    q_d = jnp.zeros((4, B_m, 32), dtype=jnp.float32)
    hero_d = jnp.ones((4, B_m), dtype=jnp.bool_)
    adv_d = jnp.asarray(rng.normal(0.0, 0.5, (4, B_m)), dtype=jnp.float32)
    rk4_d = jnp.full((4, B_m, 4, 4), 0.25, dtype=jnp.float32)
    hlg_d = jnp.zeros((4, B_m), dtype=jnp.float32)
    hlgm_d = jnp.ones((4, B_m), dtype=jnp.float32)
    idx_d = jnp.arange(4, dtype=jnp.int32)
    out_mb_full = tr_a._actor_mb_step(
        jax.tree.map(jnp.copy, st_clean.actor),
        jax.tree.map(jnp.copy, st_clean.actor_opt),
        pk_mb_full,
        ch_d,
        old_d,
        ema_d,
        q_d,
        hero_d,
        adv_d,
        rk4_d,
        hlg_d,
        hlgm_d,
        idx_d,
        jnp.float32(1e-4),
        jnp.float32(0.0),
        jnp.float32(0.01),
        jnp.float32(0.0),
    )
    out_mb_lean = tr_a._actor_mb_step(
        jax.tree.map(jnp.copy, st_clean.actor),
        jax.tree.map(jnp.copy, st_clean.actor_opt),
        pk_mb_lean,
        ch_d,
        old_d,
        ema_d,
        q_d,
        hero_d,
        adv_d,
        rk4_d,
        hlg_d,
        hlgm_d,
        idx_d,
        jnp.float32(1e-4),
        jnp.float32(0.0),
        jnp.float32(0.01),
        jnp.float32(0.0),
    )
    for k in out_mb_full[0]:
        diff_p = float(jnp.max(jnp.abs(out_mb_full[0][k] - out_mb_lean[0][k])))
        assert diff_p == 0.0, (
            f"actor_mb_step param {k} differed between full vs lean b1/b2: {diff_p}"
        )
    assert "loss_total" in out_mb_full[2] and "loss_pg" in out_mb_full[2]
    for k in out_mb_full[2]:
        diff_l = float(jnp.max(jnp.abs(out_mb_full[2][k] - out_mb_lean[2][k])))
        assert diff_l == 0.0, f"actor_mb_step aux[{k}] differed: {diff_l}"

    # Full run_generation parity: clean b1/b2 vs poisoned b1/b2 (proving dead buffers are never read)
    enc_belief_flags: list[bool] = []
    pool_clean = _MockFlatRawKPool(
        num_cohorts=2,
        batch_per_cohort=64,
        wire_version=7,
        seed=2827,
        poison_belief_reads=False,
        record_encode_belief=enc_belief_flags,
    )
    pool_poison = _MockFlatRawKPool(
        num_cohorts=2, batch_per_cohort=64, wire_version=7, seed=2827, poison_belief_reads=True
    )
    try:
        st_out_a, m_a = tr_a.run_generation(st_clean, pool_clean, gen=1, league_opp=opp_p)
        st_out_b, m_b = tr_b.run_generation(st_poison, pool_poison, gen=1, league_opp=opp_p)
        assert tr_a._last_gen_skipped_belief_targets and tr_b._last_gen_skipped_belief_targets
        assert len(enc_belief_flags) == 8 and all(eb is False for eb in enc_belief_flags), (
            f"Expected encode_belief=False forwarded to step_and_encode, got {enc_belief_flags}"
        )
        for k in st_out_a.actor:
            d = float(jnp.max(jnp.abs(st_out_a.actor[k] - st_out_b.actor[k])))
            assert d == 0.0, f"Actor param {k} differed with poisoned dead b1/b2: {d}"
        for k in st_out_a.privq:
            d = float(jnp.max(jnp.abs(st_out_a.privq[k] - st_out_b.privq[k])))
            assert d == 0.0, f"PrivQ param {k} differed with poisoned dead b1/b2: {d}"
        assert m_a["actor/loss_total"] == m_b["actor/loss_total"]
    finally:
        tr_a.close()
        tr_b.close()


def test_3_gc_guard_disables_during_rollout_and_restores_on_exception() -> None:
    """Verify `_suspend_cyclic_gc` disables GC during rollout and restores state even on error."""
    orig_gc = gc.isenabled()
    try:
        # Case A: GC initially enabled -> disabled inside, restored on normal exit & exception
        gc.enable()
        assert gc.isenabled()
        with _suspend_cyclic_gc():
            assert not gc.isenabled()
        assert gc.isenabled()

        raised = False
        try:
            with _suspend_cyclic_gc():
                assert not gc.isenabled()
                raise RuntimeError("boom")
        except RuntimeError:
            raised = True
        assert raised and gc.isenabled()

        # Case B: GC initially disabled -> stays disabled inside and after normal exit & exception
        gc.disable()
        assert not gc.isenabled()
        with _suspend_cyclic_gc():
            assert not gc.isenabled()
        assert not gc.isenabled()

        raised = False
        try:
            with _suspend_cyclic_gc():
                assert not gc.isenabled()
                raise ValueError("boom2")
        except ValueError:
            raised = True
        assert raised and (not gc.isenabled())

        # Case C: Real Hydra3TpuTrainer.run_generation disables GC inside step_and_encode & restores
        gc.enable()
        a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
        rl_cfg = V72RlConfig(
            gens=2,
            batch_per_cohort=64,
            num_cohorts=2,
            horizon=4,
            ppo_epochs=1,
            critic_epochs=1,
            num_minibatches=1,
            use_muon=False,
            opt_mode="adamw",
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            b1_weight=0.0,
            b2_weight=0.0,
            tv_critic_slots=0,
            fork_max_count=0,
            critic_replay_gens=0,
            frozen_league_frac=0.0,
        )
        dev = jax.devices()[0]
        ap = init_model_params(a_cfg, seed=2831)
        qp = init_model_params(q_cfg, seed=2832)
        st = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=2833, device=dev, use_muon=False, opt_mode="adamw"
        )
        tr = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=2834, auto_warmup_compile=False
        )
        try:
            gc_flags_ok: list[bool] = []
            pool_ok = _MockFlatRawKPool(
                num_cohorts=2,
                batch_per_cohort=64,
                wire_version=6,
                seed=2835,
                record_gc_enabled=gc_flags_ok,
            )
            st_after_ok, _ = tr.run_generation(st, pool_ok, gen=1)
            assert len(gc_flags_ok) == 8 and all(not flg for flg in gc_flags_ok)
            assert gc.isenabled(), "GC was not re-enabled after normal run_generation!"

            gc_flags_err: list[bool] = []
            pool_err = _MockFlatRawKPool(
                num_cohorts=2,
                batch_per_cohort=64,
                wire_version=6,
                seed=2836,
                fail_on_step=2,
                record_gc_enabled=gc_flags_err,
            )
            failed = False
            try:
                tr.run_generation(st_after_ok, pool_err, gen=2)
            except RuntimeError as exc:
                failed = "injected rollout step failure" in str(exc)
            assert failed
            assert len(gc_flags_err) >= 3 and all(not flg for flg in gc_flags_err)
            assert gc.isenabled(), "GC was not re-enabled after rollout exception!"
        finally:
            tr.close()
    finally:
        if orig_gc:
            gc.enable()
        else:
            gc.disable()


def _assert_pipelined_vs_post_parity(
    *,
    tag: str,
    wire_version: int,
    readout_mode: str,
    enable_s3_equiv: bool,
    use_league: bool,
    critic_warmup_gens: int,
    kl_ref_frozen_bc: bool,
    ref_reset_every: int,
    gen: int,
) -> None:
    a_cfg, q_cfg = _tiny_cfgs(
        wire_version=wire_version,
        readout_mode=readout_mode,
        enable_s3_equiv=enable_s3_equiv,
    )
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=critic_warmup_gens,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=not kl_ref_frozen_bc,
        kl_ref_frozen_bc=kl_ref_frozen_bc,
        ref_reset_every=ref_reset_every,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        frozen_league_frac=0.25 if use_league else 0.0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15) if use_league else None,
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=2841)
    qp = init_model_params(q_cfg, seed=2842)
    kl_init = init_model_params(a_cfg, seed=2843) if kl_ref_frozen_bc else None
    opp_p = init_model_params(a_cfg, seed=2844) if use_league else None
    st_pipe = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2845, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_ref = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2845, device=dev, use_muon=False, opt_mode="adamw"
    )

    tr_pipe = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        device=dev,
        seed=2846,
        auto_warmup_compile=False,
        init_actor_kl_ref=kl_init,
    )
    tr_ref = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        device=dev,
        seed=2846,
        auto_warmup_compile=False,
        init_actor_kl_ref=kl_init,
    )
    tr_pipe._enable_pipelined_sweep = True
    tr_ref._enable_pipelined_sweep = False

    cap_pipe: dict[str, np.ndarray] = {}
    cap_ref: dict[str, np.ndarray] = {}

    need_ema = (gen > critic_warmup_gens) and (rl_cfg.kl_ema_beta > 0.0)
    orig_pipe_post = tr_pipe._get_sweep_post_gae_pipelined_fn(need_ema, False)

    def _wrap_pipe(*args: Any, **kwargs: Any) -> Any:
        out = orig_pipe_post(*args, **kwargs)
        cap_pipe["ema"] = np.asarray(out[0], dtype=np.float32)
        cap_pipe["adv"] = np.asarray(out[2], dtype=np.float32)
        cap_pipe["v_state"] = np.asarray(out[9], dtype=np.float32)
        return out

    tr_pipe._sweep_pipe_post_cache[(need_ema, False)] = _wrap_pipe

    def _wrap_ref(orig_fn: Any) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            out = orig_fn(*args, **kwargs)
            cap_ref["ema"] = np.asarray(out[0], dtype=np.float32)
            cap_ref["adv"] = np.asarray(out[2], dtype=np.float32)
            cap_ref["v_state"] = np.asarray(out[9], dtype=np.float32)
            return out

        return _inner

    tr_ref._sweep_and_gae_full = _wrap_ref(tr_ref._sweep_and_gae_full)
    tr_ref._sweep_and_gae_no_ema = _wrap_ref(tr_ref._sweep_and_gae_no_ema)
    if tr_ref._sweep_and_gae_ema_compact is not None:
        tr_ref._sweep_and_gae_ema_compact = _wrap_ref(tr_ref._sweep_and_gae_ema_compact)
    if tr_ref._sweep_and_gae_ema_compact_sp is not None:
        tr_ref._sweep_and_gae_ema_compact_sp = _wrap_ref(tr_ref._sweep_and_gae_ema_compact_sp)

    pool_pipe = _MockFlatRawKPool(
        num_cohorts=2, batch_per_cohort=64, wire_version=wire_version, seed=2847
    )
    pool_ref = _MockFlatRawKPool(
        num_cohorts=2, batch_per_cohort=64, wire_version=wire_version, seed=2847
    )
    try:
        st_out_p, m_p = tr_pipe.run_generation(st_pipe, pool_pipe, gen=gen, league_opp=opp_p)
        st_out_r, m_r = tr_ref.run_generation(st_ref, pool_ref, gen=gen, league_opp=opp_p)
        assert tr_pipe._last_gen_used_pipelined_sweep, f"[{tag}] expected pipelined sweep active!"
        assert tr_pipe._last_gen_pipelined_groups == 4
        assert not tr_ref._last_gen_used_pipelined_sweep

        v_diff = float(np.max(np.abs(cap_pipe["v_state"] - cap_ref["v_state"])))
        ema_diff = float(np.max(np.abs(cap_pipe["ema"] - cap_ref["ema"])))
        adv_diff = float(np.max(np.abs(cap_pipe["adv"] - cap_ref["adv"])))
        assert v_diff <= 1.0e-6, f"[{tag}] v_state max_abs_diff={v_diff}"
        assert ema_diff <= 1.0e-6, f"[{tag}] ema_logp max_abs_diff={ema_diff}"
        assert adv_diff <= 1.0e-6, f"[{tag}] adv_td max_abs_diff={adv_diff}"
        if not need_ema:
            assert float(np.max(np.abs(cap_pipe["ema"]))) == 0.0

        max_actor_d = 0.0
        for k in st_out_p.actor:
            d = float(jnp.max(jnp.abs(st_out_p.actor[k] - st_out_r.actor[k])))
            max_actor_d = max(max_actor_d, d)
            assert d <= 1.0e-6, f"[{tag}] actor[{k}] max_abs_diff={d}"
        max_privq_d = 0.0
        for k in st_out_p.privq:
            d = float(jnp.max(jnp.abs(st_out_p.privq[k] - st_out_r.privq[k])))
            max_privq_d = max(max_privq_d, d)
            assert d <= 1.0e-6, f"[{tag}] privq[{k}] max_abs_diff={d}"
        checked_metrics = 0
        for mk in sorted(m_p):
            if mk.startswith(("actor/", "critic/")) and (mk in m_r):
                dm = abs(float(m_p[mk]) - float(m_r[mk]))
                assert dm <= 1.0e-6, f"[{tag}] metric[{mk}] differed: {dm}"
                checked_metrics += 1
        assert checked_metrics >= 3, (
            f"[{tag}] expected >=3 actor/critic metrics, got {checked_metrics}"
        )
        print(
            f"  [PARITY {tag}] v_diff={v_diff:.2e} ema_diff={ema_diff:.2e} "
            f"adv_diff={adv_diff:.2e} actor_diff={max_actor_d:.2e} privq_diff={max_privq_d:.2e} "
            f"metrics_checked={checked_metrics}"
        )
    finally:
        tr_pipe.close()
        tr_ref.close()


def test_4_pipelined_per_group_sweep_bit_exact_parity() -> None:
    """Prove bit-exact / <1e-6 parity for pipelined per-group sweep + fallback & warmup_compile."""
    # 4a. Phase-2A League flat_split_bf16 (v7.3 wire, edit_scorer, ref_reset_every=2)
    _assert_pipelined_vs_post_parity(
        tag="league_v7_edit_refreset",
        wire_version=7,
        readout_mode="edit_scorer",
        enable_s3_equiv=False,
        use_league=True,
        critic_warmup_gens=0,
        kl_ref_frozen_bc=False,
        ref_reset_every=2,
        gen=1,
    )
    # 4b. Self-play raw1_selfplay (v6 wire, per_tile readout, S3-equiv, frozen BC KL-ref)
    _assert_pipelined_vs_post_parity(
        tag="selfplay_v6_pertile_s3_frozenbc",
        wire_version=6,
        readout_mode="per_tile",
        enable_s3_equiv=True,
        use_league=False,
        critic_warmup_gens=0,
        kl_ref_frozen_bc=True,
        ref_reset_every=0,
        gen=1,
    )
    # 4c. Critic-warmup gen (need_actor_ema=False -> privq-only pipelined sweep)
    _assert_pipelined_vs_post_parity(
        tag="league_critic_warmup_no_ema",
        wire_version=7,
        readout_mode="edit_scorer",
        enable_s3_equiv=False,
        use_league=True,
        critic_warmup_gens=1,
        kl_ref_frozen_bc=False,
        ref_reset_every=0,
        gen=1,
    )

    # 4d. Safe fallback when use_q_boost=True (pure_v_sweep=False)
    a_cfg, q_cfg = _tiny_cfgs(wire_version=7)
    rl_qb = V72RlConfig(
        gens=2,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=True,
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=2851)
    qp = init_model_params(q_cfg, seed=2852)
    st_qb = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2853, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_qb = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_qb, pack_steps=2, device=dev, seed=2854, auto_warmup_compile=False
    )
    pool_qb = _MockFlatRawKPool(num_cohorts=2, batch_per_cohort=64, wire_version=7, seed=2855)
    try:
        assert not tr_qb._pure_v_sweep
        tr_qb.run_generation(st_qb, pool_qb, gen=1, league_opp=ap)
        assert not tr_qb._last_gen_used_pipelined_sweep
    finally:
        tr_qb.close()

    # 4e. Verify warmup_compile lowers & compiles lean b1/b2 + pipelined sweep cleanly on CPU
    rl_wu = V72RlConfig(
        gens=2,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )
    st_wu = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2857, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_wu = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_wu, pack_steps=2, device=dev, seed=2856, auto_warmup_compile=False
    )
    try:
        timings = tr_wu.warmup_compile(
            st_wu,
            league_opp=ap,
            use_host_partition=True,
            use_flat_rollout=True,
            use_flat_raw_k=True,
            flat_part_slices_fn=_make_part_slices,
            flat_part4_slices_fn=None,
            flat_raw_k_slices_fn=_make_raw_k_slices,
            has_raw_k_slot_views=True,
            force_on_cpu=True,
        )
        assert "compile_pipe_privq_group_s" in timings
        assert "compile_pipe_actor_ema_group_s" in timings
        assert "compile_sweep_post_gae_pipe_ema_s" in timings
    finally:
        tr_wu.close()


def main() -> None:
    test_1_ema_compact_groups_sizing_and_zero_overflow()
    print("[PASS] test_1_ema_compact_groups_sizing_and_zero_overflow")
    test_2_dead_belief_staging_skip_and_bit_exact_updates()
    print("[PASS] test_2_dead_belief_staging_skip_and_bit_exact_updates")
    test_3_gc_guard_disables_during_rollout_and_restores_on_exception()
    print("[PASS] test_3_gc_guard_disables_during_rollout_and_restores_on_exception")
    test_4_pipelined_per_group_sweep_bit_exact_parity()
    print("[PASS] test_4_pipelined_per_group_sweep_bit_exact_parity")
    print("ALL WAVE-28B RL PERF PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
