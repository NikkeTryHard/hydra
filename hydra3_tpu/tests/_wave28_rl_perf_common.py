from __future__ import annotations

# ruff: noqa: E402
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
    cur = ((cur + 1023) // 1024) * 1024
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


__all__ = [
    "CAND_FEAT_COLS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "TOK_EXT_COLS_V73",
    "_ROOT",
    "Any",
    "Hydra3TpuTrainer",
    "PackedRolloutGroup",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_MockFlatRawKPool",
    "_align128",
    "_build_ema_compact_indices",
    "_build_raw_k_slot_views",
    "_compute_ema_compact_groups",
    "_flat_raw_k_split_bounds",
    "_make_lean_raw_k_slices",
    "_make_part_slices",
    "_make_raw_k_slices",
    "_suspend_cyclic_gc",
    "_tiny_cfgs",
    "_unpack_flat_raw_k_split_bf16",
    "gc",
    "init_model_params",
    "jax",
    "jnp",
    "make_initial_train_state",
    "np",
    "os",
    "sys",
]
