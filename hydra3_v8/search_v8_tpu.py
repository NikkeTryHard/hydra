"""Hydra3 v8 Clean Minimal God-Equation Full-Kyoku CRN Search Engine (TPU v6e-1).

Flat KL-anchored full-kyoku CRN rollout search:
    Q_hat_CRN(a) = sum_k w[k] * V_GRP(Rollout_{pi_{k % P}}(a; world_k)) / sum_k w[k]
    a*           = argmax_{a in A_cand} [ Q_hat_CRN(a) + tau * log pi_0(a) ]

Invariants: blind-policy full-kyoku rollouts to terminal latch, fail-fast H3GRP2 V_GRP
(zero analytical fallback / neural open-leaf critic), and 1-to-3 checkpoint portfolio
partitioned by world (`k % P`) so every candidate faces identical `(world, policy)` pairs.
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import re
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as cf_wait
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hydra3_v8._runtime import (
    INFONCE_G_BUCKETS,
    FlatPubLayout,
    PlannedWave,
    align_residual_cv_to_candidates_np,
    apply_prior_kl_floor_np,
    apply_root_agari_and_twin_gate_np,
    asympcs_prune_survivors,
    build_ext_eval_config,
    build_shortlist_np,
    build_v8_summary_dict,
    complete_deferred_rank_cube_stage1_np,
    create_belief_search_pool,
    detect_oorasu_4th_must_push_np,
    detect_pool_num_slots,
    detect_s4w_roots_np,
    ensure_tpu_import_path,
    extract_shortlist_has_non_discard_np,
    extract_shortlist_tile_faces_np,
    extract_top2_cand_tile_mask_np,
    fetch_hero_riichi_snaps,
    load_ckpt_cfg,
    load_tpu_search_models,
    load_wave_ragged_compat,
    make_root_actor_wrapper,
    make_sb_actor_wrapper,
    pack_coalesced_flat_pub_u32,
    paired_crn_se_vs_prior_np,
    parse_dep_phys_gamma,
    pick_bucket,
    plan_adaptive_k_stages,
    plan_model_grouped_crn_waves,
    prefetch_d2h,
    print_tick_progress,
    print_v8_summary,
    recompress_rank_cube_stage2_survivors_np,
    resolve_b2_logit_bias,
    resolve_flat_pub_layout,
    resolve_rollout_wave_cap,
    resolve_vgrp_ckpt_path,
    sample_hard_worlds,
    sample_raw_proposal_worlds,
    score_worlds_infonce_batched,
    select_hard_turn_shortlists_np,
    validate_v8_config,
    warmup_loaded_tpu_models,
    weighted_pair_se_np,
)
from hydra3_v8.grpd_sysrs_margin import certify_constant_sum_margin_gate_np
from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    VALID_PROPOSAL_MODES,
    VALID_RESAMPLERS,
    derive_joint_root_seed_u64,
    resolve_proposal_mode,
    resolve_resampler,
)
from hydra3_v8.safe_adapt_mp_pikl import select_mp_leakage_pikl_action_np

_VALID_OPP_TYPES: tuple[str, ...] = ("mortal0308", "epsilon760", "hydra711", "v72")
_XPROF_START_TICK: int = 25
_XPROF_STOP_TICK: int = 45
_MASK64: int = (1 << 64) - 1
_TAIL_COALESCE_MAX_ACT: int = 256
_TAIL_COALESCE_MAX_PUB: int = 256
_TAIL_COALESCE_MAX_SUM: int = 1024
_TOK_HERO_SEAT_ROW: int = 34

os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")


def _default_fuse_portfolio_waves() -> bool:
    raw = os.environ.get("HYDRA3_V8_FUSE_PORTFOLIO_WAVES", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_FAST_STEP_POOL_LOCK = threading.Lock()
_ACTIVE_FAST_STEP_POOLS: dict[int, tuple[tuple[tuple[int, ...], tuple[float, ...]], int]] = {}


def _acquire_fast_step_pool(
    sp_id: int, cfg_key: tuple[tuple[int, ...], tuple[float, ...]]
) -> tuple[bool, bool]:
    """Claim `(buckets, payoff)` on a shared `BeliefSearchPool` without clobbering live owners.

    Returns `(allowed, need_configure)`. When another live `V8SearchEngine` already configured a
    different `(buckets, payoff)` on the same `sp_id`, returns `(False, False)` so the caller falls
    back cleanly to explicit `step_wave_and_pack_pub`.
    """
    with _FAST_STEP_POOL_LOCK:
        entry = _ACTIVE_FAST_STEP_POOLS.get(sp_id)
        if entry is None:
            _ACTIVE_FAST_STEP_POOLS[sp_id] = (cfg_key, 1)
            return True, True
        existing_key, ref_cnt = entry
        if existing_key != cfg_key:
            return False, False
        _ACTIVE_FAST_STEP_POOLS[sp_id] = (existing_key, ref_cnt + 1)
        return True, False


def _release_fast_step_pool(sp_id: int, cfg_key: tuple[tuple[int, ...], tuple[float, ...]]) -> None:
    with _FAST_STEP_POOL_LOCK:
        entry = _ACTIVE_FAST_STEP_POOLS.get(sp_id)
        if entry is None or entry[0] != cfg_key:
            return
        if entry[1] <= 1:
            _ACTIVE_FAST_STEP_POOLS.pop(sp_id, None)
        else:
            _ACTIVE_FAST_STEP_POOLS[sp_id] = (entry[0], entry[1] - 1)


def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def derive_anti_gridlock_root_seed(
    base_seed: int,
    root_copy_id: int,
    hero_seat: int,
    root_step: int = 0,
) -> int:
    """Derive deterministic cohort-merge-invariant uint64 root seed breaking 3v1 seat symmetry."""
    h = _splitmix64(int(base_seed) & _MASK64)
    h = _splitmix64(h ^ (int(root_copy_id) & _MASK64))
    h = _splitmix64(h ^ ((int(hero_seat) & 0x3) * 0x9E3779B97F4A7C15))
    h = _splitmix64(h ^ (int(root_step) & _MASK64))
    return int(h)


def _softmax_strict_pos_f64(log_probs: np.ndarray) -> np.ndarray:
    """Compute strictly positive FP64 simplex softmax summing to 1.0 over survivors."""
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 1 or lp.size < 1 or not bool(np.all(np.isfinite(lp))):
        raise ValueError(f"log_probs must be finite 1D array, got shape={lp.shape}")
    shifted = lp - float(np.max(lp))
    # Clamp extreme underflow tail to -700 (exp(-700) ~ 9.86e-305 > 0) so every survivor
    # keeps strictly positive support while exact FP64 probabilities stay unchanged for real gaps.
    ex = np.exp(np.maximum(shifted, -700.0))
    p = np.asarray(ex / float(np.sum(ex)), dtype=np.float64)
    tot = float(np.sum(p))
    if tot != 1.0:
        p = np.asarray(p / tot, dtype=np.float64)
    return p


def _sample_categorical_f64(pi: np.ndarray, seed: int) -> int:
    """Exact inverse-CDF categorical sample from valid FP64 simplex `pi` using `seed`."""
    p = np.asarray(pi, dtype=np.float64)
    pos = np.flatnonzero(p > 0.0)
    if pos.size == 0:
        raise ValueError("Cannot sample from empty/zero probability vector")
    last = int(pos[-1])
    cdf = np.cumsum(p)
    cdf[last:] = 1.0
    u_r = float((_splitmix64(int(seed) & _MASK64) >> 11) * (1.0 / 9007199254740992.0))
    return min(int(np.searchsorted(cdf, u_r, side="right")), last)


def _extract_hero_seats_from_tok_np(tok_hard: np.ndarray) -> np.ndarray:
    """Decode fallback Hero seat index in `[0, 3]` from token row 34 (`init_wind` / `seat_wind`).

    Row 34 cols `8..11` encode `init_wind`, a table-wide hanchan seat bijection across `[0, 3]`
    (falling back to `seat_wind` cols `4..7`). Live C++ `SearchSlotBank` runs overwrite this with
    exact `sv["root_seat"]` (`current_player & 3`) in `_run_wave_scheduler._finish`; this decoder
    serves as the deterministic fallback when `sv["root_seat"]` is absent (e.g., mocked pools).
    """
    tok = np.asarray(tok_hard)
    n_h = int(tok.shape[0])
    out = np.zeros((n_h,), dtype=np.int32)
    if n_h == 0 or tok.ndim != 3 or tok.shape[1] <= _TOK_HERO_SEAT_ROW or tok.shape[2] < 12:
        return out
    row = tok[:, _TOK_HERO_SEAT_ROW, 4:12]
    if row.dtype == np.uint16:
        row_f = (row.astype(np.uint32) << np.uint32(16)).view(np.float32)
    else:
        row_f = row.astype(np.float32, copy=False)
    init_w = row_f[:, 4:8]
    seat_w = row_f[:, 0:4]
    has_init = np.max(init_w, axis=1) > 0.5
    has_seat = np.max(seat_w, axis=1) > 0.5
    out = np.where(
        has_init,
        np.argmax(init_w, axis=1),
        np.where(has_seat, np.argmax(seat_w, axis=1), 0),
    ).astype(np.int32)
    return out


def _select_halving_survivors_np(
    s: np.ndarray,
    scores: np.ndarray,
    keep: int,
    *,
    pin_incumbent: bool,
    q_opps_w: np.ndarray | None = None,
    w_c: np.ndarray | None = None,
    mp_pikl_leak_weight: float = 0.0,
    margin_gate_tau_m: float = -1.0,
) -> np.ndarray:
    """Pick top-`keep` halving survivors with optional leakage-aware ranking and incumbent pin."""
    eff_scores = np.asarray(scores, dtype=np.float64)
    admissible_order: np.ndarray | None = None
    if (
        q_opps_w is not None
        and w_c is not None
        and (mp_pikl_leak_weight > 0.0 or margin_gate_tau_m >= 0.0)
        and s.size > 0
    ):
        qow = np.asarray(q_opps_w, dtype=np.float64)
        if qow.ndim != 3 or qow.shape[0] != 3 or qow.shape[1] != int(s.size):
            raise RuntimeError(
                f"Stage-1 q_opps_w shape {qow.shape} incompatible with survivors {s.shape}"
            )
        if not bool(np.all(np.isfinite(qow))):
            raise RuntimeError(
                "Stage-1 q_opps_w contains non-finite values (missing or unpopulated leaf_util4)."
            )
        inc_matches = np.flatnonzero(s == 0)
        inc_pos = int(inc_matches[0]) if inc_matches.size > 0 else 0
        ww = np.asarray(w_c, dtype=np.float64)
        p_w = ww / float(np.sum(ww))
        q_opps_s1 = np.asarray(qow @ p_w, dtype=np.float64)
        dq_pos = np.maximum(0.0, q_opps_s1 - q_opps_s1[:, inc_pos : inc_pos + 1])
        if margin_gate_tau_m >= 0.0:
            # Exact Corollary 5 margin deficit matching `certify_constant_sum_margin_gate_np`.
            m_hat_s1 = np.sum(dq_pos, axis=0)
            m_hat_s1[inc_pos] = 0.0
            adm = m_hat_s1 <= float(margin_gate_tau_m)
            order_idx = sorted(
                range(int(s.size)),
                key=lambda i: (0 if bool(adm[i]) else 1, -float(eff_scores[i]), i),
            )
            admissible_order = np.asarray(order_idx[:keep], dtype=np.intp)
        elif mp_pikl_leak_weight > 0.0:
            # Exact max-opponent leakage penalty matching `select_mp_leakage_pikl_action_np`.
            leak_s1 = np.max(dq_pos, axis=0)
            leak_s1[inc_pos] = 0.0
            eff_scores = eff_scores - float(mp_pikl_leak_weight) * leak_s1
    if admissible_order is not None:
        chosen = s[admissible_order]
    else:
        chosen = s[np.argsort(-eff_scores, kind="stable")[:keep]]
    if pin_incumbent and chosen.size > 0 and (0 in s) and (0 not in chosen):
        chosen = chosen.copy()
        chosen[-1] = np.int32(0)
    return np.sort(chosen).astype(np.int32)


def _resolve_progress_log_every(cohort_batch: int, log_every: int = 50) -> int:
    """Adjust default 50-tick progress cadence to 25 ticks at `cohort_batch >= 1024`."""
    le = max(1, int(log_every))
    if int(cohort_batch) >= 1024 and le == 50:
        return 25
    return le


def _make_root_copy_id(cohort_idx: int, lane_id: int, seq_c: int) -> int:
    """Deterministic collision-free 31-bit CRN `copy_idx` invariant to cohort merging."""
    return ((int(cohort_idx) & 1) << 30) | ((int(lane_id) & 0xFFF) << 18) | (int(seq_c) & 0x3FFFF)


def _concat_pad_hero_arrays(
    arrays: Sequence[np.ndarray],
    counts: Sequence[int],
    b_pad: int,
    pad_val: float = 0,
) -> np.ndarray:
    """Concatenate per-cohort `[n_c, ...]` hero slices along axis 0 and pad to `b_pad`."""
    first = np.asarray(arrays[0])
    out = np.empty((int(b_pad), *first.shape[1:]), dtype=first.dtype)
    off = 0
    for arr, n_c in zip(arrays, counts):
        if n_c > 0:
            out[off : off + n_c] = np.asarray(arr)[:n_c]
            off += n_c
    if off < int(b_pad):
        out[off:] = pad_val
    return out


@dataclass(frozen=True)
class V8SearchConfig:
    """Zero-bloat configuration for Hydra3 v8 flat KL-anchored CRN search."""

    cand_ckpt: str
    opp_ckpt: str
    tables_dir: str = "mahcu/assets"
    rollout_ckpts: str = ""
    vgrp_ckpt: str = ""
    opp_type: str = "mortal0308"
    opp_fp32: bool = False
    wire_version: int = 6
    games: int = 2048
    cohort_batch: int = 1024
    seed: int = 91000
    k_worlds: int = 64
    shortlist_m: int = 4
    tau: float = 0.025
    margin_thr: float = 2.0
    threat_margin_thr: float = -1.0
    hard_gate_threat_only: bool = False
    hard_gate_b2_danger_thr: float = 0.0
    hard_gate_exclude_calm_hero_rc: bool = False
    inject_safe_shortlist: bool = False
    stratify_defensive: bool = False
    collapse_red5_dominated: bool = False
    prior_kl_floor: float = 0.0
    oorasu_4th_kl_guard: bool = False
    min_prior: float = 0.01
    max_rollout_ply: int = 256
    seq_halving: bool = False
    agari_certified: bool = True
    sqmc_stage0: bool = False
    cube_compress: bool = False
    constructive_tenpai: bool = False
    proposal_mode: str = ""
    resampler: str = ""
    use_residual_cv: bool = False
    lpl_calib_json: str = ""
    joint_dfa_mode: str = "scarcity_imh"
    adaptive_k: bool = False
    adaptive_alpha: float = 0.05
    adaptive_k_min: int = 32
    safebayes_eta: float = 0.0
    safebayes_eps: float = 1.0e-4
    safebayes_ess_floor: float = 0.25
    infonce_ckpt: str = ""
    k_prop: int = 192
    infonce_temp: float = 1.0
    dep_phys_gamma: tuple[float, ...] = ()
    bernoulli_ep_tau: float = 0.0
    bernoulli_ep_eta: float = 0.70
    bernoulli_ep_include_tenpai: bool = False
    mp_pikl_tau: float = 0.0
    mp_pikl_leak_weight: float = 0.0
    mp_pikl_deterministic: bool = False
    margin_gate_tau_m: float = -1.0
    ggse_eps: float = 0.0
    oracle_belief: bool = False
    num_threads: int = 18
    json_out: str = ""
    profile_xprof_dir: str = ""
    fuse_portfolio_waves: bool = field(default_factory=_default_fuse_portfolio_waves)
    per_root_s1_s2_overlap: bool = True
    s2_overlap_min_roots_s4w: int = 16
    s2_overlap_min_roots_e1: int = 32
    hard_root_accum_min: int = 0
    hard_root_accum_max_ticks: int = 8
    packed_tok_pub: bool = False

    def __post_init__(self) -> None:
        if getattr(self, "cohort_batch", None) is None:
            g = int(self.games)
            eff = 1024 if g >= 2048 else min(1024, max(1, g // 2))
            object.__setattr__(self, "cohort_batch", eff)
        object.__setattr__(self, "dep_phys_gamma", parse_dep_phys_gamma(self.dep_phys_gamma))

    def ext_opp_type(self) -> str:
        ot = str(self.opp_type).strip().lower()
        return "v71" if ot == "hydra711" else ot

    def portfolio_paths(self) -> tuple[str, ...]:
        return parse_rollout_portfolio(self.cand_ckpt, self.rollout_ckpts)

    def validate(self) -> None:
        validate_v8_config(self, _VALID_OPP_TYPES)
        _validate_anti_gridlock_params(
            mp_pikl_tau=self.mp_pikl_tau,
            mp_pikl_leak_weight=self.mp_pikl_leak_weight,
            margin_gate_tau_m=self.margin_gate_tau_m,
            ggse_eps=self.ggse_eps,
        )


@dataclass(frozen=True)
class V8SearchDecision:
    """Output of the Hydra v8 God Equation selection operator for one root infoset."""

    best_m: int
    q_bar: np.ndarray
    scores: np.ndarray
    crn_se: float
    jensen_gap: float
    ess_ratio: float


@dataclass
class V8SearchTelemetry:
    """Running search counters emitted in logs and canonical ClearML JSON."""

    decision_turns: int = 0
    forced_turns: int = 0
    hard_turns: int = 0
    search_overrides: int = 0
    safe_shortlist_injections: int = 0
    latched_lanes: int = 0
    total_lanes: int = 0
    open_leaf_vgrp_evals: int = 0
    rollout_waves: int = 0
    rollout_plies_sum: int = 0
    ess_ratio_sum: float = 0.0
    jensen_gap_sum: float = 0.0
    crn_se_sum: float = 0.0
    infonce_ess_sum: float = 0.0
    infonce_roots: int = 0
    riichi_invalid_worlds: int = 0
    world_fallback_roots: int = 0
    adaptive_k_worlds_used_sum: int = 0
    safebayes_riichi_roots: int = 0
    safebayes_ess_ratio_sum: float = 0.0
    safebayes_eta_eff_sum: float = 0.0
    safebayes_invalid_cidx: int = 0
    joint_dfa_roots: int = 0
    joint_dfa_accept_rate_sum: float = 0.0
    joint_dfa_fallbacks: int = 0
    joint_dfa_active_modes_total: int = 0
    mis_roots: int = 0
    mis_dead_ends: int = 0
    mis_in_e_count: int = 0
    mis_in_v_count: int = 0
    cube_ess_slot_sum: float = 0.0
    cube_ess_hidden_sum: float = 0.0
    cube_ess_roots: int = 0
    bernoulli_ep_roots: int = 0
    bernoulli_ep_kl_sum: float = 0.0
    bernoulli_ep_tr_hits: int = 0
    bernoulli_ep_ess_ratio_sum: float = 0.0
    mp_pikl_roots: int = 0
    mp_pikl_kl_sum: float = 0.0
    mp_pikl_leak_sum: float = 0.0
    mp_pikl_stoch_flips: int = 0
    margin_gate_roots: int = 0
    margin_gate_blocks: int = 0
    margin_gate_stoch_flips: int = 0
    ggse_roots: int = 0
    ggse_stoch_flips: int = 0

    def to_dict(self) -> dict[str, Any]:
        dec, hard = max(self.decision_turns, 1), max(self.hard_turns, 1)
        eval_hard = max(self.hard_turns - self.world_fallback_roots, 0)
        eval_hard_d = max(eval_hard, 1)
        lanes, waves = max(self.total_lanes, 1), max(self.rollout_waves, 1)
        sb_r = self.safebayes_riichi_roots
        jdfa_r = self.joint_dfa_roots
        mis_r = self.mis_roots
        cess_r = self.cube_ess_roots
        bep_r = self.bernoulli_ep_roots
        mp_r = self.mp_pikl_roots
        mg_r = self.margin_gate_roots
        ggse_r = self.ggse_roots
        out = {
            k: v
            for k, v in asdict(self).items()
            if (not k.endswith("_sum"))
            and (jdfa_r > 0 or not k.startswith("joint_dfa_"))
            and (mis_r > 0 or not k.startswith("mis_"))
            and (cess_r > 0 or not k.startswith("cube_ess_"))
            and (bep_r > 0 or not k.startswith("bernoulli_ep_"))
            and (mp_r > 0 or not k.startswith("mp_pikl_"))
            and (mg_r > 0 or not k.startswith("margin_gate_"))
            and (ggse_r > 0 or not k.startswith("ggse_"))
        }
        out.update(
            hard_turn_rate=self.hard_turns / float(dec),
            search_override_rate=self.search_overrides / float(hard),
            search_override_all_rate=self.search_overrides / float(dec),
            latch_frac=self.latched_lanes / float(lanes),
            mean_rollout_plies=self.rollout_plies_sum / float(waves),
            ess_ratio=(self.ess_ratio_sum / float(eval_hard_d)) if eval_hard > 0 else 1.0,
            jensen_gap=(self.jensen_gap_sum / float(eval_hard_d)) if eval_hard > 0 else 0.0,
            crn_se=(self.crn_se_sum / float(eval_hard_d)) if eval_hard > 0 else 0.0,
            infonce_ess_frac=(
                self.infonce_ess_sum / float(self.infonce_roots) if self.infonce_roots > 0 else 1.0
            ),
            mean_k_used=(
                self.adaptive_k_worlds_used_sum / float(eval_hard_d) if eval_hard > 0 else 0.0
            ),
            safebayes_ess_ratio=(self.safebayes_ess_ratio_sum / float(sb_r) if sb_r > 0 else 1.0),
            safebayes_eta_eff=(self.safebayes_eta_eff_sum / float(sb_r) if sb_r > 0 else 0.0),
        )
        if jdfa_r > 0:
            out.update(
                joint_dfa_accept_rate=self.joint_dfa_accept_rate_sum / float(jdfa_r),
                joint_dfa_active_modes_mean=self.joint_dfa_active_modes_total / float(jdfa_r),
            )
        if cess_r > 0:
            out.update(
                cube_ess_slot=self.cube_ess_slot_sum / float(cess_r),
                cube_ess_hidden=self.cube_ess_hidden_sum / float(cess_r),
            )
        if bep_r > 0:
            out.update(
                bernoulli_ep_kl_mean=self.bernoulli_ep_kl_sum / float(bep_r),
                bernoulli_ep_tr_hit_rate=self.bernoulli_ep_tr_hits / float(bep_r),
                bernoulli_ep_ess_ratio_mean=self.bernoulli_ep_ess_ratio_sum / float(bep_r),
            )
        if mp_r > 0:
            out.update(
                mp_pikl_kl_mean=self.mp_pikl_kl_sum / float(mp_r),
                mp_pikl_leak_mean=self.mp_pikl_leak_sum / float(mp_r),
            )
        if mg_r > 0:
            out.update(
                margin_gate_block_rate=self.margin_gate_blocks / float(mg_r),
            )
        return out


def parse_rollout_portfolio(cand_ckpt: str, rollout_ckpts: str = "") -> tuple[str, ...]:
    """Parse 1-to-3 comma-separated rollout checkpoints; empty defaults to `(cand_ckpt,)`."""
    raw = [tok.strip() for tok in str(rollout_ckpts or "").split(",") if tok.strip()]
    if not raw:
        cand = str(cand_ckpt or "").strip()
        if not cand:
            raise ValueError("cand_ckpt must be non-empty when rollout_ckpts is empty")
        return (cand,)
    if len(raw) > 3:
        raise ValueError(f"--rollout-ckpts supports 1 to 3 checkpoints, got {len(raw)}")
    return tuple(raw)


def assign_world_portfolio_models(k_worlds: int, num_models: int) -> np.ndarray:
    """Assign world `k in [0, K)` to portfolio model `k % P`, invariant across candidates."""
    k_i, p_i = int(k_worlds), int(num_models)
    if k_i <= 0 or p_i <= 0:
        raise ValueError(f"k_worlds ({k_i}) and num_models ({p_i}) must both be positive")
    return (np.arange(k_i, dtype=np.int32) % p_i).astype(np.int32)


def build_shortlist(
    logits_32: np.ndarray,
    legal_count: int,
    shortlist_m: int,
    min_prior: float,
    mass_target: float = 0.98,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to `shortlist_m` top legal actions with prior >= `min_prior` covering mass."""
    return build_shortlist_np(logits_32, legal_count, shortlist_m, min_prior, mass_target)


def select_v8_search_action(
    log_pi_cands: np.ndarray,
    q_worlds: np.ndarray,
    w_worlds: np.ndarray,
    tau: float,
    *,
    prior_kl_floor: float = 0.0,
    ctrl_bank_mean: np.ndarray | None = None,
    ctrl_worlds: np.ndarray | None = None,
) -> V8SearchDecision:
    """Hydra v8 God Equation: `argmax_m [ E_w[Q(m, w)] + tau * log pi_0(m) ]`.

    Computes exact normalized CRN weighted returns plus `crn_se` of `Q[best_m] - Q[0]`,
    `jensen_gap = E_w[max_m Q_w] - max_m E_w[Q_w] >= 0`, and Kish `ess_ratio`.
    When `ctrl_bank_mean` (`[M]`) and `ctrl_worlds` (`[M, K]`) are supplied, evaluates
    Lean Theorem #115's exact finite-bank paired settlement residual estimator:
    `Q_hat(m) = ctrl_bank_mean[m] + sum_k p_w[k] * (Q(m, k) - ctrl_worlds[m, k])`.
    """
    lp = np.asarray(log_pi_cands, dtype=np.float64)
    qw = np.asarray(q_worlds, dtype=np.float64)
    ww = np.asarray(w_worlds, dtype=np.float64)
    tau_f = float(tau)
    if lp.ndim != 1 or lp.size < 1 or qw.ndim != 2 or qw.shape[0] != lp.size or qw.shape[1] < 1:
        raise ValueError(f"Shape mismatch: log_pi={lp.shape}, q_worlds={qw.shape}")
    if ww.ndim != 1 or ww.shape[0] != qw.shape[1]:
        raise ValueError(f"w_worlds shape {ww.shape} != (K={qw.shape[1]},)")
    if (not math.isfinite(tau_f)) or tau_f < 0.0:
        raise ValueError(f"tau must be finite and >= 0.0, got {tau!r}")
    if (not bool(np.all(np.isfinite(ww)))) or bool(np.any(ww < 0.0)) or float(np.sum(ww)) <= 0.0:
        raise ValueError("w_worlds must be finite, non-negative, and sum to > 0")
    if (ctrl_bank_mean is None) != (ctrl_worlds is None):
        raise ValueError("ctrl_bank_mean and ctrl_worlds must both be provided or both be None")

    lp_eff = apply_prior_kl_floor_np(lp, prior_kl_floor)
    p_w = ww / float(np.sum(ww))
    n_eff = 1.0 / max(float(np.sum(p_w * p_w)), 1.0e-30)
    if ctrl_bank_mean is not None and ctrl_worlds is not None:
        c_bar = np.asarray(ctrl_bank_mean, dtype=np.float64)
        cw = np.asarray(ctrl_worlds, dtype=np.float64)
        if c_bar.shape != lp.shape or cw.shape != qw.shape:
            raise ValueError(
                f"Control variate shape mismatch: c_bar={c_bar.shape}, cw={cw.shape}, "
                f"expected ({lp.shape}, {qw.shape})"
            )
        res_w = qw - cw
        q_bar = c_bar + (res_w @ p_w)
        scores = q_bar + tau_f * lp_eff
        best_m = int(np.argmax(scores))
        se = 0.0 if best_m == 0 else weighted_pair_se_np(res_w[best_m] - res_w[0], p_w, n_eff)
        q_eff = c_bar[:, None] + res_w
        jensen = max(0.0, float(np.dot(p_w, np.max(q_eff, axis=0))) - float(np.max(q_bar)))
        return V8SearchDecision(best_m, q_bar, scores, se, jensen, min(1.0, n_eff / qw.shape[1]))

    q_bar = qw @ p_w
    scores = q_bar + tau_f * lp_eff
    best_m = int(np.argmax(scores))

    se = 0.0 if best_m == 0 else weighted_pair_se_np(qw[best_m] - qw[0], p_w, n_eff)
    jensen = max(0.0, float(np.dot(p_w, np.max(qw, axis=0))) - float(np.max(q_bar)))
    return V8SearchDecision(best_m, q_bar, scores, se, jensen, min(1.0, n_eff / qw.shape[1]))


def _validate_anti_gridlock_params(
    *,
    mp_pikl_tau: float,
    mp_pikl_leak_weight: float,
    margin_gate_tau_m: float,
    ggse_eps: float,
) -> tuple[float, float, float, float]:
    """Validate 4-player 3v1 anti-gridlock hyperparameters and mutual exclusions."""
    for name, val in (
        ("--mp-pikl-tau", mp_pikl_tau),
        ("--mp-pikl-leak-weight", mp_pikl_leak_weight),
        ("--margin-gate-tau-m", margin_gate_tau_m),
        ("--ggse-eps", ggse_eps),
    ):
        if isinstance(val, (bool, np.bool_)):
            raise TypeError(f"{name} must be a real float, got bool")
    mp_tau = float(mp_pikl_tau)
    mp_leak = float(mp_pikl_leak_weight)
    mg_tau = float(margin_gate_tau_m)
    eps = float(ggse_eps)
    if (not math.isfinite(mp_tau)) or mp_tau < 0.0:
        raise ValueError(f"--mp-pikl-tau must be finite and >= 0.0, got {mp_pikl_tau!r}")
    if (not math.isfinite(mp_leak)) or mp_leak < 0.0:
        raise ValueError(
            f"--mp-pikl-leak-weight must be finite and >= 0.0, got {mp_pikl_leak_weight!r}"
        )
    if not math.isfinite(mg_tau):
        raise ValueError(f"--margin-gate-tau-m must be finite, got {margin_gate_tau_m!r}")
    if (not math.isfinite(eps)) or not (0.0 <= eps <= 1.0):
        raise ValueError(f"--ggse-eps must be finite and lie in [0.0, 1.0], got {ggse_eps!r}")
    if mp_tau > 0.0 and mg_tau >= 0.0:
        raise ValueError(
            "--mp-pikl-tau (> 0) and --margin-gate-tau-m (>= 0) are mutually exclusive"
        )
    if mp_leak > 0.0 and mp_tau <= 0.0:
        raise ValueError("--mp-pikl-leak-weight > 0 requires --mp-pikl-tau > 0")
    return mp_tau, mp_leak, mg_tau, eps


@dataclass(frozen=True)
class V8AntiGridlockSelection:
    """Output of final root action selection with optional MP-Leakage piKL / Margin Gate / GGSE."""

    decision: V8SearchDecision
    chosen_m: int
    policy: np.ndarray | None = None
    mode: str = "god_eq"
    kl_div: float = 0.0
    chosen_leakage: float = 0.0
    margin_gate_blocked: bool = False
    stoch_flipped: bool = False


def select_v8_final_action_with_anti_gridlock(
    log_pi_cands: np.ndarray,
    q_worlds: np.ndarray,
    w_worlds: np.ndarray,
    tau: float,
    *,
    q_opps_worlds: np.ndarray | None = None,
    incumbent_idx: int | None = None,
    mp_pikl_tau: float = 0.0,
    mp_pikl_leak_weight: float = 0.0,
    margin_gate_tau_m: float = -1.0,
    ggse_eps: float = 0.0,
    root_seed: int | None = None,
    prior_kl_floor: float = 0.0,
    ctrl_bank_mean: np.ndarray | None = None,
    ctrl_worlds: np.ndarray | None = None,
) -> V8AntiGridlockSelection:
    """Final survivor action selector with bit-exact default-off parity and 3v1 anti-gridlock.

    - Default-off (`mp_pikl_tau == 0`, `margin_gate_tau_m < 0`, `ggse_eps == 0`): delegates
      bit-identically to `select_v8_search_action` with zero extra allocations or RNG draws.
    - `mp_pikl_tau > 0`: uses audited `select_mp_leakage_pikl_action_np` for validated `q_tilde`
      and opponent `leakage`, then forms the continuous FP64 Boltzmann piKL distribution
      `pi_tilt proportional to pi_prior * exp(q_tilde / mp_pikl_tau)` (never collapsing back to
      un-tilted `pi_prior` when `max_adv <= 0`), optionally blended with `ggse_eps * pi_prior`.
    - `margin_gate_tau_m >= 0`: runs audited `certify_constant_sum_margin_gate_np` on the
      God-Equation KL-anchored scores `dec.scores` alongside `(q_opps, incumbent_idx, pi_prior,
      tau_m, ggse_eps)` and picks `a_cert` (if `ggse_eps == 0`) or samples from `pi_ggse`.
    - `ggse_eps > 0` alone: mixes `(1 - ggse_eps) * e_{a_det} + ggse_eps * pi_prior` cleanly.
    """
    mp_tau, mp_leak, mg_tau, eps = _validate_anti_gridlock_params(
        mp_pikl_tau=mp_pikl_tau,
        mp_pikl_leak_weight=mp_pikl_leak_weight,
        margin_gate_tau_m=margin_gate_tau_m,
        ggse_eps=ggse_eps,
    )
    dec = select_v8_search_action(
        log_pi_cands,
        q_worlds,
        w_worlds,
        tau,
        prior_kl_floor=prior_kl_floor,
        ctrl_bank_mean=ctrl_bank_mean,
        ctrl_worlds=ctrl_worlds,
    )
    if mp_tau == 0.0 and mg_tau < 0.0 and eps == 0.0:
        return V8AntiGridlockSelection(decision=dec, chosen_m=dec.best_m)

    lp_eff = apply_prior_kl_floor_np(np.asarray(log_pi_cands, dtype=np.float64), prior_kl_floor)
    pi_prior_s = _softmax_strict_pos_f64(lp_eff)
    m_surv = int(pi_prior_s.size)
    inc_pos = int(np.argmax(pi_prior_s)) if incumbent_idx is None else int(incumbent_idx)

    need_q_opps = (mp_leak > 0.0) or (mg_tau >= 0.0)
    q_opps_s: np.ndarray | None = None
    if need_q_opps:
        if q_opps_worlds is None:
            raise ValueError(
                "q_opps_worlds (from leaf_util4) is required when "
                "mp_pikl_leak_weight > 0 or margin_gate_tau_m >= 0"
            )
        ww = np.asarray(w_worlds, dtype=np.float64)
        k_w = int(ww.shape[0])
        qow = np.asarray(q_opps_worlds, dtype=np.float64)
        if qow.shape != (3, m_surv, k_w) or not bool(np.all(np.isfinite(qow))):
            raise ValueError(
                f"q_opps_worlds must be finite array of shape (3, {m_surv}, {k_w}), got {qow.shape}"
            )
        p_w = ww / float(np.sum(ww))
        q_opps_s = np.asarray(qow @ p_w, dtype=np.float64)

    if mp_tau > 0.0:
        res_mp = select_mp_leakage_pikl_action_np(
            pi_prior=pi_prior_s,
            q_hero=dec.q_bar,
            q_opps=q_opps_s,
            incumbent_idx=inc_pos,
            leakage_eta=mp_leak,
            pikl_lam=mp_tau,
            margin_gate=0.0,
            kl_budget_step=None,
            seed=None,
        )
        if res_mp.override_active:
            pi_tilt = res_mp.pi_out
            kl_tilt: float | None = float(res_mp.kl_div)
            det_tilt: int | None = int(res_mp.chosen_idx)
        else:
            # When `max_adv <= 0`, `select_mp_leakage_pikl_action_np` short-circuits to `pi_prior`.
            # Keep the continuous Boltzmann piKL tilt whenever `q_tilde` varies across survivors
            # so negative rollout Qs and penalized kingmakers stay suppressed (Defect #1).
            q_tilt = res_mp.q_tilde
            q_max = float(np.max(q_tilt))
            if q_max == float(np.min(q_tilt)):
                pi_tilt = pi_prior_s
                kl_tilt = 0.0
                det_tilt = int(res_mp.chosen_idx)
            else:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    u_tilt = np.maximum((q_tilt - q_max) / mp_tau, -700.0)
                pi_tilt = _softmax_strict_pos_f64(np.log(pi_prior_s) + u_tilt)
                kl_tilt = None
                det_tilt = None

        if eps > 0.0:
            pi_final = (1.0 - eps) * pi_tilt + eps * pi_prior_s
            tot_f = float(np.sum(pi_final))
            if tot_f != 1.0:
                pi_final = np.asarray(pi_final / tot_f, dtype=np.float64)
            pos_m = pi_final > 0.0
            kl_out = max(
                0.0,
                float(
                    np.sum(
                        np.where(
                            pos_m,
                            pi_final
                            * (np.log(np.where(pos_m, pi_final, 1.0)) - np.log(pi_prior_s)),
                            0.0,
                        )
                    )
                ),
            )
            det_mode = int(np.argmax(pi_final))
        else:
            pi_final = pi_tilt
            if kl_tilt is not None:
                kl_out = kl_tilt
            else:
                pos_m = pi_final > 0.0
                kl_out = max(
                    0.0,
                    float(
                        np.sum(
                            np.where(
                                pos_m,
                                pi_final
                                * (np.log(np.where(pos_m, pi_final, 1.0)) - np.log(pi_prior_s)),
                                0.0,
                            )
                        )
                    ),
                )
            det_mode = det_tilt if det_tilt is not None else int(np.argmax(pi_final))
        chosen_m = (
            _sample_categorical_f64(pi_final, root_seed) if root_seed is not None else det_mode
        )
        return V8AntiGridlockSelection(
            decision=dec,
            chosen_m=chosen_m,
            policy=pi_final,
            mode="mp_pikl",
            kl_div=kl_out,
            chosen_leakage=float(res_mp.leakage[chosen_m]),
            margin_gate_blocked=False,
            stoch_flipped=(chosen_m != det_mode),
        )

    if mg_tau >= 0.0:
        assert q_opps_s is not None
        res_mg = certify_constant_sum_margin_gate_np(
            q_hero=dec.scores,
            q_opps=q_opps_s,
            incumbent_idx=inc_pos,
            pi_prior=pi_prior_s,
            tau_m=mg_tau,
            ggse_eps=eps,
        )
        det_cert = int(res_mg.a_cert)
        if eps > 0.0:
            chosen_m = (
                _sample_categorical_f64(res_mg.pi_ggse, root_seed)
                if root_seed is not None
                else int(np.argmax(res_mg.pi_ggse))
            )
        else:
            chosen_m = det_cert
        return V8AntiGridlockSelection(
            decision=dec,
            chosen_m=chosen_m,
            policy=res_mg.pi_ggse,
            mode="margin_gate",
            kl_div=0.0,
            chosen_leakage=float(res_mg.m_hat[chosen_m]),
            margin_gate_blocked=bool(res_mg.raw_argmax_rejected),
            stoch_flipped=(chosen_m != det_cert),
        )

    pi_mix = eps * pi_prior_s
    pi_mix[dec.best_m] += 1.0 - eps
    tot_m = float(np.sum(pi_mix))
    if tot_m != 1.0:
        pi_mix = np.asarray(pi_mix / tot_m, dtype=np.float64)
    chosen_m = (
        _sample_categorical_f64(pi_mix, root_seed)
        if root_seed is not None
        else int(np.argmax(pi_mix))
    )
    return V8AntiGridlockSelection(
        decision=dec,
        chosen_m=chosen_m,
        policy=pi_mix,
        mode="ggse",
        kl_div=0.0,
        chosen_leakage=0.0,
        margin_gate_blocked=False,
        stoch_flipped=(chosen_m != dec.best_m),
    )


def _cpp_search_select_enabled(mext: Any, attr: str) -> bool:
    """Return True when compiled C++23 batched search selector `attr` is active on `mext`."""
    return (
        os.environ.get("HYDRA3_DISABLE_CPP_SEARCH_SELECT", "0") != "1"
        and mext is not None
        and hasattr(mext, attr)
    )


def _cpp_root_gate_enabled(mext: Any) -> bool:
    """Return True when compiled C++23 fused root-gate/shortlist batch op is active on `mext`."""
    return (
        os.environ.get("HYDRA3_DISABLE_CPP_ROOT_GATE", "0") != "1"
        and mext is not None
        and hasattr(mext, "gate_and_build_shortlists_batch")
    )


def _pack_search_select_batch(
    g_list: Sequence[int],
    h_lps: Sequence[np.ndarray],
    q_acc: Sequence[np.ndarray],
    weights: np.ndarray,
    surv_list: Sequence[np.ndarray],
    k_used_list: Sequence[int],
    k_max: int,
    *,
    q_opps_acc: Sequence[np.ndarray] | None = None,
    cv_bank_mean: Sequence[np.ndarray | None] | None = None,
    cv_sel: Sequence[np.ndarray | None] | None = None,
    check_q_opps_finite: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Pack ragged per-root search arrays into C-contiguous FP64/int32 C++ batch inputs."""
    g_cnt = len(g_list)
    m_max = max(int(h_lps[g].size) for g in g_list)
    log_pi_b = np.zeros((g_cnt, m_max), dtype=np.float64)
    q_b = np.zeros((g_cnt, m_max, k_max), dtype=np.float64)
    w_b = np.ascontiguousarray(weights[list(g_list), :k_max], dtype=np.float64)
    surv_b = np.full((g_cnt, m_max), -1, dtype=np.int32)
    cnt_b = np.empty((g_cnt,), dtype=np.int32)
    ku_b = np.empty((g_cnt,), dtype=np.int32)
    qo_b = np.zeros((g_cnt, 3, m_max, k_max), dtype=np.float64) if q_opps_acc is not None else None
    has_cv = (cv_bank_mean is not None) and (cv_sel is not None)
    cvm_b = np.zeros((g_cnt, m_max), dtype=np.float64) if has_cv else None
    cvw_b = np.zeros((g_cnt, m_max, k_max), dtype=np.float64) if has_cv else None
    for i, g in enumerate(g_list):
        lp_g = h_lps[g]
        m_g = int(lp_g.size)
        ku_g = int(k_used_list[i])
        s_g = surv_list[g]
        ns = int(s_g.size)
        log_pi_b[i, :m_g] = lp_g
        q_b[i, :m_g, :ku_g] = q_acc[g][:, :ku_g]
        surv_b[i, :ns] = s_g
        cnt_b[i] = ns
        ku_b[i] = ku_g
        if qo_b is not None and q_opps_acc is not None:
            qog = q_opps_acc[g]
            if check_q_opps_finite and ns > 0 and not bool(np.all(np.isfinite(qog[:, s_g, :ku_g]))):
                raise RuntimeError(
                    "Stage-1 q_opps_w contains non-finite values "
                    "(missing or unpopulated leaf_util4)."
                )
            qo_b[i, :, :m_g, :ku_g] = qog[:, :, :ku_g]
        if (
            cvm_b is not None
            and cvw_b is not None
            and cv_bank_mean is not None
            and cv_sel is not None
        ):
            cvm_g = cv_bank_mean[g]
            cvs_g = cv_sel[g]
            assert cvm_g is not None and cvs_g is not None
            cvm_b[i, :m_g] = cvm_g
            cvw_b[i, :m_g, :ku_g] = cvs_g[:, :ku_g]
    return log_pi_b, q_b, w_b, surv_b, cnt_b, ku_b, qo_b, cvm_b, cvw_b


def plan_seq_halving_stages(
    num_cands: int,
    k_worlds: int,
    *,
    seq_halving: bool = True,
) -> tuple[tuple[int, int, int], ...]:
    """Return `(world_start, world_end, keep_after)` stages for CRN Sequential Halving.

    - Flat mode (`seq_halving=False` or `M < 4` or `K < 32`): single stage `((0, K, 1),)`.
    - `M == 4, K >= 32`: 2-stage halving `4 -> 2 -> 1` on `[0, K//2)` then `[K//2, K)`.
    - `M >= 5, K >= 32`: 3-stage halving `M -> ceil(M/2) -> 2 -> 1` on
      `[0, K//4)`, `[K//4, K//2)`, `[K//2, K)`.
    """
    m_i, k_i = int(num_cands), int(k_worlds)
    if m_i <= 0 or k_i <= 0:
        raise ValueError(f"num_cands ({m_i}) and k_worlds ({k_i}) must be positive")
    if (not seq_halving) or m_i < 4 or k_i < 32:
        return ((0, k_i, 1),)
    if m_i == 4:
        return ((0, k_i // 2, 2), (k_i // 2, k_i, 1))
    return ((0, k_i // 4, math.ceil(m_i / 2)), (k_i // 4, k_i // 2, 2), (k_i // 2, k_i, 1))


def select_v8_seq_halving(
    log_pi_cands: np.ndarray,
    eval_worlds_fn: Callable[[np.ndarray, int, int], np.ndarray],
    w_worlds: np.ndarray,
    tau: float,
    *,
    seq_halving: bool = True,
    prior_kl_floor: float = 0.0,
    ctrl_bank_mean: np.ndarray | None = None,
    ctrl_worlds: np.ndarray | None = None,
) -> V8SearchDecision:
    """Run exact CRN Sequential Halving using lazy shared-world stage evaluations."""
    lp = apply_prior_kl_floor_np(np.asarray(log_pi_cands, dtype=np.float64), prior_kl_floor)
    ww = np.asarray(w_worlds, dtype=np.float64)
    m_tot, k_tot = int(lp.shape[0]), int(ww.shape[0])
    if (ctrl_bank_mean is None) != (ctrl_worlds is None):
        raise ValueError("ctrl_bank_mean and ctrl_worlds must both be provided or both be None")
    c_bar = None if ctrl_bank_mean is None else np.asarray(ctrl_bank_mean, dtype=np.float64)
    cw = None if ctrl_worlds is None else np.asarray(ctrl_worlds, dtype=np.float64)
    surv = np.arange(m_tot, dtype=np.int32)
    q_acc = np.full((m_tot, k_tot), np.nan, dtype=np.float64)

    for w_s, w_e, keep in plan_seq_halving_stages(m_tot, k_tot, seq_halving=seq_halving):
        q_sl = np.asarray(eval_worlds_fn(surv, w_s, w_e), dtype=np.float64)
        exp_shape = (int(surv.size), w_e - w_s)
        if q_sl.shape != exp_shape:
            raise ValueError(f"eval_worlds_fn shape {q_sl.shape} != {exp_shape}")
        q_acc[surv, w_s:w_e] = q_sl
        w_c = ww[:w_e] if float(np.sum(ww[:w_e])) > 0.0 else np.ones(w_e, dtype=np.float64)
        if c_bar is not None and cw is not None:
            dec = select_v8_search_action(
                lp[surv],
                q_acc[surv, :w_e],
                w_c,
                tau,
                ctrl_bank_mean=c_bar[surv],
                ctrl_worlds=cw[surv, :w_e],
            )
        else:
            dec = select_v8_search_action(lp[surv], q_acc[surv, :w_e], w_c, tau)
        if w_e == k_tot:
            q_full = np.full((m_tot,), -np.inf, dtype=np.float64)
            s_full = np.full((m_tot,), -np.inf, dtype=np.float64)
            q_full[surv], s_full[surv] = dec.q_bar, dec.scores
            best_g = int(surv[dec.best_m])
            se = (
                paired_crn_se_vs_prior_np(q_acc, best_g, ww, ctrl_worlds_g=cw)
                if cw is not None
                else paired_crn_se_vs_prior_np(q_acc, best_g, ww)
            )
            return V8SearchDecision(best_g, q_full, s_full, se, dec.jensen_gap, dec.ess_ratio)
        k_keep = min(max(int(keep), 1), int(surv.size))
        order = np.argsort(-dec.scores, kind="stable")[:k_keep]
        surv = np.sort(surv[order]).astype(np.int32)
    raise AssertionError("Final stage always terminates at w_e == k_tot")


def _cfg_want_q_opps(cfg_c: V8SearchConfig) -> bool:
    return (float(getattr(cfg_c, "mp_pikl_leak_weight", 0.0)) > 0.0) or (
        float(getattr(cfg_c, "margin_gate_tau_m", -1.0)) >= 0.0
    )


def _cfg_anti_gridlock_active(cfg_c: V8SearchConfig) -> bool:
    return (
        (float(getattr(cfg_c, "mp_pikl_tau", 0.0)) > 0.0)
        or (float(getattr(cfg_c, "margin_gate_tau_m", -1.0)) >= 0.0)
        or (float(getattr(cfg_c, "ggse_eps", 0.0)) > 0.0)
    )


def _cfg_want_b2_danger(cfg_c: V8SearchConfig) -> bool:
    return (
        bool(cfg_c.inject_safe_shortlist)
        or (float(getattr(cfg_c, "bernoulli_ep_tau", 0.0)) > 0.0)
        or (
            bool(getattr(cfg_c, "hard_gate_threat_only", False))
            and (float(getattr(cfg_c, "hard_gate_b2_danger_thr", 0.0)) > 0.0)
        )
    )


def _cfg_belief_key(cfg_c: V8SearchConfig) -> tuple[Any, ...]:
    prop_m = resolve_proposal_mode(
        getattr(cfg_c, "proposal_mode", ""),
        bool(getattr(cfg_c, "constructive_tenpai", False)),
    )
    resamp_m = resolve_resampler(
        getattr(cfg_c, "resampler", ""),
        bool(getattr(cfg_c, "cube_compress", False)),
    )
    return (
        prop_m,
        resamp_m,
        int(cfg_c.k_worlds),
        int(cfg_c.k_prop),
        float(cfg_c.infonce_temp),
        tuple(parse_dep_phys_gamma(getattr(cfg_c, "dep_phys_gamma", ()))),
        float(getattr(cfg_c, "bernoulli_ep_tau", 0.0)),
        float(getattr(cfg_c, "bernoulli_ep_eta", 0.70)),
        bool(getattr(cfg_c, "bernoulli_ep_include_tenpai", False)),
        bool(getattr(cfg_c, "use_residual_cv", False)),
        bool(getattr(cfg_c, "sqmc_stage0", False)),
        bool(getattr(cfg_c, "oracle_belief", False)),
        float(getattr(cfg_c, "safebayes_eta", 0.0)),
        float(getattr(cfg_c, "safebayes_eps", 1.0e-4)),
        float(getattr(cfg_c, "safebayes_ess_floor", 0.25)),
        str(getattr(cfg_c, "lpl_calib_json", "")),
        str(getattr(cfg_c, "joint_dfa_mode", "scarcity_imh")),
        bool(cfg_c.seq_halving),
        bool(cfg_c.adaptive_k),
    )


def _cfg_rollout_key(cfg_c: V8SearchConfig, job_seed: int) -> tuple[int, int, bool, bool, int, int]:
    return (
        int(job_seed),
        int(cfg_c.k_worlds),
        bool(cfg_c.seq_halving),
        bool(cfg_c.adaptive_k),
        int(cfg_c.adaptive_k_min),
        int(cfg_c.max_rollout_ply),
    )


@dataclass
class V8SearchEngine:
    """Mega-batched 6-slot lockstep God-Equation full-kyoku CRN search engine."""

    cfg: V8SearchConfig
    mext: Any
    eval_pool: Any
    sp: Any
    root_actor_fn: Callable[..., dict[str, Any]]
    portfolio_infer_params: tuple[Any, ...]
    portfolio_rollout_jits: tuple[dict[int, Callable[..., Any]], ...]
    pub_splits: dict[int, tuple[int, int]]
    rollout_buckets: tuple[int, ...]
    wave_cap: int
    u4_payoff: np.ndarray
    sharding: Any
    b2_logit_bias: float
    infonce_score_fn: Callable[..., Any] | None = None
    infonce_params: Any = None
    infonce_use_physics: bool = False
    is_cpu: bool = False
    num_slots: int = 6
    hero_buckets: tuple[int, ...] = ()
    telemetry: V8SearchTelemetry = field(default_factory=V8SearchTelemetry)
    sb_actor_fn: Callable[..., dict[str, Any]] | None = None
    infonce_indexed_fn: Callable[..., Any] | None = None
    infonce_meta: Mapping[str, str] | None = None
    merge_s4w_within_wave_cap: bool | None = None
    batch_merged_cohort_prep: bool | None = None
    portfolio_bound_jits: tuple[dict[int, Callable[[Any], Any]], ...] = ()
    fused_portfolio_jits: Mapping[int, Callable[..., Any]] = field(default_factory=dict)
    fuse_portfolio_waves: bool | None = None
    packed_tok_pub: bool | None = None
    telemetry_by_job: dict[int, V8SearchTelemetry] | None = None
    vc_to_job: Mapping[int, int] | None = None
    vc_to_cfg: Mapping[int, V8SearchConfig] | None = None
    vc_to_seed: Mapping[int, int] | None = None
    vc_to_local_c: Mapping[int, int] | None = None
    _cohort_call_seq: dict[int, int] = field(default_factory=dict)
    _h2d_exec: ThreadPoolExecutor | None = field(default=None, init=False)
    _phys_exec: ThreadPoolExecutor | None = field(default=None, init=False)
    _live_slots: int = field(default=0, init=False)
    _acts_bufs: list[np.ndarray] = field(default_factory=list, init=False)
    _has_fused_step_pack: bool = field(default=False, init=False)
    _has_fast_step_pack: bool = field(default=False, init=False)
    _fast_step_finalizer: Any = field(default=None, init=False)
    _compact_pub_views: dict[tuple[int, int], np.ndarray] = field(default_factory=dict, init=False)
    _load_accepts_auto_forced: bool = field(default=True, init=False)
    _load_accepts_min_bucket: bool = field(default=False, init=False)
    _flat_layouts: dict[int, FlatPubLayout | None] = field(default_factory=dict, init=False)
    _enable_tail_coalesce: bool = field(default=True, init=False)
    _tail_coalesced_launches: int = field(default=0, init=False)
    _tail_coalesced_slots_saved: int = field(default=0, init=False)
    _single_device_sharding: bool = field(default=True, init=False)
    _fused_portfolio_launches: int = field(default=0, init=False)
    _fused_portfolio_slots_saved: int = field(default=0, init=False)
    _fused_group_step_calls: int = field(default=0, init=False)
    _cpp_coalesce_calls: int = field(default=0, init=False)
    _cpp_coalesce_busy_fallbacks: int = field(default=0, init=False)
    _cpp_halving_batch_calls: int = field(default=0, init=False)
    _cpp_final_select_batch_calls: int = field(default=0, init=False)
    _lift_flat_calls: int = field(default=0, init=False)
    _fast_step_accepts_done_roots: bool = field(default=True, init=False)
    _mis_accepts_root_seeds: bool = field(default=True, init=False)
    _per_root_early_harvests: int = field(default=0, init=False)
    _mis_1call_merges: int = field(default=0, init=False)
    _accum_buf_e1: list[dict[str, Any]] = field(default_factory=list, init=False)
    _accum_buf_s4w: list[dict[str, Any]] = field(default_factory=list, init=False)
    _accum_age_e1: int = field(default=0, init=False)
    _accum_age_s4w: int = field(default=0, init=False)
    _accum_flushes: int = field(default=0, init=False)
    _accum_paused_roots: int = field(default=0, init=False)

    @property
    def hard_root_accum_enabled(self) -> bool:
        return int(getattr(self.cfg, "hard_root_accum_min", 0)) > 0

    def _job_id_for_vc(self, vc_id: int) -> int:
        if self.vc_to_job is None:
            return 0
        return int(self.vc_to_job.get(int(vc_id), 0))

    def _cfg_for_vc(self, vc_id: int) -> V8SearchConfig:
        if self.vc_to_cfg is None:
            return self.cfg
        return self.vc_to_cfg.get(int(vc_id), self.cfg)

    def _seed_for_vc(self, vc_id: int) -> int:
        if self.vc_to_seed is not None and int(vc_id) in self.vc_to_seed:
            return int(self.vc_to_seed[int(vc_id)])
        return int(self._cfg_for_vc(vc_id).seed)

    def _local_c_for_vc(self, vc_id: int) -> int:
        if self.vc_to_local_c is None:
            return int(vc_id)
        return int(self.vc_to_local_c.get(int(vc_id), int(vc_id)))

    def _telemetry_for_job(self, job_id: int) -> V8SearchTelemetry:
        if self.telemetry_by_job is None:
            return self.telemetry
        jid = int(job_id)
        tel = self.telemetry_by_job.get(jid)
        if tel is None:
            tel = V8SearchTelemetry()
            self.telemetry_by_job[jid] = tel
        return tel

    def _telemetry_for_vc(self, vc_id: int) -> V8SearchTelemetry:
        return self._telemetry_for_job(self._job_id_for_vc(vc_id))

    def pending_hard_root_count(self, job_id: int | None = None) -> int:
        """Return count of paused hard roots in E1+S4W accumulators (all or one `job_id`)."""
        if job_id is None:
            return len(self._accum_buf_e1) + len(self._accum_buf_s4w)
        jid = int(job_id)
        return sum(1 for it in self._accum_buf_e1 if int(it.get("job_id", 0)) == jid) + sum(
            1 for it in self._accum_buf_s4w if int(it.get("job_id", 0)) == jid
        )

    def _all_known_cfgs(self) -> tuple[V8SearchConfig, ...]:
        if not self.vc_to_cfg:
            return (self.cfg,)
        seen: dict[int, V8SearchConfig] = {id(self.cfg): self.cfg}
        for c_v in self.vc_to_cfg.values():
            seen[id(c_v)] = c_v
        return tuple(seen.values())

    def _want_q_opps(self) -> bool:
        return any(_cfg_want_q_opps(c) for c in self._all_known_cfgs())

    def _anti_gridlock_active(self) -> bool:
        return any(_cfg_anti_gridlock_active(c) for c in self._all_known_cfgs())

    def _want_b2_danger(self) -> bool:
        return any(_cfg_want_b2_danger(c) for c in self._all_known_cfgs())

    def __post_init__(self) -> None:
        self.u4_payoff = np.asarray(self.u4_payoff, dtype=np.float32)
        if self.merge_s4w_within_wave_cap is None:
            self.merge_s4w_within_wave_cap = False
        if self.batch_merged_cohort_prep is None:
            self.batch_merged_cohort_prep = not bool(self.is_cpu)
        if self.fuse_portfolio_waves is None:
            self.fuse_portfolio_waves = bool(getattr(self.cfg, "fuse_portfolio_waves", True))
        if self.packed_tok_pub is None:
            self.packed_tok_pub = bool(getattr(self.cfg, "packed_tok_pub", False))
        sp_packed = getattr(self.sp, "packed_tok_pub", None)
        if isinstance(sp_packed, bool) and sp_packed != bool(self.packed_tok_pub):
            raise ValueError(
                f"SearchPool packed_tok_pub={sp_packed} disagrees with V8SearchEngine "
                f"packed_tok_pub={bool(self.packed_tok_pub)}"
            )
        if self.sharding is None:
            self._single_device_sharding = True
        else:
            dev_set = getattr(self.sharding, "device_set", None)
            self._single_device_sharding = (dev_set is None) or (len(dev_set) <= 1)
        self.num_slots = detect_pool_num_slots(self.sp, self.num_slots)
        if self._want_q_opps() and hasattr(self.sp, "get_slot_views"):
            sv0 = self.sp.get_slot_views(0)
            if isinstance(sv0, Mapping) and ("leaf_util" in sv0) and ("leaf_util4" not in sv0):
                raise RuntimeError(
                    "SearchPool slot view is missing 'leaf_util4', which is required when "
                    "--mp-pikl-leak-weight > 0 or --margin-gate-tau-m >= 0."
                )
        buf_cap = max(1, int(self.wave_cap))
        self._acts_bufs = [np.zeros((buf_cap,), dtype=np.int32) for _ in range(self.num_slots)]
        load_fn = getattr(self.sp, "load_stage2_wave_ragged", None)
        load_doc = (getattr(load_fn, "__doc__", None) or "") if load_fn is not None else ""
        has_min_b = "min_bucket" in load_doc
        if (not has_min_b) and callable(load_fn):
            try:
                has_min_b = "min_bucket" in inspect.signature(load_fn).parameters
            except (TypeError, ValueError):
                has_min_b = False
        self._load_accepts_min_bucket = bool(has_min_b)
        self._has_fused_step_pack = hasattr(self.sp, "step_wave_and_pack_pub")
        can_fast_step = (
            hasattr(self.sp, "configure_step_defaults")
            and hasattr(self.sp, "step_wave_and_pack_pub_fast")
            and bool(self.rollout_buckets)
        )
        if can_fast_step:
            cfg_key = (
                tuple(int(b) for b in self.rollout_buckets),
                tuple(float(x) for x in self.u4_payoff.reshape(-1).tolist()),
            )
            sp_id = id(self.sp)
            allowed, need_cfg = _acquire_fast_step_pool(sp_id, cfg_key)
            if allowed:
                if need_cfg:
                    try:
                        self.sp.configure_step_defaults(self.rollout_buckets, payoff=self.u4_payoff)
                    except Exception:
                        _release_fast_step_pool(sp_id, cfg_key)
                        raise
                self._fast_step_finalizer = weakref.finalize(
                    self, _release_fast_step_pool, sp_id, cfg_key
                )
                self._has_fast_step_pack = True
        # Direct closure-bound / fused JITs dispatch non-blocking C++ `PjitFunction::Call` +
        # `copy_to_host_async()` on the main thread (zero ThreadPoolExecutor Future/GIL churn).
        # Keep `_h2d_exec` only for legacy unbound callers without closure-bound JITs.
        has_bound = bool(self.portfolio_bound_jits) or bool(self.fused_portfolio_jits)
        if (not self.is_cpu) and (self.sharding is not None) and (not has_bound):
            self._h2d_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="v8-h2d")
        use_cube = resolve_resampler(
            getattr(self.cfg, "resampler", ""), bool(getattr(self.cfg, "cube_compress", False))
        ) in ("box_split_cube", "rank_cube")
        use_cv = bool(getattr(self.cfg, "use_residual_cv", False))
        has_dep_g = bool(self.cfg.dep_phys_gamma) and any(x != 0.0 for x in self.cfg.dep_phys_gamma)
        use_bep = float(getattr(self.cfg, "bernoulli_ep_tau", 0.0)) > 0.0
        if (self.infonce_use_physics or has_dep_g or use_bep or use_cube or use_cv) and float(
            self.cfg.safebayes_eta
        ) > 0.0:
            self._phys_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v8-phys")

    def close(self) -> None:
        if self._fast_step_finalizer is not None:
            self._fast_step_finalizer()
            self._fast_step_finalizer = None
        self._has_fast_step_pack = False
        if self._h2d_exec is not None:
            self._h2d_exec.shutdown(wait=True)
            self._h2d_exec = None
        if self._phys_exec is not None:
            self._phys_exec.shutdown(wait=True)
            self._phys_exec = None

    def _get_flat_layout(self, bucket: int) -> FlatPubLayout | None:
        b = int(bucket)
        if b not in self._flat_layouts:
            lay = resolve_flat_pub_layout(
                self.mext,
                b,
                int(self.cfg.wire_version),
                packed_tok_pub=bool(self.packed_tok_pub),
                sp=self.sp,
            )
            if lay is not None and (b not in self.pub_splits or lay.tot_w != self.pub_splits[b][1]):
                lay = None
            self._flat_layouts[b] = lay
        return self._flat_layouts[b]

    def _sample_hard_worlds(
        self,
        sb_list: list[bytes],
        tok_h: np.ndarray,
        b1_h: np.ndarray | None,
        b2_h: np.ndarray | None,
        enc_h: Any | None,
        seed_u64: int,
        cand_tile_mask: np.ndarray | None = None,
        snaps_bytes: np.ndarray | None = None,
        snap_mask: np.ndarray | None = None,
        shortlist_tile_faces: np.ndarray | None = None,
        enc_indices: np.ndarray | None = None,
        rank_cube_stage2_ctx: dict[str, Any] | None = None,
        residual_cv_ctx: dict[str, Any] | None = None,
        rank_cube_stage0_only: bool = False,
        precomputed_proposal: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]
        | None = None,
        precomputed_phys: np.ndarray | None = None,
        precomputed_sc_ic: np.ndarray | None = None,
        b2_danger_h: np.ndarray | None = None,
        shortlist_has_non_discard: np.ndarray | None = None,
        root_seeds_u64: np.ndarray | None = None,
        root_uids: np.ndarray | None = None,
        cfg_override: V8SearchConfig | None = None,
        telemetry_override: V8SearchTelemetry | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return sample_hard_worlds(
            cfg=self.cfg if cfg_override is None else cfg_override,
            mext=self.mext,
            sp=self.sp,
            telemetry=self.telemetry if telemetry_override is None else telemetry_override,
            b2_logit_bias=self.b2_logit_bias,
            infonce_score_fn=self.infonce_score_fn,
            infonce_params=self.infonce_params,
            infonce_use_physics=self.infonce_use_physics,
            sharding=self.sharding,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=enc_h,
            seed_u64=seed_u64,
            cand_tile_mask=cand_tile_mask,
            snaps_bytes=snaps_bytes,
            snap_mask=snap_mask,
            root_actor_fn=self.root_actor_fn,
            hero_buckets=self.hero_buckets,
            sb_actor_fn=self.sb_actor_fn,
            phys_exec=self._phys_exec,
            shortlist_tile_faces=shortlist_tile_faces,
            enc_indices=enc_indices,
            infonce_indexed_fn=self.infonce_indexed_fn,
            rank_cube_stage2_ctx=rank_cube_stage2_ctx,
            payoff=self.u4_payoff,
            infonce_meta=self.infonce_meta,
            residual_cv_ctx=residual_cv_ctx,
            rank_cube_stage0_only=rank_cube_stage0_only,
            precomputed_proposal=precomputed_proposal,
            precomputed_phys=precomputed_phys,
            precomputed_sc_ic=precomputed_sc_ic,
            b2_danger_h=b2_danger_h,
            shortlist_has_non_discard=shortlist_has_non_discard,
            root_seeds_u64=root_seeds_u64,
            root_uids=root_uids,
        )

    def _submit_flat(self, flat_np: np.ndarray, bucket: int, m_idx: int) -> Any:
        _, total_w = self.pub_splits[bucket]
        flat_u32 = flat_np[:total_w]
        if flat_u32.dtype != np.uint32 or not flat_u32.flags.c_contiguous:
            flat_u32 = np.ascontiguousarray(flat_u32, dtype=np.uint32)
        if m_idx < len(self.portfolio_bound_jits):
            bound_fn = self.portfolio_bound_jits[m_idx].get(bucket)
            if bound_fn is not None:
                if self.sharding is None or self._single_device_sharding:
                    out_d = bound_fn(flat_u32)
                else:
                    import jax

                    out_d = bound_fn(jax.device_put(flat_u32, self.sharding))
                if self.sharding is not None:
                    prefetch_d2h(out_d)
                return out_d
        inf_p = self.portfolio_infer_params[m_idx]
        jit_fn = self.portfolio_rollout_jits[m_idx][bucket]
        use_async = self._h2d_exec is not None and (int(bucket) > 512 or self._live_slots >= 2)
        if self.sharding is None:
            if use_async:
                assert self._h2d_exec is not None
                return self._h2d_exec.submit(jit_fn, inf_p, flat_u32)
            return jit_fn(inf_p, flat_u32)

        import jax

        def _run() -> Any:
            arg_d = (
                flat_u32
                if (
                    self._single_device_sharding
                    and getattr(jit_fn, "_cache_size", None) is not None
                )
                else jax.device_put(flat_u32, self.sharding)
            )
            out_d = jit_fn(inf_p, arg_d)
            prefetch_d2h(out_d)
            return out_d

        if use_async:
            assert self._h2d_exec is not None
            return self._h2d_exec.submit(_run)
        return _run()

    def _submit_fused_portfolio(self, flats_by_model: Sequence[np.ndarray], bucket: int) -> Any:
        _, total_w = self.pub_splits[bucket]
        args_u32: list[np.ndarray] = []
        for flat_np in flats_by_model:
            u = flat_np[:total_w]
            if u.dtype != np.uint32 or not u.flags.c_contiguous:
                u = np.ascontiguousarray(u, dtype=np.uint32)
            args_u32.append(u)
        fused_fn = self.fused_portfolio_jits[bucket]
        if self.sharding is None or self._single_device_sharding:
            out_d = fused_fn(*args_u32)
        else:
            import jax

            out_d = fused_fn(*jax.device_put(tuple(args_u32), self.sharding))
        if self.sharding is not None:
            prefetch_d2h(out_d)
        return out_d

    def _collect_ply_actions(
        self,
        job: tuple[np.ndarray | None, Any] | None,
        n_lanes: int,
        acts_buf: np.ndarray,
    ) -> np.ndarray:
        if job is None:
            acts_buf.fill(0)
            return acts_buf
        sl, job_f = job
        out = job_f.result() if isinstance(job_f, Future) else job_f
        arr = np.asarray(out, dtype=np.int32)
        if sl is None:
            return np.ascontiguousarray(arr[:n_lanes], dtype=np.int32)
        acts_buf.fill(0)
        acts_buf[sl] = arr[: int(sl.size)]
        return acts_buf

    def _run_wave_scheduler(
        self,
        sb_list: list[bytes],
        worlds_all: np.ndarray,
        wv_all: np.ndarray,
        world_col_offset: int,
        initial_waves: Sequence[PlannedWave],
        wave_seed: int,
        q_acc: list[np.ndarray],
        on_wave_done: Callable[[PlannedWave], Sequence[PlannedWave]] | None = None,
        root_copy_ids: np.ndarray | None = None,
        *,
        q_opps_acc: list[np.ndarray] | None = None,
        root_seats_out: np.ndarray | None = None,
        on_roots_done: Callable[[PlannedWave, Sequence[int], int], Sequence[PlannedWave]]
        | None = None,
        on_wave_done_n: Callable[[PlannedWave, int], Sequence[PlannedWave]] | None = None,
        root_job_ids: Sequence[int] | None = None,
        max_rollout_ply_override: int | None = None,
    ) -> None:
        if not initial_waves:
            return
        max_ply = (
            int(self.cfg.max_rollout_ply)
            if max_rollout_ply_override is None
            else int(max_rollout_ply_override)
        )
        pending: deque[PlannedWave] = deque(initial_waves)
        n_sl = self.num_slots
        slots: list[dict[str, Any] | None] = [None] * n_sl
        in_flight: deque[dict[str, Any]] = deque()
        can_coalesce = (
            bool(self._enable_tail_coalesce)
            and bool(self.rollout_buckets)
            and (
                (
                    self.mext is not None
                    and (
                        hasattr(self.mext, "flat_part_slices")
                        or hasattr(self.mext, "flat_pub_slices")
                    )
                )
                or (
                    self.sp is not None
                    and (
                        hasattr(self.sp, "flat_pub_slices")
                        or hasattr(self.sp, "coalesce_slots_flat_pub_u32")
                    )
                )
            )
        )
        max_coal_sum = (
            min(_TAIL_COALESCE_MAX_SUM, int(self.rollout_buckets[-1])) if can_coalesce else 0
        )
        p_cnt = len(self.portfolio_infer_params)
        can_fuse_portfolio = (
            bool(self.fuse_portfolio_waves)
            and p_cnt >= 2
            and bool(self.fused_portfolio_jits)
            and n_sl >= p_cnt
        )
        all_models_set = set(range(p_cnt)) if can_fuse_portfolio else set()
        has_done_roots = bool(
            getattr(self.cfg, "per_root_s1_s2_overlap", True)
            and hasattr(self.sp, "pop_finished_roots")
        )

        def _harvest_roots(
            sid: int,
            st: dict[str, Any],
            local_roots: Sequence[int] | np.ndarray,
            *,
            is_early: bool = True,
        ) -> None:
            harvested: set[int] = st["harvested_roots"]
            w: PlannedWave = st["wave"]
            g_w = int(w.root_ids.size)
            raw_list = (
                local_roots.tolist() if isinstance(local_roots, np.ndarray) else list(local_roots)
            )
            new_loc = [
                int(rl) for rl in raw_list if 0 <= int(rl) < g_w and int(rl) not in harvested
            ]
            if not new_loc:
                return
            n_l, k_w = int(st["n_lanes"]), int(st["k_w"])
            sv = self.sp.get_slot_views(sid)
            lu = np.asarray(sv["leaf_util"][:n_l], dtype=np.float64).reshape(-1, k_w)
            lu4: np.ndarray | None = None
            if q_opps_acc is not None:
                lu4_raw = sv.get("leaf_util4")
                if lu4_raw is None:
                    raise RuntimeError(
                        "SearchPool slot view is missing 'leaf_util4', which is required when "
                        "--mp-pikl-leak-weight > 0 or --margin-gate-tau-m >= 0."
                    )
                lu4_view = np.asarray(lu4_raw)
                if lu4_view.ndim != 2 or lu4_view.shape[0] < n_l or lu4_view.shape[1] != 4:
                    raise RuntimeError(
                        f"SearchPool 'leaf_util4' must have shape [>={n_l}, 4], got {lu4_view.shape}"
                    )
                lu4 = lu4_view[:n_l, 1:4].astype(np.float64, copy=False).reshape(-1, k_w, 3)
            rs_arr: np.ndarray | None = None
            if root_seats_out is not None and "root_seat" in sv:
                rs_arr = np.asarray(sv["root_seat"][:n_l], dtype=np.int32)
            w_cols = w.world_cols
            rpi: list[list[tuple[int, int, int]]] = st["root_pair_indices"]
            done_global: list[int] = []
            for rl in new_loc:
                harvested.add(rl)
                done_global.append(int(w.root_ids[rl]))
                for p_i, rg, cp in rpi[rl]:
                    q_acc[rg][cp, w_cols] = lu[p_i]
                    if q_opps_acc is not None and lu4 is not None:
                        q_opps_acc[rg][:, cp, w_cols] = lu4[p_i].T
                    if root_seats_out is not None and rs_arr is not None:
                        root_seats_out[rg] = int(rs_arr[p_i * k_w]) & 3
            if is_early:
                self._per_root_early_harvests += len(new_loc)
            if on_roots_done is not None and done_global:
                active_occ = len(in_flight) + len(pending) + (1 if is_early else 0)
                more = on_roots_done(w, done_global, active_occ)
                if more:
                    pending.extend(more)

        def _finish(sid: int, st: dict[str, Any]) -> None:
            n_l = int(st["n_lanes"])
            sv = self.sp.get_slot_views(sid)
            active_arr = np.asarray(sv["active"][:n_l]) > 0
            latched_arr = np.asarray(sv["latched"][:n_l]) > 0
            has_open = bool(np.any(active_arr))
            n_op = int(self.sp.eval_open_leaves_vgrp(sid, payoff=self.u4_payoff)) if has_open else 0
            if self.telemetry_by_job is not None and root_job_ids is not None:
                k_w_f = int(st["k_w"])
                wave_jobs: set[int] = set()
                for pairs_rl in st["root_pair_indices"]:
                    for p_i, rg, _cp in pairs_rl:
                        jid = int(root_job_ids[rg])
                        tel_j = self._telemetry_for_job(jid)
                        sl_l = slice(p_i * k_w_f, (p_i + 1) * k_w_f)
                        tel_j.latched_lanes += int(np.sum(latched_arr[sl_l]))
                        tel_j.total_lanes += k_w_f
                        if has_open:
                            tel_j.open_leaf_vgrp_evals += int(np.sum(active_arr[sl_l]))
                        wave_jobs.add(jid)
                for jid in wave_jobs:
                    tel_j = self._telemetry_for_job(jid)
                    tel_j.rollout_waves += 1
                    tel_j.rollout_plies_sum += int(st["ply"])
            else:
                self.telemetry.latched_lanes += int(np.sum(latched_arr))
                self.telemetry.total_lanes += n_l
                self.telemetry.rollout_waves += 1
                self.telemetry.rollout_plies_sum += int(st["ply"])
                if has_open:
                    self.telemetry.open_leaf_vgrp_evals += n_op
            w: PlannedWave = st["wave"]
            harvested: set[int] = st["harvested_roots"]
            rem_loc = [rl for rl in range(int(w.root_ids.size)) if rl not in harvested]
            if rem_loc:
                _harvest_roots(sid, st, rem_loc, is_early=False)
            if on_wave_done_n is not None:
                more_n = on_wave_done_n(w, len(in_flight) + len(pending))
                if more_n:
                    pending.extend(more_n)
            if on_wave_done is not None:
                more = on_wave_done(w)
                if more:
                    pending.extend(more)

        def _load_wave_to_slot(
            sid: int, w: PlannedWave, *, min_bucket: int = 0
        ) -> tuple[int, np.ndarray | None, int, int, int, np.ndarray] | None:
            w_cols = w.world_cols
            k_w = int(w_cols.size)
            local_cols = w_cols - world_col_offset if world_col_offset != 0 else w_cols
            g_w = int(w.root_ids.size)
            src_kw = np.ascontiguousarray(np.broadcast_to(w_cols[None, :], (g_w, k_w)))
            c_ids = w.root_ids if root_copy_ids is None else root_copy_ids[w.root_ids]
            copy_i = np.ascontiguousarray(np.broadcast_to(c_ids[:, None], (g_w, k_w)))
            sb_w = [sb_list[int(r)] for r in w.root_ids.tolist()]
            w_arr = np.ascontiguousarray(worlds_all[w.root_ids][:, local_cols], dtype=np.uint8)
            wv_arr = np.ascontiguousarray(wv_all[w.root_ids][:, local_cols], dtype=np.uint8)
            eff_min_b = (
                int(min_bucket) if (int(min_bucket) > 0 and self._load_accepts_min_bucket) else 0
            )
            eff_init_b = max(int(w.init_bucket), eff_min_b)
            n_act = 0
            used_min_b = False
            if eff_min_b > 0:
                try:
                    n_act = int(
                        self.sp.load_stage2_wave_ragged(
                            sid,
                            sb_w,
                            w_arr,
                            w.pair_root_local,
                            w.pair_cand_act_id,
                            auto_step_forced=bool(getattr(self.cfg, "auto_step_forced", True)),
                            world_valid=wv_arr,
                            pair_max_ply=None,
                            src_kw=src_kw,
                            copy_idx=copy_i,
                            wave_seed=wave_seed,
                            payoff=self.u4_payoff,
                            active_bucket=eff_init_b,
                            min_bucket=eff_min_b,
                        )
                    )
                    used_min_b = True
                except TypeError:
                    self._load_accepts_min_bucket = False
                    eff_min_b = 0
                    eff_init_b = int(w.init_bucket)
            if not used_min_b:
                n_act, self._load_accepts_auto_forced = load_wave_ragged_compat(
                    self.sp,
                    sid,
                    sb_w,
                    w_arr,
                    w,
                    wv_arr,
                    src_kw,
                    copy_i,
                    wave_seed,
                    self.u4_payoff,
                    self._load_accepts_auto_forced,
                )
            n_l = int(w.pair_cand_act_id.size) * k_w
            s_buf = self._acts_bufs[sid]
            buf = s_buf[:n_l] if n_l <= s_buf.size else np.zeros((n_l,), dtype=np.int32)
            rpi: list[list[tuple[int, int, int]]] = [[] for _ in range(g_w)]
            for p_i, (rl, rg, cp) in enumerate(
                zip(
                    w.pair_root_local.tolist(),
                    w.pair_root_global.tolist(),
                    w.pair_cand_pos.tolist(),
                )
            ):
                rpi[int(rl)].append((p_i, int(rg), int(cp)))
            st: dict[str, Any] = {
                "wave": w,
                "n_lanes": n_l,
                "k_w": k_w,
                "m_idx": int(w.model_idx),
                "ply": 0,
                "acts_buf": buf,
                "cur_bucket": eff_init_b,
                "n_pub": n_l,
                "n_act": int(n_act),
                "cur_flat": None,
                "root_pair_indices": rpi,
                "harvested_roots": set(),
            }
            if n_act <= 0:
                _finish(sid, st)
                return None
            if has_done_roots:
                done_ply0 = self.sp.pop_finished_roots(sid)
                if len(done_ply0) > 0:
                    _harvest_roots(sid, st, done_ply0, is_early=True)
            if max(pick_bucket(int(n_act), self.rollout_buckets), eff_min_b) == eff_init_b:
                flat0 = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, eff_init_b))
                st["cur_flat"] = flat0
                slots[sid] = st
                return (sid, None, eff_init_b, int(n_act), n_l, flat0)
            sv_act = np.asarray(self.sp.get_slot_views(sid)["active"][:n_l]) > 0
            act = np.flatnonzero(sv_act).astype(np.int32)
            if act.size == 0:
                _finish(sid, st)
                return None
            b_s = pick_bucket(int(act.size), self.rollout_buckets)
            flat_i = np.asarray(self.sp.pack_slot_flat_pub_indexed_u32(sid, act, b_s))
            slots[sid] = st
            return (sid, act, b_s, int(act.size), int(act.size), flat_i)

        use_fast_step = self._has_fast_step_pack
        use_fused = self._has_fused_step_pack
        use_fused_group_step = use_fast_step and hasattr(
            self.sp, "step_fused_group_and_pack_pub_fast"
        )
        use_cpp_coalesce = hasattr(self.sp, "coalesce_slots_flat_pub_u32")

        def _lift_flat_to_bucket(
            sid: int,
            sl: np.ndarray | None,
            b_src: int,
            n_pub: int,
            flat_src: np.ndarray,
            b_dst: int,
        ) -> np.ndarray | None:
            if b_src == b_dst:
                return flat_src
            self._lift_flat_calls += 1
            src_lay = self._get_flat_layout(b_src)
            dst_lay = self._get_flat_layout(b_dst)
            if src_lay is not None and dst_lay is not None:
                return pack_coalesced_flat_pub_u32([(flat_src, src_lay, n_pub)], dst_lay)
            if sl is not None and hasattr(self.sp, "pack_slot_flat_pub_indexed_u32"):
                return np.asarray(self.sp.pack_slot_flat_pub_indexed_u32(sid, sl, b_dst))
            if sl is None and (not use_fast_step) and hasattr(self.sp, "pack_slot_flat_pub_u32"):
                try:
                    return np.asarray(self.sp.pack_slot_flat_pub_u32(sid, b_dst))
                except RuntimeError:
                    return None
            return None

        def _submit_single_ready(
            item: tuple[int, np.ndarray | None, int, int, int, np.ndarray], m_idx: int
        ) -> None:
            sid_r, sl_r, b_r, n_act_r, n_pub_r, flat_r = item
            st_r = slots[sid_r]
            assert st_r is not None
            # True Enqueue-Before-Wait Ring: always enqueue the just-stepped slot onto TPU and
            # kick off `copy_to_host_async()` BEFORE blocking on `np.asarray(in_flight[0])`.
            self._live_slots = len(in_flight) + 1
            fut_r = self._submit_flat(flat_r, b_r, m_idx)
            st_r["job"] = (sl_r, fut_r)
            in_flight.append(
                {
                    "m_idx": m_idx,
                    "fused_p": False,
                    "fut": fut_r,
                    "members": [(sid_r, sl_r, 0, n_pub_r)],
                    "tail_eligible": (
                        n_act_r <= _TAIL_COALESCE_MAX_ACT and n_pub_r <= _TAIL_COALESCE_MAX_PUB
                    ),
                    "est_pub": n_pub_r,
                }
            )

        def _try_submit_fused_group(
            items_by_model: Sequence[tuple[int, np.ndarray | None, int, int, int, np.ndarray]],
        ) -> bool:
            b_sub = max(int(it[2]) for it in items_by_model)
            if b_sub not in self.fused_portfolio_jits:
                return False
            pad_waste = sum(b_sub - int(it[2]) for it in items_by_model)
            if pad_waste > max(256, b_sub // 2):
                return False
            lifted: list[np.ndarray] = []
            for sid_m, sl_m, b_m, _, n_pub_m, flat_m in items_by_model:
                fl = _lift_flat_to_bucket(sid_m, sl_m, int(b_m), int(n_pub_m), flat_m, b_sub)
                if fl is None:
                    return False
                lifted.append(fl)
            self._live_slots = len(in_flight) + 1
            fut_p = self._submit_fused_portfolio(lifted, b_sub)
            self._fused_portfolio_launches += 1
            self._fused_portfolio_slots_saved += p_cnt - 1
            members_p: list[tuple[int, np.ndarray | None, int, int]] = []
            for m_i, (sid_m, sl_m, _, _, n_pub_m, _) in enumerate(items_by_model):
                st_m = slots[sid_m]
                assert st_m is not None
                st_m["job"] = None
                members_p.append((sid_m, sl_m, m_i, int(n_pub_m)))
            in_flight.append(
                {
                    "m_idx": -1,
                    "fused_p": True,
                    "fut": fut_p,
                    "members": members_p,
                    "tail_eligible": False,
                    "est_pub": sum(int(it[4]) for it in items_by_model),
                }
            )
            return True

        def _fill_idle_slots() -> None:
            while pending:
                idle_sids = [s for s in range(n_sl) if slots[s] is None]
                if not idle_sids:
                    return
                if (
                    can_fuse_portfolio
                    and len(idle_sids) >= p_cnt
                    and len(pending) >= p_cnt
                    and {int(pending[i].model_idx) for i in range(p_cnt)} == all_models_set
                    and len({bool(pending[i].is_s4w) for i in range(p_cnt)}) == 1
                ):
                    p_waves = [pending.popleft() for _ in range(p_cnt)]
                    grp_min_b = (
                        max(int(w_i.init_bucket) for w_i in p_waves)
                        if self._load_accepts_min_bucket
                        else 0
                    )
                    loaded: list[
                        tuple[int, tuple[int, np.ndarray | None, int, int, int, np.ndarray]]
                    ] = []
                    for i, w_i in enumerate(p_waves):
                        res_i = _load_wave_to_slot(idle_sids[i], w_i, min_bucket=grp_min_b)
                        if res_i is not None:
                            loaded.append((int(w_i.model_idx), res_i))
                    if len(loaded) == p_cnt:
                        loaded.sort(key=lambda x: x[0])
                        if not _try_submit_fused_group([it for _, it in loaded]):
                            for m_i, it_i in loaded:
                                _submit_single_ready(it_i, m_i)
                    else:
                        for m_i, it_i in loaded:
                            _submit_single_ready(it_i, m_i)
                    continue
                w0 = pending.popleft()
                res0 = _load_wave_to_slot(idle_sids[0], w0)
                if res0 is not None:
                    _submit_single_ready(res0, int(w0.model_idx))

        def _collect_unit(unit: dict[str, Any]) -> list[tuple[int, np.ndarray]]:
            members: list[tuple[int, np.ndarray | None, int, int]] = unit["members"]
            if unit.get("fused_p", False):
                job_f = unit["fut"]
                out = job_f.result() if isinstance(job_f, Future) else job_f
                arr_p = np.asarray(out, dtype=np.int32)
                out_pairs_p: list[tuple[int, np.ndarray]] = []
                for m_sid, m_sl, m_row, m_rows in members:
                    m_st = slots[m_sid]
                    assert m_st is not None
                    abuf = m_st["acts_buf"]
                    sub = arr_p[m_row, :m_rows]
                    if m_sl is None:
                        abuf[:m_rows] = sub
                        out_pairs_p.append((m_sid, abuf))
                    else:
                        abuf.fill(0)
                        abuf[m_sl] = sub
                        out_pairs_p.append((m_sid, abuf))
                return out_pairs_p
            if len(members) == 1:
                sid0 = members[0][0]
                st0 = slots[sid0]
                assert st0 is not None
                acts0 = self._collect_ply_actions(st0["job"], int(st0["n_lanes"]), st0["acts_buf"])
                st0["job"] = None
                return [(sid0, acts0)]
            job_f = unit["fut"]
            out = job_f.result() if isinstance(job_f, Future) else job_f
            arr = np.asarray(out, dtype=np.int32)
            out_pairs: list[tuple[int, np.ndarray]] = []
            for m_sid, m_sl, m_off, m_rows in members:
                m_st = slots[m_sid]
                assert m_st is not None
                abuf = m_st["acts_buf"]
                sub = arr[m_off : m_off + m_rows]
                if m_sl is None:
                    abuf[:m_rows] = sub
                    out_pairs.append((m_sid, abuf))
                else:
                    abuf.fill(0)
                    abuf[m_sl] = sub
                    out_pairs.append((m_sid, abuf))
            return out_pairs

        def _step_slot(
            sid: int, acts: np.ndarray
        ) -> tuple[int, np.ndarray | None, int, int, int, np.ndarray] | None:
            st = slots[sid]
            assert st is not None
            n_l = int(st["n_lanes"])
            if use_fast_step:
                acts_i32 = (
                    acts
                    if (acts.dtype == np.int32 and acts.ndim == 1 and acts.flags.c_contiguous)
                    else np.ascontiguousarray(acts, dtype=np.int32).reshape(-1)
                )
                n_newly_done = -1
                if has_done_roots and self._fast_step_accepts_done_roots:
                    try:
                        step_res = self.sp.step_wave_and_pack_pub_fast(
                            sid,
                            acts_i32,
                            compact_mode=True,
                            actions_are_cand_idx=True,
                            auto_step_forced=True,
                            return_done_roots=True,
                        )
                    except TypeError:
                        self._fast_step_accepts_done_roots = False
                        step_res = self.sp.step_wave_and_pack_pub_fast(
                            sid,
                            acts_i32,
                            compact_mode=True,
                            actions_are_cand_idx=True,
                            auto_step_forced=True,
                        )
                else:
                    step_res = self.sp.step_wave_and_pack_pub_fast(
                        sid,
                        acts_i32,
                        compact_mode=True,
                        actions_are_cand_idx=True,
                        auto_step_forced=True,
                    )
                if len(step_res) >= 3:
                    n_act_r, b_s_r, n_done_r = step_res[0], step_res[1], step_res[2]
                    n_newly_done = int(n_done_r)
                else:
                    n_act_r, b_s_r = step_res[0], step_res[1]
                n_act = int(n_act_r)
                st["ply"] = int(st["ply"]) + 1
                st["n_act"] = n_act
                if n_act > 0 and st["ply"] < max_ply:
                    if has_done_roots and n_newly_done != 0:
                        done_l = self.sp.pop_finished_roots(sid)
                        if len(done_l) > 0:
                            _harvest_roots(sid, st, done_l, is_early=True)
                    b_i = int(b_s_r)
                    if b_i != int(st["cur_bucket"]):
                        st["cur_bucket"] = b_i
                        st["n_pub"] = n_act
                        key = (sid, b_i)
                        flat_v = self._compact_pub_views.get(key)
                        if flat_v is None:
                            flat_v = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, b_i))
                            self._compact_pub_views[key] = flat_v
                        st["cur_flat"] = flat_v
                    else:
                        flat_v = st.get("cur_flat")
                        if flat_v is None:
                            flat_v = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, b_i))
                            st["cur_flat"] = flat_v
                    return (sid, None, b_i, n_act, int(st["n_pub"]), flat_v)
                return None
            if use_fused:
                n_act, b_s, act_ids, flat_u32 = self.sp.step_wave_and_pack_pub(
                    sid,
                    acts,
                    actions_are_cand_idx=True,
                    buckets=self.rollout_buckets,
                    payoff=self.u4_payoff,
                    auto_step_forced=True,
                )
                n_act = int(n_act)
                st["ply"] = int(st["ply"]) + 1
                st["n_act"] = n_act
                if n_act > 0 and st["ply"] < max_ply:
                    if has_done_roots:
                        done_l = self.sp.pop_finished_roots(sid)
                        if len(done_l) > 0:
                            _harvest_roots(sid, st, done_l, is_early=True)
                    assert flat_u32 is not None
                    b_i = int(b_s)
                    sl = None if act_ids is None else np.asarray(act_ids, dtype=np.int32)
                    if sl is not None:
                        n_pub = int(sl.size)
                    else:
                        if b_i != int(st["cur_bucket"]):
                            st["cur_bucket"] = b_i
                            st["n_pub"] = n_act
                        n_pub = int(st["n_pub"])
                    return (sid, sl, b_i, n_act, n_pub, np.asarray(flat_u32))
                return None
            n_act = int(
                self.sp.step_wave(sid, acts, actions_are_cand_idx=True, payoff=self.u4_payoff)
            )
            st["ply"] = int(st["ply"]) + 1
            st["n_act"] = n_act
            if n_act > 0 and st["ply"] < max_ply:
                if has_done_roots:
                    done_l = self.sp.pop_finished_roots(sid)
                    if len(done_l) > 0:
                        _harvest_roots(sid, st, done_l, is_early=True)
                b0 = int(st["wave"].init_bucket)
                if pick_bucket(n_act, self.rollout_buckets) == b0:
                    flat0 = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, b0))
                    return (sid, None, b0, n_act, n_l, flat0)
                sv_act = np.asarray(self.sp.get_slot_views(sid)["active"][:n_l]) > 0
                act = np.flatnonzero(sv_act).astype(np.int32)
                if act.size == 0:
                    return None
                b_i = pick_bucket(int(act.size), self.rollout_buckets)
                flat_i = np.asarray(self.sp.pack_slot_flat_pub_indexed_u32(sid, act, b_i))
                return (sid, act, b_i, int(act.size), int(act.size), flat_i)
            return None

        try:
            _fill_idle_slots()
            while in_flight:
                unit = in_flight.popleft()
                is_fused_p = bool(unit.get("fused_p", False))
                m_idx = int(unit["m_idx"])
                ready: list[tuple[int, np.ndarray | None, int, int, int, np.ndarray]] = []
                ready_m: list[
                    tuple[int, tuple[int, np.ndarray | None, int, int, int, np.ndarray]]
                ] = []
                finished_sids: list[int] = []
                members_u: list[tuple[int, np.ndarray | None, int, int]] = unit["members"]
                if (
                    is_fused_p
                    and use_fused_group_step
                    and 1 <= len(members_u) <= 3
                    and all(m_sl is None for _, m_sl, _, _ in members_u)
                    and [m_row for _, _, m_row, _ in members_u] == list(range(len(members_u)))
                ):
                    job_f = unit["fut"]
                    out_p = job_f.result() if isinstance(job_f, Future) else job_f
                    arr_p = np.asarray(out_p, dtype=np.int32)
                    g_slots = [m_sid for m_sid, _, _, _ in members_u]
                    acts_2d = np.ascontiguousarray(arr_p[: len(g_slots)], dtype=np.int32)
                    g_res = self.sp.step_fused_group_and_pack_pub_fast(
                        g_slots,
                        acts_2d,
                        actions_are_cand_idx=True,
                        auto_step_forced=bool(getattr(self.cfg, "auto_step_forced", True)),
                        lock_unified_bucket=True,
                    )
                    self._fused_group_step_calls += 1
                    n_act_list = g_res["n_active"]
                    b_list = g_res["slot_bucket"]
                    n_done_list = g_res["n_newly_done_roots"]
                    n_comp_list = g_res.get("n_compacted")
                    for k_i, s_sid in enumerate(g_slots):
                        s_st = slots[s_sid]
                        assert s_st is not None
                        s_m = int(s_st["m_idx"])
                        n_act_k = int(n_act_list[k_i])
                        b_k = int(b_list[k_i])
                        n_done_k = int(n_done_list[k_i])
                        s_st["ply"] = int(s_st["ply"]) + 1
                        s_st["n_act"] = n_act_k
                        if n_act_k > 0 and s_st["ply"] < max_ply:
                            if has_done_roots and n_done_k != 0:
                                done_l = self.sp.pop_finished_roots(s_sid)
                                if len(done_l) > 0:
                                    _harvest_roots(s_sid, s_st, done_l, is_early=True)
                            prev_b = int(s_st["cur_bucket"])
                            if b_k != prev_b:
                                s_st["cur_bucket"] = b_k
                                s_st["n_pub"] = (
                                    int(n_comp_list[k_i]) if n_comp_list is not None else n_act_k
                                )
                                key = (s_sid, b_k)
                                flat_v = self._compact_pub_views.get(key)
                                if flat_v is None:
                                    flat_v = np.asarray(self.sp.pack_slot_flat_pub_u32(s_sid, b_k))
                                    self._compact_pub_views[key] = flat_v
                                s_st["cur_flat"] = flat_v
                            else:
                                if n_comp_list is not None:
                                    s_st["n_pub"] = int(n_comp_list[k_i])
                                flat_v = s_st.get("cur_flat")
                                if flat_v is None or int(s_st["ply"]) == 1:
                                    flat_v = np.asarray(self.sp.pack_slot_flat_pub_u32(s_sid, b_k))
                                    s_st["cur_flat"] = flat_v
                            ready_m.append(
                                (s_m, (s_sid, None, b_k, n_act_k, int(s_st["n_pub"]), flat_v))
                            )
                        else:
                            finished_sids.append(s_sid)
                else:
                    for s_sid, s_acts in _collect_unit(unit):
                        s_st = slots[s_sid]
                        assert s_st is not None
                        s_m = int(s_st["m_idx"])
                        s_res = _step_slot(s_sid, s_acts)
                        if s_res is None:
                            finished_sids.append(s_sid)
                        elif is_fused_p:
                            ready_m.append((s_m, s_res))
                        else:
                            ready.append(s_res)
                if is_fused_p:
                    if len(ready_m) == p_cnt:
                        ready_m.sort(key=lambda x: x[0])
                        if not _try_submit_fused_group([it for _, it in ready_m]):
                            for r_m, r_it in ready_m:
                                _submit_single_ready(r_it, r_m)
                    else:
                        for r_m, r_it in ready_m:
                            _submit_single_ready(r_it, r_m)
                else:
                    if (
                        can_coalesce
                        and ready
                        and all(
                            r[3] <= _TAIL_COALESCE_MAX_ACT and r[4] <= _TAIL_COALESCE_MAX_PUB
                            for r in ready
                        )
                    ):
                        cur_sum = sum(r[4] for r in ready)
                        while cur_sum < max_coal_sum:
                            match_idx = -1
                            for idx_u, u_cand in enumerate(in_flight):
                                if (
                                    (not bool(u_cand.get("fused_p", False)))
                                    and int(u_cand["m_idx"]) == m_idx
                                    and bool(u_cand["tail_eligible"])
                                    and (cur_sum + int(u_cand["est_pub"])) <= max_coal_sum
                                ):
                                    match_idx = idx_u
                                    break
                            if match_idx < 0:
                                break
                            u_pull = in_flight[match_idx]
                            del in_flight[match_idx]
                            for p_sid, p_acts in _collect_unit(u_pull):
                                p_res = _step_slot(p_sid, p_acts)
                                if p_res is None:
                                    finished_sids.append(p_sid)
                                else:
                                    ready.append(p_res)
                                    cur_sum += p_res[4]
                    if len(ready) >= 2 and can_coalesce:
                        tot_pub = sum(r[4] for r in ready)
                        b_coal = pick_bucket(tot_pub, self.rollout_buckets)
                        flat_coal: np.ndarray | None = None
                        coal_bucket_tag = 0
                        # `coalesce_slots_flat_pub_u32` writes into one pool-wide cached buffer
                        # per `b_coal`; never overwrite it while an earlier zero-copy `b_coal`
                        # submission is still in flight on async JAX/PJRT.
                        coal_busy = any(int(u.get("coal_bucket", 0)) == b_coal for u in in_flight)
                        if (
                            use_cpp_coalesce
                            and all(r[1] is None for r in ready)
                            and (not coal_busy)
                        ):
                            raw_coal = np.asarray(
                                self.sp.coalesce_slots_flat_pub_u32([r[0] for r in ready], b_coal)
                            )
                            if self._h2d_exec is not None:
                                flat_coal = np.array(raw_coal, copy=True)
                            else:
                                flat_coal = raw_coal
                                coal_bucket_tag = b_coal
                            self._cpp_coalesce_calls += 1
                        else:
                            if use_cpp_coalesce and all(r[1] is None for r in ready) and coal_busy:
                                self._cpp_coalesce_busy_fallbacks += 1
                            dst_lay = self._get_flat_layout(b_coal)
                            src_lays = [self._get_flat_layout(r[2]) for r in ready]
                            if dst_lay is not None and all(ls is not None for ls in src_lays):
                                pack_items = [
                                    (r[5], ls, r[4])
                                    for r, ls in zip(ready, src_lays)
                                    if ls is not None
                                ]
                                flat_coal = pack_coalesced_flat_pub_u32(pack_items, dst_lay)
                        if flat_coal is not None:
                            self._live_slots = len(in_flight) + 1
                            fut_coal = self._submit_flat(flat_coal, b_coal, m_idx)
                            self._tail_coalesced_launches += 1
                            self._tail_coalesced_slots_saved += len(ready) - 1
                            members_c: list[tuple[int, np.ndarray | None, int, int]] = []
                            off_c = 0
                            for r_sid, r_sl, _, _, r_pub, _ in ready:
                                members_c.append((r_sid, r_sl, off_c, r_pub))
                                off_c += r_pub
                            in_flight.append(
                                {
                                    "m_idx": m_idx,
                                    "fused_p": False,
                                    "fut": fut_coal,
                                    "members": members_c,
                                    "tail_eligible": all(
                                        r[3] <= _TAIL_COALESCE_MAX_ACT
                                        and r[4] <= _TAIL_COALESCE_MAX_PUB
                                        for r in ready
                                    ),
                                    "est_pub": tot_pub,
                                    "coal_bucket": coal_bucket_tag,
                                }
                            )
                        else:
                            for item_r in ready:
                                _submit_single_ready(item_r, m_idx)
                    elif len(ready) == 1:
                        _submit_single_ready(ready[0], m_idx)
                for f_sid in finished_sids:
                    f_st = slots[f_sid]
                    assert f_st is not None
                    _finish(f_sid, f_st)
                    slots[f_sid] = None
                if pending:
                    _fill_idle_slots()
        finally:
            rem_futs: list[Future[Any]] = []
            rem_jax: list[Any] = []
            for entry in in_flight:
                rem_out = entry["fut"]
                if isinstance(rem_out, Future):
                    rem_futs.append(rem_out)
                elif hasattr(rem_out, "block_until_ready"):
                    rem_jax.append(rem_out)
                for m_sid, _, _, _ in entry["members"]:
                    rem_st = slots[m_sid]
                    if rem_st is not None:
                        rem_st["job"] = None
            if rem_futs:
                cf_wait(rem_futs)
                for fut_r in rem_futs:
                    with suppress(Exception):
                        val_r = fut_r.result()
                        if hasattr(val_r, "block_until_ready"):
                            val_r.block_until_ready()
            for j_out in rem_jax:
                with suppress(Exception):
                    j_out.block_until_ready()
            self._live_slots = 0

    def _run_stage_rollouts(
        self,
        sb_list: list[bytes],
        worlds_st: np.ndarray,
        wv_st: np.ndarray,
        root_cpos: Sequence[np.ndarray],
        root_cact: Sequence[np.ndarray],
        w_s: int,
        w_e: int,
        wave_seed: int,
        q_acc: list[np.ndarray],
        *,
        is_s4w_hard: np.ndarray | None = None,
        root_copy_ids: np.ndarray | None = None,
        q_opps_acc: list[np.ndarray] | None = None,
        root_seats_out: np.ndarray | None = None,
        root_job_ids: Sequence[int] | None = None,
        max_rollout_ply_override: int | None = None,
    ) -> None:
        # Win #1a: always keep E1 and S4W segregated (merge_within_wave_cap=False) so
        # 256-ply S4W stragglers never delay E1 stage completion/pruning or clear is_s4w=True.
        waves = plan_model_grouped_crn_waves(
            root_cpos,
            root_cact,
            w_s,
            w_e,
            len(self.portfolio_infer_params),
            self.wave_cap,
            self.rollout_buckets,
            is_s4w_hard=is_s4w_hard,
            merge_within_wave_cap=False,
        )
        self._run_wave_scheduler(
            sb_list,
            worlds_st,
            wv_st,
            w_s,
            waves,
            wave_seed,
            q_acc,
            root_copy_ids=root_copy_ids,
            q_opps_acc=q_opps_acc,
            root_seats_out=root_seats_out,
            root_job_ids=root_job_ids,
            max_rollout_ply_override=max_rollout_ply_override,
        )

    def _next_cohort_seed(
        self, cohort_idx: int, *, base_seed: int | None = None
    ) -> tuple[int, int]:
        c_i = int(cohort_idx)
        seq_c = self._cohort_call_seq.get(c_i, 0) + 1
        self._cohort_call_seq[c_i] = seq_c
        local_c = self._local_c_for_vc(c_i)
        b_seed = int(self.cfg.seed) if base_seed is None else int(base_seed)
        seed_c = (
            b_seed ^ ((local_c + 1) * 0xBF58476D1CE4E5B9) ^ (seq_c * 0x9E3779B97F4A7C15)
        ) & _MASK64
        return seq_c, seed_c

    def _gate_cohort_hard_roots(
        self,
        cohort_idx: int,
        n_hero: int,
        tok_h: np.ndarray,
        desc_h: np.ndarray,
        lc: np.ndarray,
        logits: np.ndarray,
        b1_all: np.ndarray | None,
        b2_wait_all: np.ndarray | None,
        b2_danger_all: np.ndarray | None,
        enc_all: Any | None,
        *,
        enc_row_offset: int = 0,
        event_lens_h: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        job_id_c = self._job_id_for_vc(cohort_idx)
        cfg_c = self._cfg_for_vc(cohort_idx)
        seed_job_c = self._seed_for_vc(cohort_idx)
        tel_c = self._telemetry_for_job(job_id_c)
        anti_gl = _cfg_anti_gridlock_active(cfg_c)

        margin_thr_f = float(cfg_c.margin_thr)
        threat_margin_thr_f = float(cfg_c.threat_margin_thr)
        b2_danger_thr_f = float(getattr(cfg_c, "hard_gate_b2_danger_thr", 0.0))
        min_prior_f = float(cfg_c.min_prior)
        prior_kl_floor_f = float(cfg_c.prior_kl_floor)
        shortlist_m_i = int(cfg_c.shortlist_m)

        use_cpp_gate = (
            _cpp_root_gate_enabled(self.mext)
            and n_hero > 0
            and 1 <= shortlist_m_i <= 32
            and tok_h.ndim == 3
            and tok_h.shape == (n_hero, 39, 128)
            and tok_h.dtype == np.uint16
            and desc_h.ndim == 3
            and desc_h.shape == (n_hero, 32, 16)
            and desc_h.dtype == np.int8
            and logits.ndim == 2
            and logits.shape == (n_hero, 32)
            and lc.ndim == 1
            and lc.shape == (n_hero,)
            and (
                b2_danger_all is None
                or (b2_danger_all.ndim == 3 and b2_danger_all.shape == (n_hero, 3, 34))
            )
            and math.isfinite(margin_thr_f)
            and math.isfinite(threat_margin_thr_f)
            and math.isfinite(b2_danger_thr_f)
            and b2_danger_thr_f >= 0.0
            and math.isfinite(min_prior_f)
            and min_prior_f >= 0.0
            and math.isfinite(prior_kl_floor_f)
            and prior_kl_floor_f <= 0.0
        )

        is_s4w_hard: np.ndarray | None = None
        if use_cpp_gate:
            rg = self.mext.gate_and_build_shortlists_batch(
                np.ascontiguousarray(logits, dtype=np.float32),
                np.ascontiguousarray(desc_h, dtype=np.int8),
                np.ascontiguousarray(lc, dtype=np.int32),
                np.ascontiguousarray(tok_h, dtype=np.uint16),
                b2_danger=(
                    None
                    if b2_danger_all is None
                    else np.ascontiguousarray(b2_danger_all, dtype=np.float32)
                ),
                margin_thr=margin_thr_f,
                threat_margin_thr=threat_margin_thr_f,
                hard_gate_b2_danger_thr=b2_danger_thr_f,
                min_prior=min_prior_f,
                prior_kl_floor=prior_kl_floor_f,
                shortlist_m=shortlist_m_i,
                agari_certified=bool(cfg_c.agari_certified),
                collapse_red5_dominated=bool(cfg_c.collapse_red5_dominated),
                hard_gate_threat_only=bool(getattr(cfg_c, "hard_gate_threat_only", False)),
                hard_gate_exclude_calm_hero_rc=bool(
                    getattr(cfg_c, "hard_gate_exclude_calm_hero_rc", False)
                ),
                inject_safe_shortlist=bool(cfg_c.inject_safe_shortlist),
                stratify_defensive=bool(cfg_c.stratify_defensive),
                oorasu_4th_kl_guard=bool(cfg_c.oorasu_4th_kl_guard),
                num_threads=max(0, int(getattr(self.cfg, "num_threads", 0))),
            )
            chosen = np.asarray(rg["chosen"], dtype=np.int32)
            n_forced = int(rg["n_forced"])
            tel_c.forced_turns += n_forced
            tel_c.decision_turns += n_hero - n_forced
            n_hard = int(rg["n_hard"])
            if n_hard == 0:
                return chosen, None
            tel_c.hard_turns += n_hard
            tel_c.safe_shortlist_injections += int(rg["n_injected"])
            h_slots = np.asarray(rg["hard_slots"], dtype=np.int32)
            h_slots_l = [int(x) for x in h_slots]
            cands_mat = np.asarray(rg["cands"], dtype=np.int32)
            cand_cnt = np.asarray(rg["cand_cnt"], dtype=np.int32)
            lps_mat = np.asarray(rg["log_pis"], dtype=np.float64)
            h_cands = [cands_mat[i, : int(cand_cnt[i])] for i in range(n_hard)]
            h_lps = [lps_mat[i, : int(cand_cnt[i])] for i in range(n_hard)]
            cand_mask = np.asarray(rg["cand_tile_mask"], dtype=np.float32)
            sl_faces_raw = np.asarray(rg["sl_faces"], dtype=np.int32)
            valid_fcols = np.flatnonzero(np.any(sl_faces_raw >= 0, axis=0))
            m_faces_out = int(valid_fcols[-1]) + 1 if valid_fcols.size > 0 else 0
            sl_faces = np.ascontiguousarray(sl_faces_raw[:, :m_faces_out], dtype=np.int32)
            sl_has_non_discard = np.asarray(rg["sl_has_non_discard"], dtype=np.bool_)
            is_s4w_hard = np.asarray(rg["is_s4w_hard"], dtype=np.bool_)
            hero_seats = np.asarray(rg["hero_seats"], dtype=np.int32) if anti_gl else None
            desc_hard = desc_h[h_slots]
            tok_hard = tok_h[h_slots]
        else:
            eff_logits, chosen, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(
                logits,
                desc_h,
                lc,
                tok_h,
                agari_certified=cfg_c.agari_certified,
                collapse_red5_dominated=cfg_c.collapse_red5_dominated,
            )
            n_forced = int(np.sum(lc < 2))
            tel_c.forced_turns += n_forced
            tel_c.decision_turns += n_hero - n_forced

            h_slots_l, h_cands, h_lps, n_inj = select_hard_turn_shortlists_np(
                eff_logits,
                desc_h,
                lc,
                tok_h,
                has_ct,
                eff_cnt,
                margin_thr=cfg_c.margin_thr,
                shortlist_m=cfg_c.shortlist_m,
                min_prior=cfg_c.min_prior,
                threat_margin_thr=cfg_c.threat_margin_thr,
                inject_safe_shortlist=cfg_c.inject_safe_shortlist,
                stratify_defensive=cfg_c.stratify_defensive,
                zero_risk_3x34=None,
                b2_danger_3x34=b2_danger_all,
                hard_gate_threat_only=bool(getattr(cfg_c, "hard_gate_threat_only", False)),
                hard_gate_b2_danger_thr=b2_danger_thr_f,
                hard_gate_exclude_calm_hero_rc=bool(
                    getattr(cfg_c, "hard_gate_exclude_calm_hero_rc", False)
                ),
            )
            n_hard = len(h_slots_l)
            if n_hard == 0:
                return chosen, None
            tel_c.hard_turns += n_hard
            tel_c.safe_shortlist_injections += n_inj

            h_slots = np.asarray(h_slots_l, dtype=np.int32)
            if prior_kl_floor_f < 0.0:
                if cfg_c.oorasu_4th_kl_guard:
                    skip_floor_m = detect_oorasu_4th_must_push_np(tok_h[h_slots])
                    h_lps = [
                        apply_prior_kl_floor_np(
                            lp, cfg_c.prior_kl_floor, skip_floor=bool(skip_floor_m[g])
                        )
                        for g, lp in enumerate(h_lps)
                    ]
                else:
                    h_lps = [apply_prior_kl_floor_np(lp, cfg_c.prior_kl_floor) for lp in h_lps]
            desc_hard = desc_h[h_slots]
            tok_hard = tok_h[h_slots]
            cand_mask = extract_top2_cand_tile_mask_np(desc_hard, h_cands)
            sl_faces = extract_shortlist_tile_faces_np(
                desc_hard, h_cands, max_m=max(4, shortlist_m_i)
            )
            sl_has_non_discard = extract_shortlist_has_non_discard_np(desc_hard, h_cands)
            hero_seats = _extract_hero_seats_from_tok_np(tok_hard) if anti_gl else None

        sb_raw, aids_32 = self.eval_pool.get_hero_state_bytes_and_actions(cohort_idx, h_slots)
        sb_list, aids = [bytes(b) for b in sb_raw], np.asarray(aids_32, dtype=np.int32)
        b1_h = b1_all[h_slots] if b1_all is not None else None
        b2_h = b2_wait_all[h_slots] if b2_wait_all is not None else None
        b2_danger_h = b2_danger_all[h_slots] if b2_danger_all is not None else None
        enc_idx = (
            (h_slots + np.int32(enc_row_offset))
            if (enc_all is not None and int(enc_row_offset) != 0)
            else (h_slots if enc_all is not None else None)
        )

        seq_c, seed_c = self._next_cohort_seed(cohort_idx, base_seed=seed_job_c)
        snaps_bytes, snap_mask = fetch_hero_riichi_snaps(self.eval_pool, cohort_idx, h_slots, cfg_c)
        root_steps = (
            (
                np.asarray(event_lens_h[h_slots], dtype=np.int32)
                if event_lens_h is not None
                else np.zeros((n_hard,), dtype=np.int32)
            )
            if anti_gl
            else None
        )
        return chosen, {
            "cohort_idx": int(cohort_idx),
            "job_id": job_id_c,
            "job_cfg": cfg_c,
            "job_seed": seed_job_c,
            "h_slots_l": h_slots_l,
            "h_slots": h_slots,
            "h_cands": h_cands,
            "h_lps": h_lps,
            "sb_list": sb_list,
            "aids": aids,
            "tok_hard": tok_hard,
            "desc_hard": desc_hard,
            "b1_h": b1_h,
            "b2_h": b2_h,
            "b2_danger_h": b2_danger_h,
            "enc_all": enc_all,
            "enc_idx": enc_idx,
            "seq_c": seq_c,
            "seed_c": seed_c,
            "cand_mask": cand_mask,
            "sl_faces": sl_faces,
            "sl_has_non_discard": sl_has_non_discard,
            "is_s4w_hard": is_s4w_hard,
            "snaps_bytes": snaps_bytes,
            "snap_mask": snap_mask,
            "hero_seats": hero_seats,
            "root_steps": root_steps,
        }

    def _finalize_cohort_hard_roots(
        self,
        gated: dict[str, Any],
        *,
        precomputed_proposal: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]
        | None = None,
        precomputed_phys: np.ndarray | None = None,
        precomputed_sc_ic: np.ndarray | None = None,
    ) -> dict[str, Any]:
        cfg_c: V8SearchConfig = gated.get("job_cfg", self.cfg)
        job_id_c = int(gated.get("job_id", 0))
        seed_job_c = int(gated.get("job_seed", int(cfg_c.seed)))
        tel_c = self._telemetry_for_job(job_id_c)
        resamp_mode = resolve_resampler(
            getattr(cfg_c, "resampler", ""), bool(getattr(cfg_c, "cube_compress", False))
        )
        want_s2_ctx = (resamp_mode == "rank_cube") and (not cfg_c.oracle_belief)
        want_cv = bool(getattr(cfg_c, "use_residual_cv", False)) and (not cfg_c.oracle_belief)
        defer_rc_s1 = (
            want_s2_ctx
            and bool(cfg_c.seq_halving)
            and (not bool(cfg_c.adaptive_k))
            and int(cfg_c.k_worlds) >= 32
            and (int(cfg_c.k_worlds) % 2) == 0
        )
        s2_ctx: dict[str, Any] | None = {} if want_s2_ctx else None
        cv_ctx: dict[str, Any] | None = {} if want_cv else None
        shw_kw: dict[str, Any] = {
            "cand_tile_mask": gated["cand_mask"],
            "snaps_bytes": gated["snaps_bytes"],
            "snap_mask": gated["snap_mask"],
            "shortlist_tile_faces": gated["sl_faces"],
            "enc_indices": gated["enc_idx"],
            "b2_danger_h": gated.get("b2_danger_h"),
            "cfg_override": cfg_c,
            "telemetry_override": tel_c,
        }
        sl_hnd = gated.get("sl_has_non_discard")
        if sl_hnd is not None and bool(np.any(sl_hnd)):
            shw_kw["shortlist_has_non_discard"] = sl_hnd
        if want_s2_ctx:
            shw_kw["rank_cube_stage2_ctx"] = s2_ctx
        if want_cv:
            shw_kw["residual_cv_ctx"] = cv_ctx
        if defer_rc_s1:
            shw_kw["rank_cube_stage0_only"] = True
        if precomputed_proposal is not None:
            shw_kw["precomputed_proposal"] = precomputed_proposal
        if precomputed_phys is not None:
            shw_kw["precomputed_phys"] = precomputed_phys
        if precomputed_sc_ic is not None:
            shw_kw["precomputed_sc_ic"] = precomputed_sc_ic
        worlds, wv, weights = self._sample_hard_worlds(
            gated["sb_list"],
            gated["tok_hard"],
            gated["b1_h"],
            gated["b2_h"],
            gated["enc_all"],
            gated["seed_c"],
            **shw_kw,
        )
        desc_hard = gated["desc_hard"]
        h_cands = gated["h_cands"]
        cv_aligned = (
            align_residual_cv_to_candidates_np(cv_ctx, desc_hard, h_cands) if want_cv else None
        )
        cohort_idx = int(gated["cohort_idx"])
        local_c = self._local_c_for_vc(cohort_idx)
        seq_c = int(gated["seq_c"])
        copy_ids = np.asarray(
            [_make_root_copy_id(local_c, int(si), seq_c) for si in gated["h_slots_l"]],
            dtype=np.int32,
        )
        is_s4w_hard = (
            gated["is_s4w_hard"]
            if gated.get("is_s4w_hard") is not None
            else detect_s4w_roots_np(gated["tok_hard"])
        )
        return {
            "cohort_idx": cohort_idx,
            "job_id": job_id_c,
            "job_cfg": cfg_c,
            "job_seed": seed_job_c,
            "h_slots": gated["h_slots"],
            "h_cands": h_cands,
            "h_lps": gated["h_lps"],
            "sb_list": gated["sb_list"],
            "aids": gated["aids"],
            "worlds": worlds,
            "wv": wv,
            "weights": weights,
            "copy_ids": copy_ids,
            "is_s4w_hard": is_s4w_hard,
            "desc_hard": desc_hard,
            "rank_cube_stage2_ctx": s2_ctx if (s2_ctx is not None and len(s2_ctx) > 0) else None,
            "cv_bank_mean": None if cv_aligned is None else cv_aligned[0],
            "cv_sel": None if cv_aligned is None else cv_aligned[1],
            "hero_seats": gated.get("hero_seats"),
            "root_steps": gated.get("root_steps"),
        }

    def _prepare_cohort_hard_roots(
        self,
        cohort_idx: int,
        n_hero: int,
        tok_h: np.ndarray,
        desc_h: np.ndarray,
        lc: np.ndarray,
        logits: np.ndarray,
        b1_all: np.ndarray | None,
        b2_wait_all: np.ndarray | None,
        b2_danger_all: np.ndarray | None,
        enc_all: Any | None,
        *,
        enc_row_offset: int = 0,
        event_lens_h: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        chosen, gated = self._gate_cohort_hard_roots(
            cohort_idx,
            n_hero,
            tok_h,
            desc_h,
            lc,
            logits,
            b1_all,
            b2_wait_all,
            b2_danger_all,
            enc_all,
            enc_row_offset=enc_row_offset,
            event_lens_h=event_lens_h,
        )
        if gated is None:
            return chosen, None
        return chosen, self._finalize_cohort_hard_roots(gated)

    def _run_hard_roots_rollouts_and_select(
        self,
        sb_list: list[bytes],
        aids: np.ndarray,
        h_cands: list[np.ndarray],
        h_lps: list[np.ndarray],
        worlds: np.ndarray,
        wv: np.ndarray,
        weights: np.ndarray,
        is_s4w_hard: np.ndarray,
        root_copy_ids: np.ndarray,
        *,
        desc_hard: np.ndarray | None = None,
        rank_cube_stage2_slices: Sequence[tuple[int, int, dict[str, Any]]] | None = None,
        cv_bank_mean: Sequence[np.ndarray | None] | None = None,
        cv_sel: Sequence[np.ndarray | None] | None = None,
        hero_seats: np.ndarray | None = None,
        root_steps: np.ndarray | None = None,
        root_job_ids: Sequence[int] | None = None,
        root_cfgs: Sequence[V8SearchConfig] | None = None,
        root_seeds: Sequence[int] | None = None,
    ) -> list[int | None]:
        n_hard = len(h_cands)
        if n_hard == 0:
            return []
        eff_job_ids = [0] * n_hard if root_job_ids is None else [int(x) for x in root_job_ids]
        eff_cfgs = [self.cfg] * n_hard if root_cfgs is None else list(root_cfgs)
        eff_seeds = (
            [int(c.seed) for c in eff_cfgs] if root_seeds is None else [int(x) for x in root_seeds]
        )

        # Partition only if roots carry different rollout seeds or rollout schedules; all jobs
        # sharing one `(job_seed, k_worlds, seq_halving, adaptive_k, adaptive_k_min, max_ply)`
        # run together in ONE shared wave scheduler pass with per-root `cfg_g` and telemetry.
        r_keys = [_cfg_rollout_key(eff_cfgs[g], eff_seeds[g]) for g in range(n_hard)]
        uniq_r_keys = list(dict.fromkeys(r_keys))
        if len(uniq_r_keys) > 1:
            selected_all: list[int | None] = [None] * n_hard
            for rk in uniq_r_keys:
                idxs = [g for g in range(n_hard) if r_keys[g] == rk]
                idx_arr = np.asarray(idxs, dtype=np.intp)
                sub_s2: list[tuple[int, int, dict[str, Any]]] | None = None
                if rank_cube_stage2_slices:
                    idx_pos = {g: p for p, g in enumerate(idxs)}
                    sub_s2_l: list[tuple[int, int, dict[str, Any]]] = []
                    for s_off, s_end, s_ctx in rank_cube_stage2_slices:
                        if all(g in idx_pos for g in range(s_off, s_end)):
                            new_off = idx_pos[s_off]
                            if all(idx_pos[s_off + k] == new_off + k for k in range(s_end - s_off)):
                                sub_s2_l.append((new_off, new_off + (s_end - s_off), s_ctx))
                    if sub_s2_l:
                        sub_s2 = sub_s2_l
                sub_sel = self._run_hard_roots_rollouts_and_select(
                    [sb_list[g] for g in idxs],
                    aids[idx_arr],
                    [h_cands[g] for g in idxs],
                    [h_lps[g] for g in idxs],
                    worlds[idx_arr],
                    wv[idx_arr],
                    weights[idx_arr],
                    is_s4w_hard[idx_arr],
                    root_copy_ids[idx_arr],
                    desc_hard=None if desc_hard is None else desc_hard[idx_arr],
                    rank_cube_stage2_slices=sub_s2,
                    cv_bank_mean=(
                        None if cv_bank_mean is None else [cv_bank_mean[g] for g in idxs]
                    ),
                    cv_sel=None if cv_sel is None else [cv_sel[g] for g in idxs],
                    hero_seats=None if hero_seats is None else hero_seats[idx_arr],
                    root_steps=None if root_steps is None else root_steps[idx_arr],
                    root_job_ids=[eff_job_ids[g] for g in idxs],
                    root_cfgs=[eff_cfgs[g] for g in idxs],
                    root_seeds=[eff_seeds[g] for g in idxs],
                )
                for g, val in zip(idxs, sub_sel):
                    selected_all[g] = val
            return selected_all

        sched_cfg = eff_cfgs[0]
        k_tot = int(sched_cfg.k_worlds)
        want_q_opps = any(_cfg_want_q_opps(c) for c in eff_cfgs)
        anti_gridlock_any = any(_cfg_anti_gridlock_active(c) for c in eff_cfgs)
        surv = [np.arange(int(c.size), dtype=np.int32) for c in h_cands]
        eval_surv = [s.copy() for s in surv]
        k_used = [0] * n_hard
        q_acc = [np.full((int(c.size), k_tot), np.nan, dtype=np.float64) for c in h_cands]
        q_opps_acc = (
            [np.full((3, int(c.size), k_tot), np.nan, dtype=np.float64) for c in h_cands]
            if want_q_opps
            else None
        )
        resolved_seats = (
            (
                np.array(hero_seats, dtype=np.int32, copy=True)
                if hero_seats is not None
                else np.zeros((n_hard,), dtype=np.int32)
            )
            if anti_gridlock_any
            else None
        )
        resolved_steps = (
            (
                np.asarray(root_steps, dtype=np.int32)
                if root_steps is not None
                else np.zeros((n_hard,), dtype=np.int32)
            )
            if anti_gridlock_any
            else None
        )
        w_seed = (int(eff_seeds[0]) ^ 0x517CC1B727220A95) & _MASK64
        sched_adaptive_k = bool(sched_cfg.adaptive_k)
        sched_seq_halving = bool(sched_cfg.seq_halving)
        sched_max_ply = int(sched_cfg.max_rollout_ply)
        if sched_adaptive_k:
            stages = plan_adaptive_k_stages(sched_cfg.adaptive_k_min, k_tot)
        else:
            max_m = max(int(c.size) for c in h_cands)
            sh_st = plan_seq_halving_stages(max_m, k_tot, seq_halving=sched_seq_halving)
            stages = tuple((ws, we) for ws, we, _ in sh_st)

        # If Stage-1 compression was deferred for `rank_cube` + `seq_halving` but this batch
        # has only 1 flat stage (`max_m < 4`), materialize Stage 1 before rollouts start.
        if rank_cube_stage2_slices and (len(stages) == 1 or sched_adaptive_k):
            for s_off, s_end, s_ctx in rank_cube_stage2_slices:
                if not bool(s_ctx.get("stage1_deferred", False)):
                    continue
                cd_flat_kw: dict[str, Any] = {
                    "global_roots": list(range(s_off, s_end)),
                    "local_roots": list(range(s_end - s_off)),
                    "h_cands": h_cands,
                    "desc_hard": desc_hard,
                }
                if cv_sel is not None and all(cv_sel[g] is not None for g in range(s_off, s_end)):
                    cd_flat_kw["cv_sel_list"] = cv_sel
                complete_deferred_rank_cube_stage1_np(s_ctx, worlds, wv, weights, **cd_flat_kw)

        def _maybe_recompress_stage2(target_roots: Sequence[int], w_e: int, r_i: int) -> None:
            if (
                (not rank_cube_stage2_slices)
                or desc_hard is None
                or sched_adaptive_k
                or (r_i + 1) >= len(stages)
            ):
                return
            nxt_ws, nxt_we = stages[r_i + 1]
            if nxt_ws != w_e or nxt_we != k_tot:
                return
            for s_off, s_end, s_ctx in rank_cube_stage2_slices:
                if int(s_ctx.get("k0", -1)) != nxt_ws or int(s_ctx.get("k1", -1)) != (
                    nxt_we - nxt_ws
                ):
                    continue
                g_sel = [g for g in target_roots if s_off <= g < s_end and int(surv[g].size) == 2]
                if g_sel:
                    l_sel = [g - s_off for g in g_sel]
                    rc_kw: dict[str, Any] = {
                        "global_roots": g_sel,
                        "local_roots": l_sel,
                        "surv": surv,
                        "h_cands": h_cands,
                        "desc_hard": desc_hard,
                    }
                    if cv_sel is not None and all(cv_sel[g] is not None for g in g_sel):
                        rc_kw["cv_sel_list"] = cv_sel
                    recompress_rank_cube_stage2_survivors_np(s_ctx, worlds, wv, weights, **rc_kw)
                if bool(s_ctx.get("stage1_deferred", False)):
                    g_def = [
                        g for g in target_roots if s_off <= g < s_end and int(surv[g].size) != 2
                    ]
                    if g_def:
                        l_def = [g - s_off for g in g_def]
                        cd_kw: dict[str, Any] = {
                            "global_roots": g_def,
                            "local_roots": l_def,
                            "h_cands": h_cands,
                            "desc_hard": desc_hard,
                        }
                        if cv_sel is not None and all(cv_sel[g] is not None for g in g_def):
                            cd_kw["cv_sel_list"] = cv_sel
                        complete_deferred_rank_cube_stage1_np(s_ctx, worlds, wv, weights, **cd_kw)

        empty_i32 = np.zeros((0,), dtype=np.int32)
        has_s4w = bool(np.any(is_s4w_hard))
        has_custom_stage_runner = "_run_stage_rollouts" in self.__dict__
        has_done_roots = bool(
            getattr(sched_cfg, "per_root_s1_s2_overlap", True)
            and hasattr(self.sp, "pop_finished_roots")
        )
        pass_job_ids = eff_job_ids if self.telemetry_by_job is not None else None

        def _halve_root_with_cfg(g: int, r_i: int, w_e: int) -> None:
            r0_of_3 = len(stages) == 3 and r_i == 0
            m0 = int(h_cands[g].size)
            keep = math.ceil(m0 / 2) if r0_of_3 else 2
            if (r0_of_3 and m0 < 5) or ((not r0_of_3) and m0 < 4) or surv[g].size <= keep:
                return
            cfg_g = eff_cfgs[g]
            s, wc = surv[g], weights[g, :w_e]
            if float(np.sum(wc)) <= 0.0:
                wc = np.ones(w_e, dtype=np.float64)
            cvm_g = None if cv_bank_mean is None else cv_bank_mean[g]
            cvs_g = None if cv_sel is None else cv_sel[g]
            if cvm_g is not None and cvs_g is not None:
                ds = select_v8_search_action(
                    h_lps[g][s],
                    q_acc[g][s, :w_e],
                    wc,
                    cfg_g.tau,
                    ctrl_bank_mean=cvm_g[s],
                    ctrl_worlds=cvs_g[s, :w_e],
                )
            else:
                ds = select_v8_search_action(h_lps[g][s], q_acc[g][s, :w_e], wc, cfg_g.tau)
            want_q_g = _cfg_want_q_opps(cfg_g)
            surv[g] = _select_halving_survivors_np(
                s,
                ds.scores,
                keep,
                pin_incumbent=want_q_g,
                q_opps_w=(
                    None if (not want_q_g or q_opps_acc is None) else q_opps_acc[g][:, s, :w_e]
                ),
                w_c=wc if want_q_g else None,
                mp_pikl_leak_weight=float(getattr(cfg_g, "mp_pikl_leak_weight", 0.0)),
                margin_gate_tau_m=float(getattr(cfg_g, "margin_gate_tau_m", -1.0)),
            )

        def _halve_roots_batch(root_indices: Sequence[int], r_i: int, w_e: int) -> None:
            r0_of_3 = len(stages) == 3 and r_i == 0
            elig: list[tuple[int, int]] = []
            for g in root_indices:
                m0 = int(h_cands[g].size)
                keep = math.ceil(m0 / 2) if r0_of_3 else 2
                if (r0_of_3 and m0 < 5) or ((not r0_of_3) and m0 < 4) or surv[g].size <= keep:
                    continue
                elig.append((int(g), keep))
            if not elig:
                return
            if not _cpp_search_select_enabled(self.mext, "select_halving_survivors_batch_f64"):
                for g, _ in elig:
                    _halve_root_with_cfg(g, r_i, w_e)
                return
            groups: dict[tuple[float, float, float, int, bool, bool, bool], list[int]] = {}
            for g, keep in elig:
                cfg_g = eff_cfgs[g]
                want_q_g = _cfg_want_q_opps(cfg_g)
                has_opps = want_q_g and (q_opps_acc is not None)
                mg_tau_g = float(getattr(cfg_g, "margin_gate_tau_m", -1.0)) if has_opps else -1.0
                mp_leak_g = (
                    0.0
                    if (not has_opps or mg_tau_g >= 0.0)
                    else max(0.0, float(getattr(cfg_g, "mp_pikl_leak_weight", 0.0)))
                )
                need_q_g = has_opps and (mp_leak_g > 0.0 or mg_tau_g >= 0.0)
                has_cv = (
                    cv_bank_mean is not None
                    and cv_sel is not None
                    and cv_bank_mean[g] is not None
                    and cv_sel[g] is not None
                )
                key = (
                    float(cfg_g.tau),
                    mp_leak_g,
                    mg_tau_g,
                    int(keep),
                    bool(want_q_g),
                    bool(need_q_g),
                    bool(has_cv),
                )
                groups.setdefault(key, []).append(g)
            cfg_nt = max(0, int(getattr(self.cfg, "num_threads", 0)))
            for (
                tau_k,
                mp_leak_k,
                mg_tau_k,
                keep_k,
                pin_k,
                need_q_k,
                has_cv_k,
            ), g_list in groups.items():
                log_pi_b, q_b, w_b, surv_b, cnt_b, ku_b, qo_b, cvm_b, cvw_b = (
                    _pack_search_select_batch(
                        g_list,
                        h_lps,
                        q_acc,
                        weights,
                        surv,
                        [w_e] * len(g_list),
                        w_e,
                        q_opps_acc=q_opps_acc if need_q_k else None,
                        cv_bank_mean=cv_bank_mean if has_cv_k else None,
                        cv_sel=cv_sel if has_cv_k else None,
                        check_q_opps_finite=need_q_k,
                    )
                )
                eff_nt = 1 if len(g_list) <= 256 else cfg_nt
                surv_out, surv_out_cnt = self.mext.select_halving_survivors_batch_f64(
                    log_pi_b,
                    q_b,
                    w_b,
                    surv_b,
                    cnt_b,
                    ku_b,
                    q_opps_acc=qo_b,
                    cv_mean=cvm_b,
                    cv_worlds=cvw_b,
                    tau=tau_k,
                    prior_kl_floor=0.0,
                    mp_pikl_leak_weight=mp_leak_k,
                    margin_gate_tau_m=mg_tau_k,
                    keep_k=keep_k,
                    pin_incumbent=pin_k,
                    num_threads=eff_nt,
                )
                self._cpp_halving_batch_calls += 1
                s_out_np = np.asarray(surv_out, dtype=np.int32)
                c_out_np = np.asarray(surv_out_cnt, dtype=np.int32)
                for i, g in enumerate(g_list):
                    surv[g] = np.ascontiguousarray(s_out_np[i, : int(c_out_np[i])], dtype=np.int32)

        if (
            sched_seq_halving
            and (not sched_adaptive_k)
            and len(stages) >= 2
            and (not has_custom_stage_runner)
        ):
            grp_roots = (
                [g for g in range(n_hard) if not bool(is_s4w_hard[g])],
                [g for g in range(n_hard) if bool(is_s4w_hard[g])],
            )
            s2_min_by_grp = (
                max(1, int(getattr(sched_cfg, "s2_overlap_min_roots_e1", 32))),
                max(1, int(getattr(sched_cfg, "s2_overlap_min_roots_s4w", 16))),
            )
            wave_meta: dict[int, tuple[int, int]] = {}
            root_stage_waves_rem = [0] * n_hard
            stage_roots_rem: dict[tuple[int, int], int] = {
                (grp, r_i): len(grp_roots[grp])
                for grp in (0, 1)
                if grp_roots[grp]
                for r_i in range(len(stages))
            }
            ready_next: dict[tuple[int, int], list[int]] = {}

            def _plan_roots_for_stage(
                grp: int, r_i: int, roots: Sequence[int]
            ) -> list[PlannedWave]:
                if not roots:
                    return []
                w_s, w_e = stages[r_i]
                r_set = {int(g) for g in roots}
                s_cpos = [surv[g] if g in r_set else empty_i32 for g in range(n_hard)]
                s_cact = [
                    aids[g, h_cands[g][surv[g]]] if g in r_set else empty_i32 for g in range(n_hard)
                ]
                for g in r_set:
                    eval_surv[g] = surv[g].copy()
                    k_used[g] = w_e
                w_grp = plan_model_grouped_crn_waves(
                    s_cpos,
                    s_cact,
                    w_s,
                    w_e,
                    len(self.portfolio_infer_params),
                    self.wave_cap,
                    self.rollout_buckets,
                    is_s4w_hard=is_s4w_hard,
                )
                for w_item in w_grp:
                    wave_meta[id(w_item)] = (grp, r_i)
                    for rg in w_item.root_ids.tolist():
                        root_stage_waves_rem[int(rg)] += 1
                return w_grp

            def _maybe_flush_ready(
                grp: int, next_r_i: int, n_in_flight: int, *, force: bool = False
            ) -> list[PlannedWave]:
                q_roots = ready_next.get((grp, next_r_i))
                if not q_roots:
                    return []
                prev_r_i = next_r_i - 1
                prev_all_done = stage_roots_rem.get((grp, prev_r_i), 0) <= 0
                should_flush = force or prev_all_done
                if (not should_flush) and has_done_roots:
                    should_flush = (len(q_roots) >= s2_min_by_grp[grp]) or (
                        n_in_flight <= 1 and len(q_roots) >= 4
                    )
                if not should_flush:
                    return []
                batch_roots = sorted(q_roots)
                ready_next[(grp, next_r_i)] = []
                _, prev_we = stages[prev_r_i]
                _halve_roots_batch(batch_roots, prev_r_i, prev_we)
                _maybe_recompress_stage2(batch_roots, prev_we, prev_r_i)
                return _plan_roots_for_stage(grp, next_r_i, batch_roots)

            def _on_roots_done(
                w: PlannedWave, done_global: Sequence[int], n_in_flight: int
            ) -> list[PlannedWave]:
                meta = wave_meta.get(id(w))
                if meta is None:
                    return []
                grp, r_i = meta
                _, w_e = stages[r_i]
                has_next = (w_e < k_tot) and ((r_i + 1) < len(stages))
                newly_ready = False
                for rg in done_global:
                    root_stage_waves_rem[rg] -= 1
                    if root_stage_waves_rem[rg] == 0:
                        stage_roots_rem[(grp, r_i)] = stage_roots_rem.get((grp, r_i), 1) - 1
                        if has_next:
                            ready_next.setdefault((grp, r_i + 1), []).append(rg)
                            newly_ready = True
                if has_next and (newly_ready or stage_roots_rem.get((grp, r_i), 0) <= 0):
                    return _maybe_flush_ready(grp, r_i + 1, n_in_flight)
                return []

            def _on_wave_done_n(w: PlannedWave, n_in_flight: int) -> list[PlannedWave]:
                wave_meta.pop(id(w), None)
                if (not has_done_roots) or n_in_flight > 1:
                    return []
                out_w: list[PlannedWave] = []
                for g_k, nr_k in list(ready_next.keys()):
                    out_w.extend(_maybe_flush_ready(g_k, nr_k, n_in_flight))
                return out_w

            init_waves = _plan_roots_for_stage(1, 0, grp_roots[1]) + _plan_roots_for_stage(
                0, 0, grp_roots[0]
            )
            sched_kw: dict[str, Any] = {
                "root_copy_ids": root_copy_ids,
                "on_roots_done": _on_roots_done,
                "on_wave_done_n": _on_wave_done_n,
                "max_rollout_ply_override": sched_max_ply,
            }
            if pass_job_ids is not None:
                sched_kw["root_job_ids"] = pass_job_ids
            if q_opps_acc is not None:
                sched_kw["q_opps_acc"] = q_opps_acc
            if resolved_seats is not None:
                sched_kw["root_seats_out"] = resolved_seats
            self._run_wave_scheduler(
                sb_list,
                worlds,
                wv,
                0,
                init_waves,
                w_seed,
                q_acc,
                **sched_kw,
            )
        else:
            stage_s4w = is_s4w_hard if (has_s4w and (not has_custom_stage_runner)) else None
            for r_i, (w_s, w_e) in enumerate(stages):
                active_g = [g for g in range(n_hard) if (not sched_adaptive_k) or surv[g].size >= 2]
                if not active_g:
                    break
                act_set = set(active_g)
                s_cpos = [surv[g] if g in act_set else empty_i32 for g in range(n_hard)]
                s_cact = [
                    aids[g, h_cands[g][surv[g]]] if g in act_set else empty_i32
                    for g in range(n_hard)
                ]
                for g in active_g:
                    eval_surv[g] = surv[g].copy()
                    k_used[g] = w_e
                if has_custom_stage_runner:
                    self._run_stage_rollouts(
                        sb_list,
                        worlds[:, w_s:w_e],
                        wv[:, w_s:w_e],
                        s_cpos,
                        s_cact,
                        w_s,
                        w_e,
                        w_seed,
                        q_acc,
                    )
                else:
                    stage_kw: dict[str, Any] = {
                        "root_copy_ids": root_copy_ids,
                        "max_rollout_ply_override": sched_max_ply,
                    }
                    if pass_job_ids is not None:
                        stage_kw["root_job_ids"] = pass_job_ids
                    if stage_s4w is not None:
                        stage_kw["is_s4w_hard"] = stage_s4w
                    if q_opps_acc is not None:
                        stage_kw["q_opps_acc"] = q_opps_acc
                    if resolved_seats is not None:
                        stage_kw["root_seats_out"] = resolved_seats
                    self._run_stage_rollouts(
                        sb_list,
                        worlds[:, w_s:w_e],
                        wv[:, w_s:w_e],
                        s_cpos,
                        s_cact,
                        w_s,
                        w_e,
                        w_seed,
                        q_acc,
                        **stage_kw,
                    )
                if w_e == k_tot:
                    break
                if sched_adaptive_k:
                    for g in active_g:
                        cfg_g = eff_cfgs[g]
                        wc = weights[g, :w_e]
                        if float(np.sum(wc)) > 0.0:
                            cvm_g = None if cv_bank_mean is None else cv_bank_mean[g]
                            cvs_g = None if cv_sel is None else cv_sel[g]
                            if cvm_g is not None and cvs_g is not None:
                                kl = asympcs_prune_survivors(
                                    h_lps[g][surv[g]],
                                    q_acc[g][surv[g], :w_e],
                                    wc,
                                    cfg_g.tau,
                                    cfg_g.adaptive_alpha,
                                    m_init=int(h_cands[g].size),
                                    ctrl_bank_mean=cvm_g[surv[g]],
                                    ctrl_worlds=cvs_g[surv[g], :w_e],
                                )
                            else:
                                kl = asympcs_prune_survivors(
                                    h_lps[g][surv[g]],
                                    q_acc[g][surv[g], :w_e],
                                    wc,
                                    cfg_g.tau,
                                    cfg_g.adaptive_alpha,
                                    m_init=int(h_cands[g].size),
                                )
                            next_s = surv[g][kl]
                            if (
                                _cfg_want_q_opps(cfg_g)
                                and next_s.size >= 2
                                and (0 in surv[g])
                                and (0 not in next_s)
                            ):
                                next_s = np.sort(np.append(next_s, np.int32(0))).astype(np.int32)
                            surv[g] = next_s
                else:
                    _halve_roots_batch(range(n_hard), r_i, w_e)
                    _maybe_recompress_stage2(range(n_hard), w_e, r_i)

        selected: list[int | None] = [None] * n_hard
        if _cpp_search_select_enabled(self.mext, "select_final_actions_batch_f64"):
            surv_fin = eval_surv if sched_adaptive_k else surv
            fin_groups: dict[tuple[float, float, float, float, float, bool, bool], list[int]] = {}
            for g in range(n_hard):
                cfg_g = eff_cfgs[g]
                tel_g = self._telemetry_for_job(eff_job_ids[g])
                ku = k_used[g]
                wg = weights[g, :ku]
                if ku <= 0 or float(np.sum(wg)) <= 0.0:
                    tel_g.world_fallback_roots += 1
                    continue
                if _cfg_anti_gridlock_active(cfg_g):
                    mp_tau_g, mp_leak_g, mg_tau_g, eps_g = _validate_anti_gridlock_params(
                        mp_pikl_tau=float(getattr(cfg_g, "mp_pikl_tau", 0.0)),
                        mp_pikl_leak_weight=float(getattr(cfg_g, "mp_pikl_leak_weight", 0.0)),
                        margin_gate_tau_m=float(getattr(cfg_g, "margin_gate_tau_m", -1.0)),
                        ggse_eps=float(getattr(cfg_g, "ggse_eps", 0.0)),
                    )
                    mp_det_g = bool(getattr(cfg_g, "mp_pikl_deterministic", False))
                else:
                    mp_tau_g, mp_leak_g, mg_tau_g, eps_g, mp_det_g = 0.0, 0.0, -1.0, 0.0, False
                has_cv = (
                    cv_bank_mean is not None
                    and cv_sel is not None
                    and cv_bank_mean[g] is not None
                    and cv_sel[g] is not None
                )
                f_key = (
                    float(cfg_g.tau),
                    mp_tau_g,
                    mp_leak_g,
                    mg_tau_g,
                    eps_g,
                    mp_det_g,
                    bool(has_cv),
                )
                fin_groups.setdefault(f_key, []).append(g)
            cfg_nt = max(0, int(getattr(self.cfg, "num_threads", 0)))
            for (
                tau_k,
                mp_tau_k,
                mp_leak_k,
                mg_tau_k,
                eps_k,
                mp_det_k,
                has_cv_k,
            ), g_list in fin_groups.items():
                need_q_k = (mp_leak_k > 0.0) or (mg_tau_k >= 0.0)
                ku_list = [int(k_used[g]) for g in g_list]
                k_max = max(ku_list)
                log_pi_b, q_b, w_b, surv_b, cnt_b, ku_b, qo_b, cvm_b, cvw_b = (
                    _pack_search_select_batch(
                        g_list,
                        h_lps,
                        q_acc,
                        weights,
                        surv_fin,
                        ku_list,
                        k_max,
                        q_opps_acc=q_opps_acc if need_q_k else None,
                        cv_bank_mean=cv_bank_mean if has_cv_k else None,
                        cv_sel=cv_sel if has_cv_k else None,
                    )
                )
                need_seeds = (mp_tau_k > 0.0 and (not mp_det_k)) or (
                    mp_tau_k == 0.0 and eps_k > 0.0
                )
                root_seeds_b: np.ndarray | None = None
                if need_seeds:
                    root_seeds_b = np.array(
                        [
                            derive_anti_gridlock_root_seed(
                                int(eff_seeds[g]),
                                int(root_copy_ids[g]),
                                int(resolved_seats[g]) if resolved_seats is not None else 0,
                                int(resolved_steps[g]) if resolved_steps is not None else 0,
                            )
                            for g in g_list
                        ],
                        dtype=np.uint64,
                    )
                eff_nt = 1 if len(g_list) <= 256 else cfg_nt
                res_cpp = self.mext.select_final_actions_batch_f64(
                    log_pi_b,
                    q_b,
                    w_b,
                    surv_b,
                    cnt_b,
                    ku_b,
                    q_opps_acc=qo_b,
                    cv_mean=cvm_b,
                    cv_worlds=cvw_b,
                    root_seeds=root_seeds_b,
                    tau=tau_k,
                    prior_kl_floor=0.0,
                    mp_pikl_tau=mp_tau_k,
                    mp_pikl_leak_weight=mp_leak_k,
                    margin_gate_tau_m=mg_tau_k,
                    ggse_eps=eps_k,
                    mp_pikl_deterministic=mp_det_k,
                    num_threads=eff_nt,
                )
                self._cpp_final_select_batch_calls += 1
                pos_arr = np.asarray(res_cpp["chosen_cand_pos"], dtype=np.int32)
                ess_arr = np.asarray(res_cpp["ess_ratio"], dtype=np.float64)
                jen_arr = np.asarray(res_cpp["jensen_gap"], dtype=np.float64)
                se_arr = np.asarray(res_cpp["crn_se"], dtype=np.float64)
                kl_arr = np.asarray(res_cpp["kl_div"], dtype=np.float64)
                lk_arr = np.asarray(res_cpp["chosen_leakage"], dtype=np.float64)
                blk_arr = np.asarray(res_cpp["margin_blocked"], dtype=np.uint8)
                flp_arr = np.asarray(res_cpp["stoch_flipped"], dtype=np.uint8)
                for i, g in enumerate(g_list):
                    tel_g = self._telemetry_for_job(eff_job_ids[g])
                    best_g = int(pos_arr[i])
                    if best_g < 0:
                        tel_g.world_fallback_roots += 1
                        continue
                    if mp_tau_k > 0.0:
                        tel_g.mp_pikl_roots += 1
                        tel_g.mp_pikl_kl_sum += float(kl_arr[i])
                        tel_g.mp_pikl_leak_sum += float(lk_arr[i])
                        if int(flp_arr[i]):
                            tel_g.mp_pikl_stoch_flips += 1
                    elif mg_tau_k >= 0.0:
                        tel_g.margin_gate_roots += 1
                        if int(blk_arr[i]):
                            tel_g.margin_gate_blocks += 1
                        if int(flp_arr[i]):
                            tel_g.margin_gate_stoch_flips += 1
                    elif eps_k > 0.0:
                        tel_g.ggse_roots += 1
                        if int(flp_arr[i]):
                            tel_g.ggse_stoch_flips += 1
                    selected[g] = int(h_cands[g][best_g])
                    tel_g.ess_ratio_sum += float(ess_arr[i])
                    tel_g.jensen_gap_sum += float(jen_arr[i])
                    tel_g.crn_se_sum += float(se_arr[i])
                    tel_g.adaptive_k_worlds_used_sum += ku_list[i]
            return selected

        for g in range(n_hard):
            cfg_g = eff_cfgs[g]
            tel_g = self._telemetry_for_job(eff_job_ids[g])
            ku = k_used[g]
            wg = weights[g, :ku]
            if ku <= 0 or float(np.sum(wg)) <= 0.0:
                tel_g.world_fallback_roots += 1
                continue
            s_fin = eval_surv[g] if sched_adaptive_k else surv[g]
            cvm_g = None if cv_bank_mean is None else cv_bank_mean[g]
            cvs_g = None if cv_sel is None else cv_sel[g]
            anti_gl_g = _cfg_anti_gridlock_active(cfg_g)
            if not anti_gl_g:
                if cvm_g is not None and cvs_g is not None:
                    dec = select_v8_search_action(
                        h_lps[g][s_fin],
                        q_acc[g][s_fin, :ku],
                        wg,
                        cfg_g.tau,
                        ctrl_bank_mean=cvm_g[s_fin],
                        ctrl_worlds=cvs_g[s_fin, :ku],
                    )
                    best_g = int(s_fin[dec.best_m])
                    se_g = paired_crn_se_vs_prior_np(
                        q_acc[g][:, :ku],
                        best_g,
                        wg,
                        ctrl_worlds_g=cvs_g[:, :ku],
                    )
                else:
                    dec = select_v8_search_action(
                        h_lps[g][s_fin], q_acc[g][s_fin, :ku], wg, cfg_g.tau
                    )
                    best_g = int(s_fin[dec.best_m])
                    se_g = paired_crn_se_vs_prior_np(q_acc[g][:, :ku], best_g, wg)
            else:
                mp_pikl_tau_g = float(getattr(cfg_g, "mp_pikl_tau", 0.0))
                mp_pikl_leak_g = float(getattr(cfg_g, "mp_pikl_leak_weight", 0.0))
                mg_tau_m_g = float(getattr(cfg_g, "margin_gate_tau_m", -1.0))
                ggse_eps_g = float(getattr(cfg_g, "ggse_eps", 0.0))
                inc_matches = np.flatnonzero(s_fin == 0)
                inc_local = int(inc_matches[0]) if inc_matches.size > 0 else None
                seat_g = int(resolved_seats[g]) if resolved_seats is not None else 0
                step_g = int(resolved_steps[g]) if resolved_steps is not None else 0
                mp_pikl_det = bool(getattr(cfg_g, "mp_pikl_deterministic", False))
                root_seed_g: int | None = (
                    None
                    if (mp_pikl_det and mp_pikl_tau_g > 0.0)
                    else derive_anti_gridlock_root_seed(
                        int(eff_seeds[g]), int(root_copy_ids[g]), seat_g, step_g
                    )
                )
                q_opps_w_g = (
                    None
                    if (not _cfg_want_q_opps(cfg_g) or q_opps_acc is None)
                    else q_opps_acc[g][:, s_fin, :ku]
                )
                sel_ag = select_v8_final_action_with_anti_gridlock(
                    h_lps[g][s_fin],
                    q_acc[g][s_fin, :ku],
                    wg,
                    cfg_g.tau,
                    q_opps_worlds=q_opps_w_g,
                    incumbent_idx=inc_local,
                    mp_pikl_tau=mp_pikl_tau_g,
                    mp_pikl_leak_weight=mp_pikl_leak_g,
                    margin_gate_tau_m=mg_tau_m_g,
                    ggse_eps=ggse_eps_g,
                    root_seed=root_seed_g,
                    ctrl_bank_mean=None if cvm_g is None else cvm_g[s_fin],
                    ctrl_worlds=None if cvs_g is None else cvs_g[s_fin, :ku],
                )
                dec = sel_ag.decision
                best_g = int(s_fin[sel_ag.chosen_m])
                se_g = (
                    paired_crn_se_vs_prior_np(
                        q_acc[g][:, :ku],
                        best_g,
                        wg,
                        ctrl_worlds_g=cvs_g[:, :ku],
                    )
                    if cvs_g is not None
                    else paired_crn_se_vs_prior_np(q_acc[g][:, :ku], best_g, wg)
                )
                if sel_ag.mode == "mp_pikl":
                    tel_g.mp_pikl_roots += 1
                    tel_g.mp_pikl_kl_sum += sel_ag.kl_div
                    tel_g.mp_pikl_leak_sum += sel_ag.chosen_leakage
                    if sel_ag.stoch_flipped:
                        tel_g.mp_pikl_stoch_flips += 1
                elif sel_ag.mode == "margin_gate":
                    tel_g.margin_gate_roots += 1
                    if sel_ag.margin_gate_blocked:
                        tel_g.margin_gate_blocks += 1
                    if sel_ag.stoch_flipped:
                        tel_g.margin_gate_stoch_flips += 1
                elif sel_ag.mode == "ggse":
                    tel_g.ggse_roots += 1
                    if sel_ag.stoch_flipped:
                        tel_g.ggse_stoch_flips += 1
            selected[g] = int(h_cands[g][best_g])
            tel_g.ess_ratio_sum += dec.ess_ratio
            tel_g.jensen_gap_sum += dec.jensen_gap
            tel_g.crn_se_sum += se_g
            tel_g.adaptive_k_worlds_used_sum += ku
        return selected

    def select_cohort_actions(self, cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        """Select Hero actions for one `ExtEvalPool` cohort tick via God-Equation search."""
        n_hero = int(prep.get("n_hero", 0))
        if n_hero <= 0:
            return np.zeros((0,), dtype=np.int32)
        tok = np.asarray(prep["hero_tok_pad128_u16"])
        lc_f = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
        if n_hero < lc_f.shape[0]:
            lc_f[n_hero:] = 1
        t_ext = np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
        c_feat = np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
        fwd = self.root_actor_fn(
            tok,
            np.asarray(prep["hero_events_u32"]),
            np.asarray(prep["hero_event_lens"], dtype=np.int32),
            np.asarray(prep["hero_desc_bk"]),
            lc_f,
            t_ext,
            c_feat,
        )
        want_b2d = _cfg_want_b2_danger(self._cfg_for_vc(cohort_idx))
        fetch_keys = (
            ("action_logits", "b1_probs", "b2_wait_probs", "b2_danger_probs")
            if want_b2d
            else ("action_logits", "b1_probs", "b2_wait_probs")
        )
        fetch = {k: fwd[k] for k in fetch_keys if k in fwd}
        if self.sharding is None:
            host = fetch
        else:
            import jax

            host = jax.device_get(fetch)
        logits = np.asarray(host["action_logits"], dtype=np.float32)[:n_hero]
        b1_all = (
            np.asarray(host["b1_probs"], dtype=np.float32)[:n_hero] if "b1_probs" in host else None
        )
        b2_w_all = (
            np.asarray(host["b2_wait_probs"], dtype=np.float32)[:n_hero]
            if "b2_wait_probs" in host
            else None
        )
        b2_d_all = (
            np.asarray(host["b2_danger_probs"], dtype=np.float32)[:n_hero]
            if "b2_danger_probs" in host
            else None
        )
        enc_full = fwd.get("encoded")

        ev_lens_h = np.asarray(prep["hero_event_lens"], dtype=np.int32)
        chosen, bundle = self._prepare_cohort_hard_roots(
            cohort_idx,
            n_hero,
            tok[:n_hero],
            np.asarray(prep["hero_desc_bk"])[:n_hero],
            lc_f[:n_hero],
            logits,
            b1_all,
            b2_w_all,
            b2_d_all,
            enc_full,
            enc_row_offset=0,
            event_lens_h=ev_lens_h[:n_hero],
        )
        if bundle is None:
            return chosen

        n_b = len(bundle["h_cands"])
        b_jid = int(bundle.get("job_id", 0))
        b_cfg = bundle.get("job_cfg", self.cfg)
        b_seed = int(bundle.get("job_seed", int(b_cfg.seed)))
        s2_ctx = bundle.get("rank_cube_stage2_ctx")
        s2_slices = [(0, n_b, s2_ctx)] if s2_ctx is not None else None
        selected = self._run_hard_roots_rollouts_and_select(
            bundle["sb_list"],
            bundle["aids"],
            bundle["h_cands"],
            bundle["h_lps"],
            bundle["worlds"],
            bundle["wv"],
            bundle["weights"],
            bundle["is_s4w_hard"],
            bundle["copy_ids"],
            desc_hard=bundle["desc_hard"],
            rank_cube_stage2_slices=s2_slices,
            cv_bank_mean=bundle.get("cv_bank_mean"),
            cv_sel=bundle.get("cv_sel"),
            hero_seats=bundle.get("hero_seats"),
            root_steps=bundle.get("root_steps"),
            root_job_ids=[b_jid] * n_b,
            root_cfgs=[b_cfg] * n_b,
            root_seeds=[b_seed] * n_b,
        )
        tel_c = self._telemetry_for_job(b_jid)
        h_slots = bundle["h_slots"]
        for g, best_slot in enumerate(selected):
            if best_slot is None:
                continue
            si = int(h_slots[g])
            if best_slot != int(chosen[si]):
                tel_c.search_overrides += 1
            chosen[si] = best_slot
        return chosen

    def select_merged_cohort_actions(
        self, cohort_preps: Sequence[tuple[int, dict[str, Any]]]
    ) -> list[np.ndarray]:
        """Bit-exact merged dual-cohort God-Equation search sharing 1 root forward + 1 wave pass."""
        n_entries = len(cohort_preps)
        if n_entries == 0:
            return []
        active: list[tuple[int, int, dict[str, Any], int]] = [
            (idx, int(c_idx), prep, int(prep.get("n_hero", 0)))
            for idx, (c_idx, prep) in enumerate(cohort_preps)
            if int(prep.get("n_hero", 0)) > 0
        ]
        results: list[np.ndarray] = [np.zeros((0,), dtype=np.int32) for _ in range(n_entries)]
        if not active:
            return results
        if len(active) == 1:
            idx0, c0, p0, _ = active[0]
            results[idx0] = self.select_cohort_actions(c0, p0)
            return results

        n_h_tot = sum(n_h for _, _, _, n_h in active)
        if self.hero_buckets and n_h_tot > int(self.hero_buckets[-1]):
            for idx, c_idx, prep, _ in active:
                results[idx] = self.select_cohort_actions(c_idx, prep)
            return results

        b_h = pick_bucket(n_h_tot, self.hero_buckets) if self.hero_buckets else n_h_tot
        counts = [n_h for _, _, _, n_h in active]
        tok_m = _concat_pad_hero_arrays(
            [p["hero_tok_pad128_u16"] for _, _, p, _ in active], counts, b_h, 0
        )
        ev_m = _concat_pad_hero_arrays(
            [p["hero_events_u32"] for _, _, p, _ in active], counts, b_h, 0
        )
        el_m = _concat_pad_hero_arrays(
            [np.asarray(p["hero_event_lens"], dtype=np.int32) for _, _, p, _ in active],
            counts,
            b_h,
            0,
        )
        db_m = _concat_pad_hero_arrays(
            [p["hero_desc_bk"] for _, _, p, _ in active], counts, b_h, -1
        )
        lc_m = _concat_pad_hero_arrays(
            [np.asarray(p["hero_legal_counts"], dtype=np.int32) for _, _, p, _ in active],
            counts,
            b_h,
            1,
        )
        has_ext = all("hero_tok_ext_u16" in p for _, _, p, _ in active)
        has_cf = all("hero_cand_feat_u16" in p for _, _, p, _ in active)
        t_ext_m = (
            _concat_pad_hero_arrays(
                [p["hero_tok_ext_u16"] for _, _, p, _ in active], counts, b_h, 0
            )
            if has_ext
            else None
        )
        c_feat_m = (
            _concat_pad_hero_arrays(
                [p["hero_cand_feat_u16"] for _, _, p, _ in active], counts, b_h, 0
            )
            if has_cf
            else None
        )

        fwd = self.root_actor_fn(tok_m, ev_m, el_m, db_m, lc_m, t_ext_m, c_feat_m)
        want_b2d = self._want_b2_danger()
        fetch_keys = (
            ("action_logits", "b1_probs", "b2_wait_probs", "b2_danger_probs")
            if want_b2d
            else ("action_logits", "b1_probs", "b2_wait_probs")
        )
        fetch = {k: fwd[k] for k in fetch_keys if k in fwd}
        if self.sharding is None:
            host = fetch
        else:
            import jax

            host = jax.device_get(fetch)
        logits_all = np.asarray(host["action_logits"], dtype=np.float32)[:n_h_tot]
        b1_m = (
            np.asarray(host["b1_probs"], dtype=np.float32)[:n_h_tot] if "b1_probs" in host else None
        )
        b2_w_m = (
            np.asarray(host["b2_wait_probs"], dtype=np.float32)[:n_h_tot]
            if "b2_wait_probs" in host
            else None
        )
        b2_d_m = (
            np.asarray(host["b2_danger_probs"], dtype=np.float32)[:n_h_tot]
            if "b2_danger_probs" in host
            else None
        )
        enc_full = fwd.get("encoded")

        sb_all: list[bytes] = []
        h_cands_all: list[np.ndarray] = []
        h_lps_all: list[np.ndarray] = []
        aids_parts: list[np.ndarray] = []
        worlds_parts: list[np.ndarray] = []
        wv_parts: list[np.ndarray] = []
        weights_parts: list[np.ndarray] = []
        s4w_parts: list[np.ndarray] = []
        copy_parts: list[np.ndarray] = []
        desc_parts: list[np.ndarray] = []
        hero_seats_parts: list[np.ndarray] = []
        root_steps_parts: list[np.ndarray] = []
        s2_slices_m: list[tuple[int, int, dict[str, Any]]] = []
        cv_mean_all: list[np.ndarray | None] = []
        cv_sel_all: list[np.ndarray | None] = []
        has_cv_all = False
        scatter_map: list[tuple[int, int, int]] = []
        job_ids_all: list[int] = []
        cfgs_all: list[V8SearchConfig] = []
        seeds_all: list[int] = []

        gated_entries: list[tuple[int, dict[str, Any]]] = []
        off = 0
        for out_idx, c_idx, _, n_h in active:
            end = off + n_h
            chosen_c, gated = self._gate_cohort_hard_roots(
                c_idx,
                n_h,
                tok_m[off:end],
                db_m[off:end],
                lc_m[off:end],
                logits_all[off:end],
                b1_m[off:end] if b1_m is not None else None,
                b2_w_m[off:end] if b2_w_m is not None else None,
                b2_d_m[off:end] if b2_d_m is not None else None,
                enc_full,
                enc_row_offset=off,
                event_lens_h=el_m[off:end],
            )
            results[out_idx] = chosen_c
            if gated is not None:
                gated_entries.append((out_idx, gated))
            off = end

        if not gated_entries:
            return results

        # Batch deterministic world physics + TPU InfoNCE scoring across merged cohorts into ONE
        # dispatch while preserving 100% exact per-cohort proposal and resampling RNG seeds.
        can_batch_prep = (
            len(gated_entries) >= 2
            and bool(self.batch_merged_cohort_prep)
            and (self.telemetry_by_job is None)
            and len({int(g["job_id"]) for _, g in gated_entries}) == 1
            and len({_cfg_belief_key(g["job_cfg"]) for _, g in gated_entries}) == 1
            and (not bool(self.cfg.oracle_belief))
            and float(getattr(self.cfg, "safebayes_eta", 0.0)) <= 0.0
        )
        prepared_bundles: list[tuple[int, dict[str, Any]]] = []
        if can_batch_prep:
            use_ic = (
                (self.infonce_score_fn is not None or self.infonce_indexed_fn is not None)
                and self.infonce_params is not None
                and enc_full is not None
            )
            resamp_mode = resolve_resampler(
                getattr(self.cfg, "resampler", ""), bool(getattr(self.cfg, "cube_compress", False))
            )
            use_cube = resamp_mode in ("box_split_cube", "rank_cube")
            use_sqmc_s0 = (not use_ic) and bool(getattr(self.cfg, "sqmc_stage0", False))
            k_w = int(self.cfg.k_worlds)
            k_sample = (
                max(int(self.cfg.k_prop), k_w)
                if use_cube
                else (int(self.cfg.k_prop) if (use_ic or use_sqmc_s0) else k_w)
            )
            dep_g = parse_dep_phys_gamma(getattr(self.cfg, "dep_phys_gamma", ()))
            has_dep_g = len(dep_g) == 6 and any(x != 0.0 for x in dep_g)
            use_bep = float(getattr(self.cfg, "bernoulli_ep_tau", 0.0)) > 0.0
            want_cv = bool(getattr(self.cfg, "use_residual_cv", False))
            need_phys = bool(
                (use_ic and self.infonce_use_physics) or has_dep_g or use_bep or use_cube or want_cv
            )

            prop_mode = resolve_proposal_mode(
                getattr(self.cfg, "proposal_mode", ""),
                bool(getattr(self.cfg, "constructive_tenpai", False)),
            )
            slices: list[tuple[int, int]] = []
            g_off = 0
            for _, g in gated_entries:
                gn = len(g["sb_list"])
                slices.append((g_off, g_off + gn))
                g_off += gn

            sb_batch_all: list[bytes] = []
            for _, g in gated_entries:
                sb_batch_all.extend(g["sb_list"])

            w_raw_batch: np.ndarray | None = None
            wv_raw_batch: np.ndarray | None = None
            proposals: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]] = []
            used_1call_mis = False
            if prop_mode == "defensive_mis" and self._mis_accepts_root_seeds:
                root_seeds_batch = np.array(
                    [
                        derive_joint_root_seed_u64(int(g["seed_c"]), local_i)
                        for _, g in gated_entries
                        for local_i in range(len(g["sb_list"]))
                    ],
                    dtype=np.uint64,
                )
                tok_batch = np.ascontiguousarray(
                    np.concatenate([g["tok_hard"] for _, g in gated_entries], axis=0)
                )
                b1_batch = (
                    np.ascontiguousarray(
                        np.concatenate([g["b1_h"] for _, g in gated_entries], axis=0)
                    )
                    if all(g["b1_h"] is not None for _, g in gated_entries)
                    else None
                )
                b2_batch = (
                    np.ascontiguousarray(
                        np.concatenate([g["b2_h"] for _, g in gated_entries], axis=0)
                    )
                    if all(g["b2_h"] is not None for _, g in gated_entries)
                    else None
                )
                cm_batch = (
                    np.ascontiguousarray(
                        np.concatenate([g["cand_mask"] for _, g in gated_entries], axis=0)
                    )
                    if all(g["cand_mask"] is not None for _, g in gated_entries)
                    else None
                )
                sl_batch: np.ndarray | None = None
                if all(g["sl_faces"] is not None for _, g in gated_entries):
                    max_m_sl = max(int(g["sl_faces"].shape[1]) for _, g in gated_entries)
                    sl_parts: list[np.ndarray] = []
                    for _, g in gated_entries:
                        sf = np.asarray(g["sl_faces"], dtype=np.int32)
                        if sf.shape[1] < max_m_sl:
                            pad_sf = np.full((sf.shape[0], max_m_sl), -1, dtype=np.int32)
                            pad_sf[:, : sf.shape[1]] = sf
                            sf = pad_sf
                        sl_parts.append(sf)
                    sl_batch = np.ascontiguousarray(
                        np.concatenate(sl_parts, axis=0), dtype=np.int32
                    )
                try:
                    sw_1, w_raw_1, wv_raw_1, seq_lw_1 = sample_raw_proposal_worlds(
                        cfg=self.cfg,
                        mext=self.mext,
                        sp=self.sp,
                        telemetry=self.telemetry,
                        b2_logit_bias=self.b2_logit_bias,
                        sb_list=sb_batch_all,
                        tok_h=tok_batch,
                        b1_h=b1_batch,
                        b2_h=b2_batch,
                        seed_u64=int(gated_entries[0][1]["seed_c"]),
                        use_ic=use_ic,
                        k_sample=k_sample,
                        cand_tile_mask=cm_batch,
                        shortlist_tile_faces=sl_batch,
                        root_actor_fn=self.root_actor_fn,
                        infonce_meta=self.infonce_meta,
                        root_seeds_u64=root_seeds_batch,
                    )
                    used_1call_mis = True
                    self._mis_1call_merges += 1
                    w_raw_batch = w_raw_1
                    wv_raw_batch = wv_raw_1
                    g_tot_m = len(sb_batch_all)
                    for s_a, s_b in slices:
                        sw_sub = {
                            k: (
                                v[s_a:s_b]
                                if isinstance(v, np.ndarray)
                                and v.ndim >= 1
                                and v.shape[0] == g_tot_m
                                else v
                            )
                            for k, v in sw_1.items()
                        }
                        proposals.append(
                            (
                                sw_sub,
                                w_raw_1[s_a:s_b],
                                wv_raw_1[s_a:s_b],
                                None if seq_lw_1 is None else seq_lw_1[s_a:s_b],
                            )
                        )
                except TypeError:
                    self._mis_accepts_root_seeds = False
            if not used_1call_mis:
                proposals = [
                    sample_raw_proposal_worlds(
                        cfg=self.cfg,
                        mext=self.mext,
                        sp=self.sp,
                        telemetry=self.telemetry,
                        b2_logit_bias=self.b2_logit_bias,
                        sb_list=g["sb_list"],
                        tok_h=g["tok_hard"],
                        b1_h=g["b1_h"],
                        b2_h=g["b2_h"],
                        seed_u64=g["seed_c"],
                        use_ic=use_ic,
                        k_sample=k_sample,
                        cand_tile_mask=g["cand_mask"],
                        shortlist_tile_faces=g["sl_faces"],
                        root_actor_fn=self.root_actor_fn,
                        infonce_meta=self.infonce_meta,
                    )
                    for _, g in gated_entries
                ]

            phys_batch: np.ndarray | None = None
            sc_ic_batch: np.ndarray | None = None
            if (need_phys or use_ic) and w_raw_batch is None:
                w_raw_batch = np.ascontiguousarray(
                    np.concatenate([p[1] for p in proposals], axis=0), dtype=np.uint8
                )
            if need_phys:
                assert w_raw_batch is not None
                if wv_raw_batch is None:
                    wv_raw_batch = np.ascontiguousarray(
                        np.concatenate([p[2] for p in proposals], axis=0), dtype=np.uint8
                    )
                phys_batch = np.ascontiguousarray(
                    self.mext.compute_world_physics_batch(
                        self.sp, sb_batch_all, w_raw_batch, wv_raw_batch, True
                    ),
                    dtype=np.uint32,
                )
            if use_ic:
                assert w_raw_batch is not None
                enc_idx_batch = np.concatenate(
                    [np.asarray(g["enc_idx"], dtype=np.int32) for _, g in gated_entries], axis=0
                )
                sc_ic_batch = score_worlds_infonce_batched(
                    self.infonce_score_fn,
                    self.infonce_params,
                    enc_full,
                    w_raw_batch,
                    phys_batch if self.infonce_use_physics else None,
                    use_physics=self.infonce_use_physics,
                    sharding=self.sharding,
                    enc_indices=enc_idx_batch,
                    infonce_indexed_fn=self.infonce_indexed_fn,
                )
            for (out_idx, g), prop, (s_a, s_b) in zip(gated_entries, proposals, slices):
                bundle = self._finalize_cohort_hard_roots(
                    g,
                    precomputed_proposal=prop,
                    precomputed_phys=None if phys_batch is None else phys_batch[s_a:s_b],
                    precomputed_sc_ic=None if sc_ic_batch is None else sc_ic_batch[s_a:s_b],
                )
                prepared_bundles.append((out_idx, bundle))
        else:
            for out_idx, g in gated_entries:
                prepared_bundles.append((out_idx, self._finalize_cohort_hard_roots(g)))

        for out_idx, bundle in prepared_bundles:
            s_off = len(sb_all)
            n_b = len(bundle["sb_list"])
            b_jid = int(bundle.get("job_id", 0))
            b_cfg = bundle.get("job_cfg", self.cfg)
            b_seed = int(bundle.get("job_seed", int(b_cfg.seed)))
            sb_all.extend(bundle["sb_list"])
            h_cands_all.extend(bundle["h_cands"])
            h_lps_all.extend(bundle["h_lps"])
            aids_parts.append(bundle["aids"])
            worlds_parts.append(bundle["worlds"])
            wv_parts.append(bundle["wv"])
            weights_parts.append(bundle["weights"])
            s4w_parts.append(bundle["is_s4w_hard"])
            copy_parts.append(bundle["copy_ids"])
            desc_parts.append(bundle["desc_hard"])
            job_ids_all.extend([b_jid] * n_b)
            cfgs_all.extend([b_cfg] * n_b)
            seeds_all.extend([b_seed] * n_b)
            hs_b = bundle.get("hero_seats")
            if hs_b is not None:
                hero_seats_parts.append(hs_b)
            elif hero_seats_parts:
                hero_seats_parts.append(np.zeros((n_b,), dtype=np.int32))
            rs_b = bundle.get("root_steps")
            if rs_b is not None:
                root_steps_parts.append(rs_b)
            elif root_steps_parts:
                root_steps_parts.append(np.zeros((n_b,), dtype=np.int32))
            s2_c = bundle.get("rank_cube_stage2_ctx")
            if s2_c is not None:
                s2_slices_m.append((s_off, len(sb_all), s2_c))
            cvm_c = bundle.get("cv_bank_mean")
            cvs_c = bundle.get("cv_sel")
            if cvm_c is not None and cvs_c is not None:
                has_cv_all = True
                cv_mean_all.extend(cvm_c)
                cv_sel_all.extend(cvs_c)
            elif has_cv_all:
                cv_mean_all.extend([None] * n_b)
                cv_sel_all.extend([None] * n_b)
            for si in bundle["h_slots"].tolist():
                scatter_map.append((out_idx, int(si), b_jid))

        if not sb_all:
            return results

        if has_cv_all and len(cv_mean_all) < len(sb_all):
            pad_n = len(sb_all) - len(cv_mean_all)
            cv_mean_all = [None] * pad_n + cv_mean_all
            cv_sel_all = [None] * pad_n + cv_sel_all
        if hero_seats_parts and sum(int(x.size) for x in hero_seats_parts) < len(sb_all):
            pad_hs = len(sb_all) - sum(int(x.size) for x in hero_seats_parts)
            hero_seats_parts.insert(0, np.zeros((pad_hs,), dtype=np.int32))
        if root_steps_parts and sum(int(x.size) for x in root_steps_parts) < len(sb_all):
            pad_rs = len(sb_all) - sum(int(x.size) for x in root_steps_parts)
            root_steps_parts.insert(0, np.zeros((pad_rs,), dtype=np.int32))

        selected = self._run_hard_roots_rollouts_and_select(
            sb_all,
            np.concatenate(aids_parts, axis=0),
            h_cands_all,
            h_lps_all,
            np.concatenate(worlds_parts, axis=0),
            np.concatenate(wv_parts, axis=0),
            np.concatenate(weights_parts, axis=0),
            np.concatenate(s4w_parts, axis=0),
            np.concatenate(copy_parts, axis=0),
            desc_hard=np.concatenate(desc_parts, axis=0),
            rank_cube_stage2_slices=s2_slices_m or None,
            cv_bank_mean=cv_mean_all if has_cv_all else None,
            cv_sel=cv_sel_all if has_cv_all else None,
            hero_seats=np.concatenate(hero_seats_parts, axis=0) if hero_seats_parts else None,
            root_steps=np.concatenate(root_steps_parts, axis=0) if root_steps_parts else None,
            root_job_ids=job_ids_all,
            root_cfgs=cfgs_all,
            root_seeds=seeds_all,
        )
        for g, best_slot in enumerate(selected):
            if best_slot is None:
                continue
            out_idx, si, b_jid = scatter_map[g]
            if best_slot != int(results[out_idx][si]):
                self._telemetry_for_job(b_jid).search_overrides += 1
            results[out_idx][si] = best_slot
        return results

    def _slice_hard_encodings_host(
        self, enc_full: Any | None, enc_idx: np.ndarray | None
    ) -> np.ndarray | None:
        """Extract only `[n_hard, 39, W]` hard-root encodings to host with 0 dynamic XLA compiles."""
        if enc_full is None or enc_idx is None:
            return None
        idx_i32 = np.asarray(enc_idx, dtype=np.int32).reshape(-1)
        n_h = int(idx_i32.size)
        if n_h == 0:
            return None
        if self.sharding is None or isinstance(enc_full, np.ndarray):
            return np.ascontiguousarray(np.asarray(enc_full)[idx_i32])
        import jax

        gather_jit = getattr(self.infonce_indexed_fn, "gather_jit", None)
        if gather_jit is not None:
            parts: list[np.ndarray] = []
            max_gb = INFONCE_G_BUCKETS[-1]
            for off in range(0, n_h, max_gb):
                end = min(n_h, off + max_gb)
                m_n = end - off
                b_ic = pick_bucket(m_n, INFONCE_G_BUCKETS)
                pad_idx = np.empty((b_ic,), dtype=np.int32)
                pad_idx[:m_n] = idx_i32[off:end]
                if m_n < b_ic:
                    pad_idx[m_n:] = idx_i32[off]
                sub_d = gather_jit(enc_full, jax.device_put(pad_idx, self.sharding))
                parts.append(np.asarray(jax.device_get(sub_d))[:m_n])
            return np.ascontiguousarray(np.concatenate(parts, axis=0))
        return np.ascontiguousarray(np.asarray(jax.device_get(enc_full))[idx_i32])

    def _flush_accum_items(
        self,
        items: list[dict[str, Any]],
        *,
        results: list[np.ndarray] | None = None,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Run world-sample + physics + InfoNCE + Rank-Cube + shared rollout waves on buffered roots."""
        if not items:
            return {}
        self._accum_flushes += 1
        eff_ic_score_fn = (
            self.infonce_score_fn
            if self.infonce_score_fn is not None
            else getattr(self.infonce_indexed_fn, "score_jit", None)
        )
        eff_ic_idx_fn = None if eff_ic_score_fn is not None else self.infonce_indexed_fn

        # Stage 1: partition sampling by `(job_scope, job_seed, belief_key, rollout_key)` so every
        # job's sampler telemetry, `rank_cube` `seed_cube = job_seed ^ 0x43554245`, and Stage-2
        # `s2_ctx` slices remain 100% isolated with zero cross-job RNG or counter contamination.
        sample_groups: dict[tuple[Any, ...], list[int]] = {}
        is_multi_job = self.telemetry_by_job is not None and len(self.telemetry_by_job) > 1
        for idx, it in enumerate(items):
            cfg_i: V8SearchConfig = it.get("job_cfg", self.cfg)
            jid_i = int(it.get("job_id", 0))
            seed_i = int(it.get("job_seed", int(cfg_i.seed)))
            bkey_i = _cfg_belief_key(cfg_i)
            prop_m_i = bkey_i[0]
            if is_multi_job and prop_m_i != "defensive_mis":
                raise ValueError(
                    "Multi-job eval queue requires proposal_mode='defensive_mis' for "
                    f"flush-invariant per-root RNG, got {prop_m_i!r}"
                )
            rkey_i = _cfg_rollout_key(cfg_i, seed_i)
            scope_j = (
                jid_i if (self.telemetry_by_job is not None or prop_m_i != "defensive_mis") else 0
            )
            sample_groups.setdefault((scope_j, seed_i, bkey_i, rkey_i), []).append(idx)

        sampled_parts: list[dict[str, Any]] = []
        for g_idxs in sample_groups.values():
            sub_items = [items[i] for i in g_idxs]
            cfg_p: V8SearchConfig = sub_items[0].get("job_cfg", self.cfg)
            jid_p = int(sub_items[0].get("job_id", 0))
            seed_p = int(sub_items[0].get("job_seed", int(cfg_p.seed)))
            tel_p = self._telemetry_for_job(jid_p)
            sb_p = [it["sb"] for it in sub_items]
            h_cands_p = [it["h_cand"] for it in sub_items]
            tok_p = np.ascontiguousarray(np.stack([it["tok_hard"] for it in sub_items], axis=0))
            desc_p = np.ascontiguousarray(np.stack([it["desc_hard"] for it in sub_items], axis=0))
            b1_p = (
                np.ascontiguousarray(np.stack([it["b1_h"] for it in sub_items], axis=0))
                if all(it["b1_h"] is not None for it in sub_items)
                else None
            )
            b2_p = (
                np.ascontiguousarray(np.stack([it["b2_h"] for it in sub_items], axis=0))
                if all(it["b2_h"] is not None for it in sub_items)
                else None
            )
            b2d_p = (
                np.ascontiguousarray(np.stack([it["b2_danger_h"] for it in sub_items], axis=0))
                if all(it["b2_danger_h"] is not None for it in sub_items)
                else None
            )
            cm_p = (
                np.ascontiguousarray(np.stack([it["cand_mask"] for it in sub_items], axis=0))
                if all(it["cand_mask"] is not None for it in sub_items)
                else None
            )
            sl_faces_p: np.ndarray | None = None
            if all(it["sl_faces"] is not None for it in sub_items):
                max_m_sl = max(int(it["sl_faces"].shape[0]) for it in sub_items)
                sl_rows: list[np.ndarray] = []
                for it in sub_items:
                    sf = np.asarray(it["sl_faces"], dtype=np.int32).reshape(-1)
                    if sf.size < max_m_sl:
                        pad_sf = np.full((max_m_sl,), -1, dtype=np.int32)
                        pad_sf[: sf.size] = sf
                        sf = pad_sf
                    sl_rows.append(sf)
                sl_faces_p = np.ascontiguousarray(np.stack(sl_rows, axis=0), dtype=np.int32)
            sl_hnd_p = np.ascontiguousarray(
                [bool(it["sl_has_non_discard"]) for it in sub_items], dtype=bool
            )
            snaps_p = (
                np.ascontiguousarray(np.stack([it["snap_bytes"] for it in sub_items], axis=0))
                if all(it["snap_bytes"] is not None for it in sub_items)
                else None
            )
            snap_mask_p = (
                np.ascontiguousarray([it["snap_mask"] for it in sub_items])
                if all(it["snap_mask"] is not None for it in sub_items)
                else None
            )
            enc_p = (
                np.ascontiguousarray(np.stack([it["enc_row"] for it in sub_items], axis=0))
                if all(it["enc_row"] is not None for it in sub_items)
                else None
            )
            rseeds_p = np.ascontiguousarray(
                [int(it["root_seed_u64"]) for it in sub_items], dtype=np.uint64
            )
            ruids_p = np.ascontiguousarray(
                [
                    int(it["root_uid"]) if it["root_uid"] is not None else int(it["root_seed_u64"])
                    for it in sub_items
                ],
                dtype=np.uint64,
            )

            resamp_p = resolve_resampler(
                getattr(cfg_p, "resampler", ""), bool(getattr(cfg_p, "cube_compress", False))
            )
            want_s2_p = (resamp_p == "rank_cube") and (not cfg_p.oracle_belief)
            want_cv_p = bool(getattr(cfg_p, "use_residual_cv", False)) and (not cfg_p.oracle_belief)
            defer_s1_p = (
                want_s2_p
                and bool(cfg_p.seq_halving)
                and (not bool(cfg_p.adaptive_k))
                and int(cfg_p.k_worlds) >= 32
                and (int(cfg_p.k_worlds) % 2) == 0
            )
            s2_ctx_p: dict[str, Any] | None = {} if want_s2_p else None
            cv_ctx_p: dict[str, Any] | None = {} if want_cv_p else None

            shw_kw: dict[str, Any] = {
                "cfg": cfg_p,
                "mext": self.mext,
                "sp": self.sp,
                "telemetry": tel_p,
                "b2_logit_bias": self.b2_logit_bias,
                "infonce_score_fn": eff_ic_score_fn,
                "infonce_params": self.infonce_params,
                "infonce_use_physics": self.infonce_use_physics,
                "sharding": self.sharding,
                "sb_list": sb_p,
                "tok_h": tok_p,
                "b1_h": b1_p,
                "b2_h": b2_p,
                "enc_h": enc_p,
                "seed_u64": seed_p,
                "cand_tile_mask": cm_p,
                "snaps_bytes": snaps_p,
                "snap_mask": snap_mask_p,
                "root_actor_fn": self.root_actor_fn,
                "hero_buckets": self.hero_buckets,
                "sb_actor_fn": self.sb_actor_fn,
                "phys_exec": self._phys_exec,
                "shortlist_tile_faces": sl_faces_p,
                "enc_indices": None,
                "infonce_indexed_fn": eff_ic_idx_fn,
                "rank_cube_stage2_ctx": s2_ctx_p if want_s2_p else None,
                "payoff": self.u4_payoff,
                "infonce_meta": self.infonce_meta,
                "residual_cv_ctx": cv_ctx_p if want_cv_p else None,
                "rank_cube_stage0_only": defer_s1_p,
                "b2_danger_h": b2d_p,
                "root_uids": ruids_p,
            }
            if bool(np.any(sl_hnd_p)):
                shw_kw["shortlist_has_non_discard"] = sl_hnd_p
            if self._mis_accepts_root_seeds:
                try:
                    w_p, wv_p, wt_p = sample_hard_worlds(**shw_kw, root_seeds_u64=rseeds_p)
                except TypeError:
                    self._mis_accepts_root_seeds = False
                    w_p, wv_p, wt_p = sample_hard_worlds(**shw_kw)
            else:
                w_p, wv_p, wt_p = sample_hard_worlds(**shw_kw)

            cv_aligned_p = (
                align_residual_cv_to_candidates_np(cv_ctx_p, desc_p, h_cands_p)
                if want_cv_p and cv_ctx_p is not None
                else None
            )
            sampled_parts.append(
                {
                    "rollout_key": _cfg_rollout_key(cfg_p, seed_p),
                    "orig_idxs": g_idxs,
                    "worlds": w_p,
                    "wv": wv_p,
                    "weights": wt_p,
                    "s2_ctx": s2_ctx_p if (s2_ctx_p is not None and len(s2_ctx_p) > 0) else None,
                    "cv_mean": None if cv_aligned_p is None else cv_aligned_p[0],
                    "cv_sel": None if cv_aligned_p is None else cv_aligned_p[1],
                }
            )

        # Stage 2: merge all sampled partitions sharing one rollout key into a SINGLE mega-batched
        # `_run_hard_roots_rollouts_and_select` call (full TPU wave sharing across Mode A & Mode B).
        rollout_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for sp_d in sampled_parts:
            rollout_groups.setdefault(sp_d["rollout_key"], []).append(sp_d)

        selected_by_orig: list[int | None] = [None] * len(items)
        for rg_parts in rollout_groups.values():
            rg_orig: list[int] = []
            rg_s2_slices: list[tuple[int, int, dict[str, Any]]] = []
            rg_cv_mean: list[np.ndarray | None] = []
            rg_cv_sel: list[np.ndarray | None] = []
            rg_has_cv = False
            for sp_d in rg_parts:
                s_off = len(rg_orig)
                p_idxs: list[int] = sp_d["orig_idxs"]
                rg_orig.extend(p_idxs)
                if sp_d["s2_ctx"] is not None:
                    rg_s2_slices.append((s_off, len(rg_orig), sp_d["s2_ctx"]))
                if sp_d["cv_mean"] is not None and sp_d["cv_sel"] is not None:
                    rg_has_cv = True
                    rg_cv_mean.extend(sp_d["cv_mean"])
                    rg_cv_sel.extend(sp_d["cv_sel"])
                else:
                    rg_cv_mean.extend([None] * len(p_idxs))
                    rg_cv_sel.extend([None] * len(p_idxs))
            rg_items = [items[i] for i in rg_orig]
            hs_rg = (
                np.ascontiguousarray(
                    [0 if it["hero_seat"] is None else int(it["hero_seat"]) for it in rg_items],
                    dtype=np.int32,
                )
                if any(it["hero_seat"] is not None for it in rg_items)
                else None
            )
            rs_rg = (
                np.ascontiguousarray(
                    [0 if it["root_step"] is None else int(it["root_step"]) for it in rg_items],
                    dtype=np.int32,
                )
                if any(it["root_step"] is not None for it in rg_items)
                else None
            )
            rg_sel = self._run_hard_roots_rollouts_and_select(
                [it["sb"] for it in rg_items],
                np.ascontiguousarray(
                    np.stack([it["aids"] for it in rg_items], axis=0), dtype=np.int32
                ),
                [it["h_cand"] for it in rg_items],
                [it["h_lp"] for it in rg_items],
                np.ascontiguousarray(
                    np.concatenate([sp_d["worlds"] for sp_d in rg_parts], axis=0), dtype=np.uint8
                ),
                np.ascontiguousarray(
                    np.concatenate([sp_d["wv"] for sp_d in rg_parts], axis=0), dtype=np.uint8
                ),
                np.ascontiguousarray(
                    np.concatenate([sp_d["weights"] for sp_d in rg_parts], axis=0), dtype=np.float64
                ),
                np.ascontiguousarray([bool(it["is_s4w"]) for it in rg_items], dtype=bool),
                np.ascontiguousarray([int(it["copy_id"]) for it in rg_items], dtype=np.int32),
                desc_hard=np.ascontiguousarray(
                    np.stack([it["desc_hard"] for it in rg_items], axis=0)
                ),
                rank_cube_stage2_slices=rg_s2_slices or None,
                cv_bank_mean=rg_cv_mean if rg_has_cv else None,
                cv_sel=rg_cv_sel if rg_has_cv else None,
                hero_seats=hs_rg,
                root_steps=rs_rg,
                root_job_ids=[int(it.get("job_id", 0)) for it in rg_items],
                root_cfgs=[it.get("job_cfg", self.cfg) for it in rg_items],
                root_seeds=[
                    int(it.get("job_seed", int(it.get("job_cfg", self.cfg).seed)))
                    for it in rg_items
                ],
            )
            for orig_i, best_slot in zip(rg_orig, rg_sel):
                selected_by_orig[orig_i] = best_slot

        unpause_lists: dict[int, tuple[list[int], list[int]]] = {}
        for item, best_slot in zip(items, selected_by_orig):
            eff_cand = int(item["chosen_default"]) if best_slot is None else int(best_slot)
            if best_slot is not None and int(best_slot) != int(item["chosen_default"]):
                self._telemetry_for_job(int(item.get("job_id", 0))).search_overrides += 1
            if bool(item["from_current_tick"]) and results is not None:
                results[int(item["out_idx"])][int(item["slot"])] = eff_cand
            else:
                c_i = int(item["cohort_idx"])
                lanes_l, acts_l = unpause_lists.setdefault(c_i, ([], []))
                lanes_l.append(int(item["lane"]))
                acts_l.append(int(item["aids"][eff_cand]))
        return {
            c_i: (
                np.asarray(lanes_l, dtype=np.int32),
                np.asarray(acts_l, dtype=np.int32),
            )
            for c_i, (lanes_l, acts_l) in unpause_lists.items()
        }

    def step_or_accumulate_merged(
        self,
        cohort_preps: Sequence[tuple[int, dict[str, Any]]],
        *,
        force_flush: bool = False,
        allow_pause: bool = True,
    ) -> tuple[list[np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
        """Hard-Root Accumulator merged-cohort step: pause sparse hard roots, flush full E1/S4W batches."""
        n_entries = len(cohort_preps)
        results: list[np.ndarray] = [np.zeros((0,), dtype=np.int32) for _ in range(n_entries)]
        if self._accum_buf_e1:
            self._accum_age_e1 += 1
        if self._accum_buf_s4w:
            self._accum_age_s4w += 1

        active: list[tuple[int, int, dict[str, Any], int]] = [
            (idx, int(c_idx), prep, int(prep.get("n_hero", 0)))
            for idx, (c_idx, prep) in enumerate(cohort_preps)
            if int(prep.get("n_hero", 0)) > 0
        ]

        want_b2d = self._want_b2_danger()
        fetch_keys = (
            ("action_logits", "b1_probs", "b2_wait_probs", "b2_danger_probs")
            if want_b2d
            else ("action_logits", "b1_probs", "b2_wait_probs")
        )
        use_ic_any = (
            self.infonce_score_fn is not None or self.infonce_indexed_fn is not None
        ) and self.infonce_params is not None

        def _run_root_group(
            group: list[tuple[int, int, dict[str, Any], int]],
        ) -> list[tuple[int, dict[str, Any], dict[str, Any], Any | None]]:
            if not group:
                return []
            n_h_tot = sum(n_h for _, _, _, n_h in group)
            b_h = pick_bucket(n_h_tot, self.hero_buckets) if self.hero_buckets else n_h_tot
            counts = [n_h for _, _, _, n_h in group]
            tok_m = _concat_pad_hero_arrays(
                [p["hero_tok_pad128_u16"] for _, _, p, _ in group], counts, b_h, 0
            )
            ev_m = _concat_pad_hero_arrays(
                [p["hero_events_u32"] for _, _, p, _ in group], counts, b_h, 0
            )
            el_m = _concat_pad_hero_arrays(
                [np.asarray(p["hero_event_lens"], dtype=np.int32) for _, _, p, _ in group],
                counts,
                b_h,
                0,
            )
            db_m = _concat_pad_hero_arrays(
                [p["hero_desc_bk"] for _, _, p, _ in group], counts, b_h, -1
            )
            lc_m = _concat_pad_hero_arrays(
                [np.asarray(p["hero_legal_counts"], dtype=np.int32) for _, _, p, _ in group],
                counts,
                b_h,
                1,
            )
            has_ext = all("hero_tok_ext_u16" in p for _, _, p, _ in group)
            has_cf = all("hero_cand_feat_u16" in p for _, _, p, _ in group)
            t_ext_m = (
                _concat_pad_hero_arrays(
                    [p["hero_tok_ext_u16"] for _, _, p, _ in group], counts, b_h, 0
                )
                if has_ext
                else None
            )
            c_feat_m = (
                _concat_pad_hero_arrays(
                    [p["hero_cand_feat_u16"] for _, _, p, _ in group], counts, b_h, 0
                )
                if has_cf
                else None
            )
            fwd = self.root_actor_fn(tok_m, ev_m, el_m, db_m, lc_m, t_ext_m, c_feat_m)
            fetch = {k: fwd[k] for k in fetch_keys if k in fwd}
            if self.sharding is None:
                host = fetch
            else:
                import jax

                host = jax.device_get(fetch)
            logits_all = np.asarray(host["action_logits"], dtype=np.float32)[:n_h_tot]
            b1_m = (
                np.asarray(host["b1_probs"], dtype=np.float32)[:n_h_tot]
                if "b1_probs" in host
                else None
            )
            b2_w_m = (
                np.asarray(host["b2_wait_probs"], dtype=np.float32)[:n_h_tot]
                if "b2_wait_probs" in host
                else None
            )
            b2_d_m = (
                np.asarray(host["b2_danger_probs"], dtype=np.float32)[:n_h_tot]
                if "b2_danger_probs" in host
                else None
            )
            enc_full = fwd.get("encoded") if use_ic_any else None

            out_gated: list[tuple[int, dict[str, Any], dict[str, Any], Any | None]] = []
            off = 0
            for out_idx, c_idx, prep_c, n_h in group:
                end = off + n_h
                chosen_c, gated = self._gate_cohort_hard_roots(
                    c_idx,
                    n_h,
                    tok_m[off:end],
                    db_m[off:end],
                    lc_m[off:end],
                    logits_all[off:end],
                    b1_m[off:end] if b1_m is not None else None,
                    b2_w_m[off:end] if b2_w_m is not None else None,
                    b2_d_m[off:end] if b2_d_m is not None else None,
                    enc_full,
                    enc_row_offset=off,
                    event_lens_h=el_m[off:end],
                )
                results[out_idx] = chosen_c
                if gated is not None:
                    out_gated.append((out_idx, prep_c, gated, enc_full))
                off = end
            return out_gated

        gated_records: list[tuple[int, dict[str, Any], dict[str, Any], Any | None]] = []
        if active:
            if self.hero_buckets:
                max_hb = int(self.hero_buckets[-1])
                cur_grp: list[tuple[int, int, dict[str, Any], int]] = []
                cur_n = 0
                for entry in active:
                    n_e = entry[3]
                    if cur_grp and (cur_n + n_e > max_hb):
                        gated_records.extend(_run_root_group(cur_grp))
                        cur_grp = [entry]
                        cur_n = n_e
                    else:
                        cur_grp.append(entry)
                        cur_n += n_e
                if cur_grp:
                    gated_records.extend(_run_root_group(cur_grp))
            else:
                gated_records.extend(_run_root_group(active))

        n_newly_paused = 0
        get_uids_fn = getattr(self.eval_pool, "get_hero_root_uids", None)
        for out_idx, prep_c, g, enc_full in gated_records:
            c_idx = int(g["cohort_idx"])
            job_id_g = int(g.get("job_id", 0))
            job_cfg_g: V8SearchConfig = g.get("job_cfg", self.cfg)
            job_seed_g = int(g.get("job_seed", int(job_cfg_g.seed)))
            h_slots = g["h_slots"]
            n_h_g = int(h_slots.size)
            n_newly_paused += n_h_g
            is_s4w_g = (
                g["is_s4w_hard"]
                if g.get("is_s4w_hard") is not None
                else detect_s4w_roots_np(g["tok_hard"])
            )
            lanes_raw = prep_c.get("hero_nn_lanes")
            lanes_arr = (
                np.asarray(lanes_raw, dtype=np.int32)
                if lanes_raw is not None
                else np.arange(int(prep_c.get("n_hero", n_h_g)), dtype=np.int32)
            )
            uids_arr: np.ndarray | None = None
            if callable(get_uids_fn):
                uids_raw = get_uids_fn(c_idx, h_slots)
                if uids_raw is not None:
                    uids_arr = np.asarray(uids_raw, dtype=np.uint64).reshape(-1)
            enc_hard_host = (
                self._slice_hard_encodings_host(enc_full, g["enc_idx"]) if use_ic_any else None
            )
            seq_c = int(g["seq_c"])
            seed_c = int(g["seed_c"])
            local_c = self._local_c_for_vc(c_idx)
            for i in range(n_h_g):
                slot_i = int(h_slots[i])
                lane_i = int(lanes_arr[slot_i]) if slot_i < int(lanes_arr.size) else slot_i
                uid_i = (
                    int(uids_arr[i]) if (uids_arr is not None and i < int(uids_arr.size)) else None
                )
                root_seed_i = (
                    derive_joint_root_seed_u64(job_seed_g, uid_i)
                    if uid_i is not None
                    else derive_joint_root_seed_u64(seed_c, i)
                )
                copy_id_i = (
                    int(_splitmix64(uid_i ^ 0x434F5059) & 0x7FFFFFFF)
                    if uid_i is not None
                    else _make_root_copy_id(local_c, slot_i, seq_c)
                )
                item_d: dict[str, Any] = {
                    "cohort_idx": c_idx,
                    "job_id": job_id_g,
                    "job_cfg": job_cfg_g,
                    "job_seed": job_seed_g,
                    "out_idx": out_idx,
                    "slot": slot_i,
                    "lane": lane_i,
                    "from_current_tick": True,
                    "chosen_default": int(results[out_idx][slot_i]),
                    "sb": g["sb_list"][i],
                    "aids": np.ascontiguousarray(g["aids"][i], dtype=np.int32),
                    "h_cand": g["h_cands"][i],
                    "h_lp": g["h_lps"][i],
                    "tok_hard": np.array(g["tok_hard"][i], copy=True),
                    "desc_hard": np.array(g["desc_hard"][i], copy=True),
                    "b1_h": None if g["b1_h"] is None else np.array(g["b1_h"][i], copy=True),
                    "b2_h": None if g["b2_h"] is None else np.array(g["b2_h"][i], copy=True),
                    "b2_danger_h": (
                        None
                        if g["b2_danger_h"] is None
                        else np.array(g["b2_danger_h"][i], copy=True)
                    ),
                    "enc_row": None
                    if enc_hard_host is None
                    else np.array(enc_hard_host[i], copy=True),
                    "cand_mask": (
                        None if g["cand_mask"] is None else np.array(g["cand_mask"][i], copy=True)
                    ),
                    "sl_faces": (
                        None if g["sl_faces"] is None else np.array(g["sl_faces"][i], copy=True)
                    ),
                    "sl_has_non_discard": (
                        False
                        if g.get("sl_has_non_discard") is None
                        else bool(g["sl_has_non_discard"][i])
                    ),
                    "snap_bytes": (
                        None
                        if g["snaps_bytes"] is None
                        else np.array(g["snaps_bytes"][i], copy=True)
                    ),
                    "snap_mask": (None if g["snap_mask"] is None else g["snap_mask"][i]),
                    "hero_seat": None if g["hero_seats"] is None else int(g["hero_seats"][i]),
                    "root_step": None if g["root_steps"] is None else int(g["root_steps"][i]),
                    "is_s4w": bool(is_s4w_g[i]),
                    "seed_c": seed_c,
                    "seq_c": seq_c,
                    "local_g": i,
                    "root_uid": uid_i,
                    "root_seed_u64": root_seed_i,
                    "copy_id": copy_id_i,
                }
                if bool(is_s4w_g[i]):
                    self._accum_buf_s4w.append(item_d)
                else:
                    self._accum_buf_e1.append(item_d)

        n_unpaused_rem = (
            sum(
                int(p.get("n_alive", int(p.get("n_hero", 0)))) - int(p.get("n_paused", 0))
                for _, p in cohort_preps
            )
            - n_newly_paused
        )
        accum_min = max(1, int(getattr(self.cfg, "hard_root_accum_min", 0)))
        accum_max_ticks = max(1, int(getattr(self.cfg, "hard_root_accum_max_ticks", 8)))
        must_flush_all = bool(force_flush) or (not bool(allow_pause)) or (n_unpaused_rem <= 0)
        flush_e1 = bool(self._accum_buf_e1) and (
            must_flush_all
            or len(self._accum_buf_e1) >= accum_min
            or self._accum_age_e1 >= accum_max_ticks
        )
        flush_s4w = bool(self._accum_buf_s4w) and (
            must_flush_all
            or len(self._accum_buf_s4w) >= accum_min
            or self._accum_age_s4w >= accum_max_ticks
        )

        # Mark newly gated roots staying paused with `-1` so C++ ExtEvalPool pauses those lanes.
        if not flush_e1:
            for it in self._accum_buf_e1:
                if bool(it["from_current_tick"]):
                    results[int(it["out_idx"])][int(it["slot"])] = -1
                    it["from_current_tick"] = False
                    self._accum_paused_roots += 1
        if not flush_s4w:
            for it in self._accum_buf_s4w:
                if bool(it["from_current_tick"]):
                    results[int(it["out_idx"])][int(it["slot"])] = -1
                    it["from_current_tick"] = False
                    self._accum_paused_roots += 1

        to_flush: list[dict[str, Any]] = []
        if flush_s4w:
            to_flush.extend(self._accum_buf_s4w)
            self._accum_buf_s4w = []
            self._accum_age_s4w = 0
        if flush_e1:
            to_flush.extend(self._accum_buf_e1)
            self._accum_buf_e1 = []
            self._accum_age_e1 = 0

        unpause_by_cohort = self._flush_accum_items(to_flush, results=results) if to_flush else {}
        return results, unpause_by_cohort

    def flush_pending_hard_actions(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Flush all remaining buffered E1 & S4W paused roots and leave both buffers empty."""
        to_flush: list[dict[str, Any]] = []
        if self._accum_buf_s4w:
            to_flush.extend(self._accum_buf_s4w)
            self._accum_buf_s4w = []
            self._accum_age_s4w = 0
        if self._accum_buf_e1:
            to_flush.extend(self._accum_buf_e1)
            self._accum_buf_e1 = []
            self._accum_age_e1 = 0
        if not to_flush:
            return {}
        for it in to_flush:
            it["from_current_tick"] = False
        return self._flush_accum_items(to_flush, results=None)


def evaluate_search_v8_tpu(
    cfg: V8SearchConfig,
    *,
    eval_pool: Any | None = None,
    search_pool: Any | None = None,
) -> dict[str, Any]:
    """Run canonical TPU v8 God-Equation search evaluation and emit ClearML-ready JSON."""
    cfg.validate()
    vgrp_path = resolve_vgrp_ckpt_path(cfg.vgrp_ckpt)
    ensure_tpu_import_path()
    cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur_libtpu:
        os.environ["LIBTPU_INIT_ARGS"] = (
            cur_libtpu + " --xla_tpu_scoped_vmem_limit_kib=98304"
        ).strip()

    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    import jax
    from hydra3_tpu.config import payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import (
        atomic_write_json,
        create_ext_eval_pool,
        evaluate_ext_tpu,
    )

    wire_v = int(cfg.wire_version)
    portfolio_paths = cfg.portfolio_paths()
    packed_tok = bool(cfg.packed_tok_pub)
    req_slots = 9 if (len(portfolio_paths) == 3 and bool(cfg.fuse_portfolio_waves)) else 6
    sp_cpp: Any | None = search_pool
    if packed_tok and sp_cpp is None:
        is_cpu_early = jax.devices()[0].platform == "cpu"
        wave_cap_early = resolve_rollout_wave_cap(
            cfg.k_worlds, cfg.shortlist_m, is_cpu=is_cpu_early
        )
        sp_cpp = create_belief_search_pool(
            mext,
            cfg.tables_dir,
            batch_size=wave_cap_early,
            num_threads=cfg.num_threads,
            wire_version=wire_v,
            num_slots=req_slots,
            packed_tok_pub=True,
        )
    models = load_tpu_search_models(
        mext=mext,
        cand_ckpt=cfg.cand_ckpt,
        portfolio_paths=portfolio_paths,
        wire_v=wire_v,
        k_worlds=cfg.k_worlds,
        shortlist_m=cfg.shortlist_m,
        oracle_belief=cfg.oracle_belief,
        infonce_ckpt=cfg.infonce_ckpt,
        packed_tok_pub=packed_tok,
        sp=sp_cpp,
    )
    hero_wv = getattr(models.hero_cfg, "wire_version", None)
    if hero_wv is not None and int(hero_wv) != wire_v:
        raise ValueError(
            f"Hero checkpoint {cfg.cand_ckpt!r} has wire_version={int(hero_wv)}, "
            f"but --wire-version={wire_v} was passed; pass --wire-version {int(hero_wv)}."
        )
    b2_bias = resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)

    if sp_cpp is None:
        sp_cpp = create_belief_search_pool(
            mext,
            cfg.tables_dir,
            batch_size=models.wave_cap,
            num_threads=cfg.num_threads,
            wire_version=wire_v,
            num_slots=req_slots,
            packed_tok_pub=packed_tok,
        )
    sp_cpp.load_vgrp(str(vgrp_path))
    prop_mode = resolve_proposal_mode(cfg.proposal_mode, cfg.constructive_tenpai)
    resamp_mode = resolve_resampler(cfg.resampler, cfg.cube_compress)
    dep_g_s = ",".join(f"{x:g}" for x in cfg.dep_phys_gamma) if cfg.dep_phys_gamma else "off"
    print(
        f"[search-v8] V_GRP={vgrp_path} portfolio={len(portfolio_paths)} k={cfg.k_worlds} "
        f"M={cfg.shortlist_m} tau={cfg.tau} sh={cfg.seq_halving} ak={cfg.adaptive_k} "
        f"cert={cfg.agari_certified} sqmc0={cfg.sqmc_stage0} prop={prop_mode} "
        f"resamp={resamp_mode} res_cv={cfg.use_residual_cv} jdfa={cfg.joint_dfa_mode} "
        f"sb_eta={cfg.safebayes_eta} t_thr={cfg.threat_margin_thr} "
        f"hg_th={cfg.hard_gate_threat_only} hg_b2={cfg.hard_gate_b2_danger_thr} "
        f"hg_no_rc={cfg.hard_gate_exclude_calm_hero_rc} "
        f"safe_sl={cfg.inject_safe_shortlist} strat_def={cfg.stratify_defensive} "
        f"red5_dom={cfg.collapse_red5_dominated} kl_fl={cfg.prior_kl_floor} "
        f"o4_klg={cfg.oorasu_4th_kl_guard} b2_bias={b2_bias:.4f} "
        f"bep=(tau={cfg.bernoulli_ep_tau},eta={cfg.bernoulli_ep_eta},"
        f"ten={cfg.bernoulli_ep_include_tenpai}) dep_g={dep_g_s} "
        f"mp_pikl=(tau={cfg.mp_pikl_tau},leak={cfg.mp_pikl_leak_weight},"
        f"det={cfg.mp_pikl_deterministic}) "
        f"mg_tau_m={cfg.margin_gate_tau_m} ggse={cfg.ggse_eps} "
        f"accum=({cfg.hard_root_accum_min},{cfg.hard_root_accum_max_ticks}) "
        f"ptok={cfg.packed_tok_pub}",
        flush=True,
    )

    opp_v72 = load_ckpt_cfg(cfg.opp_ckpt, None) if cfg.ext_opp_type() == "v72" else None
    ext_cfg = build_ext_eval_config(cfg, models.hero_cfg.preset, opp_v72, models.is_cpu)
    pool_obj = (
        eval_pool if eval_pool is not None else create_ext_eval_pool(ext_cfg, is_cpu=models.is_cpu)
    )
    warmup_loaded_tpu_models(models, ext_cfg, cfg)

    u_mode: Any = getattr(cfg, "utility_mode", "arena") or "arena"
    engine = V8SearchEngine(
        cfg=cfg,
        mext=mext,
        eval_pool=pool_obj,
        sp=sp_cpp,
        root_actor_fn=make_root_actor_wrapper(models),
        portfolio_infer_params=models.portfolio_infs,
        portfolio_rollout_jits=tuple(models.jits_by_cfg[pc] for pc in models.portfolio_cfgs),
        pub_splits=models.pub_splits,
        rollout_buckets=models.rollout_buckets,
        wave_cap=models.wave_cap,
        u4_payoff=np.asarray(payoff_vector(u_mode), dtype=np.float32),
        sharding=models.sharding,
        b2_logit_bias=b2_bias,
        infonce_score_fn=models.infonce_jit,
        infonce_params=models.infonce_params,
        infonce_use_physics=models.infonce_use_physics,
        is_cpu=models.is_cpu,
        num_slots=req_slots,
        hero_buckets=ext_cfg.resolve_buckets(cfg.cohort_batch),
        sb_actor_fn=make_sb_actor_wrapper(models),
        infonce_indexed_fn=models.infonce_indexed_jit,
        infonce_meta=models.infonce_meta,
        portfolio_bound_jits=models.portfolio_bound_jits,
        fused_portfolio_jits=models.fused_portfolio_jits,
        fuse_portfolio_waves=bool(cfg.fuse_portfolio_waves),
        packed_tok_pub=packed_tok,
    )

    xprof_dir = cfg.profile_xprof_dir.strip()
    log_every = _resolve_progress_log_every(cfg.cohort_batch, int(getattr(cfg, "log_every", 50)))
    state = {"tick": 0, "xprof": False, "t0": time.monotonic()}

    class _HeroSelectorAdapter:
        def _begin_tick(self) -> int:
            state["tick"] = int(state["tick"]) + 1
            tick = int(state["tick"])
            if xprof_dir and tick == _XPROF_START_TICK and not state["xprof"]:
                Path(xprof_dir).mkdir(parents=True, exist_ok=True)
                jax.profiler.start_trace(xprof_dir)
                state["xprof"] = True
            return tick

        def _end_tick(self, tick: int) -> None:
            if state["xprof"] and tick == _XPROF_STOP_TICK:
                jax.profiler.stop_trace()
                state["xprof"] = False
            if tick == 1 or (tick % log_every) == 0:
                el = max(time.monotonic() - float(state["t0"]), 1.0e-3)
                print_tick_progress(tick, el, engine.telemetry.to_dict())

        def __call__(self, cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
            tick = self._begin_tick()
            chosen = engine.select_cohort_actions(cohort_idx, prep)
            self._end_tick(tick)
            return chosen

        @property
        def hard_root_accum_enabled(self) -> bool:
            return engine.hard_root_accum_enabled

        def select_merged_cohort_actions(
            self, cohort_preps: Sequence[tuple[int, dict[str, Any]]]
        ) -> list[np.ndarray]:
            tick = self._begin_tick()
            chosen_list = engine.select_merged_cohort_actions(cohort_preps)
            self._end_tick(tick)
            return chosen_list

        def step_or_accumulate_merged(
            self,
            cohort_preps: Sequence[tuple[int, dict[str, Any]]],
            *,
            force_flush: bool = False,
            allow_pause: bool = True,
        ) -> tuple[list[np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
            tick = self._begin_tick()
            chosen_list, unpause_map = engine.step_or_accumulate_merged(
                cohort_preps, force_flush=force_flush, allow_pause=allow_pause
            )
            self._end_tick(tick)
            return chosen_list, unpause_map

        def flush_pending_hard_actions(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
            return engine.flush_pending_hard_actions()

    _hero_selector = _HeroSelectorAdapter()

    try:
        raw_eval = evaluate_ext_tpu(
            ext_cfg,
            pool=pool_obj,
            device=models.dev,
            hero_params_override=models.hero_raw,
            hero_cfg_override=models.hero_cfg,
            hero_action_selector=_hero_selector,
        )
    finally:
        engine.close()
        if state["xprof"]:
            jax.profiler.stop_trace()
            state["xprof"] = False

    summary = build_v8_summary_dict(
        raw_eval,
        engine.telemetry.to_dict(),
        cfg,
        vgrp_path=vgrp_path,
        portfolio_paths=portfolio_paths,
        infonce_use_physics=models.infonce_use_physics,
        b2_bias=b2_bias,
    )
    summary["search_mp_pikl_tau"] = float(cfg.mp_pikl_tau)
    summary["search_mp_pikl_leak_weight"] = float(cfg.mp_pikl_leak_weight)
    summary["search_mp_pikl_deterministic"] = bool(cfg.mp_pikl_deterministic)
    summary["search_margin_gate_tau_m"] = float(cfg.margin_gate_tau_m)
    summary["search_ggse_eps"] = float(cfg.ggse_eps)
    summary["search_hard_root_accum_min"] = int(cfg.hard_root_accum_min)
    summary["search_hard_root_accum_max_ticks"] = int(cfg.hard_root_accum_max_ticks)
    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary


_NEG_CSV_FLAGS: frozenset[str] = frozenset({"--dep-gamma", "--dep-phys-gamma"})
_NEG_NUM_PREFIX_RE = re.compile(r"^-[0-9.]")


def _normalize_negative_csv_argv(argv: Sequence[str] | None) -> list[str] | None:
    """Rewrite space-separated negative CSV values for `--dep-gamma`/`--dep-phys-gamma`."""
    if argv is None:
        return None
    raw = list(argv)
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        tok = raw[i]
        if tok == "--":
            out.extend(raw[i:])
            break
        if tok in _NEG_CSV_FLAGS and (i + 1) < n:
            nxt = raw[i + 1]
            if (
                nxt.startswith("-")
                and (not nxt.startswith("--"))
                and ("," in nxt or _NEG_NUM_PREFIX_RE.match(nxt) is not None)
            ):
                out.append(f"--dep-gamma={nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


class _V8ArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass normalizing space-separated negative `--dep-gamma` CSV args."""

    def parse_known_args(
        self,
        args: Sequence[str] | None = None,
        namespace: Any = None,
    ) -> tuple[Any, list[str]]:
        eff = sys.argv[1:] if args is None else args
        return super().parse_known_args(_normalize_negative_csv_argv(eff), namespace)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build strict zero-bloat CLI parser for Hydra3 v8 God-Equation search."""
    ap = _V8ArgumentParser(
        description="Hydra3 v8 Clean Minimal God-Equation Full-Kyoku CRN Search Evaluator."
    )
    ap.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--cand-ckpt", required=True)
    ap.add_argument("--rollout-ckpts", default="")
    ap.add_argument("--vgrp-ckpt", default="")
    ap.add_argument("--opp-type", default="mortal0308", choices=_VALID_OPP_TYPES)
    ap.add_argument("--opp-ckpt", required=True)
    ap.add_argument("--opp-fp32", action="store_true")
    ap.add_argument("--wire-version", type=int, default=6, choices=(6, 7, 8))
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--cohort-batch", type=int, default=None)
    ap.add_argument("--seed", type=int, default=91000)
    ap.add_argument("--k-worlds", type=int, default=64)
    ap.add_argument("--shortlist-m", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.025)
    ap.add_argument("--margin-thr", type=float, default=2.0)
    ap.add_argument("--threat-margin-thr", type=float, default=-1.0)
    ap.add_argument("--hard-gate-threat-only", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--hard-gate-b2-danger-thr", type=float, default=0.0)
    ap.add_argument(
        "--hard-gate-exclude-calm-hero-rc",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument("--inject-safe-shortlist", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--stratify-defensive", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument(
        "--collapse-red5-dominated", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument("--prior-kl-floor", type=float, default=0.0)
    ap.add_argument("--oorasu-4th-kl-guard", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--min-prior", type=float, default=0.01)
    ap.add_argument("--max-rollout-ply", type=int, default=256)
    ap.add_argument("--seq-halving", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--agari-certified", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sqmc-stage0", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--cube-compress", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--constructive-tenpai", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--proposal-mode", default="", choices=VALID_PROPOSAL_MODES)
    ap.add_argument("--resampler", default="", choices=VALID_RESAMPLERS)
    ap.add_argument("--use-residual-cv", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--lpl-calib-json", default="")
    ap.add_argument("--joint-dfa-mode", default="scarcity_imh", choices=VALID_JOINT_DFA_MODES)
    ap.add_argument("--adaptive-k", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--adaptive-alpha", type=float, default=0.05)
    ap.add_argument("--adaptive-k-min", type=int, default=32)
    ap.add_argument("--safebayes-eta", type=float, default=0.0)
    ap.add_argument("--safebayes-eps", type=float, default=1.0e-4)
    ap.add_argument("--safebayes-ess-floor", type=float, default=0.25)
    ap.add_argument("--infonce-ckpt", default="")
    ap.add_argument("--k-prop", type=int, default=192)
    ap.add_argument("--infonce-temp", type=float, default=1.0)
    ap.add_argument("--dep-gamma", "--dep-phys-gamma", dest="dep_phys_gamma", default="")
    ap.add_argument("--bernoulli-ep-tau", type=float, default=0.0)
    ap.add_argument("--bernoulli-ep-eta", type=float, default=0.70)
    ap.add_argument(
        "--bernoulli-ep-include-tenpai",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument("--mp-pikl-tau", type=float, default=0.0)
    ap.add_argument("--mp-pikl-leak-weight", type=float, default=0.0)
    ap.add_argument(
        "--mp-pikl-deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument("--margin-gate-tau-m", type=float, default=-1.0)
    ap.add_argument("--ggse-eps", type=float, default=0.0)
    ap.add_argument("--hard-root-accum-min", type=int, default=0)
    ap.add_argument("--hard-root-accum-max-ticks", type=int, default=8)
    ap.add_argument("--packed-tok-pub", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--oracle-belief", action="store_true")
    ap.add_argument("--num-threads", type=int, default=18)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--profile-xprof-dir", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    norm_argv = _normalize_negative_csv_argv(sys.argv[1:] if argv is None else argv)
    cfg = V8SearchConfig(**vars(build_arg_parser().parse_args(norm_argv)))
    print_v8_summary(evaluate_search_v8_tpu(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
