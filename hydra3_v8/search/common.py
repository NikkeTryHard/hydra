"""Shared constants, configuration dataclasses, and selection math helpers for v8 search."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from hydra3_v8._runtime import build_shortlist_np, parse_dep_phys_gamma, validate_v8_config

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
