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
import math
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as cf_wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hydra3_v8._runtime import (
    PlannedWave,
    apply_prior_kl_floor_np,
    apply_root_agari_and_twin_gate_np,
    asympcs_prune_survivors,
    build_ext_eval_config,
    build_shortlist_np,
    build_v8_summary_dict,
    create_belief_search_pool,
    detect_pool_num_slots,
    detect_s4w_roots_np,
    ensure_tpu_import_path,
    extract_top2_cand_tile_mask_np,
    extract_zero_risk_np,
    fetch_hero_riichi_snaps,
    load_ckpt_cfg,
    load_tpu_search_models,
    load_wave_ragged_compat,
    make_root_actor_wrapper,
    make_sb_actor_wrapper,
    paired_crn_se_vs_prior_np,
    pick_bucket,
    plan_adaptive_k_stages,
    plan_model_grouped_crn_waves,
    prefetch_d2h,
    print_tick_progress,
    print_v8_summary,
    resolve_b2_logit_bias,
    resolve_vgrp_ckpt_path,
    sample_hard_worlds,
    select_hard_turn_shortlists_np,
    validate_v8_config,
    warmup_loaded_tpu_models,
    weighted_pair_se_np,
)

_VALID_OPP_TYPES: tuple[str, ...] = ("mortal0308", "epsilon760", "hydra711", "v72")
_XPROF_START_TICK: int = 25
_XPROF_STOP_TICK: int = 45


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
    inject_safe_shortlist: bool = False
    stratify_defensive: bool = False
    collapse_red5_dominated: bool = False
    prior_kl_floor: float = 0.0
    min_prior: float = 0.01
    max_rollout_ply: int = 256
    seq_halving: bool = False
    agari_certified: bool = True
    sqmc_stage0: bool = False
    constructive_tenpai: bool = False
    adaptive_k: bool = False
    adaptive_alpha: float = 0.05
    adaptive_k_min: int = 32
    safebayes_eta: float = 0.0
    safebayes_eps: float = 1.0e-4
    safebayes_ess_floor: float = 0.25
    infonce_ckpt: str = ""
    k_prop: int = 192
    infonce_temp: float = 1.0
    oracle_belief: bool = False
    num_threads: int = 18
    json_out: str = ""
    profile_xprof_dir: str = ""

    def __post_init__(self) -> None:
        if getattr(self, "cohort_batch", None) is None:
            g = int(self.games)
            eff = 1024 if g >= 2048 else min(1024, max(1, g // 2))
            object.__setattr__(self, "cohort_batch", eff)

    def ext_opp_type(self) -> str:
        ot = str(self.opp_type).strip().lower()
        return "v71" if ot == "hydra711" else ot

    def portfolio_paths(self) -> tuple[str, ...]:
        return parse_rollout_portfolio(self.cand_ckpt, self.rollout_ckpts)

    def validate(self) -> None:
        validate_v8_config(self, _VALID_OPP_TYPES)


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

    def to_dict(self) -> dict[str, Any]:
        dec, hard = max(self.decision_turns, 1), max(self.hard_turns, 1)
        eval_hard = max(self.hard_turns - self.world_fallback_roots, 0)
        eval_hard_d = max(eval_hard, 1)
        lanes, waves = max(self.total_lanes, 1), max(self.rollout_waves, 1)
        sb_r = self.safebayes_riichi_roots
        out = {k: v for k, v in asdict(self).items() if not k.endswith("_sum")}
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
) -> V8SearchDecision:
    """Hydra v8 God Equation: `argmax_m [ E_w[Q(m, w)] + tau * log pi_0(m) ]`.

    Computes exact normalized CRN weighted returns plus `crn_se` of `Q[best_m] - Q[0]`,
    `jensen_gap = E_w[max_m Q_w] - max_m E_w[Q_w] >= 0`, and Kish `ess_ratio`.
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

    lp_eff = apply_prior_kl_floor_np(lp, prior_kl_floor)
    p_w = ww / float(np.sum(ww))
    q_bar = qw @ p_w
    scores = q_bar + tau_f * lp_eff
    best_m = int(np.argmax(scores))

    n_eff = 1.0 / max(float(np.sum(p_w * p_w)), 1.0e-30)
    se = 0.0 if best_m == 0 else weighted_pair_se_np(qw[best_m] - qw[0], p_w, n_eff)
    jensen = max(0.0, float(np.dot(p_w, np.max(qw, axis=0))) - float(np.max(q_bar)))
    return V8SearchDecision(best_m, q_bar, scores, se, jensen, min(1.0, n_eff / qw.shape[1]))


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
) -> V8SearchDecision:
    """Run exact CRN Sequential Halving using lazy shared-world stage evaluations."""
    lp = apply_prior_kl_floor_np(np.asarray(log_pi_cands, dtype=np.float64), prior_kl_floor)
    ww = np.asarray(w_worlds, dtype=np.float64)
    m_tot, k_tot = int(lp.shape[0]), int(ww.shape[0])
    surv = np.arange(m_tot, dtype=np.int32)
    q_acc = np.full((m_tot, k_tot), np.nan, dtype=np.float64)

    for w_s, w_e, keep in plan_seq_halving_stages(m_tot, k_tot, seq_halving=seq_halving):
        q_sl = np.asarray(eval_worlds_fn(surv, w_s, w_e), dtype=np.float64)
        exp_shape = (int(surv.size), w_e - w_s)
        if q_sl.shape != exp_shape:
            raise ValueError(f"eval_worlds_fn shape {q_sl.shape} != {exp_shape}")
        q_acc[surv, w_s:w_e] = q_sl
        w_c = ww[:w_e] if float(np.sum(ww[:w_e])) > 0.0 else np.ones(w_e, dtype=np.float64)
        dec = select_v8_search_action(lp[surv], q_acc[surv, :w_e], w_c, tau)
        if w_e == k_tot:
            q_full = np.full((m_tot,), -np.inf, dtype=np.float64)
            s_full = np.full((m_tot,), -np.inf, dtype=np.float64)
            q_full[surv], s_full[surv] = dec.q_bar, dec.scores
            best_g = int(surv[dec.best_m])
            se = paired_crn_se_vs_prior_np(q_acc, best_g, ww)
            return V8SearchDecision(best_g, q_full, s_full, se, dec.jensen_gap, dec.ess_ratio)
        k_keep = min(max(int(keep), 1), int(surv.size))
        order = np.argsort(-dec.scores, kind="stable")[:k_keep]
        surv = np.sort(surv[order]).astype(np.int32)
    raise AssertionError("Final stage always terminates at w_e == k_tot")


@dataclass
class V8SearchEngine:
    """Mega-batched 4-slot lockstep God-Equation full-kyoku CRN search engine."""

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
    num_slots: int = 4
    hero_buckets: tuple[int, ...] = ()
    telemetry: V8SearchTelemetry = field(default_factory=V8SearchTelemetry)
    sb_actor_fn: Callable[..., dict[str, Any]] | None = None
    _call_seq: int = 0
    _bf16_dtype: np.dtype[Any] | None = None
    _h2d_exec: ThreadPoolExecutor | None = field(default=None, init=False)
    _phys_exec: ThreadPoolExecutor | None = field(default=None, init=False)
    _live_slots: int = field(default=0, init=False)
    _acts_bufs: list[np.ndarray] = field(default_factory=list, init=False)
    _has_fused_step_pack: bool = field(default=False, init=False)
    _load_accepts_auto_forced: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        self.u4_payoff = np.asarray(self.u4_payoff, dtype=np.float32)
        self.num_slots = detect_pool_num_slots(self.sp, self.num_slots)
        buf_cap = max(1, int(self.wave_cap))
        self._acts_bufs = [np.zeros((buf_cap,), dtype=np.int32) for _ in range(self.num_slots)]
        self._has_fused_step_pack = hasattr(self.sp, "step_wave_and_pack_pub")
        if (not self.is_cpu) and (self.sharding is not None):
            self._h2d_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="v8-h2d")
        if self.infonce_use_physics and float(self.cfg.safebayes_eta) > 0.0:
            self._phys_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v8-phys")

    def close(self) -> None:
        if self._h2d_exec is not None:
            self._h2d_exec.shutdown(wait=True)
            self._h2d_exec = None
        if self._phys_exec is not None:
            self._phys_exec.shutdown(wait=True)
            self._phys_exec = None

    def _bf16_dt(self) -> np.dtype[Any]:
        if self._bf16_dtype is None:
            if self.sharding is None:
                self._bf16_dtype = np.dtype(np.uint16)
            else:
                import jax.numpy as jnp

                self._bf16_dtype = np.dtype(jnp.bfloat16)
        return self._bf16_dtype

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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return sample_hard_worlds(
            cfg=self.cfg,
            mext=self.mext,
            sp=self.sp,
            telemetry=self.telemetry,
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
        )

    def _submit_flat(self, flat_np: np.ndarray, bucket: int, m_idx: int) -> Any:
        s_tail, total_w = self.pub_splits[bucket]
        views = (flat_np[:s_tail].view(self._bf16_dt()), flat_np[s_tail:total_w])
        inf_p = self.portfolio_infer_params[m_idx]
        jit_fn = self.portfolio_rollout_jits[m_idx][bucket]
        use_async = self._h2d_exec is not None and (int(bucket) > 512 or self._live_slots >= 2)
        if self.sharding is None:
            if use_async:
                assert self._h2d_exec is not None
                return self._h2d_exec.submit(jit_fn, inf_p, views[0], views[1])
            return jit_fn(inf_p, *views)

        import jax

        def _run() -> Any:
            out_d = jit_fn(inf_p, *jax.device_put(views, self.sharding))
            prefetch_d2h(out_d)
            return out_d

        if use_async:
            assert self._h2d_exec is not None
            return self._h2d_exec.submit(_run)
        return _run()

    def _enqueue_slot_ply(
        self, sid: int, n_lanes: int, init_b: int, n_act: int, m_idx: int
    ) -> tuple[np.ndarray | None, Any] | None:
        if n_act <= 0:
            return None
        if pick_bucket(n_act, self.rollout_buckets) == init_b:
            flat0 = np.asarray(self.sp.pack_slot_flat_pub_u32(sid, init_b))
            return (None, self._submit_flat(flat0, init_b, m_idx))
        sv_act = np.asarray(self.sp.get_slot_views(sid)["active"][:n_lanes]) > 0
        act = np.flatnonzero(sv_act).astype(np.int32)
        if act.size == 0:
            return None
        b_s = pick_bucket(int(act.size), self.rollout_buckets)
        flat_i = np.asarray(self.sp.pack_slot_flat_pub_indexed_u32(sid, act, b_s))
        return (act, self._submit_flat(flat_i, b_s, m_idx))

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
    ) -> None:
        if not initial_waves:
            return
        max_ply = int(self.cfg.max_rollout_ply)
        pending: deque[PlannedWave] = deque(initial_waves)
        n_sl = self.num_slots
        slots: list[dict[str, Any] | None] = [None] * n_sl
        in_flight: deque[int] = deque()

        def _finish(sid: int, st: dict[str, Any]) -> None:
            n_l, k_w = int(st["n_lanes"]), int(st["k_w"])
            sv = self.sp.get_slot_views(sid)
            self.telemetry.latched_lanes += int(np.sum(np.asarray(sv["latched"][:n_l]) > 0))
            self.telemetry.total_lanes += n_l
            self.telemetry.rollout_waves += 1
            self.telemetry.rollout_plies_sum += int(st["ply"])
            if bool(np.any(np.asarray(sv["active"][:n_l]) > 0)):
                n_op = int(self.sp.eval_open_leaves_vgrp(sid, payoff=self.u4_payoff))
                self.telemetry.open_leaf_vgrp_evals += n_op
                sv = self.sp.get_slot_views(sid)
            lu = np.asarray(sv["leaf_util"][:n_l], dtype=np.float64).reshape(-1, k_w)
            w: PlannedWave = st["wave"]
            w_cols = w.world_cols
            for p_i, (rg, cp) in enumerate(
                zip(w.pair_root_global.tolist(), w.pair_cand_pos.tolist())
            ):
                q_acc[rg][cp, w_cols] = lu[p_i]
            if on_wave_done is not None:
                more = on_wave_done(w)
                if more:
                    pending.extend(more)

        def _load_next(sid: int) -> None:
            while pending:
                w = pending.popleft()
                w_cols = w.world_cols
                k_w = int(w_cols.size)
                local_cols = w_cols - world_col_offset if world_col_offset != 0 else w_cols
                g_w = int(w.root_ids.size)
                src_kw = np.ascontiguousarray(np.broadcast_to(w_cols[None, :], (g_w, k_w)))
                copy_i = np.ascontiguousarray(np.broadcast_to(w.root_ids[:, None], (g_w, k_w)))
                sb_w = [sb_list[int(r)] for r in w.root_ids.tolist()]
                w_arr = np.ascontiguousarray(worlds_all[w.root_ids][:, local_cols], dtype=np.uint8)
                wv_arr = np.ascontiguousarray(wv_all[w.root_ids][:, local_cols], dtype=np.uint8)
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
                st: dict[str, Any] = {
                    "wave": w,
                    "n_lanes": n_l,
                    "k_w": k_w,
                    "m_idx": int(w.model_idx),
                    "ply": 0,
                    "acts_buf": buf,
                }
                if n_act <= 0:
                    _finish(sid, st)
                    continue
                self._live_slots = len(in_flight) + 1
                job = self._enqueue_slot_ply(sid, n_l, w.init_bucket, n_act, int(w.model_idx))
                if job is None:
                    _finish(sid, st)
                    continue
                st["job"] = job
                slots[sid] = st
                in_flight.append(sid)
                return

        def _fill_idle_slots() -> None:
            for idle_sid in range(n_sl):
                if slots[idle_sid] is None and pending:
                    _load_next(idle_sid)

        try:
            for sid in range(n_sl):
                _load_next(sid)
            if pending:
                _fill_idle_slots()
            use_fused = self._has_fused_step_pack
            pre_collected: tuple[int, np.ndarray] | None = None
            while in_flight:
                sid = in_flight.popleft()
                st = slots[sid]
                assert st is not None
                n_l = int(st["n_lanes"])
                if pre_collected is not None and pre_collected[0] == sid:
                    acts = pre_collected[1]
                    pre_collected = None
                else:
                    acts = self._collect_ply_actions(st["job"], n_l, st["acts_buf"])
                    st["job"] = None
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
                    if n_act > 0 and st["ply"] < max_ply:
                        assert flat_u32 is not None
                        b_i = int(b_s)
                        sl = None if act_ids is None else np.asarray(act_ids, dtype=np.int32)
                        if (
                            b_i <= 1024
                            and in_flight
                            and pre_collected is None
                            and self._h2d_exec is not None
                        ):
                            n_sid = in_flight[0]
                            n_st = slots[n_sid]
                            assert n_st is not None
                            n_acts = self._collect_ply_actions(
                                n_st["job"], int(n_st["n_lanes"]), n_st["acts_buf"]
                            )
                            n_st["job"] = None
                            pre_collected = (n_sid, n_acts)
                        self._live_slots = len(in_flight) + 1
                        st["job"] = (
                            sl,
                            self._submit_flat(np.asarray(flat_u32), b_i, int(st["m_idx"])),
                        )
                        in_flight.append(sid)
                        continue
                else:
                    n_act = int(
                        self.sp.step_wave(
                            sid, acts, actions_are_cand_idx=True, payoff=self.u4_payoff
                        )
                    )
                    st["ply"] = int(st["ply"]) + 1
                    if n_act > 0 and st["ply"] < max_ply:
                        b0 = st["wave"].init_bucket
                        self._live_slots = len(in_flight) + 1
                        job = self._enqueue_slot_ply(sid, n_l, b0, n_act, int(st["m_idx"]))
                        if job is not None:
                            st["job"] = job
                            in_flight.append(sid)
                            continue
                _finish(sid, st)
                slots[sid] = None
                _load_next(sid)
                if pending:
                    _fill_idle_slots()
        finally:
            rem_futs: list[Future[Any]] = []
            for rem_sid in in_flight:
                rem_st = slots[rem_sid]
                if rem_st is not None and rem_st.get("job") is not None:
                    rem_out = rem_st["job"][1]
                    if isinstance(rem_out, Future):
                        rem_futs.append(rem_out)
                    rem_st["job"] = None
            if rem_futs:
                cf_wait(rem_futs)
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
    ) -> None:
        waves = plan_model_grouped_crn_waves(
            root_cpos,
            root_cact,
            w_s,
            w_e,
            len(self.portfolio_infer_params),
            self.wave_cap,
            self.rollout_buckets,
            is_s4w_hard=is_s4w_hard,
        )
        self._run_wave_scheduler(sb_list, worlds_st, wv_st, w_s, waves, wave_seed, q_acc)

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
        fetch_keys = (
            ("action_logits", "b1_probs", "b2_wait_probs", "b2_danger_probs")
            if self.cfg.inject_safe_shortlist
            else ("action_logits", "b1_probs", "b2_wait_probs")
        )
        fetch = {k: fwd[k] for k in fetch_keys if k in fwd}
        if self.sharding is None:
            host = fetch
        else:
            import jax

            host = jax.device_get(fetch)
        logits = np.asarray(host["action_logits"], dtype=np.float32)[:n_hero]
        lc = lc_f[:n_hero]
        desc_h = np.asarray(prep["hero_desc_bk"])[:n_hero]
        tok_h = tok[:n_hero]

        eff_logits, chosen, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(
            logits,
            desc_h,
            lc,
            tok_h,
            agari_certified=self.cfg.agari_certified,
            collapse_red5_dominated=self.cfg.collapse_red5_dominated,
        )
        n_forced = int(np.sum(lc < 2))
        self.telemetry.forced_turns += n_forced
        self.telemetry.decision_turns += n_hero - n_forced

        zero_risk_h = (
            extract_zero_risk_np(tok_h)
            if (self.cfg.inject_safe_shortlist or self.cfg.stratify_defensive)
            else None
        )
        b2_danger_h = (
            np.asarray(host["b2_danger_probs"], dtype=np.float32)[:n_hero]
            if "b2_danger_probs" in host
            else None
        )
        h_slots_l, h_cands, h_lps, n_inj = select_hard_turn_shortlists_np(
            eff_logits,
            desc_h,
            lc,
            tok_h,
            has_ct,
            eff_cnt,
            margin_thr=self.cfg.margin_thr,
            shortlist_m=self.cfg.shortlist_m,
            min_prior=self.cfg.min_prior,
            threat_margin_thr=self.cfg.threat_margin_thr,
            inject_safe_shortlist=self.cfg.inject_safe_shortlist,
            stratify_defensive=self.cfg.stratify_defensive,
            zero_risk_3x34=zero_risk_h,
            b2_danger_3x34=b2_danger_h,
        )
        n_hard = len(h_slots_l)
        if n_hard == 0:
            return chosen
        self.telemetry.hard_turns += n_hard
        self.telemetry.safe_shortlist_injections += n_inj
        if float(self.cfg.prior_kl_floor) < 0.0:
            h_lps = [apply_prior_kl_floor_np(lp, self.cfg.prior_kl_floor) for lp in h_lps]

        h_slots = np.asarray(h_slots_l, dtype=np.int32)
        sb_raw, aids_32 = self.eval_pool.get_hero_state_bytes_and_actions(cohort_idx, h_slots)
        sb_list, aids = [bytes(b) for b in sb_raw], np.asarray(aids_32, dtype=np.int32)
        b1_h = np.asarray(host["b1_probs"], np.float32)[h_slots] if "b1_probs" in host else None
        b2_h = (
            np.asarray(host["b2_wait_probs"], np.float32)[h_slots]
            if "b2_wait_probs" in host
            else None
        )
        enc_h = fwd["encoded"][h_slots] if "encoded" in fwd else None

        self._call_seq += 1
        seed = (int(self.cfg.seed) ^ (self._call_seq * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        cand_mask = extract_top2_cand_tile_mask_np(desc_h[h_slots], h_cands)
        snaps_bytes, snap_mask = fetch_hero_riichi_snaps(
            self.eval_pool, cohort_idx, h_slots, self.cfg
        )
        worlds, wv, weights = self._sample_hard_worlds(
            sb_list,
            tok[h_slots],
            b1_h,
            b2_h,
            enc_h,
            seed,
            cand_tile_mask=cand_mask,
            snaps_bytes=snaps_bytes,
            snap_mask=snap_mask,
        )

        k_tot = int(self.cfg.k_worlds)
        surv = [np.arange(int(c.size), dtype=np.int32) for c in h_cands]
        eval_surv = [s.copy() for s in surv]
        k_used = [0] * n_hard
        q_acc = [np.full((int(c.size), k_tot), np.nan, dtype=np.float64) for c in h_cands]
        w_seed = (seed ^ 0x517CC1B727220A95) & ((1 << 64) - 1)
        if self.cfg.adaptive_k:
            stages = plan_adaptive_k_stages(self.cfg.adaptive_k_min, k_tot)
        else:
            max_m = max(int(c.size) for c in h_cands)
            sh_st = plan_seq_halving_stages(max_m, k_tot, seq_halving=self.cfg.seq_halving)
            stages = tuple((ws, we) for ws, we, _ in sh_st)

        empty_i32 = np.zeros((0,), dtype=np.int32)
        is_s4w_hard = detect_s4w_roots_np(tok_h[h_slots])
        has_e1 = bool(np.any(~is_s4w_hard))
        has_s4w = bool(np.any(is_s4w_hard))
        has_custom_stage_runner = "_run_stage_rollouts" in self.__dict__

        if (
            self.cfg.seq_halving
            and (not self.cfg.adaptive_k)
            and len(stages) >= 2
            and has_e1
            and has_s4w
            and (not has_custom_stage_runner)
        ):
            grp_roots = (
                [g for g in range(n_hard) if not bool(is_s4w_hard[g])],
                [g for g in range(n_hard) if bool(is_s4w_hard[g])],
            )
            grp_stage = [0, 0]
            grp_rem = [0, 0]

            def _plan_group_stage(grp: int, r_i: int) -> list[PlannedWave]:
                w_s, w_e = stages[r_i]
                roots = grp_roots[grp]
                if not roots:
                    return []
                r_set = set(roots)
                s_cpos = [surv[g] if g in r_set else empty_i32 for g in range(n_hard)]
                s_cact = [
                    aids[g, h_cands[g][surv[g]]] if g in r_set else empty_i32 for g in range(n_hard)
                ]
                for g in roots:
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
                grp_stage[grp] = r_i
                grp_rem[grp] = len(w_grp)
                return w_grp

            def _on_wave_done(w: PlannedWave) -> list[PlannedWave]:
                grp = 1 if w.is_s4w else 0
                grp_rem[grp] -= 1
                if grp_rem[grp] > 0:
                    return []
                r_i = grp_stage[grp]
                _, w_e = stages[r_i]
                if w_e == k_tot or (r_i + 1) >= len(stages):
                    return []
                r0_of_3 = len(stages) == 3 and r_i == 0
                for g in grp_roots[grp]:
                    m0 = int(h_cands[g].size)
                    keep = math.ceil(m0 / 2) if r0_of_3 else 2
                    if (r0_of_3 and m0 < 5) or ((not r0_of_3) and m0 < 4) or surv[g].size <= keep:
                        continue
                    s, wc = surv[g], weights[g, :w_e]
                    if float(np.sum(wc)) <= 0.0:
                        wc = np.ones(w_e, dtype=np.float64)
                    ds = select_v8_search_action(h_lps[g][s], q_acc[g][s, :w_e], wc, self.cfg.tau)
                    surv[g] = np.sort(s[np.argsort(-ds.scores, kind="stable")[:keep]]).astype(
                        np.int32
                    )
                return _plan_group_stage(grp, r_i + 1)

            init_waves = _plan_group_stage(0, 0) + _plan_group_stage(1, 0)
            self._run_wave_scheduler(
                sb_list, worlds, wv, 0, init_waves, w_seed, q_acc, on_wave_done=_on_wave_done
            )
        else:
            stage_s4w = (
                is_s4w_hard if (has_e1 and has_s4w and not has_custom_stage_runner) else None
            )
            for r_i, (w_s, w_e) in enumerate(stages):
                active_g = [
                    g for g in range(n_hard) if (not self.cfg.adaptive_k) or surv[g].size >= 2
                ]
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
                if stage_s4w is not None:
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
                        is_s4w_hard=stage_s4w,
                    )
                else:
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
                if w_e == k_tot:
                    break
                if self.cfg.adaptive_k:
                    for g in active_g:
                        wc = weights[g, :w_e]
                        if float(np.sum(wc)) > 0.0:
                            kl = asympcs_prune_survivors(
                                h_lps[g][surv[g]],
                                q_acc[g][surv[g], :w_e],
                                wc,
                                self.cfg.tau,
                                self.cfg.adaptive_alpha,
                                m_init=int(h_cands[g].size),
                            )
                            surv[g] = surv[g][kl]
                else:
                    r0_of_3 = len(stages) == 3 and r_i == 0
                    for g in range(n_hard):
                        m0 = int(h_cands[g].size)
                        keep = math.ceil(m0 / 2) if r0_of_3 else 2
                        if (
                            (r0_of_3 and m0 < 5)
                            or ((not r0_of_3) and m0 < 4)
                            or surv[g].size <= keep
                        ):
                            continue
                        s, wc = surv[g], weights[g, :w_e]
                        if float(np.sum(wc)) <= 0.0:
                            wc = np.ones(w_e, dtype=np.float64)
                        ds = select_v8_search_action(
                            h_lps[g][s], q_acc[g][s, :w_e], wc, self.cfg.tau
                        )
                        surv[g] = np.sort(s[np.argsort(-ds.scores, kind="stable")[:keep]]).astype(
                            np.int32
                        )

        for g in range(n_hard):
            si, ku = int(h_slots[g]), k_used[g]
            wg = weights[g, :ku]
            if ku <= 0 or float(np.sum(wg)) <= 0.0:
                self.telemetry.world_fallback_roots += 1
                continue
            s_fin = eval_surv[g] if self.cfg.adaptive_k else surv[g]
            dec = select_v8_search_action(h_lps[g][s_fin], q_acc[g][s_fin, :ku], wg, self.cfg.tau)
            best_g = int(s_fin[dec.best_m])
            best_slot = int(h_cands[g][best_g])
            if best_slot != int(chosen[si]):
                self.telemetry.search_overrides += 1
            chosen[si] = best_slot
            self.telemetry.ess_ratio_sum += dec.ess_ratio
            self.telemetry.jensen_gap_sum += dec.jensen_gap
            self.telemetry.crn_se_sum += paired_crn_se_vs_prior_np(q_acc[g][:, :ku], best_g, wg)
            self.telemetry.adaptive_k_worlds_used_sum += ku
        return chosen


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
    models = load_tpu_search_models(
        mext=mext,
        cand_ckpt=cfg.cand_ckpt,
        portfolio_paths=portfolio_paths,
        wire_v=wire_v,
        k_worlds=cfg.k_worlds,
        shortlist_m=cfg.shortlist_m,
        oracle_belief=cfg.oracle_belief,
        infonce_ckpt=cfg.infonce_ckpt,
    )
    b2_bias = resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)

    sp_cpp = (
        search_pool
        if search_pool is not None
        else create_belief_search_pool(
            mext,
            cfg.tables_dir,
            batch_size=models.wave_cap,
            num_threads=cfg.num_threads,
            wire_version=wire_v,
            num_slots=4,
        )
    )
    sp_cpp.load_vgrp(str(vgrp_path))
    print(
        f"[search-v8] V_GRP={vgrp_path} portfolio={len(portfolio_paths)} k={cfg.k_worlds} "
        f"M={cfg.shortlist_m} tau={cfg.tau} sh={cfg.seq_halving} ak={cfg.adaptive_k} "
        f"cert={cfg.agari_certified} sqmc0={cfg.sqmc_stage0} ctenp={cfg.constructive_tenpai} "
        f"sb_eta={cfg.safebayes_eta} t_thr={cfg.threat_margin_thr} "
        f"safe_sl={cfg.inject_safe_shortlist} strat_def={cfg.stratify_defensive} "
        f"red5_dom={cfg.collapse_red5_dominated} kl_fl={cfg.prior_kl_floor} b2_bias={b2_bias:.4f}",
        flush=True,
    )

    opp_v72 = load_ckpt_cfg(cfg.opp_ckpt, wire_v) if cfg.ext_opp_type() == "v72" else None
    ext_cfg = build_ext_eval_config(cfg, models.hero_cfg.preset, opp_v72, models.is_cpu)
    pool_obj = (
        eval_pool if eval_pool is not None else create_ext_eval_pool(ext_cfg, is_cpu=models.is_cpu)
    )
    warmup_loaded_tpu_models(models, ext_cfg, cfg)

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
        u4_payoff=np.asarray(payoff_vector("arena"), dtype=np.float32),
        sharding=models.sharding,
        b2_logit_bias=b2_bias,
        infonce_score_fn=models.infonce_jit,
        infonce_params=models.infonce_params,
        infonce_use_physics=models.infonce_use_physics,
        is_cpu=models.is_cpu,
        hero_buckets=ext_cfg.resolve_buckets(cfg.cohort_batch),
        sb_actor_fn=make_sb_actor_wrapper(models),
    )

    xprof_dir = cfg.profile_xprof_dir.strip()
    state = {"tick": 0, "xprof": False, "t0": time.monotonic()}

    def _hero_selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        state["tick"] = int(state["tick"]) + 1
        tick = int(state["tick"])
        if xprof_dir and tick == _XPROF_START_TICK and not state["xprof"]:
            Path(xprof_dir).mkdir(parents=True, exist_ok=True)
            jax.profiler.start_trace(xprof_dir)
            state["xprof"] = True
        chosen = engine.select_cohort_actions(cohort_idx, prep)
        if state["xprof"] and tick == _XPROF_STOP_TICK:
            jax.profiler.stop_trace()
            state["xprof"] = False
        if tick == 1 or (tick % 50) == 0:
            el = max(time.monotonic() - float(state["t0"]), 1.0e-3)
            print_tick_progress(tick, el, engine.telemetry.to_dict())
        return chosen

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
    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build strict zero-bloat CLI parser for Hydra3 v8 God-Equation search."""
    ap = argparse.ArgumentParser(
        description="Hydra3 v8 Clean Minimal God-Equation Full-Kyoku CRN Search Evaluator."
    )
    ap.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--cand-ckpt", required=True)
    ap.add_argument("--rollout-ckpts", default="")
    ap.add_argument("--vgrp-ckpt", default="")
    ap.add_argument("--opp-type", default="mortal0308", choices=_VALID_OPP_TYPES)
    ap.add_argument("--opp-ckpt", required=True)
    ap.add_argument("--opp-fp32", action="store_true")
    ap.add_argument("--wire-version", type=int, default=6, choices=(6, 7))
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--cohort-batch", type=int, default=None)
    ap.add_argument("--seed", type=int, default=91000)
    ap.add_argument("--k-worlds", type=int, default=64)
    ap.add_argument("--shortlist-m", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.025)
    ap.add_argument("--margin-thr", type=float, default=2.0)
    ap.add_argument("--threat-margin-thr", type=float, default=-1.0)
    ap.add_argument("--inject-safe-shortlist", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--stratify-defensive", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument(
        "--collapse-red5-dominated", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument("--prior-kl-floor", type=float, default=0.0)
    ap.add_argument("--min-prior", type=float, default=0.01)
    ap.add_argument("--max-rollout-ply", type=int, default=256)
    ap.add_argument("--seq-halving", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--agari-certified", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sqmc-stage0", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--constructive-tenpai", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--adaptive-k", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--adaptive-alpha", type=float, default=0.05)
    ap.add_argument("--adaptive-k-min", type=int, default=32)
    ap.add_argument("--safebayes-eta", type=float, default=0.0)
    ap.add_argument("--safebayes-eps", type=float, default=1.0e-4)
    ap.add_argument("--safebayes-ess-floor", type=float, default=0.25)
    ap.add_argument("--infonce-ckpt", default="")
    ap.add_argument("--k-prop", type=int, default=192)
    ap.add_argument("--infonce-temp", type=float, default=1.0)
    ap.add_argument("--oracle-belief", action="store_true")
    ap.add_argument("--num-threads", type=int, default=18)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--profile-xprof-dir", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    cfg = V8SearchConfig(**vars(build_arg_parser().parse_args(argv)))
    print_v8_summary(evaluate_search_v8_tpu(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
