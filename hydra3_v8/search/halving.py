"""Sequential/adaptive halving stage planning, batch packing, and config-key helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    apply_prior_kl_floor_np,
    paired_crn_se_vs_prior_np,
    parse_dep_phys_gamma,
)
from hydra3_v8.joint_dfa_proposal import resolve_proposal_mode, resolve_resampler
from hydra3_v8.search.common import V8SearchConfig, V8SearchDecision
from hydra3_v8.search.selection import select_v8_search_action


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
