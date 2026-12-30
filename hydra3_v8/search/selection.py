"""Root action selection operators and C++ batch-select gating helpers."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from hydra3_v8._runtime import apply_prior_kl_floor_np, weighted_pair_se_np
from hydra3_v8.grpd_sysrs_margin import certify_constant_sum_margin_gate_np
from hydra3_v8.safe_adapt_mp_pikl import select_mp_leakage_pikl_action_np
from hydra3_v8.search.common import (
    V8SearchDecision,
    _sample_categorical_f64,
    _softmax_strict_pos_f64,
    _validate_anti_gridlock_params,
)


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
