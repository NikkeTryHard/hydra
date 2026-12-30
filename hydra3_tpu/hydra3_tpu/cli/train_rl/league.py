"""PFSP league pool, style4 extraction, and eviction helpers for v7.2 RL training."""

from __future__ import annotations

import contextlib
import inspect
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from hydra3_tpu.safetensors_io import load_safetensors_metadata


def _pool_cls_supports_kwarg(pool_cls: Any, attr_name: str, kwarg_name: str) -> bool:
    """Detect nanobind / Python MahCuTpuPool constructor kwarg support safely."""
    if hasattr(pool_cls, attr_name):
        return True
    init_fn = getattr(pool_cls, "__init__", None)
    if init_fn is not None:
        if kwarg_name in (getattr(init_fn, "__doc__", "") or ""):
            return True
        try:
            params = inspect.signature(init_fn).parameters
            if kwarg_name in params:
                return True
        except (TypeError, ValueError):
            pass
    return False


def create_mahcu_tpu_pool(
    pool_cls: Any,
    tables_dir: str,
    batch_per_cohort: int,
    num_cohorts: int,
    cpu_threads: int,
    seed: int,
    rank: int,
    tc_mult: int,
    *,
    privq_factorization_a: bool = False,
    crn_group: int = 1,
    fork_per_seat_draw_queues: bool = True,
    enable_aivat_vr2: bool = False,
    wire_version: int = 6,
    packed_tok_pub: bool = False,
) -> Any:
    """Construct `MahCuTpuPool` with graceful backward compat for older `.so` when VR-2/v7.3/packed is off."""
    supports_aivat = _pool_cls_supports_kwarg(pool_cls, "enable_aivat_vr2", "enable_aivat_vr2")
    supports_psq = _pool_cls_supports_kwarg(
        pool_cls, "fork_per_seat_draw_queues", "fork_per_seat_draw_queues"
    )
    supports_wv = _pool_cls_supports_kwarg(pool_cls, "wire_version", "wire_version")
    supports_ptok = _pool_cls_supports_kwarg(pool_cls, "packed_tok_pub", "packed_tok_pub")
    wv_i = int(wire_version)
    if enable_aivat_vr2 and (not supports_aivat):
        raise RuntimeError(
            "aivat_in_rl=True requires a _mahcu_tpu_ext build supporting enable_aivat_vr2; "
            "rebuild hydra3_tpu/cpp before running with --aivat-in-rl."
        )
    if wv_i >= 7 and (not supports_wv):
        raise RuntimeError(
            f"wire_version={wv_i} requires a _mahcu_tpu_ext build supporting wire_version; "
            "rebuild hydra3_tpu/cpp before running with --wire-version 7."
        )
    if packed_tok_pub and (not supports_ptok):
        raise RuntimeError(
            "packed_tok_pub=True requires a _mahcu_tpu_ext build supporting packed_tok_pub; "
            "rebuild hydra3_tpu/cpp before running with --packed-tok-pub."
        )
    kwargs: dict[str, Any] = {
        "privq_factorization_a": bool(privq_factorization_a),
        "crn_group": int(crn_group),
    }
    if supports_psq:
        kwargs["fork_per_seat_draw_queues"] = bool(fork_per_seat_draw_queues)
    if supports_aivat:
        kwargs["enable_aivat_vr2"] = bool(enable_aivat_vr2)
    if supports_wv:
        kwargs["wire_version"] = wv_i
    if packed_tok_pub:
        kwargs["packed_tok_pub"] = True
    return pool_cls(
        tables_dir,
        batch_per_cohort,
        num_cohorts,
        cpu_threads,
        seed,
        rank,
        tc_mult,
        **kwargs,
    )


def _normalize_pfsp_tier(scores: np.ndarray, mass: float, min_slot_weight: float) -> np.ndarray:
    """Normalize positive tier scores to exact `mass` while enforcing a per-slot floor.

    If all slots in the tier are zeroed (`sum(scores) <= 1e-12`), returns all-zero weights
    so callers route that mass back to Live Self-Play instead of reverting to 1/m uniform.
    """
    m = int(scores.size)
    if m <= 0 or mass <= 0.0:
        return np.zeros((max(0, m),), dtype=np.float64)
    s_pos = np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
    s_sum = float(np.sum(s_pos))
    if s_sum <= 1.0e-12:
        return np.zeros((m,), dtype=np.float64)
    active = s_pos > 0.0
    n_act = int(np.count_nonzero(active))
    floor_each = min(max(0.0, float(min_slot_weight)), float(mass) / float(n_act))
    rem_mass = max(0.0, float(mass) - float(n_act) * floor_each)
    probs = s_pos / s_sum
    return np.where(active, floor_each + rem_mass * probs, 0.0)


_DEFAULT_STYLE4: tuple[float, float, float, float] = (0.25, 0.20, 0.02, 0.13)
_STYLE4_SCALES: tuple[float, float, float, float] = (0.10, 0.08, 0.05, 0.04)
_STYLE4_VERSION: str = "hero_1p_v2"


def _sanitize_style4(
    vals: list[float] | tuple[float, ...],
    *,
    style4_version: str = "",
) -> list[float]:
    """Sanitize a 4D style vector into canonical 1-player per-kyoku Hero rates (Algo-BUG-1).

    Canonical units: `[hero_call_rate, hero_riichi_rate, hero_dama_win_share, hero_dealin_per_kyoku]`.
    Legacy `v1` metadata/resume vectors that mixed per-opp `riichi_rate` (`> 0.55`) or 4-player
    table `dealin_per_kyoku` (`> 0.30`) are converted/sanitized so anchors and dynamic snapshots
    always occupy the same unit space.
    """
    if len(vals) != 4:
        return list(_DEFAULT_STYLE4)
    out = [
        float(v) if (isinstance(v, (int, float)) and np.isfinite(float(v))) else _DEFAULT_STYLE4[i]
        for i, v in enumerate(vals)
    ]
    if style4_version != _STYLE4_VERSION:
        # Detect legacy per-opp call/riichi (e.g. [0.125, 0.900, 0.02, 0.511]) vs 1-player rates.
        if out[1] > 0.55:
            out[0] = _DEFAULT_STYLE4[0]
            out[1] = _DEFAULT_STYLE4[1]
        if out[3] > 0.30:
            out[3] = out[3] * 0.25
    return [min(1.0, max(0.0, float(v))) for v in out]


def _extract_style4_from_metrics(m: dict[str, Any]) -> list[float]:
    """Extract unified 1-player per-kyoku Hero 4D style vector from generation metrics (Algo-BUG-1).

    Order: `[hero_call_rate, hero_riichi_rate, hero_dama_win_share, hero_dealin_per_kyoku]`.
    Never mixes per-opp call/riichi rates or unscaled 4-player table Ron rates.
    """
    if "hero_call_rate" in m and np.isfinite(float(m["hero_call_rate"])):
        h_call = float(m["hero_call_rate"])
    else:
        raw_r = float(m.get("riichi_rate", 0.0))
        h_call = (
            float(m["call_rate"])
            if ("call_rate" in m and np.isfinite(float(m["call_rate"])) and raw_r <= 0.55)
            else _DEFAULT_STYLE4[0]
        )

    if "hero_riichi_rate" in m and np.isfinite(float(m["hero_riichi_rate"])):
        h_rii = float(m["hero_riichi_rate"])
    else:
        raw_r = float(m.get("riichi_rate", -1.0))
        h_rii = raw_r if (0.0 <= raw_r <= 0.55 and np.isfinite(raw_r)) else _DEFAULT_STYLE4[1]

    h_dama = _DEFAULT_STYLE4[2]
    for k_dama in ("hero_dama_win_share", "dama_win_share", "dama_rate", "dama_win_rate"):
        if k_dama in m and np.isfinite(float(m[k_dama])):
            h_dama = float(m[k_dama])
            break

    if "hero_dealin_per_kyoku" in m and np.isfinite(float(m["hero_dealin_per_kyoku"])):
        h_dealin = float(m["hero_dealin_per_kyoku"])
    elif "table_ron_per_kyoku" in m and np.isfinite(float(m["table_ron_per_kyoku"])):
        h_dealin = float(m["table_ron_per_kyoku"]) * 0.25
    elif "dealin_per_kyoku" in m and np.isfinite(float(m["dealin_per_kyoku"])):
        raw_dl = float(m["dealin_per_kyoku"])
        h_dealin = (raw_dl * 0.25) if raw_dl > 0.30 else raw_dl
    elif "dealin_rate" in m and np.isfinite(float(m["dealin_rate"])):
        raw_dl = float(m["dealin_rate"])
        h_dealin = (raw_dl * 0.25) if raw_dl > 0.30 else raw_dl
    else:
        h_dealin = _DEFAULT_STYLE4[3]

    return _sanitize_style4([h_call, h_rii, h_dama, h_dealin], style4_version=_STYLE4_VERSION)


def _extract_style4_from_metadata(path: str | Path | None) -> list[float]:
    """Extract & sanitize 1-player Hero 4D style vector from checkpoint metadata (Algo-BUG-1)."""
    if not path:
        return list(_DEFAULT_STYLE4)
    p = Path(path)
    if not p.is_file():
        return list(_DEFAULT_STYLE4)
    try:
        meta = load_safetensors_metadata(p)
    except (OSError, ValueError, RuntimeError):
        return list(_DEFAULT_STYLE4)
    s4_ver = str(meta.get("style4_version", "") or "").strip()
    raw_s4 = str(meta.get("style4", "") or "").strip()
    if raw_s4:
        try:
            parsed = json.loads(raw_s4) if raw_s4.startswith("[") else raw_s4.split(",")
            vals = [float(x) for x in parsed]
            if len(vals) == 4 and all(np.isfinite(vals)):
                return _sanitize_style4(vals, style4_version=s4_ver)
        except (ValueError, TypeError):
            pass
    keys = (
        ("hero_call_rate", "style_call", "call_rate"),
        ("hero_riichi_rate", "style_riichi", "riichi_rate"),
        ("hero_dama_win_share", "dama_win_share", "dama_rate", "dama_per_kyoku", "style_dama"),
        ("hero_dealin_per_kyoku", "style_dealin", "dealin_per_kyoku", "dealin_rate"),
    )
    out = list(_DEFAULT_STYLE4)
    for idx, cands in enumerate(keys):
        for k in cands:
            if k in meta:
                with contextlib.suppress(ValueError, TypeError):
                    v = float(meta[k])
                    if np.isfinite(v):
                        out[idx] = v
                        break
    return _sanitize_style4(out, style4_version=s4_ver)


def _select_4d_style_evict_idx(slot_style4: list[list[float]], n_pinned_anchors: int) -> int:
    """Pick dynamic slot in `range(n_pinned_anchors, n - 1)` with smallest NN standardized 4D dist.

    Computes standardized Euclidean distance with scales `(0.10, 0.08, 0.05, 0.04)` across ALL
    slots `0..n-1` (`j != i`), tie-breaking to the oldest slot and falling back cleanly to FIFO
    `n_pinned_anchors` when styles are missing or uninitialized.
    """
    n = len(slot_style4)
    start_i = max(0, int(n_pinned_anchors))
    if n <= start_i + 1:
        return min(start_i, max(0, n - 1))
    try:
        arr = np.asarray(slot_style4, dtype=np.float64)
    except (TypeError, ValueError):
        return start_i
    if arr.ndim != 2 or arr.shape != (n, 4) or (not bool(np.all(np.isfinite(arr)))):
        return start_i
    scales = np.asarray(_STYLE4_SCALES, dtype=np.float64)
    z = arr / scales[None, :]
    best_idx = start_i
    best_dist = float("inf")
    for i in range(start_i, n - 1):
        diff = z - z[i : i + 1]
        dists = np.sqrt(np.sum(diff * diff, axis=-1))
        dists[i] = float("inf")
        nn_d = float(np.min(dists))
        if nn_d < best_dist - 1.0e-12:
            best_dist = nn_d
            best_idx = i
    return best_idx


def _is_league_mature(
    *,
    from_scratch: bool,
    has_external_anchor: bool,
    gen: int,
    league_min_gen: int,
    metrics: Mapping[str, Any],
) -> bool:
    """Gate self-play league snapshot admission on maturity & non-degenerate play style (P0-5 L1)."""
    if (not from_scratch) or has_external_anchor:
        return True
    if int(gen) < int(league_min_gen):
        return False
    win_take = float(metrics.get("win_take_ratio", 0.0))
    hero_call_cur = float(metrics.get("hero_call_rate", 1.0))
    hero_riichi_cur = float(metrics.get("hero_riichi_rate", 0.0))
    return (win_take >= 0.85) and (hero_call_cur <= 0.55) and (hero_riichi_cur >= 0.15)


def _select_league_evict_idx(
    slot_pl_sum: Sequence[float],
    slot_eff_n: Sequence[float],
    slot_style4: list[list[float]],
    n_pinned_anchors: int,
    *,
    eb_prior_n: float = 50.0,
    dom_min_eff_n: float = 40.0,
    dom_pl_thr: float = 15.0,
) -> int:
    """Dominance-first league eviction (P0-5 L2): evict highest `pl_hat > +15` (`eff_n >= 40`) before 4D style."""
    n = min(len(slot_pl_sum), len(slot_eff_n), len(slot_style4))
    start_i = max(0, int(n_pinned_anchors))
    if n <= start_i + 1:
        return min(start_i, max(0, n - 1))
    prior_n = max(float(eb_prior_n), 1.0e-6)
    best_dom_idx = -1
    best_dom_pl = float("-inf")
    for i in range(start_i, n - 1):
        en = float(slot_eff_n[i])
        pl_hat = float(slot_pl_sum[i]) / (en + prior_n)
        if (
            en >= float(dom_min_eff_n)
            and pl_hat > float(dom_pl_thr)
            and pl_hat > best_dom_pl + 1.0e-12
        ):
            best_dom_pl = pl_hat
            best_dom_idx = i
    if best_dom_idx >= 0:
        return best_dom_idx
    return _select_4d_style_evict_idx(slot_style4, start_i)


def _find_proactive_purge_idx(
    slot_pl_sum: Sequence[float],
    slot_eff_n: Sequence[float],
    n_pinned_anchors: int,
    *,
    eb_prior_n: float = 50.0,
    purge_min_eff_n: float = 80.0,
    purge_pl_thr: float = 25.0,
) -> int | None:
    """Return highest-`pl_hat` dominated dynamic slot (`eff_n >= 80 & pl_hat > +25`) to purge (P0-5 L2)."""
    n = min(len(slot_pl_sum), len(slot_eff_n))
    start_i = max(0, int(n_pinned_anchors))
    if n <= max(1, start_i):
        return None
    prior_n = max(float(eb_prior_n), 1.0e-6)
    best_idx: int | None = None
    best_pl = float("-inf")
    for i in range(start_i, n):
        en = float(slot_eff_n[i])
        pl_hat = float(slot_pl_sum[i]) / (en + prior_n)
        if (
            en >= float(purge_min_eff_n)
            and pl_hat > float(purge_pl_thr)
            and pl_hat > best_pl + 1.0e-12
        ):
            best_pl = pl_hat
            best_idx = i
    return best_idx


def _update_league_slot_stats(
    slot_pl_sum: list[float],
    slot_eff_n: list[float],
    slot_games: list[float] | list[int],
    last_stats: dict[int, tuple[float, float]] | dict[int, tuple[float, int]],
    *,
    max_eff_n: float = 600.0,
) -> None:
    """Accumulate per-gen online 1v3-equiv PL120 stats with float per-seat `w_seat` weights & cap."""
    n_slots = len(slot_pl_sum)
    cap_n = float(max_eff_n)
    for s_id, (pl_sum_g, cnt_g) in last_stats.items():
        cnt_f = float(cnt_g)
        if 0 <= s_id < n_slots and cnt_f > 0.0:
            new_sum = float(slot_pl_sum[s_id]) + float(pl_sum_g)
            new_eff = float(slot_eff_n[s_id]) + cnt_f
            if cap_n > 0.0 and new_eff > cap_n:
                scale = cap_n / new_eff
                new_sum *= scale
                new_eff = cap_n
            slot_pl_sum[s_id] = new_sum
            slot_eff_n[s_id] = new_eff
            cast(list[float], slot_games)[s_id] = float(slot_games[s_id]) + cnt_f


def _evict_league_slot_stats(
    slot_pl_sum: list[float],
    slot_eff_n: list[float],
    slot_games: list[float] | list[int],
    evict_idx: int,
    slot_target_g: list[float] | None = None,
    slot_style4: list[list[float]] | None = None,
) -> None:
    """Keep per-slot PFSP, target-game deficit, and 4D style arrays aligned with `league_pool.pop`."""
    ei = int(evict_idx)
    if 0 <= ei < len(slot_pl_sum):
        slot_pl_sum.pop(ei)
    if 0 <= ei < len(slot_eff_n):
        slot_eff_n.pop(ei)
    if 0 <= ei < len(slot_games):
        slot_games.pop(ei)
    if slot_target_g is not None and 0 <= ei < len(slot_target_g):
        slot_target_g.pop(ei)
    if slot_style4 is not None and 0 <= ei < len(slot_style4):
        slot_style4.pop(ei)


def _compute_pfsp_weights(
    n_pool: int,
    anchor_weight: float = 0.35,
    *,
    has_anchor: bool = True,
    n_anchors: int = 1,
    slot_pl_sum: list[float] | np.ndarray | None = None,
    slot_games: list[int] | list[float] | np.ndarray | None = None,
    mode: str = "static",
    eb_prior_n: float = 50.0,
    pl_scale: float = 5.5,
    pfsp_power: float = 3.0,
    c_ucb: float = 0.25,
    lam_shor: float = 0.75,
    min_slot_weight: float | None = None,
    min_anchor_weight: float = 0.04,
    min_dynamic_weight: float = 0.0,
    anchor_relax_pl: float = 25.0,
    anchor_relax_span: float = 25.0,
    anchor_weight_floor: float = 0.40,
) -> np.ndarray:
    """Calibrated SHOR-PSRO / AlphaStar PFSP weights (adaptive hard-first + dom_gate + UCB or static)."""
    if n_pool <= 0:
        return np.zeros((0,), dtype=np.float64)
    k_anc = min(n_pool, max(0, int(n_anchors))) if has_anchor else 0

    if str(mode).strip().lower() == "adaptive":
        sums = np.zeros((n_pool,), dtype=np.float64)
        eff_n = np.zeros((n_pool,), dtype=np.float64)
        if slot_pl_sum is not None:
            s_arr = np.asarray(slot_pl_sum, dtype=np.float64).reshape(-1)
            take = min(n_pool, int(s_arr.size))
            if take > 0:
                sums[:take] = s_arr[:take]
        if slot_games is not None:
            g_arr = np.maximum(np.asarray(slot_games, dtype=np.float64).reshape(-1), 0.0)
            take = min(n_pool, int(g_arr.size))
            if take > 0:
                eff_n[:take] = g_arr[:take]

        prior_n = max(float(eb_prior_n), 1.0e-6)
        pl_hat = sums / (eff_n + prior_n)
        z = np.clip(pl_hat / max(float(pl_scale), 1.0e-6), -30.0, 30.0)
        p_win = 1.0 / (1.0 + np.exp(-z))
        f_hard = (1.0 - p_win) ** float(pfsp_power)
        dom_gate = np.where(
            eff_n >= 40.0,
            np.exp(-np.maximum(0.0, pl_hat - 15.0) / 5.0),
            1.0,
        )
        dom_gate = np.where((eff_n >= 60.0) & (pl_hat > 25.0), 0.0, dom_gate)
        if k_anc > 0:
            dom_gate[:k_anc] = np.maximum(dom_gate[:k_anc], 0.05)
        f_hard_gated = f_hard * dom_gate
        f_mean = max(float(np.mean(f_hard_gated)), 1.0e-9)
        total_eff_n = float(np.sum(eff_n))
        ucb = float(c_ucb) * np.sqrt(np.log(total_eff_n + 2.0) / (eff_n + 10.0))
        lam = min(1.0, max(0.0, float(lam_shor)))
        scores = lam * (f_hard_gated / f_mean) + (1.0 - lam) * dom_gate * (1.0 + ucb)

        if min_slot_weight is not None:
            floor_anc = max(0.0, float(min_slot_weight))
            floor_dyn = max(0.0, float(min_slot_weight))
        else:
            floor_anc = max(0.0, float(min_anchor_weight))
            floor_dyn = max(0.0, float(min_dynamic_weight))

        if k_anc <= 0:
            w = _normalize_pfsp_tier(scores, 1.0, min(floor_dyn, 1.0 / float(n_pool)))
        elif k_anc >= n_pool:
            w = _normalize_pfsp_tier(scores, 1.0, min(floor_anc, 1.0 / float(n_pool)))
        else:
            aw_base = max(0.0, min(1.0, float(anchor_weight)))
            min_anc_pl = float(np.min(pl_hat[:k_anc]))
            aw = aw_base
            if (min_anc_pl > float(anchor_relax_pl)) and (aw_base > float(anchor_weight_floor)):
                frac = min(
                    1.0,
                    (min_anc_pl - float(anchor_relax_pl)) / max(float(anchor_relax_span), 1.0e-6),
                )
                aw = aw_base - frac * (aw_base - float(anchor_weight_floor))
            w = np.zeros((n_pool,), dtype=np.float64)
            w[:k_anc] = _normalize_pfsp_tier(scores[:k_anc], aw, floor_anc)
            w[k_anc:] = _normalize_pfsp_tier(scores[k_anc:], 1.0 - aw, floor_dyn)
        return w

    if n_pool <= 1:
        return np.ones((1,), dtype=np.float64)

    if k_anc <= 0:
        # From-scratch dynamic self-play pool: NEVER pin index 0 forever at 35%!
        idx = np.arange(n_pool, dtype=np.float64)
        sub = 0.5 + 0.5 * (idx / float(max(1, n_pool - 1)))
        return sub / float(np.sum(sub))
    if k_anc >= n_pool:
        return np.full((n_pool,), 1.0 / float(n_pool), dtype=np.float64)
    w = np.zeros((n_pool,), dtype=np.float64)
    aw = max(0.0, min(1.0, float(anchor_weight)))
    w[:k_anc] = aw / float(k_anc)
    rem = 1.0 - aw
    n_snaps = n_pool - k_anc
    idx = np.arange(1, n_snaps + 1, dtype=np.float64)
    sub = 0.5 + 0.5 * (idx / float(max(1, n_snaps)))
    w[k_anc:] = rem * (sub / float(np.sum(sub)))
    return w
