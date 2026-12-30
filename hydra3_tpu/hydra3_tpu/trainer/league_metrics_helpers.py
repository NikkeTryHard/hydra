"""League metrics serialization and generation exposure helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import numpy as np

from ..credit_exposure_diag import (
    compute_learner_exposure_ledger,
    theoretical_equal_rate_exposure,
)
from ..tpu_buffers import (
    fast_put_one,
    fast_put_tuple,
)
from .exposure_helpers import _PERM4_24, _ROLL4_IDX
from .init_state import (
    _get_desc_bk_np,
    _get_tok_pad128_u16,
    _part_to_league_step_np,
    _views_to_raw_step_np,
)
from .packets import CohortPacket, PartitionedLeagueStep, RolloutRawStep


def compute_generation_exposure_metrics(
    table_types: np.ndarray,
    active_mask: np.ndarray,
    *,
    table_probs: Sequence[float] | np.ndarray | None = None,
    pg_weights: np.ndarray | None = None,
    reg_weights: np.ndarray | None = None,
    all_seat_rows: bool = True,
) -> dict[str, float]:
    """Compute flat Report #8 §1.4 active-learner exposure telemetry on host NumPy buffers."""
    tt_raw = np.asarray(table_types)
    mask_raw = np.asarray(active_mask, dtype=np.bool_)
    if tt_raw.shape != mask_raw.shape:
        raise ValueError(f"table_types shape {tt_raw.shape} != active_mask shape {mask_raw.shape}")
    tt_1d = tt_raw.reshape(-1)
    mask_1d = mask_raw.reshape(-1)
    if pg_weights is not None:
        pg_raw = np.asarray(pg_weights, dtype=np.float64)
        if pg_raw.shape != tt_raw.shape:
            raise ValueError(f"pg_weights shape {pg_raw.shape} != table_types shape {tt_raw.shape}")
        pg_w_1d: np.ndarray | None = pg_raw.reshape(-1)
    else:
        pg_w_1d = None
    if reg_weights is not None:
        reg_raw = np.asarray(reg_weights, dtype=np.float64)
        if reg_raw.shape != tt_raw.shape:
            raise ValueError(
                f"reg_weights shape {reg_raw.shape} != table_types shape {tt_raw.shape}"
            )
        reg_w_1d: np.ndarray | None = reg_raw.reshape(-1)
    else:
        reg_w_1d = None

    if not bool(np.any(mask_1d)):
        if table_probs is not None:
            theo_solo = float(theoretical_equal_rate_exposure(table_probs)[3])
        elif bool(all_seat_rows) and tt_1d.size > 0:
            if tt_1d.dtype == np.bool_ or not np.issubdtype(tt_1d.dtype, np.integer):
                raise ValueError(f"table_types must be an integer array (not {tt_1d.dtype})")
            emp_p = np.bincount(tt_1d.astype(np.int64, copy=False), minlength=4).astype(
                np.float64
            ) / float(tt_1d.size)
            theo_solo = float(theoretical_equal_rate_exposure(emp_p)[3])
        else:
            theo_solo = 0.0
        return {
            "exp_solo_row_share": 0.0,
            "exp_solo_pg_share": 0.0,
            "exp_solo_reg_share": 0.0,
            "exp_solo_theoretical_share": theo_solo,
            "exp_solo_pg_delta": -theo_solo,
            "exp_max_pg_reg_share_gap": 0.0,
            "exp_4v0_row_share": 0.0,
            "exp_3v1_row_share": 0.0,
            "exp_2v2_row_share": 0.0,
            "exp_1v3_row_share": 0.0,
            "exp_4v0_pg_share": 0.0,
            "exp_3v1_pg_share": 0.0,
            "exp_2v2_pg_share": 0.0,
            "exp_1v3_pg_share": 0.0,
            "exp_4v0_reg_share": 0.0,
            "exp_3v1_reg_share": 0.0,
            "exp_2v2_reg_share": 0.0,
            "exp_1v3_reg_share": 0.0,
            "exp_active_rows_total": 0.0,
        }

    ledger = compute_learner_exposure_ledger(
        tt_1d,
        mask_1d,
        pg_weights=pg_w_1d,
        reg_weights=reg_w_1d,
        num_types=4,
        table_probs=table_probs,
        all_seat_rows=all_seat_rows,
    )
    return {
        "exp_solo_row_share": float(ledger.row_share[3]),
        "exp_solo_pg_share": float(ledger.solo_pg_share),
        "exp_solo_reg_share": float(ledger.reg_share[3]),
        "exp_solo_theoretical_share": float(ledger.theoretical_solo_share),
        "exp_solo_pg_delta": float(ledger.solo_pg_vs_theoretical_delta),
        "exp_max_pg_reg_share_gap": float(ledger.max_pg_reg_share_gap),
        "exp_4v0_row_share": float(ledger.row_share[0]),
        "exp_3v1_row_share": float(ledger.row_share[1]),
        "exp_2v2_row_share": float(ledger.row_share[2]),
        "exp_1v3_row_share": float(ledger.row_share[3]),
        "exp_4v0_pg_share": float(ledger.pg_share[0]),
        "exp_3v1_pg_share": float(ledger.pg_share[1]),
        "exp_2v2_pg_share": float(ledger.pg_share[2]),
        "exp_1v3_pg_share": float(ledger.pg_share[3]),
        "exp_4v0_reg_share": float(ledger.reg_share[0]),
        "exp_3v1_reg_share": float(ledger.reg_share[1]),
        "exp_2v2_reg_share": float(ledger.reg_share[2]),
        "exp_1v3_reg_share": float(ledger.reg_share[3]),
        "exp_active_rows_total": float(np.sum(ledger.active_counts)),
    }


def _sample_league_tables_batch_vec(
    rng: np.random.Generator,
    n_games: int,
    pal: np.ndarray,  # [3] i32
    probs_eff: np.ndarray,  # [4] f64
    mixed_frac: float,
    crn_quad_aligned: bool,
    pal_probs: np.ndarray | None = None,  # [3] f64, defaults to uniform [1/3, 1/3, 1/3]
) -> tuple[np.ndarray, np.ndarray]:
    """Fully vectorized league table assignment generator (exact joint distribution, zero loops)."""
    if n_games <= 0:
        return np.ones((0, 4), dtype=np.bool_), np.full((0, 4), -1, dtype=np.int32)
    use_quad = bool(crn_quad_aligned and (n_games % 4 == 0))
    n_base = (n_games // 4) if use_quad else n_games
    cdf = np.cumsum(probs_eff)
    cdf[-1] = 1.0
    u_type = rng.random(n_base)
    n_opps = np.searchsorted(cdf, u_type, side="right").astype(np.int32)
    np.minimum(n_opps, 3, out=n_opps)

    if pal_probs is None:
        p_norm = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    else:
        p_raw = np.maximum(np.asarray(pal_probs, dtype=np.float64).reshape(-1), 0.0)
        if p_raw.size < 3:
            p_pad = np.zeros(3, dtype=np.float64)
            p_pad[: p_raw.size] = p_raw
            p_raw = p_pad
        else:
            p_raw = p_raw[:3]
        p_sum = float(np.sum(p_raw))
        p_norm = (
            (p_raw / p_sum)
            if p_sum > 0.0
            else np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        )
    p_cdf = np.cumsum(p_norm)
    p_cdf[-1] = 1.0

    perm4 = _PERM4_24[rng.integers(0, 24, size=n_base)]  # [n_base, 4]
    is_mixed = rng.random(n_base) < mixed_frac
    # Heterogeneous tables: i.i.d. Categorical(p_pal) across opponent seats (exact product p_pal^3).
    mix_idx = np.searchsorted(p_cdf, rng.random((n_base, 3)), side="right").astype(np.int32)
    np.minimum(mix_idx, 2, out=mix_idx)
    # Homogeneous 3-clone tables: single style ~ Categorical(p_pal) shared across opponent seats.
    hom_idx = np.searchsorted(p_cdf, rng.random(n_base), side="right").astype(np.int32)
    np.minimum(hom_idx, 2, out=hom_idx)
    styles_mix = pal[mix_idx]  # [n_base, 3]
    styles_hom = pal[hom_idx][:, None]  # [n_base, 1]
    styles3 = np.where(is_mixed[:, None], styles_mix, styles_hom)  # [n_base, 3]

    base_slots = np.full((n_base, 4), -1, dtype=np.int32)
    rows = np.arange(n_base, dtype=np.int32)
    m1 = n_opps >= 1
    if bool(np.any(m1)):
        r1 = rows[m1]
        base_slots[r1, perm4[r1, 0]] = styles3[r1, 0]
        m2 = n_opps >= 2
        if bool(np.any(m2)):
            r2 = rows[m2]
            base_slots[r2, perm4[r2, 1]] = styles3[r2, 1]
            m3 = n_opps >= 3
            if bool(np.any(m3)):
                r3 = rows[m3]
                base_slots[r3, perm4[r3, 2]] = styles3[r3, 2]

    if use_quad:
        seat_opp_slots = base_slots[:, _ROLL4_IDX].reshape(n_games, 4)
    else:
        seat_opp_slots = base_slots
    hero_mask = seat_opp_slots == -1
    return hero_mask, seat_opp_slots


def _put_one(
    arr: Any,
    device: jax.Device | jax.sharding.Sharding,
    *,
    is_cpu: bool | None = None,
) -> jax.Array:
    return fast_put_one(arr, device, is_cpu=is_cpu)


def _put_tuple(
    raw: tuple[Any, ...],
    device: jax.Device | jax.sharding.Sharding,
    *,
    is_cpu: bool | None = None,
) -> tuple[Any, ...]:
    return fast_put_tuple(raw, device, is_cpu=is_cpu)


def _put_packet(
    np_pkt: tuple[np.ndarray, ...], device: jax.Device | jax.sharding.Sharding
) -> CohortPacket:
    """Transfer full CohortPacket to device with ZERO host-side bitcast_convert_type launches."""
    return CohortPacket(*_put_tuple(np_pkt, device))


def _put_raw_step(
    v: dict[str, Any],
    device: jax.Device | jax.sharding.Sharding,
    *,
    dummy_belief_dev: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> RolloutRawStep:
    if dummy_belief_dev is not None:
        raw_base: tuple[np.ndarray, ...] = (
            _get_tok_pad128_u16(v),
            v["priv_extra_u16"],
            v["events_u32"],
            np.asarray(v["event_lens"], dtype=np.int32),
            _get_desc_bk_np(v),
            np.asarray(v["legal_counts"], dtype=np.int32),
            np.asarray(v["actor_seat"], dtype=np.int32),
        )
        if "tok_ext_u16" in v:
            raw_base = raw_base + (v["tok_ext_u16"],)
            if "cand_feat_u16" in v:
                raw_base = raw_base + (v["cand_feat_u16"],)
        d_vals = _put_tuple(raw_base, device)
        return RolloutRawStep(*d_vals[:6], *dummy_belief_dev, d_vals[6], *d_vals[7:])
    return RolloutRawStep(*_put_tuple(_views_to_raw_step_np(v), device))


def _put_part_league_step(
    part: dict[str, Any],
    v: dict[str, Any],
    device: jax.Device | jax.sharding.Sharding,
    *,
    unused_tail_dev: tuple[jax.Array, ...] | None = None,
    dummy_belief_dev: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> PartitionedLeagueStep:
    has_ext_part = ("maj_tok_ext_u16" in part) and ("min_tok_ext_u16" in part)
    has_cf_part = ("maj_cand_feat_u16" in part) and ("min_cand_feat_u16" in part)
    if unused_tail_dev is not None:
        # Wave-8.5 fast path: rollout_step_league_part_compact_fn never reads the 5 unpartitioned
        # training-only fields (priv_extra, b1, b2w, b2d, seat), which are staged directly on host
        # into contiguous [B_micro, ...] groups. Saves 5 H2D transfers/tick (~29% fewer device_puts).
        raw_head: tuple[Any, ...] = (
            part["maj_tok_pad128_u16"],
            part["maj_events_u32"],
            part["maj_event_lens"],
            part["maj_desc_bk"],
            part["maj_legal_counts"],
            part["min_tok_pad128_u16"],
            part["min_events_u32"],
            part["min_event_lens"],
            part["min_desc_bk"],
            part["min_legal_counts"],
            part["inv_slot"],
            part["use_minor_u8"],
        )
        if has_ext_part:
            raw_head = raw_head + (
                part["maj_tok_ext_u16"],
                part["maj_cand_feat_u16"] if has_cf_part else None,
                part["min_tok_ext_u16"],
                part["min_cand_feat_u16"] if has_cf_part else None,
            )
            d_head = _put_tuple(raw_head, device)
            return PartitionedLeagueStep(*d_head[:12], *unused_tail_dev, *d_head[12:])
        return PartitionedLeagueStep(*_put_tuple(raw_head, device), *unused_tail_dev)
    if dummy_belief_dev is not None:
        raw_p: tuple[Any, ...] = (
            part["maj_tok_pad128_u16"],
            part["maj_events_u32"],
            part["maj_event_lens"],
            part["maj_desc_bk"],
            part["maj_legal_counts"],
            part["min_tok_pad128_u16"],
            part["min_events_u32"],
            part["min_event_lens"],
            part["min_desc_bk"],
            part["min_legal_counts"],
            part["inv_slot"],
            part["use_minor_u8"],
            v["priv_extra_u16"],
            np.asarray(v["actor_seat"], dtype=np.int32),
        )
        if has_ext_part:
            raw_p = raw_p + (
                part["maj_tok_ext_u16"],
                part["maj_cand_feat_u16"] if has_cf_part else None,
                part["min_tok_ext_u16"],
                part["min_cand_feat_u16"] if has_cf_part else None,
            )
        d_p = _put_tuple(raw_p, device)
        return PartitionedLeagueStep(*d_p[:13], *dummy_belief_dev, d_p[13], *d_p[14:])
    return PartitionedLeagueStep(*_put_tuple(_part_to_league_step_np(part, v), device))
