"""Typed runtime state shared by H2H evaluation setup and step execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .weight_pack import _supports_compute_aivat, _supports_skip_compact


@dataclass
class H2hEvalRuntime:
    """Typed runtime state built once per H2H evaluation and reused across steps."""

    seat_rot: np.ndarray
    jobs: list[tuple[int, int]]
    cohorts: list[int | None]
    n_slots: int
    _get_views: Any
    use_skip_compact: bool
    step_extra_kw: dict[str, Any]
    hero_calls_dir: list[int]
    hero_call_opps_dir: list[int]
    hero_riichis_dir: list[int]
    hero_riichi_opps_dir: list[int]
    hero_wins_dir: list[int]
    hero_win_opps_dir: list[int]
    hero_fuuro_kyokus_dir: list[int]
    hero_seat_kyokus_dir: list[int]
    total_kyokus: int
    full_part_steps: int
    tail_compact_steps: int
    tail_overflow_steps: int
    slot_acts: list[np.ndarray]
    slot_n_alive: list[int]
    slot_meta_full: list[np.ndarray]
    max_ev_eval: int
    slot_tail_tok: list[np.ndarray]
    slot_tail_ev: list[np.ndarray]
    slot_tail_desc: list[np.ndarray]
    slot_tail_meta: list[np.ndarray]
    f_o_maj_lc: int
    f_o_min_el: int
    f_o_min_lc: int
    f_o_inv: int
    f_o_use: int
    t_o_maj_lc: int
    t_o_min_el: int
    t_o_min_lc: int
    t_o_inv: int
    t_o_use: int


def _build_step_runtime(
    pool: Any,
    actor_cfg: Any,
    dims: tuple[int, int, int, int, int, int],
    host_flags: tuple[bool, bool, bool],
    activation: tuple[bool, int, int | None, int],
) -> H2hEvalRuntime:
    B, B_maj, B_min, B_tail, B_tail_maj, B_tail_min = dims
    has_flat_eval, has_host_part, use_tail_compact = host_flags
    enable_aivat, cohort, cohort2, n_waves = activation
    seat_rot = np.arange(B, dtype=np.int32) & 3  # game 4*q+k has hero (1v3) or opp (3v1) at seat k
    jobs: list[tuple[int, int]] = [(direction, w) for direction in (0, 1) for w in range(n_waves)]

    if cohort2 is None and int(getattr(pool, "num_cohorts", cohort + 1)) > cohort + 1:
        cohort2 = cohort + 1
    use_pingpong = (cohort2 is not None) and (cohort2 != cohort) and (len(jobs) >= 2)
    cohorts = [cohort, cohort2] if use_pingpong else [cohort]
    n_slots = len(cohorts)

    # Native C++ MahCuTpuPool slabs are fixed-address for the pool lifetime; caching views
    # avoids ~4,000 nanobind 30-ndarray dict reconstructions per eval!
    is_native_pool = type(pool).__module__ == "_mahcu_tpu_ext"
    cached_views: dict[int, dict[str, Any]] = (
        {c: pool.views(c) for c in cohorts} if is_native_pool else {}
    )

    def _get_views(c: int) -> dict[str, Any]:
        return cached_views[c] if is_native_pool else pool.views(c)

    sample_v0 = _get_views(cohorts[0])
    use_skip_compact = _supports_skip_compact(pool) and ("desc_bk" in sample_v0)
    use_compute_aivat_kw = _supports_compute_aivat(pool)
    step_extra_kw: dict[str, Any] = {}
    if use_skip_compact:
        step_extra_kw["skip_compact"] = True
    if use_compute_aivat_kw:
        step_extra_kw["compute_aivat"] = bool(enable_aivat)

    hero_calls_dir = [0, 0]
    hero_call_opps_dir = [0, 0]
    hero_riichis_dir = [0, 0]
    hero_riichi_opps_dir = [0, 0]
    hero_wins_dir = [0, 0]
    hero_win_opps_dir = [0, 0]
    hero_fuuro_kyokus_dir = [0, 0]
    hero_seat_kyokus_dir = [0, 0]
    total_kyokus = 0
    full_part_steps = 0
    tail_compact_steps = 0
    tail_overflow_steps = 0
    # Pre-allocated per-slot host staging buffers (zero per-step allocations!)
    slot_acts: list[np.ndarray] = [np.zeros((B,), dtype=np.int32) for _ in range(n_slots)]
    slot_n_alive: list[int] = [B] * n_slots
    slot_meta_full: list[np.ndarray] = (
        [np.empty((2 * B_maj + 2 * B_min + 2 * B,), dtype=np.int32) for _ in range(n_slots)]
        if (has_host_part and not has_flat_eval)
        else []
    )
    max_ev_eval = actor_cfg.max_events
    if use_tail_compact and not has_flat_eval:
        bt_tot = B_tail_maj + B_tail_min
        slot_tail_tok = [np.zeros((bt_tot, 39, 128), dtype=np.uint16) for _ in range(n_slots)]
        slot_tail_ev = [np.zeros((bt_tot, max_ev_eval), dtype=np.uint32) for _ in range(n_slots)]
        slot_tail_desc = [np.zeros((bt_tot, 32, 16), dtype=np.int8) for _ in range(n_slots)]
        slot_tail_meta = [
            np.zeros((2 * B_tail_maj + 2 * B_tail_min + 2 * B_tail,), dtype=np.int32)
            for _ in range(n_slots)
        ]
    else:
        slot_tail_tok = []
        slot_tail_ev = []
        slot_tail_desc = []
        slot_tail_meta = []

    f_o_maj_lc = B_maj
    f_o_min_el = 2 * B_maj
    f_o_min_lc = 2 * B_maj + B_min
    f_o_inv = 2 * B_maj + 2 * B_min
    f_o_use = f_o_inv + B

    t_o_maj_lc = B_tail_maj
    t_o_min_el = 2 * B_tail_maj
    t_o_min_lc = 2 * B_tail_maj + B_tail_min
    t_o_inv = 2 * B_tail_maj + 2 * B_tail_min
    t_o_use = t_o_inv + B_tail
    return H2hEvalRuntime(
        seat_rot=seat_rot,
        jobs=jobs,
        cohorts=cohorts,
        n_slots=n_slots,
        _get_views=_get_views,
        use_skip_compact=use_skip_compact,
        step_extra_kw=step_extra_kw,
        hero_calls_dir=hero_calls_dir,
        hero_call_opps_dir=hero_call_opps_dir,
        hero_riichis_dir=hero_riichis_dir,
        hero_riichi_opps_dir=hero_riichi_opps_dir,
        hero_wins_dir=hero_wins_dir,
        hero_win_opps_dir=hero_win_opps_dir,
        hero_fuuro_kyokus_dir=hero_fuuro_kyokus_dir,
        hero_seat_kyokus_dir=hero_seat_kyokus_dir,
        total_kyokus=total_kyokus,
        full_part_steps=full_part_steps,
        tail_compact_steps=tail_compact_steps,
        tail_overflow_steps=tail_overflow_steps,
        slot_acts=slot_acts,
        slot_n_alive=slot_n_alive,
        slot_meta_full=slot_meta_full,
        max_ev_eval=max_ev_eval,
        slot_tail_tok=slot_tail_tok,
        slot_tail_ev=slot_tail_ev,
        slot_tail_desc=slot_tail_desc,
        slot_tail_meta=slot_tail_meta,
        f_o_maj_lc=f_o_maj_lc,
        f_o_min_el=f_o_min_el,
        f_o_min_lc=f_o_min_lc,
        f_o_inv=f_o_inv,
        f_o_use=f_o_use,
        t_o_maj_lc=t_o_maj_lc,
        t_o_min_el=t_o_min_el,
        t_o_min_lc=t_o_min_lc,
        t_o_inv=t_o_inv,
        t_o_use=t_o_use,
    )
