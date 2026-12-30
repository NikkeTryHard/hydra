"""2-cohort ping-pong and 1-cohort CRN fork rollout loops."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from ..raw_unpack_split import (
    _prefetch_d2h,
)
from .runtime import ForkRuntime
from .vgrp import apply_vgrp_valuation


def run_two_cohort_forks(
    rt: ForkRuntime,
    *,
    aid_ch: np.ndarray,
    aid_alt: np.ndarray,
    aid_alt2: np.ndarray | None,
    dama_is_k0: np.ndarray,
    dama_is_k1: np.ndarray,
    dama_is_k2: np.ndarray | None,
    root_seat: np.ndarray,
    root_u4_np: np.ndarray | None,
    P0: int,
    P1: int,
    P: int,
    B_f: int,
    use_vgrp_fork: bool,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    Bc = rt.Bc
    k_br = rt.k_br
    use_delta_p = rt.use_delta_p
    use_stop_kyoku = rt.use_stop_kyoku
    n_rem = rt.n_rem
    nl2 = k_br * P0
    nl3 = k_br * P1
    hero_seat_2 = np.zeros((Bc,), dtype=np.int32)
    hero_seat_2[0:nl2:k_br] = root_seat[:P0]
    hero_seat_2[1:nl2:k_br] = root_seat[:P0]
    hero_seat_3 = np.zeros((Bc,), dtype=np.int32)
    hero_seat_3[0:nl3:k_br] = root_seat[P0:]
    hero_seat_3[1:nl3:k_br] = root_seat[P0:]
    dama_lane_2 = np.zeros((Bc,), dtype=np.bool_)
    dama_lane_2[0:nl2:k_br] = dama_is_k0[:P0]
    dama_lane_2[1:nl2:k_br] = dama_is_k1[:P0]
    dama_lane_3 = np.zeros((Bc,), dtype=np.bool_)
    dama_lane_3[0:nl3:k_br] = dama_is_k0[P0:]
    dama_lane_3[1:nl3:k_br] = dama_is_k1[P0:]

    acts0_2 = np.zeros((Bc,), dtype=np.int32)
    acts0_2[0:nl2:k_br] = aid_ch[:P0]
    acts0_2[1:nl2:k_br] = aid_alt[:P0]
    acts0_3 = np.zeros((Bc,), dtype=np.int32)
    acts0_3[0:nl3:k_br] = aid_ch[P0:]
    acts0_3[1:nl3:k_br] = aid_alt[P0:]
    if k_br == 3:
        assert aid_alt2 is not None and dama_is_k2 is not None
        hero_seat_2[2:nl2:3] = root_seat[:P0]
        hero_seat_3[2:nl3:3] = root_seat[P0:]
        dama_lane_2[2:nl2:3] = dama_is_k2[:P0]
        dama_lane_3[2:nl3:3] = dama_is_k2[P0:]
        acts0_2[2:nl2:3] = aid_alt2[:P0]
        acts0_3[2:nl3:3] = aid_alt2[P0:]

    term_done_2 = np.zeros((Bc,), dtype=np.bool_)
    term_done_3 = np.zeros((Bc,), dtype=np.bool_)
    frozen_2 = np.zeros((Bc,), dtype=np.bool_) if use_stop_kyoku else term_done_2
    frozen_3 = np.zeros((Bc,), dtype=np.bool_) if use_stop_kyoku else term_done_3
    term_val_2 = np.zeros((Bc, 4) if use_delta_p else (Bc,), dtype=np.float32)
    term_val_3 = np.zeros((Bc, 4) if use_delta_p else (Bc,), dtype=np.float32)

    # Launch cohort 2 tick 0 BEFORE stepping cohort 3 root action (overlaps cohort 3 step with TPU!)
    rt.step_pool_fork(2, acts0_2)
    rt.record_done(
        rt.fviews(2),
        nl2,
        term_done_2,
        frozen_2,
        term_val_2,
        hero_seat_2,
        dama_lane_2,
        rt.fork_u4_lane_by_c.get(2),
    )
    alive_2 = not bool(np.all(frozen_2[:nl2]))
    pend_2: jax.Array | None = (
        rt.launch_fork_actor_in(rt.prep_fork_actor_in(2, B_f, dama_lane_2, hero_seat_2))
        if (n_rem > 0 and alive_2)
        else None
    )

    rt.step_pool_fork(3, acts0_3)
    rt.record_done(
        rt.fviews(3),
        nl3,
        term_done_3,
        frozen_3,
        term_val_3,
        hero_seat_3,
        dama_lane_3,
        rt.fork_u4_lane_by_c.get(3),
    )
    alive_3 = not bool(np.all(frozen_3[:nl3]))
    in_3: Any = (
        rt.prep_fork_actor_in(3, B_f, dama_lane_3, hero_seat_3) if (n_rem > 0 and alive_3) else None
    )

    bv2_d: jax.Array | None = None
    # 2-Cohort Ping-Pong across all n_rem greedy rollout ticks (100% Genoa || TPU overlap!)
    if n_rem > 0 and (alive_2 or alive_3):
        for step_i in range(n_rem):
            pend_3: jax.Array | None = rt.launch_fork_actor_in(in_3) if in_3 is not None else None
            in_3 = None

            if pend_2 is not None:
                ch2 = np.asarray(pend_2, dtype=np.int32)
                pend_2 = None
                rt.step_fork_cohort(
                    2,
                    ch2,
                    nl2,
                    term_done_2,
                    frozen_2,
                    term_val_2,
                    hero_seat_2,
                    dama_lane_2,
                )
                alive_2 = not bool(np.all(frozen_2[:nl2]))

            if step_i + 1 < n_rem and alive_2:
                pend_2 = rt.launch_fork_actor_in(
                    rt.prep_fork_actor_in(2, B_f, dama_lane_2, hero_seat_2)
                )
            elif bv2_d is None and (not alive_2 or step_i + 1 >= n_rem):
                # Cohort 2 finished all ticks: immediately launch boot_val(2) BEFORE stepping cohort 3!
                rt.pool.encode_priv_only(2)
                bv2_d = rt.trainer._fork_boot_val(
                    rt.privq_boot_inf, *rt.prep_fork_boot(2, B_f, hero_seat_2[:B_f])
                )
                _prefetch_d2h(bv2_d)

            if pend_3 is not None:
                ch3 = np.asarray(pend_3, dtype=np.int32)
                pend_3 = None
                rt.step_fork_cohort(
                    3,
                    ch3,
                    nl3,
                    term_done_3,
                    frozen_3,
                    term_val_3,
                    hero_seat_3,
                    dama_lane_3,
                )
                alive_3 = not bool(np.all(frozen_3[:nl3]))

            if step_i + 1 < n_rem and alive_3:
                in_3 = rt.prep_fork_actor_in(3, B_f, dama_lane_3, hero_seat_3)
            if not (alive_2 or alive_3):
                break

    # Overlapped PrivQ EMA bootstrap across cohorts 2 & 3 (scores all non-terminated lanes!)
    if bv2_d is None:
        rt.pool.encode_priv_only(2)
        bv2_d = rt.trainer._fork_boot_val(
            rt.privq_boot_inf, *rt.prep_fork_boot(2, B_f, hero_seat_2[:B_f])
        )
        _prefetch_d2h(bv2_d)
    rt.pool.encode_priv_only(3)
    bv3_d = rt.trainer._fork_boot_val(
        rt.privq_boot_inf, *rt.prep_fork_boot(3, B_f, hero_seat_3[:B_f])
    )
    _prefetch_d2h(bv3_d)
    bv2 = np.asarray(bv2_d, dtype=np.float32).copy()
    bv3 = np.asarray(bv3_d, dtype=np.float32).copy()

    # Leak-free V_GRP valuation at kyoku-stop boundaries when use_vgrp or vgrp_for_forks is enabled!
    if use_vgrp_fork:
        for _fc, _nl, _td, _frz, _hs, _bv in (
            (2, nl2, term_done_2, frozen_2, hero_seat_2, bv2),
            (3, nl3, term_done_3, frozen_3, hero_seat_3, bv3),
        ):
            apply_vgrp_valuation(
                trainer=rt.trainer,
                views_fn=rt.fviews,
                cohort=_fc,
                n_lanes=_nl,
                term_done_arr=_td,
                frozen_arr=_frz,
                hero_seat=_hs,
                boot_val=_bv,
                u4_lane=rt.fork_u4_lane_by_c.get(_fc),
                use_delta_p=use_delta_p,
            )

    dg_2, dp01_2, dp02_2, dp12_2, dg02_2, dg12_2 = rt.extract_targets(
        term_done_2,
        term_val_2,
        bv2,
        P0,
        root_u4_np[:P0] if root_u4_np is not None else None,
    )
    dg_3, dp01_3, dp02_3, dp12_3, dg02_3, dg12_3 = rt.extract_targets(
        term_done_3,
        term_val_3,
        bv3,
        P1,
        root_u4_np[P0:P] if root_u4_np is not None else None,
    )
    dg_p = np.concatenate([dg_2, dg_3], axis=0)
    dp_01: np.ndarray | None = None
    dp_02: np.ndarray | None = None
    dp_12: np.ndarray | None = None
    dg_02: np.ndarray | None = None
    dg_12: np.ndarray | None = None
    if dp01_2 is not None and dp01_3 is not None:
        dp_01 = np.concatenate([dp01_2, dp01_3], axis=0)
    if dp02_2 is not None and dp02_3 is not None:
        dp_02 = np.concatenate([dp02_2, dp02_3], axis=0)
    if dp12_2 is not None and dp12_3 is not None:
        dp_12 = np.concatenate([dp12_2, dp12_3], axis=0)
    if dg02_2 is not None and dg02_3 is not None:
        dg_02 = np.concatenate([dg02_2, dg02_3], axis=0)
    if dg12_2 is not None and dg12_3 is not None:
        dg_12 = np.concatenate([dg12_2, dg12_3], axis=0)
    return dg_p, dp_01, dp_02, dp_12, dg_02, dg_12


def run_single_cohort_forks(
    rt: ForkRuntime,
    *,
    aid_ch: np.ndarray,
    aid_alt: np.ndarray,
    aid_alt2: np.ndarray | None,
    dama_is_k0: np.ndarray,
    dama_is_k1: np.ndarray,
    dama_is_k2: np.ndarray | None,
    root_seat: np.ndarray,
    root_u4_np: np.ndarray | None,
    P: int,
    use_vgrp_fork: bool,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    Bc = rt.Bc
    k_br = rt.k_br
    use_delta_p = rt.use_delta_p
    use_stop_kyoku = rt.use_stop_kyoku
    n_rem = rt.n_rem
    # 1-Cohort fallback (3-cohort pools / unit tests)
    nl0 = k_br * P
    hero_seat_512 = np.zeros((Bc,), dtype=np.int32)
    hero_seat_512[0:nl0:k_br] = root_seat
    hero_seat_512[1:nl0:k_br] = root_seat
    dama_lane_512 = np.zeros((Bc,), dtype=np.bool_)
    dama_lane_512[0:nl0:k_br] = dama_is_k0
    dama_lane_512[1:nl0:k_br] = dama_is_k1
    acts0 = np.zeros((Bc,), dtype=np.int32)
    acts0[0:nl0:k_br] = aid_ch
    acts0[1:nl0:k_br] = aid_alt
    if k_br == 3:
        assert aid_alt2 is not None and dama_is_k2 is not None
        hero_seat_512[2:nl0:3] = root_seat
        dama_lane_512[2:nl0:3] = dama_is_k2
        acts0[2:nl0:3] = aid_alt2

    term_done_512 = np.zeros((Bc,), dtype=np.bool_)
    frozen_512 = np.zeros((Bc,), dtype=np.bool_) if use_stop_kyoku else term_done_512
    term_val_512 = np.zeros((Bc, 4) if use_delta_p else (Bc,), dtype=np.float32)

    rt.step_pool_fork(2, acts0)
    rt.record_done(
        rt.fviews(2),
        nl0,
        term_done_512,
        frozen_512,
        term_val_512,
        hero_seat_512,
        dama_lane_512,
        rt.fork_u4_lane_by_c.get(2),
    )

    for _ in range(n_rem):
        if bool(np.all(frozen_512[:nl0])):
            break
        ch_d = rt.launch_fork_actor_in(rt.prep_fork_actor_in(2, Bc, dama_lane_512, hero_seat_512))
        ch_local = np.asarray(ch_d, dtype=np.int32)
        rt.step_fork_cohort(
            2,
            ch_local,
            nl0,
            term_done_512,
            frozen_512,
            term_val_512,
            hero_seat_512,
            dama_lane_512,
        )

    rt.pool.encode_priv_only(2)
    bv_d = rt.trainer._fork_boot_val(rt.privq_boot_inf, *rt.prep_fork_boot(2, Bc, hero_seat_512))
    _prefetch_d2h(bv_d)
    boot_v = np.asarray(bv_d, dtype=np.float32).copy()
    if use_vgrp_fork:
        apply_vgrp_valuation(
            trainer=rt.trainer,
            views_fn=rt.fviews,
            cohort=2,
            n_lanes=nl0,
            term_done_arr=term_done_512,
            frozen_arr=frozen_512,
            hero_seat=hero_seat_512,
            boot_val=boot_v,
            u4_lane=rt.fork_u4_lane_by_c.get(2),
            use_delta_p=use_delta_p,
        )
    dg_p, dp_01, dp_02, dp_12, dg_02, dg_12 = rt.extract_targets(
        term_done_512, term_val_512, boot_v, P, root_u4_np
    )
    return dg_p, dp_01, dp_02, dp_12, dg_02, dg_12
