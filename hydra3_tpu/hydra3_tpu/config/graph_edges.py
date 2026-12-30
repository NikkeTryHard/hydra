from __future__ import annotations

import numpy as np

from .constants import K_SUBS_PER_BLK, MAX_ATTNRES_SOURCES
from .wire_layout import SEQ_LEN


def build_edge_type_39x39() -> np.ndarray:
    """Exact replica of hydra3::kernels::v8::detail::graph_edge_type_39x39.

    Verified symmetric edge counts (sum = 1521):
    [39, 48, 42, 36, 90, 54, 96, 12, 12, 6, 108, 68, 204, 68, 12, 626].
    """
    edge = np.empty((SEQ_LEN, SEQ_LEN), dtype=np.int32)
    for i in range(SEQ_LEN):
        for j in range(SEQ_LEN):
            if i == j:
                e = 0
            else:
                i_tile = i < 34
                j_tile = j < 34
                if i_tile != j_tile:
                    other = j if i_tile else i
                    if other == 34:
                        e = 11
                    elif other <= 37:
                        e = 12
                    else:
                        e = 13
                elif not i_tile:
                    e = 14 if (i <= 37 and j <= 37) else 15
                else:
                    i_suited = i < 27
                    j_suited = j < 27
                    if i_suited and j_suited:
                        si, sj = i // 9, j // 9
                        ri, rj = i - si * 9, j - sj * 9
                        dr = abs(ri - rj)
                        if si == sj:
                            e = 1 if dr == 1 else (2 if dr == 2 else (3 if dr == 3 else 4))
                        else:
                            if dr == 0:
                                e = 5
                            elif dr == 1:
                                e = 6
                            elif (ri in (0, 8)) and (rj in (0, 8)):
                                e = 7
                            else:
                                e = 15
                    elif (not i_suited) and (not j_suited):
                        i_wind = i <= 30
                        j_wind = j <= 30
                        if i_wind and j_wind:
                            e = 8
                        elif (not i_wind) and (not j_wind):
                            e = 9
                        else:
                            e = 10
                    else:
                        suited = i if i_suited else j
                        rank = suited % 9
                        e = 10 if (rank in (0, 8)) else 15
            edge[i, j] = e
    return edge


def build_edge_type_39x39_directed() -> np.ndarray:
    """Build exact 24-type directed, S_3 suit-equivariant 39x39 Mahjong graph edge matrix."""
    edge = np.empty((SEQ_LEN, SEQ_LEN), dtype=np.int32)
    for i in range(SEQ_LEN):
        for j in range(SEQ_LEN):
            if i == j:
                e = 0
            elif i < 27 and j < 27:
                si, ri = divmod(i, 9)
                sj, rj = divmod(j, 9)
                if si == sj:
                    diff = rj - ri
                    if diff == 1:
                        e = 1
                    elif diff == -1:
                        e = 2
                    elif diff == 2:
                        e = 3
                    elif diff == -2:
                        e = 4
                    elif abs(diff) == 3:
                        e = 5
                    else:
                        e = 6
                else:
                    if ri == rj:
                        e = 7
                    elif abs(ri - rj) == 1:
                        e = 8
                    elif (ri in (0, 8)) and (rj in (0, 8)):
                        e = 9
                    else:
                        e = 10
            elif 27 <= i <= 33 and 27 <= j <= 33:
                if i <= 30 and j <= 30:
                    e = 11
                elif i >= 31 and j >= 31:
                    e = 12
                else:
                    e = 13
            elif i < 27 and 27 <= j <= 33:
                e = 14 if (i % 9) in (0, 8) else 16
            elif 27 <= i <= 33 and j < 27:
                e = 15 if (j % 9) in (0, 8) else 16
            elif i < 34 and j >= 34:
                if j == 34:
                    e = 17
                elif j <= 37:
                    e = 19
                else:
                    e = 21
            elif i >= 34 and j < 34:
                if i == 34:
                    e = 18
                elif i <= 37:
                    e = 20
                else:
                    e = 22
            else:
                e = 23
            edge[i, j] = e
    return edge


def attnres_stage_base_slots(
    stage_idx: int,
    max_sources: int = MAX_ATTNRES_SOURCES,
    *,
    pin_prelude: bool = False,
) -> tuple[int, ...]:
    """Return bounded Block-AttnRes base source slots for 2-layer stage `stage_idx`."""
    if stage_idx <= 0:
        return (0,)
    blks = [K_SUBS_PER_BLK * k for k in range(1, stage_idx + 1)]
    max_blks = max(0, int(max_sources) - 2)
    if pin_prelude and max_blks >= 2 and len(blks) > max_blks:
        kept = [K_SUBS_PER_BLK, *blks[-(max_blks - 1) :]]
    elif len(blks) > max_blks:
        kept = blks[-max_blks:] if max_blks > 0 else []
    else:
        kept = blks
    return (0, *kept)


def attnres_source_slots(
    sub: int,
    eff_d: int,
    *,
    max_sources: int = MAX_ATTNRES_SOURCES,
    pin_prelude: bool = False,
) -> list[int]:
    """Return Block-AttnRes source slots (100% bit-identical to legacy when max_sources=8, pin_prelude=False)."""
    if sub == 2 * eff_d:
        blks = list(range(K_SUBS_PER_BLK, 2 * eff_d + 1, K_SUBS_PER_BLK))
        if (2 * eff_d) > 0 and ((2 * eff_d) % K_SUBS_PER_BLK) != 0:
            blks.append(2 * eff_d)
        tail_cap = max(0, int(max_sources) - 1)
        if (
            pin_prelude
            and int(max_sources) >= 4
            and len(blks) > tail_cap
            and K_SUBS_PER_BLK in blks
        ):
            kept = [K_SUBS_PER_BLK, *blks[-(tail_cap - 1) :]]
        elif len(blks) > tail_cap:
            kept = blks[-tail_cap:] if tail_cap > 0 else []
        else:
            kept = blks
        return [0, *kept]
    base = list(
        attnres_stage_base_slots(
            sub // K_SUBS_PER_BLK, max_sources=max_sources, pin_prelude=pin_prelude
        )
    )
    if (sub % K_SUBS_PER_BLK) != 0 and len(base) < int(max_sources):
        base.append(sub)
    return base
