"""S34 replay archive for terminal-lane reset bookkeeping."""

from __future__ import annotations

from typing import Any

import numpy as np


class S34OorasuReplayArchive:
    """Bounded ring archive of real observed South-3/4 (`round >= 6`) kyoku start specs (D3).

    Enforces all 6 Wave-3 #2 safety invariants:
    1. Caller hard-asserts `crn_group == 1` before enabling.
    2. Captures real non-terminal `kyoku_done` transitions with `round >= 6` in 100-pt units.
    3. Excludes held-out lanes strictly via `~heldout_mask` (from `tv_ring._heldout_mask_cohort`).
    4. Invokes `pool.reset_lanes_from_kyoku_specs(..., scores_in_pts=False)` strictly after
       all rollout outcome / AIVAT / ImagDeal / TV commit reads and before utility re-stamping.
    5. Draws fresh independent 64-bit uint64 seeds per reset (never reusing archived wall seeds).
    6. Archives and restores `u4_seat_prof_id[4]` so multi-utility profiles stay consistent.
    """

    def __init__(self, cap: int = 8192, *, seed: int = 202634) -> None:
        self.cap = max(1, int(cap))
        self.round_idx = np.zeros((self.cap,), dtype=np.int32)
        self.honba = np.zeros((self.cap,), dtype=np.int32)
        self.init_dealer = np.zeros((self.cap,), dtype=np.int32)
        self.kyotaku = np.zeros((self.cap,), dtype=np.int32)
        self.scores4_100pt = np.zeros((self.cap, 4), dtype=np.int32)
        self.u4_seat_prof_id = np.zeros((self.cap, 4), dtype=np.int32)
        self.fill: int = 0
        self.write_ptr: int = 0
        self.total_archived: int = 0
        self.total_replayed: int = 0
        self.rng = np.random.default_rng(int(seed))

    def record_from_views(
        self,
        v_next: dict[str, Any],
        kd_np: np.ndarray,
        td_np: np.ndarray,
        u4_seat_prof_c: np.ndarray | None = None,
    ) -> int:
        """Archive observed South-3/4 (`round >= 6`) kyoku starts from non-terminal `kyoku_done`."""
        if (
            ("round_key" not in v_next)
            or ("scores4" not in v_next)
            or ("init_dealer" not in v_next)
            or ("kyotaku" not in v_next)
        ):
            return 0
        cand = np.flatnonzero(
            np.asarray(kd_np, dtype=np.bool_) & (~np.asarray(td_np, dtype=np.bool_))
        )
        if cand.size == 0:
            return 0
        rk_all = np.asarray(v_next["round_key"][cand], dtype=np.int32)
        rnd_all = rk_all >> 8
        s34_m = rnd_all >= 6
        if not bool(np.any(s34_m)):
            return 0
        sel = cand[s34_m]
        rnd = rnd_all[s34_m]
        hb = (rk_all[s34_m] & 0xFF).astype(np.int32, copy=False)
        idlr = (np.asarray(v_next["init_dealer"][sel], dtype=np.int32) & 3).astype(
            np.int32, copy=False
        )
        kyo = np.asarray(v_next["kyotaku"][sel], dtype=np.int32)
        sc4 = np.asarray(v_next["scores4"][sel], dtype=np.int32)
        prof4 = (
            np.asarray(u4_seat_prof_c[sel], dtype=np.int32)
            if u4_seat_prof_c is not None
            else np.zeros((int(sel.size), 4), dtype=np.int32)
        )
        n_add = int(sel.size)
        if n_add >= self.cap:
            tail = slice(n_add - self.cap, n_add)
            self.round_idx[:] = rnd[tail]
            self.honba[:] = hb[tail]
            self.init_dealer[:] = idlr[tail]
            self.kyotaku[:] = kyo[tail]
            self.scores4_100pt[:] = sc4[tail]
            self.u4_seat_prof_id[:] = prof4[tail]
            self.fill = self.cap
            self.write_ptr = 0
        else:
            end = self.write_ptr + n_add
            if end <= self.cap:
                sl = slice(self.write_ptr, end)
                self.round_idx[sl] = rnd
                self.honba[sl] = hb
                self.init_dealer[sl] = idlr
                self.kyotaku[sl] = kyo
                self.scores4_100pt[sl] = sc4
                self.u4_seat_prof_id[sl] = prof4
                self.write_ptr = 0 if end == self.cap else end
            else:
                first = self.cap - self.write_ptr
                rem = n_add - first
                self.round_idx[self.write_ptr :] = rnd[:first]
                self.honba[self.write_ptr :] = hb[:first]
                self.init_dealer[self.write_ptr :] = idlr[:first]
                self.kyotaku[self.write_ptr :] = kyo[:first]
                self.scores4_100pt[self.write_ptr :] = sc4[:first]
                self.u4_seat_prof_id[self.write_ptr :] = prof4[:first]
                self.round_idx[:rem] = rnd[first:]
                self.honba[:rem] = hb[first:]
                self.init_dealer[:rem] = idlr[first:]
                self.kyotaku[:rem] = kyo[first:]
                self.scores4_100pt[:rem] = sc4[first:]
                self.u4_seat_prof_id[:rem] = prof4[first:]
                self.write_ptr = rem
            self.fill = min(self.cap, self.fill + n_add)
        self.total_archived += n_add
        return n_add

    def maybe_reset_terminated_lanes(
        self,
        pool: Any,
        cohort_idx: int,
        td_np: np.ndarray,
        heldout_mask: np.ndarray,
        *,
        reset_prob: float,
        encode_priv: bool = True,
        skip_compact: bool = True,
        u4_seat_prof_c: np.ndarray | None = None,
    ) -> np.ndarray:
        """Override eligible non-heldout `term_done` lanes from archived S3/4 start specs."""
        p = float(reset_prob)
        if p <= 0.0 or self.fill <= 0 or (not hasattr(pool, "reset_lanes_from_kyoku_specs")):
            return np.empty((0,), dtype=np.int32)
        td_b = np.asarray(td_np, dtype=np.bool_)
        ho_b = np.asarray(heldout_mask, dtype=np.bool_)
        elig = np.flatnonzero(td_b & (~ho_b))
        if elig.size == 0:
            return np.empty((0,), dtype=np.int32)
        sel_mask = self.rng.random(elig.size) < p
        sel_lanes = elig[sel_mask].astype(np.int32, copy=False)
        n_sel = int(sel_lanes.size)
        if n_sel == 0:
            return sel_lanes
        pick = self.rng.integers(0, self.fill, size=n_sel, dtype=np.int32)
        # Fresh independent 64-bit random seeds every reset (never reuse archived game_wall_seed!)
        fresh_seeds = self.rng.integers(1, (1 << 63) - 1, size=n_sel, dtype=np.uint64)
        pool.reset_lanes_from_kyoku_specs(
            int(cohort_idx),
            np.ascontiguousarray(sel_lanes, dtype=np.int32),
            np.ascontiguousarray(self.round_idx[pick], dtype=np.int32),
            np.ascontiguousarray(self.honba[pick], dtype=np.int32),
            np.ascontiguousarray(self.kyotaku[pick], dtype=np.int32),
            np.ascontiguousarray(self.scores4_100pt[pick], dtype=np.int32),
            np.ascontiguousarray(self.init_dealer[pick], dtype=np.int32),
            np.ascontiguousarray(fresh_seeds, dtype=np.uint64),
            encode_priv=bool(encode_priv),
            skip_compact=bool(skip_compact),
            scores_in_pts=False,
        )
        if u4_seat_prof_c is not None:
            u4_seat_prof_c[sel_lanes] = self.u4_seat_prof_id[pick]
        self.total_replayed += n_sel
        return sel_lanes
