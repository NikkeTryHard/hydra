"""Frozen league state, rotation, and sampling mixin."""

from __future__ import annotations

import numpy as np

from .constants_sampling import (
    _EXPOSURE_SOLO_WARN_THRESHOLD,
    _LOG,
)
from .exposure_helpers import (
    _LEAGUE_PREBATCH_ROWS,
    _effective_league_table_probs,
)
from .league_metrics_helpers import (
    _sample_league_tables_batch_vec,
)


class _LeagueMixin:
    def _compute_league_table_mix(self) -> tuple[np.ndarray, float]:
        """Compute normalized `(p_4self, p_3v1, p_2v2, p_1v3)` mix and effective opponent turn fraction."""
        rl_cfg = self.rl_cfg
        if rl_cfg.league_table_mix is not None:
            raw = np.maximum(np.asarray(rl_cfg.league_table_mix, dtype=np.float64).reshape(4), 0.0)
            s = float(np.sum(raw))
            probs = (raw / s) if s > 0.0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            eff = float(0.25 * probs[1] + 0.50 * probs[2] + 0.75 * probs[3])
            return probs, eff
        f = float(rl_cfg.frozen_league_frac)
        if f <= 0.0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), 0.0
        f = min(max(f, 0.0), 0.75)
        # Ensure >= 25% 1v3 tables whenever f >= 0.1875 while preserving exact expected opp turn frac == f!
        if abs(f - 0.25) < 1.0e-6:
            probs = np.array([0.58, 0.09, 0.08, 0.25], dtype=np.float64)
        elif f < 0.1875:
            p3 = f / 0.75
            probs = np.array([1.0 - p3, 0.0, 0.0, p3], dtype=np.float64)
        elif f <= 0.50:
            p3 = 0.25 + 0.5 * (f - 0.1875)
            rem_f = max(0.0, f - 0.75 * p3)
            p2 = min(1.0 - p3, rem_f / 0.50)
            p1 = max(0.0, min(1.0 - p3 - p2, (rem_f - 0.50 * p2) / 0.25))
            p0 = max(0.0, 1.0 - p1 - p2 - p3)
            probs = np.array([p0, p1, p2, p3], dtype=np.float64)
            probs /= float(np.sum(probs))
        else:
            p3 = min(1.0, (f - 0.50) / 0.25)
            probs = np.array([0.0, 0.0, 1.0 - p3, p3], dtype=np.float64)
        eff = float(0.25 * probs[1] + 0.50 * probs[2] + 0.75 * probs[3])
        return probs, eff

    def _maybe_warn_solo_exposure_dilution(
        self,
        *,
        probs4: np.ndarray,
        theo_solo_share: float,
        gen: int,
    ) -> bool:
        """Emit a one-time Report #8 §1.4/§5.2 solo-exposure dilution warning (never raises)."""
        if self._solo_exposure_warned:
            return False
        p_solo = float(probs4[3])
        theo_solo = float(theo_solo_share)
        if p_solo > 0.0 and theo_solo < _EXPOSURE_SOLO_WARN_THRESHOLD:
            self._solo_exposure_warned = True
            _LOG.warning(
                "[EXPOSURE][Report#8 §1.4/§5.2] Solo 1v3 active-learner exposure diluted at "
                "gen=%d: p_table=(%.4f, %.4f, %.4f, %.4f) -> theoretical_solo_share=%.2f%% "
                "< %.1f%% (4v0 tables contribute 4x learner seats/tick vs 1x on 1v3).",
                int(gen),
                float(probs4[0]),
                float(probs4[1]),
                float(probs4[2]),
                p_solo,
                100.0 * theo_solo,
                100.0 * _EXPOSURE_SOLO_WARN_THRESHOLD,
            )
            return True
        return False

    def _draw_cohort_palette(
        self,
        n_opp_slots: int,
        *,
        opp_weights: np.ndarray | None = None,
        deficit: np.ndarray | None = None,
    ) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
        """Draw `(pal, p_pal)` via exact water-filling PPS + Madow sampling.

        Guarantees `E[1_{i in pal} * q_i] == w_i` identically to machine precision for all
        `K >= 1` and any simplex vector `w` (including `max(w) > 1/3`), with `sum(p_pal) == 1.0`
        and `len(set(pal)) == min(K_pos, 3)` on every draw:
        - `K_pos == 1`: `pal = (s0, s0, s0)`, `p_pal = (1.0, 0.0, 0.0)`.
        - `K_pos == 2`: `pal = (s0, s1, s0)`, `p_pal = (w0, w1, 0.0)` (zero rotation variance).
        - `K_pos == 3`: `pal = (s0, s1, s2)`, `p_pal = (w0, w1, w2)` (zero rotation variance).
        - `K_pos >= 4`: solve `sum_i min(1.0, c * w_i) = 3` in `<= 2` exact water-filling steps,
          pin heavy slots (`pi_i == 1.0`, `q_i = w_i`), draw `m_rem = 3 - n_pinned` strictly
          distinct slots via randomized systematic PPS (Madow) with exact inclusion probs
          `pi_i = c * w_i`, and assign `q_j = 1 / c = sum(w_unpinned) / m_rem`.
        """
        _ = deficit  # Exact water-filling PPS eliminates uniform-1/3 deficit distortion.
        n_s = int(n_opp_slots)
        if n_s <= 1:
            return (0, 0, 0), (1.0, 0.0, 0.0)
        if opp_weights is not None and len(opp_weights) == n_s:
            w_p = np.maximum(np.asarray(opp_weights, dtype=np.float64), 0.0)
            ws = float(np.sum(w_p))
            w_p = (w_p / ws) if ws > 0.0 else np.full((n_s,), 1.0 / float(n_s), dtype=np.float64)
        else:
            w_p = np.full((n_s,), 1.0 / float(n_s), dtype=np.float64)

        active = np.flatnonzero(w_p > 1.0e-12)
        if active.size == 0:
            w_p = np.full((n_s,), 1.0 / float(n_s), dtype=np.float64)
            active = np.arange(n_s, dtype=np.int64)
        w_act = w_p[active]
        w_act = w_act / float(np.sum(w_act))
        k_pos = int(active.size)

        if k_pos == 1:
            s0 = int(active[0])
            return (s0, s0, s0), (1.0, 0.0, 0.0)
        order = sorted(range(k_pos), key=lambda i: (-float(w_act[i]), int(active[i])))
        if k_pos == 2:
            s0, s1 = int(active[order[0]]), int(active[order[1]])
            q0, q1 = float(w_act[order[0]]), float(w_act[order[1]])
            qs = q0 + q1
            return (s0, s1, s0), (q0 / qs, q1 / qs, 0.0)
        if k_pos == 3:
            s0, s1, s2 = (
                int(active[order[0]]),
                int(active[order[1]]),
                int(active[order[2]]),
            )
            q0, q1, q2 = (
                float(w_act[order[0]]),
                float(w_act[order[1]]),
                float(w_act[order[2]]),
            )
            qs = q0 + q1 + q2
            return (s0, s1, s2), (q0 / qs, q1 / qs, q2 / qs)

        rem_slots = [int(active[i]) for i in order]
        rem_w = [float(w_act[i]) for i in order]
        pinned_slots: list[int] = []
        pinned_w: list[float] = []
        m_rem = 3
        while m_rem > 1 and len(rem_slots) > m_rem:
            w_rem_sum = float(sum(rem_w))
            if w_rem_sum <= 0.0:
                break
            if float(m_rem) * rem_w[0] >= w_rem_sum * (1.0 - 1.0e-14):
                pinned_slots.append(rem_slots.pop(0))
                pinned_w.append(rem_w.pop(0))
                m_rem -= 1
            else:
                break

        w_rem_sum = float(sum(rem_w))
        c_scale = float(m_rem) / w_rem_sum
        pi_rem = np.asarray(rem_w, dtype=np.float64) * c_scale

        rng = self._league_rng
        n_rem = len(rem_slots)
        perm = rng.permutation(n_rem)
        pi_perm = pi_rem[perm]
        cum = np.cumsum(pi_perm, dtype=np.float64)
        cum[-1] = float(m_rem)
        u0 = float(rng.random())
        sampled_slots: list[int] = []
        seen: set[int] = set(pinned_slots)
        for k_draw in range(m_rem):
            t_k = u0 + float(k_draw)
            pos = int(np.searchsorted(cum, t_k, side="right"))
            if pos >= n_rem:
                pos = n_rem - 1
            cand = rem_slots[int(perm[pos])]
            if cand in seen:
                for alt_pos in range(n_rem):
                    alt_cand = rem_slots[int(perm[alt_pos])]
                    if alt_cand not in seen:
                        cand = alt_cand
                        break
            seen.add(cand)
            sampled_slots.append(cand)

        q_sampled = w_rem_sum / float(m_rem)
        pairs = [(s, w_s) for s, w_s in zip(pinned_slots, pinned_w)] + [
            (s, q_sampled) for s in sampled_slots
        ]
        pairs.sort(key=lambda item: (-item[1], item[0]))
        pal = (int(pairs[0][0]), int(pairs[1][0]), int(pairs[2][0]))
        q0, q1, q2 = float(pairs[0][1]), float(pairs[1][1]), float(pairs[2][1])
        qs = q0 + q1 + q2
        return pal, (q0 / qs, q1 / qs, q2 / qs)

    def _sample_league_tables(
        self,
        n_games: int,
        n_opp_slots: int,
        *,
        palette: tuple[int, int, int] | None = None,
        palette_probs: tuple[float, float, float] | np.ndarray | None = None,
        opp_slot_fixed: int | None = None,
        opp_weights: np.ndarray | None = None,
        opp_mass: float = 1.0,
        crn_quad_aligned: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample hanchan-level `(seat_hero_mask [N, 4] bool, seat_opp_slot [N, 4] i32)` cleanly.

        Weighted palette sampling preserves exact unconditional marginal share `w` on BOTH halves:
        - Mixed (`p = league_mixed_table_frac`): draws each opponent seat i.i.d. ~ Categorical(p_pal).
        - Homogeneous (`1 - p`): draws one clone style `s_hom ~ Categorical(p_pal)` for all opp seats.
        - When `opp_mass < 1.0` (PFSP dominance gate zeroed some slots), scales non-selfplay table
          probabilities `probs[1:4]` by `opp_mass` and routes the freed mass to `probs[0]` (4-Hero SP).
        """
        rng = self._league_rng
        m_eff = min(1.0, max(0.0, float(opp_mass)))
        probs_eff = _effective_league_table_probs(self._league_probs4, m_eff)
        hero_mask = np.ones((n_games, 4), dtype=np.bool_)
        seat_opp_slots = np.full((n_games, 4), -1, dtype=np.int32)
        if n_games <= 0:
            return hero_mask, seat_opp_slots

        n_s = max(1, int(n_opp_slots))
        p_pal_arr: np.ndarray | None = None
        if palette is not None:
            pal = np.array([int(s) % n_s for s in palette[:3]], dtype=np.int32)
            if pal.size < 3:
                pal = np.resize(pal, 3)
            if palette_probs is not None:
                p_raw = np.maximum(np.asarray(palette_probs, dtype=np.float64).reshape(-1), 0.0)
                if p_raw.size < 3:
                    p_pad = np.zeros(3, dtype=np.float64)
                    p_pad[: p_raw.size] = p_raw
                    p_raw = p_pad
                else:
                    p_raw = p_raw[:3]
                p_sum = float(np.sum(p_raw))
                if p_sum > 0.0:
                    p_pal_arr = p_raw / p_sum
        elif opp_slot_fixed is not None:
            sf = int(opp_slot_fixed) % n_s
            pal = np.array([sf, sf, sf], dtype=np.int32)
            p_pal_arr = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        elif n_s <= 1:
            pal = np.array([0, 0, 0], dtype=np.int32)
            p_pal_arr = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            pal_t, p_pal_t = self._draw_cohort_palette(n_s, opp_weights=opp_weights)
            pal = np.array(pal_t, dtype=np.int32)
            p_pal_arr = np.array(p_pal_t, dtype=np.float64)
        mixed_frac = float(
            min(max(float(getattr(self.rl_cfg, "league_mixed_table_frac", 0.50)), 0.0), 1.0)
        )
        use_quad = bool(crn_quad_aligned and (n_games % 4 == 0))
        can_cache = bool(
            (palette is not None or opp_slot_fixed is not None or n_s <= 1)
            and (n_games <= (_LEAGUE_PREBATCH_ROWS // 2))
        )
        if can_cache:
            if self._league_table_ring_rng is not rng:
                self._league_table_ring.clear()
                self._league_table_ring_rng = rng
            p_key = (
                (
                    round(float(p_pal_arr[0]), 9),
                    round(float(p_pal_arr[1]), 9),
                    round(float(p_pal_arr[2]), 9),
                )
                if p_pal_arr is not None
                else None
            )
            r_key = (
                int(pal[0]),
                int(pal[1]),
                int(pal[2]),
                p_key,
                round(m_eff, 9),
                round(mixed_frac, 9),
                use_quad,
            )
            entry = self._league_table_ring.get(r_key)
            if entry is None or (entry[2] + n_games > entry[0].shape[0]):
                batch_n = _LEAGUE_PREBATCH_ROWS
                b_hm, b_sos = _sample_league_tables_batch_vec(
                    rng, batch_n, pal, probs_eff, mixed_frac, use_quad, pal_probs=p_pal_arr
                )
                self._league_table_ring[r_key] = (b_hm, b_sos, n_games)
                return b_hm[:n_games].copy(), b_sos[:n_games].copy()
            b_hm, b_sos, pos = entry
            nxt = pos + n_games
            self._league_table_ring[r_key] = (b_hm, b_sos, nxt)
            return b_hm[pos:nxt].copy(), b_sos[pos:nxt].copy()

        return _sample_league_tables_batch_vec(
            rng, n_games, pal, probs_eff, mixed_frac, use_quad, pal_probs=p_pal_arr
        )

    def _ensure_persistent_league_state(
        self,
        n_opp_slots: int,
        *,
        opp_weights: np.ndarray | None = None,
        deficit: np.ndarray | None = None,
        opp_mass: float = 1.0,
    ) -> None:
        """Initialize persistent per-hanchan `[Bc, 4]` seat/slot state ONCE (never scrambled mid-hanchan!)."""
        C = self.rl_cfg.num_cohorts
        Bc = self.rl_cfg.batch_per_cohort
        if (
            self._seat_opp_slot is not None
            and self._seat_hero_mask is not None
            and len(self._seat_opp_slot) == C
            and self._seat_opp_slot[0].shape == (Bc, 4)
        ):
            return
        n_s = max(1, int(n_opp_slots))
        self._seat_hero_mask = []
        self._seat_opp_slot = []
        self._seat_repl_hero_mask = None
        self._seat_repl_opp_slot = None
        self._seat_repl_minor_u8 = None
        self._seat_minor_u8 = None
        self._seat_repl_sig = []
        self._seat_repl_rng = None
        self._crn_quad_pending_masks.clear()
        if self._cohort_slot_restored and len(self._cohort_palette) == C:
            self._cohort_palette = [
                (int(p[0]) % n_s, int(p[1]) % n_s, int(p[2]) % n_s) for p in self._cohort_palette
            ]
            if (not self._cohort_palette_probs_restored) or len(self._cohort_palette_probs) != C:
                self._cohort_palette_probs = [(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) for _ in range(C)]
        elif n_s <= 1:
            self._cohort_palette = [(0, 0, 0) for _ in range(C)]
            self._cohort_palette_probs = [(1.0, 0.0, 0.0) for _ in range(C)]
        else:
            pals_drawn = [
                self._draw_cohort_palette(n_s, opp_weights=opp_weights, deficit=deficit)
                for _ in range(C)
            ]
            self._cohort_palette = [p for p, _ in pals_drawn]
            self._cohort_palette_probs = [q for _, q in pals_drawn]
        self._cohort_cur_opp_slot = [int(p[0]) for p in self._cohort_palette]
        crn_al = self.rl_cfg.crn_group == 4 and (Bc % 4 == 0)
        for c in range(C):
            hm, sos_c = self._sample_league_tables(
                Bc,
                n_s,
                palette=self._cohort_palette[c],
                palette_probs=self._cohort_palette_probs[c],
                opp_weights=opp_weights,
                opp_mass=opp_mass,
                crn_quad_aligned=crn_al,
            )
            self._seat_hero_mask.append(hm)
            self._seat_opp_slot.append(sos_c)
