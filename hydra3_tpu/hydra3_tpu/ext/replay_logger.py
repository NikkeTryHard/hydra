"""Zero-overhead opt-in per-hand/per-turn replay logger for TPU external evals."""

from __future__ import annotations

import contextlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Descriptor cols/kinds (token_wire.hpp:73-100); wire rows (token_wire_v71/v72.hpp).
ROW_HERO_SEAT, ROW_OPP_START, ROW_MATCH, MATCH_COL_CERT_BOTTOM = 34, 35, 38, 114
_SIMPLE = {0: "pass", 9: "ron", 10: "tsumo", 11: "kyuushu", 12: "abort"}
_PREFIX = {1: "discard", 2: "tsumogiri", 6: "daiminkan"}
_SUITS, _WINDS, _FIVES, _PL120 = (
    ("m", "p", "s"),
    ("E", "S", "W"),
    {4, 13, 22},
    (90.0, 50.0, -10.0, -130.0),
)
_MFLAGS = {
    112: "off_ends_game",
    113: "off_escapes_4th",
    114: "cert_bot",
    115: "cert_top",
    116: "off_still_4th_ends",
    124: "noten_ends_4th",
    125: "noten_locks_1st",
}
_DSPECS = (
    (112, 1.0, 1e-3, "dama_yaku_frac", 3),
    (113, 8.0, 1e-2, "dama_han", 2),
    (114, 8.0, 1e-2, "riichi_han", 2),
    (118, 1.0, 1e-3, "dama_ends_game", 3),
    (119, 1.0, 1e-3, "dama_still_4th_ends", 3),
    (120, 1.0, 1e-3, "rii_stick_risk", 3),
)
_SEARCH_FLOAT_FIELDS: tuple[str, ...] = (
    "q_s1_base",
    "q_s1_cand",
    "q_s2_base",
    "q_s2_cand",
    "z_crn",
    "gamma",
    "latched_frac",
    "di_base",
    "di_cand",
)
_SEARCH_BOOL_FIELDS: tuple[str, ...] = ("is_lw", "is_sashikomi")
GameKey = tuple[int, int, int]  # (dir_id: 0=1v3 / 1=3v1, quad_id, seat_id)


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Bitcast uint16 BF16 wire tensor to float32 in pure NumPy."""
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return np.asarray(arr, dtype=np.float32)


def format_tile_face(face: int, is_red: bool = False) -> str:
    """Format 34-space face (`0..33`) + red-5 flag as compact MPSZ (`5p`, `0p`, `1z`)."""
    if not (0 <= face < 34):
        return "?"
    if face < 27:
        s, r = _SUITS[face // 9], (face % 9) + 1
        return f"0{s}" if (is_red and r == 5) else f"{r}{s}"
    return f"{face - 26}z"


def decode_hand_str(tok_f: np.ndarray) -> str:
    """Decode concealed Hero hand from Tile[0..33] col 0 (folded count) and col 1 (own_red)."""
    out: list[str] = []
    for f in range(34):
        if (cnt := min(4, round(float(tok_f[f, 0])))) <= 0:
            continue
        if f in _FIVES and float(tok_f[f, 1]) > 0.5:
            out.append(format_tile_face(f, True))
            cnt -= 1
        if cnt > 0:
            out.append(format_tile_face(f, False) * cnt)
    return "".join(out)


def decode_seat_pts(tok_f: np.ndarray, row: int = ROW_HERO_SEAT) -> int:
    """Decode seat score in points (nearest 100) from col 13 / col 12."""
    c12, c13 = float(tok_f[row, 12]), float(tok_f[row, 13])
    use13 = (-3.95 < c13 < 7.95) and (abs(c13) > 1e-6 or abs(c12 - 0.25) < 0.05 or c12 == 0.0)
    return round((25000.0 + c13 * 8192.0 if use13 else c12 * 100000.0) / 100.0) * 100


def decode_action_desc(row: np.ndarray) -> str:
    """Decode one 16-int8 `desc_bk` row into a compact action label."""
    kind = int(row[1])
    if kind in _SIMPLE:
        return _SIMPLE[kind]
    pf, pr = int(row[3]), int(row[4]) > 0
    t = format_tile_face(pf, pr)
    if kind in _PREFIX:
        return f"{_PREFIX[kind]} {t}"
    if kind == 3:
        return "riichi" if pf < 0 else (f"riichi_t {t}" if int(row[5]) > 0 else f"riichi {t}")
    if kind == 4:
        r0, r1 = int(row[7]), int(row[8])
        if 0 <= r0 < 34 and 0 <= r1 < 34:
            return f"chi {t}({format_tile_face(r0, int(row[11]) > 0)}{format_tile_face(r1, int(row[12]) > 0)})"
        return f"chi {t}"
    if kind == 5:
        return (
            f"pon {t}({format_tile_face(pf, True)})"
            if ((not pr) and int(row[11]) > 0 and pf in _FIVES)
            else f"pon {t}"
        )
    if kind in (7, 8):
        kf = pf if 0 <= pf < 34 else int(row[7])
        return f"{'ankan' if kind == 7 else 'kakan'} {format_tile_face(kf, pr and kind == 8)}"
    return f"act_{int(row[0])}"


def decode_policy_top5_and_ent(
    logits_row: np.ndarray, desc_k: np.ndarray, lc: int
) -> tuple[list[list[Any]], float, int | None]:
    """Return `(top5, entropy_nats_3dp, top1_idx)` over valid legal slots `0..lc-1`."""
    k = max(0, min(int(lc), int(logits_row.shape[0]), int(desc_k.shape[0])))
    if k <= 0:
        return [], 0.0, None
    z = np.where(np.isfinite(logits_row[:k]), np.asarray(logits_row[:k], np.float64), -1e30)
    ex = np.exp(np.maximum(z - float(np.max(z)), -80.0))
    probs = ex / s if (s := float(np.sum(ex))) > 0.0 else np.full((k,), 1.0 / k)
    nz = probs[probs > 1e-12]
    ent = float(-np.sum(nz * np.log(nz))) if nz.size > 0 else 0.0
    order = np.argsort(-probs, kind="stable")
    return (
        [[decode_action_desc(desc_k[int(i)]), round(float(probs[int(i)]), 3)] for i in order[:5]],
        round(ent, 3),
        int(order[0]),
    )


def decode_stage2b_cues(
    tok_f: np.ndarray, desc_k: np.ndarray, chosen_idx: int, top_idx: int | None = None
) -> dict[str, Any]:
    """Extract compact non-zero Stage 2B/2B+ cues for the chosen / top candidate."""
    m, hs = tok_f[ROW_MATCH], tok_f[ROW_HERO_SEAT]
    cues: dict[str, Any] = {nm: 1 for col, nm in _MFLAGS.items() if float(m[col]) > 0.5}
    off_han, off_pts = float(hs[112]) * 8.0, round(float(hs[113]) * 16000.0)
    if off_han > 0.01:
        cues["off_win_han"] = round(off_han, 2)
    if off_pts > 0:
        cues["off_win_pts"] = off_pts
    if off_han > 0.01 or off_pts > 0:
        cues["off_post_rank"] = 1 + round(float(hs[114]) * 3.0)
    for idx in (chosen_idx, top_idx):
        if (
            idx is None
            or not (0 <= idx < int(desc_k.shape[0]))
            or not (0 <= (f := int(desc_k[idx, 3])) < 34)
        ):
            continue
        rc = {
            nm: round(v, nd)
            for c, sc, thr, nm, nd in _DSPECS
            if (v := float(tok_f[f, c]) * sc) > thr
        }
        if abs(diff := float(tok_f[f, 117])) > 1e-4:
            rc["dama_riichi_diff"] = round(diff, 4)
        if rc:
            cues.update(rc)
            break
    if (bd := float(m[117]) * 8.0) > 0.01 and "dama_han" not in cues:
        cues["best_dama_han"] = round(bd, 2)
    return cues


def _oh(arr: np.ndarray, default: int = 0) -> int:
    return int(np.argmax(arr)) if float(np.max(arr)) > 0.5 else default


@dataclass
class _GameTrace:
    key: GameKey
    opp_type: str
    turns: list[dict[str, Any]] = field(default_factory=list)
    # [n_decisions, n_calls, n_riichi, n_dama_pass, n_cb_seen, n_cb_taken, n_search_overrides]
    c: list[int] = field(default_factory=lambda: [0] * 7)
    last_rank: int = 1
    last_pts: int = 25000
    exact_rank: int | None = None
    exact_pts: int | None = None


class ReplayLogger:
    """Opt-in per-hand/per-turn JSONL replay logger for `eval_ext_tpu` & `eval_search_tpu`."""

    def __init__(
        self,
        out_path: str | Path,
        max_games: int,
        opp_type: str,
        *,
        expected_1v3_games: int | None = None,
        expected_3v1_games: int | None = None,
    ) -> None:
        self.out_path, self.max_games = Path(out_path), max(0, int(max_games))
        self.opp_type, self.finalized = str(opp_type), False
        half_1v3 = 1 if self.max_games == 1 else self.max_games // 2
        half_3v1 = self.max_games - half_1v3
        if expected_1v3_games is None and expected_3v1_games is None:
            self._q1, self._q3 = half_1v3, half_3v1
        elif expected_3v1_games is None:
            e1 = max(0, int(expected_1v3_games))
            self._q1 = min(half_1v3, e1)
            self._q3 = self.max_games - self._q1
        else:
            e1 = self.max_games if expected_1v3_games is None else max(0, int(expected_1v3_games))
            e3 = max(0, int(expected_3v1_games))
            q1, q3 = min(half_1v3, e1), min(half_3v1, e3)
            rem = self.max_games - (q1 + q3)
            if rem > 0:
                add1 = min(rem, max(0, e1 - q1))
                q1, rem = q1 + add1, rem - add1
            if rem > 0:
                q3 += min(rem, max(0, e3 - q3))
            self._q1, self._q3 = q1, q3
        self._c1 = self._c3 = 0
        self._games: dict[GameKey, _GameTrace] = {}
        self._completed: set[GameKey] = set()
        self._lane_key: dict[int, dict[int, GameKey]] = {}
        self._pending: dict[int, list[tuple[int, GameKey]]] = {}

    @property
    def all_done(self) -> bool:
        return len(self._completed) >= len(self._games) >= self.max_games

    @property
    def num_tracked(self) -> int:
        return len(self._games)

    def has_pending_hero_slots(self, cohort: int) -> bool:
        return bool(self._pending.get(cohort))

    def clear_pending_hero_slots(self, cohort: int) -> None:
        self._pending[cohort] = []

    def on_cohort_prepared(self, cohort: int, eval_pool: Any, prep: dict[str, Any] | None) -> None:
        """Inspect quiescent cohort lane assignments, detect completions, and map Hero slots."""
        if self.all_done:
            self._pending[cohort] = []
            return
        prev = self._lane_key.get(cohort, {})
        if prep is None or bool(prep.get("cohort_done", False)):
            self._completed.update(k for k in prev.values() if k in self._games)
            self._lane_key[cohort], self._pending[cohort] = {}, []
            return
        nh = int(prep.get("n_hero", 0))
        if hasattr(eval_pool, "debug_cohort_summary"):
            d = eval_pool.debug_cohort_summary(cohort)
            lq, ld = np.asarray(d["lane_quad"], np.int32), np.asarray(d["lane_dir"], np.int32)
            ls, hl = np.asarray(d["lane_seat"], np.int32), np.asarray(d["hero_nn_lanes"], np.int32)
        else:
            bc = max(nh, int(getattr(eval_pool, "batch_per_cohort", nh)))
            lq, ld = np.full((bc,), cohort, np.int32), np.zeros((bc,), np.int32)
            ls, hl = np.arange(bc, dtype=np.int32), np.arange(nh, dtype=np.int32)
        cur: dict[int, GameKey] = {}
        n_l = int(lq.shape[0])
        for g in range(n_l):
            key: GameKey | None = (int(ld[g]), int(lq[g]), int(ls[g])) if int(lq[g]) >= 0 else None
            if (pk := prev.get(g)) is not None and pk != key and pk in self._games:
                self._completed.add(pk)
            if key is None:
                continue
            cur[g] = key
            ok = (key[0] == 0 and self._c1 < self._q1) or (key[0] == 1 and self._c3 < self._q3)
            if key not in self._games and len(self._games) < self.max_games and ok:
                self._games[key] = _GameTrace(key=key, opp_type=self.opp_type)
                self._c1, self._c3 = self._c1 + int(key[0] == 0), self._c3 + int(key[0] == 1)
        self._completed.update(k for g, k in prev.items() if g >= n_l and k in self._games)
        self._lane_key[cohort] = cur
        nh_e = min(nh, int(hl.shape[0]))
        self._pending[cohort] = [
            (s, k)
            for s in range(nh_e)
            if (k := cur.get(int(hl[s]))) in self._games and k not in self._completed
        ]

    def on_hero_actions(
        self,
        cohort: int,
        prep: dict[str, Any] | None,
        chosen_idx: np.ndarray | None,
        *,
        logits_np: np.ndarray | None = None,
        search_meta: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Decode and record turns ONLY for tracked active slots in `cohort`."""
        pending = self._pending.pop(cohort, [])
        if not pending or prep is None or chosen_idx is None:
            return
        tok_all, desc_all = prep["hero_tok_pad128_u16"], prep["hero_desc_bk"]
        lc_all, chosen = prep["hero_legal_counts"], np.asarray(chosen_idx, np.int32).reshape(-1)
        sm = search_meta or {}
        lg_arr = logits_np if logits_np is not None else sm.get("logits")
        b_arr, s_arr = sm.get("base_action"), sm.get("search_action")
        h_arr, s2_arr = sm.get("hard_turn"), sm.get("stage2_used")
        sm_floats = [
            (k, np.asarray(arr).reshape(-1))
            for k in _SEARCH_FLOAT_FIELDS
            if (arr := sm.get(k)) is not None
        ]
        sm_bools = [
            (k, np.asarray(arr).reshape(-1))
            for k in _SEARCH_BOOL_FIELDS
            if (arr := sm.get(k)) is not None
        ]
        for slot, key in pending:
            if slot >= int(chosen.shape[0]) or (lc := int(lc_all[slot])) < 2:
                continue
            gt, tok_f = self._games[key], bf16_u16_to_f32(tok_all[slot])
            m, hs, opp, dk = tok_f[38], tok_f[34], tok_f[35:38], np.asarray(desc_all[slot], np.int8)
            ci = max(0, min(int(chosen[slot]), lc - 1))
            pts, rk = decode_seat_pts(tok_f), _oh(hs[20:24]) + 1
            cb, ck = int(float(m[114]) > 0.5), int(dk[ci, 1])
            top5, ent, top_i = (
                decode_policy_top5_and_ent(lg_arr[slot], dk, lc)
                if (lg_arr is not None and slot < int(lg_arr.shape[0]))
                else ([], 0.0, None)
            )
            rec: dict[str, Any] = {
                "turn": len(gt.turns),
                "round": f"{_WINDS[_oh(m[0:3])]}{_oh(m[3:7]) + 1}",
                "honba": round(float(m[12]) * 8.0),
                "riichi_sticks": round(float(m[13]) * 4.0),
                "hero_pts_k": round(pts / 1000.0, 1),
                "hero_rank": rk,
                "shanten": _oh(m[46:54], 1) - 1,
                "opp_riichi": [int(float(opp[o, 94]) > 0.5) for o in range(3)],
                "opp_melds": [round(float(opp[o, 93]) * 4.0) for o in range(3)],
                "hero_hand": decode_hand_str(tok_f),
                "cert_bottom_flag": cb,
                "legal_n": lc,
                "chosen": decode_action_desc(dk[ci]),
                "chosen_idx": ci,
                "stage2b_cues": decode_stage2b_cues(tok_f, dk, ci, top_i),
            }
            if top5:
                rec["top5"], rec["ent"] = top5, ent
            c = gt.c
            if b_arr is not None and s_arr is not None and slot < int(b_arr.shape[0]):
                bi, si = int(b_arr[slot]), int(s_arr[slot])
                if bi != si:
                    s_rec: dict[str, Any] = {
                        "base_action": decode_action_desc(dk[bi]) if 0 <= bi < lc else f"idx_{bi}",
                        "search_action": decode_action_desc(dk[si])
                        if 0 <= si < lc
                        else f"idx_{si}",
                        "hard_turn": (
                            bool(h_arr[slot])
                            if (h_arr is not None and slot < int(h_arr.shape[0]))
                            else False
                        ),
                        "stage2_used": (
                            bool(s2_arr[slot])
                            if (s2_arr is not None and slot < int(s2_arr.shape[0]))
                            else False
                        ),
                    }
                    for fk, farr in sm_floats:
                        if slot < int(farr.shape[0]) and (raw_v := farr[slot]) is not None:
                            val = float(raw_v)
                            if math.isfinite(val):
                                s_rec[fk] = round(val, 4)
                    for bk, barr in sm_bools:
                        if slot < int(barr.shape[0]) and (raw_b := barr[slot]) is not None:
                            s_rec[bk] = bool(raw_b)
                    rec["search"] = s_rec
                    c[6] += 1
            c[0], c[1] = c[0] + 1, c[1] + int(4 <= ck <= 8)
            c[2] += int(ck == 3 or int(dk[ci, 6]) > 0)
            has_rii = bool(np.any((dk[:lc, 1] == 3) | (dk[:lc, 6] > 0)))
            if has_rii and ck in (1, 2) and 0 <= (cf := int(dk[ci, 3])) < 34:
                c[3] += int(float(tok_f[cf, 23]) > 0.5)
            c[4], c[5] = c[4] + cb, c[5] + int(cb == 1 and ck in (9, 10))
            gt.last_rank, gt.last_pts = rk, pts
            if ck in (9, 10) and float(m[112]) > 0.5:
                gt.exact_rank = 1 + round(float(hs[114]) * 3.0)
                gt.exact_pts = pts + round(float(hs[113]) * 16000.0)
            else:
                gt.exact_rank = gt.exact_pts = None
            gt.turns.append(rec)

    def _resolve_outcomes(
        self, harvest: dict[str, Any] | None
    ) -> dict[GameKey, tuple[int, int, bool]]:
        out = {
            k: (g.exact_rank, g.exact_pts if g.exact_pts is not None else g.last_pts, True)
            if g.exact_rank is not None
            else (g.last_rank, g.last_pts, False)
            for k, g in self._games.items()
        }
        if harvest is None or "quads_1v3_p" not in harvest:
            return out
        q1_p = np.asarray(harvest["quads_1v3_p"], np.float64).reshape(-1, 4)
        by_q: dict[int, list[_GameTrace]] = {}
        for k, g in self._games.items():
            if k[0] == 0:
                by_q.setdefault(k[1], []).append(g)
        for q, gts in by_q.items():
            if len(gts) != 4 or not (0 <= q < int(q1_p.shape[0])):
                continue
            if sum(cnts := [round(4.0 * float(x)) for x in q1_p[q]]) != 4:
                continue
            rem: list[_GameTrace] = []
            for g in gts:
                if (rk := g.exact_rank) is not None and 1 <= rk <= 4 and cnts[rk - 1] > 0:
                    cnts[rk - 1] -= 1
                else:
                    rem.append(g)
            rks = [ri + 1 for ri, cnt in enumerate(cnts) for _ in range(cnt)]
            if rem and len(rks) == len(rem):
                rem.sort(key=lambda g: (g.last_rank, -g.last_pts))
                ex_rem = len(set(rks)) == 1
                for r, g in zip(rks, rem, strict=True):
                    out[g.key] = (r, g.last_pts, ex_rem)
        return out

    def finalize(
        self, *, harvest: dict[str, Any] | None = None, summary: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Write tracked games atomically to JSONL and print a 1-line summary."""
        self.finalized = True
        outcomes = self._resolve_outcomes(harvest)
        q_pl = summary.get("quad_pl120_net") if isinstance(summary, dict) else None
        q1_sc = (
            np.asarray(harvest["quads_1v3_score"], np.float64).reshape(-1)
            if (isinstance(harvest, dict) and "quads_1v3_score" in harvest)
            else None
        )
        lines, tot_t, tot_cb, tot_ov = [], 0, 0, 0
        for (d_id, q_id, s_id), gt in self._games.items():
            dtag, (rk, pts, exact), c = (
                ("1v3" if d_id == 0 else "3v1"),
                outcomes[(d_id, q_id, s_id)],
                gt.c,
            )
            pl120 = (
                round(float(q_pl[q_id]), 2)
                if (isinstance(q_pl, list) and 0 <= q_id < len(q_pl))
                else (round(_PL120[rk - 1], 2) if (d_id == 0 and 1 <= rk <= 4) else None)
            )
            rec: dict[str, Any] = {
                "game_id": f"{dtag}_q{q_id}_s{s_id}",
                "dir": dtag,
                "opp_type": gt.opp_type,
                "quad_id": q_id,
                "hero_seat": s_id,
                "final_rank": rk,
                "final_pts": pts,
                "final_rank_exact": exact,
                "pl120_net": pl120,
                "summary": {
                    "n_decisions": c[0],
                    "n_calls": c[1],
                    "n_riichi": c[2],
                    "n_dama_pass": c[3],
                    "n_cert_bottom_seen": c[4],
                    "n_cert_bottom_taken": c[5],
                    "n_search_overrides": c[6],
                },
                "turns": gt.turns,
            }
            if d_id == 0 and q1_sc is not None and 0 <= q_id < int(q1_sc.shape[0]):
                rec["quad_mean_pts"] = round(float(q1_sc[q_id]), 1)
            lines.append(json.dumps(rec, separators=(",", ":")))
            tot_t, tot_cb, tot_ov = tot_t + c[0], tot_cb + c[4], tot_ov + c[6]
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.with_name(f"{self.out_path.name}.tmp.{os.getpid()}")
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                fh.write(("\n".join(lines) + "\n") if lines else "")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.out_path)
        except BaseException:
            if tmp.exists():
                with contextlib.suppress(OSError):
                    tmp.unlink()
            raise
        ng, avg_t = len(lines), (float(tot_t) / float(len(lines))) if lines else 0.0
        print(
            f"[replay-logger] wrote {ng} games (avg {avg_t:.1f} turns/game, "
            f"{tot_cb} cert_bottom_seen, {tot_ov} overrides) -> {self.out_path}",
            flush=True,
        )
        return {
            "games_written": ng,
            "avg_turns": avg_t,
            "cert_bottom_seen": tot_cb,
            "overrides": tot_ov,
            "path": str(self.out_path),
        }
