"""Unit tests for Wave-146C Multi-Eval Continuous Refill Queue (`hydra3_v8/eval_queue_tpu.py`).

Verifies Mode A (multi-opponent), Mode B (multi-variant search sweep, same-seed & different-seed),
immediate per-job retirement + pool release, global pause deadlock prevention, `_MultiPoolRouter`,
`_merge_opp_preps_many`, CLI/spec validation, and real C++ `_mahcu_tpu_ext.ExtEvalPool` parity.
"""

from __future__ import annotations

import gc
import json
import struct
import sys
import tempfile
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8._runtime import ensure_tpu_import_path  # noqa: E402
from hydra3_v8.eval_queue_tpu import (  # noqa: E402
    DEFAULT_P2_BUCKETS,
    EvalJobSpec,
    _merge_mortal_p2_many,
    _merge_opp_preps_many,
    _MultiPoolRouter,
    build_queue_arg_parser,
    load_jobs_json,
    run_eval_queue,
)
from hydra3_v8.search_v8_tpu import V8SearchConfig, V8SearchEngine, V8SearchTelemetry  # noqa: E402


def _assert_raises(
    exc_type: type[BaseException], match: str, fn: Any, *args: Any, **kw: Any
) -> None:
    try:
        fn(*args, **kw)
    except exc_type as exc:
        if match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {exc!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _make_valid_vgrp_file(path: Path) -> Path:
    hdr = b"H3GRP2\x00\x00" + struct.pack("<5I", 1, 25, 128, 128, 24)
    rng = np.random.default_rng(146)
    payload = rng.normal(0.0, 0.02, size=(22936,)).astype("<f4").tobytes()
    path.write_bytes(hdr + payload)
    assert path.stat().st_size == 91772
    return path


@dataclass(frozen=True)
class _MockHeroCfg:
    preset: str = "14m"
    width: int = 256
    wire_version: int = 6
    directed_graph_bias: bool = False


def _make_mock_models(*, width: int = 256, wave_cap: int = 512) -> Any:
    """Lightweight deterministic CPU models bundle compatible with `run_eval_queue`."""
    buckets = (24, 48, 96, 128, 256, wave_cap)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    def _root_jit(
        _hp: Any,
        tok: Any,
        ev: Any,
        el: Any,
        db: Any,
        lc: Any,
        *_extra: Any,
    ) -> dict[str, np.ndarray]:
        del ev, db
        b_sz = int(np.asarray(tok).shape[0])
        tok_a = np.asarray(tok, dtype=np.uint16)
        el_a = np.asarray(el, dtype=np.int32)
        lc_a = np.asarray(lc, dtype=np.int32)
        logits = np.full((b_sz, 32), -8.0, dtype=np.float32)
        for i in range(b_sz):
            sig = int(tok_a[i, 0, 0]) + 7 * int(el_a[i])
            k_leg = max(1, min(32, int(lc_a[i])))
            # Produce tight top-2 margin on ~60% of decision turns so search engages reliably.
            if k_leg >= 4 and (sig % 5) != 0:
                logits[i, 0] = 1.15
                logits[i, 1] = 1.05
                logits[i, 2] = 0.85
                logits[i, 3] = 0.40
            elif k_leg >= 2:
                logits[i, 0] = 5.0
                logits[i, 1] = 0.0
            else:
                logits[i, 0] = 1.0
        b1 = np.full((b_sz, 4, 37), 0.25, dtype=np.float32)
        b2w = np.full((b_sz, 3, 34), 0.12, dtype=np.float32)
        b2d = np.full((b_sz, 3, 34), 0.15, dtype=np.float32)
        return {
            "action_logits": logits,
            "b1_probs": b1,
            "b2_wait_probs": b2w,
            "b2_danger_probs": b2d,
        }

    def _roll_jit(_inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
        b_sz = int(np.asarray(flat_u32).size) // 2
        return np.zeros((b_sz,), dtype=np.int32)

    pc = _MockHeroCfg(width=width)
    return types.SimpleNamespace(
        dev=types.SimpleNamespace(platform="cpu"),
        sharding=None,
        is_cpu=True,
        hero_cfg=pc,
        hero_meta={},
        hero_raw={},
        hero_fwd_p={},
        hero_ops={},
        portfolio_cfgs=(pc,),
        portfolio_infs=("p0",),
        jits_by_cfg={pc: dict.fromkeys(buckets, _roll_jit)},
        pub_splits=pub_splits,
        rollout_buckets=buckets,
        wave_cap=wave_cap,
        root_jit=_root_jit,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        infonce_meta=None,
        b2_is_nwm=False,
        sb_actor_jit=_root_jit,
        infonce_indexed_jit=None,
        portfolio_bound_jits=(),
        fused_portfolio_jits={},
        packed_tok_pub=False,
    )


class _FaithfulMockExtPool:
    """C++-faithful multi-cohort `ExtEvalPool` mock with pause/unpause, Pass-2, AIVAT, and combat."""

    def __init__(
        self,
        *,
        batch_per_cohort: int,
        num_cohorts: int,
        opp_type: str,
        turns_per_game: int = 6,
    ) -> None:
        self.batch_per_cohort = int(batch_per_cohort)
        self.num_cohorts = int(num_cohorts)
        self.opp_type = str(opp_type)
        self.turns_per_game = int(turns_per_game)
        self.packed_mortal = opp_type == "mortal0308"
        self.epsilon_rel_attr = opp_type == "epsilon760"
        self.epsilon_2d_pack = False
        self.epsilon_force_max_bucket = opp_type == "epsilon760"
        self.cohorts: list[dict[str, Any]] = []
        self._seed = 91000
        self._total_games = 0
        self._bidirectional = True
        self._dir_quads = 0
        self._next_queue: list[tuple[int, int, int]] = []
        self._quad_p: dict[int, list[np.ndarray]] = {0: [], 1: []}
        self._quad_sc: dict[int, list[float]] = {0: [], 1: []}
        self._quad_cv: dict[int, list[np.ndarray]] = {0: [], 1: []}
        self._quad_done_cnt: dict[tuple[int, int], int] = {}
        self._quad_accum_p: dict[tuple[int, int], np.ndarray] = {}
        self._quad_accum_sc: dict[tuple[int, int], float] = {}
        self._quad_accum_cv: dict[tuple[int, int], np.ndarray] = {}
        self._combat = [np.zeros((31,), dtype=np.int64), np.zeros((31,), dtype=np.int64)]
        self._games_finished = 0
        self.p2_checks = 0
        self.unpause_calls = 0

    def reset_ext_eval(
        self,
        *,
        seed: int,
        total_games: int,
        bidirectional: bool = True,
        indep_dir_seeds: bool = True,
        use_aivat: bool = True,
        opp_type: str = "mortal0308",
        **_kw: Any,
    ) -> None:
        del indep_dir_seeds, use_aivat, opp_type
        self._seed = int(seed)
        self._bidirectional = bool(bidirectional)
        dir_games = (
            max(4, (int(total_games) + 1) // 2) if bidirectional else max(1, int(total_games))
        )
        self._dir_quads = max(1, (dir_games + 3) // 4)
        self._total_games = self._dir_quads * (2 if bidirectional else 1) * 4
        self._next_queue = []
        dirs = (0, 1) if bidirectional else (0,)
        for d in dirs:
            for q in range(self._dir_quads):
                for s in range(4):
                    self._next_queue.append((d, q, s))
        self._quad_p = {
            0: [np.zeros(4, dtype=np.float64) for _ in range(self._dir_quads)],
            1: [
                np.zeros(4, dtype=np.float64)
                for _ in range(self._dir_quads if bidirectional else 0)
            ],
        }
        self._quad_sc = {
            0: [0.0] * self._dir_quads,
            1: [0.0] * (self._dir_quads if bidirectional else 0),
        }
        self._quad_cv = {
            0: [np.zeros(20, dtype=np.float64) for _ in range(self._dir_quads)],
            1: [
                np.zeros(20, dtype=np.float64)
                for _ in range(self._dir_quads if bidirectional else 0)
            ],
        }
        self._quad_done_cnt = {}
        self._quad_accum_p = {}
        self._quad_accum_sc = {}
        self._quad_accum_cv = {}
        self._combat = [np.zeros((31,), dtype=np.int64), np.zeros((31,), dtype=np.int64)]
        self._games_finished = 0
        self.cohorts = []
        for _ in range(self.num_cohorts):
            lanes: list[dict[str, Any] | None] = [
                self._pull_lane() for _ in range(self.batch_per_cohort)
            ]
            self.cohorts.append(
                {
                    "lanes": lanes,
                    "hero_nn_lanes": np.zeros((0,), dtype=np.int32),
                    "opp_nn_lanes": np.zeros((0,), dtype=np.int32),
                    "p2_lanes": np.zeros((0,), dtype=np.int32),
                }
            )

    def _pull_lane(self) -> dict[str, Any] | None:
        if not self._next_queue:
            return None
        d, q, s = self._next_queue.pop(0)
        # Slightly vary turns per game by (q, s) so games finish staggered like real Mahjong!
        tgt = max(3, self.turns_per_game + ((q + s) % 3) - 1)
        return {
            "dir": d,
            "quad": q,
            "seat": s,
            "step": 0,
            "target_steps": tgt,
            "paused": False,
            "score_acc": 0,
            "cv_acc": 0.0,
        }

    def _prep_cohort(self, c: int, hb: tuple[int, ...], ob: tuple[int, ...]) -> dict[str, Any]:
        coh = self.cohorts[c]
        lanes = coh["lanes"]
        hero_ls: list[int] = []
        opp_ls: list[int] = []
        n_alive = 0
        n_paused = 0
        for g, st in enumerate(lanes):
            if st is None:
                continue
            n_alive += 1
            if st["paused"]:
                n_paused += 1
                continue
            # Even steps -> Hero turn; odd steps -> Opponent turn.
            if (int(st["step"]) % 2) == 0:
                hero_ls.append(g)
            else:
                opp_ls.append(g)
        coh["hero_nn_lanes"] = np.asarray(hero_ls, dtype=np.int32)
        coh["opp_nn_lanes"] = np.asarray(opp_ls, dtype=np.int32)
        if n_alive == 0:
            return {"cohort_done": True, "n_alive": 0, "n_paused": 0, "n_hero": 0, "n_opp": 0}

        n_h = len(hero_ls)
        b_h = next((int(b) for b in hb if n_h <= int(b)), int(hb[-1])) if n_h > 0 else int(hb[0])
        tok = np.zeros((b_h, 39, 128), dtype=np.uint16)
        ev = np.zeros((b_h, 72), dtype=np.uint32)
        el = np.zeros((b_h,), dtype=np.int32)
        db = np.zeros((b_h, 32, 16), dtype=np.int8)
        lc = np.ones((b_h,), dtype=np.int32)
        for i, g in enumerate(hero_ls):
            st = lanes[g]
            assert st is not None
            sig = (
                self._seed + st["quad"] * 17 + st["dir"] * 7 + st["seat"] * 3 + st["step"]
            ) & 0x7FFF
            tok[i, 0, 0] = np.uint16(sig)
            # Mark some roots as S4W so both E1 and S4W accumulator buffers are exercised!
            if (st["quad"] + st["step"]) % 4 == 0:
                tok[i, 38, 107] = np.uint16(0x3F80)
            tok[i, 34, 8 + (st["seat"] & 3)] = np.uint16(0x3F80)
            el[i] = int(st["step"])
            lc[i] = 4
            for k in range(4):
                db[i, k, 1] = 1  # KIND_DISCARD
                db[i, k, 3] = k  # primary_face
        out: dict[str, Any] = {
            "cohort_done": False,
            "n_alive": n_alive,
            "n_paused": n_paused,
            "n_hero": n_h,
            "b_hero": b_h,
            "hero_nn_lanes": coh["hero_nn_lanes"].copy(),
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": ev,
            "hero_event_lens": el,
            "hero_desc_bk": db,
            "hero_legal_counts": lc,
        }
        n_o = len(opp_ls)
        b_o = next((int(b) for b in ob if n_o <= int(b)), int(ob[-1])) if n_o > 0 else int(ob[0])
        out["n_opp"] = n_o
        out["b_opp"] = b_o
        if n_o > 0:
            if self.opp_type == "mortal0308":
                obs_bin = np.zeros((b_o, 34, 24), dtype=np.uint32)
                obs_cont = np.zeros((b_o, 34, 12), dtype=np.float32)
                m46 = np.ones((b_o, 46), dtype=np.uint8)
                for i, g in enumerate(opp_ls):
                    st = lanes[g]
                    assert st is not None
                    obs_bin[i, 0, 0] = np.uint32(
                        (st["quad"] * 13 + st["seat"] * 5 + st["step"]) & 0xFF
                    )
                out["opp_obs_bin"] = obs_bin
                out["opp_obs_cont"] = obs_cont
                out["opp_mask46"] = m46
            elif self.opp_type == "v71":
                tok_v71 = np.zeros((b_o, 39, 96), dtype=np.uint16)
                cands_v71 = np.zeros((b_o, 32, 16), dtype=np.int8)
                nleg = np.full((b_o,), 4, dtype=np.int32)
                for i, g in enumerate(opp_ls):
                    st = lanes[g]
                    assert st is not None
                    tok_v71[i, 0, 0] = np.uint16((st["quad"] * 11 + st["seat"] + st["step"]) & 0xFF)
                out["opp_tokens"] = tok_v71
                out["opp_cands"] = cands_v71
                out["opp_n_legal"] = nleg
            elif self.opp_type == "epsilon760":
                rc = np.zeros((b_o, 21), dtype=np.int32)
                for i, g in enumerate(opp_ls):
                    st = lanes[g]
                    assert st is not None
                    rc[i, 0] = int((st["quad"] * 7 + st["seat"] + st["step"]) & 0xFF)
                out["opp_batch"] = {
                    "round_cat": rc,
                    "n_actions": np.full((b_o,), 4, dtype=np.int32),
                }
            else:
                out["opp_tok_pad128_u16"] = np.zeros((b_o, 39, 128), dtype=np.uint16)
                out["opp_events_u32"] = np.zeros((b_o, 72), dtype=np.uint32)
                out["opp_event_lens"] = np.zeros((b_o,), dtype=np.int32)
                out["opp_desc_bk"] = np.zeros((b_o, 32, 16), dtype=np.int8)
                out["opp_legal_counts"] = np.full((b_o,), 4, dtype=np.int32)
        return out

    def prepare_cohort_initial(
        self, c: int, hb: tuple[int, ...], ob: tuple[int, ...]
    ) -> dict[str, Any]:
        return self._prep_cohort(c, hb, ob)

    def get_hero_state_bytes_and_actions(
        self, c: int, slots: np.ndarray
    ) -> tuple[list[bytes], np.ndarray]:
        coh = self.cohorts[c]
        hl = coh["hero_nn_lanes"]
        sbs: list[bytes] = []
        aids = np.zeros((int(slots.size), 32), dtype=np.int32)
        for i, hs in enumerate(np.asarray(slots, dtype=np.int32).tolist()):
            g = int(hl[hs])
            st = coh["lanes"][g]
            assert st is not None
            # Encode immutable game identity in state bytes so search rollouts depend ONLY on state!
            uid = (st["quad"] << 24) | (st["dir"] << 23) | (st["seat"] << 20) | st["step"]
            sbs.append(
                struct.pack("<QII", uid, self._seed & 0xFFFFFFFF, st["score_acc"] & 0xFFFFFFFF)
            )
            aids[i, :4] = [10, 11, 12, 13]
        return sbs, aids

    def get_hero_root_uids(self, c: int, slots: np.ndarray) -> np.ndarray:
        coh = self.cohorts[c]
        hl = coh["hero_nn_lanes"]
        out = np.empty((int(slots.size),), dtype=np.uint64)
        for i, hs in enumerate(np.asarray(slots, dtype=np.int32).tolist()):
            st = coh["lanes"][int(hl[hs])]
            assert st is not None
            out[i] = np.uint64(
                (st["quad"] << 24) | (st["dir"] << 23) | (st["seat"] << 20) | st["step"]
            )
        return out

    def unpause_lanes_with_actions(
        self, c: int, lanes: np.ndarray, mahcu_actions: np.ndarray
    ) -> None:
        self.unpause_calls += 1
        coh = self.cohorts[c]
        for g, act in zip(lanes.tolist(), mahcu_actions.tolist()):
            st = coh["lanes"][int(g)]
            assert st is not None and st["paused"]
            st["paused"] = False
            self._apply_hero_step(coh, int(g), int(act) - 10)

    def _apply_hero_step(self, coh: dict[str, Any], g: int, cand_idx: int) -> None:
        st = coh["lanes"][g]
        assert st is not None
        st["score_acc"] += (cand_idx + 1) * 100
        st["cv_acc"] += 0.01 * float((cand_idx - 1) * ((st["seat"] % 2) * 2 - 1))
        st["step"] += 1
        self._combat[st["dir"]][0] += 1
        if cand_idx == 1:
            self._combat[st["dir"]][1] += 1
        if st["step"] >= st["target_steps"]:
            self._finish_lane(coh, g)

    def _finish_lane(self, coh: dict[str, Any], g: int) -> None:
        st = coh["lanes"][g]
        assert st is not None
        d, q, s = int(st["dir"]), int(st["quad"]), int(st["seat"])
        rank = int((st["score_acc"] // 100 + s + q) % 4)
        p_vec = np.zeros(4, dtype=np.float64)
        p_vec[rank] = 1.0
        key = (d, q)
        if key not in self._quad_accum_p:
            self._quad_accum_p[key] = np.zeros(4, dtype=np.float64)
            self._quad_accum_sc[key] = 0.0
            self._quad_accum_cv[key] = np.zeros(20, dtype=np.float64)
            self._quad_done_cnt[key] = 0
        self._quad_accum_p[key] += 0.25 * p_vec
        self._quad_accum_sc[key] += 0.25 * (25000.0 + float(st["score_acc"]))
        self._quad_accum_cv[key][0] += 0.25 * float(st["cv_acc"])
        self._quad_done_cnt[key] += 1
        if self._quad_done_cnt[key] == 4:
            self._quad_p[d][q] = self._quad_accum_p[key].copy()
            self._quad_sc[d][q] = self._quad_accum_sc[key]
            self._quad_cv[d][q] = self._quad_accum_cv[key].copy()
        self._games_finished += 1
        coh["lanes"][g] = self._pull_lane()

    def check_mortal_pass2(
        self, c: int, opp_act46: np.ndarray, p2_buckets: tuple[int, ...]
    ) -> dict[str, Any]:
        self.p2_checks += 1
        coh = self.cohorts[c]
        ol = coh["opp_nn_lanes"]
        p2_ls = [int(ol[i]) for i in range(int(ol.size)) if (int(opp_act46[i]) % 3) == 1]
        coh["p2_lanes"] = np.asarray(p2_ls, dtype=np.int32)
        n2 = len(p2_ls)
        if n2 == 0:
            return {"n_pass2": 0}
        b2 = next((int(b) for b in p2_buckets if n2 <= int(b)), int(p2_buckets[-1]))
        return {
            "n_pass2": n2,
            "b_pass2": b2,
            "obs_bin": np.zeros((b2, 34, 24), dtype=np.uint32),
            "obs_cont": np.zeros((b2, 34, 12), dtype=np.float32),
            "mask46": np.ones((b2, 46), dtype=np.uint8),
        }

    def _step_common(
        self,
        c: int,
        hero_idx: np.ndarray | None,
        opp_act: np.ndarray | None,
        p2_act: np.ndarray | None,
        hb: tuple[int, ...],
        ob: tuple[int, ...],
        allow_pause_neg1: bool = False,
    ) -> dict[str, Any]:
        coh = self.cohorts[c]
        if hero_idx is not None:
            for i, g in enumerate(coh["hero_nn_lanes"].tolist()):
                act = int(hero_idx[i])
                st = coh["lanes"][int(g)]
                if st is None:
                    continue
                if act < 0:
                    if not allow_pause_neg1:
                        raise RuntimeError("Got -1 hero action with allow_pause_neg1=False")
                    st["paused"] = True
                else:
                    self._apply_hero_step(coh, int(g), act)
        p2_map: dict[int, int] = {}
        if p2_act is not None:
            for i, g in enumerate(coh["p2_lanes"].tolist()):
                p2_map[int(g)] = int(p2_act[i])
        if opp_act is not None:
            for i, g in enumerate(coh["opp_nn_lanes"].tolist()):
                st = coh["lanes"][int(g)]
                if st is None:
                    continue
                eff_o = p2_map.get(int(g), int(opp_act[i]))
                st["score_acc"] += (eff_o & 3) * 10
                st["step"] += 1
                self._combat[st["dir"]][3] += 1 if (eff_o & 1) else 0
                if st["step"] >= st["target_steps"]:
                    self._finish_lane(coh, int(g))
        return self._prep_cohort(c, hb, ob)

    def step_and_prepare_mortal(
        self,
        c: int,
        h: np.ndarray | None,
        o: np.ndarray | None,
        p2: np.ndarray | None,
        hb: tuple[int, ...],
        ob: tuple[int, ...],
        allow_pause_neg1: bool = False,
    ) -> dict[str, Any]:
        return self._step_common(c, h, o, p2, hb, ob, allow_pause_neg1=allow_pause_neg1)

    def step_and_prepare_v71(
        self,
        c: int,
        h: np.ndarray | None,
        o: np.ndarray | None,
        hb: tuple[int, ...],
        ob: tuple[int, ...],
        allow_pause_neg1: bool = False,
    ) -> dict[str, Any]:
        return self._step_common(c, h, o, None, hb, ob, allow_pause_neg1=allow_pause_neg1)

    def step_and_prepare_epsilon(
        self,
        c: int,
        h: np.ndarray | None,
        o: np.ndarray | None,
        hb: tuple[int, ...],
        ob: tuple[int, ...],
        allow_pause_neg1: bool = False,
    ) -> dict[str, Any]:
        return self._step_common(c, h, o, None, hb, ob, allow_pause_neg1=allow_pause_neg1)

    def step_and_prepare_v72(
        self,
        c: int,
        h: np.ndarray | None,
        o: np.ndarray | None,
        hb: tuple[int, ...],
        ob: tuple[int, ...],
        allow_pause_neg1: bool = False,
    ) -> dict[str, Any]:
        return self._step_common(c, h, o, None, hb, ob, allow_pause_neg1=allow_pause_neg1)

    def get_finished_quad_aivat_and_combat(self) -> dict[str, Any]:
        return {
            "quads_1v3_p": np.asarray(self._quad_p[0], dtype=np.float64),
            "quads_1v3_score": np.asarray(self._quad_sc[0], dtype=np.float64),
            "quads_1v3_cv": np.asarray(self._quad_cv[0], dtype=np.float64),
            "quads_3v1_p": np.asarray(self._quad_p[1], dtype=np.float64)
            if self._bidirectional
            else np.empty((0, 4), dtype=np.float64),
            "quads_3v1_score": np.asarray(self._quad_sc[1], dtype=np.float64)
            if self._bidirectional
            else np.empty((0,), dtype=np.float64),
            "quads_3v1_cv": np.asarray(self._quad_cv[1], dtype=np.float64)
            if self._bidirectional
            else np.empty((0, 20), dtype=np.float64),
            "combat_1v3": self._combat[0].copy(),
            "combat_3v1": self._combat[1].copy(),
            "games_finished": int(self._games_finished),
            "games_timed_out": 0,
        }


class _DeterministicMockOppAdapter:
    """Deterministic CPU opponent adapter (distinct per `tag`) supporting Mortal Pass-2 & Epsilon."""

    def __init__(self, opp_type: str, tag: int) -> None:
        self.opp_type = opp_type
        self.tag = int(tag)
        self.use_pallas = False
        self.use_packed_mortal = True
        self.calls = 0

    def put_and_launch(self, prep: dict[str, Any], _is_cpu: bool) -> np.ndarray:
        self.calls += 1
        n = int(prep.get("n_opp", 0))
        if self.opp_type == "mortal0308":
            key_arr = np.asarray(prep["opp_obs_bin"])[:n, 0, 0].astype(np.int32)
            return ((key_arr + self.tag) % 4).astype(np.int32)
        if self.opp_type == "v71":
            key_arr = np.asarray(prep["opp_tokens"])[:n, 0, 0].astype(np.int32)
            return ((key_arr + self.tag) % 4).astype(np.int32)
        if self.opp_type == "epsilon760":
            key_arr = np.asarray(prep["opp_batch"]["round_cat"])[:n, 0].astype(np.int32)
            return ((key_arr + self.tag) % 4).astype(np.int32)
        return np.full((n,), self.tag % 4, dtype=np.int32)

    def launch_mortal_p2(self, p2: dict[str, Any], _is_cpu: bool) -> np.ndarray:
        n2 = int(p2.get("n_pass2", 0))
        return np.full((n2,), (self.tag + 2) % 4, dtype=np.int32)


class _DeterministicMockSearchMext:
    """Stateless per-root-seed deterministic mock for defensive_mis + physics + rank_cube."""

    def sample_conserved_worlds_b1_b2_batch(
        self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, seed: int = 1, **_kw: Any
    ) -> dict[str, Any]:
        g = len(sb_list)
        worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
        for r, sb in enumerate(sb_list):
            uid = struct.unpack("<Q", sb[:8])[0]
            rng = np.random.default_rng((int(seed) ^ int(uid) ^ (r * 0x9E3779B9)) & ((1 << 64) - 1))
            worlds[r, :, 0, 0] = rng.integers(1, 200, size=(K,), dtype=np.uint8)
        return {
            "worlds_4x37": worlds,
            "world_valid": np.ones((g, K), dtype=np.uint8),
            "log_lik_delta": np.zeros((g, K), dtype=np.float32),
            "raw_riichi_invalid": 0,
        }

    def sample_defensive_mis_worlds_batch(
        self,
        _sp: Any,
        sb_list: list[bytes],
        *_a: Any,
        k_ordinary: int = 32,
        k_marked_ron: int = 16,
        k_marked_hv: int = 16,
        seed: int = 1,
        root_seeds_u64: np.ndarray | None = None,
        **_kw: Any,
    ) -> dict[str, Any]:
        g = len(sb_list)
        k_tot = int(k_ordinary) + int(k_marked_ron) + int(k_marked_hv)
        worlds = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
        lw_mis = np.zeros((g, k_tot), dtype=np.float64)
        for r in range(g):
            r_seed = int(root_seeds_u64[r]) if root_seeds_u64 is not None else int(seed) + r
            rng = np.random.default_rng(r_seed & ((1 << 64) - 1))
            worlds[r, :, 0, 0] = rng.integers(1, 250, size=(k_tot,), dtype=np.uint8)
            lw_mis[r] = rng.normal(0.0, 0.15, size=(k_tot,))
        return {
            "worlds_4x37": worlds,
            "world_valid": np.ones((g, k_tot), dtype=np.uint8),
            "log_w_mis_f64": lw_mis,
            "log_w_base_f64": np.zeros((g, k_tot), dtype=np.float64),
            "branch_id_u8": np.zeros((g, k_tot), dtype=np.uint8),
            "in_e_u8": np.ones((g, k_tot), dtype=np.uint8),
            "in_v_u8": np.zeros((g, k_tot), dtype=np.uint8),
            "p_e_f64": np.full((g,), 0.5, dtype=np.float64),
            "p_v_f64": np.full((g,), 0.25, dtype=np.float64),
            "target_seat_i32": np.ones((g,), dtype=np.int32),
            "raw_riichi_invalid": 0,
            "dead_end_count": 0,
        }

    def compute_world_physics_batch(
        self,
        _sp: Any,
        sb_list: list[bytes],
        worlds: np.ndarray,
        _wv: np.ndarray,
        _flag: bool = True,
    ) -> np.ndarray:
        del sb_list, _flag
        g, k = int(worlds.shape[0]), int(worlds.shape[1])
        phys = np.zeros((g, k, 3, 4), dtype=np.uint32)
        phys[:, :, 0, 0] = worlds[:, :, 0, 0].astype(np.uint32)
        return phys


class _DeterministicMockSearchPool:
    """Stateless per-(root_uid, world, cand_act, wave_seed) search pool with `leaf_util4`."""

    def __init__(self) -> None:
        self.num_slots = 6
        self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
        self.shared_waves_seen = 0
        self.max_roots_in_wave = 0

    def load_vgrp(self, _path: str) -> None:
        return None

    def load_stage2_wave_ragged(
        self,
        sid: int,
        sb_w: list[bytes],
        w_arr: np.ndarray,
        pair_root_local: np.ndarray,
        pair_cand_act_id: np.ndarray,
        **kw: Any,
    ) -> int:
        k_w = int(w_arr.shape[1])
        n_p = int(pair_cand_act_id.size)
        n_l = n_p * k_w
        wave_seed = int(kw.get("wave_seed", 1))
        src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
        copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
        self.shared_waves_seen += 1
        self.max_roots_in_wave = max(self.max_roots_in_wave, len(sb_w))

        lu = np.zeros((n_l,), dtype=np.float32)
        lu4 = np.zeros((n_l, 4), dtype=np.float32)
        rseats = np.zeros((n_l,), dtype=np.int32)
        for p_i in range(n_p):
            rl = int(pair_root_local[p_i])
            act_id = int(pair_cand_act_id[p_i]) - 10
            uid = int(struct.unpack("<Q", sb_w[rl][:8])[0])
            seat_r = (uid >> 20) & 3
            for j in range(k_w):
                lane = p_i * k_w + j
                kw_g = int(src_kw[rl, j])
                c_id = int(copy_idx[rl, j])
                w_sig = int(w_arr[rl, j, 0, 0])
                h = (
                    (wave_seed ^ (uid * 2654435761) ^ (c_id * 17) ^ (kw_g * 31) ^ w_sig) & 0xFFFF
                ) / 65535.0
                # Make cand 1 slightly beat cand 0 on Hero EV, while leaking strongly to Opp 1
                # so Mode B `tau` / `mp_pikl_leak_weight` / `margin_gate_tau_m` genuinely diverge!
                hero_bonus = 0.08 if act_id == 1 else (0.04 if act_id == 2 else 0.0)
                opp1_leak = 0.35 if act_id == 1 else (0.05 if act_id == 2 else 0.0)
                val_h = float(hero_bonus + 0.05 * (h - 0.5))
                lu[lane] = np.float32(val_h)
                lu4[lane, 0] = np.float32(val_h)
                lu4[lane, 1] = np.float32(opp1_leak + 0.02 * h)
                lu4[lane, 2] = np.float32(-0.5 * opp1_leak)
                lu4[lane, 3] = np.float32(-0.5 * opp1_leak - val_h)
                rseats[lane] = int(seat_r)
        self.slots[sid] = {
            "active": np.ones((n_l,), dtype=np.uint8),
            "latched": np.zeros((n_l,), dtype=np.uint8),
            "leaf_util": lu,
            "leaf_util4": lu4,
            "root_seat": rseats,
            "ply": 0,
        }
        return n_l

    def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
        del sid
        return np.zeros((int(bucket) * 2,), dtype=np.uint32)

    def pack_slot_flat_pub_indexed_u32(
        self, sid: int, _lane_ids: np.ndarray, bucket: int
    ) -> np.ndarray:
        del sid
        return np.zeros((int(bucket) * 2,), dtype=np.uint32)

    def step_wave(self, sid: int, _acts: np.ndarray, **_kw: Any) -> int:
        st = self.slots[sid]
        st["ply"] += 1
        st["active"][:] = 0
        st["latched"][:] = 1
        return 0

    def get_slot_views(self, sid: int) -> dict[str, Any]:
        return self.slots[sid]


def _assert_job_summaries_bit_exact(
    queued: dict[str, Any], standalone: dict[str, Any], label: str
) -> None:
    for key in (
        "games_completed",
        "quads_completed",
        "decision_turns",
        "forced_turns",
        "hard_turns",
        "search_overrides",
        "latched_lanes",
        "total_lanes",
        "open_leaf_vgrp_evals",
        "mp_pikl_roots",
        "mp_pikl_stoch_flips",
        "margin_gate_roots",
        "margin_gate_blocks",
        "ggse_roots",
        "mis_roots",
        "cube_ess_roots",
    ):
        assert queued.get(key) == standalone.get(key), (
            f"{label}: mismatch on {key}: queued={queued.get(key)!r} != standalone={standalone.get(key)!r}"
        )
    for key in (
        "arena_pl120",
        "arena_pl_raw",
        "mean_score",
        "ess_ratio",
        "jensen_gap",
        "crn_se",
    ):
        np.testing.assert_allclose(
            float(queued[key]),
            float(standalone[key]),
            atol=1.0e-12,
            err_msg=f"{label}: float mismatch on {key}",
        )
    for list_k in (
        "rank_rates",
        "quad_pl120_net",
        "quad_raw_pl120_net",
        "quad_pl120_1v3",
        "quad_pl120_3v1_opp",
    ):
        if list_k in standalone:
            np.testing.assert_allclose(
                queued[list_k], standalone[list_k], atol=1.0e-12, err_msg=f"{label}: {list_k}"
            )
    assert queued["combat"] == standalone["combat"], f"{label}: combat mismatch"
    assert queued.get("combat_3v1") == standalone.get("combat_3v1"), f"{label}: combat_3v1 mismatch"


def test_eval_job_spec_and_cli_validation() -> None:
    """Verify `EvalJobSpec`, `load_jobs_json`, and `build_queue_arg_parser` validation."""
    base = V8SearchConfig(
        cand_ckpt="hero.st", opp_ckpt="__queue__", wire_version=8, packed_tok_pub=True
    )
    j_default = EvalJobSpec(
        name="mortal", opp_type="mortal0308", opp_ckpt="m.pth", games=2048, cohort_batch=512
    )
    j_default.validate()
    assert j_default.resolved_num_cohorts() == 4
    assert j_default.expected_games() == 2048
    assert j_default.opp_key() == ("mortal0308", "m.pth", False)

    j_h711 = EvalJobSpec(
        name="h711", opp_type="hydra711", opp_ckpt="h711.st", games=1024, cohort_batch=512
    )
    j_h711.validate()
    assert j_h711.ext_opp_type() == "v71"
    assert j_h711.resolved_num_cohorts() == 2

    _assert_raises(
        ValueError,
        "non-empty",
        EvalJobSpec(name="", opp_type="mortal0308", opp_ckpt="m.pth").validate,
    )
    _assert_raises(
        ValueError, "opp_type", EvalJobSpec(name="x", opp_type="badbot", opp_ckpt="m.pth").validate
    )
    _assert_raises(
        ValueError, "opp_ckpt", EvalJobSpec(name="x", opp_type="mortal0308", opp_ckpt="").validate
    )
    _assert_raises(
        ValueError,
        "cohort_batch",
        EvalJobSpec(name="x", opp_type="mortal0308", opp_ckpt="m.pth", cohort_batch=6).validate,
    )
    _assert_raises(
        ValueError,
        "games",
        EvalJobSpec(
            name="x", opp_type="mortal0308", opp_ckpt="m.pth", games=12, cohort_batch=4
        ).validate,
    )
    _assert_raises(
        ValueError,
        "num_cohorts",
        EvalJobSpec(
            name="x",
            opp_type="mortal0308",
            opp_ckpt="m.pth",
            games=16,
            cohort_batch=4,
            num_cohorts=9,
        ).validate,
    )
    _assert_raises(
        TypeError,
        "search_overrides",
        EvalJobSpec.from_dict,
        {"name": "x", "opp_type": "mortal0308", "opp_ckpt": "m.pth", "search_overrides": ["bad"]},
        base_cfg=base,
    )
    _assert_raises(
        ValueError,
        "Unknown search_overrides",
        EvalJobSpec.from_dict,
        {
            "name": "x",
            "opp_type": "mortal0308",
            "opp_ckpt": "m.pth",
            "search_overrides": {"not_a_field": 1},
        },
        base_cfg=base,
    )

    with tempfile.TemporaryDirectory() as td:
        jf = Path(td) / "jobs.json"
        jf.write_text(
            json.dumps(
                [
                    {
                        "name": "mortal",
                        "opp_type": "mortal0308",
                        "opp_ckpt": "m.pth",
                        "games": 2048,
                    },
                    {
                        "name": "arm2",
                        "opp_type": "hydra711",
                        "opp_ckpt": "h.st",
                        "games": 1024,
                        "seed": 92000,
                        "search_overrides": {
                            "tau": 0.06,
                            "mp_pikl_tau": 0.12,
                            "mp_pikl_leak_weight": 0.2,
                        },
                    },
                ]
            ),
            encoding="utf-8",
        )
        ap = build_queue_arg_parser()
        ns = ap.parse_args(
            [
                "--cand-ckpt",
                "hero.st",
                "--wire-version",
                "8",
                "--packed-tok-pub",
                "--jobs-json",
                str(jf),
                "--watermark",
                "1536",
            ]
        )
        d = vars(ns)
        assert d.pop("jobs_json") == str(jf)
        assert d.pop("watermark") == 1536
        d.pop("max_ticks")
        d.pop("summary_out")
        parsed_base = V8SearchConfig(**d)
        assert parsed_base.packed_tok_pub is True
        loaded = load_jobs_json(jf, parsed_base)
        assert len(loaded) == 2
        assert loaded[0].resolved_num_cohorts() == 4
        assert loaded[1].search_cfg is not None
        assert loaded[1].search_cfg.tau == 0.06 and loaded[1].search_cfg.mp_pikl_leak_weight == 0.2

    # Shared model mismatch must fail fast before launching queue.
    bad_job = EvalJobSpec(
        name="mismatch",
        opp_type="mortal0308",
        opp_ckpt="m.pth",
        games=16,
        cohort_batch=8,
        search_cfg=V8SearchConfig(
            cand_ckpt="other_hero.st", opp_ckpt="m.pth", wire_version=8, packed_tok_pub=True
        ),
    )
    _assert_raises(ValueError, "shared field cand_ckpt", run_eval_queue, base, [bad_job])


def test_multi_pool_router_and_merge_opp_preps_many() -> None:
    """Verify `_MultiPoolRouter` VC routing and `_merge_opp_preps_many` / `_merge_mortal_p2_many`."""
    router = _MultiPoolRouter()
    seen: list[tuple[str, int, int]] = []

    class _DummyPool:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def get_hero_state_bytes_and_actions(
            self, c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            seen.append(("sb", self.pid, c))
            return [b"x"] * int(slots.size), np.zeros((int(slots.size), 32), dtype=np.int32)

        def get_hero_root_uids(self, c: int, slots: np.ndarray) -> np.ndarray:
            seen.append(("uid", self.pid, c))
            return np.arange(int(slots.size), dtype=np.uint64) + np.uint64(self.pid * 100 + c)

        def unpause_lanes_with_actions(self, c: int, lanes: np.ndarray, acts: np.ndarray) -> None:
            del lanes, acts
            seen.append(("unp", self.pid, c))

    router.register_pool(0, _DummyPool(0))
    router.register_pool(2, _DummyPool(2))
    router.get_hero_state_bytes_and_actions(0 * 8 + 3, np.array([0], dtype=np.int32))
    uids2 = router.get_hero_root_uids(2 * 8 + 1, np.array([0, 1], dtype=np.int32))
    assert uids2 is not None and uids2.tolist() == [201, 202]
    router.unpause_lanes_with_actions(
        2 * 8 + 2, np.array([0], dtype=np.int32), np.array([10], dtype=np.int32)
    )
    assert seen == [("sb", 0, 3), ("uid", 2, 1), ("unp", 2, 2)]
    router.unregister_pool(0)
    assert not router.has_pool(0) and router.has_pool(2)
    _assert_raises(
        KeyError,
        "no active pool",
        router.get_hero_state_bytes_and_actions,
        0,
        np.array([0], dtype=np.int32),
    )

    # `_merge_opp_preps_many`: 3 packed Mortal cohorts (400+500+400 = 1300 > 1152 -> 2 chunks: 900, 400).
    buckets = (32, 64, 128, 256, 384, 512, 640, 1024, 1152)
    mk_m = lambda n, v: {
        "n_opp": n,
        "opp_obs_bin": np.full((n, 34, 24), v, dtype=np.uint32),
        "opp_obs_cont": np.full((n, 34, 12), float(v), dtype=np.float32),
        "opp_mask46": np.ones((n, 46), dtype=np.uint8),
    }
    chunks_m = _merge_opp_preps_many(
        [(0, mk_m(400, 1)), (1, mk_m(500, 2)), (2, mk_m(400, 3))], "mortal0308", buckets
    )
    assert len(chunks_m) == 2
    assert chunks_m[0][0]["n_opp"] == 900 and chunks_m[0][0]["b_opp"] == 1024
    assert chunks_m[0][1] == [(0, 0, 400), (1, 400, 500)]
    assert (
        int(chunks_m[0][0]["opp_obs_bin"][0, 0, 0]) == 1
        and int(chunks_m[0][0]["opp_obs_bin"][400, 0, 0]) == 2
    )
    assert chunks_m[1][1] == [(2, 0, 400)]

    # v71 with `v71_cand_words_u32` (4, B, 32) merges cleanly along axis 1.
    mk_71 = lambda n, v: {
        "n_opp": n,
        "opp_tokens": np.full((n, 39, 96), v, dtype=np.uint16),
        "opp_cands": np.full((n, 32, 16), v, dtype=np.int8),
        "opp_n_legal": np.full((n,), 4, dtype=np.int32),
        "v71_cand_words_u32": np.full((4, n, 32), v, dtype=np.uint32),
    }
    chunks_71 = _merge_opp_preps_many([(0, mk_71(20, 5)), (1, mk_71(30, 9))], "v71", buckets)
    assert len(chunks_71) == 1 and chunks_71[0][0]["b_opp"] == 64
    assert chunks_71[0][0]["v71_cand_words_u32"].shape == (4, 64, 32)
    assert int(chunks_71[0][0]["v71_cand_words_u32"][0, 19, 0]) == 5
    assert int(chunks_71[0][0]["v71_cand_words_u32"][0, 20, 0]) == 9

    # `_merge_mortal_p2_many` splits cleanly at 128 cap.
    mk_p2 = lambda n, v: {
        "n_pass2": n,
        "obs_bin": np.full((n, 34, 24), v, dtype=np.uint32),
        "obs_cont": np.zeros((n, 34, 12), dtype=np.float32),
        "mask46": np.ones((n, 46), dtype=np.uint8),
    }
    p2_ch = _merge_mortal_p2_many(
        [(0, mk_p2(70, 1)), (1, mk_p2(50, 2)), (2, mk_p2(40, 3))], DEFAULT_P2_BUCKETS
    )
    assert (
        len(p2_ch) == 2
        and p2_ch[0][0]["b_pass2"] == 128
        and p2_ch[0][1] == [(0, 0, 70), (1, 70, 50)]
    )
    assert p2_ch[1][1] == [(2, 0, 40)]


def test_mode_a_bit_exact_parity_and_telemetry_isolation() -> None:
    """Mode A: Chained [Mortal, H711, Epsilon] == Standalone per-job with 0 mismatches."""
    with tempfile.TemporaryDirectory() as td:
        vgrp_p = _make_valid_vgrp_file(Path(td) / "vgrp.bin")
        base_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=6,
            hard_root_accum_max_ticks=4,
        )
        jobs = [
            EvalJobSpec(
                name="mortal",
                opp_type="mortal0308",
                opp_ckpt="m.pth",
                games=16,
                seed=91000,
                cohort_batch=8,
                num_cohorts=2,
            ),
            EvalJobSpec(
                name="h711",
                opp_type="hydra711",
                opp_ckpt="h.st",
                games=16,
                seed=92000,
                cohort_batch=8,
                num_cohorts=2,
            ),
            EvalJobSpec(
                name="eps",
                opp_type="epsilon760",
                opp_ckpt="e.st",
                games=16,
                seed=91000,
                cohort_batch=8,
                num_cohorts=2,
            ),
        ]

        def _run_jobs(job_list: list[EvalJobSpec], wm: int) -> list[dict[str, Any]]:
            adapters = {
                ("mortal0308", "m.pth", False): _DeterministicMockOppAdapter("mortal0308", 1),
                ("v71", "h.st", False): _DeterministicMockOppAdapter("v71", 2),
                ("epsilon760", "e.st", False): _DeterministicMockOppAdapter("epsilon760", 3),
            }
            return run_eval_queue(
                base_cfg,
                job_list,
                watermark=wm,
                models_override=_make_mock_models(),
                search_pool_override=_DeterministicMockSearchPool(),
                opp_adapters_override=adapters,
                pool_factory_override=lambda _jid, spec, _ec, _adp: _FaithfulMockExtPool(
                    batch_per_cohort=spec.cohort_batch,
                    num_cohorts=spec.resolved_num_cohorts(),
                    opp_type=spec.ext_opp_type(),
                    turns_per_game=6,
                ),
                mext_override=_DeterministicMockSearchMext(),
                vgrp_path_override=vgrp_p,
            )

        chained = _run_jobs(jobs, wm=12)
        assert len(chained) == 3
        for idx, job in enumerate(jobs):
            standalone = _run_jobs([job], wm=16)[0]
            assert (
                chained[idx]["hard_turns"] > 0
                and chained[idx]["mis_roots"] == chained[idx]["hard_turns"]
            )
            _assert_job_summaries_bit_exact(chained[idx], standalone, f"ModeA[{job.name}]")


def test_mode_b_bit_exact_parity_same_and_different_seeds() -> None:
    """Mode B: multi-variant search sweep sharing 1 rollout wave matches Standalone 0-ULP."""
    with tempfile.TemporaryDirectory() as td:
        vgrp_p = _make_valid_vgrp_file(Path(td) / "vgrp.bin")
        base_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=8,
            hard_root_accum_max_ticks=4,
        )
        v0_cfg = base_cfg
        v1_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="m.pth",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            mp_pikl_tau=0.06,
            mp_pikl_leak_weight=0.40,
            mp_pikl_deterministic=False,
            hard_root_accum_min=8,
            hard_root_accum_max_ticks=4,
        )
        v2_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="m.pth",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=False,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            margin_gate_tau_m=0.01,
            hard_root_accum_min=8,
            hard_root_accum_max_ticks=4,
        )

        # Same-seed paired Mode B (v0 + v1 share ONE rollout wave!) AND different-seed Mode B (v0 + v2).
        for label, jobs_b in (
            (
                "same_seed",
                [
                    EvalJobSpec(
                        name="v0_ref",
                        opp_type="mortal0308",
                        opp_ckpt="m.pth",
                        games=16,
                        seed=91000,
                        cohort_batch=8,
                        num_cohorts=2,
                        search_cfg=v0_cfg,
                    ),
                    EvalJobSpec(
                        name="v1_mppikl",
                        opp_type="mortal0308",
                        opp_ckpt="m.pth",
                        games=16,
                        seed=91000,
                        cohort_batch=8,
                        num_cohorts=2,
                        search_cfg=v1_cfg,
                    ),
                ],
            ),
            (
                "diff_seed",
                [
                    EvalJobSpec(
                        name="v0_s91",
                        opp_type="mortal0308",
                        opp_ckpt="m.pth",
                        games=16,
                        seed=91000,
                        cohort_batch=8,
                        num_cohorts=2,
                        search_cfg=v0_cfg,
                    ),
                    EvalJobSpec(
                        name="v2_mg_s95",
                        opp_type="mortal0308",
                        opp_ckpt="m.pth",
                        games=16,
                        seed=95000,
                        cohort_batch=8,
                        num_cohorts=2,
                        search_cfg=v2_cfg,
                    ),
                ],
            ),
        ):
            sp_chained = _DeterministicMockSearchPool()

            def _run_b(jlist: list[EvalJobSpec], sp_obj: Any, wm: int) -> list[dict[str, Any]]:
                adp_map = {
                    ("mortal0308", "m.pth", False): _DeterministicMockOppAdapter("mortal0308", 5)
                }
                return run_eval_queue(
                    base_cfg,
                    jlist,
                    watermark=wm,
                    models_override=_make_mock_models(),
                    search_pool_override=sp_obj,
                    opp_adapters_override=adp_map,
                    pool_factory_override=lambda _jid, spec, _ec, _adp: _FaithfulMockExtPool(
                        batch_per_cohort=spec.cohort_batch,
                        num_cohorts=spec.resolved_num_cohorts(),
                        opp_type=spec.ext_opp_type(),
                        turns_per_game=6,
                    ),
                    mext_override=_DeterministicMockSearchMext(),
                    vgrp_path_override=vgrp_p,
                )

            chained_b = _run_b(jobs_b, sp_chained, wm=24)
            s0 = _run_b([jobs_b[0]], _DeterministicMockSearchPool(), wm=16)[0]
            s1 = _run_b([jobs_b[1]], _DeterministicMockSearchPool(), wm=16)[0]
            _assert_job_summaries_bit_exact(chained_b[0], s0, f"ModeB[{label}][0]")
            _assert_job_summaries_bit_exact(chained_b[1], s1, f"ModeB[{label}][1]")
            # Verify variants genuinely diverged in anti-gridlock telemetry & selection!
            if label == "same_seed":
                assert chained_b[0].get("mp_pikl_roots", 0) == 0
                assert chained_b[1]["mp_pikl_roots"] == chained_b[1]["hard_turns"] > 0
                assert chained_b[0]["search_overrides"] != chained_b[1]["search_overrides"]
            else:
                assert chained_b[0].get("margin_gate_roots", 0) == 0
                assert chained_b[1]["margin_gate_roots"] == chained_b[1]["hard_turns"] > 0
                assert chained_b[1]["margin_gate_blocks"] > 0


def test_immediate_job0_retirement_pool_release_and_pause_deadlock_guard() -> None:
    """Verify Job0 JSON emission + pool release before Job1 ends, and global pause flush guard."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        vgrp_p = _make_valid_vgrp_file(td_p / "vgrp.bin")
        j0_out = td_p / "job0.json"
        j1_out = td_p / "job1.json"

        # Use huge accum_min=999 & accum_max_ticks=999 so ONLY the global pause deadlock guard
        # (`all_paused_global`) can unstick the cohorts when all active games pause simultaneously!
        base_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=999,
            hard_root_accum_max_ticks=999,
        )
        jobs = [
            EvalJobSpec(
                name="fast_j0",
                opp_type="mortal0308",
                opp_ckpt="m.pth",
                games=8,
                seed=91000,
                cohort_batch=4,
                num_cohorts=2,
                json_out=str(j0_out),
            ),
            EvalJobSpec(
                name="slow_j1",
                opp_type="hydra711",
                opp_ckpt="h.st",
                games=16,
                seed=92000,
                cohort_batch=4,
                num_cohorts=2,
                json_out=str(j1_out),
            ),
        ]
        pool_refs: dict[int, weakref.ref[Any]] = {}
        created_pools: dict[int, int] = {}
        retired_order: list[int] = []
        j0_checked_before_j1 = [False]

        def _pool_factory(jid: int, spec: EvalJobSpec, _ec: Any, _adp: Any) -> Any:
            p = _FaithfulMockExtPool(
                batch_per_cohort=spec.cohort_batch,
                num_cohorts=spec.resolved_num_cohorts(),
                opp_type=spec.ext_opp_type(),
                turns_per_game=4 if jid == 0 else 10,
            )
            pool_refs[jid] = weakref.ref(p)
            created_pools[jid] = created_pools.get(jid, 0) + 1
            return p

        def _on_retired(jid: int, summ: dict[str, Any]) -> None:
            retired_order.append(jid)
            if jid == 0:
                assert 1 not in retired_order, "Job 0 must retire BEFORE Job 1 finishes"
                assert j0_out.is_file() and not j1_out.exists()
                disk = json.loads(j0_out.read_text(encoding="utf-8"))
                assert disk["games_completed"] == 8 and disk["job_name"] == "fast_j0"
                assert summ["games_completed"] == 8
                gc.collect()
                assert pool_refs[0]() is None, (
                    "Job 0 pool must be freed immediately upon retirement"
                )
                j0_checked_before_j1[0] = True

        adps = {
            ("mortal0308", "m.pth", False): _DeterministicMockOppAdapter("mortal0308", 1),
            ("v71", "h.st", False): _DeterministicMockOppAdapter("v71", 2),
        }
        res = run_eval_queue(
            base_cfg,
            jobs,
            watermark=8,
            models_override=_make_mock_models(),
            search_pool_override=_DeterministicMockSearchPool(),
            opp_adapters_override=adps,
            pool_factory_override=_pool_factory,
            mext_override=_DeterministicMockSearchMext(),
            vgrp_path_override=vgrp_p,
            on_job_retired=_on_retired,
        )
        assert retired_order == [0, 1]
        assert j0_checked_before_j1[0] is True
        assert j1_out.is_file()
        assert json.loads(j1_out.read_text(encoding="utf-8"))["games_completed"] == 16
        assert created_pools == {0: 1, 1: 1}
        assert len(res) == 2

        # Verify deadlock-flushed results match non-paused standalone (accum_min=0) 0-ULP!
        no_pause_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=0,
        )
        for idx, job in enumerate(jobs):
            st_job = EvalJobSpec(
                name=job.name,
                opp_type=job.opp_type,
                opp_ckpt=job.opp_ckpt,
                games=job.games,
                seed=job.seed,
                cohort_batch=job.cohort_batch,
                num_cohorts=job.num_cohorts,
            )
            solo = run_eval_queue(
                no_pause_cfg,
                [st_job],
                watermark=16,
                models_override=_make_mock_models(),
                search_pool_override=_DeterministicMockSearchPool(),
                opp_adapters_override=adps,
                pool_factory_override=lambda _j, sp_i, _ec, _ad, _orig_id=idx: _FaithfulMockExtPool(
                    batch_per_cohort=sp_i.cohort_batch,
                    num_cohorts=sp_i.resolved_num_cohorts(),
                    opp_type=sp_i.ext_opp_type(),
                    turns_per_game=4 if _orig_id == 0 else 10,
                ),
                mext_override=_DeterministicMockSearchMext(),
                vgrp_path_override=vgrp_p,
            )[0]
            _assert_job_summaries_bit_exact(res[idx], solo, f"PauseDeadlock[{job.name}]")


def test_real_cpp_ext_eval_pool_mode_a_and_mode_b_parity() -> None:
    """Smoke & 0-ULP parity on real C++ `_mahcu_tpu_ext.ExtEvalPool` + `BeliefSearchPool`."""
    ensure_tpu_import_path()
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        return
    tables_dir = Path(_REPO_ROOT) / "mahcu" / "assets"
    if not tables_dir.is_dir():
        return

    with tempfile.TemporaryDirectory() as td:
        vgrp_p = _make_valid_vgrp_file(Path(td) / "vgrp.bin")
        base_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            tables_dir=str(tables_dir),
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=0.5,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            max_rollout_ply=8,
            num_threads=4,
            hard_root_accum_min=4,
            hard_root_accum_max_ticks=4,
        )
        v1_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="m.pth",
            tables_dir=str(tables_dir),
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.12,
            margin_thr=0.5,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            mp_pikl_tau=0.10,
            mp_pikl_leak_weight=0.25,
            mp_pikl_deterministic=True,
            max_rollout_ply=8,
            num_threads=4,
            hard_root_accum_min=4,
            hard_root_accum_max_ticks=4,
        )

        class _RealGreedyOpp:
            def __init__(self, opp_type: str) -> None:
                self.opp_type = opp_type
                self.use_pallas = False
                self.use_packed_mortal = True

            def put_and_launch(self, prep: dict[str, Any], _is_cpu: bool) -> np.ndarray:
                n = int(prep.get("n_opp", 0))
                if self.opp_type == "mortal0308":
                    m46 = np.asarray(prep["opp_mask46"])[:n]
                    return np.argmax(m46 > 0, axis=-1).astype(np.int32)
                return np.zeros((n,), dtype=np.int32)

            def launch_mortal_p2(self, p2: dict[str, Any], _is_cpu: bool) -> np.ndarray:
                n2 = int(p2.get("n_pass2", 0))
                m46 = np.asarray(p2["mask46"])[:n2]
                return np.argmax(m46 > 0, axis=-1).astype(np.int32)

        def _make_real_models() -> Any:
            m = _make_mock_models(wave_cap=512)
            # Use exact C++ flat_part_slices total_words and valid legal-action rollout greedy.
            buckets = (24, 48, 96, 128, 256, 512)
            pub_splits = {
                b: (
                    int(mext.flat_part_slices(b, 0, wire_version=6)["maj_ev_u32"][0]),
                    int(mext.flat_part_slices(b, 0, wire_version=6)["total_words"][1]),
                )
                for b in buckets
            }
            m.pub_splits = pub_splits
            m.rollout_buckets = buckets
            m.jits_by_cfg = {
                m.hero_cfg: {
                    b: (lambda _inf, _fl, _b=b: np.zeros((_b,), dtype=np.int32)) for b in buckets
                }
            }
            return m

        jobs_real = [
            EvalJobSpec(
                name="real_mortal_v0",
                opp_type="mortal0308",
                opp_ckpt="m.pth",
                games=8,
                seed=91000,
                cohort_batch=4,
                num_cohorts=2,
                search_cfg=base_cfg,
            ),
            EvalJobSpec(
                name="real_v71_v1",
                opp_type="hydra711",
                opp_ckpt="h.st",
                games=8,
                seed=91000,
                cohort_batch=4,
                num_cohorts=2,
                search_cfg=v1_cfg,
            ),
        ]

        def _run_real(jlist: list[EvalJobSpec], wm: int) -> list[dict[str, Any]]:
            sp = mext.BeliefSearchPool(
                str(tables_dir), batch_size=512, num_threads=4, wire_version=6, num_slots=6
            )
            return run_eval_queue(
                base_cfg,
                jlist,
                watermark=wm,
                models_override=_make_real_models(),
                search_pool_override=sp,
                opp_adapters_override={
                    ("mortal0308", "m.pth", False): _RealGreedyOpp("mortal0308"),
                    ("v71", "h.st", False): _RealGreedyOpp("v71"),
                },
                mext_override=mext,
                vgrp_path_override=vgrp_p,
            )

        chained_r = _run_real(jobs_real, wm=8)
        solo_r0 = _run_real([jobs_real[0]], wm=8)[0]
        solo_r1 = _run_real([jobs_real[1]], wm=8)[0]
        assert chained_r[0]["games_completed"] == 8 and chained_r[1]["games_completed"] == 8
        assert chained_r[0]["decision_turns"] > 0 and chained_r[1]["decision_turns"] > 0
        _assert_job_summaries_bit_exact(chained_r[0], solo_r0, "RealCpp[mortal_v0]")
        _assert_job_summaries_bit_exact(chained_r[1], solo_r1, "RealCpp[v71_v1]")


def test_wave136a_audit_regressions() -> None:
    """Regression suite for Wave-136A audit CRITICAL #1-#2, MAJOR #3-#4, and MINOR #1/#2/#5."""
    with tempfile.TemporaryDirectory() as td:
        vgrp_p = _make_valid_vgrp_file(Path(td) / "vgrp.bin")
        base_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=6,
            hard_root_accum_max_ticks=4,
        )

        # MINOR #5: _SHARED_MODEL_KEYS rejects per-job accum / fuse_portfolio_waves overrides.
        for bad_field, bad_val in (
            ("hard_root_accum_min", 12),
            ("hard_root_accum_max_ticks", 16),
            ("fuse_portfolio_waves", not base_cfg.fuse_portfolio_waves),
        ):
            j_bad = EvalJobSpec(
                name=f"bad_{bad_field}",
                opp_type="mortal0308",
                opp_ckpt="m.pth",
                games=16,
                cohort_batch=8,
                search_cfg=V8SearchConfig(
                    cand_ckpt="hero.st",
                    opp_ckpt="m.pth",
                    k_worlds=32,
                    k_prop=64,
                    shortlist_m=4,
                    seq_halving=True,
                    proposal_mode="defensive_mis",
                    resampler="rank_cube",
                    hard_root_accum_min=bad_val if bad_field == "hard_root_accum_min" else 6,
                    hard_root_accum_max_ticks=(
                        bad_val if bad_field == "hard_root_accum_max_ticks" else 4
                    ),
                    fuse_portfolio_waves=(
                        bool(bad_val)
                        if bad_field == "fuse_portfolio_waves"
                        else base_cfg.fuse_portfolio_waves
                    ),
                ),
            )
            _assert_raises(
                ValueError, f"shared field {bad_field}", run_eval_queue, base_cfg, [j_bad]
            )

        # MINOR #2: hero_cfg.wire_version != wire_v fails fast.
        base_wv8 = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            wire_version=8,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            k_worlds=32,
            k_prop=64,
        )
        _assert_raises(
            ValueError,
            "wire_version=6",
            run_eval_queue,
            base_wv8,
            [
                EvalJobSpec(
                    name="wv", opp_type="mortal0308", opp_ckpt="m.pth", games=16, cohort_batch=8
                )
            ],
            models_override=_make_mock_models(),
            search_pool_override=_DeterministicMockSearchPool(),
            opp_adapters_override={
                ("mortal0308", "m.pth", False): _DeterministicMockOppAdapter("mortal0308", 1)
            },
            mext_override=_DeterministicMockSearchMext(),
            vgrp_path_override=vgrp_p,
        )

        # MAJOR #3: multi-job queue fails closed on non-defensive_mis proposals (both queue & engine).
        legacy_base = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            k_worlds=32,
            k_prop=64,
            proposal_mode="",
            resampler="rank_cube",
            hard_root_accum_min=4,
        )
        j_leg0 = EvalJobSpec(
            name="leg0",
            opp_type="mortal0308",
            opp_ckpt="m.pth",
            games=8,
            cohort_batch=4,
            num_cohorts=2,
        )
        j_leg1 = EvalJobSpec(
            name="leg1",
            opp_type="hydra711",
            opp_ckpt="h.st",
            games=8,
            cohort_batch=4,
            num_cohorts=2,
        )
        _assert_raises(
            ValueError,
            "proposal_mode='defensive_mis'",
            run_eval_queue,
            legacy_base,
            [j_leg0, j_leg1],
            models_override=_make_mock_models(),
            search_pool_override=_DeterministicMockSearchPool(),
            opp_adapters_override={
                ("mortal0308", "m.pth", False): _DeterministicMockOppAdapter("mortal0308", 1),
                ("v71", "h.st", False): _DeterministicMockOppAdapter("v71", 2),
            },
            mext_override=_DeterministicMockSearchMext(),
            vgrp_path_override=vgrp_p,
        )
        # Single-job legacy proposal remains allowed.
        solo_leg = run_eval_queue(
            legacy_base,
            [j_leg0],
            watermark=8,
            models_override=_make_mock_models(),
            search_pool_override=_DeterministicMockSearchPool(),
            opp_adapters_override={
                ("mortal0308", "m.pth", False): _DeterministicMockOppAdapter("mortal0308", 1)
            },
            pool_factory_override=lambda _j, sp, _ec, _ad: _FaithfulMockExtPool(
                batch_per_cohort=sp.cohort_batch,
                num_cohorts=sp.resolved_num_cohorts(),
                opp_type=sp.ext_opp_type(),
                turns_per_game=4,
            ),
            mext_override=_DeterministicMockSearchMext(),
            vgrp_path_override=vgrp_p,
        )
        assert len(solo_leg) == 1 and solo_leg[0]["games_completed"] == 8

        # Direct V8SearchEngine._flush_accum_items guard with multi-job telemetry_by_job.
        eng_guard = V8SearchEngine(
            cfg=legacy_base,
            mext=_DeterministicMockSearchMext(),
            eval_pool=_MultiPoolRouter(),
            sp=_DeterministicMockSearchPool(),
            root_actor_fn=lambda *_a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({},),
            pub_splits={},
            rollout_buckets=(),
            wave_cap=64,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            telemetry_by_job={0: V8SearchTelemetry(), 1: V8SearchTelemetry()},
        )
        _assert_raises(
            ValueError,
            "proposal_mode='defensive_mis'",
            eng_guard._flush_accum_items,
            [{"job_id": 0, "job_cfg": legacy_base, "job_seed": 91000}],
        )
        eng_guard.close()

        # CRITICAL #1: v72 opponent with directed_graph_bias != hero gets dedicated make_kernel_ops!
        seen_kops_flags: list[bool] = []
        seen_adp_ops: list[dict[str, Any]] = []
        dedicated_ops = {"_tag": "dedicated_directed_true"}
        hero_ops_sentinel = {"_tag": "hero_directed_false"}
        models_c1 = _make_mock_models()
        models_c1.hero_ops = hero_ops_sentinel

        class _SpyOppAdapter:
            def __init__(
                self,
                ot: str,
                _ck: str,
                _ar: str,
                _pr: str,
                rkops: dict[str, Any],
                *_a: Any,
                **_kw: Any,
            ) -> None:
                seen_adp_ops.append(rkops)
                self._inner = _DeterministicMockOppAdapter(ot, 7)
                self.use_pallas = False
                self.use_packed_mortal = False

            def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> np.ndarray:
                return self._inner.put_and_launch(prep, is_cpu)

        ov72_dir = _MockHeroCfg(preset="14m", width=256, wire_version=6, directed_graph_bias=True)
        with (
            patch("hydra3_v8.eval_queue_tpu.load_ckpt_cfg", return_value=ov72_dir),
            patch(
                "hydra3_tpu.kernels.dispatch.make_kernel_ops",
                side_effect=lambda _be, *, directed_graph_bias=False: (
                    seen_kops_flags.append(bool(directed_graph_bias)),
                    ({}, dedicated_ops),
                )[1],
            ),
            patch("hydra3_tpu.ext.eval_ext_tpu._OpponentAdapter", _SpyOppAdapter),
        ):
            run_eval_queue(
                base_cfg,
                [
                    EvalJobSpec(
                        name="v72_dir",
                        opp_type="v72",
                        opp_ckpt="opp_v72.st",
                        games=8,
                        cohort_batch=4,
                        num_cohorts=2,
                    )
                ],
                watermark=8,
                models_override=models_c1,
                search_pool_override=_DeterministicMockSearchPool(),
                pool_factory_override=lambda _j, sp, _ec, _ad: _FaithfulMockExtPool(
                    batch_per_cohort=sp.cohort_batch,
                    num_cohorts=sp.resolved_num_cohorts(),
                    opp_type=sp.ext_opp_type(),
                    turns_per_game=4,
                ),
                mext_override=_DeterministicMockSearchMext(),
                vgrp_path_override=vgrp_p,
            )
        assert seen_kops_flags == [True]
        assert seen_adp_ops == [dedicated_ops] and seen_adp_ops[0] is not hero_ops_sentinel

        # CRITICAL #2: packed_tok_pub=True + Mode-B higher k_worlds/shortlist_m sizes sp_cpp with max_k * max_m!
        base_pk = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            wire_version=6,
            packed_tok_pub=True,
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=6,
            hard_root_accum_max_ticks=4,
        )
        big_m_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="m.pth",
            wire_version=6,
            packed_tok_pub=True,
            k_worlds=128,
            k_prop=192,
            shortlist_m=6,
            seq_halving=False,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=6,
            hard_root_accum_max_ticks=4,
        )
        sp_ctor_seen: list[tuple[int, bool]] = []
        load_models_seen: list[tuple[int, int, bool]] = []

        def _spy_create_sp(
            _mext: Any, _tbl: str, *, batch_size: int, packed_tok_pub: bool = False, **_kw: Any
        ) -> Any:
            sp_ctor_seen.append((int(batch_size), bool(packed_tok_pub)))
            return _DeterministicMockSearchPool()

        def _spy_load_models(
            *, k_worlds: int, shortlist_m: int, packed_tok_pub: bool = False, **_kw: Any
        ) -> Any:
            load_models_seen.append((int(k_worlds), int(shortlist_m), bool(packed_tok_pub)))
            return _make_mock_models(wave_cap=max(256, int(k_worlds) * int(shortlist_m)))

        with (
            patch("hydra3_v8.eval_queue_tpu.create_belief_search_pool", side_effect=_spy_create_sp),
            patch("hydra3_v8.eval_queue_tpu.load_tpu_search_models", side_effect=_spy_load_models),
        ):
            run_eval_queue(
                base_pk,
                [
                    EvalJobSpec(
                        name="small_k",
                        opp_type="mortal0308",
                        opp_ckpt="m.pth",
                        games=8,
                        cohort_batch=4,
                        num_cohorts=2,
                        search_cfg=base_pk,
                    ),
                    EvalJobSpec(
                        name="big_k",
                        opp_type="mortal0308",
                        opp_ckpt="m.pth",
                        games=8,
                        cohort_batch=4,
                        num_cohorts=2,
                        search_cfg=big_m_cfg,
                    ),
                ],
                watermark=16,
                opp_adapters_override={
                    ("mortal0308", "m.pth", False): _DeterministicMockOppAdapter("mortal0308", 1)
                },
                pool_factory_override=lambda _j, sp, _ec, _ad: _FaithfulMockExtPool(
                    batch_per_cohort=sp.cohort_batch,
                    num_cohorts=sp.resolved_num_cohorts(),
                    opp_type=sp.ext_opp_type(),
                    turns_per_game=4,
                ),
                mext_override=_DeterministicMockSearchMext(),
                vgrp_path_override=vgrp_p,
            )
        # 128 * 6 = 768 > 256 (CPU floor), NOT base_cfg's 32 * 4 = 128 -> 256!
        assert sp_ctor_seen == [(768, True)]
        assert load_models_seen == [(128, 6, True)]

        # MAJOR #4: get_hero_root_uids -> None fallback uses vc_to_local_c so job_id >= 1 matches Standalone!
        class _NoUidExtPool(_FaithfulMockExtPool):
            def get_hero_root_uids(self, _c: int, _slots: np.ndarray) -> Any:
                return None

        no_pause_base = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="__queue__",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=0,
        )
        # Also test MINOR #1 (different max_rollout_ply on rank_cube + seq_halving) at the same time!
        ply4_cfg = V8SearchConfig(
            cand_ckpt="hero.st",
            opp_ckpt="h.st",
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            max_rollout_ply=4,
            hard_root_accum_min=0,
        )
        j_fb0 = EvalJobSpec(
            name="fb_j0",
            opp_type="mortal0308",
            opp_ckpt="m.pth",
            games=8,
            seed=91000,
            cohort_batch=4,
            num_cohorts=2,
            search_cfg=no_pause_base,
        )
        j_fb1 = EvalJobSpec(
            name="fb_j1",
            opp_type="hydra711",
            opp_ckpt="h.st",
            games=8,
            seed=91000,
            cohort_batch=4,
            num_cohorts=2,
            search_cfg=ply4_cfg,
        )

        def _run_nouid(jlist: list[EvalJobSpec], wm: int) -> list[dict[str, Any]]:
            return run_eval_queue(
                no_pause_base,
                jlist,
                watermark=wm,
                models_override=_make_mock_models(),
                search_pool_override=_DeterministicMockSearchPool(),
                opp_adapters_override={
                    ("mortal0308", "m.pth", False): _DeterministicMockOppAdapter("mortal0308", 1),
                    ("v71", "h.st", False): _DeterministicMockOppAdapter("v71", 2),
                },
                pool_factory_override=lambda _j, sp, _ec, _ad: _NoUidExtPool(
                    batch_per_cohort=sp.cohort_batch,
                    num_cohorts=sp.resolved_num_cohorts(),
                    opp_type=sp.ext_opp_type(),
                    turns_per_game=5,
                ),
                mext_override=_DeterministicMockSearchMext(),
                vgrp_path_override=vgrp_p,
            )

        chained_fb = _run_nouid([j_fb0, j_fb1], wm=16)
        solo_fb1 = _run_nouid([j_fb1], wm=16)[0]
        _assert_job_summaries_bit_exact(chained_fb[1], solo_fb1, "Major4_FallbackLocalC[job1]")


def main() -> int:
    tests = (
        test_eval_job_spec_and_cli_validation,
        test_multi_pool_router_and_merge_opp_preps_many,
        test_mode_a_bit_exact_parity_and_telemetry_isolation,
        test_mode_b_bit_exact_parity_same_and_different_seeds,
        test_immediate_job0_retirement_pool_release_and_pause_deadlock_guard,
        test_wave136a_audit_regressions,
        test_real_cpp_ext_eval_pool_mode_a_and_mode_b_parity,
    )
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
