from __future__ import annotations

try:
    from _eval_queue_tpu_common import (
        Any,
        np,
        struct,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._eval_queue_tpu_common import (
        Any,
        np,
        struct,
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
